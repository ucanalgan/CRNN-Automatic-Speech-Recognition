"""Live microphone inference.

Records 5 seconds from the mic, transcribes with both greedy decoding and
beam search + 4-gram LM (if available), and prints both.

Usage:
    python infer.py [checkpoint]
      checkpoint: path to .pt file (default: latest in checkpoints/)
"""
import sys
from pathlib import Path

import torch
import sounddevice as sd
import numpy as np
from torch.nn.utils.rnn import pad_sequence

from config import *
from model import SpeechCRNN
from data import preprocess_audio
from decode import greedy_decode, compute_wer
from vocab import encode, decode as vocab_decode
from eval import latest_checkpoint


def load_checkpoint(checkpoint_path, device):
    """Load model from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = SpeechCRNN(N_MELS, N_CLASSES, RNN_HIDDEN, RNN_LAYERS)
    model.load_state_dict(ckpt['model_state'])
    model = model.to(device)
    model.eval()
    return model


def record_audio(duration=5, sr=SAMPLE_RATE):
    """Record audio from microphone."""
    print(f"Recording for {duration} seconds... (speak now)")
    audio = sd.rec(int(sr * duration), samplerate=sr, channels=1, dtype=np.float32)
    sd.wait()
    return torch.from_numpy(audio.T)  # [1, N]


def transcribe(model, waveform, device, lm_decoder=None):
    """Run one waveform through the model; return (greedy, beam_lm) texts."""
    spec = preprocess_audio(waveform, SAMPLE_RATE)   # [n_mels, T]
    lens = torch.tensor([spec.shape[-1]])
    specs = spec.unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, n_mels, T]

    with torch.no_grad():
        log_probs = model(specs)                     # [1, T', C]

    out_lens = model.out_len(lens)
    greedy = greedy_decode(log_probs, out_lens)[0]

    beam_lm = None
    if lm_decoder is not None:
        emissions = log_probs.cpu().float()
        results = lm_decoder(emissions, out_lens.to(torch.int32))
        beam_lm = " ".join(results[0][0].words).strip()

    return greedy, beam_lm


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else latest_checkpoint()
    print(f"Loading: {ckpt_path}")
    model = load_checkpoint(ckpt_path, device)

    lm_decoder = None
    try:
        from eval_lm import build_decoder
        print("Loading 4-gram language model (takes a minute, ~3 GB RAM)...")
        lm_decoder = build_decoder(beam_size=50)
        print("Beam search + LM decoder ready.")
    except Exception as e:
        print(f"LM decoder unavailable ({e}); falling back to greedy only.")

    print("\n" + "=" * 60)
    print("Live Microphone Inference")
    print("=" * 60)

    refs, greedys, beams = [], [], []

    while True:
        print("\nPress Enter to record (5 sec), or 'q' to quit:")
        user_input = input().strip().lower()
        if user_input == 'q':
            break

        try:
            audio = record_audio(duration=5)
            greedy, beam_lm = transcribe(model, audio, device, lm_decoder)
            print(f"  Greedy:  {greedy}")
            if beam_lm is not None:
                print(f"  Beam+LM: {beam_lm}")
        except Exception as e:
            print(f"Error: {e}")
            continue

        print("\nType what you actually said (or press Enter to skip):")
        ref = input().strip()
        if not ref:
            continue
        # Normalize to the model's charset: lowercase, drop punctuation
        ref = vocab_decode(encode(ref))

        print(f"  Ref:     {ref}")
        print(f"  Greedy WER:  {compute_wer([ref], [greedy]):.2%}")
        if beam_lm is not None:
            print(f"  Beam+LM WER: {compute_wer([ref], [beam_lm]):.2%}")

        refs.append(ref)
        greedys.append(greedy)
        if beam_lm is not None:
            beams.append(beam_lm)

    if refs:
        print("\n" + "=" * 60)
        print(f"Session summary ({len(refs)} utterances):")
        print(f"  Greedy WER:  {compute_wer(refs, greedys):.2%}")
        if beams:
            print(f"  Beam+LM WER: {compute_wer(refs, beams):.2%}")
        print("=" * 60)


if __name__ == '__main__':
    main()
