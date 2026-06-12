"""Evaluate a checkpoint with beam search + 4-gram language model decoding.

Uses torchaudio's flashlight-based CTC decoder with the pretrained
LibriSpeech lexicon and 4-gram KenLM. Decoding runs on CPU and is much
slower than greedy, but typically cuts WER substantially.

Usage:
    python eval_lm.py [checkpoint] [split] [beam_size]
      checkpoint: path to .pt file (default: latest in checkpoints/)
      split: dev | test (default: test)
      beam_size: default 50
"""
import os
import sys

# Windows: flashlight's KenLM extension links against kenlm.dll (installed at
# site-packages root by the kenlm package) and the flashlight-text DLLs, none
# of which are on the default DLL search path. Must run before importing
# torchaudio.models.decoder, which probes for KenLM at import time.
if os.name == "nt":
    import flashlight.lib.text as _flt
    _fl_dir = os.path.dirname(_flt.__file__)
    os.add_dll_directory(_fl_dir)                                  # flashlight-text*.dll
    os.add_dll_directory(os.path.dirname(os.path.dirname(os.path.dirname(_fl_dir))))  # kenlm.dll

import torch
from torchaudio.models.decoder import ctc_decoder, download_pretrained_files

from config import *
from model import SpeechCRNN
from data import get_librispeech_loaders
from decode import compute_wer
from vocab import decode as vocab_decode
from eval import latest_checkpoint

# Model output labels in index order. '|' stands in for our space token
# (index 1) because the lexicon marks word boundaries with '|'.
TOKENS = ['-', '|', "'"] + list('abcdefghijklmnopqrstuvwxyz')

# Standard torchaudio tutorial values for the LibriSpeech 4-gram LM
LM_WEIGHT = 3.23
WORD_SCORE = -0.26


def build_decoder(beam_size=50):
    files = download_pretrained_files("librispeech-4-gram")
    return ctc_decoder(
        lexicon=files.lexicon,
        tokens=TOKENS,
        lm=files.lm,
        nbest=1,
        beam_size=beam_size,
        lm_weight=LM_WEIGHT,
        word_score=WORD_SCORE,
        blank_token='-',
        sil_token='|',
    )


def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else latest_checkpoint()
    split = sys.argv[2] if len(sys.argv) > 2 else "test"
    beam_size = int(sys.argv[3]) if len(sys.argv) > 3 else 50

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Split: {split}-clean | beam_size={beam_size} "
          f"| lm_weight={LM_WEIGHT} | word_score={WORD_SCORE}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = SpeechCRNN(N_MELS, N_CLASSES, RNN_HIDDEN, RNN_LAYERS).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    decoder = build_decoder(beam_size)

    _, dev_loader, test_loader = get_librispeech_loaders(BATCH_SIZE)
    loader = test_loader if split == "test" else dev_loader

    all_refs, all_hyps = [], []

    with torch.no_grad():
        for batch_idx, (specs, targets, in_lens, tgt_lens) in enumerate(loader):
            specs = specs.to(device)
            out_lens = model.out_len(in_lens)

            log_probs = model(specs)                  # [B, T', C] (fp32)
            emissions = log_probs.cpu().float()       # decoder wants CPU fp32
            results = decoder(emissions, out_lens.to(torch.int32))

            for hyp in results:
                all_hyps.append(" ".join(hyp[0].words).strip())
            for tgt, tgt_len in zip(targets, tgt_lens):
                all_refs.append(vocab_decode(tgt[:tgt_len].tolist()))

            if (batch_idx + 1) % 10 == 0:
                running = compute_wer(all_refs, all_hyps)
                print(f"  batch {batch_idx+1}/{len(loader)}: running WER {running:.2%}")

    wer_score = compute_wer(all_refs, all_hyps)
    print(f"\n{split.upper()} Results (beam search + 4-gram LM):")
    print(f"  WER: {wer_score:.2%}")
    print(f"  Sample predictions:")
    for i in range(min(3, len(all_refs))):
        print(f"    Ref: {all_refs[i]}")
        print(f"    Hyp: {all_hyps[i]}")


if __name__ == '__main__':
    main()
