# LibriSpeech ASR: CNN + BiLSTM + CTC

End-to-end speech recognition built from scratch in PyTorch: raw audio in, English text out. No pretrained models. Trained on 100 hours of LibriSpeech with a single laptop GPU (RTX 4070 Laptop, 8 GB) in under 7 GPU-hours.

## Results (test-clean)

| Decoding | WER |
|---|---|
| Greedy | 22.55% |
| **Beam search + 4-gram LM** | **12.17%** |

```
REF:     he hoped there would be stew for dinner turnips and carrots ...
GREEDY:  he hoped there would be stowo for dinner turnips and carrats ...
BEAM+LM: he hoped there would be stew for dinner turnips and carrots ...
```

Full methodology, training curves, contribution analysis, and engineering notes: [REPORT.md](REPORT.md).

## Architecture

```
Audio (16 kHz)
  → log-mel spectrogram (80 mels, 25 ms window, 10 ms hop)
  → SpecAugment (training only)
  → 2D CNN: 2 × [Conv 3×3 stride 2 → BatchNorm → ReLU]    time & freq ÷ 4
  → bridge: permute + reshape → [B, T/4, 640]
  → BiLSTM: 4 layers × 512 hidden, bidirectional, dropout 0.1
  → Linear → log-softmax (29 classes: blank, space, ', a–z)
  → CTC loss / CTC decoding
```

23.7 M parameters. Trained with Adam (3e-4), AMP mixed precision, gradient clipping, ReduceLROnPlateau on dev WER, per-epoch checkpointing with auto-resume.

## Quick Start

Requires a CUDA GPU and ~40 GB free disk (LibriSpeech download).

```bash
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # must be True

python data.py          # download train-clean-100 + shape check
python train.py         # overfit sanity check — must PASS before full training
python train.py full    # full training (auto-resumes from latest checkpoint)
```

Evaluate and demo:

```bash
python eval.py checkpoints/epoch_N.pt test       # greedy WER
python eval_lm.py checkpoints/epoch_N.pt test    # beam search + 4-gram LM WER
python infer.py checkpoints/epoch_N.pt           # live mic demo with WER scoring
python _wer_trend.py                             # dev WER across all checkpoints
```

The LM decoder downloads the pretrained LibriSpeech lexicon + 4-gram KenLM (~3 GB) on first use and loads it into RAM while decoding.

### Windows notes

- `soundfile` is required for FLAC decoding (in requirements.txt).
- The `kenlm` package builds from source — needs MSVC Build Tools.
- The flashlight/KenLM DLLs are not on the default DLL search path; `eval_lm.py` registers them via `os.add_dll_directory()` before importing `torchaudio.models.decoder`. Reuse that header in any new script that uses the LM decoder.

## Project Structure

```
asr/
├── config.py        # all hyperparameters
├── vocab.py         # character ↔ index mapping (29 classes)
├── data.py          # LibriSpeech loading, log-mel + SpecAugment, CTC collation
├── model.py         # SpeechCRNN: CNN + BiLSTM + Linear
├── train.py         # sanity check + full training loop (AMP, resume)
├── decode.py        # greedy CTC decoder, WER (jiwer)
├── eval.py          # greedy evaluation of a checkpoint
├── eval_lm.py       # beam search + 4-gram LM evaluation
├── infer.py         # live microphone demo (greedy vs beam+LM, session WER)
├── _wer_trend.py    # dev WER trend across saved checkpoints
├── REPORT.md        # technical report
├── data/            # LibriSpeech (auto-downloaded, gitignored)
└── checkpoints/     # per-epoch checkpoints (gitignored)
```

## Troubleshooting

| Symptom | Check |
|---|---|
| Loss is NaN | lengths fed to CTC must be post-CNN (`model.out_len`); `zero_infinity=True` |
| Output all blanks | `out_len()` must match CNN downsampling (`//4`); normal for the first ~250 steps |
| Sanity check won't pass | bridge reshape, vocab round-trip, blank index = 0 everywhere |
| `Couldn't find appropriate backend` | `pip install soundfile` (Windows) |
| `KenLM is not installed` | `pip install kenlm` + the DLL-path header from `eval_lm.py` |
| Script hangs at startup (Windows) | `DataLoader` with workers needs `if __name__ == '__main__'` in the main script |
| CUDA out of memory | lower `BATCH_SIZE` in config.py |

## References

- [LibriSpeech](http://www.openslr.org/12/) — Panayotov et al., 2015
- [CTC](https://www.cs.toronto.edu/~graves/icml_2006.pdf) — Graves et al., 2006
- [SpecAugment](https://arxiv.org/abs/1904.08779) — Park et al., 2019
- [torchaudio CTC decoder](https://pytorch.org/audio/main/generated/torchaudio.models.decoder.ctc_decoder.html)
