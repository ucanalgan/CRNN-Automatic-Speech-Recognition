"""Evaluate a saved checkpoint on dev-clean or test-clean.

Usage:
    python eval.py [checkpoint] [split]
      checkpoint: path to .pt file (default: latest in checkpoints/)
      split: dev | test (default: dev)
"""
import sys
from pathlib import Path

import torch

from config import *
from model import SpeechCRNN
from data import get_librispeech_loaders
from train import evaluate


def latest_checkpoint(ckpt_dir="checkpoints"):
    ckpts = sorted(Path(ckpt_dir).glob("epoch_*.pt"),
                   key=lambda p: int(p.stem.split("_")[1]))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints in {ckpt_dir}/")
    return ckpts[-1]


def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else latest_checkpoint()
    split = sys.argv[2] if len(sys.argv) > 2 else "dev"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Checkpoint: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = SpeechCRNN(N_MELS, N_CLASSES, RNN_HIDDEN, RNN_LAYERS).to(device)
    model.load_state_dict(ckpt['model_state'])

    _, dev_loader, test_loader = get_librispeech_loaders(BATCH_SIZE)
    loader = test_loader if split == "test" else dev_loader

    evaluate(model, loader, device, split=split)


if __name__ == '__main__':
    main()
