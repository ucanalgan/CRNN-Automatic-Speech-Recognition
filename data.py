from functools import partial

import torch
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import DataLoader, Dataset, Subset
from torch.nn.utils.rnn import pad_sequence
from vocab import encode
from config import *


# Audio preprocessing: Mel-spectrogram
mel_transform = T.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS
)


def preprocess_audio(waveform, sample_rate):
    """Convert waveform to log-mel spectrogram.

    Args:
        waveform: [1, N] or [N]
        sample_rate: sample rate

    Returns:
        [N_MELS, T] log-mel spectrogram
    """
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    if sample_rate != SAMPLE_RATE:
        resampler = T.Resample(sample_rate, SAMPLE_RATE)
        waveform = resampler(waveform)

    spec = mel_transform(waveform)  # [1, n_mels, T]
    spec = torch.log(spec + 1e-9)   # log compression
    spec = spec.squeeze(0)          # [n_mels, T]

    # Per-utterance normalization
    spec = (spec - spec.mean()) / (spec.std() + 1e-9)
    return spec


# SpecAugment: random freq/time masking, training split only.
# Applied after normalization, so masked bins = 0 = the per-utterance mean.
_freq_mask = T.FrequencyMasking(freq_mask_param=FREQ_MASK)
_time_mask = T.TimeMasking(time_mask_param=TIME_MASK)


def collate_fn(batch, augment=False):
    """Collate batch for CTC: pads audio and text, returns lengths.

    CTC loss needs: (log_probs, targets, input_lengths, target_lengths)
    Variable-length sequences require careful padding and length tracking.

    Returns:
        specs: [B, 1, N_MELS, T_max] (unsqueezed for Conv2d)
        targets: [B, L_max] (padded character indices)
        in_lens: [B] (original time frames, used to compute post-CNN lengths)
        tgt_lens: [B] (target lengths)
    """
    specs = []
    targets = []
    in_lens = []
    tgt_lens = []

    for waveform, sr, transcript, *_ in batch:
        spec = preprocess_audio(waveform, sr)  # [n_mels, T]
        in_lens.append(spec.shape[-1])         # original frame count

        if augment:
            spec = _time_mask(_freq_mask(spec))

        # Transpose for pad_sequence: [T, n_mels]
        specs.append(spec.transpose(0, 1))

        # Encode transcript
        ids = encode(transcript)
        targets.append(torch.tensor(ids, dtype=torch.long))
        tgt_lens.append(len(ids))

    # Pad sequences
    specs = pad_sequence(specs, batch_first=True)    # [B, T_max, n_mels]
    specs = specs.transpose(1, 2)                     # [B, n_mels, T_max]
    specs = specs.unsqueeze(1)                        # [B, 1, n_mels, T_max] for Conv2d

    targets = pad_sequence(targets, batch_first=True, padding_value=0)  # [B, L_max]

    return (specs,
            targets,
            torch.tensor(in_lens, dtype=torch.long),
            torch.tensor(tgt_lens, dtype=torch.long))


def get_librispeech_loaders(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    """Load LibriSpeech train/dev/test splits.

    First download may be large and slow — start early.
    """
    train_ds = torchaudio.datasets.LIBRISPEECH(
        DATA_DIR, url=TRAIN_URL, download=True
    )
    dev_ds = torchaudio.datasets.LIBRISPEECH(
        DATA_DIR, url=DEV_URL, download=True
    )
    test_ds = torchaudio.datasets.LIBRISPEECH(
        DATA_DIR, url=TEST_URL, download=True
    )

    # Mel-spectrogram preprocessing runs on CPU inside collate_fn; without
    # workers the GPU sits idle waiting for batches.
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=partial(collate_fn, augment=True),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0
    )

    return train_loader, dev_loader, test_loader


def get_sanity_check_loader(batch_size=BATCH_SIZE):
    """Return a tiny fixed subset for the overfit sanity check."""
    train_ds = torchaudio.datasets.LIBRISPEECH(
        DATA_DIR, url=TRAIN_URL, download=True
    )
    subset = Subset(train_ds, range(min(SANITY_CHECK_SIZE, len(train_ds))))
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    return loader


if __name__ == '__main__':
    # Sanity check: load one batch and print shapes
    loader = get_sanity_check_loader(batch_size=4)
    batch = next(iter(loader))
    specs, targets, in_lens, tgt_lens = batch
    print(f"specs shape: {specs.shape}  (expected [B, 1, {N_MELS}, T])")
    print(f"targets shape: {targets.shape}  (expected [B, L_max])")
    print(f"in_lens shape: {in_lens.shape}  (expected [B])")
    print(f"tgt_lens shape: {tgt_lens.shape}  (expected [B])")
    print(f"[PASS] Data loading sanity check")
