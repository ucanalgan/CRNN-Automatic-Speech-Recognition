import csv
import os

import numpy as np
import torch
import torchaudio

import audio
import text

N_MELS = 80
N_FFT = 400          # 25 ms @ 16 kHz
HOP_LENGTH = 160     # 10 ms @ 16 kHz
WIN_LENGTH = 400

_mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=audio.SAMPLE_RATE,
    n_fft=N_FFT,
    win_length=WIN_LENGTH,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS,
    window_fn=torch.hann_window,
)


def extract_features(signal, sample_rate=audio.SAMPLE_RATE):
    if not isinstance(signal, torch.Tensor):
        signal = torch.as_tensor(signal, dtype=torch.float32)
    mel = _mel_transform(signal)             # (n_mels, time)
    log_mel = torch.log(mel + 1e-6)          # log-sıkıştırma
    return log_mel


def preprocess_file(path):
    signal, sr = audio.load_audio(path)
    signal = audio.normalize(signal)
    return extract_features(signal, sr)


def read_metadata(metadata_path):
    base = os.path.dirname(metadata_path)
    rows = []
    with open(metadata_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            wav_path, transcript = row[0].strip(), row[1].strip()
            if not os.path.isabs(wav_path):
                wav_path = os.path.join(base, wav_path)
            rows.append((wav_path, transcript))
    return rows


class SpeechDataset(torch.utils.data.Dataset):

    def __init__(self, metadata_path):
        self.samples = read_metadata(metadata_path)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        wav_path, transcript = self.samples[idx]
        features = preprocess_file(wav_path)          # (n_mels, time)
        targets = torch.tensor(text.encode(transcript), dtype=torch.long)
        return features, targets


def collate_batch(batch):

    feats, targets = zip(*batch)

    in_lens = torch.tensor([f.shape[1] for f in feats], dtype=torch.long)
    tgt_lens = torch.tensor([len(t) for t in targets], dtype=torch.long)

    t_max = int(in_lens.max())
    n_mels = feats[0].shape[0]
    padded = torch.zeros(len(feats), 1, n_mels, t_max, dtype=torch.float32)
    for i, f in enumerate(feats):
        padded[i, 0, :, : f.shape[1]] = f

    targets = torch.cat(targets) if len(targets) else torch.tensor([], dtype=torch.long)
    return padded, targets, in_lens, tgt_lens
