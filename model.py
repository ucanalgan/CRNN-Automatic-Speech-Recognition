import torch
import torch.nn as nn


class SpeechCRNN(nn.Module):
    """CNN + BiLSTM + Linear, output is log-softmax for CTC."""

    def __init__(self, n_mels=80, n_classes=29, rnn_hidden=512, rnn_layers=4):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        # Two stride-2 layers -> downsampling by 4 in both time and freq

        feat = 32 * (n_mels // 4)  # channels * downsampled_freq_bins
        self.rnn = nn.LSTM(
            feat, rnn_hidden,
            num_layers=rnn_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.1
        )
        self.fc = nn.Linear(rnn_hidden * 2, n_classes)

    def forward(self, x):
        # x: [B, 1, n_mels, T] (1 channel, mel bins, time)
        x = self.cnn(x)                    # [B, 32, n_mels//4, T//4]
        b, c, f, t = x.shape
        # Permute & reshape ("bridge"): flatten freq+channel, time becomes sequence
        x = x.permute(0, 3, 1, 2)          # [B, T', C, F']
        x = x.reshape(b, t, c * f)         # [B, T', C*F']

        x, _ = self.rnn(x)                 # [B, T', rnn_hidden*2]
        x = self.fc(x)                     # [B, T', n_classes]
        return x.log_softmax(dim=-1)       # CTC expects log probabilities

    @staticmethod
    def out_len(in_len):
        """Convert input sequence length to output after CNN downsampling.

        The two stride-2 Conv2d layers downsample time by 4.
        Must match the actual CNN architecture.
        """
        return in_len // 4


if __name__ == '__main__':
    # Sanity check: dummy forward pass
    model = SpeechCRNN(n_mels=80, n_classes=29)
    x = torch.randn(2, 1, 80, 400)  # [B=2, channels=1, mels=80, time=400]
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Expected output: [2, 100, 29]  (400 // 4 = 100 time steps)")
    assert out.shape == (2, 100, 29), f"Shape mismatch: {out.shape}"
    print(f"[PASS] Model sanity check")
