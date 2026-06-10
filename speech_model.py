import torch
import torch.nn as nn
import torch.nn.functional as F

import text


class SpeechCRNN(nn.Module):
    def __init__(self, num_mel_bins=80, num_classes=text.NUM_CLASSES,
                 lstm_hidden=256, num_lstm_layers=2):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
        self.bn2 = nn.BatchNorm2d(64)

        # Frekans eksenini 4 kat küçültür, zaman çözünürlüğünü korur
        self.pool = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))

        downsampled_freq = num_mel_bins // 4
        cnn_output_features = 64 * downsampled_freq

        self.lstm = nn.LSTM(
            input_size=cnn_output_features,
            hidden_size=lstm_hidden,
            num_layers=num_lstm_layers,
            bidirectional=True,
            batch_first=True,
            dropout=0.2 if num_lstm_layers > 1 else 0.0,
        )

        self.classifier = nn.Linear(lstm_hidden * 2, num_classes)

    def forward(self, x):
        # x: (Batch, 1, Frequency, Time)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)

        # (Batch, Channels, F_dim, T_dim) -> (Batch, Time, Channels, Frequency)
        batch_size, channels, f_dim, t_dim = x.size()
        x = x.permute(0, 3, 1, 2).contiguous()
        x = x.view(batch_size, t_dim, channels * f_dim)

        x, _ = self.lstm(x)                  # (Batch, Time, hidden*2)
        logits = self.classifier(x)          # (Batch, Time, num_classes)

        # CTC loss için: (Time, Batch, Classes)
        logits = logits.permute(1, 0, 2)
        return logits

    def output_lengths(self, input_lengths):
        """
        Pooling zaman eksenini değiştirmediği için (kernel=(2,1)) çıkış
        uzunlukları giriş uzunluklarına eşittir. Mimari değişirse burada
        ölçeklenir.
        """
        return input_lengths


def save_model(model, path):
    """Model ağırlıklarını diske kaydeder."""
    torch.save(model.state_dict(), path)


def load_model(path, device="cpu", **kwargs):
    """Kaydedilmiş model ağırlıklarını yükler ve modeli döndürür."""
    model = SpeechCRNN(**kwargs)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model


if __name__ == "__main__":
    batch_size = 4
    mel_channels = 80
    time_frames = 300

    model = SpeechCRNN(num_mel_bins=mel_channels)
    dummy_input = torch.randn(batch_size, 1, mel_channels, time_frames)
    output_logits = model(dummy_input)

    print("--- Pipeline Tensor Audit Trace ---")
    print(f"Giris vektoru  : {list(dummy_input.shape)}")
    print(f"CTC logit cikti: {list(output_logits.shape)}")
    print(f"Sinif sayisi   : {text.NUM_CLASSES}")
