import os

import torch
from torch.utils.data import DataLoader

import preprocess
import speech_model
import text

DATA_METADATA = os.path.join("data", "metadata.csv")
MODEL_PATH = "speech_crnn.pt"
EPOCHS = 30
BATCH_SIZE = 16
LEARNING_RATE = 3e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train():
    dataset = preprocess.SpeechDataset(DATA_METADATA)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=preprocess.collate_batch,
    )

    model = speech_model.SpeechCRNN(num_mel_bins=preprocess.N_MELS).to(DEVICE)
    criterion = torch.nn.CTCLoss(blank=text.BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    model.train()
    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        for feats, targets, in_lens, tgt_lens in loader:
            feats = feats.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()
            logits = model(feats)                       # (Time, Batch, Classes)
            log_probs = logits.log_softmax(dim=-1)
            out_lens = model.output_lengths(in_lens)

            loss = criterion(log_probs, targets, out_lens, tgt_lens)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg = total_loss / max(len(loader), 1)
        print(f"Epoch {epoch:3d}/{EPOCHS}  loss={avg:.4f}")

    speech_model.save_model(model, MODEL_PATH)
    print(f"Model kaydedildi: {MODEL_PATH}")


if __name__ == "__main__":
    train()
