import os

import torch
from torch.utils.data import DataLoader

import decode
import preprocess
import speech_model
import text

TEST_METADATA = os.path.join("data_test", "metadata.csv")
MODEL_PATH = "speech_crnn.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def char_error_rate(reference, hypothesis):
    """Karakter düzeyi Levenshtein mesafesi / referans uzunluğu."""
    r, h = list(reference), list(hypothesis)
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(r)][len(h)] / max(len(r), 1)


@torch.no_grad()
def evaluate():
    dataset = preprocess.SpeechDataset(TEST_METADATA)
    loader = DataLoader(
        dataset, batch_size=8, shuffle=False, collate_fn=preprocess.collate_batch
    )
    model = speech_model.load_model(
        MODEL_PATH, device=DEVICE, num_mel_bins=preprocess.N_MELS
    )

    total_cer, count = 0.0, 0
    for feats, targets, _in_lens, tgt_lens in loader:
        feats = feats.to(DEVICE)
        logits = model(feats)
        hyps = decode.greedy_decode(logits)

        offset = 0
        for hyp, tlen in zip(hyps, tgt_lens.tolist()):
            ref_idx = targets[offset:offset + tlen].tolist()
            offset += tlen
            ref = text.decode(ref_idx, collapse=False)
            total_cer += char_error_rate(ref, hyp)
            count += 1

    print(f"Ortalama CER: {total_cer / max(count, 1):.4f}  ({count} örnek)")


if __name__ == "__main__":
    evaluate()
