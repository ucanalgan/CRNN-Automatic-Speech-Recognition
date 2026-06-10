import torch

import text


def greedy_decode(logits):
    # (Time, Batch, Classes) -> (Batch, Time)
    best_path = logits.argmax(dim=-1).transpose(0, 1)
    results = []
    for path in best_path.tolist():
        results.append(text.decode(path, collapse=True))
    return results
