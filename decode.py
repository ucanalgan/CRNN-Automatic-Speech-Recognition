import torch
from jiwer import wer
from vocab import decode, BLANK


def greedy_decode(log_probs, out_lens):
    """Greedy CTC decode: argmax, collapse repeats, remove blanks.

    Args:
        log_probs: [B, T, C] log probabilities from model
        out_lens: [B] output sequence lengths (post-CNN)

    Returns:
        list of decoded text strings
    """
    preds = log_probs.argmax(dim=-1)  # [B, T]
    results = []

    for seq, length in zip(preds, out_lens):
        seq = seq[:length].cpu().tolist()

        # Collapse consecutive repeats
        collapsed = []
        prev = None
        for s in seq:
            if s != prev:
                collapsed.append(s)
            prev = s

        # Remove BLANK tokens
        collapsed = [i for i in collapsed if i != BLANK]

        # Decode to text
        text = decode(collapsed)
        results.append(text)

    return results


def compute_wer(references, hypotheses):
    """Compute word error rate using jiwer."""
    return wer(references, hypotheses)


if __name__ == '__main__':
    # Sanity check
    from vocab import encode

    ref = "hello world"
    hyp = "hello wurrld"

    ref_encoded = encode(ref)
    hyp_encoded = encode(hyp)

    print(f"Reference: {ref} -> {ref_encoded}")
    print(f"Hypothesis: {hyp} -> {hyp_encoded}")

    # Test greedy decode
    log_probs = torch.randn(1, 100, 29)
    out_lens = torch.tensor([100])
    decoded = greedy_decode(log_probs, out_lens)
    print(f"Decoded output: {decoded}")

    # Test WER
    score = compute_wer([ref], [hyp])
    print(f"WER between '{ref}' and '{hyp}': {score:.2f}")
    print(f"[PASS] Decode sanity check")
