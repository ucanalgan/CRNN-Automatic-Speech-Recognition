BLANK = "-"

CHARS = [BLANK, " "] + [chr(c) for c in range(ord("a"), ord("z") + 1)] + ["'"]

char_to_idx = {ch: i for i, ch in enumerate(CHARS)}
idx_to_char = {i: ch for i, ch in enumerate(CHARS)}

BLANK_IDX = char_to_idx[BLANK]
NUM_CLASSES = len(CHARS)


def normalize_text(text):
    text = text.lower().strip()
    return "".join(ch for ch in text if ch in char_to_idx)


def encode(text):
    return [char_to_idx[ch] for ch in normalize_text(text)]


def decode(indices, collapse=True):
    if not collapse:
        return "".join(idx_to_char[i] for i in indices)

    result = []
    prev = None
    for i in indices:
        if i != prev and i != BLANK_IDX:
            result.append(idx_to_char[i])
        prev = i
    return "".join(result)
