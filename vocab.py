import re

# Character-level vocabulary: 29 classes total
# index 0   -> <blank> (reserved for CTC)
# index 1   -> ' ' (space)
# index 2   -> "'" (apostrophe)
# index 3..28 -> a..z

BLANK = 0
SPACE = 1
APOSTROPHE = 2

CHAR_TO_IDX = {
    '<blank>': BLANK,
    ' ': SPACE,
    "'": APOSTROPHE,
}

# Add a-z
for i, c in enumerate('abcdefghijklmnopqrstuvwxyz'):
    CHAR_TO_IDX[c] = i + 3

IDX_TO_CHAR = {v: k for k, v in CHAR_TO_IDX.items()}


def encode(text: str) -> list:
    """Encode text to character indices. Lowercase, drop unknown chars."""
    text = text.lower()
    result = []
    for char in text:
        if char in CHAR_TO_IDX:
            result.append(CHAR_TO_IDX[char])
    return result


def decode(indices: list) -> str:
    """Decode character indices back to text."""
    text = ''
    for idx in indices:
        if idx in IDX_TO_CHAR:
            text += IDX_TO_CHAR[idx]
    return text


if __name__ == '__main__':
    # Sanity check
    test_text = "hello world"
    encoded = encode(test_text)
    decoded = decode(encoded)
    print(f"Original: {test_text}")
    print(f"Encoded: {encoded}")
    print(f"Decoded: {decoded}")
    assert decoded == test_text, f"Mismatch: {decoded} != {test_text}"
    print(f"[PASS] Vocab sanity check")
