"""Move-to-front (MTF) transform, the stage between BWT and entropy coding.

Keep an ordered alphabet list. For each input symbol, output its
current index in the list, then move it to the front. Locally
repetitive data (exactly what Burrows-Wheeler output looks like)
turns into runs of small indices and zeros, which Huffman or
arithmetic coding then compresses hard. Decoding replays the same
list updates, so it needs only the indices and the initial alphabet.
"""

from collections import Counter
import math


def _validate_alphabet(alphabet):
    if isinstance(alphabet, (str, bytes, bytearray)):
        items = list(alphabet)
    elif isinstance(alphabet, (list, tuple)):
        items = list(alphabet)
    else:
        raise ValueError("alphabet must be a string, bytes, list or tuple")
    if not items:
        raise ValueError("alphabet must not be empty")
    seen = set()
    for item in items:
        try:
            duplicate = item in seen
        except TypeError:
            raise ValueError(f"alphabet symbols must be hashable, got {item!r}")
        if duplicate:
            raise ValueError(f"alphabet contains duplicate symbol {item!r}")
        seen.add(item)
    return items


def mtf_encode(data, alphabet=None):
    """Encode bytes (or a list of symbols) to a list of indices.

    ``alphabet`` defaults to all 256 byte values for bytes input;
    for list input it is required. Symbols missing from the alphabet
    raise ``ValueError``.
    """
    if isinstance(data, (bytes, bytearray)):
        symbols = list(bytes(data))
        table = _validate_alphabet(alphabet) if alphabet is not None else list(range(256))
    elif isinstance(data, (list, tuple)):
        symbols = list(data)
        if alphabet is None:
            raise ValueError("alphabet is required when encoding a list of symbols")
        table = _validate_alphabet(alphabet)
    else:
        raise ValueError(f"data must be bytes or a list, got {type(data).__name__}")
    indices = []
    for i, symbol in enumerate(symbols):
        try:
            index = table.index(symbol)
        except ValueError:
            raise ValueError(f"data[{i}]={symbol!r} is not in the alphabet")
        indices.append(index)
        table.insert(0, table.pop(index))
    return indices


def mtf_decode(indices, alphabet=None):
    """Inverse of :func:`mtf_encode`.

    With no ``alphabet`` the 256-byte alphabet is assumed and bytes
    are returned; with an alphabet, a list of symbols (or a string,
    if the alphabet was a string) is returned.
    """
    if isinstance(indices, (str, bytes)) or not isinstance(indices, (list, tuple)):
        raise ValueError("indices must be a list or tuple of integers")
    as_bytes = alphabet is None
    table = list(range(256)) if as_bytes else _validate_alphabet(alphabet)
    out = []
    for i, index in enumerate(indices):
        if not isinstance(index, int) or isinstance(index, bool):
            raise ValueError(f"indices[{i}] must be an integer, got {index!r}")
        if not 0 <= index < len(table):
            raise ValueError(
                f"indices[{i}]={index} outside alphabet of size {len(table)}")
        symbol = table.pop(index)
        out.append(symbol)
        table.insert(0, symbol)
    if as_bytes:
        return bytes(out)
    if isinstance(alphabet, str):
        return "".join(out)
    return out


def encode_text(text):
    """Encode a string; return ``(indices, alphabet)`` for decoding."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    alphabet = "".join(sorted(set(text)))
    if not text:
        return [], ""
    return mtf_encode(list(text), list(alphabet)), alphabet


def decode_text(indices, alphabet):
    """Inverse of :func:`encode_text`."""
    if not isinstance(alphabet, str):
        raise ValueError(f"alphabet must be a string, got {type(alphabet).__name__}")
    if not alphabet:
        if indices:
            raise ValueError("indices given but alphabet is empty")
        return ""
    return mtf_decode(indices, alphabet)


def analyze(data):
    """Index statistics for bytes input: zeros, mean, entropy."""
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError(f"data must be bytes, got {type(data).__name__}")
    data = bytes(data)
    indices = mtf_encode(data)
    if not indices:
        return {"count": 0, "indices": [], "zero_fraction": 0.0,
                "mean_index": 0.0, "max_index": 0, "entropy_bits": 0.0,
                "round_trip_ok": True}
    counts = Counter(indices)
    entropy = -sum((c / len(indices)) * math.log2(c / len(indices))
                   for c in counts.values())
    return {
        "count": len(indices),
        "indices": indices,
        "zero_fraction": counts.get(0, 0) / len(indices),
        "mean_index": sum(indices) / len(indices),
        "max_index": max(indices),
        "entropy_bits": entropy,
        "round_trip_ok": mtf_decode(indices) == data,
    }
