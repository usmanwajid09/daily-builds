"""Merkle tree with inclusion proofs and tamper detection.

Leaves are hashed with a 0x00 domain-separation prefix and internal
nodes with 0x01 (as in RFC 6962), which prevents second-preimage
attacks that reinterpret a leaf as an internal node. When a level has
an odd number of nodes the last node is duplicated (Bitcoin style).

An inclusion proof is a list of ``{"hash": <hex>, "side": "left"|"right"}``
entries, one per tree level, giving the sibling hash and which side of
the running hash it sits on. Folding the leaf hash through the proof
must reproduce the published root; any tampering with the leaf, a
sibling, or the root makes verification fail.
"""

from __future__ import annotations

import hashlib
import math

__all__ = ["MerkleTree", "hash_leaf", "hash_node", "verify_proof"]


def _to_bytes(data, what="data"):
    if isinstance(data, str):
        return data.encode("utf-8")
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    raise ValueError(f"{what} must be str or bytes, got {type(data).__name__}")


def hash_leaf(data) -> bytes:
    """Hash a leaf payload (str or bytes) -> 32-byte digest."""
    return hashlib.sha256(b"\x00" + _to_bytes(data, "leaf data")).digest()


def hash_node(left: bytes, right: bytes) -> bytes:
    """Hash two child digests into their parent digest."""
    for name, child in (("left", left), ("right", right)):
        if not isinstance(child, (bytes, bytearray)) or len(child) != 32:
            raise ValueError(f"{name} child must be a 32-byte digest")
    return hashlib.sha256(b"\x01" + bytes(left) + bytes(right)).digest()


def _check_index(index, count):
    if isinstance(index, bool) or not isinstance(index, int):
        raise ValueError(f"index must be an int, got {type(index).__name__}")
    if not 0 <= index < count:
        raise ValueError(f"index {index} out of range for {count} leaves")


def verify_proof(data, proof, root) -> bool:
    """Return True iff ``proof`` shows ``data`` is in the tree with ``root``.

    ``root`` may be a hex string or 32 raw bytes. Malformed proofs or
    roots raise ValueError; a well-formed but wrong proof returns False.
    """
    if isinstance(root, str):
        try:
            root_bytes = bytes.fromhex(root)
        except ValueError:
            raise ValueError("root hex string is not valid hexadecimal") from None
    elif isinstance(root, (bytes, bytearray)):
        root_bytes = bytes(root)
    else:
        raise ValueError(f"root must be hex str or bytes, got {type(root).__name__}")
    if len(root_bytes) != 32:
        raise ValueError(f"root must be 32 bytes, got {len(root_bytes)}")
    if not isinstance(proof, (list, tuple)):
        raise ValueError("proof must be a list of {'hash', 'side'} entries")

    current = hash_leaf(data)
    for step, entry in enumerate(proof):
        if not isinstance(entry, dict) or "hash" not in entry or "side" not in entry:
            raise ValueError(f"proof[{step}] must be a dict with 'hash' and 'side'")
        side = entry["side"]
        if side not in ("left", "right"):
            raise ValueError(f"proof[{step}]['side'] must be 'left' or 'right', got {side!r}")
        sibling_hex = entry["hash"]
        if isinstance(sibling_hex, (bytes, bytearray)):
            sibling = bytes(sibling_hex)
        elif isinstance(sibling_hex, str):
            try:
                sibling = bytes.fromhex(sibling_hex)
            except ValueError:
                raise ValueError(f"proof[{step}]['hash'] is not valid hexadecimal") from None
        else:
            raise ValueError(f"proof[{step}]['hash'] must be hex str or bytes")
        if len(sibling) != 32:
            raise ValueError(f"proof[{step}]['hash'] must be 32 bytes, got {len(sibling)}")
        current = hash_node(sibling, current) if side == "left" else hash_node(current, sibling)
    return current == root_bytes


class MerkleTree:
    """A Merkle tree over a fixed list of leaf payloads (str/bytes)."""

    def __init__(self, leaves):
        if isinstance(leaves, (str, bytes, bytearray)):
            raise ValueError("leaves must be a sequence of items, not a single str/bytes")
        try:
            items = list(leaves)
        except TypeError:
            raise ValueError("leaves must be an iterable of str/bytes items") from None
        if not items:
            raise ValueError("leaves must contain at least one item")
        self._leaves = [_to_bytes(item, f"leaves[{i}]") for i, item in enumerate(items)]
        level = [hash_leaf(item) for item in self._leaves]
        self._levels = [level]
        while len(level) > 1:
            if len(level) % 2:
                level = level + [level[-1]]  # duplicate last node on odd levels
            level = [hash_node(level[i], level[i + 1]) for i in range(0, len(level), 2)]
            self._levels.append(level)

    def __len__(self):
        return len(self._leaves)

    @property
    def leaf_count(self) -> int:
        return len(self._leaves)

    @property
    def height(self) -> int:
        """Number of levels above the leaves (0 for a single-leaf tree)."""
        return len(self._levels) - 1

    @property
    def root_bytes(self) -> bytes:
        return self._levels[-1][0]

    @property
    def root(self) -> str:
        """Hex-encoded Merkle root."""
        return self.root_bytes.hex()

    def leaf_hash(self, index) -> str:
        _check_index(index, len(self._leaves))
        return self._levels[0][index].hex()

    def proof(self, index):
        """Inclusion proof for leaf ``index`` (list of hash/side dicts)."""
        _check_index(index, len(self._leaves))
        entries = []
        idx = index
        for level in self._levels[:-1]:
            padded = level + [level[-1]] if len(level) % 2 else level
            sibling = idx ^ 1
            entries.append({
                "hash": padded[sibling].hex(),
                "side": "left" if sibling < idx else "right",
            })
            idx //= 2
        return entries

    def verify_leaf(self, index, data=None) -> bool:
        """Verify leaf ``index`` against this tree's root.

        With ``data`` given, checks that payload (tamper detection);
        otherwise checks the stored leaf.
        """
        _check_index(index, len(self._leaves))
        payload = self._leaves[index] if data is None else data
        return verify_proof(payload, self.proof(index), self.root)

    def expected_proof_length(self) -> int:
        return math.ceil(math.log2(len(self._leaves))) if len(self._leaves) > 1 else 0
