"""Tests for merkle_tree_verifier."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from merkle_tree_verifier.merkle_tree_verifier import (
    MerkleTree,
    hash_leaf,
    hash_node,
    verify_proof,
)

LEAVES = [f"record-{i}" for i in range(10)]


def test_root_is_64_hex_chars():
    tree = MerkleTree(LEAVES)
    assert len(tree.root) == 64
    int(tree.root, 16)


def test_single_leaf_root_is_leaf_hash():
    tree = MerkleTree(["only"])
    assert tree.root == hash_leaf("only").hex()
    assert tree.height == 0
    assert tree.proof(0) == []
    assert tree.verify_leaf(0)


def test_all_leaves_verify():
    tree = MerkleTree(LEAVES)
    for i, leaf in enumerate(LEAVES):
        assert verify_proof(leaf, tree.proof(i), tree.root)


def test_odd_leaf_count_verifies():
    tree = MerkleTree(LEAVES[:7])
    assert all(tree.verify_leaf(i) for i in range(7))


def test_proof_length_is_log2():
    tree = MerkleTree(LEAVES[:8])
    assert len(tree.proof(5)) == 3 == tree.expected_proof_length()
    assert tree.height == 3


def test_tampered_leaf_fails():
    tree = MerkleTree(LEAVES)
    assert not verify_proof("record-3-TAMPERED", tree.proof(3), tree.root)
    assert not tree.verify_leaf(3, data="record-999")


def test_tampered_proof_fails():
    tree = MerkleTree(LEAVES)
    proof = tree.proof(2)
    proof[0] = {"hash": hash_leaf("evil").hex(), "side": proof[0]["side"]}
    assert not verify_proof(LEAVES[2], proof, tree.root)


def test_wrong_root_fails():
    tree = MerkleTree(LEAVES)
    other = MerkleTree([leaf + "!" for leaf in LEAVES])
    assert not verify_proof(LEAVES[0], tree.proof(0), other.root)


def test_root_changes_when_leaf_changes():
    assert MerkleTree(LEAVES).root != MerkleTree(LEAVES[:-1] + ["changed"]).root


def test_bytes_and_str_leaves_equivalent():
    assert MerkleTree([b"a", b"b"]).root == MerkleTree(["a", "b"]).root


def test_domain_separation():
    # A leaf hash must not be reproducible as a node hash of its payload split.
    payload = b"x" * 64
    assert hash_leaf(payload) != hash_node(payload[:32], payload[32:])


def test_empty_leaves_rejected():
    with pytest.raises(ValueError):
        MerkleTree([])
    with pytest.raises(ValueError):
        MerkleTree("just-a-string")
    with pytest.raises(ValueError):
        MerkleTree([123])


def test_bad_index_rejected():
    tree = MerkleTree(LEAVES)
    for bad in (-1, 10, 1.5, "0"):
        with pytest.raises(ValueError):
            tree.proof(bad)


def test_malformed_proof_and_root_rejected():
    tree = MerkleTree(LEAVES)
    with pytest.raises(ValueError):
        verify_proof(LEAVES[0], [{"hash": "zz", "side": "left"}], tree.root)
    with pytest.raises(ValueError):
        verify_proof(LEAVES[0], [{"hash": tree.root, "side": "up"}], tree.root)
    with pytest.raises(ValueError):
        verify_proof(LEAVES[0], tree.proof(0), "abcd")
    with pytest.raises(ValueError):
        hash_node(b"short", b"x" * 32)
