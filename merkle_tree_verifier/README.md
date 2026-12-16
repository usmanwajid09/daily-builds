# merkle_tree_verifier

Merkle tree built from scratch: SHA-256 leaf/node hashing with RFC 6962
domain separation (`0x00`/`0x01` prefixes), odd levels duplicate the last
node, inclusion proofs are `{"hash", "side"}` step lists that fold back to
the published root. Any tampering with leaf, sibling, or root fails
verification. Standard library only (`hashlib`, `math`).

## Usage

```python
from merkle_tree_verifier.merkle_tree_verifier import MerkleTree, verify_proof

tree = MerkleTree(["tx-a", "tx-b", "tx-c"])
proof = tree.proof(1)
assert verify_proof("tx-b", proof, tree.root)
assert not verify_proof("tx-B", proof, tree.root)  # tampered
```

API: `MerkleTree` (`root`, `proof`, `verify_leaf`, `leaf_hash`, `height`),
`hash_leaf`, `hash_node`, `verify_proof`. Empty leaf lists, bad indices,
and malformed proofs/roots raise `ValueError`.

## Demo

```bash
python merkle_tree_verifier/demo.py
```

## Tests

```bash
python -m pytest tests/test_merkle_tree_verifier.py -v
```
