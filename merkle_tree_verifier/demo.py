"""Demo: build a Merkle tree, prove inclusion, catch tampering."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from merkle_tree_verifier.merkle_tree_verifier import MerkleTree, verify_proof

TXS = [f"tx-{i}: alice pays bob {i * 7} coins" for i in range(8)]


def main():
    tree = MerkleTree(TXS)
    print(f"leaves={tree.leaf_count} height={tree.height} root={tree.root[:16]}...")
    proof = tree.proof(3)
    print(f"proof for leaf 3: {len(proof)} steps, verifies={verify_proof(TXS[3], proof, tree.root)}")
    tampered = TXS[3].replace("21", "2100")
    print(f"tampered leaf verifies={verify_proof(tampered, proof, tree.root)} (must be False)")
    ok = all(tree.verify_leaf(i) for i in range(len(TXS)))
    print(f"all {len(TXS)} leaves verify against root: {ok}")


if __name__ == "__main__":
    main()
