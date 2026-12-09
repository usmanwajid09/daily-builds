"""Demo: infer sunny/rainy weather from walk/shop/clean activities.

The classic Wikipedia Viterbi example.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from viterbi_decoder.viterbi import HMM

STATES = ["Rainy", "Sunny"]
START = {"Rainy": 0.6, "Sunny": 0.4}
TRANS = {"Rainy": {"Rainy": 0.7, "Sunny": 0.3},
         "Sunny": {"Rainy": 0.4, "Sunny": 0.6}}
EMIT = {"Rainy": {"walk": 0.1, "shop": 0.4, "clean": 0.5},
        "Sunny": {"walk": 0.6, "shop": 0.3, "clean": 0.1}}
OBSERVATIONS = ["walk", "shop", "clean"]


def main():
    hmm = HMM(STATES, START, TRANS, EMIT)
    path, log_prob, prob = hmm.decode(OBSERVATIONS)
    print("observations:", OBSERVATIONS)
    print("best path:   ", path)
    print(f"log prob: {log_prob:.4f}  prob: {prob:.4f}")
    return path, log_prob, prob


if __name__ == "__main__":
    main()
