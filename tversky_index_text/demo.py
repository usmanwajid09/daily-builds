"""Rank docs with asymmetric Tversky (penalise missing query terms more)."""
import os,sys
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tversky_index_text.tversky_index_text import TverskyIndex,tversky_index
def main():
    corpus=["the quick brown fox jumps","quick brown dog sleeps","machine learning models learn from data",
            "deep learning neural networks","the fox and the dog play"]
    idx=TverskyIndex(alpha=2.0,beta=0.5).fit(corpus)
    print("Jaccard(fox doc, dog doc):",round(tversky_index(corpus[0],corpus[1]),3))
    for i,s,d in idx.rank("quick brown fox",top_k=3): print(f"{s:.3f} [{i}] {d}")
if __name__=="__main__": main()
