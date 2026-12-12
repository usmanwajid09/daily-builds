"""Hellinger distance ranking demo."""
import os,sys
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hellinger_distance_text.hellinger_distance_text import HellingerText,hellinger_distance,hellinger_similarity
def main():
    print("identical:",round(hellinger_distance("cat dog cat","cat dog cat"),3))
    print("disjoint:",round(hellinger_distance("cat dog","sun moon"),3))
    print("similarity similar docs:",round(hellinger_similarity("the cat sat on the mat","the cat sat on a mat"),3))
    corpus=["cats and dogs are pets","dogs bark and cats meow","stock market rises today","the cat sleeps"]
    for i,d,s,doc in HellingerText(alpha=0.1).fit(corpus).rank("cat dog pets",top_k=3):
        print(f"H={d:.3f} sim={s:.3f} [{i}] {doc}")
if __name__=="__main__": main()
