"""ROUGE-L / ROUGE-Lsum demo."""
import os,sys
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rouge_l_text.rouge_l_text import RougeL,lcs_sequence,rouge_l,rouge_lsum
def main():
    ref="the cat sat on the mat"; cand="the cat was on the mat"
    print("LCS:",lcs_sequence(ref,cand))
    print("ROUGE-L:",{k:round(v,3) for k,v in rouge_l(ref,cand).items()})
    print("ROUGE-Lsum:",{k:round(v,3) for k,v in rouge_lsum("the cat sat. the dog ran.","the dog ran. the cat sat.").items()})
    print("corpus avg:",{k:round(v,3) for k,v in RougeL().score_corpus([ref,"a b c"],[cand,"a x c"]).items()})
if __name__=="__main__": main()
