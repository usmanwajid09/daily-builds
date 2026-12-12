"""Wu-Palmer over built-in taxonomy + a custom one."""
import os,sys
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wu_palmer_similarity.wu_palmer_similarity import Taxonomy,wu_palmer
def main():
    for a,b in [("dog","cat"),("dog","eagle"),("dog","car"),("oak","rose")]:
        print(f"{a} vs {b}: {wu_palmer(a,b):.3f}")
    tax=Taxonomy()
    print("LCS(dog,eagle):",tax.lcs("dog","eagle"),"| path:", " -> ".join(tax.path("dog","eagle")))
    print("most similar to dog:",[(c,round(s,3)) for c,s in tax.most_similar("dog")])
    custom=Taxonomy({"thing":None,"food":"thing","fruit":"food","apple":"fruit","pear":"fruit"})
    print("custom apple/pear:",round(custom.similarity("apple","pear"),3))
if __name__=="__main__": main()
