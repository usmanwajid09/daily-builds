"""Tversky index over token sets: asymmetric generalisation of Jaccard/Dice.

T(A,B)=|A&B| / (|A&B| + alpha*|A-B| + beta*|B-A|)
alpha=beta=1 -> Jaccard; alpha=beta=0.5 -> Dice. Penalising alpha>beta
favours recall of A (query) terms, useful in search.
"""
import math, re
from collections import Counter

def tokenize(text):
    if not isinstance(text,str): raise TypeError("text must be str")
    return re.findall(r"[a-z0-9]+", text.lower())

def _set(x):
    if isinstance(x,str): return set(tokenize(x))
    try: return set(x)
    except TypeError: raise TypeError("input must be str or iterable of tokens")

def _check(alpha,beta):
    for n,v in (("alpha",alpha),("beta",beta)):
        if not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) or v<0:
            raise ValueError(f"{n} must be a finite number >= 0")
    if alpha==0 and beta==0: raise ValueError("alpha and beta cannot both be 0")

def tversky_index(a,b,alpha=1.0,beta=1.0):
    _check(alpha,beta); A,B=_set(a),_set(b)
    if not A and not B: return 1.0
    inter=len(A&B); denom=inter+alpha*len(A-B)+beta*len(B-A)
    return inter/denom if denom else 0.0

class TverskyIndex:
    """Index a corpus and rank documents against a query."""
    def __init__(self,alpha=1.0,beta=1.0):
        _check(alpha,beta); self.alpha,self.beta=float(alpha),float(beta); self.docs=[]
    def fit(self,corpus):
        if isinstance(corpus,str) or not hasattr(corpus,"__iter__"): raise TypeError("corpus must be iterable of strings")
        docs=list(corpus)
        if not docs: raise ValueError("corpus must not be empty")
        for d in docs:
            if not isinstance(d,str): raise TypeError("documents must be strings")
        self.docs=docs; self.doc_sets=[set(tokenize(d)) for d in docs]; return self
    def _require(self):
        if not self.docs: raise RuntimeError("call fit() first")
    def scores(self,query):
        self._require(); q=_set(query)
        if not q: raise ValueError("query must contain at least one token")
        return [tversky_index(q,s,self.alpha,self.beta) for s in self.doc_sets]
    def rank(self,query,top_k=None):
        s=self.scores(query)
        if top_k is not None and (not isinstance(top_k,int) or isinstance(top_k,bool) or top_k<=0):
            raise ValueError("top_k must be a positive int")
        order=sorted(range(len(s)),key=lambda i:(-s[i],i))
        if top_k: order=order[:top_k]
        return [(i,s[i],self.docs[i]) for i in order]
    def search(self,query,threshold=0.0):
        if not 0<=threshold<=1: raise ValueError("threshold must be in [0,1]")
        return [r for r in self.rank(query) if r[1]>=threshold]
    def pairwise(self):
        self._require(); n=len(self.docs)
        return [[tversky_index(self.doc_sets[i],self.doc_sets[j],self.alpha,self.beta) for j in range(n)] for i in range(n)]
