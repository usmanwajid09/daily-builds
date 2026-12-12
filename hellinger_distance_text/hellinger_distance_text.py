"""Hellinger distance between token distributions.

H(P,Q)= (1/sqrt2)*sqrt(sum (sqrt(p_i)-sqrt(q_i))^2 ) in [0,1];
equivalently sqrt(1 - Bhattacharyya coefficient). Similarity = 1-H.
Optional add-alpha smoothing.
"""
import math,re
from collections import Counter

def tokenize(text):
    if not isinstance(text,str): raise TypeError("text must be str")
    return re.findall(r"[a-z0-9]+",text.lower())

def token_distribution(text,alpha=0.0,vocab=None):
    if alpha<0 or not math.isfinite(alpha): raise ValueError("alpha must be finite and >= 0")
    counts=Counter(tokenize(text))
    if vocab is None:
        if not counts: raise ValueError("text contains no tokens")
        vocab=sorted(counts)
    else:
        vocab=list(vocab)
        if not vocab: raise ValueError("vocab must not be empty")
    total=sum(counts.get(v,0) for v in vocab)+alpha*len(vocab)
    if total==0: raise ValueError("no tokens from vocab in text (use alpha>0)")
    return {v:(counts.get(v,0)+alpha)/total for v in vocab}

def _as_dist(x,alpha,vocab):
    if isinstance(x,str): return token_distribution(x,alpha,vocab)
    if isinstance(x,dict):
        if not x: raise ValueError("distribution must not be empty")
        if any((not isinstance(v,(int,float))) or v<0 or not math.isfinite(v) for v in x.values()):
            raise ValueError("probabilities must be finite and >= 0")
        s=sum(x.values())
        if s<=0: raise ValueError("distribution must have positive mass")
        return {k:v/s for k,v in x.items()}
    raise TypeError("input must be str or dict distribution")

def hellinger_distance(a,b,alpha=0.0):
    if alpha<0 or not math.isfinite(alpha): raise ValueError("alpha must be finite and >= 0")
    # shared vocab so smoothing is comparable
    vocab=None
    if isinstance(a,str) and isinstance(b,str):
        vocab=sorted(set(tokenize(a))|set(tokenize(b)))
        if not vocab: raise ValueError("both texts contain no tokens")
    P,Q=_as_dist(a,alpha,vocab),_as_dist(b,alpha,vocab)
    keys=set(P)|set(Q)
    return math.sqrt(max(0.0,1.0-sum(math.sqrt(P.get(k,0)*Q.get(k,0)) for k in keys)))

def hellinger_similarity(a,b,alpha=0.0): return 1.0-hellinger_distance(a,b,alpha)

class HellingerText:
    def __init__(self,alpha=0.0):
        if alpha<0 or not math.isfinite(alpha): raise ValueError("alpha must be finite and >= 0")
        self.alpha=float(alpha); self.docs=[]
    def fit(self,corpus):
        if isinstance(corpus,str) or not hasattr(corpus,"__iter__"): raise TypeError("corpus must be iterable of strings")
        docs=list(corpus)
        if not docs: raise ValueError("corpus must not be empty")
        if any(not isinstance(d,str) or not tokenize(d) for d in docs): raise ValueError("documents must be strings with tokens")
        self.docs=docs; return self
    def distances(self,query):
        if not self.docs: raise RuntimeError("call fit() first")
        if not isinstance(query,str) or not tokenize(query): raise ValueError("query must contain tokens")
        return [hellinger_distance(query,d,self.alpha) for d in self.docs]
    def rank(self,query,top_k=None):
        d=self.distances(query)
        if top_k is not None and (not isinstance(top_k,int) or isinstance(top_k,bool) or top_k<=0):
            raise ValueError("top_k must be a positive int")
        order=sorted(range(len(d)),key=lambda i:(d[i],i))
        if top_k: order=order[:top_k]
        return [(i,d[i],1-d[i],self.docs[i]) for i in order]  # idx, distance, similarity, doc
