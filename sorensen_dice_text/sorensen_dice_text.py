"""Sorensen-Dice coefficient for text: token-set and character-bigram variants.

Dice(A,B)=2|A&B|/(|A|+|B|). Bigram variant (on characters, whitespace
removed optionally) is robust to typos / word order, classic for fuzzy
string matching.
"""
import re

def tokenize(text):
    if not isinstance(text,str): raise TypeError("text must be str")
    return re.findall(r"[a-z0-9]+",text.lower())

def _tokens(x):
    if isinstance(x,str): return set(tokenize(x))
    try: return set(x)
    except TypeError: raise TypeError("input must be str or iterable")

def bigrams(text,strip_space=True):
    if not isinstance(text,str): raise TypeError("text must be str")
    s=text.lower()
    if strip_space: s=re.sub(r"\s+","",s)
    return {s[i:i+2] for i in range(len(s)-1)}

def dice_coefficient(a,b,mode="token"):
    if mode not in ("token","bigram"): raise ValueError("mode must be 'token' or 'bigram'")
    if mode=="bigram":
        if not isinstance(a,str) or not isinstance(b,str): raise TypeError("bigram mode needs strings")
        A,B=bigrams(a),bigrams(b)
        # single-char strings have no bigrams: fall back to equality
        if not A and not B: return 1.0 if a.lower()==b.lower() else 0.0
    else:
        A,B=_tokens(a),_tokens(b)
    if not A and not B: return 1.0
    if not A or not B: return 0.0
    return 2*len(A&B)/(len(A)+len(B))

class SorensenDice:
    def __init__(self,mode="token"):
        if mode not in ("token","bigram"): raise ValueError("mode must be 'token' or 'bigram'")
        self.mode=mode; self.docs=[]
    def fit(self,corpus):
        if isinstance(corpus,str) or not hasattr(corpus,"__iter__"): raise TypeError("corpus must be iterable of strings")
        docs=list(corpus)
        if not docs: raise ValueError("corpus must not be empty")
        if any(not isinstance(d,str) for d in docs): raise TypeError("documents must be strings")
        self.docs=docs; return self
    def scores(self,query):
        if not self.docs: raise RuntimeError("call fit() first")
        if not isinstance(query,str) or not query.strip(): raise ValueError("query must be non-empty string")
        return [dice_coefficient(query,d,self.mode) for d in self.docs]
    def rank(self,query,top_k=None):
        s=self.scores(query)
        if top_k is not None and (not isinstance(top_k,int) or isinstance(top_k,bool) or top_k<=0):
            raise ValueError("top_k must be a positive int")
        order=sorted(range(len(s)),key=lambda i:(-s[i],i))
        if top_k: order=order[:top_k]
        return [(i,s[i],self.docs[i]) for i in order]
    def best_match(self,query):
        return self.rank(query,top_k=1)[0]
