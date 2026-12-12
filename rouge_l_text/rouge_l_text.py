"""ROUGE-L: LCS-based summarisation metric, plus ROUGE-Lsum.

ROUGE-L: R=LCS/|ref|, P=LCS/|cand|, F1 harmonic mean (beta=1 default,
F_beta supported). ROUGE-Lsum: union of per-sentence LCS matches
(approximated via matched-token union using DP backtracking), as in
the original ROUGE package / HF evaluate.
"""
import re

def tokenize(text):
    if not isinstance(text,str): raise TypeError("text must be str")
    return re.findall(r"[a-z0-9]+",text.lower())

def _toks(x):
    if isinstance(x,str): return tokenize(x)
    try:
        t=list(x)
    except TypeError: raise TypeError("input must be str or iterable of tokens")
    if any(not isinstance(v,str) for v in t): raise TypeError("tokens must be strings")
    return t

def _dp(a,b):
    dp=[[0]*(len(b)+1) for _ in range(len(a)+1)]
    for i in range(1,len(a)+1):
        for j in range(1,len(b)+1):
            dp[i][j]=dp[i-1][j-1]+1 if a[i-1]==b[j-1] else max(dp[i-1][j],dp[i][j-1])
    return dp

def lcs_length(a,b):
    A,B=_toks(a),_toks(b); return _dp(A,B)[len(A)][len(B)]

def lcs_sequence(a,b):
    A,B=_toks(a),_toks(b); dp=_dp(A,B); i,j=len(A),len(B); out=[]
    while i>0 and j>0:
        if A[i-1]==B[j-1]: out.append(A[i-1]); i-=1; j-=1
        elif dp[i-1][j]>=dp[i][j-1]: i-=1
        else: j-=1
    return out[::-1]

def _prf(overlap,n_ref,n_cand,beta):
    if beta<=0: raise ValueError("beta must be > 0")
    r=overlap/n_ref if n_ref else 0.0; p=overlap/n_cand if n_cand else 0.0
    f=(1+beta**2)*p*r/(beta**2*p+r) if (p+r)>0 else 0.0
    return {"precision":p,"recall":r,"f1":f}

def rouge_l(reference,candidate,beta=1.0):
    R,C=_toks(reference),_toks(candidate)
    if not R: raise ValueError("reference must contain tokens")
    if not C: return {"precision":0.0,"recall":0.0,"f1":0.0}
    return _prf(lcs_length(R,C),len(R),len(C),beta)

def _sentences(text):
    if isinstance(text,(list,tuple)): return [_toks(s) for s in text]
    if not isinstance(text,str): raise TypeError("text must be str or list of sentences")
    parts=re.split(r"[.!?\n]+",text)
    return [tokenize(p) for p in parts if tokenize(p)]

def rouge_lsum(reference,candidate,beta=1.0):
    ref_s,cand_s=_sentences(reference),_sentences(candidate)
    if not ref_s or not any(ref_s): raise ValueError("reference must contain tokens")
    if not cand_s or not any(cand_s): return {"precision":0.0,"recall":0.0,"f1":0.0}
    # union LCS: ref tokens matched by any candidate sentence (by position)
    matched_ref=set(); matched_cand=set()
    # offset maps for candidate positions
    cand_offsets=[]; off=0
    for s in cand_s: cand_offsets.append(off); off+=len(s)
    ref_offsets=[]; off=0
    for s in ref_s: ref_offsets.append(off); off+=len(s)
    for ri,rs in enumerate(ref_s):
        for ci,cs in enumerate(cand_s):
            # backtrack LCS to get matched positions
            dp=_dp(rs,cs); i,j=len(rs),len(cs)
            while i>0 and j>0:
                if rs[i-1]==cs[j-1]:
                    matched_ref.add(ref_offsets[ri]+i-1); matched_cand.add(cand_offsets[ci]+j-1); i-=1; j-=1
                elif dp[i-1][j]>=dp[i][j-1]: i-=1
                else: j-=1
    n_ref=sum(len(s) for s in ref_s); n_cand=sum(len(s) for s in cand_s)
    # standard Lsum uses union counts separately for P and R
    r=len(matched_ref)/n_ref; p=len(matched_cand)/n_cand
    if beta<=0: raise ValueError("beta must be > 0")
    f=(1+beta**2)*p*r/(beta**2*p+r) if (p+r)>0 else 0.0
    return {"precision":p,"recall":r,"f1":f}

class RougeL:
    def __init__(self,beta=1.0):
        if beta<=0: raise ValueError("beta must be > 0")
        self.beta=beta
    def score(self,reference,candidate): return rouge_l(reference,candidate,self.beta)
    def score_lsum(self,reference,candidate): return rouge_lsum(reference,candidate,self.beta)
    def score_corpus(self,references,candidates):
        refs,cands=list(references),list(candidates)
        if not refs or len(refs)!=len(cands): raise ValueError("references/candidates must be non-empty and equal length")
        scores=[self.score(r,c) for r,c in zip(refs,cands)]
        return {k:sum(s[k] for s in scores)/len(scores) for k in scores[0]}
