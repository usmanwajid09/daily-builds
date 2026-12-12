"""Wu-Palmer similarity over a taxonomy tree.

sim(a,b)=2*depth(LCS)/(depth(a)+depth(b)), depth(root)=1, LCS = lowest
common subsumer (deepest common ancestor). Built-in animal/vehicle/etc
taxonomy plus custom parent-map support with cycle detection.
"""
DEFAULT_PARENTS={
 "entity":None,"animal":"entity","plant":"entity","artifact":"entity",
 "mammal":"animal","bird":"animal","fish":"animal","reptile":"animal",
 "dog":"mammal","cat":"mammal","horse":"mammal","whale":"mammal",
 "eagle":"bird","penguin":"bird","salmon":"fish","shark":"fish","snake":"reptile",
 "tree":"plant","flower":"plant","oak":"tree","rose":"flower",
 "vehicle":"artifact","tool":"artifact","car":"vehicle","bicycle":"vehicle","hammer":"tool",
}
class Taxonomy:
    def __init__(self,parents=None):
        parents=dict(DEFAULT_PARENTS if parents is None else parents)
        if not parents: raise ValueError("taxonomy must not be empty")
        for node,par in parents.items():
            if not isinstance(node,str) or not node: raise ValueError("node names must be non-empty strings")
            if par is not None and par not in parents: raise ValueError(f"parent {par!r} of {node!r} not in taxonomy")
        roots=[n for n,p in parents.items() if p is None]
        if len(roots)!=1: raise ValueError(f"taxonomy must have exactly one root, got {roots}")
        self.parents=parents; self.root=roots[0]; self._depth={}
        for n in parents: self.depth(n)  # also detects cycles
    def __contains__(self,n): return n in self.parents
    def __len__(self): return len(self.parents)
    def _check(self,n):
        if n not in self.parents: raise KeyError(f"unknown concept: {n!r}")
    def ancestors(self,node):
        """[node, parent, ..., root]"""
        self._check(node); out=[]; seen=set(); cur=node
        while cur is not None:
            if cur in seen: raise ValueError(f"cycle detected at {cur!r}")
            seen.add(cur); out.append(cur); cur=self.parents[cur]
        return out
    def depth(self,node):
        self._check(node)
        if node not in self._depth: self._depth[node]=len(self.ancestors(node))
        return self._depth[node]
    def lcs(self,a,b):
        anc_b=set(self.ancestors(b))
        for n in self.ancestors(a):  # deepest first
            if n in anc_b: return n
        return self.root  # unreachable in single-root tree
    def similarity(self,a,b):
        c=self.lcs(a,b)
        return 2*self.depth(c)/(self.depth(a)+self.depth(b))
    def distance(self,a,b): return 1.0-self.similarity(a,b)
    def most_similar(self,concept,candidates=None,top_k=3):
        self._check(concept)
        if not isinstance(top_k,int) or isinstance(top_k,bool) or top_k<=0: raise ValueError("top_k must be positive int")
        cands=list(self.parents) if candidates is None else list(candidates)
        scored=sorted(((c,self.similarity(concept,c)) for c in cands if c!=concept),
                      key=lambda t:(-t[1],t[0]))
        return scored[:top_k]
    def children(self,node):
        self._check(node); return sorted(n for n,p in self.parents.items() if p==node)
    def path(self,a,b):
        """Path a -> ... -> LCS -> ... -> b"""
        c=self.lcs(a,b)
        up=self.ancestors(a); up=up[:up.index(c)+1]
        down=self.ancestors(b); down=down[:down.index(c)][::-1]
        return up+down

_DEFAULT=Taxonomy()
def wu_palmer(a,b,taxonomy=None):
    return (taxonomy or _DEFAULT).similarity(a,b)
