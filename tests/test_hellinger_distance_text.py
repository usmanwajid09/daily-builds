import math,pytest
from hellinger_distance_text.hellinger_distance_text import HellingerText,hellinger_distance,hellinger_similarity,token_distribution
def test_identical(): assert hellinger_distance("a b a","a b a")==pytest.approx(0.0,abs=1e-9)
def test_disjoint(): assert hellinger_distance("a b","c d")==pytest.approx(1.0)
def test_known_dict():
    # P=(1,0) Q=(.5,.5): BC=sqrt(.5), H=sqrt(1-sqrt(.5))
    assert hellinger_distance({"a":1.0},{"a":0.5,"b":0.5})==pytest.approx(math.sqrt(1-math.sqrt(0.5)))
def test_range_symmetry():
    d=hellinger_distance("a a b c","a b b d"); assert 0<d<1
    assert d==pytest.approx(hellinger_distance("a b b d","a a b c"))
def test_similarity(): assert hellinger_similarity("a b","a b")==pytest.approx(1.0)
def test_distribution():
    p=token_distribution("a a b"); assert p=={"a":pytest.approx(2/3),"b":pytest.approx(1/3)}
    assert sum(token_distribution("a b",alpha=1.0,vocab=["a","b","c"]).values())==pytest.approx(1.0)
def test_smoothing_reduces_distance():
    assert hellinger_distance("a b","a c",alpha=1.0)<hellinger_distance("a b","a c")
def test_word_order_irrelevant(): assert hellinger_distance("a b c","c b a")==pytest.approx(0.0,abs=1e-9)
def test_rank():
    idx=HellingerText().fit(["cat dog","sun moon stars","cat bird"])
    r=idx.rank("cat dog"); assert r[0][0]==0 and r[0][1]==pytest.approx(0.0,abs=1e-9) and r[0][2]==pytest.approx(1.0)
def test_rank_sorted():
    r=HellingerText(alpha=0.1).fit(["a b c","a b","x y z"]).rank("a b")
    assert [x[1] for x in r]==sorted(x[1] for x in r)
def test_errors():
    with pytest.raises(ValueError): hellinger_distance("","")
    with pytest.raises(ValueError): hellinger_distance("a","b",alpha=-1)
    with pytest.raises(ValueError): token_distribution("!!!")
    with pytest.raises(ValueError): hellinger_distance({"a":-1},{"a":1})
    with pytest.raises(ValueError): HellingerText().fit([])
    with pytest.raises(RuntimeError): HellingerText().rank("a")
    with pytest.raises(ValueError): HellingerText().fit(["a b"]).rank("!!!")

def test_dict_unnormalised():
    assert hellinger_distance({"a":2,"b":2},{"a":1,"b":1})==pytest.approx(0.0,abs=1e-9)
def test_topk():
    assert len(HellingerText().fit(["a b","a c","x y"]).rank("a",top_k=2))==2
    with pytest.raises(ValueError): HellingerText().fit(["a"]).rank("a",top_k=0)
