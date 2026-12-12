import pytest
from tversky_index_text.tversky_index_text import TverskyIndex,tokenize,tversky_index
def test_tokenize(): assert tokenize("Hello, World! 42")==["hello","world","42"]
def test_identical(): assert tversky_index("a b c","c b a")==1.0
def test_disjoint(): assert tversky_index("a b","c d")==0.0
def test_both_empty(): assert tversky_index("","")==1.0
def test_one_empty(): assert tversky_index("a","")==0.0
def test_jaccard_case(): assert tversky_index("a b c","b c d")==pytest.approx(2/4)
def test_dice_case(): assert tversky_index("a b c","b c d",0.5,0.5)==pytest.approx(2/3)
def test_asymmetry():
    # A subset of B: penalising B-A (beta) lowers score
    assert tversky_index("a b","a b c d",alpha=0.1,beta=2.0) < tversky_index("a b","a b c d",alpha=2.0,beta=0.1)
def test_set_input(): assert tversky_index({"a","b"},{"b","c"})==pytest.approx(1/3)
def test_invalid_params():
    for a,b in [(-1,1),(1,-0.5),(0,0),(float("inf"),1)]:
        with pytest.raises(ValueError): tversky_index("a","b",a,b)
def test_rank():
    idx=TverskyIndex().fit(["cat dog","cat bird fish","quantum physics"])
    r=idx.rank("cat dog"); assert r[0][0]==0 and r[0][1]==1.0 and r[-1][1]==0.0
def test_rank_topk_and_search():
    idx=TverskyIndex().fit(["a b","a c","x y"])
    assert len(idx.rank("a",top_k=2))==2
    assert [i for i,_,_ in idx.search("a b",threshold=0.5)]==[0]
def test_pairwise():
    m=TverskyIndex().fit(["a b","b c"]).pairwise()
    assert m[0][0]==1.0 and m[0][1]==m[1][0]==pytest.approx(1/3)
def test_errors():
    with pytest.raises(ValueError): TverskyIndex().fit([])
    with pytest.raises(RuntimeError): TverskyIndex().rank("a")
    idx=TverskyIndex().fit(["a b"])
    with pytest.raises(ValueError): idx.rank("!!!")
    with pytest.raises(ValueError): idx.rank("a",top_k=0)
    with pytest.raises(TypeError): tokenize(3)
