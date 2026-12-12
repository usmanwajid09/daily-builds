import pytest
from rouge_l_text.rouge_l_text import RougeL,lcs_length,lcs_sequence,rouge_l,rouge_lsum
def test_lcs(): assert lcs_length("a b c d","a x c y")==2
def test_lcs_sequence(): assert lcs_sequence("a b c d","b d")==["b","d"]
def test_identical():
    s=rouge_l("the cat sat","the cat sat"); assert s=={"precision":1.0,"recall":1.0,"f1":1.0}
def test_disjoint(): assert rouge_l("a b","c d")["f1"]==0.0
def test_known():
    # LCS=2 (a,c), ref 3 cand 3
    s=rouge_l("a b c","a x c"); assert s["precision"]==pytest.approx(2/3) and s["f1"]==pytest.approx(2/3)
def test_precision_recall_asym():
    s=rouge_l("a b c d","a b")  # R=0.5 P=1
    assert s["recall"]==0.5 and s["precision"]==1.0
    assert s["f1"]==pytest.approx(2*0.5/1.5)
def test_order_matters():
    assert rouge_l("a b c","c b a")["recall"]==pytest.approx(1/3)
def test_empty_candidate(): assert rouge_l("a b","")["f1"]==0.0
def test_beta():
    # beta>1 weights recall: short candidate -> F_beta < F1? recall low so weighted more
    assert rouge_l("a b c d","a b",beta=2.0)["f1"]<rouge_l("a b c d","a b")["f1"]
def test_lsum_reordered_sentences():
    s=rouge_lsum("the cat sat. the dog ran.","the dog ran. the cat sat.")
    assert s["f1"]==pytest.approx(1.0)
    assert rouge_l("the cat sat the dog ran","the dog ran the cat sat")["f1"]<1.0
def test_lsum_partial():
    s=rouge_lsum("a b c. d e f.","a b x. d y z.")
    assert 0<s["f1"]<1
def test_lsum_list_input():
    assert rouge_lsum(["a b","c d"],["c d","a b"])["f1"]==pytest.approx(1.0)
def test_corpus():
    avg=RougeL().score_corpus(["a b","c d"],["a b","c x"])
    assert avg["f1"]==pytest.approx(0.75)
def test_errors():
    with pytest.raises(ValueError): rouge_l("","a b")
    with pytest.raises(ValueError): rouge_l("a","a",beta=0)
    with pytest.raises(ValueError): RougeL(beta=-1)
    with pytest.raises(ValueError): RougeL().score_corpus(["a"],[])
    with pytest.raises(ValueError): rouge_lsum("","a b.")
