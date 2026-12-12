import pytest
from sorensen_dice_text.sorensen_dice_text import SorensenDice,bigrams,dice_coefficient,tokenize
def test_tokenize(): assert tokenize("A b! C2")==["a","b","c2"]
def test_identical(): assert dice_coefficient("a b c","c a b")==1.0
def test_disjoint(): assert dice_coefficient("a b","c d")==0.0
def test_known(): assert dice_coefficient("a b c","b c d")==pytest.approx(4/6)
def test_empty():
    assert dice_coefficient("","")==1.0 and dice_coefficient("a","")==0.0
def test_bigrams(): assert bigrams("night")=={"ni","ig","gh","ht"}
def test_bigram_known():
    # night vs nacht: shared {ht}? ni,ig,gh,ht vs na,ac,ch,ht -> 2*1/8
    assert dice_coefficient("night","nacht",mode="bigram")==pytest.approx(0.25)
def test_bigram_typo_high(): assert dice_coefficient("receive","recieve",mode="bigram")==pytest.approx(0.5)
def test_bigram_single_char():
    assert dice_coefficient("a","a",mode="bigram")==1.0
    assert dice_coefficient("a","b",mode="bigram")==0.0
def test_symmetry(): assert dice_coefficient("a b c","b d")==dice_coefficient("b d","a b c")
def test_rank_and_best():
    idx=SorensenDice().fit(["cat dog","cat fish","sun moon"])
    assert idx.best_match("cat dog")[0]==0
    assert [i for i,_,_ in idx.rank("cat",top_k=2)]==[0,1]
def test_bigram_rank():
    idx=SorensenDice(mode="bigram").fit(["receive","deceive","banana"])
    assert idx.best_match("recieve")[2]=="receive"
def test_errors():
    with pytest.raises(ValueError): dice_coefficient("a","b",mode="x")
    with pytest.raises(ValueError): SorensenDice(mode="x")
    with pytest.raises(ValueError): SorensenDice().fit([])
    with pytest.raises(RuntimeError): SorensenDice().rank("a")
    with pytest.raises(ValueError): SorensenDice().fit(["a"]).rank("  ")
    with pytest.raises(TypeError): dice_coefficient(1,"ab",mode="bigram")
