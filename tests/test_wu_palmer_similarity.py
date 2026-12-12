import pytest
from wu_palmer_similarity.wu_palmer_similarity import Taxonomy,wu_palmer
def test_self(): assert wu_palmer("dog","dog")==1.0
def test_siblings():
    # dog,cat depth4, LCS mammal depth3 -> 6/8
    assert wu_palmer("dog","cat")==pytest.approx(0.75)
def test_cousins_lower(): assert wu_palmer("dog","eagle")<wu_palmer("dog","cat")
def test_cross_branch_low():
    # LCS entity depth1, depths 4 and 4 -> 2/8
    assert wu_palmer("dog","car")==pytest.approx(0.25)
def test_symmetry(): assert wu_palmer("oak","dog")==wu_palmer("dog","oak")
def test_root():
    tax=Taxonomy(); assert tax.depth("entity")==1 and tax.lcs("dog","car")=="entity"
def test_depths():
    tax=Taxonomy(); assert tax.depth("mammal")==3 and tax.depth("dog")==4
def test_ancestors_path():
    tax=Taxonomy()
    assert tax.ancestors("dog")==["dog","mammal","animal","entity"]
    assert tax.path("dog","cat")==["dog","mammal","cat"]
def test_most_similar():
    top=Taxonomy().most_similar("dog",top_k=3)
    assert top[0]==("mammal",pytest.approx(6/7)) and all(s<1 for _,s in top) and "dog" not in [c for c,_ in top]
def test_custom():
    tax=Taxonomy({"r":None,"a":"r","b":"r","a1":"a","a2":"a"})
    assert tax.similarity("a1","a2")==pytest.approx(4/6)
    assert tax.children("r")==["a","b"]
def test_distance(): assert Taxonomy().distance("dog","cat")==pytest.approx(0.25)
def test_errors():
    with pytest.raises(KeyError): wu_palmer("dog","dragon")
    with pytest.raises(ValueError): Taxonomy({})
    with pytest.raises(ValueError): Taxonomy({"a":None,"b":None})  # two roots
    with pytest.raises(ValueError): Taxonomy({"a":"missing"})
    with pytest.raises(ValueError): Taxonomy({"a":None,"b":"c","c":"b"})  # cycle / detached
    with pytest.raises(ValueError): Taxonomy().most_similar("dog",top_k=0)
