# glcm_texture

Gray-level co-occurrence matrix (GLCM) texture features from scratch:
quantisation, symmetric normalised co-occurrence counts for arbitrary
offsets, and Haralick features (contrast, dissimilarity, homogeneity,
ASM, energy, entropy, correlation), averaged over offsets.

```python
from glcm_texture import texture_features
feats = texture_features(gray_image, levels=8)
print(feats["contrast"], feats["homogeneity"])
```

Run `python demo.py`; tests in `tests/test_glcm_texture.py`.
