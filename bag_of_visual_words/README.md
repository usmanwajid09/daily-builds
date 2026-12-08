# Bag of Visual Words (BoVW)

Texture/image classification from scratch (numpy only): grid patch descriptors (mean-centred pixels + mean/std), k-means (k-means++ seeding) visual codebook, normalised histogram encoding, and nearest-neighbour classification under chi-square distance.

```python
from bag_of_visual_words import BoVWClassifier
clf = BoVWClassifier(k=16, patch_size=8).fit(train_images, labels)
clf.predict(test_images)
```

Grayscale or (H,W,3) RGB input; invalid images/parameters raise `ValueError`.

Demo: `python bag_of_visual_words/demo.py` · Tests: `python -m pytest tests/test_bag_of_visual_words.py -q`
