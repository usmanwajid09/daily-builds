"""Demo: find a planted pattern in noise, even after a brightness change."""
import numpy as np
try:
    from .template_matching_ncc import match_template, ncc_score_map, top_matches
except ImportError:
    from template_matching_ncc import match_template, ncc_score_map, top_matches

def main():
    rng = np.random.default_rng(0)
    img = rng.random((64, 80)) * 0.3
    tpl = rng.random((10, 12)) * 0.6 + 0.2
    img[30:40, 45:57] = np.clip(tpl * 0.7 + 0.25, 0, 1)   # scaled + offset copy
    img[5:15, 8:20] = tpl                                  # exact copy
    r, c, score = match_template(img, tpl)
    print(f"best match at (row={r}, col={c}) score={score:.4f}  (planted exact at (5, 8))")
    print(f"score map shape={ncc_score_map(img, tpl).shape}, "
          f"score at scaled copy (30, 45)={ncc_score_map(img, tpl)[30, 45]:.4f}")
    print("top matches:", [(a, b, round(s, 3)) for a, b, s in top_matches(img, tpl, k=2)])

if __name__ == "__main__":
    main()
