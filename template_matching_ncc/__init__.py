"""Template matching by normalized cross-correlation."""
from .template_matching_ncc import (find_best_match, match_template,
    ncc_score_map, score_map, top_matches)
__all__ = ["find_best_match", "match_template", "ncc_score_map", "score_map", "top_matches"]
