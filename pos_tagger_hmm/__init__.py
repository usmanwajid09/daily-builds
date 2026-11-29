"""Hidden Markov Model part-of-speech tagger with Viterbi decoding."""

from pos_tagger_hmm.pos_tagger_hmm import POSTaggerHMM, tag, TRAINING_CORPUS, TAGSET

__all__ = ["POSTaggerHMM", "tag", "TRAINING_CORPUS", "TAGSET"]
