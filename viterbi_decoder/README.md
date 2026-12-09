# viterbi_decoder

Generic Viterbi decoding for a discrete Hidden Markov Model, in log
space so long sequences do not underflow. Returns the most likely
hidden-state path with its log-probability and probability.
Stdlib only.

## Usage

```python
from viterbi_decoder.viterbi import HMM

hmm = HMM(
    states=["Rainy", "Sunny"],
    start_probs={"Rainy": 0.6, "Sunny": 0.4},
    transition_probs={"Rainy": {"Rainy": 0.7, "Sunny": 0.3},
                      "Sunny": {"Rainy": 0.4, "Sunny": 0.6}},
    emission_probs={"Rainy": {"walk": 0.1, "shop": 0.4, "clean": 0.5},
                    "Sunny": {"walk": 0.6, "shop": 0.3, "clean": 0.1}},
)
path, log_prob, prob = hmm.decode(["walk", "shop", "clean"])
# (['Sunny', 'Rainy', 'Rainy'], -4.3095..., 0.01344)
```

Every distribution must cover the required keys and sum to 1;
empty observations or an impossible sequence raise `ValueError`.
`path_log_probability(path, obs)` scores a given path.

## Demo

```bash
python viterbi_decoder/demo.py
```

## Tests

```bash
python -m pytest tests/test_viterbi_decoder.py -q
```
