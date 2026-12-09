"""Generic Viterbi decoder for a discrete Hidden Markov Model.

Probabilities are handled in log space, so long observation
sequences do not underflow.  ``decode`` returns the most likely
hidden-state path together with its log-probability and probability.
"""

import math

__all__ = ["HMM", "viterbi_decode"]

_NEG_INF = float("-inf")


def _log(p):
    return math.log(p) if p > 0 else _NEG_INF


def _check_distribution(name, dist, required_keys=None):
    if not isinstance(dist, dict) or not dist:
        raise ValueError(f"{name} must be a non-empty dict of probabilities")
    for key, p in dist.items():
        if isinstance(p, bool) or not isinstance(p, (int, float)):
            raise TypeError(f"{name}[{key!r}] must be a number")
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"{name}[{key!r}] must be between 0 and 1")
    if required_keys is not None and set(dist) != set(required_keys):
        raise ValueError(f"{name} keys must be exactly {sorted(map(str, required_keys))}")
    total = sum(dist.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"{name} probabilities must sum to 1 (got {total})")
    return dict(dist)


class HMM:
    """A discrete HMM.

    Args:
        states: non-empty iterable of unique hashable state labels.
        start_probs: {state: probability}, covering every state.
        transition_probs: {state: {state: probability}} per state.
        emission_probs: {state: {observation: probability}} per state.
    """

    def __init__(self, states, start_probs, transition_probs, emission_probs):
        states = list(states) if states is not None else []
        if not states:
            raise ValueError("states must not be empty")
        if len(set(states)) != len(states):
            raise ValueError("states must be unique")
        self.states = states
        self.start_probs = _check_distribution("start_probs", start_probs, states)
        for label, table in (("transition_probs", transition_probs),
                             ("emission_probs", emission_probs)):
            if not isinstance(table, dict) or set(table) != set(states):
                raise ValueError(f"{label} must have one row per state")
        self.transition_probs = {
            s: _check_distribution(f"transition_probs[{s!r}]",
                                   transition_probs[s], states)
            for s in states}
        self.emission_probs = {
            s: _check_distribution(f"emission_probs[{s!r}]", emission_probs[s])
            for s in states}
        self._log_start = {s: _log(p) for s, p in self.start_probs.items()}
        self._log_trans = {s: {t: _log(p) for t, p in row.items()}
                           for s, row in self.transition_probs.items()}
        self._log_emit = {s: {o: _log(p) for o, p in row.items()}
                          for s, row in self.emission_probs.items()}

    def decode(self, observations):
        """Return (best_path, log_probability, probability).

        Raises ValueError for an empty sequence, or when every state
        path has probability zero (e.g. an unseen observation).
        """
        obs = list(observations) if observations is not None else []
        if not obs:
            raise ValueError("observations must not be empty")

        # delta[state] = best log-prob of a path ending in state.
        delta = {s: self._log_start[s] + self._log_emit[s].get(obs[0], _NEG_INF)
                 for s in self.states}
        backpointers = []  # per time step: {state: previous state}
        for symbol in obs[1:]:
            new_delta, pointers = {}, {}
            for state in self.states:
                emit = self._log_emit[state].get(symbol, _NEG_INF)
                best_prev, best_score = None, _NEG_INF
                for prev in self.states:
                    score = delta[prev] + self._log_trans[prev][state]
                    if score > best_score:
                        best_prev, best_score = prev, score
                new_delta[state] = best_score + emit
                pointers[state] = best_prev
            delta = new_delta
            backpointers.append(pointers)

        best_state = max(self.states, key=lambda s: delta[s])
        best_log_prob = delta[best_state]
        if best_log_prob == _NEG_INF:
            raise ValueError("no state path can produce these observations")
        path = [best_state]
        for pointers in reversed(backpointers):
            path.append(pointers[path[-1]])
        path.reverse()
        return path, best_log_prob, math.exp(best_log_prob)

    def path_log_probability(self, path, observations):
        """Log-probability of a specific state path (may be -inf)."""
        path, obs = list(path), list(observations)
        if not path or len(path) != len(obs):
            raise ValueError("path and observations must be non-empty and equal length")
        unknown = [s for s in path if s not in self._log_start]
        if unknown:
            raise ValueError(f"unknown states in path: {unknown}")
        total = self._log_start[path[0]] + self._log_emit[path[0]].get(obs[0], _NEG_INF)
        for prev, state, symbol in zip(path, path[1:], obs[1:]):
            total += self._log_trans[prev][state] + self._log_emit[state].get(symbol, _NEG_INF)
        return total


def viterbi_decode(states, start_probs, transition_probs, emission_probs,
                   observations):
    """Convenience wrapper: build an HMM and decode *observations*."""
    return HMM(states, start_probs, transition_probs,
               emission_probs).decode(observations)
