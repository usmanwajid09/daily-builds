"""Simplified gradient-boosted trees (XGBoost-style), from scratch.

Regression only, squared-error loss, numpy + stdlib only. Each tree is
built with histogram-style binned splits: every feature is first cut
into quantile bins, gradients/hessians are histogrammed per bin, and
the best split is picked by the XGBoost gain formula

    gain = 0.5 * (G_L^2 / (H_L + lambda) + G_R^2 / (H_R + lambda)
                  - G^2 / (H + lambda)) - gamma

with leaf weight -G / (H + lambda), so the L2 leaf regularisation
(lambda) shrinks leaf weights towards zero. Trees are added one at a
time with a learning rate, and training stops early when the
validation MSE stops improving.
"""
import numpy as np


def r2_score(y_true, y_pred):
    """Coefficient of determination (1 = perfect, 0 = mean predictor)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape, got "
                         "%s and %s" % (y_true.shape, y_pred.shape))
    if y_true.size == 0:
        raise ValueError("y_true must not be empty")
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


def mean_squared_error(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape, got "
                         "%s and %s" % (y_true.shape, y_pred.shape))
    if y_true.size == 0:
        raise ValueError("y_true must not be empty")
    return float(np.mean((y_true - y_pred) ** 2))


def collect_leaf_weights(tree):
    """Return the list of leaf weights of a tree (nested-dict form)."""
    if tree["leaf"]:
        return [float(tree["value"])]
    return (collect_leaf_weights(tree["left"])
            + collect_leaf_weights(tree["right"]))


class _TreeBuilder:
    """Builds one regression tree from gradients/hessians on binned data."""

    def __init__(self, X_bins, bin_edges, grad, hess, max_depth,
                 min_child_weight, reg_lambda, gamma, min_child_samples):
        self.X_bins = X_bins
        self.bin_edges = bin_edges
        self.grad = grad
        self.hess = hess
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_samples = min_child_samples
        self.n_bins = bin_edges.shape[1] - 1

    def _leaf_value(self, indices):
        g = float(self.grad[indices].sum())
        h = float(self.hess[indices].sum())
        return -g / (h + self.reg_lambda)

    def _best_split(self, indices):
        """Best (gain, feature, bin, threshold) over all binned splits."""
        g_total = float(self.grad[indices].sum())
        h_total = float(self.hess[indices].sum())
        base = g_total ** 2 / (h_total + self.reg_lambda)
        best_gain = 0.0
        best = None
        n_features = self.X_bins.shape[1]
        for feature in range(n_features):
            bins = self.X_bins[indices, feature]
            g_hist = np.bincount(bins, weights=self.grad[indices],
                                 minlength=self.n_bins)
            h_hist = np.bincount(bins, weights=self.hess[indices],
                                 minlength=self.n_bins)
            c_hist = np.bincount(bins, minlength=self.n_bins)
            g_left = np.cumsum(g_hist)
            h_left = np.cumsum(h_hist)
            c_left = np.cumsum(c_hist)
            # Split after bin t: left = bins <= t, right = bins > t.
            for t in range(self.n_bins - 1):
                g_l, h_l = g_left[t], h_left[t]
                g_r, h_r = g_total - g_l, h_total - h_l
                if h_l < self.min_child_weight or h_r < self.min_child_weight:
                    continue
                if c_left[t] < self.min_child_samples:
                    continue
                if (len(indices) - c_left[t]) < self.min_child_samples:
                    continue
                gain = 0.5 * (g_l ** 2 / (h_l + self.reg_lambda)
                              + g_r ** 2 / (h_r + self.reg_lambda)
                              - base) - self.gamma
                if gain > best_gain:
                    best_gain = gain
                    best = (feature, t)
        if best is None:
            return None
        feature, t = best
        # Threshold is the upper edge of bin t (raw feature scale).
        threshold = float(self.bin_edges[feature, t + 1])
        return best_gain, feature, t, threshold

    def build(self, indices, depth=0):
        if (depth >= self.max_depth
                or len(indices) < 2 * self.min_child_samples):
            return {"leaf": True, "value": self._leaf_value(indices)}
        split = self._best_split(indices)
        if split is None:
            return {"leaf": True, "value": self._leaf_value(indices)}
        _, feature, cut, threshold = split
        bins = self.X_bins[indices, feature]
        left_mask = bins <= cut
        left_idx = indices[left_mask]
        right_idx = indices[~left_mask]
        if len(left_idx) == 0 or len(right_idx) == 0:
            return {"leaf": True, "value": self._leaf_value(indices)}
        return {
            "leaf": False,
            "feature": int(feature),
            "threshold": threshold,
            "left": self.build(left_idx, depth + 1),
            "right": self.build(right_idx, depth + 1),
        }


def _predict_tree(tree, X):
    if tree["leaf"]:
        return np.full(X.shape[0], tree["value"], dtype=float)
    go_left = X[:, tree["feature"]] <= tree["threshold"]
    out = np.empty(X.shape[0], dtype=float)
    if go_left.any():
        out[go_left] = _predict_tree(tree["left"], X[go_left])
    if (~go_left).any():
        out[~go_left] = _predict_tree(tree["right"], X[~go_left])
    return out


class XGBoostRegressor:
    """Gradient-boosted regression trees, XGBoost-style.

    Parameters
    ----------
    n_estimators : int, max number of boosting rounds.
    learning_rate : float in (0, 1], shrinkage applied to each tree.
    max_depth : int >= 1, maximum depth of each tree.
    reg_lambda : float >= 0, L2 leaf regularisation (shrinks leaf weights).
    gamma : float >= 0, minimum gain required to make a split.
    min_child_weight : float >= 0, minimum hessian sum in a child.
    min_child_samples : int >= 1, minimum samples in a child.
    n_bins : int >= 2, quantile bins per feature for histogram splits.
    early_stopping_rounds : int >= 1 or None. When set, a validation
        split (``validation_fraction`` of the training data) is held
        out and boosting stops if its MSE does not improve for that
        many rounds; only the best trees are kept.
    validation_fraction : float in (0, 1), used when early stopping.
    random_state : int or None, seed for the validation split shuffle.
    """

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3,
                 reg_lambda=1.0, gamma=0.0, min_child_weight=1.0,
                 min_child_samples=1, n_bins=32, early_stopping_rounds=None,
                 validation_fraction=0.2, random_state=None):
        if not isinstance(n_estimators, int) or isinstance(n_estimators, bool) \
                or n_estimators <= 0:
            raise ValueError("n_estimators must be a positive integer, got %r"
                             % (n_estimators,))
        if not (0.0 < learning_rate <= 1.0):
            raise ValueError("learning_rate must be in (0, 1], got %r"
                             % (learning_rate,))
        if not isinstance(max_depth, int) or isinstance(max_depth, bool) \
                or max_depth < 1:
            raise ValueError("max_depth must be an integer >= 1, got %r"
                             % (max_depth,))
        if reg_lambda < 0:
            raise ValueError("reg_lambda must be >= 0, got %r"
                             % (reg_lambda,))
        if gamma < 0:
            raise ValueError("gamma must be >= 0, got %r" % (gamma,))
        if min_child_weight < 0:
            raise ValueError("min_child_weight must be >= 0, got %r"
                             % (min_child_weight,))
        if not isinstance(min_child_samples, int) \
                or isinstance(min_child_samples, bool) \
                or min_child_samples < 1:
            raise ValueError("min_child_samples must be an integer >= 1, "
                             "got %r" % (min_child_samples,))
        if not isinstance(n_bins, int) or isinstance(n_bins, bool) \
                or n_bins < 2:
            raise ValueError("n_bins must be an integer >= 2, got %r"
                             % (n_bins,))
        if early_stopping_rounds is not None and (
                not isinstance(early_stopping_rounds, int)
                or isinstance(early_stopping_rounds, bool)
                or early_stopping_rounds < 1):
            raise ValueError("early_stopping_rounds must be a positive "
                             "integer or None, got %r"
                             % (early_stopping_rounds,))
        if not (0.0 < validation_fraction < 1.0):
            raise ValueError("validation_fraction must be in (0, 1), got %r"
                             % (validation_fraction,))
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.min_child_samples = min_child_samples
        self.n_bins = n_bins
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self._fitted = False

    # -- validation -----------------------------------------------------
    @staticmethod
    def _check_xy(X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array, got shape %s"
                             % (X.shape,))
        if y.ndim != 1:
            raise ValueError("y must be a 1D array, got shape %s"
                             % (y.shape,))
        if X.shape[0] == 0 or y.shape[0] == 0:
            raise ValueError("X and y must not be empty")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of rows, "
                             "got %d and %d" % (X.shape[0], y.shape[0]))
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")
        if not np.isfinite(y).all():
            raise ValueError("y must contain only finite values")
        return X, y

    def _require_fitted(self):
        if not self._fitted:
            raise ValueError("model is not fitted yet — call fit() first")

    # -- binning --------------------------------------------------------
    def _fit_bins(self, X):
        quantiles = np.linspace(0, 100, self.n_bins + 1)
        edges = np.percentile(X, quantiles, axis=0).T  # (n_features, n_bins+1)
        # Guard against constant features / duplicate edges.
        for j in range(edges.shape[0]):
            uniq = np.unique(edges[j])
            if len(uniq) < 2:
                edges[j] = np.linspace(X[:, j].min() - 1.0,
                                       X[:, j].max() + 1.0, self.n_bins + 1)
            else:
                # Make edges strictly increasing so searchsorted is sane.
                for k in range(1, len(edges[j])):
                    if edges[j, k] <= edges[j, k - 1]:
                        edges[j, k] = edges[j, k - 1] + 1e-9
        return edges

    def _bin(self, X, edges):
        X_bins = np.empty(X.shape, dtype=int)
        for j in range(X.shape[1]):
            X_bins[:, j] = np.searchsorted(edges[j, 1:-1], X[:, j],
                                           side="right")
        return X_bins

    # -- fitting --------------------------------------------------------
    def fit(self, X, y):
        X, y = self._check_xy(X, y)
        n = X.shape[0]
        rng = np.random.default_rng(self.random_state)

        if self.early_stopping_rounds is not None:
            n_val = max(1, int(round(n * self.validation_fraction)))
            n_val = min(n_val, n - 1)
            perm = rng.permutation(n)
            val_idx, train_idx = perm[:n_val], perm[n_val:]
        else:
            train_idx = np.arange(n)
            val_idx = None

        X_tr, y_tr = X[train_idx], y[train_idx]
        self.bin_edges_ = self._fit_bins(X_tr)
        X_bins = self._bin(X_tr, self.bin_edges_)
        self.base_score_ = float(y_tr.mean())

        pred = np.full(len(train_idx), self.base_score_, dtype=float)
        if val_idx is not None:
            val_pred = np.full(len(val_idx), self.base_score_, dtype=float)
        self.trees_ = []
        self.train_mse_history_ = []
        self.val_mse_history_ = []
        best_val_mse = np.inf
        best_round = -1
        rounds_since_best = 0

        for round_no in range(self.n_estimators):
            grad = pred - y_tr          # d/dpred of 0.5*(pred-y)^2
            hess = np.ones_like(pred)   # second derivative = 1
            builder = _TreeBuilder(
                X_bins, self.bin_edges_, grad, hess, self.max_depth,
                self.min_child_weight, self.reg_lambda, self.gamma,
                self.min_child_samples)
            tree = builder.build(np.arange(len(train_idx)))
            self.trees_.append(tree)
            update = _predict_tree(tree, X_tr)
            pred = pred + self.learning_rate * update
            self.train_mse_history_.append(
                mean_squared_error(y_tr, pred))

            if val_idx is not None:
                val_update = _predict_tree(tree, X[val_idx])
                val_pred = val_pred + self.learning_rate * val_update
                val_mse = mean_squared_error(y[val_idx], val_pred)
                self.val_mse_history_.append(val_mse)
                if val_mse < best_val_mse - 1e-12:
                    best_val_mse = val_mse
                    best_round = round_no
                    rounds_since_best = 0
                else:
                    rounds_since_best += 1
                    if rounds_since_best >= self.early_stopping_rounds:
                        break

        if val_idx is not None and best_round >= 0:
            # Keep only the trees up to the best round.
            self.trees_ = self.trees_[:best_round + 1]
            self.best_iteration_ = best_round
            self.best_val_mse_ = float(best_val_mse)
        else:
            self.best_iteration_ = len(self.trees_) - 1
            self.best_val_mse_ = (self.val_mse_history_[-1]
                                  if self.val_mse_history_ else None)
        self.n_trees_used_ = len(self.trees_)
        self._fitted = True
        return self

    # -- prediction -----------------------------------------------------
    def _check_X(self, X):
        self._require_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array, got shape %s"
                             % (X.shape,))
        if X.shape[0] == 0:
            raise ValueError("X must not be empty")
        if X.shape[1] != self.bin_edges_.shape[0]:
            raise ValueError("X has %d features but the model was fitted "
                             "with %d" % (X.shape[1],
                                          self.bin_edges_.shape[0]))
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")
        return X

    def predict(self, X):
        X = self._check_X(X)
        out = np.full(X.shape[0], self.base_score_, dtype=float)
        for tree in self.trees_:
            out += self.learning_rate * _predict_tree(tree, X)
        return out

    def score(self, X, y):
        """R^2 of predictions on (X, y)."""
        return r2_score(y, self.predict(X))

    def leaf_weights(self):
        """All leaf weights across all fitted trees (flat list)."""
        self._require_fitted()
        weights = []
        for tree in self.trees_:
            weights.extend(collect_leaf_weights(tree))
        return weights


class DecisionStumpRegressor:
    """A single depth-1 regression tree: the baseline a booster must beat.

    Finds the split (feature, threshold) that minimises squared error
    exactly, by scanning sorted feature values.
    """

    def __init__(self):
        self._fitted = False

    def fit(self, X, y):
        X, y = XGBoostRegressor._check_xy(X, y)
        best_mse = np.inf
        best = None
        for feature in range(X.shape[1]):
            order = np.argsort(X[:, feature])
            xs, ys = X[order, feature], y[order]
            for i in range(1, len(xs)):
                if xs[i] == xs[i - 1]:
                    continue
                left_mean = ys[:i].mean()
                right_mean = ys[i:].mean()
                mse = (np.sum((ys[:i] - left_mean) ** 2)
                       + np.sum((ys[i:] - right_mean) ** 2)) / len(ys)
                if mse < best_mse:
                    best_mse = mse
                    best = (feature, 0.5 * (xs[i - 1] + xs[i]),
                            left_mean, right_mean)
        if best is None:  # every feature constant: predict the mean
            self.feature_ = None
            self.threshold_ = None
            self.left_value_ = float(y.mean())
            self.right_value_ = float(y.mean())
        else:
            self.feature_, self.threshold_, self.left_value_, \
                self.right_value_ = best
        self.mean_ = float(y.mean())
        self._fitted = True
        return self

    def predict(self, X):
        if not self._fitted:
            raise ValueError("model is not fitted yet — call fit() first")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array, got shape %s"
                             % (X.shape,))
        if X.shape[0] == 0:
            raise ValueError("X must not be empty")
        if self.feature_ is None:
            return np.full(X.shape[0], self.mean_, dtype=float)
        go_left = X[:, self.feature_] <= self.threshold_
        return np.where(go_left, self.left_value_, self.right_value_)
