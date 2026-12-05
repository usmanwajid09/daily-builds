"""Holt-Winters exponential smoothing (additive trend + additive seasonality).

Forecasts a univariate series with level, trend, and seasonal components,
all updated by exponential smoothing. Parameters can be given explicitly
or chosen by a small grid search minimising in-sample one-step SSE.
"""
import numpy as np


class HoltWinters:
    """Additive Holt-Winters forecaster.

    Parameters
    ----------
    seasonal_periods : int
        Length of one seasonal cycle (e.g. 12 for monthly data with a
        yearly cycle). Must be >= 2.
    alpha, beta, gamma : float or None
        Smoothing parameters for level, trend, and seasonality, each in
        (0, 1]. None means "choose by grid search" (see ``fit``).
    trend : str
        'add' for an additive trend, 'none' for level + seasonality only.
    """

    def __init__(self, seasonal_periods=12, alpha=None, beta=None,
                 gamma=None, trend="add"):
        if not isinstance(seasonal_periods, (int, np.integer)) \
                or seasonal_periods < 2:
            raise ValueError("seasonal_periods must be an integer >= 2, "
                             f"got {seasonal_periods!r}")
        for name, val in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
            if val is not None and not (0 < val <= 1):
                raise ValueError(f"{name} must be in (0, 1] or None, "
                                 f"got {val!r}")
        if trend not in ("add", "none"):
            raise ValueError(f"trend must be 'add' or 'none', got {trend!r}")
        self.seasonal_periods = int(seasonal_periods)
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.trend = trend
        self.level_ = None
        self.trend_ = None
        self.seasonal_ = None
        self.resid_std_ = None
        self.sse_ = None
        self.fitted_ = None
        self.n_obs_ = 0

    @staticmethod
    def _validate_y(y):
        y = np.asarray(y, dtype=float)
        if y.ndim != 1:
            raise ValueError(f"y must be 1-D, got shape {y.shape}")
        if not np.all(np.isfinite(y)):
            raise ValueError("y must contain only finite values")
        return y

    def _run(self, y, alpha, beta, gamma):
        """Run the recursions; return (level, trend, seasonal, fitted, sse)."""
        m = self.seasonal_periods
        n = len(y)
        # Initialise by classical decomposition on the first two seasons:
        # level_mid is the mean of season 1 (the level at its midpoint),
        # trend is the mean change between seasons 1 and 2, and the
        # seasonal factors are the detrended deviations of season 1.
        # The state is then anchored at the END of season 1.
        level_mid = float(np.mean(y[:m]))
        trend = 0.0
        if self.trend == "add":
            trend = float((np.mean(y[m:2 * m]) - level_mid) / m)
        mid = (m - 1) / 2.0
        seasonal = y[:m] - (level_mid + trend * (np.arange(m) - mid))
        level = level_mid + trend * mid
        fitted = np.full(n, np.nan)
        sse = 0.0
        for t in range(n):
            if t >= m:
                pred = level + trend + seasonal[t % m]
                fitted[t] = pred
                err = y[t] - pred
                sse += err * err
                new_level = alpha * (y[t] - seasonal[t % m]) \
                    + (1 - alpha) * (level + trend)
                if self.trend == "add":
                    new_trend = beta * (new_level - level) \
                        + (1 - beta) * trend
                else:
                    new_trend = 0.0
                new_seasonal = gamma * (y[t] - new_level) \
                    + (1 - gamma) * seasonal[t % m]
                seasonal[t % m] = new_seasonal
                level, trend = new_level, new_trend
            # First cycle: no one-step forecast is possible yet.
        return level, trend, seasonal, fitted, sse

    def fit(self, y):
        y = self._validate_y(y)
        m = self.seasonal_periods
        if len(y) < 2 * m:
            raise ValueError(
                f"need at least {2 * m} observations (2 full seasons) to "
                f"initialise, got {len(y)}")
        if self.alpha is not None and self.beta is not None \
                and self.gamma is not None:
            params = [(self.alpha, self.beta, self.gamma)]
        else:
            grid = [0.1, 0.3, 0.5, 0.7, 0.9]
            params = []
            for a in grid:
                for b in ([0.0] if self.trend == "none" else grid):
                    for g in grid:
                        params.append((a, b, g))
            # Respect any user-supplied parameters.
            if self.alpha is not None:
                params = [p for p in params if p[0] == self.alpha]
            if self.beta is not None:
                params = [p for p in params if p[1] == self.beta]
            if self.gamma is not None:
                params = [p for p in params if p[2] == self.gamma]
        best = None
        for a, b, g in params:
            level, trend, seasonal, fitted, sse = self._run(y, a, b, g)
            if best is None or sse < best[7]:
                best = (a, b, g, level, trend, seasonal, fitted, sse)
        (self.alpha_, self.beta_, self.gamma_, self.level_, self.trend_,
         self.seasonal_, self.fitted_, self.sse_) = best
        self.alpha, self.beta, self.gamma = (self.alpha_, self.beta_,
                                             self.gamma_)
        resid = y[m:] - self.fitted_[m:]
        self.resid_std_ = float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.0
        self.n_obs_ = len(y)
        return self

    def forecast(self, steps):
        """Point forecasts for the next ``steps`` periods."""
        if self.level_ is None:
            raise ValueError("model is not fitted yet; call fit() first")
        if not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError(f"steps must be an integer >= 1, got {steps!r}")
        m = self.seasonal_periods
        out = np.empty(steps)
        for h in range(1, steps + 1):
            out[h - 1] = self.level_ + h * self.trend_ \
                + self.seasonal_[(self.n_obs_ + h - 1) % m]
        return out

    def forecast_interval(self, steps, z=1.96):
        """(lower, point, upper) forecasts; interval widens with horizon.

        Uses the in-sample residual std, scaled by sqrt(horizon) as a
        simple approximation of accumulating forecast error.
        """
        point = self.forecast(steps)
        half = z * self.resid_std_ * np.sqrt(np.arange(1, steps + 1))
        return point - half, point, point + half
