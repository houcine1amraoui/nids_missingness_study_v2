"""Strong (model-based) imputers for WP4: MICE, MissForest-style, denoising autoencoder.

All three work on a common transformed space:
  numeric      y = sign(x) * log1p(|x|)   (flow features are heavy-tailed), then z-scored
  categorical  ordinal code (from Encoder), z-scored; rounded back to a valid code afterwards
Values are clipped to the range seen in the fit sample before transforming back, so a model
never extrapolates to absurd byte counts.

  mice        IterativeImputer + BayesianRidge (chained equations, 10 rounds)
  missforest  IterativeImputer + ExtraTreesRegressor (MissForest-style; 3 rounds, 20 trees,
              depth 12, mtry = 1/3 of the features as in randomForest regression). Extra-trees
              instead of a random forest: same imputation error on a mock (z-RMSE 0.792 vs 0.799)
              at ~1/5 of the fit time.
  dae         denoising autoencoder (PyTorch, GPU if available): input = observed values (0 where
              missing) + observation mask; trained to reconstruct randomly hidden observed cells
              with a per-row hiding rate drawn from U(0, 0.8)

Fit sample: up to `fit_rows` training rows. When the fit sample has (almost) no missing values
(models trained on clean data), the iterative imputers are fit on a copy with 20% of cells
hidden at random, so the chained regressions learn to work from partially observed rows and the
fitted imputation sequence has several rounds (sklearn stops after one round on complete data).
Only rows that contain a missing value are imputed at transform time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STRONG = ["mice", "missforest", "dae"]


class _Prep:
    def __init__(self, cols, cat):
        self.cols, self.cat = list(cols), set(cat)
        self.is_cat = np.array([c in self.cat for c in self.cols])

    def _fwd(self, X: np.ndarray) -> np.ndarray:
        Y = X.astype("float64").copy()
        num = ~self.is_cat
        Y[:, num] = np.sign(Y[:, num]) * np.log1p(np.abs(Y[:, num]))
        return Y

    def fit(self, X: np.ndarray):
        Y = self._fwd(X)
        with np.errstate(all="ignore"):
            self.mu = np.nan_to_num(np.nanmean(Y, axis=0))
            sd = np.nan_to_num(np.nanstd(Y, axis=0))
            self.lo = np.nan_to_num(np.nanmin(Y, axis=0))
            self.hi = np.nan_to_num(np.nanmax(Y, axis=0))
        self.sd = np.where(sd > 0, sd, 1.0)
        return self

    def to_z(self, X: np.ndarray) -> np.ndarray:
        return (self._fwd(X) - self.mu) / self.sd

    def from_z(self, Z: np.ndarray) -> np.ndarray:
        Y = np.clip(Z * self.sd + self.mu, self.lo, self.hi)
        X = Y.copy()
        num = ~self.is_cat
        X[:, num] = np.sign(Y[:, num]) * np.expm1(np.abs(Y[:, num]))
        X[:, self.is_cat] = np.round(Y[:, self.is_cat])
        return X


def _sample(X: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    X = X.dropna(how="all")
    return X.sample(n, random_state=seed) if len(X) > n else X


class IterativeStrong:
    def __init__(self, kind: str, cat, seed=0, fit_rows=20000):
        self.kind, self.cat, self.seed, self.fit_rows = kind, cat, seed, fit_rows

    def _make(self):
        from sklearn.experimental import enable_iterative_imputer  # noqa: F401
        from sklearn.impute import IterativeImputer
        if self.kind == "mice":
            from sklearn.linear_model import BayesianRidge
            return IterativeImputer(estimator=BayesianRidge(), max_iter=10, tol=1e-3,
                                    initial_strategy="median", skip_complete=False,
                                    keep_empty_features=True, random_state=self.seed)
        from sklearn.ensemble import ExtraTreesRegressor
        rf = ExtraTreesRegressor(n_estimators=20, max_depth=12, max_features=1 / 3,
                                 min_samples_leaf=2, n_jobs=-1, random_state=self.seed)
        return IterativeImputer(estimator=rf, max_iter=3, tol=1e-3, initial_strategy="median",
                                skip_complete=False, keep_empty_features=True,
                                random_state=self.seed)

    def fit(self, X: pd.DataFrame):
        S = _sample(X, self.fit_rows, self.seed).to_numpy("float64")
        self.prep = _Prep(X.columns, self.cat).fit(S)
        Z = self.prep.to_z(S)
        if np.isnan(Z).mean() < 0.05:
            rng = np.random.default_rng(self.seed)
            Z = Z.copy()
            Z[rng.random(Z.shape) < 0.2] = np.nan
        self.imp = self._make().fit(Z)
        self.n_iter_ = int(getattr(self.imp, "n_iter_", 0))
        return self

    def impute(self, X: np.ndarray) -> np.ndarray:
        Z = self.prep.to_z(X)
        out = self.prep.from_z(self.imp.transform(Z))
        return np.where(np.isnan(X), out, X)


class DAEImputer:
    def __init__(self, cat, seed=0, fit_rows=50000, device="cpu", epochs=40, batch=512,
                 hidden=256, max_hide=0.8):
        self.cat, self.seed, self.fit_rows, self.device = cat, seed, fit_rows, device
        self.epochs, self.batch, self.hidden, self.max_hide = epochs, batch, hidden, max_hide

    def fit(self, X: pd.DataFrame):
        import torch
        from torch import nn
        torch.manual_seed(self.seed)
        S = _sample(X, self.fit_rows, self.seed).to_numpy("float64")
        self.prep = _Prep(X.columns, self.cat).fit(S)
        Z = self.prep.to_z(S)
        F = Z.shape[1]
        h = self.hidden
        self.net = nn.Sequential(nn.Linear(2 * F, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(), nn.Linear(h, F)).to(self.device)
        obs = torch.tensor(~np.isnan(Z), dtype=torch.float32, device=self.device)
        val = torch.tensor(np.nan_to_num(Z), dtype=torch.float32, device=self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=1e-3, weight_decay=1e-5)
        g = torch.Generator(device=self.device).manual_seed(self.seed)
        n = len(Z)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=self.device, generator=g)
            for i in range(0, n, self.batch):
                idx = perm[i:i + self.batch]
                o, v = obs[idx], val[idx]
                p = torch.rand((len(idx), 1), device=self.device, generator=g) * self.max_hide
                hide = (torch.rand(o.shape, device=self.device, generator=g) < p).float() * o
                keep = o - hide
                out = self.net(torch.cat([v * keep, keep], 1))
                err = (out - v) ** 2
                loss = (err * hide).sum() / hide.sum().clamp(min=1) + \
                    0.1 * (err * keep).sum() / keep.sum().clamp(min=1)
                opt.zero_grad(); loss.backward(); opt.step()
        self.net.eval()
        return self

    def impute(self, X: np.ndarray) -> np.ndarray:
        import torch
        Z = self.prep.to_z(X)
        out = np.empty_like(Z)
        with torch.no_grad():
            for i in range(0, len(Z), 8192):
                zb = Z[i:i + 8192]
                o = torch.tensor(~np.isnan(zb), dtype=torch.float32, device=self.device)
                v = torch.tensor(np.nan_to_num(zb), dtype=torch.float32, device=self.device)
                out[i:i + 8192] = self.net(torch.cat([v * o, o], 1)).cpu().numpy()
        out = self.prep.from_z(out)
        return np.where(np.isnan(X), out, X)
