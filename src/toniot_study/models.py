"""Models. dt / rf / hgb: scikit-learn (CPU only). xgb / mlp: GPU when available.

  xgb  XGBoost, hist trees, device="cuda" on GPU; handles NaN natively (-> 'native' strategy)
  mlp  PyTorch MLP (2 hidden layers), one-hot categoricals, signed-log + standardised numerics,
       balanced class weights, early stopping on a 10% hold-out; no native NaN handling
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from .gpu import resolve_device

MODELS = ["dt", "rf", "hgb", "xgb", "mlp"]


class XGBWrap:
    def __init__(self, seed: int, class_weight, device: str):
        self.seed, self.cw, self.device = seed, class_weight, device

    def fit(self, X, y):
        import xgboost as xgb
        self.le = LabelEncoder().fit(y)
        yy = self.le.transform(y)
        sw = compute_sample_weight("balanced", yy) if self.cw == "balanced" else None
        self.m = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, subsample=0.9,
                                   colsample_bytree=0.9, tree_method="hist", device=self.device,
                                   random_state=self.seed, n_jobs=-1, eval_metric="mlogloss")
        self.m.fit(np.asarray(X, dtype=np.float32), yy, sample_weight=sw)
        return self

    def predict(self, X):
        return self.le.inverse_transform(self.m.predict(np.asarray(X, dtype=np.float32)).astype(int))


class TorchMLP:
    def __init__(self, seed: int, class_weight, device: str, cat_cols=(), hidden=(256, 128),
                 epochs: int = 40, batch: int = 2048, lr: float = 1e-3, patience: int = 5):
        self.seed, self.cw, self.device = seed, class_weight, device
        self.cat_cols, self.hidden = set(cat_cols), hidden
        self.epochs, self.batch, self.lr, self.patience = epochs, batch, lr, patience

    # ---- preprocessing (fit on train only) ----
    def _prep_fit(self, X: pd.DataFrame):
        self.cols = list(X.columns)
        self.cat = [c for c in self.cols if c in self.cat_cols]
        self.num = [c for c in self.cols if c not in self.cat_cols]
        self.levels = {c: np.sort(pd.unique(X[c].dropna())) for c in self.cat}
        Z = self._num(X)
        self.mu, self.sd = np.nanmean(Z, axis=0), np.nanstd(Z, axis=0)
        self.mu = np.nan_to_num(self.mu)
        self.sd = np.where((self.sd > 0) & np.isfinite(self.sd), self.sd, 1.0)

    def _num(self, X):
        Z = X[self.num].to_numpy(dtype=np.float64)
        return np.sign(Z) * np.log1p(np.abs(Z))

    def _prep(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.cols]
        parts = [np.nan_to_num((self._num(X) - self.mu) / self.sd)]  # residual NaN -> mean (0)
        for c in self.cat:
            v = X[c].to_numpy()
            parts.append((v[:, None] == self.levels[c][None, :]).astype(np.float32))
        return np.concatenate(parts, axis=1).astype(np.float32)

    def fit(self, X: pd.DataFrame, y):
        import torch
        from torch import nn
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.le = LabelEncoder().fit(y)
        yy = self.le.transform(y)
        self._prep_fit(X)
        Xa = self._prep(X)
        k = len(self.le.classes_)
        dev = torch.device(self.device)
        layers, d = [], Xa.shape[1]
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.1)]
            d = h
        layers.append(nn.Linear(d, k))
        self.net = nn.Sequential(*layers).to(dev)
        if self.cw == "balanced":
            cnt = np.bincount(yy, minlength=k).astype(np.float64)
            w = torch.tensor(len(yy) / (k * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
        else:
            w = None
        loss_fn = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        perm = rng.permutation(len(yy))
        nv = max(1, int(0.1 * len(yy)))
        va, tr = perm[:nv], perm[nv:]
        Xt = torch.tensor(Xa, device=dev)
        yt = torch.tensor(yy, dtype=torch.long, device=dev)
        best, best_state, bad = np.inf, None, 0
        for ep in range(self.epochs):
            self.net.train()
            order = torch.tensor(rng.permutation(tr), device=dev)
            for i in range(0, len(order), self.batch):
                b = order[i:i + self.batch]
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[b]), yt[b])
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                vl = float(loss_fn(self.net(Xt[va]), yt[va]))
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k_: v.detach().clone() for k_, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.epochs_run = ep + 1
        return self

    def predict(self, X: pd.DataFrame):
        import torch
        dev = next(self.net.parameters()).device
        Xa = torch.tensor(self._prep(X), device=dev)
        out = []
        self.net.eval()
        with torch.no_grad():
            for i in range(0, len(Xa), 65536):
                out.append(self.net(Xa[i:i + 65536]).argmax(1).cpu().numpy())
        return self.le.inverse_transform(np.concatenate(out))


def make_model(name: str, seed: int, cw, device: str = "auto", cat_cols=()):
    if name == "dt":
        return DecisionTreeClassifier(min_samples_leaf=2, class_weight=cw, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=100, n_jobs=-1, class_weight=cw, random_state=seed)
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, early_stopping=True,
                                              class_weight=cw, random_state=seed)
    if name == "xgb":
        return XGBWrap(seed, cw, resolve_device(device))
    if name == "mlp":
        return TorchMLP(seed, cw, resolve_device(device), cat_cols=cat_cols)
    raise ValueError(f"unknown model {name}; available: {MODELS}")
