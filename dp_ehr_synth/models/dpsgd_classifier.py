"""Directly-trained DP classifier (the non-synthetic comparison, thesis §6.4).

Question it answers: if the only goal is the downstream mortality model,
does spending the whole privacy budget on DP-SGD training of that model
beat the synthetic-data detour at equal (epsilon, delta)?

Model: small MLP (or logistic regression when hidden=0) on the same
one-hot + standardised representation used elsewhere, trained with Opacus
``make_private_with_epsilon`` (RDP accountant). epsilon = inf falls back to
scikit-learn logistic regression / the same net without the engine.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


class DPSGDClassifier:
    def __init__(
        self,
        epsilon: float,
        delta: float,
        seed: int,
        hidden: int = 64,
        epochs: int = 60,
        batch_size: int = 256,
        lr: float = 1e-3,
        max_grad_norm: float = 1.0,
        device: str = "auto",
    ):
        self.epsilon, self.delta, self.seed = float(epsilon), float(delta), seed
        self.hidden, self.epochs = hidden, epochs
        self.batch_size, self.lr, self.max_grad_norm = batch_size, lr, max_grad_norm
        self.device = str(device).lower()  # "auto" | "cpu" | "cuda"
        self.accounting = "unfitted"

    def fit(self, train_df, target: str, categorical, continuous):
        from .._preproc import make_tabular_preprocessor

        self._pre = make_tabular_preprocessor(categorical, continuous)
        X = self._pre.fit_transform(train_df).astype(np.float32)
        y = train_df[target].to_numpy().astype(np.float32)

        if not math.isfinite(self.epsilon):
            from sklearn.linear_model import LogisticRegression

            self._sk = LogisticRegression(max_iter=2000, random_state=self.seed)
            self._sk.fit(X, y)
            self._mode = "sklearn"
            self.accounting = "epsilon=inf: non-private logistic regression"
            return self

        import torch
        from opacus import PrivacyEngine
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.seed)
        use_cuda = torch.cuda.is_available() and self.device in ("auto", "cuda")
        dev = torch.device("cuda" if use_cuda else "cpu")
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        self._device = dev
        d = X.shape[1]
        layers = (
            [nn.Linear(d, self.hidden), nn.ReLU(), nn.Linear(self.hidden, 1)]
            if self.hidden > 0
            else [nn.Linear(d, 1)]
        )
        model = nn.Sequential(*layers).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        loader = DataLoader(
            TensorDataset(torch.tensor(X), torch.tensor(y)),
            batch_size=min(self.batch_size, len(X)),
            shuffle=True,
        )
        engine = PrivacyEngine(accountant="rdp")
        model, opt, loader = engine.make_private_with_epsilon(
            module=model,
            optimizer=opt,
            data_loader=loader,
            target_epsilon=self.epsilon,
            target_delta=self.delta,
            epochs=self.epochs,
            max_grad_norm=self.max_grad_norm,
        )
        bce = nn.BCEWithLogitsLoss()
        model.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                if xb.shape[0] == 0:
                    continue
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad()
                loss = bce(model(xb).squeeze(-1), yb)
                loss.backward()
                opt.step()
        self._net, self._torch, self._mode = model, torch, "torch"
        self.accounting = (
            f"Opacus RDP accountant: (eps={self.epsilon:g}, delta={self.delta:g}), "
            f"{self.epochs} epochs, clip C={self.max_grad_norm}, noise multiplier "
            f"{getattr(opt, 'noise_multiplier', float('nan')):.3g}; "
            "preprocessor statistics treated as public"
        )
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self._pre.transform(df).astype(np.float32)
        if self._mode == "sklearn":
            return self._sk.predict_proba(X)[:, 1]
        torch = self._torch
        self._net.eval()
        dev = getattr(self, "_device", torch.device("cpu"))
        with torch.no_grad():
            logits = self._net(torch.tensor(X).to(dev)).squeeze(-1)
            return torch.sigmoid(logits).cpu().numpy()
