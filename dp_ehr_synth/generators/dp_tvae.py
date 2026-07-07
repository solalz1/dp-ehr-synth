"""DP-TVAE: a tabular variational autoencoder trained with DP-SGD (Opacus).

This is the DP-VAE family of the thesis. Architecture follows the TVAE
pattern (Xu et al., 2019) in simplified form:

* Transform: continuous columns standardised; categorical columns one-hot.
* Encoder MLP -> (mu, logvar); reparameterised z; decoder MLP -> per-column
  heads: Gaussian mean for continuous (unit decoder variance), logits for
  categorical.
* Loss: reconstruction (MSE for continuous, cross-entropy per categorical)
  + KL(q(z|x) || N(0, I)).
* Privacy: Opacus ``PrivacyEngine.make_private_with_epsilon`` (RDP
  accountant): per-sample gradient clipping at ``max_grad_norm`` and
  Gaussian noise calibrated so the full training run consumes
  (target_epsilon, target_delta). The data-dependent transformer statistics
  (per-column mean/std and category vocabularies) are treated as public,
  the same simplification made for the independent baseline; the thesis
  flags this explicitly.
* epsilon = inf: identical training loop without the privacy engine.

Sampling: z ~ N(0, I) -> decoder; categorical columns sampled from the
softmax (not argmax), continuous de-standardised and clipped to observed
public bounds.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..data.base import DatasetBundle
from .base import BaseDPGenerator, register_generator


class _MixedTransformer:
    """One-hot + standardise; inverse-transform back to a dataframe."""

    def fit(self, df: pd.DataFrame, continuous: list[str]):
        self.columns = list(df.columns)
        self.continuous = [c for c in self.columns if c in continuous]
        self.categorical = [c for c in self.columns if c not in continuous]
        self.mu = {c: float(df[c].mean()) for c in self.continuous}
        self.sd = {c: float(df[c].std() or 1.0) for c in self.continuous}
        self.lo = {c: float(df[c].min()) for c in self.continuous}
        self.hi = {c: float(df[c].max()) for c in self.continuous}
        self.cats = {
            c: sorted(df[c].astype(str).unique()) for c in self.categorical
        }
        self.spans: list[tuple[str, str, int]] = []  # (col, kind, width)
        for c in self.continuous:
            self.spans.append((c, "cont", 1))
        for c in self.categorical:
            self.spans.append((c, "cat", len(self.cats[c])))
        self.width = sum(w for _, _, w in self.spans)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        for c, kind, w in self.spans:
            if kind == "cont":
                v = (df[c].to_numpy(dtype=float) - self.mu[c]) / self.sd[c]
                parts.append(v.reshape(-1, 1))
            else:
                idx = pd.Categorical(
                    df[c].astype(str), categories=self.cats[c]
                ).codes
                oh = np.zeros((len(df), w))
                valid = idx >= 0
                oh[np.arange(len(df))[valid], idx[valid]] = 1.0
                parts.append(oh)
        return np.concatenate(parts, axis=1).astype(np.float32)

    def inverse(self, X: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
        out, pos = {}, 0
        for c, kind, w in self.spans:
            block = X[:, pos : pos + w]
            pos += w
            if kind == "cont":
                v = block[:, 0] * self.sd[c] + self.mu[c]
                out[c] = np.clip(v, self.lo[c], self.hi[c])
            else:
                z = block - block.max(axis=1, keepdims=True)
                p = np.exp(z)
                p /= p.sum(axis=1, keepdims=True)
                draws = [rng.choice(w, p=p[i]) for i in range(len(p))]
                out[c] = np.asarray(self.cats[c], dtype=object)[draws]
        return pd.DataFrame(out)[self.columns]


@register_generator
class DPTVAE(BaseDPGenerator):
    name = "dp_tvae"

    def fit(self, train_df: pd.DataFrame, bundle: DatasetBundle) -> None:
        try:
            import torch
            from torch import nn
            from torch.utils.data import DataLoader, TensorDataset
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "dp_tvae needs torch (+ opacus for finite epsilon); "
                "pip install -r requirements-dp.txt"
            ) from e

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self._rng = np.random.default_rng(self.seed)

        # Device selection. Honours params["device"] ("cpu"/"cuda"/"auto",
        # default "auto"); uses CUDA only when actually available, so the CPU
        # path is unchanged on machines without a GPU. NOTE: GPU execution uses
        # a different RNG stream than CPU, so per-seed synthetic samples differ
        # between CPU and GPU runs (both are valid draws at the same (eps,
        # delta); the sweep reports distributions over seeds).
        want = str(self.params.get("device", "auto")).lower()
        use_cuda = torch.cuda.is_available() and want in ("auto", "cuda")
        device = torch.device("cuda" if use_cuda else "cpu")
        if device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        self._device = device

        p = self.params
        latent = int(p.get("latent_dim", 32))
        hidden = int(p.get("hidden_dim", 128))
        epochs = int(p.get("epochs", 100))
        batch = int(p.get("batch_size", 256))
        lr = float(p.get("lr", 1e-3))
        beta = float(p.get("kl_beta", 1.0))
        max_grad_norm = float(p.get("max_grad_norm", 1.0))

        self._tf = _MixedTransformer().fit(train_df, bundle.continuous)
        X = torch.tensor(self._tf.transform(train_df))
        loader = DataLoader(
            TensorDataset(X), batch_size=min(batch, len(X)), shuffle=True
        )

        d = self._tf.width

        class VAE(nn.Module):
            def __init__(self):
                super().__init__()
                self.enc = nn.Sequential(
                    nn.Linear(d, hidden), nn.ReLU(),
                    nn.Linear(hidden, hidden), nn.ReLU(),
                )
                self.mu = nn.Linear(hidden, latent)
                self.logvar = nn.Linear(hidden, latent)
                self.dec = nn.Sequential(
                    nn.Linear(latent, hidden), nn.ReLU(),
                    nn.Linear(hidden, hidden), nn.ReLU(),
                    nn.Linear(hidden, d),
                )

            def forward(self, x):
                h = self.enc(x)
                mu, logvar = self.mu(h), self.logvar(h)
                z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
                return self.dec(z), mu, logvar

        model = VAE().to(self._device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        self._accounting = "epsilon=inf: standard (non-private) training"
        if self.is_private:
            from opacus import PrivacyEngine

            engine = PrivacyEngine(accountant="rdp")
            model, optimizer, loader = engine.make_private_with_epsilon(
                module=model,
                optimizer=optimizer,
                data_loader=loader,
                target_epsilon=self.epsilon,
                target_delta=self.delta,
                epochs=epochs,
                max_grad_norm=max_grad_norm,
            )
            self._accounting = (
                f"Opacus RDP accountant: target (eps={self.epsilon:g}, "
                f"delta={self.delta:g}) over {epochs} epochs, "
                f"clip C={max_grad_norm}, noise multiplier "
                f"{getattr(optimizer, 'noise_multiplier', float('nan')):.3g}; "
                "transformer statistics treated as public"
            )

        spans = self._tf.spans

        def loss_fn(recon, x, mu, logvar):
            total, pos = 0.0, 0
            for _, kind, w in spans:
                r, t = recon[:, pos : pos + w], x[:, pos : pos + w]
                pos += w
                if kind == "cont":
                    total = total + torch.nn.functional.mse_loss(
                        r, t, reduction="mean"
                    )
                else:
                    total = total + torch.nn.functional.cross_entropy(
                        r, t.argmax(dim=1), reduction="mean"
                    )
            kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            return total + beta * kl

        model.train()
        for _ in range(epochs):
            for (xb,) in loader:
                if xb.shape[0] == 0:
                    continue
                xb = xb.to(self._device)
                optimizer.zero_grad()
                recon, mu, logvar = model(xb)
                loss = loss_fn(recon, xb, mu, logvar)
                loss.backward()
                optimizer.step()

        self._model = model
        self._latent = latent
        self._torch = torch

    def sample(self, n: int) -> pd.DataFrame:
        torch = self._torch
        model = self._model
        model.eval()
        dec = model._module.dec if hasattr(model, "_module") else model.dec
        device = getattr(self, "_device", torch.device("cpu"))
        with torch.no_grad():
            z = torch.randn(n, self._latent, device=device)
            X = dec(z).cpu().numpy()
        return self._tf.inverse(X, self._rng)

    def privacy_accounting(self) -> str:
        return self._accounting
