"""Baseline models and metrics. Replace or extend once the challenge is known."""
from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# ---------- metrics ----------
def image_metrics(reference: np.ndarray, estimate: np.ndarray) -> dict:
    """PSNR and SSIM of `estimate` against `reference` (both 2D float arrays)."""
    rng = float(reference.max() - reference.min())
    return {
        "psnr": float(peak_signal_noise_ratio(reference, estimate, data_range=rng)),
        "ssim": float(structural_similarity(reference, estimate, data_range=rng)),
    }


# ---------- classical baseline ----------
def gaussian_denoise(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    return ndimage.gaussian_filter(image, sigma=sigma)


# ---------- Gaussian process (BoTorch / GPyTorch) ----------
def fit_gp(X: np.ndarray, y: np.ndarray):
    """Fit a SingleTaskGP (Matern-5/2, ARD) by maximising the marginal log-likelihood.

    X: (n, d) inputs, y: (n,) or (n, 1) targets. Inputs are normalised to [0, 1]
    and outputs standardised inside the model.
    """
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Normalize, Standardize
    from gpytorch.mlls import ExactMarginalLogLikelihood

    X_t = torch.as_tensor(X, dtype=torch.double)
    y_t = torch.as_tensor(y, dtype=torch.double).reshape(-1, 1)
    model = SingleTaskGP(
        X_t, y_t,
        input_transform=Normalize(d=X_t.shape[-1]),
        outcome_transform=Standardize(m=1),
    )
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model


def gp_predict(model, X: np.ndarray):
    """Posterior mean and standard deviation at X, as numpy arrays."""
    X_t = torch.as_tensor(X, dtype=torch.double)
    with torch.no_grad():
        post = model.posterior(X_t)
    return post.mean.squeeze(-1).numpy(), post.variance.sqrt().squeeze(-1).numpy()


def propose_next(model, bounds: np.ndarray, best_f: float, q: int = 1):
    """Next point(s) to measure by maximising LogExpectedImprovement.

    bounds: (2, d) array of [lower, upper]. Returns a (q, d) numpy array.
    """
    from botorch.acquisition import qLogExpectedImprovement
    from botorch.optim import optimize_acqf

    acq = qLogExpectedImprovement(model, best_f=best_f)
    cand, _ = optimize_acqf(
        acq,
        bounds=torch.as_tensor(bounds, dtype=torch.double),
        q=q, num_restarts=10, raw_samples=256,
    )
    return cand.numpy()
