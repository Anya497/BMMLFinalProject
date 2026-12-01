"""Distribution metrics on feature sets: Frechet distance (FID / FD_DINO) and k-NN Precision/Recall."""

import numpy as np
import torch


def gaussian_stats(feats: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    f = feats.double().cpu().numpy()
    return f.mean(0), np.cov(f, rowvar=False)


def frechet_distance(mu1, sigma1, mu2, sigma2) -> float:
    """||mu1-mu2||^2 + Tr(S1 + S2 - 2 (S1^1/2 S2 S1^1/2)^1/2), trace term via eigenvalues of the symmetric PSD product."""
    mu1, mu2, s1, s2 = (torch.as_tensor(a, dtype=torch.float64) for a in (mu1, mu2, sigma1, sigma2))
    w, v = torch.linalg.eigh(s1)
    s1_half = (v * w.clamp_min(0).sqrt()) @ v.T
    m = s1_half @ s2 @ s1_half
    tr_covmean = torch.linalg.eigvalsh((m + m.T) / 2).clamp_min(0).sqrt().sum()
    diff = mu1 - mu2
    return float(diff @ diff + s1.trace() + s2.trace() - 2 * tr_covmean)


@torch.no_grad()
def _knn_radii(x: torch.Tensor, k: int, chunk: int = 2000) -> torch.Tensor:
    r = []
    for i in range(0, x.shape[0], chunk):
        d = torch.cdist(x[i : i + chunk], x)
        r.append(d.kthvalue(k + 1, dim=1).values)  # +1 skips the point itself
    return torch.cat(r)


@torch.no_grad()
def _coverage_frac(query: torch.Tensor, ref: torch.Tensor, ref_radii: torch.Tensor, chunk: int = 2000) -> float:
    """Fraction of query points inside at least one k-NN ball of ref."""
    inside = []
    for i in range(0, query.shape[0], chunk):
        d = torch.cdist(query[i : i + chunk], ref)
        inside.append((d <= ref_radii[None, :]).any(dim=1))
    return torch.cat(inside).float().mean().item()


def precision_recall(real: torch.Tensor, fake: torch.Tensor, k: int = 3, device: str = "cuda") -> tuple[float, float]:
    """Kynkaanniemi et al. 2019 improved precision/recall (k-NN manifolds)."""
    real, fake = real.to(device).float(), fake.to(device).float()
    precision = _coverage_frac(fake, real, _knn_radii(real, k))
    recall = _coverage_frac(real, fake, _knn_radii(fake, k))
    return precision, recall
