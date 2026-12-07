from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _sqnr_db(sig_pow: float, noise_pow: float, eps: float = 1e-8) -> float:
    if noise_pow <= 0.0:
        return 100.0
    if sig_pow <= 0.0:
        return max(-100.0, 10.0 * math.log10(eps / (noise_pow + eps)))
    return max(-100.0, min(100.0, 10.0 * math.log10(sig_pow / noise_pow)))


def compute_mu_ratio(x: torch.Tensor, eps: float = 1e-8) -> dict[str, float]:
    """Compute epsilon-safe activation/weight outlier statistics (max/mean, P99.9/mean, kurtosis)."""
    if x.numel() == 0:
        return {"mu_ratio_max_mean": 0.0, "mu_ratio_p999_mean": 0.0, "kurtosis": 0.0}

    x_f = x.detach().to(torch.float32).reshape(-1)
    abs_x = x_f.abs()
    mean_abs = float(abs_x.mean().item())
    max_abs = float(abs_x.max().item())

    n = abs_x.numel()
    k = max(1, min(n, math.ceil(0.999 * n)))
    p999_abs = float(abs_x.kthvalue(k).values.item())

    denom = mean_abs + eps
    mu_max = max_abs / denom
    mu_p999 = p999_abs / denom

    centered = x_f - x_f.mean()
    var = float(centered.pow(2).mean().item())
    if var <= eps:
        kurtosis = 0.0
    else:
        kurtosis = float(centered.pow(4).mean().item()) / (var * var + eps)

    return {
        "mu_ratio_max_mean": mu_max,
        "mu_ratio_p999_mean": mu_p999,
        "kurtosis": kurtosis,
    }


def compute_weight_error(
    w_fp: torch.Tensor,
    w_q: torch.Tensor,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Compute epsilon-safe relative L2 weight error and SQNR (dB)."""
    if w_fp.numel() == 0:
        return {"rel_l2": 0.0, "sqnr_db": 100.0}

    w_fp_f = w_fp.detach().to(torch.float32).reshape(-1)
    w_q_f = w_q.detach().to(device=w_fp_f.device, dtype=torch.float32).reshape(-1)
    diff = w_fp_f - w_q_f

    sig_norm = float(torch.linalg.vector_norm(w_fp_f).item())
    err_norm = float(torch.linalg.vector_norm(diff).item())
    rel_l2 = err_norm / (sig_norm + eps)
    sqnr_db = _sqnr_db(
        float(w_fp_f.pow(2).mean().item()),
        float(diff.pow(2).mean().item()),
        eps=eps,
    )
    return {"rel_l2": rel_l2, "sqnr_db": sqnr_db}


def compute_output_error(
    y_fp: torch.Tensor,
    y_q: torch.Tensor,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Compute epsilon-safe unit/module output MSE, cosine similarity, and SQNR (dB)."""
    if y_fp.numel() == 0:
        return {"mse": 0.0, "cosine": 1.0, "sqnr_db": 100.0}

    y_fp_f = y_fp.detach().to(torch.float32).reshape(-1)
    y_q_f = y_q.detach().to(device=y_fp_f.device, dtype=torch.float32).reshape(-1)
    diff = y_fp_f - y_q_f

    mse = float(diff.pow(2).mean().item())
    norm_fp = float(torch.linalg.vector_norm(y_fp_f).item())
    norm_q = float(torch.linalg.vector_norm(y_q_f).item())
    if norm_fp <= eps and norm_q <= eps:
        cosine = 1.0
    elif norm_fp <= eps or norm_q <= eps:
        cosine = 0.0
    else:
        cosine = max(-1.0, min(1.0, float(torch.dot(y_fp_f, y_q_f).item()) / (norm_fp * norm_q + eps)))

    sqnr_db = _sqnr_db(float(y_fp_f.pow(2).mean().item()), mse, eps=eps)
    return {"mse": mse, "cosine": cosine, "sqnr_db": sqnr_db}


def compute_kl_and_ppl(
    logits_fp: torch.Tensor,
    logits_q: torch.Tensor,
    target_ids: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Compute exact token-averaged KL(P_fp || P_q) and perplexity delta without overflow/NaN."""
    del eps
    if logits_fp.numel() == 0:
        return {"kl_div": 0.0, "ppl_fp": 1.0, "ppl_q": 1.0, "ppl_delta": 0.0}

    l_fp = logits_fp.detach().to(torch.float32)
    l_q = logits_q.detach().to(device=l_fp.device, dtype=torch.float32)
    vocab = int(l_fp.shape[-1])
    l_fp_2d = l_fp.reshape(-1, vocab)
    l_q_2d = l_q.reshape(-1, vocab)

    log_p_fp = F.log_softmax(l_fp_2d, dim=-1)
    log_p_q = F.log_softmax(l_q_2d, dim=-1)
    p_fp = log_p_fp.exp()
    kl_terms = torch.where(p_fp > 0.0, p_fp * (log_p_fp - log_p_q), torch.zeros_like(p_fp))
    kl_div = max(0.0, float(kl_terms.sum(dim=-1).mean().item()))

    if target_ids is None:
        l_fp_ce, l_q_ce = l_fp_2d, l_q_2d
        t_flat = l_fp_2d.argmax(dim=-1)
    else:
        t = target_ids.detach().to(device=l_fp.device, dtype=torch.long)
        if l_fp.ndim == 3 and t.ndim == 2 and t.shape[1] == l_fp.shape[1] - 1:
            l_fp_ce = l_fp[:, :-1, :].reshape(-1, vocab)
            l_q_ce = l_q[:, :-1, :].reshape(-1, vocab)
        else:
            l_fp_ce, l_q_ce = l_fp_2d, l_q_2d
        t_flat = t.reshape(-1)
        if (t_flat < 0).any() or (t_flat >= vocab).any():
            t_flat = t_flat.remainder(vocab)

    ce_fp = float(F.cross_entropy(l_fp_ce, t_flat, reduction="mean").item())
    ce_q = float(F.cross_entropy(l_q_ce, t_flat, reduction="mean").item())
    ppl_fp = math.exp(min(ce_fp, 40.0))
    ppl_q = math.exp(min(ce_q, 40.0))
    return {
        "kl_div": kl_div,
        "ppl_fp": ppl_fp,
        "ppl_q": ppl_q,
        "ppl_delta": ppl_q - ppl_fp,
    }
