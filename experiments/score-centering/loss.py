"""Token-level score centering, following arXiv:2609.20807, eq. 6 and appendix A.2."""

import torch

METHODS = ("naive-is", "tis", "sc", "tis-sc")
CENTERED = ("sc", "tis-sc")


def token_objective(method, logp, logq, cap, head_logp=None, head_logq=None):
    """Return a gradient surrogate per sampled token. Only trainer logprobs carry gradients."""
    if method not in METHODS:
        raise ValueError(f"Unknown correction: {method}")
    ratio = (logp.detach() - logq).exp()
    if method == "naive-is":
        return ratio * logp
    if method == "tis":
        return ratio.clamp(max=cap) * logp

    # Approximate the sampler tail by the trainer tail scaled to its observed mass.
    # For TIS the centering term is E_q[w*s], including the weight on the tail.
    with torch.no_grad():
        p = head_logp.double().exp()
        q = head_logq.double().exp()
        rho = (1 - q.sum(-1)).clamp_min(0) / (1 - p.sum(-1)).clamp_min(1e-6)
        if method == "tis-sc":
            head_mass = torch.minimum(p, cap * q)
            tail_scale = (cap * rho).clamp(max=1)
            weight = ratio.clamp(max=cap)
        else:
            head_mass = q
            tail_scale = rho
            weight = 1.0
        residual = head_mass - tail_scale.unsqueeze(-1) * p
    return weight * logp - (residual * head_logp).sum(-1)
