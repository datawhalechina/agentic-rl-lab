"""Future-KL influence and a token-mean clipped policy surrogate (arXiv:2603.19835)."""

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch


def _finite(name, value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


def _validate_scan(decay_rate, gamma, chunk_size):
    _finite("decay_rate", decay_rate)
    if decay_rate <= 0:
        raise ValueError("decay_rate must be positive")
    if gamma is not None:
        _finite("gamma", gamma)
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")


@dataclass(frozen=True)
class FIPOConfig:
    decay_rate: float = 32.0
    gamma: float | None = None
    alpha: float = 1.0
    kl_mode: Literal["k1", "k2", "k3"] = "k1"
    clip_low: float | None = 1.0
    clip_high: float | None = 1.2
    safety_threshold: float | None = 2.0
    safety_min_weight: float = 0.5
    max_future_kl: float = 20.0
    eps_clip_low: float = 0.2
    eps_clip_high: float = 0.28
    dual_clip: float | None = 3.0
    dual_clip_participation_mask: bool = True
    chunk_size: int = 128

    def __post_init__(self):
        _validate_scan(self.decay_rate, self.gamma, self.chunk_size)
        if self.kl_mode not in ("k1", "k2", "k3"):
            raise ValueError("Unknown KL mode")
        if type(self.dual_clip_participation_mask) is not bool:
            raise ValueError("dual_clip_participation_mask must be boolean")
        for name in (
            "alpha",
            "safety_min_weight",
            "max_future_kl",
            "eps_clip_low",
            "eps_clip_high",
        ):
            _finite(name, getattr(self, name))
        for name in ("clip_low", "clip_high", "safety_threshold", "dual_clip"):
            value = getattr(self, name)
            if value is not None:
                _finite(name, value)
        if self.alpha < 0 or self.max_future_kl <= 0:
            raise ValueError("Expected alpha >= 0 and max_future_kl > 0")
        if self.clip_low is not None and self.clip_low < 0:
            raise ValueError("clip_low must be nonnegative")
        if self.clip_high is not None and self.clip_high <= 0:
            raise ValueError("clip_high must be positive")
        if (
            self.clip_low is not None
            and self.clip_high is not None
            and self.clip_low > self.clip_high
        ):
            raise ValueError("clip_low exceeds clip_high")
        if self.safety_threshold is not None and self.safety_threshold <= 0:
            raise ValueError("safety_threshold must be positive")
        if not 0 <= self.safety_min_weight <= 1:
            raise ValueError("safety_min_weight must be in [0, 1]")
        if not 0 <= self.eps_clip_low < 1 or self.eps_clip_high < 0:
            raise ValueError("Expected eps_clip_low in [0, 1) and eps_clip_high >= 0")
        if self.dual_clip is not None and self.dual_clip <= 1:
            raise ValueError("dual_clip must exceed 1")

    def effective_gamma(self) -> float:
        return self.gamma if self.gamma is not None else 2.0 ** (-1.0 / self.decay_rate)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FIPOConfig":
        return cls(**data)


FIPO_DEFAULT_CONFIG = FIPOConfig()
GRPO_BASELINE_CONFIG = FIPOConfig(
    alpha=0.0,
    eps_clip_low=0.2,
    eps_clip_high=0.2,
    dual_clip=None,
    safety_threshold=None,
)


def _check_shapes(first, *others):
    if first.ndim != 2 or any(x.shape != first.shape for x in others):
        raise ValueError("Expected matching (batch, length) tensors")


def _dtype(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def compute_token_kl_divergence(log_probs, old_log_probs, kl_mode="k1"):
    _check_shapes(log_probs, old_log_probs)
    with torch.autocast(device_type=log_probs.device.type, enabled=False):
        dtype = _dtype(log_probs)
        delta = log_probs.to(dtype) - old_log_probs.to(dtype)
        if kl_mode == "k1":
            return delta
        if kl_mode == "k2":
            return 0.5 * delta.square()
        if kl_mode == "k3":
            neg = (-delta).clamp(-20, 20)
            return torch.expm1(neg) - neg
        raise ValueError(f"Unknown KL mode: {kl_mode}")


def compute_discounted_future_kl(
    log_ratio,
    response_mask,
    decay_rate=32.0,
    *,
    gamma=None,
    participation_mask=None,
    chunk_size=128,
):
    """Scan inclusive suffixes. A gap consumes time, even though its output is zero."""
    _validate_scan(decay_rate, gamma, chunk_size)
    _check_shapes(log_ratio, response_mask)
    active = response_mask > 0
    participating = active
    if participation_mask is not None:
        _check_shapes(log_ratio, participation_mask)
        participating = active & (participation_mask > 0)

    with torch.autocast(device_type=log_ratio.device.type, enabled=False):
        dtype = _dtype(log_ratio)
        values = torch.where(participating, log_ratio.to(dtype), 0.0)
        if not values.numel() or gamma == 0:
            return values
        if gamma == 1:
            suffix = values.flip(1).cumsum(1).flip(1)
            return torch.where(active, suffix, 0.0)

        batch, length = values.shape
        width = min(chunk_size, length)
        d = torch.arange(width + 1, device=values.device, dtype=dtype)
        if gamma is None:
            discounts = torch.exp2(-d / max(float(decay_rate), torch.finfo(dtype).tiny))
        else:
            discounts = torch.exp(d * math.log(gamma))
            discounts[0] = 1.0

        # Column i sums contributions j >= i within a block. Right padding leaves
        # the final suffix unchanged. Only this small triangular matrix is dense.
        idx = torch.arange(width, device=values.device)
        distance = idx[:, None] - idx[None, :]
        kernel = discounts[distance.clamp_min(0)].masked_fill_(distance < 0, 0)
        blocks = torch.nn.functional.pad(values, (0, -length % width)).view(
            batch, -1, width
        )
        local = blocks @ kernel

        # Carry is the unmasked suffix at the next block's first position.
        tail = discounts[1:].flip(0)
        suffixes = [local[:, -1]]
        for i in range(local.size(1) - 2, -1, -1):
            suffixes.append(local[:, i] + suffixes[-1][:, :1] * tail)
        result = torch.cat(suffixes[::-1], dim=1)[:, :length]
        return torch.where(active, result, 0.0)


def _safe_inputs(log_probs, old_log_probs, advantages, response_mask):
    _check_shapes(log_probs, old_log_probs, advantages, response_mask)
    active = response_mask > 0
    dtype = _dtype(log_probs)
    current, old, adv = (
        torch.where(active, x.to(dtype), 0.0)
        for x in (log_probs, old_log_probs, advantages)
    )
    return active, current, old, adv


@torch.no_grad()
def compute_fipo_influence(
    log_probs, old_log_probs, advantages, response_mask, config=FIPO_DEFAULT_CONFIG
):
    with torch.autocast(device_type=log_probs.device.type, enabled=False):
        active, current, old, adv = _safe_inputs(
            log_probs, old_log_probs, advantages, response_mask
        )
        weight, info = _influence(active, current, old, adv, config, log_probs.dtype)
        if log_probs.is_floating_point():
            weight = weight.to(log_probs.dtype)
        info["influence_weight"] = weight
        return weight, info


@torch.no_grad()
def _influence(active, current, old, adv, config, out_dtype):
    # Retain the input dtype's exponent limit without rounding the policy weights.
    if not out_dtype.is_floating_point:
        out_dtype = current.dtype
    ratio = (current - old).clamp(-20, 20).exp()
    token_kl = compute_token_kl_divergence(current, old, config.kl_mode)
    participating = active
    if config.dual_clip_participation_mask and config.dual_clip is not None:
        participating = active & (ratio <= config.dual_clip)
    future = compute_discounted_future_kl(
        token_kl,
        active,
        config.decay_rate,
        gamma=config.gamma,
        participation_mask=participating,
        chunk_size=config.chunk_size,
    )
    target_max = min(torch.finfo(current.dtype).max, torch.finfo(out_dtype).max)
    limit = min(float(config.max_future_kl), 0.5 * math.log(target_max))
    scaled = config.alpha * future if config.alpha else torch.zeros_like(future)
    raw = scaled.clamp(min=-float(config.max_future_kl), max=limit).exp()
    weight = raw
    clipped = torch.zeros_like(active)
    # Alpha zero disables weighting even when the interval excludes unity.
    if config.alpha and config.clip_low is not None:
        lower = min(config.clip_low, target_max)
        weight = weight.clamp_min(lower)
        clipped |= raw < lower
    if config.alpha and config.clip_high is not None:
        upper = min(config.clip_high, target_max)
        weight = weight.clamp_max(upper)
        clipped |= raw > upper

    safety = torch.zeros_like(active)
    if config.safety_threshold is not None:
        safety = active & (adv < 0) & (ratio > config.safety_threshold)
        # Use raw directly so a lower range bound of 1 cannot erase attenuation.
        weight = torch.where(safety, raw.clamp(config.safety_min_weight, 1.0), weight)
    weight = torch.where(active, weight, 1.0)
    return weight, {
        "future_kl": future,
        "raw_weight": raw,
        "safety_triggered": safety,
        "clipped": active & ~safety & clipped,
        "participating": participating,
    }


def compute_fipo_policy_loss(
    log_probs, old_log_probs, advantages, response_mask, config=FIPO_DEFAULT_CONFIG
):
    """Differentiate the PPO surrogate with influence held fixed."""
    with torch.autocast(device_type=log_probs.device.type, enabled=False):
        active, current, old, adv = _safe_inputs(
            log_probs, old_log_probs.detach(), advantages.detach(), response_mask
        )
        weight, info = _influence(active, current, old, adv, config, log_probs.dtype)
        delta = current - old
        ratio = delta.clamp(-20, 20).exp()
        mod_adv = adv * weight
        pg1 = -mod_adv * ratio
        pg2 = -mod_adv * ratio.clamp(1 - config.eps_clip_low, 1 + config.eps_clip_high)
        losses = torch.maximum(pg1, pg2)
        dual = torch.zeros_like(active)
        if config.dual_clip is not None:
            bound = -mod_adv * config.dual_clip
            dual = active & (mod_adv < 0) & (bound < losses)
            losses = torch.where(mod_adv < 0, torch.minimum(bound, losses), losses)

        # A zero mask also keeps a differentiable zero for empty or non-finite padding.
        count = active.sum().clamp_min(1)
        loss = (losses * active).sum() / count
        with torch.no_grad():
            fields = {
                "fipo/future_kl_mean": info["future_kl"],
                "fipo/influence_mean": weight,
                "fipo/clip_frac": info["clipped"],
                "fipo/safety_frac": info["safety_triggered"],
                "ppo/kl": 0.5 * delta.square(),
                "ppo/kl_signed": delta,
                "ppo/clipfrac": pg2 > pg1,
                "ppo/dual_clipfrac": dual,
                "ppo/ratio_mean": ratio,
            }
            means = (
                torch.stack(
                    [(x.to(current.dtype) * active).sum() for x in fields.values()]
                )
                / count
            )
            metrics = dict(zip(fields, means.tolist(), strict=True))
            metrics["ppo/loss"] = loss.item()
        return loss, metrics
