"""Offline numerical references, gradient checks and chapter integration tests."""

import json
import math
import random
import sys
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
from unittest.mock import Mock

import analysis
import data
import eval as evaluation
import pytest
import torch
import train
from loss import (
    FIPO_DEFAULT_CONFIG,
    GRPO_BASELINE_CONFIG,
    FIPOConfig,
    compute_discounted_future_kl,
    compute_fipo_influence,
    compute_fipo_policy_loss,
    compute_token_kl_divergence,
)
from reward import canonical_answer, extract_boxed, judge, reference_answer
from rollout import Sample, compute_group_advantages, named_client

DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
METRICS = {
    "fipo/future_kl_mean",
    "fipo/influence_mean",
    "fipo/clip_frac",
    "fipo/safety_frac",
    "ppo/kl",
    "ppo/kl_signed",
    "ppo/clipfrac",
    "ppo/dual_clipfrac",
    "ppo/ratio_mean",
    "ppo/loss",
}


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def dense(values, mask, gamma, participation=None):
    n = values.size(1)
    positions = torch.arange(n)
    distance = positions[None, :] - positions[:, None]
    matrix = torch.pow(gamma, distance.clamp_min(0).double()).triu()
    valid = mask > 0
    if participation is not None:
        valid &= participation > 0
    inputs = torch.where(valid, values.double(), 0.0)
    return torch.where(mask > 0, inputs @ matrix.T, 0.0)


@pytest.mark.parametrize("width", [1, 3, 7, 16, 64, 128, 512])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("gamma", [None, 0.0, 0.73, 1.0])
def test_dense_parity(width, dtype, gamma):
    rng = torch.Generator().manual_seed(107)
    values = torch.randn(4, 167, generator=rng, dtype=dtype) * 0.03
    mask = torch.ones_like(values)
    mask[1, ::3] = 0
    mask[2, :8] = -1
    mask[2, 151:] = 0
    mask[3] = 0
    participation = torch.ones_like(mask)
    participation[1:3, 4::7] = 0
    values[(mask <= 0) | (participation == 0)] = math.nan
    expected = dense(
        values, mask, 2 ** (-1 / 32) if gamma is None else gamma, participation
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = compute_discounted_future_kl(
            values,
            mask,
            gamma=gamma,
            participation_mask=participation,
            chunk_size=width,
        )
    assert actual.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    assert (actual.double() - expected).abs().max() < (
        1e-12 if dtype == torch.float64 else 1e-6
    )
    assert not actual[mask <= 0].any()


@pytest.mark.parametrize("gamma", [0.0, 1.0, None])
def test_fully_masked_scan(gamma):
    for dtype in DTYPES:
        x = torch.full((2, 135), math.nan, dtype=dtype, requires_grad=True)
        zero, one = torch.zeros_like(x), torch.ones_like(x)
        for mask, participation in [(zero, one), (one, zero)]:
            out = compute_discounted_future_kl(
                x, mask, gamma=gamma, participation_mask=participation
            )
            assert out.dtype == (
                torch.float64 if dtype == torch.float64 else torch.float32
            )
            assert not out.any() and not torch.autograd.grad(out.sum(), x)[0].any()


@pytest.mark.parametrize("length", [4096, 8192])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_scalar_long(length, dtype):
    rng = torch.Generator().manual_seed(length)
    values = torch.randn(2, length, dtype=dtype, generator=rng) * 0.05
    mask = torch.rand(values.shape, generator=rng) > 0.15
    expected = analysis._reference(values, mask, 32.0)
    for width in (1, 3, 7, 16, 64, 128, 512):
        actual = compute_discounted_future_kl(values, mask, chunk_size=width)
        assert (actual.double() - expected).abs().max() < (
            1e-12 if dtype == torch.float64 else 1e-6
        )


@pytest.mark.parametrize("shape", [(0, 8), (4, 0), (3, 1), (0, 0)])
@pytest.mark.parametrize("dtype", DTYPES)
def test_empty_and_singleton(shape, dtype):
    values = torch.ones(shape, dtype=dtype)
    result = compute_discounted_future_kl(values, values)
    assert result.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    assert torch.equal(result, values)


def test_inclusive_and_gap_distances():
    values = torch.tensor([[2.0, 3.0, math.inf, 8.0]])
    mask = torch.tensor([[1, 1, 0, 1]])
    p = torch.tensor([[1, 0, 1, 1]])
    for gamma, expected in [
        (0.0, [2, 0, 0, 8]),
        (0.5, [3, 2, 0, 8]),
        (1.0, [10, 8, 0, 8]),
    ]:
        result = compute_discounted_future_kl(
            values, mask, gamma=gamma, participation_mask=p, chunk_size=2
        )
        assert result.tolist() == [expected]
    assert compute_discounted_future_kl(values, mask, decay_rate=5e-324).tolist() == [
        [2, 3, 0, 8]
    ]
    assert compute_discounted_future_kl(values, mask, gamma=5e-324).tolist() == [
        [2, 3, 0, 8]
    ]


@pytest.mark.parametrize("dtype", DTYPES)
def test_kl_modes(dtype):
    x = torch.tensor([[-40, -1, -1e-4, 0, 1e-4, 1, 40]], dtype=dtype)
    zero = torch.zeros_like(x)
    delta = x if dtype == torch.float64 else x.float()
    neg = -delta.clamp(-20, 20)
    for mode, ref in [
        ("k1", delta),
        ("k2", 0.5 * delta.square()),
        ("k3", neg.expm1() - neg),
    ]:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = compute_token_kl_divergence(x, zero, mode)
        assert actual.dtype == ref.dtype and torch.equal(actual, ref)
        assert (actual.min() < 0).item() == (mode == "k1")
        assert not compute_token_kl_divergence(x, x, mode).any()
    with pytest.raises(ValueError):
        compute_token_kl_divergence(x, x, "other")


def test_invalid_shapes():
    x = torch.ones(1, 3)
    for fn in (compute_token_kl_divergence, compute_discounted_future_kl):
        with pytest.raises(ValueError):
            fn(x[0], x[0])
        with pytest.raises(ValueError):
            fn(x, x.T)
    with pytest.raises(ValueError):
        compute_discounted_future_kl(x, x, participation_mask=x.T)
    for fn in (compute_fipo_influence, compute_fipo_policy_loss):
        with pytest.raises(ValueError):
            fn(x, x, x.T, x)
        with pytest.raises(ValueError):
            fn(x[0], x[0], x[0], x[0])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_grpo_bit_exact(dtype):
    rng = torch.Generator().manual_seed(23)
    x = torch.randn(3, 37, dtype=dtype, generator=rng, requires_grad=True)
    old = torch.randn(3, 37, dtype=dtype, generator=rng)
    adv = torch.randn(3, 37, dtype=dtype, generator=rng)
    mask = torch.rand(3, 37, generator=rng) > 0.45
    loss, metrics = compute_fipo_policy_loss(x, old, adv, mask, GRPO_BASELINE_CONFIG)
    ratio = (x - old).exp()
    ref = (
        torch.maximum(-adv * ratio, -adv * ratio.clamp(0.8, 1.2)) * mask
    ).sum() / mask.sum()
    assert torch.equal(loss, ref)
    assert torch.equal(torch.autograd.grad(loss, x)[0], torch.autograd.grad(ref, x)[0])
    assert set(metrics) == METRICS and metrics["fipo/influence_mean"] == 1
    assert metrics["ppo/kl_signed"] == pytest.approx((x - old)[mask].mean().item())
    assert metrics["ppo/kl"] == pytest.approx(
        0.5 * (x - old)[mask].square().mean().item()
    )
    assert metrics["ppo/ratio_mean"] == pytest.approx(ratio[mask].mean().item())


@pytest.mark.parametrize("low,high", [(1.0, 1.2), (1.1, 1.2), (None, 0.8)])
def test_alpha_zero_disables_influence(low, high):
    cfg = FIPOConfig(alpha=0.0, clip_low=low, clip_high=high)
    x = torch.tensor([[0.1, 0.4, 1.0, 1.5, -0.3]], requires_grad=True)
    adv = torch.tensor([[1.0, 1.0, -1.0, -1.0, -1.0]])
    args = x, torch.zeros_like(x), adv, torch.ones_like(x)
    weight, info = compute_fipo_influence(*args, cfg)
    assert torch.equal(weight, torch.ones_like(x))
    assert not info["clipped"].any()
    assert info["safety_triggered"].tolist() == [[False, False, True, True, False]]
    loss, metrics = compute_fipo_policy_loss(*args, cfg)
    ratio = x.exp()
    ppo = torch.maximum(-adv * ratio, -adv * ratio.clamp(0.8, 1.28))
    ref = torch.where(adv < 0, torch.minimum(ppo, -3 * adv), ppo).mean()
    assert metrics["fipo/influence_mean"] == 1 and metrics["fipo/clip_frac"] == 0
    assert torch.equal(loss, ref)
    assert torch.equal(torch.autograd.grad(loss, x)[0], torch.autograd.grad(ref, x)[0])


@pytest.mark.parametrize("dtype", DTYPES)
def test_policy_loss_autocast(dtype):
    x = torch.tensor(
        [[0.05, -0.19, 0.27, 0.9, -0.82, math.nan]], dtype=dtype, requires_grad=True
    )
    old = torch.zeros_like(x, requires_grad=True)
    adv = torch.tensor([[1, -1, 1, -1, 1, 0]], dtype=dtype, requires_grad=True)
    mask = adv != 0
    work = torch.float64 if dtype == torch.float64 else torch.float32
    ref_x = x.detach().to(work).requires_grad_()
    ref, stats = compute_fipo_policy_loss(
        ref_x, old.detach().to(work), adv.detach().to(work), mask, FIPO_DEFAULT_CONFIG
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, metrics = compute_fipo_policy_loss(x, old, adv, mask)
    assert loss.dtype == work and torch.equal(loss, ref)
    assert set(metrics) == METRICS and metrics == stats
    loss.backward()
    assert torch.equal(x.grad, torch.autograd.grad(ref, ref_x)[0].to(dtype))
    assert old.grad is None and adv.grad is None


def test_default_policy_metrics():
    ratios = torch.tensor([1.1, 1.5, 2.5, 4.0, 0.5, 9.0], dtype=torch.float64)
    x = ratios.log()[:, None]
    adv = torch.tensor([[1], [1], [-1], [-1], [-1], [0]])
    loss, metrics = compute_fipo_policy_loss(x, torch.zeros_like(x), adv, adv != 0)
    expected = (-1.1 * 1.1 - 1.2 * 1.28 + 2.5 + 3.0 + 0.8) / 5
    assert loss.item() == pytest.approx(expected)
    assert metrics == pytest.approx(
        {
            "fipo/future_kl_mean": math.log(1.1 * 1.5 * 2.5 * 0.5) / 5,
            "fipo/influence_mean": (1.1 + 1.2 + 3) / 5,
            "fipo/clip_frac": 2 / 5,
            "fipo/safety_frac": 2 / 5,
            "ppo/kl": 0.5 * x[:5].square().mean().item(),
            "ppo/kl_signed": x[:5].mean().item(),
            "ppo/clipfrac": 2 / 5,
            "ppo/dual_clipfrac": 1 / 5,
            "ppo/ratio_mean": ratios[:5].mean().item(),
            "ppo/loss": expected,
        }
    )


@pytest.mark.parametrize("shape", [(2, 7), (0, 8), (4, 0)])
def test_empty_mask_zero_grad(shape):
    x = torch.full(shape, math.nan, requires_grad=True)
    loss, metrics = compute_fipo_policy_loss(x, x, x, torch.zeros_like(x))
    assert loss.item() == 0 and loss.requires_grad and loss.device == x.device
    assert set(metrics) == METRICS and all(
        type(v) is float and v == 0 for v in metrics.values()
    )
    loss.backward()
    assert torch.equal(x.grad, torch.zeros_like(x))


@pytest.mark.parametrize("mode", ["k1", "k2", "k3"])
def test_nonfinite_padding(mode):
    mask = torch.tensor([[True, False, True, False, False]])
    x = torch.tensor([[0.1, math.nan, -0.2, math.inf, -math.inf]], requires_grad=True)
    old = torch.tensor([[0.0, math.inf, 0.1, math.nan, -math.inf]])
    adv = torch.tensor([[-1.0, -math.inf, 1.0, math.inf, math.nan]])
    cfg = FIPOConfig(kl_mode=mode)
    w, info = compute_fipo_influence(x, old, adv, mask, cfg)
    assert (w[~mask] == 1).all() and all(torch.isfinite(t).all() for t in info.values())
    loss, metrics = compute_fipo_policy_loss(x, old, adv, mask, cfg)
    clean = [torch.where(mask, t, 0.0) for t in (x, old, adv)]
    ref, stats = compute_fipo_policy_loss(*clean, mask, cfg)
    assert torch.equal(loss, ref) and metrics == stats
    loss.backward()
    assert torch.isfinite(x.grad).all() and not x.grad[~mask].any()


@pytest.mark.parametrize(
    "ratio,adv,raw,expected,safety,clipped",
    [
        (2.5, -1, 0.7, 0.7, True, False),
        (2.5, -1, 0.2, 0.5, True, False),
        (2.5, -1, 1.5, 1.0, True, False),
        (2.5, 1, 1.5, 1.2, False, True),
        (2.0, -1, 0.7, 1.0, False, True),
        (1.5, -1, 1.1, 1.1, False, False),
    ],
)
def test_safety_before_range(ratio, adv, raw, expected, safety, clipped):
    cfg = FIPOConfig()
    second = math.log(raw / ratio) / cfg.effective_gamma()
    x = torch.tensor(
        [[math.log(ratio), second]], dtype=torch.float64, requires_grad=True
    )
    args = (x, torch.zeros_like(x), torch.full_like(x, adv), torch.ones_like(x))
    weight, info = compute_fipo_influence(*args, cfg)
    assert info["raw_weight"][0, 0].item() == pytest.approx(raw, abs=1e-14)
    assert weight[0, 0].item() == pytest.approx(expected, abs=1e-14)
    assert info["safety_triggered"][0, 0].item() is safety
    assert info["clipped"][0, 0].item() is clipped
    assert all(not t.requires_grad for t in info.values())
    disabled, info = compute_fipo_influence(*args, replace(cfg, safety_threshold=None))
    assert not info["safety_triggered"].any()
    assert disabled[0, 0].item() == pytest.approx(min(1.2, max(1.0, raw)))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", ["k1", "k2", "k3"])
def test_extremes(dtype, mode):
    x = torch.tensor([[120.0, -120.0, 80.0, -80.0]], dtype=dtype, requires_grad=True)
    adv = torch.tensor([[-1.0, 1.0, 1.0, -1.0]], dtype=dtype)
    args = (x, torch.zeros_like(x), adv, torch.ones_like(x))
    cfg = FIPOConfig(
        max_future_kl=100.0,
        clip_low=None,
        clip_high=None,
        kl_mode=mode,
        dual_clip=None,
        safety_threshold=None,
        gamma=0.0,
    )
    w, info = compute_fipo_influence(*args, cfg)
    loss, metrics = compute_fipo_policy_loss(*args, cfg)
    loss.backward()
    assert w.dtype == dtype and torch.isfinite(w).all()
    assert torch.isfinite(info["raw_weight"]).all()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
    assert all(math.isfinite(v) for v in metrics.values())


@pytest.mark.parametrize("adv", [-1.0, 1.0])
@pytest.mark.parametrize("dual", [3.0, None])
def test_dual_clip(adv, dual):
    x = torch.tensor([[math.log(4.0)]], requires_grad=True)
    cfg = FIPOConfig(dual_clip=dual, alpha=0.0)
    loss, metrics = compute_fipo_policy_loss(
        x, torch.zeros_like(x), torch.full_like(x, adv), torch.ones_like(x), cfg
    )
    loss.backward()
    assert loss.item() == pytest.approx(-1.28 if adv > 0 else dual or 4.0)
    assert x.grad.item() == (4 if adv < 0 and dual is None else 0)
    assert metrics["ppo/dual_clipfrac"] == float(adv < 0 and dual is not None)
    assert metrics["ppo/clipfrac"] == float(adv > 0)


@pytest.mark.parametrize("exclude", [True, False])
def test_dual_participation(exclude):
    x = torch.tensor([[0.0, math.log(4.0), -1.0]])
    cfg = FIPOConfig(gamma=0.5, dual_clip_participation_mask=exclude)
    _, info = compute_fipo_influence(x, x * 0, x, torch.ones_like(x), cfg)
    assert info["participating"].tolist() == [[True, not exclude, True]]
    expected = -0.25 if exclude else math.log(2.0) - 0.25
    assert info["future_kl"][0, 0].item() == pytest.approx(expected)


def test_gradcheck_and_detached_interior():
    # Finite differences of a stop-gradient objective are valid on a locally
    # constant weight plateau. Separately test the live, unclipped interior.
    x = torch.tensor([[0.12, -0.12, 0.18]], dtype=torch.float64, requires_grad=True)
    old = torch.zeros_like(x)
    adv = torch.tensor([[1.0, -1.0, -0.5]], dtype=x.dtype)
    mask = torch.ones_like(x)
    cfg = FIPOConfig(gamma=0.0, alpha=4.0)
    assert torch.autograd.gradcheck(
        lambda t: compute_fipo_policy_loss(t, old, adv, mask, cfg)[0], (x,)
    )
    w, _ = compute_fipo_influence(x, old, adv, mask)
    assert not w.requires_grad and ((w > 1) & (w < 1.2)).any()
    loss, _ = compute_fipo_policy_loss(x, old, adv, mask)
    (grad,) = torch.autograd.grad(loss, x)
    torch.testing.assert_close(grad, -adv * w * x.exp() / x.numel())
    assert torch.autograd.gradcheck(lambda t: -(adv * w * t.exp()).mean(), (x,))


def test_config_round_trip():
    cfg = FIPOConfig(
        gamma=0.77,
        kl_mode="k3",
        clip_low=None,
        dual_clip=None,
        dual_clip_participation_mask=False,
        chunk_size=17,
    )
    assert FIPOConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    assert cfg.effective_gamma() == 0.77
    assert FIPO_DEFAULT_CONFIG.effective_gamma() == 2 ** (-1 / 32)
    with pytest.raises(FrozenInstanceError):
        cfg.alpha = 1


@pytest.mark.parametrize(
    "name",
    sorted(set(FIPOConfig().to_dict()) - {"kl_mode", "dual_clip_participation_mask"}),
)
def test_non_numeric(name):
    for value in [True, False, math.inf, -math.inf, math.nan, "1"]:
        with pytest.raises(ValueError):
            FIPOConfig(**{name: value})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gamma": -1},
        {"gamma": 1.1},
        {"alpha": -1},
        {"decay_rate": 0},
        {"kl_mode": "k4"},
        {"decay_rate": -1, "gamma": 1},
        {"clip_low": -1},
        {"clip_high": 0},
        {"clip_low": 1.3},
        {"safety_threshold": 0},
        {"safety_min_weight": -1},
        {"safety_min_weight": 1.1},
        {"max_future_kl": 0},
        {"eps_clip_low": 1},
        {"eps_clip_low": -0.1},
        {"eps_clip_high": -1},
        {"dual_clip": 1},
        {"dual_clip": -1},
        {"chunk_size": 0},
        {"chunk_size": 2.5},
        {"dual_clip_participation_mask": 1},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        FIPOConfig(**kwargs)


def test_answers():
    assert extract_boxed("") is None
    assert extract_boxed(r"\boxed{   }") is None
    assert extract_boxed(r"\boxed{ \text{42} }   ") == r"\text{42}"
    assert extract_boxed(r"\boxed{\{42\}}") == r"\{42\}"
    assert extract_boxed(r"\boxed{a\}b}") == r"a\}b"
    assert extract_boxed(r"\boxed{42} \\boxed{0}") == "42"
    assert extract_boxed(r"\\\boxed{42}") == "42"
    fraction = r"\frac{1}{2}"
    assert judge(r"\boxed{3} later \boxed{\frac{1}{2}}.", fraction) == (fraction, 1)
    assert judge(r"\boxed{1,250.}", "1250") == ("1,250.", 1)
    assert judge(r"\boxed{1,2}", "12") == ("1,2", 0)
    assert canonical_answer("-1,234,567.50") == "-1234567.50"
    assert judge(r"\boxed{1} \boxed { 2 }", "1") == ("2", 0)
    assert judge(r"\boxed{3} \boxed{", "3") == ("3", 1)
    assert judge("no box", "0") == (None, 0)
    assert judge(r"\boxed{}", "") == (None, 0)
    assert canonical_answer(" 1,234. ") == "1234"
    assert reference_answer("reasoning\n#### 1,250.") == "1250"
    for bad in ("no answer", "x ####   "):
        with pytest.raises(ValueError):
            reference_answer(bad)


def test_data_and_io(tmp_path):
    assert data.offline_examples(0, 23) == []
    for count in (-1, 1.5, True):
        with pytest.raises(ValueError):
            data.offline_examples(count, 23)
    rows = data.offline_examples(6, 23)
    assert (
        rows
        == data.examples("train", 6, 23, offline=True)
        != data.offline_examples(6, 42)
    )
    assert len(rows) == 6 and all(row.answer.isdigit() for row in rows)
    tokenizer = Mock(eos_token="<end>")
    data.build_prompt(tokenizer, "test?")
    assert "test?" in tokenizer.encode.call_args.args[0]
    assert tokenizer.encode.call_args.kwargs == {"add_special_tokens": False}
    assert data.get_stop_sequences(tokenizer) == ["<end>", "<|im_end|>"]
    tokenizer.eos_token = "<|im_end|>"
    assert data.get_stop_sequences(tokenizer) == ["<|im_end|>"]
    path = tmp_path / "records" / "example.json"
    lines = [{"id": 0, "name": "样例"}, {"id": 1}]
    data.save_json(path, lines)
    assert data.load_json(path) == lines
    trace = path.with_suffix(".jsonl")
    for row in lines:
        data.append_jsonl(trace, row)
    assert data.read_jsonl(trace) == lines
    assert b"\r" not in path.read_bytes() + trace.read_bytes()


def test_group_advantages():
    for group in ([], [0], [1, 1], [0.25] * 4):
        assert compute_group_advantages(group) is None
    assert compute_group_advantages([1, 0, 0, 0]) == [0.75, -0.25, -0.25, -0.25]


def test_cli():
    parse = train.parse_args
    assert train.build_config(parse(["--method", "grpo"])) == GRPO_BASELINE_CONFIG
    assert train.build_config(parse(["--method", "fipo"])) == FIPO_DEFAULT_CONFIG
    args = parse(
        [
            "--method",
            "fipo",
            "--alpha",
            "0.4",
            "--gamma",
            "0",
            "--kl-mode",
            "k2",
            "--clip-low",
            "none",
            "--clip-high",
            "none",
            "--dual-clip",
            "none",
            "--safety-threshold",
            "none",
            "--no-dual-clip-participation-mask",
        ]
    )
    assert train.build_config(args) == FIPOConfig(
        alpha=0.4,
        gamma=0.0,
        kl_mode="k2",
        clip_low=None,
        clip_high=None,
        dual_clip=None,
        safety_threshold=None,
        dual_clip_participation_mask=False,
    )
    for arg in ("--sync-every 0", "--gamma 2", "--learning-rate nan", "--group-size 1"):
        with pytest.raises(SystemExit):
            parse(["--method", "fipo", *arg.split()])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_callback_keeps_rollout_precision(dtype):
    sample = Sample([1], [2], [-1.001], 1, 1 / 3)
    x = torch.tensor([-1.0], dtype=dtype, requires_grad=True)
    callback = train.make_fipo_loss_fn([sample], FIPO_DEFAULT_CONFIG)
    loss, metrics = callback(None, [x])
    ref, stats = compute_fipo_policy_loss(
        x.float()[None],
        torch.tensor([sample.logq]),
        torch.tensor([[sample.advantage]]),
        torch.ones(1, 1),
    )
    assert torch.equal(loss, ref) and metrics == stats


def test_callback():
    samples = [
        Sample([1, 2, 3], [4, 5], [-0.5, -0.8], 1, 0.75),
        Sample([1], [9], [-1.0], 0, -0.25),
    ]
    values = [
        torch.tensor([math.nan, -9.0, -0.4, -1.0], requires_grad=True),
        torch.tensor([-0.6], requires_grad=True),
    ]
    callback = train.make_fipo_loss_fn(samples, FIPO_DEFAULT_CONFIG)
    loss, metrics = callback(None, values)
    x = torch.tensor([[-0.4, -1.0], [-0.6, 0.0]], requires_grad=True)
    direct, expected = compute_fipo_policy_loss(
        x,
        torch.tensor([[-0.5, -0.8], [-1.0, 0.0]]),
        torch.tensor([[0.75, 0.75], [-0.25, 0.0]]),
        torch.tensor([[1, 1], [1, 0]]),
    )
    assert torch.equal(loss, direct) and metrics == expected and set(metrics) == METRICS
    loss.backward()
    direct.backward()
    assert not values[0].grad[:2].any()
    assert torch.equal(values[0].grad[2:], x.grad[0])
    assert torch.equal(values[1].grad, x.grad[1, :1])
    with pytest.raises(ValueError):
        callback(None, [values[0]])
    with pytest.raises(ValueError):
        callback(None, [values[0][1:], values[1]])


@pytest.mark.parametrize("skip_first", [False, True])
def test_training_and_eval_mock(monkeypatch, tmp_path, skip_first):
    # The locked SDK has no metadata keywords. Newer clients expose both.
    assert (
        named_client(lambda rank: rank, rank=32, display_name="a", description="b")
        == 32
    )
    tokenizer = Mock(eos_token=None)
    tokenizer.encode.return_value = [1, 2]
    sampler = Mock()
    good = SimpleNamespace(tokens=[3, 4], text=r"\boxed{5}", logprobs=[-1.0, -1.0])
    bad = SimpleNamespace(tokens=[5], text=r"\boxed{1}", logprobs=[-1.0])

    def ready(**kwargs):
        return SimpleNamespace(result=lambda: SimpleNamespace(**kwargs))

    groups = [[good, bad], [bad, bad], [good, bad]]
    if skip_first:
        groups[0], groups[1] = groups[1], groups[0]
    sampler.sample.side_effect = [ready(sequences=seqs) for seqs in [*groups, [good]]]
    service = Mock()
    trainer = service.create_lora_training_client.return_value
    trainer.get_tokenizer.return_value = tokenizer
    trainer.save_weights_and_get_sampling_client.return_value = sampler
    trainer.save_weights_for_sampler.return_value = ready(path="mock-weights")
    service.create_sampling_client.return_value = sampler

    def backward(datums, callback):
        assert datums[0].model_input == [1, 2, 3]
        assert datums[0].loss_fn_inputs["target_tokens"] == [0, 3, 4]
        values = [
            torch.full((len(d.model_input),), -0.9, requires_grad=True) for d in datums
        ]
        loss, metrics = callback(datums, values)
        loss.backward()
        return ready(metrics=metrics)

    trainer.forward_backward_custom.side_effect = backward
    sdk = SimpleNamespace(
        ServiceClient=Mock(return_value=service),
        ModelInput=SimpleNamespace(from_ints=list),
        Datum=SimpleNamespace,
        SamplingParams=SimpleNamespace,
        AdamParams=SimpleNamespace,
    )
    swanlab = Mock()
    swanlab.init.return_value.url = "mock-run"
    monkeypatch.setitem(sys.modules, "pytrio", sdk)
    monkeypatch.setitem(sys.modules, "swanlab", swanlab)
    monkeypatch.setattr(train, "HERE", tmp_path)
    for module in (train, evaluation):
        monkeypatch.setattr(
            module,
            "examples",
            lambda split, count, seed: [
                data.MathExample(i, "2 + 3?", "5") for i in range(count)
            ],
        )
    train.train(
        train.parse_args(
            [
                "--method",
                "fipo",
                "--steps",
                "3",
                "--batch-size",
                "1",
                "--group-size",
                "2",
                "--sync-every",
                "2",
                "--eval-count",
                "1",
                "--name",
                "trial",
            ]
        )
    )
    path = tmp_path / "outputs" / "trial.json"
    record, _ = analysis.read_result(path)
    assert record["history"] == data.read_jsonl(path.with_suffix(".jsonl"))
    assert [s["train/sampler_lag"] for s in record["history"]] == [
        0,
        int(not skip_first),
        0,
    ]
    assert [s["train/updates"] for s in record["history"]] == [
        int(not skip_first),
        1,
        2,
    ]
    skipped = record["history"][0 if skip_first else 1]
    assert skipped["train/degenerate_groups"] == 1 and METRICS.isdisjoint(skipped)
    assert (
        trainer.optim_step.call_count
        == trainer.save_weights_and_get_sampling_client.call_count
        == 2
    )
    assert record["metrics"]["eval/accuracy"] == 1.0
    assert sampler.sample.call_args.kwargs["sampling_params"].temperature == 0
    assert evaluation.evaluate_checkpoint(path) == record["metrics"]
    for key in ("metrics", "answers"):
        data.save_json(path, {**record, key: None})
        with pytest.raises(ValueError, match=key):
            evaluation.evaluate_checkpoint(path)
    assert sampler.sample.call_count == 4
    assert service.create_sampling_client.call_count == 1
    for factory in (
        sdk.ServiceClient,
        service.create_lora_training_client,
        service.create_sampling_client,
    ):
        for call in factory.call_args_list:
            assert call.kwargs["display_name"] and call.kwargs["description"]


def test_analysis(tmp_path, capsys):
    sim = analysis.run_cpu_simulation(steps=6, seed=3)
    assert sim == analysis.run_cpu_simulation(steps=6, seed=3)
    assert sim["grpo"]["influence_mean"] == 1 < sim["fipo"]["influence_mean"]
    for summary in sim.values():
        assert 0 <= summary["final_reward"] <= 1
        assert 0 < summary["mean_reward"] < 1
        assert (
            min(summary["early_grad"], summary["late_grad"], summary["policy_kl"]) > 0
        )
    sync = analysis.run_cpu_simulation(steps=3, sync_every=1)
    assert sync["fipo"]["policy_kl"] == 0 and sync["fipo"]["influence_mean"] == 1
    bench = analysis.run_scaling_benchmark((8, 33), batch_size=2, chunk_size=7)
    assert [r["length"] for r in bench] == [8, 33]
    assert all(0 <= r["max_abs_error"] < 1e-6 and r["latency_ms"] > 0 for r in bench)
    base, result = tmp_path / "base.json", tmp_path / "result.json"
    for method, path, right in [("grpo", base, 0), ("fipo", result, 1)]:
        record = {
            "config": {
                "method": method,
                "model": data.MODEL,
                "max_tokens": 384,
                "eval_seed": 42,
                "eval_count": 2,
                "eval_temperature": 0,
                "eval_split": "test",
                "steps": 1,
            },
            "metrics": {
                "eval/count": 2,
                "eval/correct": 1,
                "eval/accuracy": 0.5,
                "eval/format_rate": 0.5,
            },
            "answers": [
                {
                    "id": i,
                    "gold": "1250",
                    "prediction": "1,250." if i == right else None,
                    "correct": int(i == right),
                }
                for i in range(2)
            ],
            "history": [{"question_ids": [3], "fipo/influence_mean": 1.05}],
        }
        data.save_json(path, record)
    (summary,) = analysis.compare(base, [result])
    assert summary["gained"] == summary["lost"] == 1
    text = capsys.readouterr().out
    assert (
        "wrong->right 1" in text
        and "right->wrong 1" in text
        and "fipo/influence_mean" in text
    )
    for key, index, field, value in [
        ("config", None, "eval_seed", 13),
        ("metrics", None, "eval/correct", 2),
        ("answers", 1, "id", 0),
        ("answers", 0, "correct", 1),
        ("answers", 0, "gold", "2"),
        ("history", 0, "question_ids", [7]),
        ("history", 0, "fipo/influence_mean", None),
    ]:
        broken = json.loads(json.dumps(record))
        target = broken[key] if index is None else broken[key][index]
        target[field] = value
        data.save_json(result, broken)
        with pytest.raises(ValueError):
            analysis.compare(base, [result])
    for location in (
        ("config",),
        ("metrics",),
        ("answers",),
        ("history",),
        ("config", "eval_seed"),
        ("metrics", "eval/accuracy"),
        ("answers", 0, "gold"),
        ("answers", 1, "prediction"),
        ("history", 0, "question_ids"),
    ):
        broken = data.load_json(base)
        target = broken
        for key in location[:-1]:
            target = target[key]
        del target[location[-1]]
        data.save_json(result, broken)
        with pytest.raises(ValueError, match="result.json"):
            analysis.compare(base, [result])
    with pytest.raises(SystemExit) as error:
        analysis.main(["--compare", str(base), str(result)])
    assert error.value.code == 2
    assert "Missing training question IDs" in capsys.readouterr().err
    standalone = data.load_json(base)
    del (
        standalone["config"]["steps"],
        standalone["config"]["method"],
        standalone["history"],
    )
    data.save_json(result, standalone)
    assert analysis.compare(base, [result])[0]["gained"] == 0


def test_analysis_cli(tmp_path):
    path = tmp_path / "cpu.jsonl"
    analysis.main(["--simulate", "--steps", "2", "--output-jsonl", str(path)])
    rows = data.read_jsonl(path)
    assert [row["method"] for row in rows] == ["grpo", "fipo"]
    assert all(row["steps"] == 2 and row["kind"] == "simulation" for row in rows)


def test_random_masks_and_configs():
    rng = random.Random(41)
    gen = torch.Generator().manual_seed(41)
    for _ in range(64):
        shape = (rng.randint(1, 5), rng.randint(1, 65))
        dtype = rng.choice(DTYPES)
        mask = torch.rand(shape, generator=gen) > 0.3
        cfg = FIPOConfig(
            gamma=rng.choice([0.0, 1.0, None, rng.random()]),
            alpha=rng.random() * 2,
            clip_low=rng.choice([None, 0.6, 1.0]),
            clip_high=rng.choice([None, 1.2]),
            safety_threshold=rng.choice([None, 1.2, 2.0]),
            safety_min_weight=rng.random(),
            kl_mode=rng.choice(["k1", "k2", "k3"]),
            dual_clip=rng.choice([None, 3.0]),
            dual_clip_participation_mask=rng.choice([True, False]),
            chunk_size=rng.randint(1, 24),
        )
        args = [
            torch.randn(shape, generator=gen).clamp(-2, 2).to(dtype) for _ in range(3)
        ]
        clean, _ = compute_fipo_influence(*args, mask, cfg)
        x, old, adv = [t.masked_fill(~mask, math.nan) for t in args]
        x.requires_grad_()
        weight, info = compute_fipo_influence(x, old, adv, mask, cfg)
        assert torch.equal(weight, clean) and (weight[~mask] == 1).all()
        assert torch.isfinite(weight).all() and not info["future_kl"][~mask].any()
        safety = info["safety_triggered"]
        assert not (safety & info["clipped"]).any()
        assert (weight[safety] <= 1).all() and (
            weight[safety] >= cfg.safety_min_weight
        ).all()
        normal = mask & ~safety
        if cfg.clip_low is not None:
            assert (weight[normal] >= cfg.clip_low).all()
        if cfg.clip_high is not None:
            assert (weight[normal] <= cfg.clip_high).all()
        loss, metrics = compute_fipo_policy_loss(x, old, adv, mask, cfg)
        loss.backward()
        assert (
            torch.isfinite(loss)
            and torch.isfinite(x.grad).all()
            and not x.grad[~mask].any()
        )
        assert all(math.isfinite(v) for v in metrics.values())
