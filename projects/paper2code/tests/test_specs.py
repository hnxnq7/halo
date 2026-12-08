"""Every real spec: the authors' reference passes, and a plausible but unfaithful implementation fails."""
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.sandbox import run_candidate  # noqa: E402
from pipeline.build_item import build  # noqa: E402

UNFAITHFUL = {
    # cDPO: drops the flipped-label term, so label smoothing only rescales the loss.
    "dpo-preference-loss": """
def preference_loss(pc, pr, rc, rr, beta, label_smoothing=0.0, ipo=False, reference_free=False):
    h = (pc - pr) - (0 if reference_free else (rc - rr))
    losses = (h - 1 / (2 * beta)) ** 2 if ipo else -(1 - label_smoothing) * F.logsigmoid(beta * h)
    return losses, beta * (pc - rc).detach(), beta * (pr - rr).detach()
""",
    # Updates the momentum first and takes the sign of the new momentum (Adam-style ordering).
    "lion-step": """
def lion_step(param, grad, exp_avg, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
    b1, b2 = betas
    m = b2 * exp_avg + (1 - b2) * grad
    c = b1 * m + (1 - b1) * grad
    return param - lr * (torch.sign(c) + weight_decay * param), m
""",
    # Geometric sequence that starts at 1 instead of at 2^(-8/n).
    "alibi-slopes": """
def get_slopes(n):
    return [2 ** (-8 * i / n) for i in range(n)]
""",
    # Keeps the anchor itself in the denominator.
    "supcon-loss": """
def supcon_loss(features, labels=None, temperature=0.07, base_temperature=0.07):
    n, v, _ = features.shape
    z = torch.cat(torch.unbind(features, dim=1), dim=0)
    lab = torch.arange(n) if labels is None else labels
    lab = lab.repeat(v)
    logits = z @ z.T / temperature
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos = (lab[:, None] == lab[None, :]).float() - torch.eye(n * v)
    per_anchor = (pos * log_prob).sum(1) / pos.sum(1).clamp(min=1)
    return -(temperature / base_temperature) * per_anchor.mean()
""",
    # Exact zero-order-hold B_bar = (exp(Delta*A) - 1) / A * B instead of the paper's simplified Delta * B.
    "mamba-selective-scan": """
def selective_scan(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False):
    if delta_bias is not None:
        delta = delta + delta_bias[:, None]
    if delta_softplus:
        delta = F.softplus(delta)
    bsz, d, L = u.shape
    h = torch.zeros(bsz, d, A.shape[1])
    ys = []
    for t in range(L):
        dA = torch.exp(delta[:, :, t, None] * A)
        Bbar = (dA - 1) / A * B[:, None, :, t]
        h = dA * h + Bbar * u[:, :, t, None]
        ys.append((h * C[:, None, :, t]).sum(-1))
    y = torch.stack(ys, dim=2)
    if D is not None:
        y = y + u * D[:, None]
    if z is not None:
        y = y * F.silu(z)
    return y
""",
    # Drops the small offset s, so alpha_bar hits 0 at the last step and betas are clipped.
    "iddpm-cosine-schedule": """
def get_named_beta_schedule(schedule_name, num_diffusion_timesteps):
    T = num_diffusion_timesteps
    if schedule_name == "linear":
        scale = 1000 / T
        return np.linspace(scale * 0.0001, scale * 0.02, T, dtype=np.float64)
    ab = lambda t: math.cos(t * math.pi / 2) ** 2
    return np.array([min(1 - ab((i + 1) / T) / ab(i / T), 0.999) for i in range(T)])
""",
    # Divides the squared mean difference by the first variance instead of the second.
    "ddpm-normal-kl": """
def normal_kl(mean1, logvar1, mean2, logvar2):
    logvar1 = th.as_tensor(logvar1, dtype=th.float32)
    logvar2 = th.as_tensor(logvar2, dtype=th.float32)
    return 0.5 * (-1.0 + logvar2 - logvar1 + th.exp(logvar1 - logvar2) + (mean1 - mean2) ** 2 * th.exp(-logvar1))
""",
    # Ignores the open-ended edge bins at -1 and 1.
    "ddpm-discretized-gaussian-ll": """
def discretized_gaussian_log_likelihood(x, *, means, log_scales):
    cdf = lambda v: 0.5 * (1.0 + th.tanh(np.sqrt(2.0 / np.pi) * (v + 0.044715 * v ** 3)))
    inv = th.exp(-log_scales)
    d = cdf(inv * (x - means + 1 / 255)) - cdf(inv * (x - means - 1 / 255))
    return th.log(d.clamp(min=1e-12))
""",
    # Uses the intersection instead of the union in the penalty term.
    "detr-generalized-box-iou": """
def generalized_box_iou(b1, b2):
    area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = torch.max(b1[:, None, :2], b2[:, :2]); rb = torch.min(b1[:, None, 2:], b2[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = area(b1)[:, None] + area(b2) - inter
    lt2 = torch.min(b1[:, None, :2], b2[:, :2]); rb2 = torch.max(b1[:, None, 2:], b2[:, 2:])
    c = (rb2 - lt2).clamp(min=0).prod(-1)
    return inter / union - (c - inter) / c
""",
    # Applies alpha to every example instead of alpha_t (alpha for positives, 1 - alpha for negatives).
    "retinanet-focal-loss": """
def sigmoid_focal_loss(inputs, targets, alpha=-1, gamma=2, reduction="none"):
    p = torch.sigmoid(inputs)
    ce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce * (1 - p_t) ** gamma
    if alpha >= 0:
        loss = alpha * loss
    return loss.mean() if reduction == "mean" else loss.sum() if reduction == "sum" else loss
""",
    # Standardizes with the unbiased standard deviation and no epsilon.
    "barlow-twins-loss": """
def barlow_twins_loss(z1, z2, lambd=0.0051):
    n = z1.shape[0]
    a = (z1 - z1.mean(0)) / z1.std(0)
    b = (z2 - z2.mean(0)) / z2.std(0)
    c = a.T @ b / n
    off = c - torch.diag(torch.diagonal(c))
    return ((torch.diagonal(c) - 1) ** 2).sum() + lambd * (off ** 2).sum()
""",
    # Sums the two variance terms instead of averaging them.
    "vicreg-loss": """
def vicreg_loss(x, y, sim_coeff=25.0, std_coeff=25.0, cov_coeff=1.0):
    n, d = x.shape
    sim = F.mse_loss(x, y)
    x = x - x.mean(0); y = y - y.mean(0)
    std = F.relu(1 - torch.sqrt(x.var(0) + 1e-4)).mean() + F.relu(1 - torch.sqrt(y.var(0) + 1e-4)).mean()
    off = lambda c: c - torch.diag(torch.diagonal(c))
    cov = (off(x.T @ x / (n - 1)) ** 2).sum() / d + (off(y.T @ y / (n - 1)) ** 2).sum() / d
    return sim_coeff * sim + std_coeff * std + cov_coeff * cov
""",
    # The classic cubic Newton-Schulz iteration instead of the tuned quintic one.
    "muon-newton-schulz": """
def zeropower_via_newtonschulz5(G, steps):
    X = G.bfloat16()
    tall = G.size(-2) > G.size(-1)
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        X = 1.5 * X - 0.5 * X @ X.mT @ X
    return X.mT if tall else X
""",
    # Shifts with an explicit gather that fills wrapped entries with zeros instead of the next row's values.
    "transformer-xl-rel-shift": """
def rel_shift(x, zero_triu=False):
    q, k = x.shape[:2]
    out = torch.zeros_like(x)
    for i in range(q):
        s = q - 1 - i
        out[i, : k - s] = x[i, s:]
    if zero_triu:
        out = out * torch.tril(torch.ones(q, k), k - q)[:, :, None, None]
    return out
""",
    # The classic RK4 rule (1/6, 1/3, 1/3, 1/6) instead of Kutta's 3/8 rule.
    "torchdiffeq-rk4-38-step": """
def rk4_alt_step(func, t0, dt, t1, y0, f0=None):
    k1 = func(t0, y0) if f0 is None else f0
    k2 = func(t0 + dt / 2, y0 + dt / 2 * k1)
    k3 = func(t0 + dt / 2, y0 + dt / 2 * k2)
    k4 = func(t1, y0 + dt * k3)
    return (k1 + 2 * (k2 + k3) + k4) * dt / 6
""",
    # Uses the plain 1 - alpha quantile, without the finite-sample correction.
    "conformal-lac-sets": """
def conformal_sets(cal_smx, cal_labels, val_smx, alpha):
    scores = 1 - cal_smx[np.arange(len(cal_labels)), cal_labels]
    qhat = np.quantile(scores, 1 - alpha)
    return qhat, val_smx >= 1 - qhat
""",
    # Includes the class whose cumulative score first exceeds qhat.
    "conformal-aps-sets": """
def aps_sets(cal_smx, cal_labels, val_smx, alpha):
    n = len(cal_labels)
    pi = cal_smx.argsort(1)[:, ::-1]
    srt = np.take_along_axis(cal_smx, pi, 1).cumsum(1)
    scores = np.take_along_axis(srt, pi.argsort(1), 1)[range(n), cal_labels]
    qhat = np.quantile(scores, np.ceil((n + 1) * (1 - alpha)) / n, method="higher")
    vpi = val_smx.argsort(1)[:, ::-1]
    vsrt = np.take_along_axis(val_smx, vpi, 1).cumsum(1)
    vprev = vsrt - np.take_along_axis(val_smx, vpi, 1)
    return qhat, np.take_along_axis(vprev < qhat, vpi.argsort(1), 1)
""",
    # Uses the plain 1 - alpha quantile, without the finite-sample correction.
    "conformalized-quantile-regression": """
def cqr_intervals(cal_lower, cal_upper, cal_labels, val_lower, val_upper, alpha):
    scores = np.maximum(cal_lower - cal_labels, cal_labels - cal_upper)
    qhat = np.quantile(scores, 1 - alpha)
    return qhat, [val_lower - qhat, val_upper + qhat]
""",
}


@pytest.mark.parametrize("spec_id", sorted(UNFAITHFUL))
def test_reference_passes_and_unfaithful_fails(spec_id):
    spec = yaml.safe_load((ROOT / f"data/specs/{spec_id}.yaml").read_text())
    item = build(spec)
    assert run_candidate(spec["reference"], item).all_passed
    assert not run_candidate(UNFAITHFUL[spec_id], item).all_passed


def test_every_real_spec_has_an_unfaithful_case():
    ids = {p.stem for p in (ROOT / "data/specs").glob("*.yaml")} - {"example-softmax"}
    assert ids == set(UNFAITHFUL)

# Correct implementations written differently from the reference: the tests must not demand the authors' exact code.
EQUIVALENT = {
    "muon-newton-schulz": """
def zeropower_via_newtonschulz5(G, steps):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    tall = X.shape[-2] > X.shape[-1]
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return (X.mT if tall else X).bfloat16()
""",
    "torchdiffeq-rk4-38-step": """
def rk4_alt_step(func, t0, dt, t1, y0, f0=None):
    k1 = f0 if f0 is not None else func(t0, y0)
    k2 = func(t0 + dt / 3, y0 + dt * k1 / 3)
    k3 = func(t0 + 2 * dt / 3, y0 + dt * (k2 - k1 / 3))
    k4 = func(t1, y0 + dt * (k1 - k2 + k3))
    return dt * (k1 + 3 * k2 + 3 * k3 + k4) / 8
""",
    "conformal-lac-sets": """
def conformal_sets(cal_smx, cal_labels, val_smx, alpha):
    n = len(cal_labels)
    scores = 1.0 - cal_smx[np.arange(n), cal_labels]
    qhat = np.quantile(scores, np.ceil((n + 1) * (1 - alpha)) / n, method="higher")
    return qhat, val_smx >= 1 - qhat
""",
    "alibi-slopes": """
def get_slopes(n):
    start = 2 ** (-8 / n)
    return [start ** (i + 1) for i in range(n)]
""",
}


@pytest.mark.parametrize("spec_id", sorted(EQUIVALENT))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_equivalent_implementation_passes(spec_id, seed):
    spec = yaml.safe_load((ROOT / f"data/specs/{spec_id}.yaml").read_text())
    assert run_candidate(EQUIVALENT[spec_id], build(spec, seed=seed)).all_passed


def _real_spec_ids():
    return sorted(p.stem for p in (ROOT / "data/specs").glob("*.yaml") if p.stem != "example-softmax")


@pytest.mark.parametrize("spec_id", _real_spec_ids())
def test_gold_solution_passes_on_fresh_seeds(spec_id):
    spec = yaml.safe_load((ROOT / f"data/specs/{spec_id}.yaml").read_text())
    assert spec.get("notes") and spec.get("solution"), "every spec carries notes and a gold solution for SFT"
    for seed in (0, 11, 23):
        r = run_candidate(spec["solution"], build(spec, seed=seed))
        assert r.all_passed, f"seed {seed}: {r.passed}/{r.total} {r.error or r.details}"


@pytest.mark.parametrize("spec_id", _real_spec_ids())
def test_sft_answer_passes_through_eval_extraction(spec_id):
    from pipeline.build_sft import implement_answer
    from prompts import extract_code
    spec = yaml.safe_load((ROOT / f"data/specs/{spec_id}.yaml").read_text())
    assert run_candidate(extract_code(implement_answer(spec)), build(spec, seed=5)).all_passed
