"""Eval specs (papers released after the base model): the authors' reference passes, a plausible slip fails."""
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.sandbox import run_candidate  # noqa: E402
from pipeline.build_item import build  # noqa: E402

EVAL = ROOT / "data/eval_specs"

UNFAITHFUL = {
    # Weights the negative set by q instead of 1 - q.
    "pond-optimality-weights": """
def pond_weights(scores, top_k, bottom_k):
    top = torch.argsort(scores, descending=True, stable=True)[:top_k].tolist()
    bottom = torch.argsort(scores, stable=True)[:bottom_k].tolist()
    s = scores.double()
    q = torch.full_like(s, 0.5) if s.max() == s.min() else 0.5 + 0.5 * s.clamp(-1, 1)
    pos, neg = q[top], q[bottom]
    return top, bottom, (pos / pos.sum()).tolist(), (neg / neg.sum()).tolist()
""",
    # Normalizes by one batch-wide mean instead of per sample.
    "pond-dmd-target": """
def dmd_target(generated, noisy, time, fake_velocity, real_velocity):
    t = time.float().view(-1, *([1] * (generated.ndim - 1)))
    real_x0 = noisy.float() - t * real_velocity.float()
    w = 1.0 / ((generated.float() - real_x0).abs().mean() + 1e-6)
    d = t * (fake_velocity.float() - real_velocity.float()) * w
    return generated.detach().float() + d.detach(), d.square().mean().sqrt()
""",
    # Uses `steps` grid points instead of steps + 1.
    "pond-flow-schedules": """
def flow_schedule(kind, steps=None, shift=None, sigma_max=None, mid_angles=None):
    if kind == "shifted":
        s = torch.linspace(1, 0, steps)
        return shift * s / (1 + (shift - 1) * s)
    a = torch.tensor([math.atan(sigma_max), *mid_angles, 0.0], dtype=torch.float64)
    return a.sin() / (a.cos() + a.sin())
""",
    # Uses the population std inside each group.
    "pond-group-advantages": """
def group_advantages(rewards, groups, *, mode, eps, global_rewards=None):
    v = rewards.float()
    out = torch.empty_like(v)
    pool = v if global_rewards is None else global_rewards.float()
    for g in groups.unique():
        m = v[groups == g]
        den = (m.std(unbiased=False) if mode == "group_sample_std" else pool.std(unbiased=False)) + eps
        out[groups == g] = (m - m.mean()) / den
    return out
""",
    # Normalizes both branches by the positive residual's scale.
    "diffusion-nft-mirror-loss": """
def nft_policy_loss(prediction, old_prediction, x0, xt, sigma, advantages, *, nft_beta=1.0, adv_clip_max=5.0,
                    adv_mode="all", eps=1e-5):
    c = adv_clip_max
    a = advantages.clamp(-c, c)
    if adv_mode == "positive_only": a = a.clamp_min(0)
    elif adv_mode == "negative_only": a = a.clamp_max(0)
    elif adv_mode == "one_only": a = (a > 0).float()
    elif adv_mode == "binary": a = a.sign()
    P = ((a / c) / 2 + 0.5).clamp(0, 1)
    t = sigma.reshape((-1,) + (1,) * (prediction.ndim - 1))
    rp = xt - t * (nft_beta * prediction + (1 - nft_beta) * old_prediction) - x0
    rn = xt - t * ((1 + nft_beta) * old_prediction - nft_beta * prediction) - x0
    dims = tuple(range(1, prediction.ndim))
    w = rp.double().abs().mean(dims, keepdim=True).clamp_min(eps)
    Lp, Ln = (rp ** 2 / w).mean(dims), (rn ** 2 / w).mean(dims)
    return c * (P * Lp / nft_beta + (1 - P) * Ln / nft_beta)
""",
    # Scales the input by dt instead of the zero-order-hold factor 1 - exp(-gamma dt).
    "dawin-recurrence": """
def dawin_forward(z, dt, amp, gamma, omega, theta, reset_mask=None):
    dt = dt.unsqueeze(-1) if dt.dim() == 2 else dt
    u = amp * dt * torch.exp(1j * (z - theta))
    d = torch.exp(-(gamma + 1j * omega) * dt)
    if reset_mask is not None:
        d = d * (1 - reset_mask.unsqueeze(-1))
    psi = torch.zeros(z.shape[0], z.shape[2], dtype=torch.complex64)
    out = []
    for i in range(z.shape[1]):
        psi = d[:, i] * psi + u[:, i]
        out.append(psi)
    psi = torch.stack(out, 1)
    return psi.real, psi.imag
""",
    # Forgets to divide by the modulus, so modReLU scales by ReLU(|z| + b) * z.
    "cnet-modrelu-born": """
def complex_block(x, y, A, C, b, A_out, C_out, eps=1e-6):
    hx, hy = x @ A.T - y @ C.T, x @ C.T + y @ A.T
    r = torch.sqrt(hx * hx + hy * hy + eps * eps)
    g = F.relu(r + b)
    hx, hy = hx * g, hy * g
    ox, oy = hx @ A_out.T - hy @ C_out.T, hx @ C_out.T + hy @ A_out.T
    return torch.log(ox * ox + oy * oy + 1e-8)
""",
}


def _ids():
    return sorted(p.stem for p in EVAL.glob("*.yaml"))


def test_every_eval_spec_has_an_unfaithful_case():
    assert set(_ids()) == set(UNFAITHFUL)


@pytest.mark.parametrize("spec_id", _ids())
def test_eval_reference_passes_and_unfaithful_fails(spec_id):
    spec = yaml.safe_load((EVAL / f"{spec_id}.yaml").read_text())
    assert spec["paper"]["code_first_commit"] >= "2026-11-01", "eval code must be newer than the base model's data"
    item = build(spec)
    assert run_candidate(spec["reference"], item).all_passed
    assert not run_candidate(UNFAITHFUL[spec_id], item).all_passed


def test_eval_and_train_share_no_paper():
    train = {yaml.safe_load(p.read_text())["paper"]["arxiv_id"] for p in (ROOT / "data/specs").glob("*.yaml")}
    evals = {yaml.safe_load(p.read_text())["paper"]["arxiv_id"] for p in EVAL.glob("*.yaml")}
    assert not (train & evals) - {""}
