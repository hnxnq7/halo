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
