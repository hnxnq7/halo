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
    # Renormalizes the teacher mass omega over the union instead of using the raw teacher mass.
    "opse-a2d-divergence": """
def per_token(ls, lt, topk=16):
    V = min(ls.shape[-1], lt.shape[-1])
    ps, pt = ls[..., :V].float().softmax(-1), lt[..., :V].float().softmax(-1)
    A, B = ps.topk(topk, -1).indices, pt.topk(topk, -1).indices
    mask = torch.zeros_like(ps, dtype=torch.bool)
    mask.scatter_(1, A, True); mask.scatter_(1, B, True)
    psU = torch.where(mask, ps, 0.0); psU = psU / psU.sum(-1, keepdim=True)
    ptU = torch.where(mask, pt, 0.0); ptU = ptU / ptU.sum(-1, keepdim=True)
    D = torch.where(mask, ptU * (ptU.clamp_min(1e-12).log() - psU.clamp_min(1e-12).log()), 0.0).sum(-1)
    return D, ptU.gather(1, A).sum(-1)
""",
    # Renormalizes over the top-k entries instead of adding a tail bucket.
    "opse-opsd-loss": """
def opsd_loss_from_topk(student_topk_log_probs, teacher_topk_log_probs, response_mask, beta=0.0, vocab_clip=0.05):
    s = student_topk_log_probs - torch.logsumexp(student_topk_log_probs, -1, keepdim=True)
    t = teacher_topk_log_probs - torch.logsumexp(teacher_topk_log_probs, -1, keepdim=True)
    def kl(inp, tgt):
        v = F.kl_div(inp, tgt, reduction="none", log_target=True)
        return (v.clamp(max=vocab_clip) if vocab_clip else v).sum(-1)
    if beta == 0.0:
        d = kl(s, t)
    elif beta == 1.0:
        d = kl(t, s)
    else:
        m = torch.logsumexp(torch.stack([s + torch.log1p(torch.tensor(-beta)), t + torch.log(torch.tensor(beta))]), 0)
        d = beta * kl(m, t) + (1 - beta) * kl(m, s)
    return (d * response_mask).sum() / response_mask.sum().clamp(min=1)
""",
    # Routes the other way: reverse KL when the teacher is more uncertain.
    "opse-ead-loss": """
def ead_loss(student_log_probs, teacher_log_probs, student_entropy, teacher_entropy, response_mask, vocab_clip=0.05):
    def kl(inp, tgt):
        v = F.kl_div(inp, tgt, reduction="none", log_target=True)
        return (v.clamp(max=vocab_clip) if vocab_clip else v).sum(-1)
    fkl, rkl = kl(student_log_probs, teacher_log_probs), kl(teacher_log_probs, student_log_probs)
    gap = student_entropy - teacher_entropy
    routed = torch.where(gap < 0.0, rkl, fkl)
    m = response_mask.bool().float()
    rms = torch.sqrt((gap ** 2 * m).sum() / m.sum().clamp_min(1.0)).clamp_min(torch.finfo(torch.float32).eps)
    per = gap ** 2 / (gap ** 2 + rms ** 2) * routed
    return (per * response_mask).sum() / response_mask.sum().clamp(min=1)
""",
    # Rotates without the 1/sqrt(b) normalization.
    "macaq-hadamard-transform": """
def macaq_balance_and_rotate(w, sum_x2, n_tokens, had_block, alpha=0.75):
    w_std = w.float().std(0).clamp_min(1e-8)
    act = (sum_x2.float() / max(float(n_tokens), 1.0)).clamp_min(1e-12).sqrt()
    p = (w_std ** alpha / act ** (1 - alpha)).clamp(1e-4, 1e4)
    b = had_block
    H = torch.tensor([[(-1) ** bin(i & j).count('1') for j in range(b)] for i in range(b)], dtype=torch.float32)
    s = w.float() / p
    return p, (s.reshape(s.shape[0], -1, b) @ H).reshape(s.shape)
""",
    # Uses ceil(log2(amax)) for the block exponent instead of floor.
    "macaq-mxfp4-rtn": """
def mxfp4_rtn(M_W, block_size, exp_offset=0):
    out, inp = M_W.shape
    g = M_W.float().view(out, inp // block_size, block_size)
    amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-12)
    e = torch.ceil(torch.log2(amax)) - 2.0 + exp_offset
    scale = torch.exp2(e)
    a = (g / scale).abs()
    th = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    code = (a.unsqueeze(-1) > th).sum(-1)
    sidx = torch.where(code == 0, 7, torch.where(g < 0, 7 - code, 7 + code)).view(out, inp).long()
    return sidx, e.squeeze(-1), scale.expand_as(g).reshape(out, inp)
""",
    # Normalizes the branch weights by the largest branch instead of the log-sum-exp of all branches.
    "lod-merge-branches": """
def lod_merge(scores, values):
    outs, lses = [], []
    for s, v in zip(scores, values):
        p = torch.nan_to_num(torch.softmax(s, dim=-1), nan=0.0)
        outs.append(p @ v)
        lses.append(torch.logsumexp(s, dim=-1))
    lse = torch.stack(lses, -1)
    top = lse.amax(-1)
    safe = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
    w = torch.nan_to_num(torch.exp(lse - safe[..., None]), nan=0.0)
    return (torch.stack(outs, -2) * w[..., None]).sum(-2), top
""",
    # Drops the log-count correction, so a centroid scores like a single key.
    "lod-routes": """
def lod_routes(query, key_sum, value_sum, count, scale, route_count=8, max_region_size=1024, normalize_routing_query=True):
    g = query.size(1) // key_sum.size(1)
    c = count.clamp_min(1)
    mk = (key_sum / c[..., None]).repeat_interleave(g, 1)
    mv = (value_sum / c[..., None]).repeat_interleave(g, 1)
    cnt = count.repeat_interleave(g, 1)
    coarse = (query.float() @ mk.float().transpose(-1, -2)) * scale
    coarse = coarse.masked_fill(cnt[:, :, None, :].le(0), -torch.inf)
    rq = query.float() * torch.rsqrt(query.float().square().mean(-1, keepdim=True).clamp_min(1e-12)) if normalize_routing_query else query
    rs = ((rq.float() @ mk.float().transpose(-1, -2)) * scale).masked_fill(cnt[:, :, None, :].le(0), -torch.inf)
    k = min(route_count, key_sum.size(2))
    routes = rs.topk(k, dim=-1).indices
    sel = torch.gather(cnt[:, :, None, :].expand(-1, -1, query.size(2), -1), -1, routes)
    ok = rs.gather(-1, routes).isfinite() & sel.le(max_region_size)
    return coarse, mv, torch.where(ok, routes, torch.full_like(routes, -1))
""",
    # Forgets to divide the RMS-normalized dot product by the head dimension.
    "lod-assignment-scores": """
def lod_assignment_scores(key, key_sum, count, key_rms_sum, normalized_keys=False):
    mean_key = key_sum / count.clamp_min(1).unsqueeze(-1)
    rms = lambda x: x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True).clamp_min(1e-12))
    sim = rms(key) @ rms(mean_key).transpose(-1, -2)
    if normalized_keys:
        coh = mean_key.float().square().mean(-1).sqrt() / (key_rms_sum / count.clamp_min(1)).clamp_min(1e-12)
        sim = sim * coh.unsqueeze(-2)
    return sim.masked_fill(count.le(0).unsqueeze(-2), -torch.inf)
""",
    # Counts the last partial group as a full group of size factor.
    "lod-adjacent-premerge": """
def premerge_adjacent(key, value, factor):
    if factor not in {1, 2, 4, 8, 16, 32}:
        raise ValueError("bad factor")
    n = key.size(2)
    G = (n + factor - 1) // factor
    pad = G * factor - n
    k = F.pad(key, (0, 0, 0, pad)).reshape(*key.shape[:2], G, factor, key.size(-1)).sum(3)
    v = F.pad(value, (0, 0, 0, pad)).reshape(*value.shape[:2], G, factor, value.size(-1)).sum(3)
    count = torch.full((*key.shape[:2], G, 1), float(factor))
    member = (torch.arange(n) // factor).view(1, 1, n).expand(*key.shape[:2], n)
    return k, v, count, member
""",
    # Appends the FIRST positions when the state is empty, instead of the last.
    "lod-split-append-merge": """
def split_append_merge(block_keys, append_count, reference_keys):
    b, h, n, _ = block_keys.shape
    a = min(max(int(append_count), 0), n)
    every = torch.arange(n).view(1, 1, n).expand(b, h, n)
    if reference_keys.size(2) == 0 or n == 0:
        return every[:, :, :a], every[:, :, a:]
    sim = (block_keys @ reference_keys.transpose(-1, -2)).amax(-1)
    order = torch.argsort(sim, dim=-1, descending=False)
    return torch.sort(order[..., :a], -1).values, torch.sort(order[..., a:], -1).values
""",
    # Treats the mean and variance as constants, so the output variance is just v / (var + eps).
    "probformer-layernorm-variance": """
def layernorm_variance(mean, variance, weight, eps):
    c = mean.float() - mean.float().mean(-1, keepdim=True)
    q = c.square().mean(-1, keepdim=True) + eps
    out = variance.float() / q
    if weight is not None:
        out = out * weight.float().square()
    return out.clamp_min(0)
""",
    # Uses Phi(x) as the derivative, dropping the x phi(x) term.
    "probformer-gelu-variance": """
def gelu_moments(mean, variance, approximate="none"):
    cdf = 0.5 * (1 + torch.erf(mean.float() / math.sqrt(2)))
    return F.gelu(mean, approximate=approximate), (cdf.square() * variance.float()).clamp_min(0)
""",
    # Keeps only the diagonal of the softmax Jacobian, (a(1 - a))^2 Var z.
    "probformer-attention-moments": """
def attention_moments(q, k, v, q_var, k_var, v_var):
    s = q.shape[-1] ** -0.5
    a = torch.softmax((q.float() @ k.float().transpose(-1, -2)) * s, -1)
    zv = s ** 2 * (q_var.float() @ k.float().square().transpose(-1, -2) + q.float().square() @ k_var.float().transpose(-1, -2))
    av = (a * (1 - a)).square() * zv
    return a @ v, (a.square() @ v_var.float() + av @ v.float().square()).clamp_min(0)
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


def test_eval_references_share_no_long_ngrams_with_training():
    import subprocess
    r = subprocess.run([sys.executable, str(ROOT / "pipeline/check_contamination.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
