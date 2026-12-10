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
    # Subtracts gamma/beta after scaling by beta instead of before.
    "simpo-loss": """
def simpo_loss(policy_chosen_logps, policy_rejected_logps, beta=2.0, gamma_beta_ratio=0.5, label_smoothing=0.0,
               loss_type="sigmoid"):
    logits = beta * (policy_chosen_logps - policy_rejected_logps) - gamma_beta_ratio
    if loss_type == "hinge":
        losses = torch.relu(1 - logits)
    else:
        losses = -(1 - label_smoothing) * F.logsigmoid(logits) - label_smoothing * F.logsigmoid(-logits)
    return losses, beta * policy_chosen_logps.detach(), beta * policy_rejected_logps.detach()
""",
    # Uses the difference of average log-probs as the log odds ratio, dropping the log(1 - P) terms.
    "orpo-loss": """
def orpo_loss(pos_nll, pos_avg_logp, neg_avg_logp, alpha=0.1):
    log_odds = pos_avg_logp - neg_avg_logp
    return torch.mean(pos_nll - alpha * torch.nn.functional.logsigmoid(log_odds))
""",
    # Always divides by the group std, ignoring the Dr. GRPO switch.
    "drgrpo-advantages": """
def mc_advantages(rewards, num_samples, critic_type):
    r = rewards.sum(-1).view(-1, num_samples)
    adv = r - r.mean(dim=1, keepdim=True)
    return (adv / (r.std(dim=1, keepdim=True) + 1e-8)).reshape(-1)
""",
    # Masks with done_t instead of done_{t+1}, cutting the bootstrap one step early.
    "ppo-gae": """
def gae(rewards, values, dones, last_values, last_dones, gamma, lam):
    T = rewards.shape[0]
    adv = np.zeros_like(rewards)
    running = 0.0
    for t in range(T - 1, -1, -1):
        next_values = last_values if t == T - 1 else values[t + 1]
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values * not_done - values[t]
        running = delta + gamma * lam * not_done * running
        adv[t] = running
    return adv, adv + values
""",
    # Uses the raw min/max without forcing 0 into the range.
    "gptq-minmax-quantizer": """
def gptq_quantize_weight(w, bits, sym):
    maxq = 2 ** bits - 1
    xmin, xmax = w.min(1).values, w.max(1).values
    if sym:
        xmax = torch.maximum(xmin.abs(), xmax)
        xmin = -xmax
    scale = ((xmax - xmin) / maxq).clamp(min=1e-8)
    zero = torch.full_like(scale, (maxq + 1) / 2) if sym else torch.round(-xmin / scale)
    scale, zero = scale[:, None], zero[:, None]
    q = torch.clamp(torch.round(w / scale) + zero, 0, maxq)
    return scale * (q - zero), scale, zero
""",
    # Forces 0 into each group's range, as GPTQ does.
    "awq-pseudo-quantize": """
def pseudo_quantize(w, n_bit=4, q_group_size=128):
    rows = w.shape[0]
    g = w.reshape(-1, q_group_size) if q_group_size > 0 else w
    max_int = 2 ** n_bit - 1
    mx = torch.maximum(g.amax(1, keepdim=True), torch.zeros(1))
    mn = torch.minimum(g.amin(1, keepdim=True), torch.zeros(1))
    scales = (mx - mn).clamp(min=1e-5) / max_int
    zeros = (-torch.round(mn / scales)).clamp(0, max_int)
    wq = (torch.clamp(torch.round(g / scales) + zeros, 0, max_int) - zeros) * scales
    return wq.reshape(w.shape), scales.view(rows, -1), zeros.view(rows, -1)
""",
    # Takes each layer's global max |W| instead of the per-column max.
    "smoothquant-scales": """
def smooth_ln_fcs(ln_weight, ln_bias, fc_weights, act_scales, alpha=0.5):
    w_max = torch.stack([w.abs().amax(dim=1).max() * torch.ones_like(act_scales) for w in fc_weights]).amax(0).clamp(min=1e-5)
    scales = (act_scales.pow(alpha) / w_max.pow(1 - alpha)).clamp(min=1e-5)
    return scales, ln_weight / scales, ln_bias / scales, [w * scales[None, :] for w in fc_weights]
""",
    # Shifts sigma by sigma_min in c_in and in c_out's denominator too.
    "consistency-scalings": """
def cm_scalings_and_sigmas(sigma, n, sigma_min=0.002, sigma_max=80.0, sigma_data=0.5, rho=7.0, boundary=True):
    s = sigma - sigma_min if boundary else sigma
    norm = (s ** 2 + sigma_data ** 2) ** 0.5
    c_skip = sigma_data ** 2 / norm ** 2
    c_out = s * sigma_data / norm
    c_in = 1 / norm
    ramp = th.linspace(0, 1, n)
    hi, lo = sigma_max ** (1 / rho), sigma_min ** (1 / rho)
    return c_skip, c_out, c_in, th.cat([(hi + ramp * (lo - hi)) ** rho, th.zeros(1)])
""",
    # Uses lgamma(x) instead of lgamma(x + 1) for the factorial term.
    "scvi-nb-loglik": """
def log_nb_positive(x, mu, theta, eps=1e-8):
    log_theta_rate = torch.log(theta + eps) - torch.log(theta + mu + eps)
    log_mu_rate = torch.log(mu + eps) - torch.log(theta + mu + eps)
    return theta * log_theta_rate + x * log_mu_rate + torch.lgamma(x + theta) - torch.lgamma(theta) - torch.lgamma(x)
""",
    # Treats a zero count as a structural zero only, ignoring the NB zero mass.
    "scvi-zinb-loglik": """
def log_zinb_positive(x, mu, theta, pi, eps=1e-8):
    if theta.dim() == 1:
        theta = theta[None, :]
    log_theta_rate = -torch.log1p(mu / (theta + eps))
    log_mu_rate = -torch.log1p(theta / (mu + eps))
    log_rho = -F.softplus(-pi)
    log_1m_rho = -pi - F.softplus(-pi)
    nb = theta * log_theta_rate + x * log_mu_rate + torch.lgamma(x + theta) - torch.lgamma(theta) - torch.lgamma(x + 1)
    return torch.where(x < eps, log_rho, log_1m_rho + nb)
""",
    # Tunes lambda from the raw labeled covariance and unlabeled-only variance, without the factor 2.
    "ppi-mean-estimate": """
def ppi_mean(Y, Yhat, Yhat_unlabeled, lam=None):
    n, N = len(Y), len(Yhat_unlabeled)
    if lam is None:
        cov = np.mean((Y - Y.mean()) * (Yhat - Yhat.mean()))
        var = np.var(Yhat_unlabeled, ddof=1)
        lam = float(np.clip(cov / ((1 + n / N) * var), 0, 1))
    return np.array([lam * Yhat_unlabeled.mean() + (Y - lam * Yhat).mean()])
""",
    # Drops the n/(n+1) and B/(n+1) finite-sample adjustment.
    "conformal-risk-control-lhat": """
def get_lhat(calib_loss_table, lambdas, alpha, B=1):
    rhat = calib_loss_table.mean(axis=0)
    first_bad = int(np.argmax(rhat >= alpha))
    return lambdas[max(first_bad - 1, 0)]
""",
    # Normalizes the spectrum weight by the max over the whole batch.
    "focal-log-frequency-loss": """
def f_loss_and_lambda(pred, target, timesteps, step, loss_weight=100.0, alpha=1.0, t_eps=0.05, pivot=200000, tau=20000.0):
    fp = torch.fft.fft2(pred.float(), norm="ortho")
    ft = torch.fft.fft2(target.float(), norm="ortho")
    diff = fp - ft
    d = torch.sqrt(diff.real ** 2 + diff.imag ** 2 + 1e-8) ** alpha
    w = (d / (d.max() + 1e-8)).clamp(0.0, 1.0).detach()
    one_minus_t = (1.0 - timesteps).clamp_min(t_eps)
    t_weight = (1.0 / (one_minus_t ** 2 + 1e-8)).mean()
    loss = (w * torch.log1p(d)).mean() * t_weight * loss_weight
    e = max(-500.0, min(500.0, (step - pivot) / tau))
    return loss, 1.0 / (1.0 + math.exp(e))
""",
    # Equal integer strides per section that skip the section end, and stride T // N for DDIM.
    "iddpm-space-timesteps": """
def spaced_steps(num_timesteps, section_counts):
    if isinstance(section_counts, str):
        if section_counts.startswith("ddim"):
            n = int(section_counts[4:])
            return sorted(set(range(0, num_timesteps, max(num_timesteps // n, 1))))
        section_counts = [int(c) for c in section_counts.split(",")]
    size = num_timesteps // len(section_counts)
    out = []
    for i, k in enumerate(section_counts):
        stride = size / k
        out += [i * size + int(j * stride) for j in range(k)]
    return sorted(set(out))
""",
    # Floors the log variance instead of clipping it to the second entry at t = 0.
    "iddpm-q-posterior": """
def q_posterior(betas, x_start, x_t, t):
    betas = np.asarray(betas, dtype=np.float64)
    ab = np.cumprod(1.0 - betas)
    ab_prev = np.concatenate([[1.0], ab[:-1]])
    var = betas * (1.0 - ab_prev) / (1.0 - ab)
    logvar = np.log(np.maximum(var, 1e-20))
    c1 = betas * np.sqrt(ab_prev) / (1.0 - ab)
    c2 = (1.0 - ab_prev) * np.sqrt(1.0 - betas) / (1.0 - ab)

    def at(a):
        v = th.from_numpy(a)[t].float()
        return v.reshape(v.shape + (1,) * (x_t.dim() - 1)).expand(x_t.shape)

    return at(c1) * x_start + at(c2) * x_t, at(var), at(logvar)
""",
    # Uses the exponent 1/p instead of 1/(p + 1) for the second guess.
    "torchdiffeq-initial-step": """
def select_initial_step(func, t0, y0, order, rtol, atol, f0=None):
    rms = lambda x: x.abs().pow(2).mean().sqrt()
    if f0 is None:
        f0 = func(t0, y0)
    sc = atol + y0.abs() * rtol
    d0, d1 = rms(y0 / sc), rms(f0 / sc)
    h0 = torch.tensor(1e-6, dtype=y0.dtype) if (d0 < 1e-5 or d1 < 1e-5) else (0.01 * d0 / d1).abs()
    f1 = func(t0 + h0, y0 + h0 * f0)
    d2 = (rms((f1 - f0) / sc) / h0).abs()
    if d1 <= 1e-15 and d2 <= 1e-15:
        h1 = torch.maximum(torch.tensor(1e-6, dtype=y0.dtype), h0 * 1e-3)
    else:
        h1 = (0.01 / torch.maximum(d1, d2)) ** (1.0 / order)
    return torch.minimum(100 * h0, h1.abs()).to(t0.dtype)
""",
    # Lets an accepted step shrink, keeping dfactor when the ratio is below 1.
    "torchdiffeq-step-controller": """
def next_step(error_estimate, y0, y1, last_step, rtol, atol, safety=0.9, ifactor=10.0, dfactor=0.2, order=5):
    tol = atol + rtol * torch.maximum(y0.abs(), y1.abs())
    r = (error_estimate / tol).pow(2).mean().sqrt()
    if r == 0:
        return r, last_step * ifactor
    factor = min(ifactor, max(safety / float(r) ** (1.0 / order), dfactor))
    return r, last_step * factor
""",
    # Uses the classical time offset tau (no weighted-mean correction of S2, C2) with a floating mean, so sine and cosine terms are not decoupled.
    "astropy-lombscargle-floating-mean": """
def lombscargle_slow(t, y, dy, frequency, normalization="standard", fit_mean=True, center_data=True):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    dy = np.ones_like(t) if dy is None else np.asarray(dy, dtype=float)
    w = dy ** -2.0
    w = w / w.sum()
    if fit_mean or center_data:
        y = y - np.dot(w, y)
    out = []
    for f in np.ravel(frequency):
        om = 2 * np.pi * f
        # classical time offset, without the floating-mean correction of S2 and C2
        tau = 0.5 * np.arctan2(np.dot(w, np.sin(2 * om * t)), np.dot(w, np.cos(2 * om * t)))
        s, c = np.sin(om * t - tau), np.cos(om * t - tau)
        Y = np.dot(w, y)
        yc, ys = np.dot(w * y, c), np.dot(w * y, s)
        cc, ss = np.dot(w, c * c), np.dot(w, s * s)
        if fit_mean:
            C, S = np.dot(w, c), np.dot(w, s)
            yc, ys, cc, ss = yc - Y * C, ys - Y * S, cc - C * C, ss - S * S
        out.append(yc ** 2 / cc + ys ** 2 / ss)
    p = np.array(out)
    yy = np.dot(w, y * y)
    if normalization == "standard":
        return p / yy
    if normalization == "model":
        return p / (yy - p)
    if normalization == "log":
        return -np.log(1 - p / yy)
    return p * 0.5 * (dy ** -2.0).sum()
""",
    # Uses the day length of the 15th of each month instead of the mean day length over all days of the month.
    "climate-indices-thornthwaite-pet": """
def eto_thornthwaite(monthly_temps_celsius, latitude_degrees, data_start_year):
    temps = np.asarray(monthly_temps_celsius, dtype=float)
    n = temps.size
    years = -(-n // 12)
    grid = np.full(years * 12, np.nan)
    grid[:n] = np.maximum(temps, 0.0)
    grid = grid.reshape(years, 12)
    heat = np.sum((np.nanmean(grid, axis=0) / 5.0) ** 1.514)
    expo = 6.75e-7 * heat ** 3 - 7.71e-5 * heat ** 2 + 1.792e-2 * heat + 0.49239
    lat = np.deg2rad(float(latitude_degrees))
    out = np.empty_like(grid)
    for y in range(years):
        yr = data_start_year + y
        leap = yr % 4 == 0 and (yr % 100 != 0 or yr % 400 == 0)
        days = np.array([31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)
        mid = np.cumsum(days) - days + 15          # day length on the 15th of each month only
        decl = 0.409 * np.sin(2 * np.pi / 365.0 * mid - 1.39)
        L = 24.0 / np.pi * np.arccos(np.clip(-np.tan(lat) * np.tan(decl), -1.0, 1.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            out[y] = 16.0 * (L / 12.0) * (days / 30.0) * (10.0 * grid[y] / heat) ** expo
    return out.ravel()[:n]
""",
    # Normalizes by the number of intervals N instead of the number of adjacent pairs N-1.
    "elephant-lvr": """
def lvr(time_intervals, R=5.0, with_nan=False):
    isi = np.asarray(time_intervals, dtype=float)
    if isi.size < 2:
        if with_nan:
            return np.nan
        raise ValueError("need at least two intervals")
    s = isi[:-1] + isi[1:]
    terms = (1.0 - 4.0 * isi[:-1] * isi[1:] / s ** 2) * (1.0 + 4.0 * R / s)
    return float(3.0 * np.sum(terms) / isi.size)
""",
    # Drops the spline's constant term c0 and its sum-to-zero constraint, solving (G + lambda I) c = V directly.
    "mne-csd-spherical-spline": """
def csd_transform(pos, sphere, lambda2=1e-5, stiffness=4, n_legendre_terms=50):
    sphere = np.asarray(sphere, dtype=float)
    unit = np.asarray(pos, dtype=float) - sphere[:3]
    unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
    cosang = np.clip(unit @ unit.T, -1.0, 1.0)
    k = np.arange(1, n_legendre_terms + 1, dtype=float)
    base = (2 * k + 1) / (4 * np.pi)
    G = legval(cosang, np.r_[0.0, base / (k * (k + 1)) ** stiffness])
    H = legval(cosang, np.r_[0.0, base / (k * (k + 1)) ** (stiffness - 1)])
    n = len(G)
    C = np.linalg.solve(G + lambda2 * np.eye(n), np.eye(n) - 1.0 / n)
    return H @ C / sphere[3] ** 2
""",
    # Divides the weighted mode sums by the number of q-points instead of the total q-point weight.
    "phonopy-harmonic-thermal-properties": """
def thermal_properties(frequencies, weights, temperatures, cutoff_frequency=None, classical=False):
    energies = np.asarray(frequencies, dtype=float) * THZ_TO_EV
    w = np.broadcast_to(np.asarray(weights, dtype=float)[:, None], energies.shape)
    cut = 0.0 if cutoff_frequency is None or cutoff_frequency < 0 else cutoff_frequency * THZ_TO_EV
    keep = energies > cut
    e, w_mode = energies[keep], w[keep]
    nq = energies.shape[0]
    temps = np.asarray(temperatures, dtype=float)
    temps = temps[temps >= 0]
    F, S, C = (np.zeros(temps.size) for _ in range(3))
    for i, T in enumerate(temps):
        if T <= 0:
            F[i] = 0.0 if classical else np.sum(w_mode * e / 2)
            continue
        kT = KB * T
        x = e / kT
        if classical:
            F[i] = np.sum(w_mode * kT * np.log(x))
            S[i] = np.sum(w_mode * KB * (1 - np.log(x)))
            C[i] = KB * np.sum(w_mode)
        else:
            om = -np.expm1(-x)
            F[i] = np.sum(w_mode * (e / 2 + kT * np.log(om)))
            S[i] = np.sum(w_mode * KB * (x * np.exp(-x) / om - np.log(om)))
            C[i] = np.sum(w_mode * KB * x ** 2 * np.exp(-x) / om ** 2)
    scale = EV_TO_KJMOL / nq
    return temps, F * scale, S * scale * 1000, C * scale * 1000
""",
    # Drops M = ln(T_F/T_R) from the Fermi functions, which is only right when the forward and reverse sample counts are equal.
    "pymbar-bar": """
def bar_estimate(w_F, w_R, uncertainty_method="BAR"):
    wf, wr = np.asarray(w_F, float), np.asarray(w_R, float)
    nf, nr = wf.size, wr.size

    def balance(df):
        return logsumexp(-np.logaddexp(0.0, wf - df)) - logsumexp(-np.logaddexp(0.0, wr + df))

    df = brentq(balance, -100.0, 100.0, xtol=1e-15, rtol=1e-15, maxiter=500)
    ff = np.exp(-np.logaddexp(0.0, wf - df))
    fr = np.exp(-np.logaddexp(0.0, wr + df))
    a_f, a_f2, a_r, a_r2 = ff.mean(), (ff ** 2).mean(), fr.mean(), (fr ** 2).mean()
    nrat = (nf + nr) / (nf * nr)
    if uncertainty_method == "BAR":
        var = a_f2 / a_f ** 2 / nf + a_r2 / a_r ** 2 / nr - nrat
    else:
        var = 1.0 / ((a_f - a_f2) * nf + (a_r - a_r2) * nr) - nrat
    return np.array([df, np.sqrt(var)])
""",
    # Without explicit errors, takes the error as the difference from the previous input vector instead of the previous DIIS output.
    "pyscf-diis": """
def diis_run(xs, errs=None, space=6):
    hist_x, hist_e, outputs = [], [], []
    for k, x in enumerate(xs):
        flat = np.asarray(x, dtype=float).ravel()
        if errs is not None:
            err = np.asarray(errs[k], dtype=float).ravel()
        elif k == 0:
            outputs.append(np.asarray(x))
            continue
        else:
            err = flat - np.asarray(xs[k - 1], dtype=float).ravel()
        hist_x.append(flat)
        hist_e.append(err)
        hist_x, hist_e = hist_x[-space:], hist_e[-space:]
        n = len(hist_x)
        E = np.array(hist_e)
        mat = np.zeros((n + 1, n + 1))
        mat[0, 1:] = mat[1:, 0] = 1.0
        mat[1:, 1:] = E @ E.T
        rhs = np.zeros(n + 1)
        rhs[0] = 1.0
        coef = np.linalg.pinv(mat, rcond=1e-14) @ rhs
        outputs.append((coef[1:] @ np.array(hist_x)).reshape(np.shape(x)))
    return outputs
""",
    # With an intercept on the extreme-quantile subset, divides the sums by the total number of cells instead of the number of selected cells.
    "scvelo-steady-state-gamma": """
def steady_state_fit(s, u, percentile=None, fit_intercept=False, positive_intercept=True, constrain_ratio=None):
    s, u = np.asarray(s, dtype=float), np.asarray(u, dtype=float)
    n_cells, n_genes = s.shape
    low, high = (-np.inf, np.inf) if constrain_ratio is None else (
        (-np.inf, constrain_ratio[0]) if len(constrain_ratio) == 1 else constrain_ratio)
    if not fit_intercept and isinstance(percentile, (list, tuple)):
        percentile = percentile[1]
    offsets, gammas = np.zeros(n_genes), np.zeros(n_genes)
    for g in range(n_genes):
        x, y = s[:, g], u[:, g]
        if percentile is not None:
            score = x / max(x.max(), 1e-3) + y / max(y.max(), 1e-3)
            if isinstance(percentile, (list, tuple)):
                lo_b, hi_b = np.percentile(score, percentile)
                pick = (score <= lo_b) | (score >= hi_b)
            else:
                pick = score >= np.percentile(score, percentile)
            x, y = x[pick], y[pick]
        with np.errstate(divide="ignore", invalid="ignore"):
            if fit_intercept:
                m = n_cells                       # all cells, not the selected ones
                mx, my = x.sum() / m, y.sum() / m
                gamma = (np.dot(x, y) / m - mx * my) / (np.dot(x, x) / m - mx ** 2)
                offset = my - gamma * mx
                if positive_intercept and offset < 0:
                    gamma, offset = np.dot(x, y) / np.dot(x, x), 0.0
            else:
                gamma, offset = np.dot(x, y) / np.dot(x, x), 0.0
        gammas[g] = 0.0 if np.isnan(gamma) else gamma
        offsets[g] = 0.0 if np.isnan(offset) else offset
    return [offsets, np.clip(gammas, low, high)]
""",
    # Treats the no-singleton case like any other (log-normal interval around a zero excess) instead of using the separate no-singleton interval, so it returns (S_obs, S_obs).
    "skbio-chao1-ci": """
def chao1_with_ci(counts, bias_corrected=True, zscore=1.96):
    counts = np.asarray(counts)
    o, s, d = int(np.sum(counts > 0)), int(np.sum(counts == 1)), int(np.sum(counts == 2))
    if not bias_corrected and s and d:
        est = o + s ** 2 / (2 * d)
        r = s / d
        var = d * (r ** 2 / 2 + r ** 3 + r ** 4 / 4)
    else:
        est = o + s * (s - 1) / (2 * (d + 1))
        if s and not d:
            var = s * (s - 1) / 2 + s * (2 * s - 1) ** 2 / 4 - s ** 4 / (4 * est)
        else:
            var = (s * (s - 1) / (2 * (d + 1)) + s * (2 * s - 1) ** 2 / (4 * (d + 1) ** 2)
                   + s ** 2 * d * (s - 1) ** 2 / (4 * (d + 1) ** 4))
    T = est - o
    if T == 0:
        return [float(est), float(o), float(o)]
    K = np.exp(abs(zscore) * np.sqrt(np.log(1 + var / T ** 2)))
    return [float(est), float(o + T / K), float(o + T * K)]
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
