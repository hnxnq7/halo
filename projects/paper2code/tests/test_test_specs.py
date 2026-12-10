"""Test specs (frozen before scoring): the authors' reference passes on several seeds, a plausible slip fails."""
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.sandbox import run_candidate  # noqa: E402
from pipeline.build_item import build  # noqa: E402

TEST = ROOT / "data/test_specs"

UNFAITHFUL = {
    # Takes the i.i.d. standard error over m instead of sqrt(m (m - 1)).
    "deff-cluster-robust-se": """
def cluster_se_and_deff(contrib, clusters):
    # Stata-style CR1 factor g/(g-1) * (m-1)/(m-1) applied with m instead of the cluster factor alone, and iid over m^2.
    c = np.asarray(contrib, float); m = c.size; r = c - c.mean()
    iid = np.sqrt(r @ r) / m
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    s = np.bincount(inv, weights=r); g = s.size
    cl = np.sqrt((g / (g - 1) if g > 1 else 1.0) * (s @ s)) / m
    return iid, cl, (cl / iid) ** 2
""",
    # Adds the pseudo-count at the largest value for both endpoints and uses Monte Carlo quantiles.
    "gaffke-ci": """
def gaffke_ci(counts, values, alpha=0.05):
    # Adds the pseudo-count to both endpoints at the same (argmax) category.
    from scipy.special import betaincinv
    import numpy as np
    c = np.asarray(counts, float); v = np.asarray(values, float)
    a = c.copy(); a[int(np.argmax(v))] += 1
    rng = np.random.default_rng(0)
    y = rng.dirichlet(np.maximum(a, 1e-12), size=200000) @ v
    return {"lower": float(np.quantile(y, alpha / 2)), "upper": float(np.quantile(y, 1 - alpha / 2))}
""",
    # Leaves out the extra observation at the bound.
    "gaffke-test-pvalue": """
def _cdf(a, w, y):
    keep = a > 0; a = a[keep]; w = w[keep]
    if y <= w.min(): return 0.0
    if y >= w.max(): return 1.0
    lam = w - y
    f = lambda t: (np.prod((1 - 1j * t * lam) ** (-a)) / t).imag
    v, _ = scipy.integrate.quad(f, 0, np.inf, limit=2000, epsabs=1e-13, epsrel=1e-12)
    return 0.5 - v / math.pi
def gaffke_pvalue(x, popmean, bounds=(0.0, 1.0), alternative="two-sided"):
    # Adds no extra observation at the bound.
    x = np.asarray(x, float); a = np.ones(len(x))
    pg = _cdf(a, x, popmean) if len(np.unique(x)) > 1 else float(x[0] <= popmean)
    pl = 1 - _cdf(a, x, popmean) if len(np.unique(x)) > 1 else float(x[0] >= popmean)
    p = pg if alternative == "greater" else pl if alternative == "less" else min(1.0, 2 * min(pg, pl))
    return float(x.mean()), float(p)
""",
    # Cubes and applies tanh channel by channel, ignoring the grading.
    "isotypic-graded-nonlinearity": """
def graded_nonlinearity(U):
    # Plain pointwise cube and tanh of each channel.
    return U ** 3, np.tanh(U)
""",
    # Applies DST-I on all M + 1 points of odd channels and drops the T2 twiddle.
    "isotypic-spectral-transform": """
def isotypic_transform(U, mode, inverse=False):
    # Odd channels: DST-I on all M+1 points instead of the interior; T2 without the twiddle.
    from scipy.fft import dct, dst, fft, ifft
    d = int(U.shape[-1]).bit_length() - 1; n = U.shape[0]
    M = n - 1 if mode == "AR" else n
    if mode == "AR":
        W = np.zeros_like(U, dtype=float); sc = 1 / (2 * M) if inverse else 1.0
        for c in range(2 ** d):
            A = U[..., c].copy()
            for ax in range(d):
                A = (dst(A, type=1, axis=ax) if (c >> ax) & 1 else dct(A, type=1, axis=ax)) * sc
            W[..., c] = A
        return W
    W = np.zeros(U.shape, complex)
    for c in range(2 ** d):
        A = U[..., c].astype(complex)
        for ax in range(d):
            A = ifft(A, axis=ax) if inverse else fft(A, axis=ax)
        W[..., c] = A
    return W.real if inverse else np.stack([W.real, W.imag], -1)
""",
    # Processes the axes in increasing order, so axis i lands on bit d - 1 - i.
    "isotypic-split": """
def isotypic_split(u):
    # Axes in increasing order, so axis i lands on bit d-1-i.
    d, N = u.ndim, u.shape[0]; M = N // 2
    refl = np.concatenate([[0], np.arange(N - 1, 0, -1)])
    vals = [u.astype(float)]
    for ax in range(d):
        nv = []
        for v in vals:
            vr = np.take(v, refl, axis=ax)
            sl = [slice(None)] * d; sl[ax] = slice(0, M + 1)
            ve = 0.5 * (v + vr)[tuple(sl)]; vo = 0.5 * (v - vr)[tuple(sl)]
            s0 = [slice(None)] * d; s0[ax] = 0; sM = [slice(None)] * d; sM[ax] = M
            vo[tuple(s0)] = 0; vo[tuple(sM)] = 0
            nv.extend([ve, vo])
        vals = nv
    return np.stack(vals, axis=-1)
""",
    # Transforms the map circularly, with no reflect extension.
    "panbase-band-split": """
def band_split(d, ratio=4.0):
    # Circular FFT with no reflect extension.
    N, C, H, W = d.shape
    fy = torch.fft.fftfreq(H, dtype=torch.float64)[:, None]
    fx = torch.fft.rfftfreq(W, dtype=torch.float64)[None, :]
    nu = 2.0 * ratio * torch.sqrt(fx ** 2 + fy ** 2)
    a1, a2 = torch.sigmoid((nu - 1) / 0.15), torch.sigmoid((nu - 2) / 0.15)
    Wm = torch.stack([1 - a1, a1 - a2, a2]).to(d.dtype)
    return torch.fft.irfft2(torch.fft.rfft2(d)[:, :, None] * Wm[None, None], s=(H, W))
""",
    # Applies the phase ramp with the opposite sign, giving d(x - tau).
    "panbase-fourier-shift": """
def fourier_shift(d, tau, halo=16):
    # Opposite sign: shifts to d(x - tau).
    N, C, H, W = d.shape
    p = int(halo)
    de = F.pad(d, (p, p + (1 - (W + 2 * p) % 2), p, p + (1 - (H + 2 * p) % 2)), mode="reflect")
    Hp, Wp = de.shape[-2:]
    fy = torch.fft.fftfreq(Hp, dtype=d.dtype)[:, None]
    fx = torch.fft.fftfreq(Wp, dtype=d.dtype)[None, :]
    ph = -2 * torch.pi * (fy[None] * tau[:, 0, None, None] + fx[None] * tau[:, 1, None, None])
    out = torch.fft.ifft2(torch.fft.fft2(de) * torch.polar(torch.ones_like(ph), ph)[:, None])
    return out.real[..., p:p + H, p:p + W]
""",
    # Uses the separable outer product of the 1-D Kaiser window instead of the radial window.
    "panbase-mtf-kernel": """
def mtf_kernel(gnyq, ratio=4, size=41):
    # Separable window: outer product of the 1-D Kaiser window instead of the radial one.
    half = (size - 1) / 2
    k = np.arange(-half, half + 1.0)
    alpha = np.sqrt(((size - 1) / (2 * ratio)) ** 2 / (-2 * np.log(gnyq)))
    g = np.exp(-(k[None, :] ** 2 + k[:, None] ** 2) / (2 * alpha ** 2))
    g[g < np.finfo(g.dtype).eps * g.max()] = 0
    g = g / g.sum(); g = g / g.max()
    h = np.real(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(g)))[::-1, ::-1])
    w = np.kaiser(size, 0.5)
    return h * np.outer(w, w)
""",
    # Keeps the integer peak only (no parabolic refinement) and no band limit.
    "panbase-phase-correlation": """
def coarse_shift(L, PL, ratio=4.0, max_shift=None, nu_max=1.5):
    # No sub-pixel refinement and no band limit.
    N, C, H, W = L.shape
    if max_shift is None:
        max_shift = float(min(32, min(H, W) // 4))
    X = L.flatten(2).transpose(1, 2).double(); y = PL.flatten(2).transpose(1, 2).double()
    mx, my = X.mean(1, keepdim=True), y.mean(1, keepdim=True)
    a = torch.linalg.lstsq(X - mx, y - my).solution
    I = (X @ a + (my - mx @ a)).transpose(1, 2).reshape(N, 1, H, W)
    win = torch.hann_window(H, periodic=False, dtype=L.dtype)[:, None] * torch.hann_window(W, periodic=False, dtype=L.dtype)[None]
    za = (PL - PL.mean((-2, -1), keepdim=True)) * win; zb = (I - I.mean((-2, -1), keepdim=True)) * win
    R = torch.fft.fft2(za) * torch.fft.fft2(zb).conj(); R = R / R.abs().clamp_min(1e-12)
    c = torch.fft.ifft2(R).real[:, 0]
    ys = torch.fft.fftfreq(H, 1.0 / H, dtype=L.dtype); xs = torch.fft.fftfreq(W, 1.0 / W, dtype=L.dtype)
    far = (ys.abs()[:, None] > max_shift) | (xs.abs()[None] > max_shift)
    idx = c.masked_fill(far[None], -1e30).flatten(1).argmax(1)
    return torch.stack([ys[idx // W], xs[idx % W]], -1)
""",
    # Places the Gauss-Legendre nodes in r instead of r^2.
    "rcwa-disk-pupil": """
def disk_pupil(numerical_aperture=0.30, chief_ray_angle_deg=0.0, chief_ray_azimuth_deg=0.0, radial_order=2,
               azimuth_count=8, reference_index=1.0):
    # Gauss-Legendre in r instead of r^2 (radius proportional to the node).
    x, w = np.polynomial.legendre.leggauss(radial_order); x, w = 0.5 * (x + 1), 0.5 * w
    R = numerical_aperture / reference_index
    cs = math.sin(math.radians(chief_ray_angle_deg)); cp = math.radians(chief_ray_azimuth_deg)
    out = []
    for t, wt in zip(x, w):
        r = R * t; area = math.pi * R ** 2 * wt / azimuth_count
        for k in range(azimuth_count):
            p = math.pi / 4 + 2 * math.pi * k / azimuth_count
            sx, sy = cs * math.cos(cp) + r * math.cos(p), cs * math.sin(cp) + r * math.sin(p)
            th = math.asin(math.hypot(sx, sy))
            out.append([th, math.atan2(sy, sx), area / math.cos(th)])
    out = np.array(out); out[:, 2] *= math.cos(math.radians(chief_ray_angle_deg)) ** 4 / out[:, 2].sum()
    return out
""",
    # Takes the gradient without the Gaussian pre-smoothing.
    "rcwa-normal-tensor": """
def normal_tensor(rho, period, b):
    # No pre-smoothing before the gradient.
    rho = rho.double(); h, w = rho.shape[-2:]
    (b1x, b1y), (_, b2y) = b
    m = torch.fft.fftfreq(h, d=1.0 / h, dtype=torch.float64)[:, None]
    n = torch.fft.fftfreq(w, d=1.0 / w, dtype=torch.float64)[None, :]
    gx, gy = 2 * math.pi * m * b1x, 2 * math.pi * (m * b1y + n * b2y)
    g2 = gx ** 2 + gy ** 2
    f = torch.fft.fft2(rho)
    dx, dy = torch.fft.ifft2(1j * gx * f).real, torch.fft.ifft2(1j * gy * f).real
    j = torch.fft.ifft2(torch.fft.fft2(torch.stack((dx * dx, dy * dy, dx * dy), 1)) / (1 + (0.045 * min(period)) ** 2 * g2)).real
    tr = j[:, :1] + j[:, 1:2]
    fl = 1e-9 * tr.amax((2, 3), keepdim=True) + 1e-30
    return (j + fl * torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64)[None, :, None, None]) / (tr + fl)
""",
    # Searches only |m| <= M and |n| <= N, missing the oblique ellipse's outer orders.
    "rcwa-truncated-orders": """
def truncated_orders(orders, lattice_angle_deg=90.0, truncation="auto"):
    # Searches only |m| <= M, |n| <= N, so it misses the oblique ellipse's outer orders.
    ox, oy = orders
    if truncation == "auto":
        truncation = "rectangular" if lattice_angle_deg == 90 else "circular"
    if truncation == "rectangular" or min(ox, oy) == 0:
        return [(m, n) for m in range(-ox, ox + 1) for n in range(-oy, oy + 1)]
    c = math.cos(math.radians(lattice_angle_deg))
    return [(m, n) for m in range(-ox, ox + 1) for n in range(-oy, oy + 1)
            if (m / ox) ** 2 + (n / oy) ** 2 - 2 * (m / ox) * (n / oy) * c <= 1 + 1e-9]
""",
    # Compares quantiles on the candidate's k ranks instead of the merged breakpoints.
    "sots-sliced-wasserstein": """
def sliced_wasserstein(candidates, X, directions, p=2, method="uniform"):
    # Matches quantiles on a fixed grid of k points (the candidate's ranks) instead of the merged breakpoints.
    pc = torch.einsum("cid,ld->cli", candidates, directions).sort(-1).values
    px = (X @ directions.T).T.sort(-1).values
    k, n = pc.shape[-1], px.shape[-1]
    idx = torch.clamp(torch.ceil(torch.arange(1, k + 1) / k * n).long() - 1, max=n - 1)
    w = (torch.abs(pc - px[:, idx][None]) ** p).mean(-1)
    if method == "ebsw":
        wt = torch.exp(w); wt = wt / wt.sum(1, keepdim=True)
        return (w * wt).sum(1) ** (1 / p)
    return w.mean(1) ** (1 / p)
""",
    # Sums G instead of G squared.
    "stockwell-acceptance": """
def acceptance_and_success(h):
    # Uses G instead of G squared.
    N = len(h); x = np.arange(N); c = np.where(x > N // 2, x - N, x)
    G = np.zeros((N, N)); G[0, 0] = 1
    for n in range(1, N):
        G[n] = np.exp(-2 * np.pi ** 2 * c ** 2 / c[n] ** 2)
    W = np.array([G[np.arange(N), (k - np.arange(N)) % N].sum() for k in range(N)])
    H = np.fft.fft(np.asarray(h) / np.linalg.norm(h), norm="ortho")
    return W, float((np.abs(H) ** 2 * W).sum() / N)
""",
    # Evaluates the window at the uncentred offset m instead of the centred m~.
    "stockwell-s-transform": """
def s_transform(h_real, h_imag):
    h = np.asarray(h_real) + 1j * np.asarray(h_imag)
    # Window in the uncentred index m instead of the centred m~.
    N = h.size
    H = np.fft.fft(h, norm="ortho")
    S = np.zeros((N, N), complex)
    m = np.arange(N)
    for n in range(N):
        if n == 0:
            G = (m == 0).astype(float)
        else:
            nt = n if n <= N // 2 else n - N
            G = np.exp(-2 * np.pi ** 2 * m ** 2 / nt ** 2)
        S[n] = np.fft.ifft(H[(m + n) % N] * G, norm="ortho")
    return np.stack([S.real, S.imag])
""",
    # Releases u x z with u before the facilitation jump instead of u+.
    "stpx-release-sensitivities": """
def release_and_sensitivities(U, tau_d, tau_f, spikes):
    # Releases from u before the facilitation jump (u instead of u+).
    d_f, d_d = np.exp(-10.0 / tau_f), np.exp(-10.0 / tau_d)
    u, x, q, C = 0.0, 1.0, [], []
    for z in spikes:
        z = float(z); up = u + U * (1 - u) * z
        dq = x * (up + z * U * (1 - u))
        C.append([d_f * (1 - U * z), -d_d * x * z * (1 - U * z), d_d * (1 - up * z), d_f * U * (1 - u), -d_d * dq,
                  x * z * (1 - U * z), up * z, dq])
        q.append(u * x * z)
        u, x = d_f * up, 1 - d_d * (1 - x + up * x * z)
    return np.array(q), np.array(C).T
""",
    # Divides the transport cost by k - 1 instead of k.
    "unicorn-unimodal-ot": """
def unicorn_head(h_mu, h_sigma, targets, num_classes, bins_limit=1.0):
    # Cost divided by k - 1 instead of k.
    mu = torch.tanh(h_mu); sig = F.softplus(h_sigma).clamp(0.1, 100)
    t = torch.arange(num_classes + 1) / num_classes * 2 * bins_limit - bins_limit
    d = torch.distributions.Normal(mu, sig)
    p = d.cdf(t[1:]) - d.cdf(t[:-1]); p = p / p.sum(1, keepdim=True)
    i = torch.arange(num_classes).float()
    C = (i[None] - i[:, None]).abs() / (num_classes - 1)
    return p, (C[targets] * p).sum(1).mean()
""",
}


def _ids():
    return sorted(p.stem for p in TEST.glob("*.yaml"))


def test_every_test_spec_has_an_unfaithful_case():
    assert set(_ids()) == set(UNFAITHFUL)


@pytest.mark.parametrize("spec_id", _ids())
def test_test_reference_passes_and_unfaithful_fails(spec_id):
    spec = yaml.safe_load((TEST / f"{spec_id}.yaml").read_text())
    assert spec["paper"]["code_first_commit"] >= "2026-11-21", "test code must postdate the base model's release"
    for seed in (0, 1, 2):
        assert run_candidate(spec["reference"], build(spec, seed=seed)).all_passed
    assert not run_candidate(UNFAITHFUL[spec_id], build(spec)).all_passed


def test_test_split_shares_no_paper_with_train_or_eval():
    def papers(folder):
        return {yaml.safe_load(p.read_text())["paper"]["arxiv_id"] for p in (ROOT / folder).glob("*.yaml")}
    test = papers("data/test_specs")
    assert not test & (papers("data/specs") | papers("data/eval_specs"))
