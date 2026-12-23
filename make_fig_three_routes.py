# -*- coding: utf-8 -*-
"""
Three routes to bistability: Gibbs sampling, mean field and (fractional)
belief propagation on the Necker-cube MRF.

Main-text figure for the approximate-inference / bistable-perception paper.
Self-contained: only numpy / matplotlib. No slow occupancy runs; the Gibbs
example chains are short and cached to .npz.

@author: alex
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpec

# ---- single knob for all text: every other size is derived from FS ----------
FS = 15
FS_SMALL = FS - 1        # panel titles, tick labels, in-panel annotations
FS_TINY = FS - 1.5       # legends, small in-panel labels
FS_LETTER = FS           # bold panel letters
FS_SUPTITLE = FS + 4     # figure title

mpl.rcParams['font.size'] = FS
mpl.rcParams['axes.labelsize'] = FS
mpl.rcParams['axes.titlesize'] = FS
mpl.rcParams['xtick.labelsize'] = FS_SMALL
mpl.rcParams['ytick.labelsize'] = FS_SMALL
mpl.rcParams['legend.fontsize'] = FS_TINY
mpl.rcParams['axes.linewidth'] = 0.8
mpl.rcParams['lines.linewidth'] = 2.5     # bold default; thin cases override locally
LW_MAIN = 3.0        # hero curves (bifurcation, potential, FBP family)
LW_FAM = 2.3         # the N-family of J* curves
LW_REF = 1.2         # dashed reference lines, cube edges
LW_TRACE = 1.2       # overlapping per-node dynamics traces
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42

# outputs live outside the repo: figures in SAVE_FOLDER, cache in its subfolder
pc_name = 'alex'
if pc_name == 'alex':
    SAVE_FOLDER = 'C:/Users/alexg/OneDrive/Escritorio/phd/folder_save/figures_paper_app_inf/'  # Alex
elif pc_name == 'alex_CRM':
    SAVE_FOLDER = 'C:/Users/agarcia/Desktop/phd/folder_save/figures_paper_app_inf/'  # Alex CRM
CACHE_FOLDER = SAVE_FOLDER + 'figures_cache/'
os.makedirs(CACHE_FOLDER, exist_ok=True)
FIG_DIR = SAVE_FOLDER
CACHE = os.path.join(CACHE_FOLDER, 'fig_three_routes_cache.npz')

# ---- disk cache: slow sims (Gibbs chains, 8D dynamics, fp-counting) ----------
_CACHE, _CACHE_DIRTY = {}, False


_SEP = '\x1f'   # separates a cache key from its element tag in the npz


def cache_load():
    """Load the disk cache. Plain-array npz (no pickle) -> portable across numpy
    versions, so the same file is reused by any interpreter."""
    global _CACHE
    _CACHE = {}
    if not os.path.exists(CACHE):
        return
    try:
        with np.load(CACHE) as z:
            groups = {}
            for name in z.files:
                key, tag = name.rsplit(_SEP, 1)
                groups.setdefault(key, []).append((tag, z[name]))
        for key, items in groups.items():
            if len(items) == 1 and items[0][0][0] == 'S':
                _CACHE[key] = items[0][1]                 # single array
            else:
                items.sort(key=lambda it: int(it[0][1:]))  # tuple: T0, T1, ...
                _CACHE[key] = tuple(a for _, a in items)
    except Exception:
        _CACHE = {}


def cache_save():
    if not _CACHE_DIRTY:
        return
    flat = {}
    for key, val in _CACHE.items():
        if isinstance(val, tuple):
            for i, a in enumerate(val):
                flat[f'{key}{_SEP}T{i}'] = np.asarray(a)
        else:
            flat[f'{key}{_SEP}S0'] = np.asarray(val)
    np.savez(CACHE, **flat)


def cached(key, fn):
    """Return fn() for a string key, computing once and reusing across runs."""
    global _CACHE_DIRTY
    if key not in _CACHE:
        _CACHE[key] = fn(); _CACHE_DIRTY = True
    return _CACHE[key]

# Necker cube: 8 nodes, 3 neighbors each, gauged so every coupling is positive.
THETA = np.array([[0, 1, 1, 0, 1, 0, 0, 0], [1, 0, 0, 1, 0, 1, 0, 0],
                  [1, 0, 0, 1, 0, 0, 1, 0], [0, 1, 1, 0, 0, 0, 0, 1],
                  [1, 0, 0, 0, 0, 1, 1, 0], [0, 1, 0, 0, 1, 0, 0, 1],
                  [0, 0, 1, 0, 1, 0, 0, 1], [0, 0, 0, 1, 0, 1, 1, 0]], float)
NNODE = THETA.shape[0]
NNEI = 3

NODE_COLORS = plt.cm.tab10(np.arange(NNODE))        # shared per-node palette
C_MF, C_LBP, C_GS = '#d62728', '#1f77b4', '#7f3f98'  # one identity color / scheme
# cube layout: front face {0,1,3,2}, back face {4,5,7,6}, verticals 0-4,1-5,2-6,3-7
POS = np.array([[0, 1], [1, 1], [0, 0], [1, 0],
                [0.45, 1.45], [1.45, 1.45], [0.45, 0.45], [1.45, 0.45]])


def sigmoid(x):
    """Numerically stable logistic."""
    x = np.clip(x, -60, 60)
    return 1.0 / (1.0 + np.exp(-x))


# ----------------------------------------------------------------------------
# Example dynamics (column group 1)
# ----------------------------------------------------------------------------
def mf_dynamics(j, b, t_end, dt=0.02, tau=0.2, sigma=0.08, seed=0, q0=None):
    """Full-cube mean-field relaxation with noise:
    tau dq_i/dt = sigmoid(2 J sum_j (2 q_j - 1) + 2 B) - q_i + noise.
    q0: initial belief (scalar) for every node; random near 1/2 if None."""
    rng = np.random.default_rng(seed)
    n = int(t_end / dt)
    q = rng.uniform(0.3, 0.7, NNODE) if q0 is None else np.full(NNODE, float(q0))
    out = np.empty((n, NNODE))
    for k in range(n):
        drive = 2 * j * (THETA @ (2 * q - 1)) + 2 * b
        q = np.clip(q + dt / tau * (sigmoid(drive) - q)
                    + np.sqrt(dt / tau) * sigma * rng.standard_normal(NNODE), 0, 1)
        out[k] = q
    return np.arange(n) * dt, out


def bp_dynamics(j, b, t_end, dt=0.02, tau=0.2, sigma=0.05, alpha=1.0, seed=0, m0=None):
    """Full-cube belief propagation with noise on the messages:
    M_{i->j} <- (1/a) atanh(tanh(a J) tanh(Q_i - a M_{j->i})), Q_i = sum M + B.
    m0: initial message bias (scalar); small random if None."""
    rng = np.random.default_rng(seed)
    n = int(t_end / dt)
    M = THETA * (rng.uniform(-0.1, 0.1, (NNODE, NNODE)) if m0 is None
                 else m0 + rng.uniform(-0.03, 0.03, (NNODE, NNODE)))
    ta = np.tanh(alpha * j)
    out = np.empty((n, NNODE))
    for k in range(n):
        Q = b + (M * THETA).sum(0)
        cav = Q[None, :] - alpha * M.T
        target = (1.0 / alpha) * np.arctanh(np.clip(ta * np.tanh(cav), -0.999, 0.999)) * THETA.T
        M = (M.T + dt / tau * (target - M.T)
             + np.sqrt(dt / tau) * sigma * rng.standard_normal((NNODE, NNODE)) * THETA.T).T
        out[k] = sigmoid(2 * (b + (M * THETA).sum(0)))
    return np.arange(n) * dt, out


def gibbs_chain(j, b, n_sweep, seed=0, x0=None):
    """Single-node heat-bath Gibbs. One sweep = NNODE random updates.
    Returns the state (+-1) after every sweep, shape (n_sweep, NNODE).
    x0: initial state (array of +-1); random if None."""
    rng = np.random.default_rng(seed)
    x = rng.choice([-1.0, 1.0], NNODE) if x0 is None else np.array(x0, float)
    out = np.empty((n_sweep, NNODE))
    for s in range(n_sweep):
        for _ in range(NNODE):
            i = rng.integers(NNODE)
            x[i] = 1.0 if rng.random() < sigmoid(2 * (j * (THETA[i] @ x) + b)) else -1.0
        out[s] = x
    return out


def window_q(states, win=10):
    """Fraction of the last `win` sweeps spent in state +1, per node (causal)."""
    c = np.cumsum(np.vstack([np.zeros((1, states.shape[1])), states > 0]), 0)
    idx = np.arange(1, states.shape[0] + 1)
    return (c[idx] - c[np.maximum(idx - win, 0)]) / np.minimum(idx, win)[:, None]


def count_switches(m, lo=0.3, hi=0.7):
    """Indices where a (smoothed) cube-mean belief crosses between the two percepts."""
    s, out = 0, []
    for k, v in enumerate(m):
        new = 1 if v > hi else (-1 if v < lo else s)
        if s and new != s:
            out.append(k)
        s = new
    return np.array(out, int)


def pick_window(m, length, smooth, n_target=2, margin=0.15):
    """Start index of a window of `length` samples holding n_target switches,
    none within `margin` of either edge. Falls back to the best available."""
    ms = np.convolve(m, np.ones(smooth) / smooth, 'same')
    sw = count_switches(ms)
    best, best_score = 0, -1
    for st in range(0, len(m) - length, max(length // 20, 1)):
        inner = sw[(sw >= st + margin * length) & (sw < st + (1 - margin) * length)]
        edge = sw[(sw >= st) & (sw < st + length)].size - inner.size
        score = (inner.size == n_target) * 10 + min(inner.size, n_target) - edge
        if score > best_score:
            best, best_score = st, score
    return best


# ----------------------------------------------------------------------------
# Fixed points vs J at B = 0 (column 2)
# ----------------------------------------------------------------------------
def mf_branches(j_list, b=0.0, n_iter=400):
    """Stable (from 0.1 / 0.9) and unstable (1/2) MF fixed points."""
    lo, hi = [], []
    for j in j_list:
        q1, q2 = 0.1, 0.9
        for _ in range(n_iter):
            q1 = sigmoid(2 * NNEI * (j * (2 * q1 - 1)) + 2 * b)
            q2 = sigmoid(2 * NNEI * (j * (2 * q2 - 1)) + 2 * b)
        lo.append(q1); hi.append(q2)
    return np.array(lo), np.array(hi)


def bp_branches(j_list, b=0.0, n_iter=400, alpha=1.0):
    """Stable / unstable BP fixed points via the reduced message map."""
    lo, hi = [], []
    for j in j_list:
        ta = np.tanh(alpha * j)
        m1, m2 = -1.5, 1.5
        for _ in range(n_iter):
            m1 = (1 / alpha) * np.arctanh(np.clip(ta * np.tanh((NNEI - alpha) * m1 + b), -1 + 1e-12, 1 - 1e-12))
            m2 = (1 / alpha) * np.arctanh(np.clip(ta * np.tanh((NNEI - alpha) * m2 + b), -1 + 1e-12, 1 - 1e-12))
        lo.append(sigmoid(2 * (NNEI * m1 + b)))
        hi.append(sigmoid(2 * (NNEI * m2 + b)))
    return np.array(lo), np.array(hi)


def gibbs_bifurcation(j_list, b=0.0, t_sweep=400, n_chains=15, seed=0):
    """Per-chain time-average belief (cube mean) vs J, for a finite chain. The
    apparent split away from 1/2 is the Gibbs analog of the bifurcation."""
    out = np.empty((len(j_list), n_chains))
    for ij, j in enumerate(j_list):
        for c in range(n_chains):
            s = gibbs_chain(j, b, t_sweep, seed=seed + 1000 * ij + c)
            out[ij, c] = (s > 0).mean()
    return out


# ----------------------------------------------------------------------------
# Critical coupling J* (column 3 and bottom panel)
# ----------------------------------------------------------------------------
def fbp_jstar(alpha, n=NNEI):
    """Closed-form FBP onset at B = 0: (1/2a) log(n/(n-2a)); nan past a=n/2."""
    alpha = np.asarray(alpha, float)
    return np.where(n - 2 * alpha > 0,
                    (1.0 / (2 * alpha)) * np.log(n / np.maximum(n - 2 * alpha, 1e-9)), np.nan)


def mf_crit_curve(n, j_hi=1.6):
    """Exact MF saddle-node curve, parametrized by J > 1/n (both bias branches).
    Returns (b_minus, b_plus, j); plot b vs j to get the critical V in (B, J*)."""
    j = np.arange(1.0 / n + 1e-4, j_hi, 0.002)
    delta = np.sqrt(1 - 1.0 / (j * n))
    b1 = (np.log((1 - delta) / (1 + delta)) + 2 * n * j * delta) / 2
    b2 = (np.log((1 + delta) / (1 - delta)) - 2 * n * j * delta) / 2
    return b1, b2, j


def mf_potential(q, j, b=0.0):
    """MF quasi-potential U(q): -integral of the drift sigmoid(.)-q. Double-welled
    above J*, single-welled below."""
    drift = sigmoid(2 * (NNEI * j * (2 * q - 1) + b)) - q
    u = -np.concatenate([[0], np.cumsum(0.5 * (drift[1:] + drift[:-1]) * np.diff(q))])
    return u - u.min()


def fbp_potential(j, b, alpha=1.0, m_max=2.5, npts=400):
    """FBP pseudo-potential in the log (message) domain: reduce the fractional
    message map to 1D and integrate the drift. Returns (message m, U), U>=0."""
    m = np.linspace(-m_max, m_max, npts)
    ta = np.tanh(alpha * j)
    g = (1.0 / alpha) * np.arctanh(np.clip(ta * np.tanh((NNEI - alpha) * m + b),
                                           -1 + 1e-12, 1 - 1e-12))
    drift = g - m
    u = -np.concatenate([[0], np.cumsum(0.5 * (drift[1:] + drift[:-1]) * np.diff(m))])
    return m, u - u.min()


def gibbs_energy_profile(j, b):
    """Exact Boltzmann (free) energy over the cube magnetization: enumerate all
    2^N states, E = -(1/2) J s'THETA s - B sum s, bin by magnetization and take
    -ln sum exp(-E) (unnormalized). Returns (belief q, F) with F>=0."""
    s = ((np.arange(2 ** NNODE)[:, None] >> np.arange(NNODE)) & 1) * 2.0 - 1.0
    logw = 0.5 * j * np.einsum('ni,ij,nj->n', s, THETA, s) + b * s.sum(1)   # -E
    mags = np.arange(-NNODE, NNODE + 1, 2)
    msum = s.sum(1).astype(int)
    f = []
    for m in mags:
        w = logw[msum == m]; wm = w.max()
        f.append(-(wm + np.log(np.exp(w - wm).sum())))
    f = np.array(f)
    return (mags / NNODE + 1) / 2, f - f.min()


def gibbs_jstar_vs_logt(t_lo=1e2, t_hi=1e6, num=60):
    """Gibbs apparent threshold vs chain length: J* = ln T / c grows linearly in ln T."""
    t = np.logspace(np.log10(t_lo), np.log10(t_hi), num)
    return np.log(t), gibbs_jstar(t, 0.0)


def bp_jstar_vs_b(b_list, n, j_scan=np.arange(0.02, 1.4, 0.001)):
    """BP critical coupling vs bias, from counting fixed points of the reduced
    map M = atanh(tanh(J) tanh((n-1) M + B))."""
    m_grid = np.linspace(-5, 5, 601)
    out = []
    for b in np.atleast_1d(b_list):
        jstar = np.nan
        for j in j_scan:
            g = np.arctanh(np.clip(np.tanh(j) * np.tanh((n - 1) * m_grid + b), -1 + 1e-12, 1 - 1e-12)) - m_grid
            if np.sum(np.abs(np.diff(np.sign(g))) > 0) >= 3:
                jstar = j; break
        out.append(jstar)
    return np.array(out)


def gibbs_jstar(t, b):
    """Apparent Gibbs threshold J*(T,B) = (ln T + 6|B|)/c, c = 10."""
    return (np.log(t) + 6 * np.abs(b)) / 10.0


def mf_fp_numeric(j, b=0.0, n_iter=1500):
    q = 0.9
    for _ in range(n_iter):
        q = sigmoid(2 * NNEI * (j * (2 * q - 1)) + 2 * b)
    return q


def bp_fp_numeric(j, b=0.0, alpha=1.0, n_iter=1500):
    m = 1.5
    for _ in range(n_iter):
        m = (1 / alpha) * np.arctanh(np.clip(np.tanh(alpha * j) *
             np.tanh((NNEI - alpha) * m + b), -1 + 1e-12, 1 - 1e-12))
    return sigmoid(2 * (NNEI * m + b))


def jstar_continuation(fp_fun, tol=1e-3, j_scan=np.arange(0.0, 1.2, 0.001)):
    """Smallest J at which the upper branch leaves 1/2 by > tol (fp_fun vectorizes)."""
    left = np.abs(fp_fun(j_scan) - 0.5) > tol
    return j_scan[np.argmax(left)] if left.any() else np.nan


def run_checks():
    """Return (label, numeric, reference) rows for the console report."""
    rows = [('MF  J* (continuation vs 1/3)',
             jstar_continuation(lambda j: mf_fp_numeric(j, 0.0)), 1 / 3),
            ('LBP J* (continuation vs 0.5 ln3)',
             jstar_continuation(lambda j: bp_fp_numeric(j, 0.0, 1.0)), 0.5 * np.log(3))]
    for a in (0.5, 0.75, 1.25):
        rows.append((f'FBP J* alpha={a} (continuation vs closed)',
                     jstar_continuation(lambda j: bp_fp_numeric(j, 0.0, a)), float(fbp_jstar(a))))
    for b in (0.0, 0.1, -0.3):
        rows.append((f'q(J=0,B={b}) MF vs sigmoid(2B)', mf_fp_numeric(0.0, b), sigmoid(2 * b)))
        rows.append((f'q(J=0,B={b}) LBP vs sigmoid(2B)', bp_fp_numeric(0.0, b, 1.0), sigmoid(2 * b)))
    dmax = max(abs(bp_fp_numeric(j, 0.0, 0.01) - mf_fp_numeric(j, 0.0))
               for j in (0.1, 0.2, 0.34, 0.5, 0.8))
    rows.append(('max|FBP(alpha=0.01) - MF| fixed point', dmax, 0.0))
    return rows


# ----------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------
def despine(ax):
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)


def bold_letter(ax, s, x=-0.32, y=1.08):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=FS_LETTER, fontweight='bold',
            va='bottom', ha='right')


def draw_necker(ax):
    """The 8-node Necker cube with the shared node colors."""
    for i in range(NNODE):
        for j in range(i + 1, NNODE):
            if THETA[i, j]:
                ax.plot(*zip(POS[i], POS[j]), color='0.6', lw=1.8, zorder=1)
    ax.scatter(POS[:, 0], POS[:, 1], c=NODE_COLORS, s=90, zorder=3,
               edgecolors='k', linewidths=0.5)
    ax.set_xlim(-0.25, 1.75); ax.set_ylim(-0.25, 1.75)
    ax.set_aspect('equal'); ax.axis('off')


def dyn_panel(fig, cell, scheme, j, b, t_end, title, seed, sigma=None, zoom=None,
              show_y=True, axes=None):
    """Draw one example-dynamics cell; Gibbs adds an x_i raster strip on top.
    zoom: if given, simulate t_end but show only a window of that length that
    contains one-two perceptual switches (time axis re-zeroed).
    show_y: show the y tick labels (only the leftmost cell of a row does).
    axes: (axr, axq) for Gibbs, to share one raster/trace gridspec across columns."""
    if scheme == 'gibbs':
        states = cached(f'gibbs|{j}|{b}|{int(t_end)}|{seed}',
                        lambda: gibbs_chain(j, b, int(t_end), seed=seed))
        q = window_q(states, win=50)
        if zoom is not None:
            st = pick_window((states > 0).mean(1), int(zoom), smooth=20)
            states, q = states[st:st + int(zoom)], q[st:st + int(zoom)]
        n_sweep = states.shape[0]; x = np.arange(n_sweep)
        if axes is None:
            sub = cell.subgridspec(2, 1, height_ratios=[1, 3], hspace=0.001)
            axr = fig.add_subplot(sub[0]); axq = fig.add_subplot(sub[1])
        else:
            axr, axq = axes
        axr.imshow(states.T, aspect='auto', cmap='bwr', vmin=-1, vmax=1,
                   interpolation='nearest', extent=[0, n_sweep, NNODE, 0])
        axr.set_xticks([]); axr.set_yticks([])
        axr.set_title(title, fontsize=FS_SMALL, pad=2)
        for i in range(NNODE):
            axq.plot(x, q[:, i], color=NODE_COLORS[i], lw=LW_TRACE, alpha=0.8)
        axq.axhline(0.5, ls='--', color='0.4', lw=LW_REF)
        axq.set_xlim(0, n_sweep); axq.set_ylim(-0.02, 1.02)
        axq.set_xticks([]); axq.set_xlabel('time'); despine(axq)
        if not show_y:
            axq.tick_params(labelleft=False)
        return axr, axq
    ax = fig.add_subplot(cell)
    fn = mf_dynamics if scheme == 'mf' else bp_dynamics
    kw = {} if sigma is None else {'sigma': sigma}
    t, q = cached(f'{scheme}|{j}|{b}|{t_end}|{seed}|{sigma}',
                  lambda: fn(j, b, t_end, seed=seed, **kw))
    dt = t[1] - t[0]
    if zoom is not None:
        L = int(zoom / dt)
        st = pick_window(q.mean(1), L, smooth=int(1.0 / dt))
        t, q = t[st:st + L] - t[st], q[st:st + L]
    k = max(1, len(t) // 300)                 # block-average to ~300 points shown
    if k > 1:
        n = (len(t) // k) * k
        t = t[:n].reshape(-1, k).mean(1); q = q[:n].reshape(-1, k, NNODE).mean(1)
    for i in range(NNODE):
        ax.plot(t, q[:, i], color=NODE_COLORS[i], lw=LW_TRACE, alpha=0.8)
    ax.axhline(0.5, ls='--', color='0.4', lw=LW_REF)
    ax.set_xlim(0, t[-1]); ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([]); ax.set_xlabel('time'); ax.set_title(title, fontsize=FS_SMALL, pad=2)
    despine(ax)
    if not show_y:
        ax.tick_params(labelleft=False)
    return ax


def bif_panel(ax, lo, hi, j_fp, jstar, jcolor, jlabel):
    mid = np.abs(hi - lo) < 1e-4
    ax.plot(j_fp[mid], hi[mid], 'k-', lw=LW_MAIN)
    ax.plot(j_fp[~mid], hi[~mid], 'k-', lw=LW_MAIN)
    ax.plot(j_fp[~mid], lo[~mid], 'k-', lw=LW_MAIN)
    ax.plot(j_fp[~mid], 0.5 * np.ones((~mid).sum()), 'k--', lw=LW_REF)
    ax.axvline(jstar, color=jcolor, lw=2.5, alpha=0.75)
    ax.text(jstar - 0.03, 0.63, jlabel, color=jcolor, fontsize=FS_TINY, ha='right', va='center')
    ax.set_xlim(0, 1); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel('coupling $J$')
    despine(ax)


def jvsb_mf_panel(ax, n_list, hl_color):
    """MF critical V (exact parametric curve) for a few N; N=3 highlighted."""
    blues = plt.cm.Blues(np.linspace(0.35, 0.95, len(n_list)))
    for n, cc in zip(n_list, blues):
        hl = (n == 3)
        b1, b2, jj = mf_crit_curve(n)
        c = hl_color if hl else cc
        for bb in (b1, b2):
            ax.plot(bb, jj, color=c, lw=(LW_MAIN if hl else LW_FAM), zorder=(3 if hl else 1))
    ax.set_xlim(-0.5, 0.5); ax.set_ylim(0, 1.0)
    ax.set_xlabel('sensory evidence $B$')
    ax.text(0.97, 0.93, r'$N{=}3$', color=hl_color, fontsize=FS_TINY,
            ha='right', va='top', transform=ax.transAxes)
    despine(ax)


def jvsb_bp_panel(ax, b_crit, n_list, hl_color):
    """BP critical V from fixed-point counting for a few N; N=3 highlighted."""
    blues = plt.cm.Blues(np.linspace(0.35, 0.95, len(n_list)))
    for n, cc in zip(n_list, blues):
        hl = (n == 3)
        row = cached(f'bp_jvsb|v2|{n}|{len(b_crit)}|{b_crit[0]:.3f}|{b_crit[-1]:.3f}',
                     lambda n=n: bp_jstar_vs_b(b_crit, n))
        ax.plot(b_crit, row, color=(hl_color if hl else cc),
                lw=(LW_MAIN if hl else LW_FAM), zorder=(3 if hl else 1))
    ax.set_xlim(-0.5, 0.5); ax.set_ylim(0, 1.0)
    ax.set_xlabel('sensory evidence $B$')
    ax.text(0.5, 0.95, r'$N{=}3$', color=hl_color, fontsize=FS_TINY,
            ha='center', va='center', transform=ax.transAxes)
    despine(ax)


def potential_panel(ax):
    """MF quasi-potential U(q): single well below J*, double well above."""
    q = np.linspace(0, 1, 400)
    for j, ls, lab in [(0.25, '--', r'$J{<}J^*$'), (0.50, '-', r'$J{>}J^*$')]:
        ax.plot(q, mf_potential(q, j), color=C_MF, ls=ls, lw=1.3, label=lab)
    ax.set_xlabel(r'belief $q$'); ax.set_ylabel(r'potential $U(q)$')
    ax.set_title('double-well (MF)', fontsize=FS_SMALL, pad=2)
    ax.legend(frameon=False, handlelength=1.4, loc='upper center', ncol=2,
              columnspacing=1.0)
    despine(ax)


def pot_example_panel(ax, j, b, title, show_y=True):
    """MF quasi-potential U(q) for one (J, B), normalized to [0, 1]."""
    q = np.linspace(-0.1, 1.1, 400)
    u = mf_potential(q, j, b)
    ax.plot(q, u / u.max(), color='k', lw=LW_MAIN)
    ax.axvline(0.5, ls='--', color='0.4', lw=LW_REF)
    ax.set_xlim(-0.1, 1.1); ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel(r'belief $q$')
    ax.set_yticks([])
    despine(ax)


def jlogt_panel(ax):
    """Gibbs apparent threshold grows linearly in ln T (slope 1/c)."""
    lnt, js = gibbs_jstar_vs_logt()
    ax.plot(lnt, js, color=C_GS, lw=1.4)
    for t_, sh in zip((1e3, 1e4, 1e5), (0.45, 0.65, 0.9)):
        ax.plot(np.log(t_), gibbs_jstar(t_, 0.0), 'o', color=plt.cm.Purples(sh), ms=5,
                zorder=5)
    ax.set_xlabel(r'$\ln T$'); ax.set_ylabel(r'$J^*_{\mathrm{Gibbs}}$')
    ax.set_title(r'log law: $J^*{=}\ln T/c$', fontsize=FS_SMALL, pad=2)
    despine(ax)


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------
def make_figure():
    cache_load()
    j_fp = np.arange(0.0, 1.0001, 0.001)
    b_crit = np.linspace(-0.5, 0.5, 601)
    n_list = np.arange(3, 11)
    alpha_curve = np.linspace(0.0, 1.49, 600)
    t_gibbs = [1e3, 1e4, 1e5]

    gs_shades = [0.4, 0.62, 0.9]   # Purples shades for T=1e3,1e4,1e5 (shared by j and l)

    fig = plt.figure(figsize=(13.3, 10.), layout='constrained')
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.04, wspace=0.02, hspace=0.035)

    # 5 main rows: MF | LBP | GS raster (height h) | GS trace | potentials.
    # Every plot panel has the same height L; only the GS raster adds h on top,
    # so the GS trace is L too and the GS band is L+h while i, j stay at L.
    gs = GridSpec(5, 6, figure=fig, width_ratios=[0.5, 1, 1, 1, 1, 1],
                  height_ratios=[1, 1, 0.3, 1, 1])
    letters = []   # (ax, letter); drawn in figure coords after layout so they align

    # Necker cube: left column, anchored to the top of the MF+LBP span
    ax_pgm = fig.add_subplot(gs[0:2, 0])
    draw_necker(ax_pgm)
    ax_pgm.set_anchor('N')
    ax_pgm.set_title('Necker cube', fontsize=FS_SMALL, pad=2)
    letters.append((ax_pgm, 'a'))

    # bistable examples (column 3): noise/seed give several switches in the window
    HI_EXAMPLE = {'mf': dict(sigma=0.16, seed=11, zoom=150),
                  'lbp': dict(sigma=0.18, seed=2, zoom=150),
                  'gibbs': dict(sigma=None, seed=4, zoom=800)}

    def dyn_cols(scheme, ri, j_hi):
        t_lo = 30 if scheme != 'gibbs' else 400
        t_hi = 600 if scheme != 'gibbs' else 4000
        return [dict(j=0.25, b=0.0, t_end=t_lo, title=r'low $J$, $B{=}0$', seed=1 + ri),
                dict(j=0.25, b=0.1, t_end=t_lo, title=r'low $J$, $B{=}0.1$', seed=10 + ri,
                     show_y=False),
                dict(j=j_hi, b=0.0, t_end=t_hi, title=rf'high $J{{=}}{j_hi:g}$, $B{{=}}0$',
                     show_y=False, **HI_EXAMPLE[scheme])]

    # ======================= MF and LBP rows ==============================
    std = [('mf', C_MF, 'MF', 0.42, 1 / 3, r'$J^*{=}\frac{1}{3}$'),
           ('lbp', C_LBP, 'LBP', 0.62, 0.5 * np.log(3), r'$J^*{=}\frac{1}{2}\ln 3$')]
    for ri, (scheme, col, label, j_hi, jstar, jlab) in enumerate(std):
        cols = dyn_cols(scheme, ri, j_hi)
        axset = dyn_panel(fig, gs[ri, 1], scheme, **cols[0])
        axset.set_ylabel(label + '\n' + r'belief $q_i$', fontsize=FS)
        letters.append((axset, ['b', 'e'][ri]))
        dyn_panel(fig, gs[ri, 2], scheme, **cols[1])
        dyn_panel(fig, gs[ri, 3], scheme, **cols[2])

        axb = fig.add_subplot(gs[ri, 4])
        if scheme == 'mf':
            lo, hi = cached(f'mf_branches|{len(j_fp)}', lambda: mf_branches(j_fp))
        else:
            lo, hi = cached(f'bp_branches|{len(j_fp)}', lambda: bp_branches(j_fp))
        bif_panel(axb, lo, hi, j_fp, jstar, col, jlab)
        axb.set_ylabel('fixed points $q$'); letters.append((axb, ['c', 'f'][ri]))

        axj = fig.add_subplot(gs[ri, 5])
        if scheme == 'mf':
            jvsb_mf_panel(axj, n_list, col)
        else:
            jvsb_bp_panel(axj, b_crit, n_list, col)
        axj.set_ylabel('critical $J^*$'); letters.append((axj, ['d', 'g'][ri]))

    # ======================= Gibbs row (raster + trace) ===================
    for ci, cc in enumerate(dyn_cols('gibbs', 2, 0.8)):
        axr = fig.add_subplot(gs[2, ci + 1]); axq = fig.add_subplot(gs[3, ci + 1])
        dyn_panel(fig, None, 'gibbs', axes=(axr, axq), **cc)
        if ci == 0:
            axq.set_ylabel('GS\n' + r'belief $q_i$', fontsize=FS)
            axr.set_ylabel('Node id')
            letters.append((axr, 'h'))
        if ci == 2:                       # small spin colorbar next to the last raster
            cax = axr.inset_axes([1.03, 0.0, 0.045, 1.0])
            cb = fig.colorbar(axr.images[0], cax=cax, ticks=[-1, 1])
            cb.ax.set_yticklabels([r'$-1$', r'$+1$'])
            cb.ax.tick_params(labelsize=FS_TINY, length=2)
            cb.outline.set_linewidth(0.6)
            cb.set_label(r'$x_i$', fontsize=FS_TINY, labelpad=1)

    axb = fig.add_subplot(gs[3, 4])     # height L, aligned with the GS trace
    jg = np.arange(0.05, 1.0, 0.05)
    occ = cached('gibbs_bif|500|12',
                 lambda: gibbs_bifurcation(jg, b=0.0, t_sweep=500, n_chains=12))
    for c in range(occ.shape[1]):
        axb.plot(jg, occ[:, c], '.', color=C_GS, ms=4.5, alpha=0.5)
    axb.axvline(gibbs_jstar(500, 0.0), color=C_GS, lw=2.5, alpha=0.75)
    axb.text(0.03, 0.82, '$J^*$\n$(T{=}500)$', color=C_GS,
             fontsize=FS_TINY, ha='left', va='center', linespacing=1.2)
    axb.axhline(0.5, ls='--', color='0.4', lw=LW_REF)
    axb.set_xlim(0, 1); axb.set_ylim(-0.02, 1.02)
    axb.set_xlabel('coupling $J$'); axb.set_ylabel(r'time-avg $q$'); despine(axb)
    letters.append((axb, 'i'))

    axj = fig.add_subplot(gs[3, 5])     # height L, aligned with the GS trace
    for t_, sh in zip(t_gibbs, gs_shades):
        axj.plot(b_crit, gibbs_jstar(t_, b_crit), color=plt.cm.Purples(sh), lw=LW_FAM)
    # labels stacked in the empty band below all vertices (V-arms leave no room near them)
    for k, (t_, sh) in enumerate(sorted(zip(t_gibbs, gs_shades), key=lambda p: -p[0])):
        axj.text(0.0, 0.46 - 0.15 * k, rf'$T{{=}}10^{{{int(np.log10(t_))}}}$',
                 color=plt.cm.Purples(sh), fontsize=FS_TINY, ha='center', va='center')
    axj.set_xlabel('sensory evidence $B$'); axj.set_ylabel('critical $J^*$')
    axj.set_xlim(-0.5, 0.5); axj.set_ylim(0, 1.6); despine(axj)
    letters.append((axj, 'j'))

    # ======================= Potentials row ===============================
    pot_specs = [(0.25, 0.0, r'low $J$, $B{=}0$'), (0.25, 0.1, r'low $J$, $B{=}0.1$'),
                 (0.42, 0.0, r'high $J{=}0.42$, $B{=}0$')]
    for ci, (j_, b_, tt) in enumerate(pot_specs):
        axp = fig.add_subplot(gs[4, ci + 1])
        pot_example_panel(axp, j_, b_, tt, show_y=(ci == 0))
        if ci == 0:
            axp.set_ylabel('MF potential', fontsize=FS)
            letters.append((axp, 'k'))

    # ======================= Unifying phase diagram (wide) ================
    axm = fig.add_subplot(gs[4, 4])
    with np.errstate(divide='ignore', invalid='ignore'):
        jc = fbp_jstar(alpha_curve)
    jc[0] = 1.0 / 3                      # analytic alpha->0 limit, so fill reaches MF
    top = 1.6
    axm.fill_between(alpha_curve, jc, top, where=~np.isnan(jc), color='0.88', lw=0)
    axm.plot(alpha_curve, jc, 'k-', lw=LW_MAIN)
    axm.text(0.06, 1.5, 'bistable', fontsize=FS_TINY, color='0.4', va='top')
    axm.text(1.44, 0.08, 'monostable', fontsize=FS_TINY, color='0.4', ha='right')
    axm.plot(0.0, 1 / 3, 'o', color=C_MF, ms=9, zorder=6, clip_on=False)
    axm.annotate('MF', (0.0, 1 / 3), (0.05, 0.42), color=C_MF, fontsize=FS_TINY)
    axm.plot(1.0, 0.5 * np.log(3), 'o', color=C_LBP, ms=9, zorder=6, clip_on=False)
    axm.annotate('LBP', (1.0, 0.5 * np.log(3)), (1.05, 0.44), color=C_LBP, fontsize=FS_TINY)
    for t_, sh in zip(t_gibbs, gs_shades):
        y = gibbs_jstar(t_, 0.0)
        axm.axhline(y, color=plt.cm.Purples(sh), lw=LW_FAM, ls=':')
        axm.text(1.55, y, rf'$T{{=}}10^{{{int(np.log10(t_))}}}$',
                 color=plt.cm.Purples(sh), fontsize=FS_TINY, va='center', ha='left')
    axm.set_xlim(0, 1.5); axm.set_ylim(0, top)
    axm.set_xlabel(r'fractional exponent $\alpha$')
    axm.set_ylabel(r'critical $J^*$')
    despine(axm); letters.append((axm, 'l'))

    # panel letters from laid-out axes: same column -> same x, same row -> same y
    fig.draw_without_rendering()
    for ax, s in letters:
        bb = ax.get_position()
        fig.text(bb.x0 - 0.032, bb.y1 + 0.012, s, fontsize=FS_LETTER,
                 fontweight='bold', ha='right', va='bottom')

    cache_save()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'fig_three_routes.{ext}'), dpi=300, bbox_inches='tight')
    return fig


def _draw_dyn_cell(ax, scheme, sp, j, b, bist):
    """One dynamics cell of the 6x4 figure; bistable cells show a transition."""
    if scheme == 'gibbs':
        if bist and b > 0:                       # biased: start disfavored -> flip
            states = cached(f'dp_g|{j}|{b}|bias',
                            lambda: gibbs_chain(j, b, 1500, seed=0, x0=-np.ones(NNODE)))
            q = window_q(states, 50)
        elif bist:                               # symmetric: long dwells, few switches
            states = cached(f'dp_g|{j}|{b}|{sp["seed"]}',
                            lambda: gibbs_chain(j, b, 8000, seed=sp['seed']))
            q = window_q(states, 50)
            st = pick_window((states > 0).mean(1), 3500, 50); q = q[st:st + 3500]
        else:
            states = cached(f'dp_g|{j}|{b}|mono', lambda: gibbs_chain(j, b, 400, seed=0))
            q = window_q(states, 50)
        x = np.arange(len(q))
        for i in range(NNODE):
            ax.plot(x, q[:, i], color=NODE_COLORS[i], lw=LW_TRACE, alpha=0.8)
        ax.set_xlim(0, len(q) - 1)
    else:
        fn = mf_dynamics if scheme == 'mf' else bp_dynamics
        sig = sp['sb'] if bist else sp['sm']
        if bist and b > 0:                       # biased: start disfavored -> transition
            ini = {'q0': 0.4} if scheme == 'mf' else {'m0': -0.4}
            t, q = cached(f'dp|{scheme}|{j}|{b}|bias',
                          lambda: fn(j, b, 120, seed=1, sigma=sig, **ini))
        elif bist:
            t, q = cached(f'dp|{scheme}|{j}|{b}|{sp["seed"]}',
                          lambda: fn(j, b, 600, seed=sp['seed'], sigma=sig))
            dt = t[1] - t[0]; L = int(150 / dt)
            st = pick_window(q.mean(1), L, int(1 / dt)); t, q = t[st:st + L] - t[st], q[st:st + L]
        else:
            t, q = cached(f'dp|{scheme}|{j}|{b}|mono',
                          lambda: fn(j, b, 30, seed=0, sigma=sig))
        k = max(1, len(t) // 300)
        if k > 1:
            n = (len(t) // k) * k
            t = t[:n].reshape(-1, k).mean(1); q = q[:n].reshape(-1, k, NNODE).mean(1)
        for i in range(NNODE):
            ax.plot(t, q[:, i], color=NODE_COLORS[i], lw=LW_TRACE, alpha=0.8)
        ax.set_xlim(0, t[-1])
    ax.axhline(0.5, ls='--', color='0.4', lw=LW_REF)
    ax.set_ylim(-0.1, 1.1); ax.set_xticks([]); ax.set_xlabel('time'); despine(ax)


def make_fig_dyn_potentials():
    """6x4 figure: every 2 rows is one algorithm (dynamics on top, its effective
    potential below), across 2 monostable and 2 bistable (J, B) conditions."""
    cache_load()
    specs = {'mf':    dict(color='k',  full='Mean field',               jm=0.22, jb=0.45, sm=0.08, sb=0.16, seed=11),
             'lbp':   dict(color='k', full='Loopy belief propagation', jm=0.40, jb=0.62, sm=0.05, sb=0.18, seed=2),
             'gibbs': dict(color='k',  full='Gibbs sampling',           jm=0.25, jb=0.95, seed=2)}
    conds = [('mono', 0.0), ('mono', 0.1), ('bist', 0.0), ('bist', 0.1)]
    titles = ['monostable\n$B{=}0$', 'monostable\n$B{=}0.1$',
              'bistable\n$B{=}0$', 'bistable\n$B{=}0.1$']

    fig = plt.figure(figsize=(11.6, 12.5), layout='constrained')
    fig.get_layout_engine().set(h_pad=0.03, w_pad=0.03, hspace=0.05, wspace=0.05)
    gs = GridSpec(6, 5, figure=fig, width_ratios=[0.1, 1, 1, 1, 1], height_ratios=[1, 0.75] * 3)

    for ai, scheme in enumerate(['mf', 'lbp', 'gibbs']):
        sp = specs[scheme]
        axn = fig.add_subplot(gs[2 * ai:2 * ai + 2, 0]); axn.axis('off')     # algorithm name
        axn.text(0.25, 0.5, sp['full'], rotation=90, va='center', ha='center',
                 fontsize=FS + 3, color=sp['color'], transform=axn.transAxes)  # fontweight='bold'
        for ci, (regime, b) in enumerate(conds):
            bist = regime == 'bist'
            j = sp['jb'] if bist else sp['jm']
            axd = fig.add_subplot(gs[2 * ai, ci + 1])
            _draw_dyn_cell(axd, scheme, sp, j, b, bist)
            if ai == 0:
                axd.set_title(titles[ci], fontsize=FS_SMALL, pad=3)
            if ci == 0:
                axd.set_ylabel(r'belief $q_i$', fontsize=FS); bold_letter(axd, chr(97 + 2 * ai))
            else:
                axd.tick_params(labelleft=False)
            axp = fig.add_subplot(gs[2 * ai + 1, ci + 1])
            if scheme == 'mf':
                x = np.linspace(-0.1, 1.1, 400); U = mf_potential(x, j, b)
                xv, xlim, xlab, style = 0.5, (-0.1, 1.1), r'belief $q$', dict(lw=LW_MAIN)
            elif scheme == 'lbp':                    # zoom tight around the wells
                x, U = fbp_potential(j, b)
                loc = np.r_[False, (U[1:-1] < U[:-2]) & (U[1:-1] < U[2:]), False]
                wells = x[loc]
                edge = max(1.8 * np.abs(wells).max(), 0.6) if wells.size >= 2 else 1.2
                mask = np.abs(x) <= edge; x, U = x[mask], U[mask]
                xv, xlim, xlab, style = 0.0, (-edge, edge), r'message $m$', dict(lw=LW_MAIN)
            else:
                x, U = gibbs_energy_profile(j, b)
                xv, xlim, xlab, style = 0.5, (-0.1, 1.1), r'belief $q$', dict(lw=LW_MAIN, marker='o', ms=4)
            U = (U - U.min()) / (U.max() - U.min() + 1e-12)   # normalize, keep shape
            axp.plot(x, U, color='k', **style)
            axp.axvline(xv, ls='--', color='0.4', lw=LW_REF)
            axp.set_xlim(*xlim); axp.set_ylim(-0.1, 1.1); axp.set_yticks([0, 1])
            axp.set_xlabel(xlab); despine(axp)
            axp.set_yticks([])
            if ci == 0:
                if scheme == 'gibbs':
                    axp.set_ylabel('energy, E', fontsize=FS); bold_letter(axp, chr(97 + 2 * ai + 1))
                else:
                    axp.set_ylabel('potential\n' + r'$V$', fontsize=FS); bold_letter(axp, chr(97 + 2 * ai + 1))
            else:
                axp.tick_params(labelleft=False)

    cache_save()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'fig_dyn_potentials.{ext}'), dpi=300, bbox_inches='tight')
    return fig


if __name__ == '__main__':
    print('Numerical checks (label | numeric | reference | abs diff):')
    for lab, num, ref in run_checks():
        print(f'  {lab:46s} {num:.5f}  {ref:.5f}  {abs(num - ref):.2e}')
    make_figure()
    make_fig_dyn_potentials()
    print('saved figures to', FIG_DIR)
