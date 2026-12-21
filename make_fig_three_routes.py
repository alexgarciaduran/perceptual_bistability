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

mpl.rcParams['font.size'] = 8
mpl.rcParams['axes.labelsize'] = 8
mpl.rcParams['axes.titlesize'] = 8
mpl.rcParams['xtick.labelsize'] = 7
mpl.rcParams['ytick.labelsize'] = 7
mpl.rcParams['legend.fontsize'] = 6.5
mpl.rcParams['axes.linewidth'] = 0.8
mpl.rcParams['lines.linewidth'] = 1.0
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['ps.fonttype'] = 42

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Figures')
os.makedirs(FIG_DIR, exist_ok=True)
CACHE = os.path.join(FIG_DIR, 'fig_three_routes_cache.npz')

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
def mf_dynamics(j, b, t_end, dt=0.02, tau=0.2, sigma=0.08, seed=0):
    """Full-cube mean-field relaxation with noise:
    tau dq_i/dt = sigmoid(2 J sum_j (2 q_j - 1) + 2 B) - q_i + noise."""
    rng = np.random.default_rng(seed)
    n = int(t_end / dt)
    q = rng.uniform(0.3, 0.7, NNODE)
    out = np.empty((n, NNODE))
    for k in range(n):
        drive = 2 * j * (THETA @ (2 * q - 1)) + 2 * b
        q = np.clip(q + dt / tau * (sigmoid(drive) - q)
                    + np.sqrt(dt / tau) * sigma * rng.standard_normal(NNODE), 0, 1)
        out[k] = q
    return np.arange(n) * dt, out


def bp_dynamics(j, b, t_end, dt=0.02, tau=0.2, sigma=0.05, alpha=1.0, seed=0):
    """Full-cube belief propagation with noise on the messages:
    M_{i->j} <- (1/a) atanh(tanh(a J) tanh(Q_i - a M_{j->i})), Q_i = sum M + B."""
    rng = np.random.default_rng(seed)
    n = int(t_end / dt)
    M = THETA * rng.uniform(-0.1, 0.1, (NNODE, NNODE))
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


def gibbs_chain(j, b, n_sweep, seed=0):
    """Single-node heat-bath Gibbs. One sweep = NNODE random updates.
    Returns the state (+-1) after every sweep, shape (n_sweep, NNODE)."""
    rng = np.random.default_rng(seed)
    x = rng.choice([-1.0, 1.0], NNODE)
    out = np.empty((n_sweep, NNODE))
    for s in range(n_sweep):
        for _ in range(NNODE):
            i = rng.integers(NNODE)
            x[i] = 1.0 if rng.random() < sigmoid(2 * (j * (THETA[i] @ x) + b)) else -1.0
        out[s] = x
    return out


def running_q(states):
    """Cumulative fraction of time in state +1, per node."""
    return (np.cumsum(states > 0, 0).T / np.arange(1, states.shape[0] + 1)).T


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


def gibbs_jstar_vs_logt(t_lo=1e2, t_hi=1e6, num=60):
    """Gibbs apparent threshold vs chain length: J* = ln T / c grows linearly in ln T."""
    t = np.logspace(np.log10(t_lo), np.log10(t_hi), num)
    return np.log(t), gibbs_jstar(t, 0.0)


def bp_jstar_vs_b(b_list, n, j_scan=np.arange(0.02, 1.4, 0.005)):
    """BP critical coupling vs bias, from counting fixed points of the reduced
    map M = atanh(tanh(J) tanh((n-1) M + B))."""
    m_grid = np.linspace(-4, 4, 201)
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
    """Smallest J at which the upper branch leaves 1/2 by > tol."""
    for j in j_scan:
        if abs(fp_fun(j) - 0.5) > tol:
            return j
    return np.nan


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
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight='bold',
            va='bottom', ha='right')


def draw_necker(ax):
    """The 8-node Necker cube with the shared node colors."""
    for i in range(NNODE):
        for j in range(i + 1, NNODE):
            if THETA[i, j]:
                ax.plot(*zip(POS[i], POS[j]), color='0.6', lw=0.9, zorder=1)
    ax.scatter(POS[:, 0], POS[:, 1], c=NODE_COLORS, s=90, zorder=3,
               edgecolors='k', linewidths=0.5)
    ax.set_xlim(-0.25, 1.75); ax.set_ylim(-0.25, 1.75)
    ax.set_aspect('equal'); ax.axis('off')


def dyn_panel(fig, cell, scheme, j, b, t_end, title, seed, sigma=None):
    """Draw one example-dynamics cell; Gibbs adds an x_i raster strip on top."""
    if scheme == 'gibbs':
        n_sweep = int(t_end)
        states = gibbs_chain(j, b, n_sweep, seed=seed)
        q = running_q(states); x = np.arange(n_sweep)
        sub = cell.subgridspec(2, 1, height_ratios=[1, 3], hspace=0.08)
        axr = fig.add_subplot(sub[0]); axq = fig.add_subplot(sub[1])
        axr.imshow(states.T, aspect='auto', cmap='bwr', vmin=-1, vmax=1,
                   interpolation='nearest', extent=[0, n_sweep, NNODE, 0])
        axr.set_xticks([]); axr.set_yticks([])
        axr.set_title(title, fontsize=7, pad=2)
        for i in range(NNODE):
            axq.plot(x, q[:, i], color=NODE_COLORS[i], lw=0.6, alpha=0.9)
        axq.axhline(0.5, ls='--', color='0.4', lw=0.7)
        axq.set_ylim(-0.02, 1.02); axq.set_xlabel('sweep'); despine(axq)
        return axr, axq
    ax = fig.add_subplot(cell)
    fn = mf_dynamics if scheme == 'mf' else bp_dynamics
    kw = {} if sigma is None else {'sigma': sigma}
    t, q = fn(j, b, t_end, seed=seed, **kw)
    for i in range(NNODE):
        ax.plot(t, q[:, i], color=NODE_COLORS[i], lw=0.6, alpha=0.9)
    ax.axhline(0.5, ls='--', color='0.4', lw=0.7)
    ax.set_ylim(-0.02, 1.02); ax.set_xlabel('time (s)'); ax.set_title(title, fontsize=7, pad=2)
    despine(ax)
    return ax


def bif_panel(ax, lo, hi, j_fp, jstar, jcolor, jlabel):
    mid = np.abs(hi - lo) < 1e-4
    ax.plot(j_fp[mid], hi[mid], 'k-', lw=1.2)
    ax.plot(j_fp[~mid], hi[~mid], 'k-', lw=1.2)
    ax.plot(j_fp[~mid], lo[~mid], 'k-', lw=1.2)
    ax.plot(j_fp[~mid], 0.5 * np.ones((~mid).sum()), 'k--', lw=1.0)
    ax.axvline(jstar, color=jcolor, lw=1.0, alpha=0.75)
    ax.text(jstar + 0.03, 0.06, jlabel, color=jcolor, fontsize=6.5)
    ax.set_xlim(0, 1); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel('coupling $J$'); ax.set_title('bifurcation ($B{=}0$)', fontsize=7, pad=2)
    despine(ax)


def jvsb_mf_panel(ax, n_list, hl_color):
    """MF critical V (exact parametric curve) for a few N; N=3 highlighted."""
    blues = plt.cm.Blues(np.linspace(0.35, 0.95, len(n_list)))
    for n, cc in zip(n_list, blues):
        hl = (n == 3)
        b1, b2, jj = mf_crit_curve(n)
        c = hl_color if hl else cc
        for bb in (b1, b2):
            ax.plot(bb, jj, color=c, lw=(1.6 if hl else 0.8), zorder=(3 if hl else 1))
    ax.set_xlim(-0.5, 0.5); ax.set_ylim(0, 1.0)
    ax.set_xlabel('sensory evidence $B$')
    ax.set_title(r'$J^*$ vs $B$, $N$', fontsize=7, pad=2)
    ax.text(0.03, 0.88, r'$N{=}3$', color=hl_color, fontsize=6.5, transform=ax.transAxes)
    despine(ax)


def jvsb_bp_panel(ax, b_crit, n_list, hl_color):
    """BP critical V from fixed-point counting for a few N; N=3 highlighted."""
    blues = plt.cm.Blues(np.linspace(0.35, 0.95, len(n_list)))
    for n, cc in zip(n_list, blues):
        hl = (n == 3)
        ax.plot(b_crit, bp_jstar_vs_b(b_crit, n), color=(hl_color if hl else cc),
                lw=(1.6 if hl else 0.8), zorder=(3 if hl else 1))
    ax.set_xlim(-0.5, 0.5); ax.set_ylim(0, 1.0)
    ax.set_xlabel('sensory evidence $B$')
    ax.set_title(r'$J^*$ vs $B$, $N$', fontsize=7, pad=2)
    ax.text(0.03, 0.88, r'$N{=}3$', color=hl_color, fontsize=6.5, transform=ax.transAxes)
    despine(ax)


def potential_panel(ax):
    """MF quasi-potential U(q): single well below J*, double well above."""
    q = np.linspace(0, 1, 400)
    for j, ls, lab in [(0.25, '--', r'$J{<}J^*$'), (0.50, '-', r'$J{>}J^*$')]:
        ax.plot(q, mf_potential(q, j), color=C_MF, ls=ls, lw=1.3, label=lab)
    ax.set_xlabel(r'belief $q$'); ax.set_ylabel(r'potential $U(q)$')
    ax.set_title('double-well (MF)', fontsize=7, pad=2)
    ax.legend(frameon=False, handlelength=1.4, loc='upper center', ncol=2,
              columnspacing=1.0)
    despine(ax)


def jlogt_panel(ax):
    """Gibbs apparent threshold grows linearly in ln T (slope 1/c)."""
    lnt, js = gibbs_jstar_vs_logt()
    ax.plot(lnt, js, color=C_GS, lw=1.4)
    for t_, sh in zip((1e3, 1e4, 1e5), (0.45, 0.65, 0.9)):
        ax.plot(np.log(t_), gibbs_jstar(t_, 0.0), 'o', color=plt.cm.Purples(sh), ms=5,
                zorder=5)
    ax.set_xlabel(r'$\ln T$'); ax.set_ylabel(r'$J^*_{\mathrm{Gibbs}}$')
    ax.set_title(r'log law: $J^*{=}\ln T/c$', fontsize=7, pad=2)
    despine(ax)


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------
def make_figure():
    j_fp = np.arange(0.0, 1.0001, 0.004)
    b_crit = np.linspace(-0.5, 0.5, 101)
    n_list = np.arange(3, 11)
    alpha_curve = np.linspace(0.02, 1.49, 300)
    t_gibbs = [1e3, 1e4, 1e5]

    fig = plt.figure(figsize=(7.09, 9.2))
    # Necker PGM, top-left
    ax_pgm = fig.add_axes([0.015, 0.905, 0.12, 0.08])
    draw_necker(ax_pgm)
    ax_pgm.set_title('Necker cube', fontsize=7.5, pad=1)
    bold_letter(ax_pgm, 'a', x=0.0, y=1.02)
    fig.text(0.17, 0.95, 'Three routes to bistability', fontsize=11, fontweight='bold')

    gs = GridSpec(4, 5, figure=fig, height_ratios=[1, 1, 1, 1.25],
                  hspace=0.75, wspace=0.5, left=0.07, right=0.98, top=0.86, bottom=0.055)

    rows = [('mf', C_MF, 'MEAN FIELD', 0.42, 1 / 3, r'$J^*{=}\frac{1}{3}$'),
            ('lbp', C_LBP, 'BELIEF PROP.', 0.62, 0.5 * np.log(3), r'$J^*{=}\frac{1}{2}\ln 3$'),
            ('gibbs', C_GS, 'GIBBS', 1.0, gibbs_jstar(1e3, 0.0), None)]

    for ri, (scheme, col, label, j_hi, jstar, jlab) in enumerate(rows):
        # --- column group 1: three example-dynamics cells -----------------
        t_lo = 30 if scheme != 'gibbs' else 400
        t_hi = 600 if scheme != 'gibbs' else 4000
        axset = dyn_panel(fig, gs[ri, 0], scheme, 0.25, 0.0, t_lo,
                          r'low $J$, $B{=}0$', seed=1 + ri)
        first_ax = axset[1] if scheme == 'gibbs' else axset
        first_ax.set_ylabel(label + '\n' + r'belief $q_i$', fontsize=7.5)
        bold_letter(axset[0] if scheme == 'gibbs' else axset, ['b', 'e', 'h'][ri],
                    x=-0.42, y=(1.25 if scheme == 'gibbs' else 1.08))
        dyn_panel(fig, gs[ri, 1], scheme, 0.25, 0.1, t_lo, r'low $J$, $B{=}0.1$', seed=10 + ri)
        dyn_panel(fig, gs[ri, 2], scheme, j_hi, 0.0, t_hi, rf'high $J{{=}}{j_hi:g}$, $B{{=}}0$', seed=20 + ri)

        # --- column 4: bifurcation ----------------------------------------
        axb = fig.add_subplot(gs[ri, 3])
        if scheme == 'mf':
            lo, hi = mf_branches(j_fp); bif_panel(axb, lo, hi, j_fp, jstar, col, jlab)
            axb.set_ylabel('fixed points $q$')
        elif scheme == 'lbp':
            lo, hi = bp_branches(j_fp); bif_panel(axb, lo, hi, j_fp, jstar, col, jlab)
            axb.set_ylabel('fixed points $q$')
        else:
            jg = np.arange(0.05, 1.0, 0.05)
            occ = gibbs_bifurcation(jg, b=0.0, t_sweep=500, n_chains=12)
            for c in range(occ.shape[1]):
                axb.plot(jg, occ[:, c], '.', color=C_GS, ms=2.5, alpha=0.5)
            axb.axvline(gibbs_jstar(500, 0.0), color=col, lw=1.0, alpha=0.75)
            axb.text(gibbs_jstar(500, 0.0) + 0.03, 0.06, r'$J^*(T)$', color=col, fontsize=6.5)
            axb.axhline(0.5, ls='--', color='0.4', lw=0.7)
            axb.set_xlim(0, 1); axb.set_ylim(-0.02, 1.02)
            axb.set_xlabel('coupling $J$'); axb.set_ylabel(r'time-avg $q$')
            axb.set_title(r'apparent ($T{=}500$)', fontsize=7, pad=2); despine(axb)
        bold_letter(axb, ['c', 'f', 'i'][ri], x=-0.3)

        # --- column 5: J* vs B (and N / T) --------------------------------
        axj = fig.add_subplot(gs[ri, 4])
        if scheme == 'mf':
            jvsb_mf_panel(axj, n_list, col)
            axj.set_ylabel('critical $J^*$')
        elif scheme == 'lbp':
            jvsb_bp_panel(axj, b_crit, n_list, col)
            axj.set_ylabel('critical $J^*$')
        else:
            for t_, sh in zip(t_gibbs, [0.4, 0.62, 0.9]):
                axj.plot(b_crit, gibbs_jstar(t_, b_crit), color=plt.cm.Purples(sh),
                         lw=1.1, label=rf'$T{{=}}10^{{{int(np.log10(t_))}}}$')
            axj.set_xlabel('sensory evidence $B$'); axj.set_ylabel('critical $J^*$')
            axj.set_title(r'$J^*$ vs $B$, $T$', fontsize=7, pad=2); axj.set_ylim(0, 1.6)
            axj.legend(frameon=False, loc='lower center', handlelength=1.0)
            despine(axj)
        bold_letter(axj, ['d', 'g', 'j'][ri], x=-0.3)

    # ================= Bottom: unifying phase diagram ======================
    axm = fig.add_subplot(gs[3, :])
    jc = fbp_jstar(alpha_curve)
    top = 1.6
    axm.fill_between(alpha_curve, jc, top, where=~np.isnan(jc), color='0.88', lw=0)
    axm.plot(alpha_curve, jc, 'k-', lw=1.6, label=r'FBP family $J^*(\alpha)$')
    axm.text(0.2, 1.3, 'bistable', fontsize=9, color='0.35')
    axm.text(1.15, 0.2, 'monostable', fontsize=9, color='0.35')
    axm.plot(0.0, 1 / 3, 'o', color=C_MF, ms=7, zorder=5)
    axm.annotate(r'MF ($\alpha\!\to\!0$)', (0.0, 1 / 3), (0.04, 0.46), color=C_MF, fontsize=8)
    axm.plot(1.0, 0.5 * np.log(3), 'o', color=C_LBP, ms=7, zorder=5)
    axm.annotate(r'LBP ($\alpha{=}1$)', (1.0, 0.5 * np.log(3)), (1.04, 0.42), color=C_LBP, fontsize=8)
    for t_ in t_gibbs:
        y = gibbs_jstar(t_, 0.0)
        axm.axhline(y, color=C_GS, lw=1.0, ls=':')
        axm.text(1.49, y + 0.015, rf'Gibbs $T{{=}}10^{{{int(np.log10(t_))}}}$',
                 color=C_GS, fontsize=7, va='bottom', ha='right')
    axm.set_xlim(0, 1.5); axm.set_ylim(0, top)
    axm.set_xlabel(r'fractional exponent $\alpha$')
    axm.set_ylabel(r'critical coupling $J^*$ ($B{=}0$)')
    axm.set_title(r'unifying view: $J^*(\alpha)$ for MF/FBP and $J^*(T)$ for Gibbs', fontsize=8, pad=3)
    despine(axm); bold_letter(axm, 'k', x=-0.055)

    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'fig_three_routes.{ext}'), dpi=300, bbox_inches='tight')
    return fig


if __name__ == '__main__':
    print('Numerical checks (label | numeric | reference | abs diff):')
    for lab, num, ref in run_checks():
        print(f'  {lab:46s} {num:.5f}  {ref:.5f}  {abs(num - ref):.2e}')
    make_figure()
    print('saved figure to', FIG_DIR)
