# -*- coding: utf-8 -*-
"""
Created on Tue Dec 16 2026

@author: alexg

Cartoon of the three inference schemes on one small loopy graph. Top row: where
each scheme's computation lives -- values on nodes (MF), messages on edges
(LBP), samples over time (GS). Bottom row: the belief trajectories q_i(t) for
every node, against the exact marginals (dashed). The GS column shows the
read-out explicitly: a window of samples -> q_i = (#spikes)/W.
"""
import numpy as np
import itertools
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, ConnectionPatch

mpl.rcParams['font.size'] = 13
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

DATA_FOLDER = 'C:/Users/alexg/Onedrive/Escritorio/phd/folder_save/comparison_algorithms/'  # Alex

# --- small loopy graph: pentagon ring + one inner chord ---
N = 5
EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)]   # ring + inner edge
A = np.zeros((N, N))
for i, j in EDGES:
    A[i, j] = A[j, i] = 1.0
NBR = [np.where(A[i])[0] for i in range(N)]
ANG = np.pi / 2 + 2 * np.pi * np.arange(N) / N
POS = np.c_[np.cos(ANG), np.sin(ANG)]                # regular pentagon vertices
POS[:, 0] *= 0.82                                    # squeeze horizontally a touch
B = np.array([0.6, -0.5, 0.25, -0.3, 0.5])

HETERO = True          # True: per-edge couplings; False: uniform J_ij = J0
J0 = 0.3
CONTINUOUS = False      # True: Gaussian (continuous) x instead of binary spins
C_COUPLE = 0.2          # coupling strength for the continuous Gaussian model
np.random.seed(0)


def make_J(hetero=HETERO, j0=J0, seed=1):
    """Couplings: uniform j0 on every edge, or per-edge U[0.3, 0.7] if hetero."""
    Jm = np.zeros((N, N))
    rng = np.random.default_rng(seed)
    for i, j in EDGES:
        w = rng.uniform(0.2, 0.4) if hetero else j0
        Jm[i, j] = Jm[j, i] = w
    return Jm


J = make_J()


def exact_marginals(J, B):
    """P(s_i=1) by enumeration (small n)."""
    st = np.array(list(itertools.product([-1, 1], repeat=N)))
    w = np.exp(0.5 * np.einsum('ki,ij,kj->k', st, J, st) + st @ B)
    w /= w.sum()
    return (w[:, None] * (st == 1)).sum(0)


def mean_field(J, B, n_it=40):
    """m <- tanh(B + J m); returns belief trajectory q_i(t)."""
    m = np.zeros(N)
    qs = [(1 + m) / 2]
    for _ in range(n_it):
        m = np.tanh(B + J @ m)
        qs.append((1 + m) / 2)
    return np.array(qs)


def loopy_bp(J, B, n_it=40, damp=0.2):
    """Parallel log-domain BP; returns (belief traj q_i(t), final cavity u)."""
    u = {(i, j): 0.0 for i in range(N) for j in NBR[i]}
    u = {**u, **{(j, i): 0.0 for i in range(N) for j in NBR[i]}}
    qs = []
    for _ in range(n_it + 1):
        q = np.array([1 / (1 + np.exp(-2 * (B[i] + sum(u[(k, i)] for k in NBR[i]))))
                      for i in range(N)])
        qs.append(q)
        new = dict(u)
        for i in range(N):
            for j in NBR[i]:
                fld = B[i] + sum(u[(k, i)] for k in NBR[i] if k != j)
                new[(i, j)] = np.arctanh(np.tanh(J[i, j]) * np.tanh(fld))
        u = {e: damp * u[e] + (1 - damp) * new[e] for e in u}
    return np.array(qs), u


def gibbs(J, B, T=450, W=150, burn=170, seed=0):
    """Sequential Gibbs. A burn-in equilibrates the chain before sweep 0, and the
    read-out window is kept full from sweep 0 (seeded with the burn-in tail), so
    the displayed belief avoids the random-init transient. Returns displayed
    samples S[n,T], windowed belief q_i(t), window W, total time-average."""
    rng = np.random.default_rng(seed)
    s = rng.choice([-1., 1.], N)
    S = np.zeros((N, burn + T))
    for t in range(burn + T):
        for i in range(N):
            p = 1 / (1 + np.exp(-2 * (B[i] + J[i] @ s)))
            s[i] = 1. if rng.random() < p else -1.
        S[:, t] = s
    up = (S > 0).astype(float)
    q = np.array([[up[i, burn + t - W + 1: burn + t + 1].mean() for t in range(T)]
                  for i in range(N)])              # full window from sweep 0
    return S[:, burn:], q, W, up[:, burn:].mean(1)


# ---------------- continuous (Gaussian) counterparts ----------------
def gauss_params(c=C_COUPLE):
    """Gaussian MRF precision P = I - c A and field h (reusing B)."""
    return np.eye(N) - c * A, B.copy()


def gauss_exact(P, h):
    S = np.linalg.inv(P)
    return S @ h, np.sqrt(np.diag(S))


def gauss_mf(P, h, n=40):
    """Gaussian mean field: exact posterior mean, but variance 1/P_ii (too small)."""
    d = np.diag(P); off = P - np.diag(d)
    m = np.zeros(N); traj = [m.copy()]
    for _ in range(n):
        m = (h - off @ m) / d
        traj.append(m.copy())
    return np.array(traj), 1 / np.sqrt(d)


def gauss_lbp(P, h, n=60):
    """Gaussian loopy BP; returns mean trajectory, final std, message means."""
    Lam = {(i, j): 0. for i in range(N) for j in NBR[i]}
    Lam.update({(j, i): 0. for i in range(N) for j in NBR[i]})
    Eta = dict(Lam)
    traj, straj, var = [], [], np.ones(N)
    for _ in range(n + 1):
        mean = np.zeros(N)
        for i in range(N):
            L = P[i, i] + sum(Lam[(k, i)] for k in NBR[i])
            e = h[i] + sum(Eta[(k, i)] for k in NBR[i])
            mean[i] = e / L; var[i] = 1 / L
        traj.append(mean.copy()); straj.append(np.sqrt(var))
        nL, nE = dict(Lam), dict(Eta)
        for i in range(N):
            for j in NBR[i]:
                Lc = P[i, i] + sum(Lam[(k, i)] for k in NBR[i] if k != j)
                ec = h[i] + sum(Eta[(k, i)] for k in NBR[i] if k != j)
                nL[(i, j)] = -P[i, j] ** 2 / Lc
                nE[(i, j)] = -P[i, j] * ec / Lc
        Lam, Eta = nL, nE
    msg = {e: (Eta[e] / Lam[e] if Lam[e] != 0 else 0.) for e in Lam}
    return np.array(traj), np.array(straj), msg


def gauss_gibbs(P, h, T=450, W=150, burn=170, seed=0):
    """Continuous Gibbs; returns samples X[n,T], windowed mean, W, total mean, std."""
    rng = np.random.default_rng(seed)
    d = np.diag(P); off = P - np.diag(d)
    x = np.zeros(N); X = np.zeros((N, burn + T))
    for t in range(burn + T):
        for i in range(N):
            x[i] = rng.normal((h[i] - off[i] @ x) / d[i], 1 / np.sqrt(d[i]))
        X[:, t] = x
    mw = np.array([[X[i, burn + t - W + 1: burn + t + 1].mean() for t in range(T)]
                   for i in range(N)])
    sw = np.array([[X[i, burn + t - W + 1: burn + t + 1].std() for t in range(T)]
                   for i in range(N)])
    Xd = X[:, burn:]
    return Xd, mw, sw, W, Xd.mean(1), Xd.std(1)


def draw_graph(ax, node_colors=None):
    """Draw the graph; node_colors (one per node) paints the circles."""
    for i, j in EDGES:
        ax.plot(*POS[[i, j]].T, '-', color='0.6', lw=0.4 + 2 * J[i, j], zorder=1)
    c = '0.85' if node_colors is None else node_colors
    ax.scatter(*POS.T, s=560, c=c, edgecolors='0.3', zorder=2)
    for i in range(N):
        ax.text(*POS[i], r'$x_%d$' % (i + 1), ha='center', va='center',
                color='w', fontsize=12, fontweight='bold', zorder=3)
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.5); ax.axis('off')


def draw_brace(ax, x0, x1, y, h, color='0.3', lw=1.3):
    """A curly brace spanning [x0, x1] at height y, tip offset by h (data units)."""
    res = 101
    beta = 8.0 / (x1 - x0)
    x = np.linspace(x0, x1, res)
    half = x[:res // 2 + 1]
    b = (1 / (1 + np.exp(-beta * (half - x0)))
         + 1 / (1 + np.exp(-beta * (half - 0.5 * (x0 + x1)))))
    b = np.concatenate([b, b[-2::-1]])
    b = -(b - b.min()) / (b.max() - b.min())
    ax.plot(x, y + h * b, color=color, lw=lw, clip_on=False, zorder=4)


def plot_cartoon(name='inference_cartoon'):
    if CONTINUOUS:
        return plot_cartoon_continuous(name)
    q_ex = exact_marginals(J, B)
    q_mf = mean_field(J, B)
    q_bp, u = loopy_bp(J, B)
    S, q_gs, W, q_tot = gibbs(J, B)
    cols = plt.cm.tab10(np.arange(N))

    fig = plt.figure(figsize=(9.5, 5.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=0.36, wspace=0.22,
                          top=0.9)
    titles = ['Mean field', 'Loopy belief propagation', 'Gibbs sampling']
    subs = ['values on nodes', 'messages on edges', 'samples over time']

    # --- top left: MF, nodes in their belief colours ---
    ax = fig.add_subplot(gs[0, 0])
    draw_graph(ax, node_colors=cols)
    ax.set_title(titles[0], pad=16); ax.text(0, -1.38, subs[0], ha='center',
                                             fontsize=11, color='0.4')

    # --- top middle: LBP, messages as directed-edge arrows ---
    ax = fig.add_subplot(gs[0, 1])
    draw_graph(ax, node_colors=cols)
    for i in range(N):
        for j in NBR[i]:
            d = POS[j] - POS[i]
            perp = np.array([-d[1], d[0]]); perp /= np.linalg.norm(perp)
            a = POS[i] + 0.28 * d + 0.11 * perp
            b = POS[j] - 0.28 * d + 0.11 * perp
            val = np.tanh(u[(i, j)])                      # message in [-1,1]
            val = 0
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>',
                         mutation_scale=9, lw=2.2,
                         color=plt.cm.coolwarm(0.5 + 0.5 * val), zorder=3))
    mid = (POS[0] + POS[1]) / 2                 # name one message, m_{1->2}
    outw = mid / np.linalg.norm(mid)
    ax.text(*(mid + 0.38 * outw), r'$m_{2\to1}$', ha='center', va='center',
            fontsize=11, color='0.2')
    ax.set_title(titles[1], pad=16); ax.text(0, -1.38, subs[1], ha='center',
                                             fontsize=11, color='0.4')

    # --- top right: GS, sample raster + window ---
    ax_r = fig.add_subplot(gs[0, 2])
    T = S.shape[1]
    for i in range(N):
        idx = np.where(S[i] > 0)[0]
        ax_r.vlines(idx, i - .4, i + .4, color=cols[i], lw=.35)
    w0 = int(0.62 * T)
    ax_r.axvspan(w0, w0 + W, color='0.75', alpha=.35, zorder=0)
    ax_r.set_xlim(0, T); ax_r.set_ylim(-1.3, N - .4); ax_r.invert_yaxis()
    # draw_brace(ax_r, w0, w0 + W, -1.35, 0.28, color='0.3', lw=1.3)
    ax_r.text(w0 + W / 2, -0.8, 'window $W$', ha='center', va='center',
              fontsize=11, color='0.3')
    ax_r.set_yticks(range(N))
    ax_r.set_yticklabels([f'$x_{{{i + 1}}}$' for i in range(N)])
    ax_r.set_xticks([]); ax_r.set_title(titles[2], pad=16)
    ax_r.text(0.5, -0.12, subs[2], transform=ax_r.transAxes, ha='center',
              fontsize=11, color='0.4')

    # --- bottom: belief trajectories q_i(t) vs exact ---
    for c, (q, lab, xl) in enumerate([
            (q_mf, 'iteration', 'iteration'),
            (q_bp, 'iteration', 'iteration'),
            (q_gs, 'sweep', 'sweep')]):
        ax = fig.add_subplot(gs[1, c])
        x = np.arange(q.shape[0 if c < 2 else 1])
        for i in range(N):
            yi = q[i] if c == 2 else q[:, i]
            ax.plot(x, yi, color=cols[i], lw=1.6)
            ax.axhline(q_ex[i], color=cols[i], ls='--', lw=.8, alpha=.7)
        ax.set_ylim(-.02, 1.02); ax.set_xlabel(xl)
        if c == 0:
            ax.set_ylabel(r'belief $q_i$')
    # exact-marginal legend handle
    fig.axes[3].plot([], [], 'k--', lw=.8, label='exact')
    fig.axes[3].text(0.08, 0.15, r'$q_i=f(\{q_j\}_{j\in\mathcal{N}(i)})$',
                     transform=fig.axes[3].transAxes, fontsize=16, color='0.35')
    fig.axes[3].legend(frameon=False, loc='upper right', fontsize=12)
    fig.axes[4].text(0.08, 0.15, r'$q_i\propto\prod_{k\in\mathcal{N}(i)} m_{k\to i}$',
                     transform=fig.axes[4].transAxes, fontsize=16, color='0.35')

    # --- GS: total time-average marker (star) at the end of each trace ---
    ax_gs_bel = fig.axes[5]
    xend = q_gs.shape[1]
    for i in range(N):
        ax_gs_bel.plot(xend, q_tot[i], marker='*', ms=15, color=cols[i],
                       mec='0.3', mew=.5, clip_on=False, zorder=5)
    ax_gs_bel.plot([], [], '*', color='0.5', mec='0.3', ms=12, label='total average')
    ax_gs_bel.set_xlim(0, xend * 1.05)
    ax_gs_bel.legend(frameon=False, loc='upper left', fontsize=12)

    # --- GS: window -> q arrow across axes ---
    idx_c = int(w0 + W / 2)
    con = ConnectionPatch(xyA=(w0 + W / 2, N - .4), coordsA=ax_r.transData,
                          xyB=(w0 + W / 2, q_gs[0, idx_c]), coordsB=ax_gs_bel.transData,
                          arrowstyle='-|>', mutation_scale=12, color='0.35', lw=1.4)
    fig.add_artist(con)
    ax_gs_bel.text(w0 + W / 2, 0.15, r'$q_i=\frac{\#\,\mathrm{spikes}}{W}$',
                   ha='center', fontsize=18, color='0.35')
    
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(DATA_FOLDER + f'{name}.{ext}', dpi=400, bbox_inches='tight')
    return fig


def plot_cartoon_continuous(name='inference_cartoon'):
    """Same layout for a Gaussian MRF: posterior means converge (MF, LBP) or are
    sampled (GS). Uncertainty is shown as +/- sigma bars (gray = exact), so mean
    field's over-confident (too-narrow) variance is visible."""
    P, h = gauss_params()
    mu_ex, s_ex = gauss_exact(P, h)
    m_mf, smf = gauss_mf(P, h)
    m_bp, s_bp, msg = gauss_lbp(P, h)
    X, mw, sw, W, m_tot, s_tot = gauss_gibbs(P, h, burn=1000, T=600, W=200)
    cols = plt.cm.tab10(np.arange(N)); T = X.shape[1]
    nmf, nbp = m_mf.shape[0], m_bp.shape[0]

    fig = plt.figure(figsize=(11.5, 8.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.2, 0.9, 0.9], hspace=0.42,
                          wspace=0.24, top=0.93)
    titles = ['Mean field', 'Loopy belief propagation', 'Gibbs sampling']
    subs = ['values on nodes', 'messages on edges', 'samples over time']

    ax = fig.add_subplot(gs[0, 0]); draw_graph(ax, node_colors=cols)
    ax.set_title(titles[0], pad=16); ax.text(0, -1.38, subs[0], ha='center',
                                             fontsize=11, color='0.4')
    ax = fig.add_subplot(gs[0, 1]); draw_graph(ax, node_colors=cols)
    for i in range(N):
        for j in NBR[i]:
            d = POS[j] - POS[i]; perp = np.array([-d[1], d[0]]); perp /= np.linalg.norm(perp)
            a = POS[i] + 0.22 * d + 0.07 * perp; b = POS[j] - 0.22 * d + 0.07 * perp
            val = np.tanh(msg[(i, j)])
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=9,
                         lw=2.2, color=plt.cm.coolwarm(0.5 + 0.5 * val), zorder=3))
    mid = (POS[0] + POS[1]) / 2; outw = mid / np.linalg.norm(mid)
    ax.text(*(mid + 0.28 * outw), r'$m_{2\to1}$', ha='center', va='center',
            fontsize=11, color='0.2')
    ax.set_title(titles[1], pad=16); ax.text(0, -1.38, subs[1], ha='center',
                                             fontsize=11, color='0.4')
    ax_r = fig.add_subplot(gs[0, 2])
    for i in range(N):
        z = 0.4 * (X[i] - X[i].mean()) / (2.5 * X[i].std() + 1e-9)
        ax_r.plot(np.arange(T), i + np.clip(z, -0.47, 0.47), color=cols[i], lw=0.5)
    w0 = int(0.62 * T)
    ax_r.axvspan(w0, w0 + W, color='0.75', alpha=.35, zorder=0)
    ax_r.set_xlim(0, T); ax_r.set_ylim(-1.3, N - .4); ax_r.invert_yaxis()
    draw_brace(ax_r, w0, w0 + W, -0.55, 0.28, color='0.3', lw=1.3)
    ax_r.text(w0 + W / 2, -1.02, 'window $W$', ha='center', va='center',
              fontsize=11, color='0.3')
    ax_r.set_yticks(range(N))
    ax_r.set_yticklabels([f'$x_{{{i + 1}}}$' for i in range(N)])
    ax_r.set_xticks([]); ax_r.set_title(titles[2], pad=16)
    ax_r.text(0.5, -0.12, subs[2], transform=ax_r.transAxes, ha='center',
              fontsize=11, color='0.4')

    xs = [np.arange(nmf), np.arange(nbp), np.arange(T)]
    means = [m_mf, m_bp, mw.T]                             # each (t, N)
    stds = [np.tile(smf, (nmf, 1)), s_bp, sw.T]            # each (t, N)
    endval = [m_mf[-1], m_bp[-1], m_tot]
    endstd = [smf, s_bp[-1], s_tot]
    xls = ['iteration', 'iteration', 'sweep']
    mlo = min(m.min() for m in means) - 0.3
    mhi = max(m.max() for m in means) + 0.3
    shi = max(s_ex.max(), max(s.max() for s in stds)) * 1.2
    mean_axes, std_axes = [], []
    for c in range(3):
        is_gs = c == 2
        axm = fig.add_subplot(gs[1, c])             # posterior MEAN
        axs = fig.add_subplot(gs[2, c])             # posterior STD
        mean_axes.append(axm); std_axes.append(axs)
        for i in range(N):
            axm.plot(xs[c], means[c][:, i], color=cols[i], lw=1.4)
            axm.axhline(mu_ex[i], color=cols[i], ls='--', lw=.7, alpha=.6)
            axs.plot(xs[c], stds[c][:, i], color=cols[i], lw=1.4)
            axs.axhline(s_ex[i], color=cols[i], ls='--', lw=.7, alpha=.6)
            if is_gs:
                axm.plot(xs[c][-1], endval[c][i], '*', ms=13, color=cols[i],
                         mec='0.3', mew=.5, clip_on=False, zorder=5)
                axs.plot(xs[c][-1], endstd[c][i], '*', ms=13, color=cols[i],
                         mec='0.3', mew=.5, clip_on=False, zorder=5)
        axm.set_ylim(mlo, mhi); axs.set_ylim(0.9, 1.2); axs.set_xlabel(xls[c])
        if c == 0:
            axm.set_ylabel(r'posterior mean $\mu_i$')
            axs.set_ylabel(r'posterior std $\sigma_i$')

    forms = [r'$\mu_i=f(\{\mu_j\})$', r'$(\mu_j,\sigma_j)\propto\prod_k m_{k\to j}$',
             r'$\mu_i=\langle x_i\rangle_W,\ \sigma_i=\mathrm{sd}(x_i)_W$']
    for c in range(3):
        mean_axes[c].text(0.04, 0.08, forms[c], transform=mean_axes[c].transAxes,
                          fontsize=10, color='0.35')
    std_axes[0].text(0.04, 0.92, 'MF too small\n(overconfident)',
                     transform=std_axes[0].transAxes, fontsize=9, color='0.5', va='top')
    std_axes[2].text(0.5, 0.92, 'dashed = exact', transform=std_axes[2].transAxes,
                     fontsize=9, color='0.5', ha='center')

    idx_c = int(w0 + W / 2)
    con = ConnectionPatch(xyA=(w0 + W / 2, N - .4), coordsA=ax_r.transData,
                          xyB=(w0 + W / 2, mw[0, idx_c]), coordsB=mean_axes[2].transData,
                          arrowstyle='-|>', mutation_scale=12, color='0.35', lw=1.4)
    fig.add_artist(con)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(DATA_FOLDER + f'{name}.{ext}', dpi=400, bbox_inches='tight')
    return fig


if __name__ == '__main__':
    plot_cartoon()
    plt.show()
