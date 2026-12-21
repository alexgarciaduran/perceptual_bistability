# -*- coding: utf-8 -*-
"""
Created on Sun Dec 14 2026

@author: alexg

Spiking Gibbs sampler on the Necker cube and its comparison with mean field,
belief propagation and the exact posterior.

The cube graph is bipartite (classes {0,3,5,6} and {1,2,4,7}), so two-colour
block-Gibbs is exact: update one colour in parallel, then the other. Each
"sampling" neuron emits a spike with probability sigma(2 h_i) given the CURRENT
spikes of its neighbours (vs mean field, where neurons exchange rates m_i). A
read-out neuron low-pass filters the spike train with time constant tau (= the
Gibbs averaging window) to estimate the marginal P(s_i=1).
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import analyze_transitions as at
import posterior_computation_comparison as pcc

mpl.rcParams['font.size'] = 15
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['xtick.labelsize'] = 13
plt.rcParams['ytick.labelsize'] = 13
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

DATA_FOLDER = 'C:/Users/alexg/Onedrive/Escritorio/phd/folder_save/comparison_algorithms/'  # Alex
THEME = '#a21d66'

THETA = (at.THETA != 0).astype(float)
N = THETA.shape[0]


def two_colouring(theta):
    """BFS 2-colouring of a bipartite graph; returns the two index arrays."""
    n = theta.shape[0]
    color = -np.ones(n, int); color[0] = 0; frontier = [0]
    while frontier:
        nxt = []
        for u in frontier:
            for v in np.where(theta[u])[0]:
                if color[v] == -1:
                    color[v] = 1 - color[u]; nxt.append(v)
        frontier = nxt
    return np.where(color == 0)[0], np.where(color == 1)[0]


C0, C1 = two_colouring(THETA)


def spiking_gibbs(j, b, n_sweeps=20000, burn=2000, tau=200., seed=0):
    """Two-colour spiking Gibbs; returns (time-avg marginal, read-out trace).

    j: scalar coupling (J = j*THETA). b: field vector. Spikes s in {-1,+1} drawn
    as s_i = +1 w.p. sigma(2 h_i), h_i = b_i + j*sum_neighbours s. The read-out r
    is a leaky integral of the 0/1 spikes with time constant tau (sweeps)."""
    rng = np.random.default_rng(seed)
    J = j * THETA
    s = rng.choice([-1., 1.], N)
    r = np.full(N, 0.5)                       # leaky read-out (P(s=1) estimate)
    counts = np.zeros(N); trace = np.zeros((n_sweeps, N))
    for t in range(n_sweeps):
        for cls in (C0, C1):                  # exact block update (bipartite)
            h = b[cls] + (J[cls] @ s)
            p = 1. / (1. + np.exp(-2. * h))
            s[cls] = np.where(rng.random(cls.size) < p, 1., -1.)
        r += ((s > 0).astype(float) - r) / tau
        trace[t] = r
        if t >= burn:
            counts += (s > 0)
    return counts / (n_sweeps - burn), trace


def compare_vs_J(js=None, b_val=0.2, name='spiking_gibbs_compare'):
    """Node marginal vs J for exact, MF, BP, spiking Gibbs; plus the MF gap."""
    if js is None:
        js = np.linspace(0., 1.2, 25)
    b = np.full(N, b_val)
    exact, mf, bp, gib = [], [], [], []
    for j in js:
        J = j * THETA
        exact.append(pcc.exact_marginals(J, b)[0])
        mf.append(pcc.mean_field(J, b)[0])
        bp.append(pcc.loopy_bp(J, b, alpha=1.0)[0])
        gib.append(spiking_gibbs(j, b)[0][0])
    exact, mf, bp, gib = map(np.array, (exact, mf, bp, gib))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.7))
    ax[0].plot(js, exact, 'k-', lw=3, label='exact posterior', zorder=1)
    ax[0].plot(js, mf, '--', color=THEME, lw=2, label='mean field')
    ax[0].plot(js, bp, '-.', color='C0', lw=2, label='belief propagation')
    ax[0].plot(js, gib, 'o', color='0.3', ms=5, label='spiking Gibbs')
    ax[0].set_xlabel('coupling $J$'); ax[0].set_ylabel('marginal $q=P(s_0{=}1)$')
    ax[0].set_title('posterior marginal (stimulus $B=%.1f$)' % b_val)
    ax[0].legend(frameon=False)

    ax[1].axhline(0, color='gray', lw=0.6, ls=':')
    ax[1].plot(js, mf - exact, '--', color=THEME, lw=2, label='mean field $-$ exact')
    ax[1].plot(js, bp - exact, '-.', color='C0', lw=2, label='BP $-$ exact')
    ax[1].plot(js, gib - exact, 'o', color='0.3', ms=5, label='spiking Gibbs $-$ exact')
    ax[1].axvline(1 / 3, color='gray', lw=0.8, ls='--')
    ax[1].text(1 / 3 + 0.02, ax[1].get_ylim()[1] * 0.8, 'MF onset $1/3$', fontsize=11)
    ax[1].set_xlabel('coupling $J$'); ax[1].set_ylabel('marginal error')
    ax[1].set_title('overconfidence grows with coupling')
    ax[1].legend(frameon=False)

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(DATA_FOLDER + '%s.%s' % (name, ext), dpi=400, bbox_inches='tight')
    return fig


def plot_readout(j=0.6, b_val=0.2, taus=(50., 500.), name='spiking_gibbs_readout'):
    """Spike raster + leaky read-out traces converging to the exact marginal."""
    b = np.full(N, b_val)
    q_exact = pcc.exact_marginals(j * THETA, b)[0]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    colors = plt.cm.viridis(np.linspace(0.2, 0.7, len(taus)))
    for tau, c in zip(taus, colors):
        _, trace = spiking_gibbs(j, b, n_sweeps=4000, burn=0, tau=tau)
        ax[0].plot(trace[:, 0], color=c, lw=1.4, label=r'$\tau=%d$ sweeps' % tau)
    ax[0].axhline(q_exact, color='k', lw=2, ls='--', label='exact marginal')
    ax[0].set_xlabel('sweep'); ax[0].set_ylabel('read-out $r_0$')
    ax[0].set_title(r'leaky read-out tracks $P(s_0{=}1)$ (J=%.1f)' % j)
    ax[0].legend(frameon=False)

    tgrid = np.array([20, 50, 100, 200, 500, 1000, 2000.])
    fluct = []
    for tau in tgrid:
        _, trace = spiking_gibbs(j, b, n_sweeps=12000, burn=0, tau=tau, seed=0)
        fluct.append(trace[4000:, 0].std())      # steady-state read-out jitter
    fluct = np.array(fluct)
    ax[1].loglog(tgrid, fluct, 'o', color=THEME, ms=8, label='read-out jitter')
    ax[1].loglog(tgrid, fluct[0] * np.sqrt(tgrid[0] / tgrid), '-', color='0.6',
                 lw=2, label=r'$\propto 1/\sqrt{\tau}$')
    ax[1].set_xlabel(r'read-out $\tau$ (sweeps)')
    ax[1].set_ylabel('read-out fluctuation (std)')
    ax[1].set_title('longer window $\\tau$, lower variance')
    ax[1].legend(frameon=False)

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(DATA_FOLDER + '%s.%s' % (name, ext), dpi=400, bbox_inches='tight')
    return fig


if __name__ == '__main__':
    compare_vs_J()
    plot_readout()
    plt.show()
