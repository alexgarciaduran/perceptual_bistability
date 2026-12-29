# -*- coding: utf-8 -*-
"""
Created on Tue Nov 25 2025

@author: alexg
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import itertools
import os
import gibbs_necker as gn
from scipy.optimize import fsolve, minimize
from joblib import Parallel, delayed
from numba import njit
from tqdm import tqdm

mpl.rcParams['font.size'] = 16
plt.rcParams['legend.title_fontsize'] = 14
plt.rcParams['legend.fontsize'] = 14
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14
plt.rcParams["axes.grid"] = False


# ---GLOBAL VARIABLES
THETA = gn.THETA * 1.
DATA_FOLDER = 'C:/Users/alexg/Onedrive/Escritorio/phd/folder_save/transition_analysis/simulations/'
SV_FOLDER = 'C:/Users/alexg/Onedrive/Escritorio/phd/folder_save/transition_analysis/'


def face_eigvects(theta):
    """
    Orthonormal eigenvectors of the connectivity split by eigenvalue.

    Returns the uniform mode (lambda=3) and the three face/domain modes
    (lambda=1). The lambda=1 vectors are the +-1 face splits, found by
    brute force so they are interpretable regardless of node labelling.

    Parameters
    ----------
    theta : array (n, n)
        Connectivity (cube adjacency).

    Returns
    -------
    v_uni : array (n,)
        Uniform mode, normalised.
    v_face : array (3, n)
        Face modes, orthonormal.
    """
    n = theta.shape[0]
    v_uni = np.ones(n) / np.sqrt(n)
    faces = []
    for ups in itertools.combinations(range(n), n // 2):
        s = -np.ones(n)
        s[list(ups)] = 1
        if np.allclose(theta @ s, 1 * s):          # eigenvector with eigenvalue 1
            faces.append(s)
    faces = np.array(faces)
    faces = faces * faces[:, 0][:, None]           # canonical sign (v and -v merge)
    v_face = np.unique(faces, axis=0) / np.sqrt(n)  # 3 distinct face axes
    return v_uni, v_face


def frustration(m, theta):
    """
    Mean number of anti-aligned (frustrated) edges.

    F = sum_<ij> (1 - m_i m_j) / 2, with m the mean spin in [-1, 1].
    Equals 0 when aligned, n_edges/2 at the undecided centre, and the
    domain-wall length for a sharp single domain.
    """
    n_edges = theta.sum() / 2
    return n_edges / 2 - 0.25 * np.einsum('...i,ij,...j->...', m, theta, m)


def projections(m, v_face):
    """Projection of state(s) m onto the three face modes, and its norm."""
    proj = m @ v_face.T                 # (..., 3)
    return proj, np.linalg.norm(proj, axis=-1)


def moving_average(x, w):
    """O(n) centred moving average via cumulative sum."""
    c = np.cumsum(np.insert(x.astype(np.float64), 0, 0))
    ma = (c[w:] - c[:-w]) / w
    pad = (len(x) - len(ma)) // 2
    return np.concatenate([np.full(pad, ma[0]), ma,
                           np.full(len(x) - len(ma) - pad, ma[-1])])


def switch_windows(m_states, mean_spin, steps_back, steps_front, w_smooth):
    """
    Locate up-switches and cut aligned windows of the spin trajectory.

    Parameters
    ----------
    m_states : array (T, n)
        Spin trajectory in [-1, 1].
    mean_spin : array (T,)
        Population mean spin.
    steps_back, steps_front : int
        Window half-widths (in samples).
    w_smooth : int
        Smoothing window for switch detection.

    Returns
    -------
    windows : array (n_sw, steps_back + steps_front, n)
        Spin trajectories aligned to each up-switch.
    """
    p = moving_average(np.clip((mean_spin + 1) / 2, 0, 1), w_smooth)
    p[p > 0.5] = 1
    p[p < 0.5] = 0
    _, starts, vals = gn.rle(p)
    idx = starts[vals == 1]
    idx = idx[(idx > steps_back) & (idx < len(p) - steps_front)]
    windows = np.array([m_states[i - steps_back:i + steps_front] * 1.
                        for i in idx])
    return windows


def neighbor_list(theta):
    """Adjacency as an (n, deg) array of neighbour indices."""
    return np.array([np.where(theta[i])[0] for i in range(theta.shape[0])])


@njit(cache=True)
def gibbs_chain(j, b, n_iter, neigh, seed):
    """
    Single-site Gibbs sampler on the cube, returned as a +-1 chain.

    Flip of node i has energy change dK = -2 x_i (J h_i + b), with h_i the
    sum of neighbour spins, accepted with probability sigmoid(dK).
    """
    np.random.seed(seed)
    n = neigh.shape[0]
    x = np.where(np.random.rand(n) > 0.5, 1, -1).astype(np.int8)
    out = np.empty((n_iter, n), dtype=np.int8)
    for t in range(n_iter):
        i = np.random.randint(n)
        h = 0
        for k in range(neigh.shape[1]):
            h += x[neigh[i, k]]
        dk = -2 * x[i] * (j * h + b)
        if np.random.rand() < 1 / (1 + np.exp(-dk)):
            x[i] = -x[i]
        out[t] = x
    return out


def subsample(w, n_max):
    """Keep at most n_max random windows."""
    if len(w) > n_max:
        w = w[np.random.choice(len(w), n_max, replace=False)]
    return w


def gibbs_switches(j, b=0, n_iter=20000000, n_chains=8, max_switches=400,
                   steps_back=400, steps_front=400, w_smooth=400, theta=THETA):
    """Collect spin windows around spontaneous up-switches of the Gibbs chain."""
    neigh = neighbor_list(theta)
    cap = max_switches // n_chains + 1
    out = []
    for seed in range(n_chains):
        states = gibbs_chain(float(j), float(b), int(n_iter), neigh, seed)
        mean_spin = states.sum(axis=1) / theta.shape[0]      # int8-safe mean
        w = switch_windows(states, mean_spin, steps_back, steps_front, w_smooth)
        out.append(subsample(w, cap))
    out = [w for w in out if len(w)]
    return np.concatenate(out, axis=0) if out else np.empty((0, steps_back + steps_front, theta.shape[0]))


@njit(cache=True)
def mf_chain(j, b, theta, noise, tau, n_steps, dt, seed):
    """JIT'd Euler-Maruyama integration of the mean-field SDE (beliefs q)."""
    np.random.seed(seed)
    n = theta.shape[0]
    x = np.random.rand(n)
    out = np.empty((n_steps, n), dtype=np.float32)       # float32 to bound memory
    c = noise * np.sqrt(dt / tau)
    for t in range(n_steps):
        field = theta @ (2 * x - 1)
        for i in range(n):
            drift = (1.0 / (1.0 + np.exp(-(2 * j * field[i] + 2 * b))) - x[i]) / tau
            x[i] = x[i] + dt * drift + c * np.random.randn()
        out[t] = x
    return out


def mf_switches(j, b=0, noise=0.2, tau=0.1, dt=1e-2, t_end=200000, n_chains=10,
                max_switches=400, steps_back=250, steps_front=250,
                w_smooth=1000, theta=THETA):
    """Collect mean-spin windows around spontaneous up-switches of the MF SDE."""
    n_steps = int(t_end / dt)
    cap = max_switches // n_chains + 1
    def one_chain(seed):
        q = mf_chain(float(j), float(b), theta, float(noise), float(tau),
                     n_steps, float(dt), seed)
        m = 2 * np.clip(q, 0, 1) - 1
        return subsample(switch_windows(m, np.mean(m, axis=1),
                                        steps_back, steps_front, w_smooth), cap)
    out = Parallel(n_jobs=3)(delayed(one_chain)(s) for s in range(n_chains))
    out = [w for w in out if len(w)]
    return np.concatenate(out, axis=0) if out else np.empty((0, steps_back + steps_front, theta.shape[0]))


def cached(name, fn, recompute=False):
    """Load a saved simulation from DATA_FOLDER, or compute it and save."""
    os.makedirs(DATA_FOLDER, exist_ok=True)
    path = DATA_FOLDER + name + '.npy'
    if os.path.exists(path) and not recompute:
        return np.load(path)
    arr = fn()
    np.save(path, arr)
    return arr


def cached_gibbs(j, recompute=False, theta=THETA, **kw):
    """Gibbs switch windows at coupling j, saved to / loaded from DATA_FOLDER."""
    return cached('sw_gibbs_j{}'.format(j),
                  lambda: gibbs_switches(j, theta=theta, **kw), recompute)


def cached_mf(j, noise=0.4, tau=0.05, recompute=False, theta=THETA, **kw):
    """MF-SDE switch windows at (j, noise, tau), saved to / loaded from DATA_FOLDER."""
    return cached('sw_mf_j{}_n{}_tau{}'.format(j, noise, tau),
                  lambda: mf_switches(j, noise=noise, tau=tau, theta=theta, **kw), recompute)


def mf_flow(q, j, b, theta):
    """Deterministic mean-field velocity."""
    return gn.sigmoid(2 * j * (theta @ (2 * q - 1)) + 2 * b) - q


def mf_jacobian(q, j, b, theta):
    """Jacobian of the mean-field flow at q."""
    s = gn.sigmoid(2 * j * (theta @ (2 * q - 1)) + 2 * b)
    return 4 * j * (s * (1 - s))[:, None] * theta - np.eye(theta.shape[0])


def mf_saddle(j, b=0, theta=THETA, n_seeds=400):
    """
    Lowest-frustration index-1 saddle (transition state) of the MF flow.

    For J<1 this is the symmetric point q=0.5; for J>1 it is an off-diagonal
    face-domain saddle. Found by a random search, keeping the index-1 saddle
    with smallest frustration (the barrier the switch actually crosses).
    """
    n = theta.shape[0]
    best, best_f = np.full(n, 0.5), np.inf
    for _ in range(n_seeds):
        q, _, ok, _ = fsolve(mf_flow, np.random.rand(n), args=(j, b, theta),
                             full_output=True)
        if ok == 1 and np.max(np.abs(mf_flow(q, j, b, theta))) < 1e-8:
            if (np.linalg.eigvals(mf_jacobian(q, j, b, theta)).real > 0).sum() == 1:
                f = frustration(2 * q - 1, theta)
                if f < best_f:
                    best, best_f = q, f
    return best


def mf_map(j, b=0, theta=THETA, steps=400000, tol_stop=1e-30, numiters=200,
           dt=5e-3, noise=0.1):
    """
    Minimum-action path (Freidlin-Wentzell), as mean spin (numiters, n).

    Uses the action optimiser (mean_field_necker.minimum_action_path); with
    enough gradient-descent steps it converges off the diagonal for J>1. This
    is the correct object where the flow is non-gradient (off-diagonal), unlike
    the MEP (mf_mep), which equals the MAP only on the gradient subspace.
    """
    import mean_field_necker as mf
    _, x, _, _, _ = mf.minimum_action_path(j, b, noise=noise, theta=theta.astype(int),
                                           numiters=numiters, dt=dt, steps=steps,
                                           tol_stop=tol_stop)
    return 2 * x.detach().numpy() - 1


def mf_map_seeded(j, b=0, theta=THETA, eps=0.3, numiters=200, steps=200000,
                  step_size=1e-5, dt=5e-3):
    """
    Action MAP with a lambda=1 (face) seed and no early stop, as q-path.

    The straight diagonal guess sits in the symmetric subspace, which the
    action descent escapes only slowly for J just above 1. Seeding the
    midpoints with a face perturbation (zero at the endpoints) and disabling
    tol_stop lets it converge to the true off-diagonal MAP.
    """
    import mean_field_necker as mf
    import torch
    n = theta.shape[0]
    _, v_face = face_eigvects(theta)
    x1, x2, _ = mf.get_unst_and_stab_fp(j, b)
    k = np.arange(numiters)
    slope = (x2 - x1) / numiters
    x0 = (x1 - x2) + np.outer(k, np.repeat(slope, n))
    bump = np.sin(np.pi * k / (numiters - 1))
    x0 = x0 + eps * np.outer(bump, v_face[0] * np.sqrt(n))
    x0[0], x0[-1] = np.repeat(x1, n), np.repeat(x2, n)
    x0 = torch.tensor(x0, dtype=torch.float)
    th = torch.tensor(theta * 1., dtype=torch.float)
    _, x, _, _ = mf.get_path_between(x0.clone(), j, b, 0.1, th, steps=steps,
                                     step_size=step_size, dt=dt, tol_stop=-1.)
    return x.detach().numpy()


def plot_map_detail(j_list=(0.6, 1.2, 2.0), b=0, theta=THETA):
    """Per-node action-MAP trajectories and its projection onto all 8 eigenvectors."""
    os.makedirs(SV_FOLDER, exist_ok=True)
    evals, evecs = np.linalg.eigh(theta * 1.0)
    srt = np.argsort(-evals)
    evals, evecs = evals[srt], evecs[:, srt]
    fig, ax = plt.subplots(len(j_list), 2, figsize=(11, 4.0 * len(j_list)))
    ax = np.atleast_2d(ax)
    for a in ax.flatten():
        a.spines['right'].set_visible(False)
        a.spines['top'].set_visible(False)
    for r, j in enumerate(j_list):
        m = mf_map(j, b=b, theta=theta)                   # action MAP, mean spin
        q = (m + 1) / 2
        t = np.arange(len(m))
        proj = m @ evecs                                  # (numiters, 8)
        for i in range(theta.shape[0]):
            ax[r, 0].plot(t, q[:, i], lw=1.2)
        ax[r, 0].set_title('MAP node trajectories, J = {}'.format(j))
        ax[r, 0].set_xlabel('Path index')
        ax[r, 0].set_ylabel(r'$q_i$')
        for k in range(evecs.shape[1]):
            ax[r, 1].plot(t, proj[:, k], lw=1.8,
                          label=str(int(round(evals[k]))))
        ax[r, 1].set_title(r'MAP projection onto eigenvectors, J = {}'.format(j))
        ax[r, 1].set_xlabel('Path index')
        ax[r, 1].set_ylabel('projection')
        ax[r, 1].legend(title='Eigenvalue', ncol=2, frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_map_detail.png', dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_map_detail.pdf', dpi=400, bbox_inches='tight')
    return fig


def mf_mep(j, b=0, theta=THETA, dt=5e-3, nsteps=12000, delta=1e-2, uniform=False,
           mode_dir=None):
    """
    Minimum-energy path, as mean spin (2*nsteps+1, n).

    Descends the deterministic flow from a seed point along a chosen direction
    into each well:
      mode_dir given -- descend from the symmetric point q=0.5 along that
                        eigenvector of theta (e.g. a lambda=1 face mode). This is
                        the "escape along mode_dir": the two branches roll into
                        the two attractors on either side of that direction.
      uniform=True   -- same but along the lambda=3 (uniform) mode (all-0->all-1).
      else           -- lowest-F index-1 saddle (face-domain <-> well at high J).
    """
    if mode_dir is not None:
        q = np.full(theta.shape[0], 0.5)
        u = np.asarray(mode_dir, dtype=float)
    elif uniform:
        q = np.full(theta.shape[0], 0.5)
        w, v = np.linalg.eigh(theta * 1.0)
        u = v[:, np.argmax(w)]                           # lambda=3 uniform mode
    else:
        q = mf_saddle(j, b, theta)
        w, v = np.linalg.eig(mf_jacobian(q, j, b, theta))
        u = v[:, np.argmax(w.real)].real
    u = u / np.linalg.norm(u)
    halves = []
    for sgn in (1, -1):
        p = q + sgn * delta * u
        traj = [p.copy()]
        for _ in range(nsteps):
            p = p + dt * mf_flow(p, j, b, theta)
            traj.append(p.copy())
        halves.append(np.array(traj))
    full = np.vstack([halves[0][::-1], halves[1]])
    return 2 * full - 1


def count_fixed_points(j, b=0, theta=THETA, n_seeds=2000, atol=1e-2):
    """Distinct fixed points of the mean-field flow, counted by stability."""
    n = theta.shape[0]
    fps, idxs = [], []
    for _ in range(n_seeds):
        q, _, ok, _ = fsolve(mf_flow, np.random.rand(n), args=(j, b, theta),
                             full_output=True)
        if ok == 1 and np.max(np.abs(mf_flow(q, j, b, theta))) < 1e-8:
            if not any(np.allclose(q, f, atol=atol) for f in fps):
                fps.append(q)
                idxs.append(int((np.linalg.eigvals(
                    mf_jacobian(q, j, b, theta)).real > 0).sum()))
    idxs = np.array(idxs)
    return len(fps), int((idxs == 0).sum()), int((idxs == 1).sum())


def plot_n_fixed_points(j_list=np.arange(0., 2.01, 0.05), b=0, theta=THETA,
                        n_seeds=1000):
    """Number of mean-field fixed points as a function of coupling J."""
    os.makedirs(SV_FOLDER, exist_ok=True)
    total, stable, saddle = np.array([count_fixed_points(j, b, theta, n_seeds)
                                      for j in j_list]).T
    fig, ax = plt.subplots(1, figsize=(6, 4.5))
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.plot(j_list, total, color='k', marker='o', ms=3, label='all')
    ax.plot(j_list, stable, color='seagreen', marker='o', ms=3, label='stable')
    ax.plot(j_list, saddle, color='firebrick', marker='o', ms=3, label='index-1 saddles')
    ax.axvline(1 / 3, ls=':', color='gray', alpha=0.7)
    ax.axvline(1, ls='--', color='gray', alpha=0.7)
    ax.set_xlabel('Coupling J')
    ax.set_ylabel('Number of fixed points')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_nfp_vs_j.png', dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_nfp_vs_j.pdf', dpi=400, bbox_inches='tight')
    return j_list, total, stable, saddle


def crossing_metric(windows, theta, v_face, metric='F'):
    """Value of F or ||nu|| at the mu=0 crossing of each window."""
    vals = []
    for w in windows:
        mu = np.mean(w, axis=1)
        k = np.argmin(np.abs(mu))                     # mu=0 crossing
        m = w[k]
        vals.append(frustration(m, theta) if metric == 'F'
                    else projections(m, v_face)[1])
    return np.array(vals)


def bin_metric(windows, theta, v_face, metric='F', edges=np.linspace(-1, 1, 21)):
    """Mean metric as a function of binned magnetization mu."""
    mu = np.concatenate([np.mean(w, axis=1) for w in windows])
    m = np.concatenate(list(windows))
    val = frustration(m, theta) if metric == 'F' else projections(m, v_face)[1]
    centers = (edges[:-1] + edges[1:]) / 2
    which = np.digitize(mu, edges) - 1
    mean = np.array([np.nanmean(val[which == i]) if np.any(which == i) else np.nan
                     for i in range(len(centers))])
    return centers, mean


def smooth_time(windows, k=51):
    """Moving average along time (axis 1) of a window stack, per node."""
    if k is None or k <= 1 or not len(windows):
        return windows
    ker = np.ones(k) / k
    out = np.empty_like(windows)
    for i in range(windows.shape[0]):
        for c in range(windows.shape[2]):
            out[i, :, c] = np.convolve(windows[i, :, c], ker, mode='same')
    return out


def bin_mean(mu, val, edges):
    """Mean of val in bins of mu (nan where empty)."""
    centers = (edges[:-1] + edges[1:]) / 2
    which = np.digitize(mu, edges) - 1
    mean = np.array([np.nanmean(val[which == i]) if np.any(which == i) else np.nan
                     for i in range(len(centers))])
    return centers, mean


def plot_norm_panels(j_list=(0.6, 1.3), b=0, theta=THETA, smooth_mf=51,
                     n_scatter=30000):
    """
    Per J, three panels: Gibbs and MF ||nu|| vs mu (cloud + binned mean),
    then the two averages compared with the MAP. MF windows are temporally
    smoothed so the mean ||nu|| is not inflated by per-node noise.
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    _, v_face = face_eigvects(theta)
    edges = np.linspace(-1, 1, 25)
    nrow = len(j_list)
    fig, ax = plt.subplots(nrow, 3, figsize=(15, 4.5 * nrow))
    ax = np.atleast_2d(ax)
    for a in ax.flatten():
        a.spines['right'].set_visible(False)
        a.spines['top'].set_visible(False)

    for r, j in enumerate(j_list):
        gw = cached('gibbs_j{}'.format(j), lambda: gibbs_switches(j, b=b, theta=theta))
        mw = cached('mf_j{}'.format(j), lambda: mf_switches(j, b=b, theta=theta))
        mp = cached('map_j{}'.format(j), lambda: mf_map(j, b=b, theta=theta))
        mw = smooth_time(mw, smooth_mf)

        means = {}
        for col, (w, key, color) in enumerate([(gw, 'Gibbs', 'k'),
                                               (mw, 'MF', 'firebrick')]):
            m = np.concatenate(list(w))
            mu = np.mean(m, axis=1)
            nu = projections(m, v_face)[1]
            sel = np.random.choice(len(mu), min(n_scatter, len(mu)), replace=False)
            ax[r, col].scatter(mu[sel], nu[sel], s=2, alpha=0.05, color=color)
            c, mean = bin_mean(mu, nu, edges)
            ok = ~np.isnan(mean)                       # Gibbs mu is discrete
            ax[r, col].plot(c[ok], mean[ok], color=color, lw=2.5, marker='o', ms=4)
            means[key] = (c[ok], mean[ok])
            ax[r, col].set_title('{}, J = {}'.format(key, j))
            ax[r, col].set_xlabel(r'Magnetization $\mu$')
            ax[r, col].set_ylabel(r'$\|\nu\|$')

        ax[r, 2].plot(*means['Gibbs'], color='k', lw=2.5, label='Gibbs')
        ax[r, 2].plot(*means['MF'], color='firebrick', lw=2.5, label='MF')
        ax[r, 2].plot(np.mean(mp, axis=1), projections(mp, v_face)[1],
                      color='royalblue', lw=2.5, label='MF MAP')
        ax[r, 2].set_title('Averages, J = {}'.format(j))
        ax[r, 2].set_xlabel(r'Magnetization $\mu$')
        ax[r, 2].set_ylabel(r'mean $\|\nu\|$')
        ax[r, 2].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_norm_panels.png', dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_norm_panels.pdf', dpi=400, bbox_inches='tight')
    return fig


def plot_nu_and_directions(j_list=(0.6, 1.2), theta=THETA, smooth_mf=21):
    """
    ||nu|| vs mu (MF + Gibbs), and the three lambda=1 projections aligned to
    each switch's leading face. MF comes from the saved noise=0.3 sims.
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    _, v_face = face_eigvects(theta)
    edges = np.linspace(-1, 1, 25)
    fig, ax = plt.subplots(len(j_list), 2, figsize=(11, 4.5 * len(j_list)))
    ax = np.atleast_2d(ax)
    for a in ax.flatten():
        a.spines['right'].set_visible(False)
        a.spines['top'].set_visible(False)
    dcol = ['darkorange', 'seagreen', 'purple']

    for r, j in enumerate(j_list):
        mw = smooth_time(np.load(DATA_FOLDER + 'mf_j{}_n0.3_tau0.05.npy'.format(j)), smooth_mf)
        gw = cached('gibbs_j{}'.format(j), lambda: gibbs_switches(j, theta=theta))

        # --- left: ||nu|| vs mu, MF and Gibbs
        for w, key, color in [(mw, 'MF', 'firebrick'), (gw, 'Gibbs', 'k')]:
            m = np.concatenate(list(w))
            c, mean = bin_mean(np.mean(m, axis=1), projections(m, v_face)[1], edges)
            ok = ~np.isnan(mean)
            ax[r, 0].plot(c[ok], mean[ok], color=color, marker='o', ms=3, label=key)
        ax[r, 0].set_title(r'$\|\nu\|$ vs $\mu$, J = {}'.format(j))
        ax[r, 0].set_xlabel(r'$\mu$')
        ax[r, 0].set_ylabel(r'$\|\nu\|$')
        ax[r, 0].legend(frameon=False)

        # --- right: three lambda=1 projections, aligned to the leading face
        for w, ls in [(mw, '-'), (gw, '--')]:
            mus, prs = [], []
            for win in w:
                mu = np.mean(win, axis=1)
                p = win @ v_face.T                       # (T, 3)
                k = np.argmin(np.abs(mu))                # mu=0 crossing
                order = np.argsort(-np.abs(p[k]))        # leading face first
                prs.append(p[:, order] * np.sign(p[k, order[0]]))
                mus.append(mu)
            mus, prs = np.concatenate(mus), np.concatenate(prs)
            for d in range(3):
                c, mean = bin_mean(mus, prs[:, d], edges)
                ok = ~np.isnan(mean)
                ax[r, 1].plot(c[ok], mean[ok], ls, color=dcol[d], lw=2,
                              label=(None if ls == '--' else 'dir {}'.format(d + 1)))
        ax[r, 1].set_title(r'aligned $\lambda=1$ projections (-- Gibbs), J = {}'.format(j))
        ax[r, 1].set_xlabel(r'$\mu$')
        ax[r, 1].set_ylabel('projection')
        ax[r, 1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_nu_directions.png', dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_nu_directions.pdf', dpi=400, bbox_inches='tight')
    return fig


def corrected_map(j, b=0, theta=THETA, numiters=500, steps=300000, dt=5e-3,
                  step_size=1e-4, noise=0.1, seed=0, seed_dir=None, seed_eps=0.3):
    """
    Minimum-action path with the CORRECTED FW residual xdot - (sigmoid - q),
    i.e. including the -q decay term the original lagrangian omits. Path runs
    from the all-0 well to the all-1 well. Returns mean spin (numiters, n).

    seed_dir: optional 8-vector (an eigenvector) to seed the midpoints with a
    sin-bump of amplitude seed_eps, to test whether the path leaves that mode.
    """
    import torch
    np.random.seed(seed); torch.manual_seed(seed)
    n = theta.shape[0]
    th = torch.tensor(theta * 1., dtype=torch.float)
    k = np.arange(numiters)
    x0 = np.outer(k / (numiters - 1), np.ones(n)) + np.random.randn(numiters, n) * 0.05
    if seed_dir is not None:
        bump = np.sin(np.pi * k / (numiters - 1))
        x0 = x0 + seed_eps * np.outer(bump, seed_dir)
    x0[0], x0[-1] = np.zeros(n), np.ones(n)
    x = torch.tensor(x0, dtype=torch.float)
    for i in tqdm(range(steps)):
        x.requires_grad_(True)
        xdot = (x[1:] - x[:-1]) / dt
        xdot = torch.cat([xdot, xdot[-1:]], 0)
        fx = (1 / (1 + torch.exp(-2 * j * (2 * torch.matmul(th, x.T) - 3) - 2 * b))).T
        flow = fx - x
        S = torch.linalg.norm(xdot - flow) / (2 * noise ** 2)
        g = torch.autograd.grad(S, x)[0]
        g[[0, -1]] *= 0
        x = (x - g * step_size).detach()
        if i % 10000 == 0:
            tqdm.write(f" Action {S.detach().float(): .1f}")
    return 2 * x.numpy() - 1


def action_density(m, j, b=0, theta=THETA, dt=5e-3):
    """Per-point action density |qdot - (sigmoid - q)|^2 (corrected MF drift)."""
    q = (m + 1) / 2
    qdot = np.vstack([np.diff(q, axis=0) / dt, (q[-1] - q[-2])[None] / dt])
    flow = gn.sigmoid(2 * j * (2 * (q @ theta) - 3) + 2 * b) - q   # f = sigmoid - q
    return ((qdot - flow) ** 2).sum(1)


def plot_instantaneous_cost(paths, labels, j, b=0, theta=THETA, name='cost', dt=5e-3):
    """Instantaneous action density |qdot-(sigmoid-q)|^2 vs mu and vs time, per path."""
    os.makedirs(SV_FOLDER, exist_ok=True)
    colors = ['firebrick', 'royalblue', 'orange', 'seagreen']
    fig, ax = plt.subplots(ncols=2, figsize=(12, 4.6))
    for a in ax:
        a.spines['right'].set_visible(False); a.spines['top'].set_visible(False)
    for i, (p, lab) in enumerate(zip(paths, labels)):
        d = action_density(p, j, b, theta)
        mu = p.mean(1)
        ax[0].plot(mu, d, color=colors[i % 4], lw=2, label=lab)
        ax[1].plot(np.arange(len(p)) * dt, d, color=colors[i % 4], lw=2, label=lab)
    ax[0].set_xlabel(r'$\mu$'); ax[0].set_ylabel(r'cost $|\dot q-(\sigma-q)|^2$')
    ax[0].set_title('instantaneous cost vs magnetization')
    ax[1].set_xlabel('time (s)'); ax[1].set_ylabel('cost'); ax[1].set_title('vs time')
    ax[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_instcost_{}_j{}.png'.format(name, j), dpi=400, bbox_inches='tight')
    return fig


def plot_path_analysis(path_m, j, name='path', b=0, theta=THETA):
    """
    Four-panel analysis of a transition path (MAP or MEP), given as mean spin:
    node trajectories, all-8 eigenvector projections, action density vs mu,
    and the (lambda=3, lambda=-3) phase portrait coloured by density.
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    evals, evecs = np.linalg.eigh(theta * 1.0)
    srt = np.argsort(-evals)
    evals, evecs = evals[srt], evecs[:, srt]
    V3 = evecs[:, 0]
    m = path_m
    q = (m + 1) / 2
    t = np.arange(len(m))
    proj = m @ evecs
    dens = action_density(m, j, b, theta)
    mu = m.mean(1)
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    for a in ax.flatten():
        a.spines['right'].set_visible(False)
        a.spines['top'].set_visible(False)
    for i in range(theta.shape[0]):
        ax[0, 0].plot(t, q[:, i], lw=1.2)
    ax[0, 0].set_xlabel('path index'); ax[0, 0].set_ylabel(r'$q_i$')
    ax[0, 0].set_title('{} node trajectories, J={}'.format(name, j))
    for k in range(evecs.shape[1]):
        ax[0, 1].plot(t, proj[:, k], lw=1.6, label=str(int(round(evals[k]))))
    ax[0, 1].set_xlabel('path index'); ax[0, 1].set_ylabel('projection')
    ax[0, 1].set_title('eigenvector projections')
    ax[0, 1].legend(title='Eigenvalue', ncol=2, frameon=False, fontsize=9)
    ax[0, 2].plot(mu, dens, color='firebrick', lw=2)
    ax[0, 2].set_xlabel(r'$\mu$'); ax[0, 2].set_ylabel(r'action density $|\dot x-f|^2$')
    ax[0, 2].set_title('where the cost sits')
    # two phase portraits: (lambda=3, lambda=-3) and (lambda=3, lambda=1)
    for col, (vy, laby) in enumerate([(evecs[:, -1], '-3'), (evecs[:, 1], '1')]):
        axc = ax[1, col]
        uu, ss = np.meshgrid(np.linspace(-2.9, 2.9, 19), np.linspace(-1.6, 1.6, 13))
        U, S = np.zeros_like(uu), np.zeros_like(ss)
        for p in range(uu.shape[0]):
            for c in range(uu.shape[1]):
                mm = uu[p, c] * V3 + ss[p, c] * vy
                f = mf_flow(np.clip((mm + 1) / 2, 1e-4, 1 - 1e-4), j, b, theta)
                U[p, c] = (2 * f) @ V3; S[p, c] = (2 * f) @ vy
        axc.quiver(uu, ss, U, S, color='lightgray', alpha=0.8)
        sc = axc.scatter(m @ V3, m @ vy, c=dens, cmap='viridis', s=16)
        plt.colorbar(sc, ax=axc, label='density')
        axc.set_xlabel(r'$\lambda=3$'); axc.set_ylabel(r'$\lambda={}$'.format(laby))
        axc.set_title(r'$(\lambda=3,\ \lambda={})$ plane'.format(laby))
    ax[1, 2].axis('off')
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_pathanalysis_{}_j{}.png'.format(name, j), dpi=350, bbox_inches='tight')
    return fig


def plot_map_vs_mep(mapp, mep, j, theta=THETA):
    """MAP vs MEP: |lambda=-3| and ||lambda=1|| projections vs magnetization."""
    os.makedirs(SV_FOLDER, exist_ok=True)
    w, V = np.linalg.eigh(theta * 1.0)
    o = np.argsort(-w); Vm3 = V[:, o][:, -1]
    _, v_face = face_eigvects(theta)
    fig, ax = plt.subplots(ncols=2, figsize=(11, 4.5))
    for a in ax:
        a.spines['right'].set_visible(False); a.spines['top'].set_visible(False)
    for p, lab, c in [(mapp, 'MAP', 'firebrick'), (mep, 'MEP', 'royalblue')]:
        mu = p.mean(1)
        ax[0].plot(mu, np.abs(p @ Vm3), color=c, lw=2, label=lab)
        ax[1].plot(mu, projections(p, v_face)[1], color=c, lw=2, label=lab)
    ax[0].set_xlabel(r'$\mu$'); ax[0].set_ylabel(r'$|\lambda=-3|$'); ax[0].set_title('bipartite')
    ax[1].set_xlabel(r'$\mu$'); ax[1].set_ylabel(r'$\|\lambda=1\|$'); ax[1].set_title('face')
    ax[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_map_vs_mep_j{}.png'.format(j), dpi=400, bbox_inches='tight')
    return fig


def plot_variance_envelope(js=(0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0), noise=0.4, theta=THETA):
    """
    Transverse-fluctuation std vs the harmonic OU envelope std = noise*sqrt(2/|4J sigma' lam - 1|).
    Each mode fluctuates around the diagonal as an OU process whose stiffness is the local
    Jacobian eigenvalue; at the crossing the denominator is |J lam_k - 1|.
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    w, V = np.linalg.eigh(theta * 1.0); o = np.argsort(-w); V = V[:, o]
    groups = {3: [0], 1: [1, 2, 3], -1: [4, 5, 6], -3: [7]}
    lam = {3: 3., 1: 1., -1: -1., -3: -3.}

    def envelope(mbar, j, k):
        s = 1 / (1 + np.exp(-6 * j * mbar)); sp = s * (1 - s)   # sigma'(uniform path)
        return noise * np.sqrt(2 / np.clip(np.abs(4 * j * sp * lam[k] - 1), 0.02, None))

    def base(curve, t0, w=80):                                 # off-crossing floor (the tails)
        idx = np.abs(np.arange(len(curve)) - t0) > w
        return curve[idx].mean() if idx.any() else curve.min()

    data = {}
    for j in js:
        win = cached_mf(j, noise=noise)
        P = win @ V
        mbar = win.mean((0, 2)); t0 = int(np.argmin(np.abs(mbar)))
        std = {k: np.sqrt(P[:, :, idx].var(0).mean(1)) for k, idx in groups.items()}
        data[j] = dict(std=std, mbar=mbar, t0=t0)
    cmap = mpl.cm.viridis; nrm = mpl.colors.Normalize(min(js), max(js))
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for a in ax:
        a.spines['right'].set_visible(False); a.spines['top'].set_visible(False)
    for j in [js[1], js[len(js) // 2], js[-2]]:                 # (A) lam=1 excess std(t), baseline at 0
        d = data[j]; c = cmap(nrm(j)); t0 = d['t0']; t = np.arange(len(d['mbar'])) - t0
        sm = d['std'][1] - base(d['std'][1], t0)
        en = envelope(d['mbar'], j, 1); en = en - base(en, t0)
        ax[0].plot(t, sm, color=c, lw=2.2, label='J={:.1f}'.format(j))
        ax[0].plot(t, en, color=c, lw=1.4, ls='--')
    ax[0].set_xlim(-120, 120); ax[0].set_xlabel('samples from switch')
    ax[0].set_ylabel(r'$\lambda=1$ std $-$ baseline'); ax[0].set_title('measured (-) vs harmonic (- -)')
    ax[0].legend(frameon=False, fontsize=12)
    jm = js[len(js) // 2]; d = data[jm]; t0 = d['t0']; ks = [1, -1, -3]; x = np.arange(3)
    meas = [d['std'][k][t0] - base(d['std'][k], t0) for k in ks]   # (B) ordering at crossing, baselined
    pred = []
    for k in ks:
        e = envelope(d['mbar'], jm, k); pred.append(e[t0] - base(e, t0))
    ax[1].bar(x - 0.18, meas, 0.36, color='#2c7fb8', label='measured')
    ax[1].bar(x + 0.18, pred, 0.36, color='#b0b0b0', label='harmonic')
    ax[1].set_xticks(x); ax[1].set_xticklabels([r'$\lambda=1$', r'$\lambda=-1$', r'$\lambda=-3$'])
    ax[1].set_ylabel('crossing std $-$ baseline'); ax[1].set_title('mode ordering (J={:.1f})'.format(jm))
    ax[1].legend(frameon=False, fontsize=12)
    jar = np.array(js); pm, pp = [], []                          # (C) peak lam=1 excess vs J, baselined
    for j in js:
        d2 = data[j]; tt = d2['t0']
        pm.append(d2['std'][1][tt] - base(d2['std'][1], tt))
        e = envelope(d2['mbar'], j, 1); pp.append(e[tt] - base(e, tt))
    ax[2].plot(jar, pm, 'o-', color='#2c7fb8', lw=2, label='measured')
    ax[2].plot(jar, pp, 's--', color='#777777', lw=1.8, label=r'harmonic $\propto 1/\sqrt{|J-1|}$')
    ax[2].axvline(1.0, color='k', ls=':', lw=1); ax[2].set_xlabel('J')
    ax[2].set_ylabel(r'$\lambda=1$ crossing excess'); ax[2].set_title('soft-mode growth toward J=1')
    ax[2].legend(frameon=False, fontsize=12)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_variance_envelope.png', dpi=400)
    fig.savefig(SV_FOLDER + 'fig_variance_envelope.pdf', dpi=400)
    return fig


def plot_peak_projection_vs_J(js=(0.4, 0.6, 0.8, 1.0, 1.2, 1.4), theta=THETA):
    """
    Peak swing (max - min) of the aligned-mean switch projection per eigenmode vs J, for the
    mean-field SDE and Gibbs. lambda=3 is the full switch (~6); lambda=1 grows near J=1; the
    rest stay near 0.
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    w, V = np.linalg.eigh(theta * 1.0); o = np.argsort(-w); V = V[:, o]
    groups = {3: [0], 1: [1, 2, 3], -1: [4, 5, 6], -3: [7]}

    def peaks(win):
        P = mean_aligned_switch(win, theta) @ V
        return {k: max(P[:, i].max() - P[:, i].min() for i in idx) for k, idx in groups.items()}

    colors = {3: 'firebrick', 1: 'seagreen', -1: 'royalblue', -3: 'purple'}
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for col, (cache, title) in enumerate([(cached_mf, 'mean field'), (cached_gibbs, 'Gibbs')]):
        pk = {k: [] for k in groups}
        for j in js:
            p = peaks(cache(j))
            for k in groups:
                pk[k].append(p[k])
        for k in groups:
            ax[col].plot(js, pk[k], 'o-', color=colors[k], lw=2, label=r'$\lambda={}$'.format(k))
        ax[col].set_xlabel('J'); ax[col].set_title(title)
        ax[col].spines['right'].set_visible(False); ax[col].spines['top'].set_visible(False)
    ax[0].set_ylabel('peak projection swing (max - min)'); ax[0].legend(frameon=False, title='mode')
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_peakproj_vs_J.png', dpi=400)
    fig.savefig(SV_FOLDER + 'fig_peakproj_vs_J.pdf', dpi=400)
    return fig


def nucleation_chain(j, face=(0, 0, 0, 0, 1, 1, 1, 1), theta=THETA, dt=5e-3, nsteps=15000):
    """
    Deterministic [0] -> face -> [1] heteroclinic path in the symmetric (face-value y, rest-value z)
    2-D invariant subspace. Two regimes: for J >~ 1.7 the face domain is a stable attractor and the
    path is a two-step chain through two saddles (with a dwell at the face); for 1 < J <~ 1.7 the
    face is an index-1 saddle and the path is a single heteroclinic through it (no dwell, still rides
    lambda=1). Returns the mean-spin path, or None if there are no two distinct wells (J <= 1/3).
    """
    face = np.asarray(face, bool)
    lift = lambda y, z: np.where(face, y, z)
    def f2(yz):
        fl = mf_flow(lift(yz[0], yz[1]), j, 0, theta); return np.array([fl[face].mean(), fl[~face].mean()])
    def jac2(s, h=1e-6):
        J = np.zeros((2, 2))
        for i in range(2):
            d = np.zeros(2); d[i] = h; J[:, i] = (f2(s + d) - f2(s - d)) / (2 * h)
        return J
    idx2 = lambda s: int((np.linalg.eigvals(jac2(s)).real > 0).sum())
    fps = []                                            # all 2-D fixed points (grid of seeds)
    for y0 in np.linspace(0.03, 0.97, 9):
        for z0 in np.linspace(0.03, 0.97, 9):
            s, _, ok, _ = fsolve(f2, [y0, z0], full_output=True)
            if ok == 1 and np.max(np.abs(f2(s))) < 1e-9 and (0 <= s).all() and (s <= 1).all():
                if not any(np.linalg.norm(s - u) < 1e-4 for u in fps):
                    fps.append(s)
    attr = [s for s in fps if idx2(s) == 0]; sadd = [s for s in fps if idx2(s) == 1]
    if len(attr) < 2:
        return None
    near = lambda pt: attr[int(np.argmin([np.linalg.norm(pt - a) for a in attr]))]
    ll, hh = near([0.02, 0.02]), near([0.98, 0.98])
    if np.linalg.norm(ll - hh) < 0.1:
        return None                                     # no two distinct wells (J <= 1/3)
    def descend(S):
        wv, vv = np.linalg.eig(jac2(S)); u = np.real(vv[:, np.argmax(wv.real)]); u = u / np.linalg.norm(u)
        out = []
        for sgn in (1, -1):
            p = S + sgn * 1e-3 * u; tr = [p.copy()]
            for _ in range(nsteps):
                p = p + dt * f2(p); tr.append(p.copy())
                if np.max(np.abs(f2(p))) < 1e-8:
                    break
            out.append(np.array(tr))
        return out
    joins = lambda e, A, B: (min(np.linalg.norm(e[0] - A), np.linalg.norm(e[1] - A)) < 0.05 and
                             min(np.linalg.norm(e[0] - B), np.linalg.norm(e[1] - B)) < 0.05)
    def leg(A, B):                                      # a saddle whose unstable manifold joins A and B
        for S in sadd:
            d = descend(S); e = [o[-1] for o in d]
            if joins(e, A, B):
                return d, e
        return None
    # Case A (J >~ 1.7): stable face domain -> two-step chain [0] -> S1 -> F -> S2 -> [1]
    if len(attr) >= 4:
        hl = near([0.98, 0.02])
        if min(np.linalg.norm(hl - ll), np.linalg.norm(hl - hh)) > 0.1:
            c1, c2 = leg(ll, hl), leg(hl, hh)
            if c1 and c2:
                d1, e1 = c1; d2, e2 = c2
                a = int(np.argmin([np.linalg.norm(e1[0] - ll), np.linalg.norm(e1[1] - ll)])); s1lo, s1F = d1[a], d1[1 - a]
                b = int(np.argmin([np.linalg.norm(e2[0] - hh), np.linalg.norm(e2[1] - hh)])); s2hi, s2F = d2[b], d2[1 - b]
                yz = np.vstack([s1lo[::-1], s1F, s2F[::-1], s2hi])
                return 2 * np.array([lift(y, z) for y, z in yz]) - 1
    # Case B (1 < J <~ 1.7): the transition state is one index-1 saddle joining the wells; pick the
    # most face-broken one (largest y - z, which rides lambda=1; the diagonal saddle has y == z)
    cands = []
    for S in sadd:
        d = descend(S); e = [o[-1] for o in d]
        if joins(e, ll, hh):
            cands.append((S[0] - S[1], d, e))
    if not cands:
        return None
    cands.sort(key=lambda c: -c[0])
    _, d, e = cands[0]
    a = int(np.argmin([np.linalg.norm(e[0] - ll), np.linalg.norm(e[1] - ll)])); slo, shi = d[a], d[1 - a]
    yz = np.vstack([slo[::-1], shi])                    # [0] -> S -> [1]
    return 2 * np.array([lift(y, z) for y, z in yz]) - 1


def plot_nucleation_grid(js=(1.7, 2.0, 2.5, 3.0), face=(0, 0, 0, 0, 1, 1, 1, 1), theta=THETA):
    """Eigenmode projections (lam=3,1,-1,-3) of the deterministic nucleation chain, grid over J."""
    os.makedirs(SV_FOLDER, exist_ok=True)
    w, V = np.linalg.eigh(theta * 1.0); o = np.argsort(-w); V = V[:, o]
    reps = {3: 0, 1: 1, -1: 4, -3: 7}; modes = [3, 1, -1, -3]
    chains = [(jv, nucleation_chain(jv, face, theta)) for jv in js]
    chains = [(jv, m) for jv, m in chains if m is not None]
    fig, ax = plt.subplots(len(modes), len(chains), figsize=(3.2 * len(chains), 2.5 * len(modes)),
                           sharey='row', squeeze=False)
    for col, (jv, m) in enumerate(chains):
        P = m @ V; s = np.linspace(0, 1, len(m))
        for row, k in enumerate(modes):
            a = ax[row][col]
            a.plot(s, P[:, reps[k]], color='firebrick', lw=2)
            a.axhline(0, color='k', lw=0.6, alpha=0.4)
            a.spines['right'].set_visible(False); a.spines['top'].set_visible(False)
            if row == 0:
                a.set_title('J = {:.1f}'.format(jv))
            if col == 0:
                a.set_ylabel(r'$\lambda={}$'.format(k))
            if row == len(modes) - 1:
                a.set_xlabel('path progress')
            yv = P[:, reps[k]]
            if yv.max() - yv.min() < 2e-3:        # flatten 1e-16 noise
                c0 = 0.5 * (yv.max() + yv.min())
                a.set_ylim(c0 - 1e-3, c0 + 1e-3)
    fig.suptitle('nucleation chain  [0] -> face -> [1],  eigenmode projections', y=1.0)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_nucleation_grid.png', dpi=350, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_nucleation_grid.pdf', dpi=350, bbox_inches='tight')
    return fig


def plot_nucleation_eigengrid(j, face=(0, 0, 0, 0, 1, 1, 1, 1), theta=THETA,
                              background='drift', with_sim=False):
    """
    The deterministic [0] -> face -> [1] heteroclinic (two-step chain for J >~ 1.7, single face-saddle
    crossing for 1 < J <~ 1.7) drawn on the eigenmode-pair grid over the drift landscape. with_sim
    overlays the aligned mean switch, which needs cached_mf at this J.
    """
    m = nucleation_chain(j, face, theta)
    if m is None:
        print('No face heteroclinic at J={:.2f} (need J > 1 for a face route).'.format(j))
        return None
    sims = [mean_aligned_switch(cached_mf(j), theta)] if with_sim else []
    return plot_eigengrid(m, sims, j, theta=theta, name='nucleation', background=background)


def plot_noise_sweep(js=(0.5, 0.7, 0.9, 1.1), noises=(0.25, 0.3, 0.4), theta=THETA, n_chains=8):
    """
    lambda=1 crossing-excess vs noise, one line per J. Below J=1 the excursion is a soft-mode
    fluctuation and scales ~ noise (extrapolating to 0); above J=1 it is nucleation and departs
    from the linear law. Lower noise -> rarer switches, so t_end is raised (capped by memory:
    mf_chain stores the whole trajectory, so each chain's (t_end/dt, 8) array must stay < ~1 GB).
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    w, V = np.linalg.eigh(theta * 1.0); o = np.argsort(-w); V = V[:, o]
    def base(curve, t0, wd=80):
        idx = np.abs(np.arange(len(curve)) - t0) > wd
        return curve[idx].mean() if idx.any() else curve.min()
    tend = {0.25: 300000, 0.3: 300000, 0.4: 200000, 0.5: 150000}
    res = {j: [] for j in js}; counts = {j: [] for j in js}
    for j in js:
        for nz in noises:
            win = cached_mf(j, noise=nz, t_end=tend.get(nz, 300000), n_chains=n_chains, theta=theta)
            P = win @ V; mbar = win.mean((0, 2)); t0 = int(np.argmin(np.abs(mbar)))
            std1 = np.sqrt(P[:, :, [1, 2, 3]].var(0).mean(1))
            res[j].append(std1[t0] - base(std1, t0)); counts[j].append(len(win))
            print('J={:.1f} noise={:.2f}: switches={} excess={:.3f}'.format(j, nz, len(win), res[j][-1]))
    cmap = mpl.cm.viridis; nrm = mpl.colors.Normalize(min(js), max(js)); nz = np.array(noises)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for j in js:
        ax.plot(nz, res[j], 'o-', color=cmap(nrm(j)), lw=2, label='J={:.1f}'.format(j))
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel('noise'); ax.set_ylabel(r'$\lambda=1$ crossing excess')
    ax.set_title('fluctuation (J<1, $\\propto$ noise) vs nucleation (J>1)')
    ax.set_xlim(0, max(noises) * 1.05); ax.legend(frameon=False, title='coupling')
    ax.spines['right'].set_visible(False); ax.spines['top'].set_visible(False)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_noise_sweep.png', dpi=400)
    fig.savefig(SV_FOLDER + 'fig_noise_sweep.pdf', dpi=400)
    return fig


def plot_committor(j, noise=0.4, face=(0, 0, 0, 0, 1, 1, 1, 1), theta=THETA, N=100, with_sim=True):
    """
    Transition Path Theory in the 2-D (y=face, z=rest) reduced plane: solve the committor q
    (backward Kolmogorov: f.grad q + D laplacian q = 0, f = reduced MF drift, D = noise^2/8, with
    q=0 on [0], q=1 on [1]), draw the q=1/2 separatrix, and trace the conditioned (Doob) average
    transition path dx/ds = f + 2D grad(ln q). Overlays the heteroclinic and the aligned sim in
    (lambda=3, |lambda=1|). Works at any J; the noise sets the diffusion D.
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    from scipy.interpolate import RegularGridInterpolator
    import mean_field_necker as mf
    os.makedirs(SV_FOLDER, exist_ok=True)
    face = np.asarray(face, bool); lift = lambda y, z: np.where(face, y, z)
    g_at = lambda y, z: (lambda fl: np.array([fl[face].mean(), fl[~face].mean()]))(mf_flow(lift(y, z), j, 0, theta))
    eps = 0.02; yy = np.linspace(eps, 1 - eps, N); h = yy[1] - yy[0]; D = noise ** 2 / 8
    q_hi, q_lo, _ = mf.get_unst_and_stab_fp(j, 0)
    ix = lambda i, k: i * N + k
    A = sp.lil_matrix((N * N, N * N)); b = np.zeros(N * N)
    for i in range(N):
        for k in range(N):
            I = ix(i, k); y, z = yy[i], yy[k]
            if y < q_lo + 0.07 and z < q_lo + 0.07:
                A[I, I] = 1; continue                       # q = 0 on [0]
            if y > q_hi - 0.07 and z > q_hi - 0.07:
                A[I, I] = 1; b[I] = 1; continue             # q = 1 on [1]
            if i == 0:
                A[I, I] = 1; A[I, ix(1, k)] = -1; continue  # reflecting edges
            if i == N - 1:
                A[I, I] = 1; A[I, ix(N - 2, k)] = -1; continue
            if k == 0:
                A[I, I] = 1; A[I, ix(i, 1)] = -1; continue
            if k == N - 1:
                A[I, I] = 1; A[I, ix(i, N - 2)] = -1; continue
            gy, gz = g_at(y, z)
            A[I, ix(i + 1, k)] += gy / (2 * h) + D / h ** 2; A[I, ix(i - 1, k)] += -gy / (2 * h) + D / h ** 2
            A[I, ix(i, k + 1)] += gz / (2 * h) + D / h ** 2; A[I, ix(i, k - 1)] += -gz / (2 * h) + D / h ** 2
            A[I, I] += -4 * D / h ** 2
    q = np.clip(spsolve(A.tocsr(), b).reshape(N, N), 0, 1)
    qi = RegularGridInterpolator((yy, yy), q, bounds_error=False, fill_value=None)
    gqy, gqz = np.gradient(q, h)
    gyi = RegularGridInterpolator((yy, yy), gqy, bounds_error=False, fill_value=0.)
    gzi = RegularGridInterpolator((yy, yy), gqz, bounds_error=False, fill_value=0.)
    # average path = steepest committor-ascent, traced from the q=1/2 saddle both ways
    diagq = np.array([float(qi([t, t]).item()) for t in yy])
    t05 = yy[int(np.argmin(np.abs(diagq - 0.5)))]
    grad = lambda pt: np.array([float(gyi(pt).item()), float(gzi(pt).item())])
    halves = []
    for sgn in (1, -1):
        pp = np.array([t05, t05]); seg = [pp.copy()]
        for _ in range(8000):
            gq = grad(pp); nn = np.linalg.norm(gq)
            if nn < 1e-7:
                break
            pp = np.clip(pp + sgn * 5e-4 * gq / nn, eps, 1 - eps); seg.append(pp.copy())
            qp = float(qi(pp).item())
            if qp > 0.995 or qp < 0.005:
                break
        halves.append(np.array(seg))
    tr = np.vstack([halves[1][::-1], halves[0]])        # [0] side -> saddle -> [1] side

    def relax(start, nsteps=5000):                      # extend into the wells along the flow
        pp = start.copy(); seg = [pp.copy()]
        for _ in range(nsteps):
            gg = g_at(pp[0], pp[1]); pp = np.clip(pp + 5e-3 * gg, eps, 1 - eps); seg.append(pp.copy())
            if np.max(np.abs(gg)) < 1e-6:
                break
        return np.array(seg)
    tr = np.vstack([relax(tr[0])[::-1], tr, relax(tr[-1])])
    w, V = np.linalg.eigh(theta); o = np.argsort(-w); V = V[:, o]; v3 = V[:, 0]; V1 = V[:, 1:4]
    pj = lambda m: np.array([m @ v3, np.linalg.norm(m @ V1)])
    P = np.array([pj(2 * lift(y, z) - 1) for y, z in tr])
    mb = (tr[:, 0] + tr[:, 1]) - 1                       # uniform magnetization along the path
    sp = (lambda s: s * (1 - s))(1 / (1 + np.exp(-6 * j * mb)))
    tube = noise * np.sqrt(2 / np.clip(np.abs(4 * j * sp - 1), 0.02, None))   # lambda=1 fluctuation std
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    cf = ax[0].contourf(yy, yy, q.T, levels=20, cmap='coolwarm'); plt.colorbar(cf, ax=ax[0], label='committor q')
    ax[0].contour(yy, yy, q.T, levels=[0.5], colors='k', linewidths=2)
    ax[0].plot(tr[:, 0], tr[:, 1], color='lime', lw=3, label='avg (committor) path')
    ax[0].plot([0, 1], [0, 1], 'w--', lw=1)
    ax[0].set_xlabel('y  (face belief)'); ax[0].set_ylabel('z  (rest belief)')
    ax[0].set_title('committor q, J={}, noise={}'.format(j, noise)); ax[0].legend(loc='lower right')
    ax[1].plot(P[:, 0], P[:, 1], color='lime', lw=3, label='committor avg path (mean)')
    ax[1].plot(P[:, 0], tube, color='green', ls=':', lw=2, label=r'tube width ($\lambda$=1 fluctuation)')
    ax[1].fill_between(P[:, 0], 0, tube, color='green', alpha=0.15)
    het = nucleation_chain(j, face, theta)
    if het is not None:
        Ph = np.array([pj(m) for m in het]); Ph = Ph[::-1] if Ph[0, 0] > Ph[-1, 0] else Ph
        ax[1].plot(Ph[:, 0], Ph[:, 1], color='orange', lw=2.5, label='heteroclinic')
    if with_sim:
        Ps = np.array([pj(m) for m in mean_aligned_switch(cached_mf(j), theta)])
        Ps = Ps[::-1] if Ps[0, 0] > Ps[-1, 0] else Ps
        ax[1].plot(Ps[:, 0], Ps[:, 1], color='magenta', lw=2.5, label='sim (avg)')
    ax[1].axhline(0, color='k', ls='--', lw=1)
    ax[1].set_xlabel(r'$\lambda=3$  (magnetization)'); ax[1].set_ylabel(r'$\|\lambda=1\|$')
    ax[1].set_title('paths in eigen-coordinates'); ax[1].legend()
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_committor_j{}_n{}.png'.format(j, noise), dpi=200)
    return fig


def plot_everything(j, theta=THETA, recompute=False,
                    field_action='drift'):
    """
    Full figure suite comparing the deterministic routes with the simulated switch.

    Deterministic routes (all [0]->[1]): diagonal (lambda=3), uniform MEP, and the
    cached gradient-descent MAPs seeded along lambda=-3 (the min-action bipartite
    instanton) and lambda=1. Simulated switch from cached_mf: the raw ensemble mean
    (washes out to the diagonal) and the sign-aligned mean (the real lambda=1 bulge).
    """
    w, v = np.linalg.eigh(theta * 1.0); V3 = v[:, np.argmax(w)]

    def orient(m):                                        # force lambda=3 increasing (lo->hi)
        return m[::-1] if (m @ V3)[0] > (m @ V3)[-1] else m

    mapm3_n = cached_map(j, 'lam-3', recompute, theta)           # native direction (hi->lo)
    map1_n = cached_map(j, 'lam1', recompute, theta)
    diag_n = cached_map(j, 'diagonal', recompute, theta)
    mapm3, map1, diag = orient(mapm3_n), orient(map1_n), orient(diag_n)   # lo->hi for plots
    mep = orient(mf_mep(j, theta=theta, uniform=True))           # standard uniform MEP (flow-timed)
    win = cached_mf(j)
    sim_raw = orient(win.mean(0))                               # ensemble mean (-> diagonal)
    sim_aln = orient(mean_aligned_switch(win, theta))          # sign-aligned mean (lambda=1 bulge)

    # action over time (direct |qdot-f|^2/2sigma^2). Score the deterministic paths in their
    # NATIVE direction: the action is not time-reversal invariant (reversing -> |qdot+f|^2).
    plot_action_vs_time([diag_n, mapm3_n, map1_n, sim_raw, sim_aln],
                        ['diagonal', r'MAP $\lambda$=-3', r'MAP $\lambda$=1', 'sim raw', 'sim aligned'],
                        j, theta=theta, dts=[5e-3, 5e-3, 5e-3, 1e-2, 1e-2])
    # action landscapes with the simulated switch overlaid, both transverse planes
    plot_action_landscape([mapm3, diag, sim_aln], [r'MAP $\lambda$=-3', 'diagonal', 'sim aligned'],
                          j, theta=theta, name='routes', trans='lam-3', field=field_action)
    plot_action_landscape([map1, diag, sim_aln], [r'MAP $\lambda$=1', 'diagonal', 'sim aligned'],
                          j, theta=theta, name='routes', trans='lam1', field=field_action)
    # averaged sims on the action-landscape eigengrid (drift background)
    plot_eigengrid(mapm3, [sim_aln], j, theta=theta, name='MAPsim', background='drift')
    plot_eigengrid(mep, [sim_aln], j, theta=theta, name='MEPsim', background='drift')
    plot_eigengrid(-mapm3_n, win, j, theta=theta, name='MAPsim', background='drift', unsigned=True)   # sign flip -> 0->1 escape
    # detailed per-path views and overlays
    plot_path_analysis(mapm3, j, name='MAP', theta=theta)
    plot_path_analysis(mep, j, name='MEP', theta=theta)
    plot_overlay_density([mapm3, diag, sim_aln], ['MAP', 'diagonal', 'sim'], j, theta=theta)
    plot_map_vs_mep(mapm3, mep, j, theta=theta)
    return dict(map_lam3=mapm3, map_lam1=map1, diagonal=diag, mep=mep,
                sim_raw=sim_raw, sim_aligned=sim_aln)


def mode_field(uu, ss, j, b, theta, V3, Vm3, field='drift'):
    """Scalar field over the (lambda=3, lambda=-3) plane for a landscape plot."""
    Z = np.zeros_like(uu)
    for p in range(uu.shape[0]):
        for c in range(uu.shape[1]):
            m = uu[p, c] * V3 + ss[p, c] * Vm3
            if field == 'energy':                  # naive MF energy -1/2 m^T th m
                Z[p, c] = -0.5 * m @ theta @ m
            else:                                  # squared drift |f|^2 (mean spin)
                f = mf_flow(np.clip((m + 1) / 2, 1e-4, 1 - 1e-4), j, b, theta)
                Z[p, c] = ((2 * f) ** 2).sum()
    return Z


def mean_aligned_switch(windows, theta=THETA):
    """
    Average switch, aligned so they don't cancel. Each window is projected onto
    the eigenbasis; the lambda=3 (order-parameter) sign is aligned by its value
    in the end well, and every transverse mode by its sign at the mu=0 crossing;
    then averaged and mapped back to node space (T, n).
    """
    w, V = np.linalg.eigh(theta * 1.0)
    o = np.argsort(-w); V = V[:, o]
    Ps = []
    for win in windows:
        P = win @ V                                   # (T, n) projections
        k = np.argmin(np.abs(win.mean(1)))            # crossing
        sign = np.sign(P[k])
        sign[0] = np.sign(P[-1, 0])                   # lambda=3: align by end well
        Ps.append(P * sign)
    return np.mean(Ps, axis=0) @ V.T                  # back to node space


def plot_eigengrid(path, sims, j, b=0, theta=THETA, name='MAP', background='flow', ngrid=40,
                   unsigned=False, dt_path=5e-3, dt_sim=0.2):
    """
    Grid of eigenvalue-pair projections (lambda=3,1,-1,-3). Each off-diagonal
    cell shows the deterministic `path` (red) and the simulated switches `sims`
    (gray) over a background that is either the flow field (background='flow')
    or the squared-drift landscape (background='drift'). Diagonal cells show
    each mode vs path index.

    unsigned=True: lambda=3 stays signed (order parameter), the transverse groups
    become norms (lambda=+-1 over their 3 vectors, |lambda=-3|), so nothing needs
    sign alignment. `sims` are then the raw switch windows (n_sw, T, n), binned by
    mu: mu<0 from before the crossing (escape), mu>0 after (arrival). `path` must
    run 0 -> 1. Diagonal cells show each group vs mu (dashed = mirror image), and
    the lambda=3 cell the time spent per unit mu (dt_path, dt_sim in tau units).
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    n = theta.shape[0]
    evals, evecs = np.linalg.eigh(theta * 1.0)
    o = np.argsort(-evals); evals, evecs = evals[o], evecs[:, o]
    reps = [0, 1, 4, 7]
    groups = [[0], [1, 2, 3], [4, 5, 6], [7]]
    labs = [int(round(evals[r])) for r in reps]
    rng = {3: 2.9, 1: 1.6, -1: 1.6, -3: 1.6}
    def coords(m):
        p = m @ evecs
        if not unsigned:
            return p[:, reps]
        return np.column_stack([p[:, 0]] + [np.linalg.norm(p[:, g], axis=1) for g in groups[1:]])
    proj = coords(path)
    if unsigned:
        edges = np.linspace(-1, 1, 41); cen = (edges[1:] + edges[:-1]) / 2; dmu = edges[1] - edges[0]
        half = sims.shape[1] // 2
        m_esc, m_arr = sims[:, :half].reshape(-1, n), sims[:, half:].reshape(-1, n)
        simc, dwell = np.full((len(cen), 4), np.nan), np.full(len(cen), np.nan)
        for i, x in enumerate(cen):
            m = m_esc if x < 0 else m_arr                    # escape before the crossing, arrival after
            sel = np.abs(m.mean(1) - x) < dmu / 2
            if sel.sum() >= 20:
                simc[i] = coords(m[sel]).mean(0)
                dwell[i] = sel.sum() * dt_sim / len(sims) / dmu
        dwell_p = np.histogram(path.mean(1), edges)[0] * dt_path / dmu
        dwell_p[dwell_p == 0] = np.nan
        simproj = [simc]
    else:
        simproj = [coords(s) for s in sims]
    scol = 'white' if background == 'drift' else 'gray'
    fig, ax = plt.subplots(4, 4, figsize=(15, 15))
    # precompute the drift backgrounds so every cell shares one colour scale
    bg, gmax = {}, 0.0
    for a in range(4):
        for c in range(4):
            if a == c:
                continue
            vx, vy = evecs[:, reps[c]], evecs[:, reps[a]]
            XX, YY = np.meshgrid(np.linspace(-rng[labs[c]], rng[labs[c]], ngrid),
                                 np.linspace(-rng[labs[a]], rng[labs[a]], ngrid))
            if background == 'drift':
                Z = np.zeros_like(XX)
                for p in range(ngrid):
                    for q in range(ngrid):
                        m = XX[p, q] * vx + YY[p, q] * vy
                        f = mf_flow(np.clip((m + 1) / 2, 1e-4, 1 - 1e-4), j, b, theta)
                        Z[p, q] = ((2 * f) ** 2).sum()
                bg[(a, c)] = (XX, YY, Z); gmax = max(gmax, Z.max())
            else:
                bg[(a, c)] = (XX, YY, None)
    im = None
    for a in range(4):
        for c in range(4):
            axc = ax[a, c]
            axc.spines['right'].set_visible(False); axc.spines['top'].set_visible(False)
            vx, vy = evecs[:, reps[c]], evecs[:, reps[a]]
            if a == c and unsigned:
                if a == 0:                                   # lambda=3 cell: time spent per unit mu
                    axc.semilogy(cen, dwell, color='gray', lw=1.8)
                    axc.semilogy(-cen, dwell, color='gray', ls='--', alpha=0.6)
                    axc.semilogy(cen, dwell_p, color='firebrick', lw=2)
                    axc.set_ylabel(r'time per unit $\mu$ ($\tau$)')
                else:
                    axc.plot(cen, simc[:, a], color='gray', lw=1.8)
                    axc.plot(-cen, simc[:, a], color='gray', ls='--', alpha=0.6)
                    axc.plot(path.mean(1), proj[:, a], color='firebrick', lw=2)
                    axc.set_ylabel(r'$\|\lambda={}\|$'.format(labs[a]))
                axc.set_xlabel(r'$\mu$ (escape < 0 < arrival)')
                continue
            if a == c:
                axc.plot(np.arange(len(path)), proj[:, a], color='firebrick', lw=2)
                for sp in simproj:
                    axc.plot(np.linspace(0, len(path), len(sp)), sp[:, a], color='gray', alpha=0.9, lw=1.8)
                axc.set_xlabel('path'); axc.set_ylabel(r'$\lambda={}$'.format(labs[a]))
                continue
            XX, YY, Z = bg[(a, c)]
            if background == 'drift':
                im = axc.contourf(XX, YY, Z, levels=np.linspace(0, gmax, 21), cmap='viridis')
            else:
                qX, qY = np.meshgrid(np.linspace(-rng[labs[c]], rng[labs[c]], 13),
                                     np.linspace(-rng[labs[a]], rng[labs[a]], 11))
                U, W = np.zeros_like(qX), np.zeros_like(qY)
                for p in range(qX.shape[0]):
                    for q in range(qX.shape[1]):
                        m = qX[p, q] * vx + qY[p, q] * vy
                        f = mf_flow(np.clip((m + 1) / 2, 1e-4, 1 - 1e-4), j, b, theta)
                        U[p, q] = (2 * f) @ vx; W[p, q] = (2 * f) @ vy
                axc.quiver(qX, qY, U, W, color='lightgray', alpha=0.7)
            for sp in simproj:
                axc.plot(sp[:, c], sp[:, a], color=scol, alpha=0.9, lw=1.8)
            axc.plot(proj[:, c], proj[:, a], color='firebrick', lw=2)
            if unsigned:                                     # norms: drift is mirror-symmetric, show y >= 0
                if c != 0:
                    axc.set_xlim(0, rng[labs[c]])
                if a != 0:
                    axc.set_ylim(0, rng[labs[a]])
            axc.set_xlabel(r'$\lambda={}$'.format(labs[c])); axc.set_ylabel(r'$\lambda={}$'.format(labs[a]))
    tag = 'unsigned' if unsigned else 'signed'
    fig.suptitle('{} on {} grid, {} (red=path, gray=sims), J={}'.format(name, background, tag, j), y=1.0)
    fig.tight_layout()
    if im is not None:
        fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02, label=r'drift $|2f|^2$')
    fig.savefig(SV_FOLDER + 'fig_eigengrid_{}_{}{}_j{}.png'.format(name, background, '_unsigned' * unsigned, j),
                dpi=300, bbox_inches='tight')
    return fig


def plot_action_landscape(paths, labels, j, b=0, theta=THETA, name='MAP',
                          field='drift', ngrid=60, quiver=True, trans='lam-3'):
    """
    (lambda=3, transverse) plane coloured by a scalar landscape, with path traces
    on top. trans='lam-3' (bipartite) or 'lam1' (face). field='drift' -> squared
    drift |f|^2 (the local cost the FW action integrates); 'energy' -> MF energy.
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    w, V = np.linalg.eigh(theta * 1.0)
    o = np.argsort(-w); V3 = V[:, o][:, 0]
    if trans == 'lam1':
        _, v_face = face_eigvects(theta); Vm3 = v_face[0]; ylab = r'$\lambda=1$ (face)'
    else:
        Vm3 = V[:, o][:, -1]; ylab = r'$\lambda=-3$ (bipartite)'
    ymax = max(1.6, max(np.abs(p @ Vm3).max() for p in paths) * 1.1)
    us = np.linspace(-2.9, 2.9, ngrid)
    ss_ = np.linspace(-ymax, ymax, ngrid)
    uu, ss = np.meshgrid(us, ss_)
    Z = mode_field(uu, ss, j, b, theta, V3, Vm3, field)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    im = ax.contourf(uu, ss, Z, levels=30, cmap='viridis')
    plt.colorbar(im, ax=ax, label=(r'energy' if field == 'energy' else r'drift $|f|^2$'))
    if quiver:
        qu, qs = np.meshgrid(np.linspace(-2.9, 2.9, 19), np.linspace(-1.6, 1.6, 13))
        U = np.zeros_like(qu); S = np.zeros_like(qs)
        for p in range(qu.shape[0]):
            for c in range(qu.shape[1]):
                m = qu[p, c] * V3 + qs[p, c] * Vm3
                f = mf_flow(np.clip((m + 1) / 2, 1e-4, 1 - 1e-4), j, b, theta)
                U[p, c] = (2 * f) @ V3; S[p, c] = (2 * f) @ Vm3
        ax.quiver(qu, qs, U, S, color='white', alpha=0.5)
    colors = ['firebrick', 'orange', 'deepskyblue', 'navy', 'seagreen', 'purple']
    for i, (pth, lab) in enumerate(zip(paths, labels)):
        ax.plot(pth @ V3, pth @ Vm3, color=colors[i % 6], lw=2.5, label=lab)
    ax.set_xlabel(r'$\lambda=3$ (magnetization)'); ax.set_ylabel(ylab)
    ax.set_title('{} landscape ({}), J={}'.format(name, field, j))
    ax.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_landscape_{}_{}_{}_j{}.png'.format(name, trans, field, j), dpi=400, bbox_inches='tight')
    return fig


def plot_overlay_density(paths, labels, j, b=0, theta=THETA, name='MAP_MEP'):
    """
    Overlay several paths (list of mean-spin arrays) in the (lambda=3, lambda=-3)
    plane, coloured by action density, over the projected flow field.
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    w, V = np.linalg.eigh(theta * 1.0)
    o = np.argsort(-w); V3, Vm3 = V[:, o][:, 0], V[:, o][:, -1]
    vmax = max(action_density(p, j, b, theta).max() for p in paths)
    fig, ax = plt.subplots(figsize=(9, 7))
    uu, ss = np.meshgrid(np.linspace(-2.9, 2.9, 21), np.linspace(-1.6, 1.6, 15))
    U, S = np.zeros_like(uu), np.zeros_like(ss)
    for p in range(uu.shape[0]):
        for c in range(uu.shape[1]):
            m = uu[p, c] * V3 + ss[p, c] * Vm3
            f = mf_flow(np.clip((m + 1) / 2, 1e-4, 1 - 1e-4), j, b, theta)
            U[p, c] = (2 * f) @ V3; S[p, c] = (2 * f) @ Vm3
    ax.quiver(uu, ss, U, S, color='lightgray', alpha=0.8)
    markers = ['o', 's', '^', 'D']
    for i, (pth, lab) in enumerate(zip(paths, labels)):
        d = action_density(pth, j, b, theta)
        sc = ax.scatter(pth @ V3, pth @ Vm3, c=d, cmap='viridis', vmin=0, vmax=vmax,
                        s=16, marker=markers[i % 4], label=lab)
    plt.colorbar(sc, ax=ax, label=r'action density $|\dot x-f|^2$')
    ax.set_xlabel(r'$\lambda=3$ (magnetization)'); ax.set_ylabel(r'$\lambda=-3$ (bipartite)')
    ax.set_title('Paths in (uniform, bipartite) plane, J={}'.format(j))
    ax.spines['right'].set_visible(False); ax.spines['top'].set_visible(False)
    ax.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_overlay_density_{}_j{}.png'.format(name, j), dpi=400, bbox_inches='tight')
    return fig


def cached_map(j, seed='lam-3', recompute=False, theta=THETA, optimizer='adam'):
    """Minimum-action path (mean spin), cached. seed: 'lam-3' | 'lam1'.

    Adam (default) with tol_stop=-1 finds the true global MAP (lambda=-3) fast from
    either seed; its loss is non-monotonic so any finite tol_stop can fire
    mid-descent. From the lambda=1 seed, Adam's momentum carries it down to a
    lower-action, more-lambda=3 trajectory in the same lambda=-3 basin (not a
    failure). Plain GD stays in the higher lambda=1 saddle -- pass optimizer='gd'
    for that distinct route.
    """
    import mean_field_necker as mf
    w, v = np.linalg.eigh(theta)                       # ascending: [:,0]=lam-3, [:,-2]=lam1
    eig = None if seed == 'diagonal' else (v[:, 0] if seed == 'lam-3' else v[:, -2])
    def fn():
        if optimizer == 'adam':
            steps, step_size, tol = 60000, 3e-3, -1
        else:
            steps, step_size, tol = 400000, 1e-5, 1e-30
        print(seed)
        _, x, _, _, _ = mf.minimum_action_path(j, 0, 0.1, theta.astype(int), numiters=500,
                                               dt=5e-3, steps=steps, tol_stop=tol,
                                               init='line', eig_dir=eig, init_noise=0,
                                               step_size=step_size, optimizer=optimizer)
        return 2 * x.detach().numpy() - 1
    return cached('map_{}_{}_j{}'.format(seed, optimizer, j), fn, recompute)


def diagonal_map(j, b=0, theta=THETA, numiters=500, dt=5e-3, noise=0.1):
    """
    Converged diagonal MAP (all nodes equal), as mean spin (numiters, n).

    L-BFGS on the scalar profile, same action as cached_map. The diagonal is
    flow-invariant, so this is the symmetric stationary path of the 8D action.
    """
    import mean_field_necker as mf
    import torch
    n = theta.shape[0]
    th = torch.tensor(theta * 1., dtype=torch.float64)
    x1, x2, _ = mf.get_unst_and_stab_fp(j, b)
    ends = torch.tensor([x1, x2], dtype=torch.float64)
    def fun(d):
        d = torch.tensor(d, requires_grad=True)
        q = torch.cat([ends[:1], d, ends[1:]])
        s = mf.action(q[:, None].repeat(1, n), j, b, noise, th, dt=dt)
        s.backward()
        return s.item(), d.grad.numpy()
    res = minimize(fun, np.linspace(x1, x2, numiters)[1:-1], jac=True, method='L-BFGS-B',
                   options=dict(maxiter=20000, ftol=1e-15, gtol=1e-10))
    q = np.concatenate([[x1], res.x, [x2]])
    return np.repeat(2 * q[:, None] - 1, n, axis=1)


def bent_map(j, b=0, theta=THETA, numiters=500, dt=5e-3, noise=0.1, eps=0.3):
    """
    Converged lambda=-3 MAP, as mean spin (numiters, n).

    Seeds the diagonal MAP with a lambda=-3 sin-bump and runs L-BFGS on the two
    sublattice profiles (x_A, x_B); the bipartite plane is flow-invariant, so this
    is exact. Below the path-space pitchfork it relaxes back to the diagonal.
    """
    import mean_field_necker as mf
    import torch
    th = torch.tensor(theta * 1., dtype=torch.float64)
    w, v = np.linalg.eigh(theta * 1.)
    sub = v[:, 0] > 0                                # sublattice A of the bipartite split
    sub_t = torch.tensor(sub)
    q = (diagonal_map(j, b, theta, numiters, dt, noise)[:, 0] + 1) / 2
    bump = eps * np.abs(v[0, 0]) * np.sin(np.pi * np.linspace(0, 1, numiters))
    ends = torch.tensor(q[[0, -1]], dtype=torch.float64)
    def fun(y):
        y = torch.tensor(y, requires_grad=True)
        xa = torch.cat([ends[:1], y[:numiters - 2], ends[1:]])
        xb = torch.cat([ends[:1], y[numiters - 2:], ends[1:]])
        s = mf.action(torch.where(sub_t[None], xa[:, None], xb[:, None]), j, b, noise, th, dt=dt)
        s.backward()
        return s.item(), y.grad.numpy()
    res = minimize(fun, np.concatenate([(q + bump)[1:-1], (q - bump)[1:-1]]), jac=True,
                   method='L-BFGS-B', options=dict(maxiter=50000, ftol=1e-16, gtol=1e-11))
    xa = np.concatenate([q[:1], res.x[:numiters - 2], q[-1:]])
    xb = np.concatenate([q[:1], res.x[numiters - 2:], q[-1:]])
    return 2 * np.where(sub[None], xa[:, None], xb[:, None]) - 1


def diagonal_bend_eig(j, v, b=0, theta=THETA, numiters=500, dt=5e-3, noise=0.1):
    """Lowest eigenvalue of the action Hessian at the diagonal MAP w.r.t. bends a(t)*v."""
    import mean_field_necker as mf
    import torch
    th = torch.tensor(theta * 1., dtype=torch.float64)
    d = torch.tensor((diagonal_map(j, b, theta, numiters, dt, noise)[:, 0] + 1) / 2)
    vt, zero = torch.tensor(v), torch.zeros(1, dtype=torch.float64)
    def s_bend(a):
        a = torch.cat([zero, a, zero])                   # endpoints stay at the wells
        return mf.action(d[:, None] + a[:, None] * vt[None], j, b, noise, th, dt=dt)
    h = torch.autograd.functional.hessian(s_bend, torch.zeros(numiters - 2, dtype=torch.float64))
    return np.linalg.eigvalsh(h.numpy())[0]


def path_hessian_eigs(m, j, b=0, theta=THETA, dt=5e-3, noise=0.1):
    """
    Full (all nodes) action Hessian at a mean-spin path m (numiters, n). Returns, per
    eigenmode group (lambda=3,-3,1,-1), the lowest eigenvalue whose eigenvector that
    group dominates, and |grad S| (~0 only if m is a stationary path).
    """
    import mean_field_necker as mf
    import torch
    n = theta.shape[0]
    th = torch.tensor(theta * 1., dtype=torch.float64)
    w, v = np.linalg.eigh(theta * 1.)
    q = torch.tensor((m + 1) / 2, dtype=torch.float64)
    def s_full(x):
        return mf.action(torch.cat([q[:1], x.reshape(-1, n), q[-1:]]), j, b, noise, th, dt=dt)
    x = q[1:-1].reshape(-1).clone().requires_grad_(True)
    grad = torch.autograd.grad(s_full(x), x)[0].norm().item()
    h = torch.autograd.functional.hessian(s_full, q[1:-1].reshape(-1), vectorize=True).numpy()
    ev, evec = np.linalg.eigh(h)
    wts = ((evec.reshape(-1, n, len(ev)).transpose(0, 2, 1) @ v) ** 2).sum(0)   # (n_eig, n)
    mode = np.round(w[np.argmax(wts, 1)]).astype(int)
    return {k: ev[mode == k].min() for k in (3, -3, 1, -1)}, grad


def cached_bent_map(j, numiters=500, theta=THETA, recompute=False):
    """bent_map (lambda=-3 MAP, mean spin), saved to / loaded from DATA_FOLDER."""
    return cached('bentmap_j{}_n{}'.format(j, numiters),
                  lambda: bent_map(j, theta=theta, numiters=numiters), recompute)


def plot_path_stability(js=np.arange(0.4, 2.01, 0.05), b=0, theta=THETA, numiters=500,
                        dt=5e-3, noise=0.1, recompute=False):
    """
    Path-space stability vs J of the diagonal MAP (left) and of the re-optimized
    lambda=-3 MAP (right).

    Left: lowest eigenvalue of the action Hessian w.r.t. bends a(t)*v, one block
    per eigenvector v of theta (lambda=-3, 1, -1); by symmetry the blocks decouple.
    Negative -> the diagonal is an action saddle and the MAP bends into v.
    Right: full (all nodes) Hessian at the lambda=-3 MAP; per eigenmode group, the
    lowest eigenvalue whose eigenvector that group dominates. All positive -> minimum.
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    w, v = np.linalg.eigh(theta * 1.)                # ascending: [:,0]=lam-3, [:,1]=lam-1, [:,-2]=lam1
    blocks = {-3: v[:, 0], 1: v[:, -2], -1: v[:, 1]}  # any vector of a degenerate block gives the same Hessian
    eigs = {k: [] for k in blocks}
    eigs_ref = {k: [] for k in (3, -3, 1, -1)}
    for j in tqdm(js):
        for k, vk in blocks.items():
            eigs[k].append(diagonal_bend_eig(j, vk, b, theta, numiters, dt, noise))
        e, g = path_hessian_eigs(cached_bent_map(j, numiters, theta, recompute), j, b, theta, dt, noise)
        for k in eigs_ref:
            eigs_ref[k].append(e[k])
    colors = {3: 'gray', -3: 'firebrick', 1: 'royalblue', -1: 'seagreen'}
    fig, ax = plt.subplots(ncols=2, figsize=(12, 4.5), sharey=True)
    for a in ax:
        a.spines['right'].set_visible(False)
        a.spines['top'].set_visible(False)
        a.axhline(0, color='gray', ls='--', alpha=0.6)
        a.set_xlabel('J')
    for k in blocks:
        ax[0].plot(js, eigs[k], color=colors[k], lw=2.5, label=r'$\lambda={}$'.format(k))
    for k in eigs_ref:
        ax[1].plot(js, eigs_ref[k], color=colors[k], lw=2.5, label=r'$\lambda={}$'.format(k))
    ax[0].set_ylabel('lowest Hessian eigenvalue')
    ax[0].set_title('Diagonal MAP, T = {}'.format(numiters * dt))
    ax[1].set_title(r'Re-optimized $\lambda$=-3 MAP')
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_path_stability_T{}.png'.format(numiters * dt), dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_path_stability_T{}.pdf'.format(numiters * dt), dpi=400, bbox_inches='tight')
    return js, eigs, eigs_ref


def plot_pitchfork(js=np.round(np.arange(0.4, 2.01, 0.05), 2), Ts=(2.5, 10), theta=THETA,
                   dt=5e-3, recompute=False):
    """
    Path-space pitchfork of the MF MAP vs J.

    Left: bend of the lambda=-3 MAP = peak over the path of |m @ v_-3|, where
    m @ v_-3 = sqrt(2)*(mu_A - mu_B) (mu_A, mu_B: mean spin of each sublattice);
    one curve per path duration T, drawn with both signs (mirror pair). The diagonal
    is solid where it is the minimum and dashed where it is an action saddle.
    Right: lowest lambda=-3 Hessian eigenvalue at the diagonal and at the lambda=-3
    MAP, for T = Ts[0].
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    w, v = np.linalg.eigh(theta * 1.)
    tag = 'J{}-{}'.format(js[0], js[-1])
    n0 = int(round(Ts[0] / dt))
    bends = {}
    for T in Ts:
        n = int(round(T / dt))
        bends[T] = cached('pitchfork_bend_T{}_{}'.format(T, tag), lambda: np.array(
            [np.abs(cached_bent_map(j, n, theta, recompute) @ v[:, 0]).max() for j in tqdm(js)]), recompute)
    eig_diag = cached('pitchfork_eigdiag_T{}_{}'.format(Ts[0], tag), lambda: np.array(
        [diagonal_bend_eig(j, v[:, 0], theta=theta, numiters=n0) for j in tqdm(js)]), recompute)
    eig_bent = cached('pitchfork_eigbent_T{}_{}'.format(Ts[0], tag), lambda: np.array(
        [path_hessian_eigs(cached_bent_map(j, n0, theta), j, theta=theta)[0][-3] for j in tqdm(js)]), recompute)
    colors = ['firebrick', 'darkorange', 'purple']
    fig, ax = plt.subplots(ncols=2, figsize=(12, 4.8))
    for a in ax:
        a.spines['right'].set_visible(False)
        a.spines['top'].set_visible(False)
        a.set_xlabel('J')
    for T, c in zip(Ts, colors):
        ax[0].plot(js, bends[T], color=c, lw=2.5, label=r'$\lambda$=-3 MAP, T = {}'.format(T))
        ax[0].plot(js, -bends[T], color=c, lw=2.5)
    sad = eig_diag < 0
    ax[0].plot(js[~sad], 0 * js[~sad], color='k', lw=2.5, label='diagonal (minimum)')
    ax[0].plot(js[sad], 0 * js[sad], color='k', lw=2.5, ls='--', label='diagonal (saddle)')
    ax[0].set_ylabel(r'bend, peak $|\lambda$=-3 projection$|$')
    ax[0].set_title('Path-space pitchfork')
    ax[0].legend(frameon=False, fontsize=11)
    ax[1].plot(js, eig_diag, color='k', lw=2.5, label='diagonal')
    ax[1].plot(js, eig_bent, color='firebrick', lw=2.5, label=r'$\lambda$=-3 MAP')
    ax[1].axhline(0, color='gray', ls='--', alpha=0.6)
    ax[1].set_ylabel(r'lowest $\lambda$=-3 Hessian eigenvalue')
    ax[1].set_title('Stability of each path, T = {}'.format(Ts[0]))
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_pitchfork.png', dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_pitchfork.pdf', dpi=400, bbox_inches='tight')
    return fig


def crossing_time(mu, a=0.5, c=None):
    """Samples between the last mu < -a before index c and the first mu > a after it."""
    c = len(mu) // 2 if c is None else c
    lo, hi = np.where(mu[:c] < -a)[0], np.where(mu[c:] > a)[0]
    return c + hi[0] - lo[-1] if len(lo) and len(hi) else np.nan


def plot_onset_vs_T(Ts=(0.75, 1, 1.25, 1.5, 2, 2.5, 5, 10), j_ref=2.0, js_sim=(1.0, 1.2, 1.4, 2.0),
                    theta=THETA, dt=5e-3, dt_sim=0.2, recompute=False):
    """
    Left: onset J*(T) of the lambda=-3 pitchfork (where the diagonal's lambda=-3
    Hessian eigenvalue crosses 0) vs path duration T (tau units).
    Right: time the diagonal MAP at j_ref takes from mu=-0.5 to +0.5, vs T, against
    the same crossing time in the MF simulations (cached_mf at js_sim; median, IQR).
    dt_sim: simulation sample in tau units (dt=0.01, tau=0.05).
    """
    from scipy.optimize import brentq
    os.makedirs(SV_FOLDER, exist_ok=True)
    w, v = np.linalg.eigh(theta * 1.)
    tag = 'T{}-{}'.format(Ts[0], Ts[-1])
    def onset(T):
        n = int(round(T / dt))
        f = lambda j: diagonal_bend_eig(j, v[:, 0], theta=theta, numiters=n)
        return brentq(f, 0.8, 3.0, xtol=2e-3) if f(0.8) * f(3.0) < 0 else np.nan
    jstar = cached('onset_jstar_{}'.format(tag), lambda: np.array([onset(T) for T in tqdm(Ts)]), recompute)
    def map_cross(T):
        mu = -diagonal_map(j_ref, theta=theta, numiters=int(round(T / dt))).mean(1)   # 0 -> 1
        return crossing_time(mu, c=np.argmin(np.abs(mu))) * dt
    t_map = cached('onset_tmap_j{}_{}'.format(j_ref, tag), lambda: np.array([map_cross(T) for T in Ts]), recompute)
    t_sim = np.concatenate([[crossing_time(moving_average(x.mean(1), 5)) * dt_sim for x in cached_mf(j)]
                            for j in js_sim])
    q25, q50, q75 = np.nanpercentile(t_sim, [25, 50, 75])
    fig, ax = plt.subplots(ncols=2, figsize=(12, 4.8))
    for a in ax:
        a.spines['right'].set_visible(False)
        a.spines['top'].set_visible(False)
        a.set_xscale('log')
        a.set_xlabel(r'path duration T ($\tau$)')
    top = np.nanmax(jstar) + 0.2
    ax[0].plot(Ts, jstar, 'o-', color='firebrick', lw=2.5)
    ax[0].fill_between(Ts, 0.9, jstar, color='gray', alpha=0.15)
    ax[0].fill_between(Ts, jstar, top, color='firebrick', alpha=0.1)
    ax[0].text(Ts[-3], 0.98, 'diagonal is the MAP', fontsize=13)
    ax[0].text(Ts[-3], top - 0.15, r'$\lambda$=-3 bend', fontsize=13, color='firebrick')
    ax[0].set_ylim(0.9, top)
    ax[0].set_ylabel('onset J*')
    ax[0].set_title('Onset vs path duration')
    ax[1].plot(Ts, t_map, 'o-', color='k', lw=2.5, label=r'diagonal MAP, J = {}'.format(j_ref))
    ax[1].axhspan(q25, q75, color='royalblue', alpha=0.2, label='simulations (IQR)')
    ax[1].axhline(q50, color='royalblue', lw=2, label='simulations (median)')
    ax[1].set_ylabel(r'time from $\mu$=-0.5 to +0.5 ($\tau$)')
    ax[1].set_title('Switch duration: MAP vs simulations')
    ax[1].legend(frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_onset_vs_T.png', dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_onset_vs_T.pdf', dpi=400, bbox_inches='tight')
    return fig


def side_rms(windows, v, mus, escape, hw=0.05):
    """
    RMS across switches of the projection m @ v, at each mu = -x (escape: before
    the switch centre) or +x (arrival: after it), for x in mus; window half-width hw.
    """
    c = windows.shape[1] // 2
    m = (windows[:, :c] if escape else windows[:, c:]).reshape(-1, windows.shape[2])
    mu, p = m.mean(1), m @ v
    sgn = -1 if escape else 1
    return np.array([np.sqrt((p[np.abs(mu - sgn * x) < hw] ** 2).mean()) for x in mus])


def plot_sims_vs_map(js=(0.6, 0.8, 1.0, 1.1, 1.2, 1.3, 1.4, 2.0), js_show=(0.6, 1.2, 2.0), mu0=0.35,
                     T=10, n_boot=200, theta=THETA, dt=5e-3, recompute=False,
                     idx=0):
    """
    Do the simulated MF 0->1 switches bend into lambda=-3 like the MAP?

    s = m @ v_-3 per sample. The bend's sign is random per switch (A or B leads), so
    use RMS(s) = sqrt(mean s^2) over all samples at a given mu. If a switch is the
    MAP plus independent noise, mean s^2 = b_MAP(mu)^2 + noise variance. The MAP
    bends only on the escape side, so the arrival side gives the noise variance.
    Panels (js_show): escape RMS, arrival RMS, and the MAP prediction
    sqrt(arrival^2 + b_MAP^2). Last panel: bend estimate sqrt(escape^2 - arrival^2)
    at mu = -mu0 (bootstrap 95% CI over switches) vs b_MAP(-mu0) (MAP of duration T).
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    idx_to_lam = {0: '-3', 1: '-1', 2: '-1', 3: '-1', 4: '1',
                  5: '1', 6: '1', 7: '3', -1: '3', -2: '1'}
    w, v = np.linalg.eigh(theta * 1.)
    v3 = v[:, idx]
    mus = np.arange(0.05, 0.96, 0.05)
    def map_bend(j, x):
        m = -cached_bent_map(j, int(round(T / dt)), theta, recompute)   # sign flip: 0 -> 1 escape
        c = np.argmin(np.abs(m.mean(1)))
        mu, s = -m[:c].mean(1), np.abs(m[:c] @ v3)                     # escape side, |mu| decreasing
        return np.interp(x, mu[::-1], s[::-1])
    def bend_boot(j):
        rng = np.random.default_rng(0)
        win = cached_mf(j)
        out = []
        for _ in range(n_boot):
            wb = win[rng.integers(0, len(win), len(win))]
            x = side_rms(wb, v3, [mu0], True, 0.1)[0] ** 2 - side_rms(wb, v3, [mu0], False, 0.1)[0] ** 2
            out.append(np.sign(x) * np.sqrt(abs(x)))
        return np.percentile(out, [2.5, 50, 97.5])
    est = cached('simbend_mu{}_J{}-{}'.format(mu0, js[0], js[-1]),
                 lambda: np.array([bend_boot(j) for j in tqdm(js)]), recompute)   # (len(js), 3)
    b_map = np.array([map_bend(j, mu0) for j in js])
    fig, ax = plt.subplots(ncols=len(js_show) + 1, figsize=(5 * (len(js_show) + 1), 4.6))
    for a in ax:
        a.spines['right'].set_visible(False)
        a.spines['top'].set_visible(False)
    for a, j in zip(ax, js_show):
        win = cached_mf(j)
        esc, arr = side_rms(win, v3, mus, True), side_rms(win, v3, mus, False)
        a.plot(mus, esc, color='firebrick', lw=2.5, label='sims, escape side')
        a.plot(mus, arr, color='gray', lw=2.5, label='sims, arrival side')
        a.plot(mus, np.sqrt(arr ** 2 + map_bend(j, mus) ** 2), color='firebrick', ls='--', lw=2,
               label='prediction: arrival + MAP bend')
        a.set_xlabel(r'distance from crossing $|\mu|$')
        a.set_title('J = {}'.format(j))
    ax[0].set_ylabel(f'RMS of eig={idx_to_lam[idx]} projection')
    ax[0].legend(frameon=False, fontsize=11)
    ax[-1].errorbar(js, est[:, 1], yerr=[est[:, 1] - est[:, 0], est[:, 2] - est[:, 1]], fmt='o-',
                    color='firebrick', lw=2.5, capsize=4, label='simulations')
    ax[-1].plot(js, b_map, 's-', color='k', lw=2.5, label='MAP (T = {})'.format(T))
    ax[-1].axhline(0, color='gray', ls='--', alpha=0.6)
    ax[-1].set_xlabel('J')
    ax[-1].set_ylabel(r'bend at $\mu$ = -{}'.format(mu0))
    ax[-1].set_title('Bend: simulations vs MAP')
    ax[-1].legend(frameon=False, fontsize=11)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_sims_vs_map.png', dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_sims_vs_map.pdf', dpi=400, bbox_inches='tight')
    return fig


def energy_density(m, theta=THETA):
    """Naive mean-field energy -0.5 m^T theta m at each point of a mean-spin path."""
    return -0.5 * np.einsum('ti,ij,tj->t', m, theta, m)


def resample_arc(m, n):
    """Resample a mean-spin path to n points uniform in arc length."""
    d = np.sqrt((np.diff(m, axis=0) ** 2).sum(1)); s = np.concatenate([[0], np.cumsum(d)])
    if s[-1] == 0:
        return np.repeat(m[:1], n, axis=0)
    s = s / s[-1]; g = np.linspace(0, 1, n)
    return np.array([np.interp(g, s, m[:, i]) for i in range(m.shape[1])]).T


def plot_action_vs_time(paths, labels, j, b=0, theta=THETA, name='actiontime', dts=5e-3,
                        noise=0.1, cost='action', resample=None):
    """
    Cost of each trajectory over (per-duration normalized) time and cumulated.
    cost='action' -> Freidlin-Wentzell density |qdot - f|^2/(2 sigma^2); cost='energy' -> MF energy
    -0.5 m^T theta m. resample=None keeps each path's own points and dt (good when the paths share a
    timing, e.g. the optimiser MAPs); resample=N puts every path on a common clock (N points uniform
    in arc length) -- needed when mixing optimiser-timed and flow-timed (MEP, heteroclinic) paths,
    whose native timings are not comparable. The time axis is normalized to each path's duration.
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    colors = ['firebrick', 'royalblue', 'navy', 'orange', 'purple', 'seagreen']
    if np.isscalar(dts):
        dts = [dts] * len(paths)
    tag = 'S' if cost == 'action' else r'$\int$E'
    yi = (r'action density $|\dot q-f|^2/2\sigma^2$' if cost == 'action'
          else r'energy $-\frac{1}{2} m^\top\theta m$')
    yc = r'cumulative action $S(t)$' if cost == 'action' else r'cumulative $\int E\,dt$'
    fig, ax = plt.subplots(ncols=2, figsize=(14, 5))
    for i, (p, lab, pdt) in enumerate(zip(paths, labels, dts)):
        if resample:
            p = resample_arc(p, resample)
        d = energy_density(p, theta) if cost == 'energy' else action_density(p, j, b, theta, pdt) / (2 * noise ** 2)
        tn = np.linspace(0, 1, len(p))
        ax[0].plot(tn, d, color=colors[i % 6], lw=2, label='{} ({}={:.1f})'.format(lab, tag, d.sum() * pdt))
        ax[1].plot(tn, np.cumsum(d) * pdt, color=colors[i % 6], lw=2, label=lab)
    ax[0].set_ylabel(yi); ax[0].set_title('instantaneous {}, J={}'.format(cost, j))
    ax[1].set_ylabel(yc); ax[1].set_title('cumulative {}, J={}'.format(cost, j))
    for a in ax:
        a.set_xlabel('time (normalized to each duration)')
        a.spines['right'].set_visible(False); a.spines['top'].set_visible(False)
    ax[0].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_{}_j{}.png'.format(name, j), dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_{}_j{}.pdf'.format(name, j), dpi=400, bbox_inches='tight')
    return fig


def plot_cost_comparison(j, cost='action', face=(0, 0, 0, 0, 1, 1, 1, 1), theta=THETA,
                         recompute=False, with_sim=False):
    """
    Cost (action or energy) over time and cumulated for the deterministic routes: MAP from two seeds
    (both GD, for smooth paths), the uniform MEP, and the face heteroclinic (if J > 1). with_sim
    appends the aligned mean simulated switch (needs cached_mf at this J).
    """
    paths = [cached_map(j, 'lam-3', recompute, theta, optimizer='gd'),   # GD -> smooth path (no Adam jitter)
             cached_map(j, 'lam1', recompute, theta, optimizer='gd'),
             mf_mep(j, theta=theta, uniform=True)]
    labels = [r'MAP $\lambda$=-3', r'MAP $\lambda$=1', 'MEP']
    het = nucleation_chain(j, face, theta)
    if het is not None:
        paths.append(het); labels.append('heteroclinic')
    if with_sim:
        paths.append(mean_aligned_switch(cached_mf(j), theta)); labels.append('sim (avg)')
    return plot_action_vs_time(paths, labels, j, theta=theta, cost=cost, dts=5e-3,
                               resample=600, name='cost_' + cost)


def plot_phase_grid(j=2.0, b=0, theta=THETA, path=None, name='MAP'):
    """
    Phase portraits of a path for every pair of eigenvalue directions, in a
    grid, over the projected flow field. Diagonal cells show each mode vs path
    index. `path` is mean spin (numiters, n); defaults to the action MAP.
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    evals, evecs = np.linalg.eigh(theta * 1.0)
    srt = np.argsort(-evals)
    evals, evecs = evals[srt], evecs[:, srt]
    reps = [0, 1, 4, 7]                                   # lambda = 3, 1, -1, -3
    labs = [int(round(evals[r])) for r in reps]
    rng = {3: 2.9, 1: 1.6, -1: 1.6, -3: 1.6}
    mp = mf_map(j, b=b, theta=theta) if path is None else path
    proj = mp @ evecs                                    # (numiters, 8)
    n = len(reps)
    fig, ax = plt.subplots(n, n, figsize=(13, 13))
    for a in range(n):
        for c in range(n):
            axc = ax[a, c]
            axc.spines['right'].set_visible(False)
            axc.spines['top'].set_visible(False)
            vi, vj = evecs[:, reps[c]], evecs[:, reps[a]]   # x = col mode, y = row mode
            if a == c:
                yv = proj[:, reps[a]]
                axc.plot(np.arange(len(mp)), yv, color='firebrick', lw=2)
                if yv.max() - yv.min() < 2e-3:        # flatten 1e-16 noise
                    c0 = 0.5 * (yv.max() + yv.min())
                    axc.set_ylim(c0 - 1e-3, c0 + 1e-3)
                axc.set_ylabel(r'$\lambda={}$'.format(labs[a]))
                axc.set_xlabel('path index')
                continue
            xs = np.linspace(-rng[labs[c]], rng[labs[c]], 15)
            ys = np.linspace(-rng[labs[a]], rng[labs[a]], 13)
            XX, YY = np.meshgrid(xs, ys)
            U, W = np.zeros_like(XX), np.zeros_like(YY)
            for p in range(XX.shape[0]):
                for qd in range(XX.shape[1]):
                    m = XX[p, qd] * vi + YY[p, qd] * vj
                    f = mf_flow(np.clip((m + 1) / 2, 1e-4, 1 - 1e-4), j, b, theta)
                    U[p, qd] = (2 * f) @ vi
                    W[p, qd] = (2 * f) @ vj
            axc.quiver(XX, YY, U, W, color='gray', alpha=0.5)
            axc.plot(proj[:, reps[c]], proj[:, reps[a]], color='firebrick', lw=2.5)
            axc.set_xlabel(r'$\lambda={}$'.format(labs[c]))
            axc.set_ylabel(r'$\lambda={}$'.format(labs[a]))
    fig.suptitle('{} phase portraits, J = {}'.format(name, j), y=1.0)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_phase_grid_{}_j{}.png'.format(name, j), dpi=350, bbox_inches='tight')
    return fig


def plot_eigen_traces(j=1.2, theta=THETA, n_show=80, smooth_mf=None):
    """
    Per-eigendirection switch traces, MF vs Gibbs. Rows = eigenvalue groups
    (3, 1, -1, -3); faint lines are single switches, bold is the mean of the
    projection magnitude (norm for the 3-fold groups, |.| for lambda=+-3).
    smooth_mf: moving-average window (samples) for the MF switches; None = raw.
    Smoothing hides the stiff, fast modes (lambda=-1, -3) and keeps only lambda=1.
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    evals, evecs = np.linalg.eigh(theta * 1.0)
    srt = np.argsort(-evals)
    evals, evecs = evals[srt], evecs[:, srt]
    groups = [('$\\lambda=3$', [0], 'signed'), ('$\\lambda=1$', [1, 2, 3], 'norm'),
              ('$\\lambda=-1$', [4, 5, 6], 'norm'), ('$\\lambda=-3$', [7], 'abs')]
    mw = smooth_time(np.load(DATA_FOLDER + 'mf_j{}_n0.3_tau0.05.npy'.format(j)), smooth_mf)
    gw = cached('gibbs_j{}'.format(j), lambda: gibbs_switches(j, theta=theta))
    fig, ax = plt.subplots(4, 2, figsize=(11, 13), sharex=True)
    for col, (w, name, mc) in enumerate([(mw, 'MF', 'firebrick'), (gw, 'Gibbs', 'k')]):
        sel = np.random.choice(len(w), min(n_show, len(w)), replace=False)
        T = w.shape[1]
        t = np.arange(T) - T // 2
        for row, (lab, idx, mode) in enumerate(groups):
            tr_all = []
            for s in sel:
                p = w[s] @ evecs[:, idx]
                tr = (np.linalg.norm(p, axis=1) if mode == 'norm'
                      else (np.abs(p[:, 0]) if mode == 'abs' else p[:, 0]))
                ax[row, col].plot(t, tr, color='gray', alpha=0.15, lw=0.6)
                tr_all.append(tr)
            ax[row, col].plot(t, np.mean(tr_all, axis=0), color=mc, lw=2.2)
            ax[row, col].spines['right'].set_visible(False)
            ax[row, col].spines['top'].set_visible(False)
            ax[row, col].set_ylabel(lab)
            if row == 0:
                ax[row, col].set_title('{}, J = {}'.format(name, j))
        ax[3, col].set_xlabel('Samples from switch')
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_eigen_traces_j{}.png'.format(j), dpi=400, bbox_inches='tight')
    return fig


def plot_transitions(j_list=(0.6, 1.3), b=0, theta=THETA, recompute=False):
    """Main driver: figures A (||nu|| vs mu), B (F vs mu), C (hist), D (modes)."""
    os.makedirs(SV_FOLDER, exist_ok=True)
    v_uni, v_face = face_eigvects(theta)
    colors = {'gibbs': 'k', 'mf': 'firebrick', 'map': 'royalblue'}

    figA, axA = plt.subplots(ncols=len(j_list), figsize=(5 * len(j_list), 4.5))
    figB, axB = plt.subplots(ncols=len(j_list), figsize=(5 * len(j_list), 4.5))
    figC, axC = plt.subplots(ncols=len(j_list), figsize=(5 * len(j_list), 4.5))
    figD, axD = plt.subplots(ncols=len(j_list), figsize=(5 * len(j_list), 4.5))
    for a in list(axA) + list(axB) + list(axC) + list(axD):
        a.spines['right'].set_visible(False)
        a.spines['top'].set_visible(False)

    for col, j in enumerate(j_list):
        gw = cached('gibbs_j{}'.format(j), lambda: gibbs_switches(j, b=b, theta=theta), recompute)
        mw = cached('mf_j{}'.format(j), lambda: mf_switches(j, b=b, theta=theta), recompute)
        mp = cached('map_j{}'.format(j), lambda: mf_map(j, b=b, theta=theta), recompute)
        print('J={}: gibbs switches={}, mf switches={}'.format(j, len(gw), len(mw)))

        # --- Fig A: ||nu|| vs mu
        for w, key in [(gw, 'gibbs'), (mw, 'mf')]:
            if len(w):
                m = np.concatenate(list(w))
                mu = np.mean(m, axis=1)
                axA[col].scatter(mu, projections(m, v_face)[1], s=2, alpha=0.05,
                                 color=colors[key], label=key)
        mu_map = np.mean(mp, axis=1)
        axA[col].plot(mu_map, projections(mp, v_face)[1], color=colors['map'],
                      lw=2.5, label='MF MAP')
        axA[col].set_title('J = ' + str(j))
        axA[col].set_xlabel(r'Magnetization $\mu$')
        axA[col].set_ylabel(r'$\|\nu\|$ ($\lambda=1$ projection)')

        # --- Fig B: F vs mu
        for w, key in [(gw, 'gibbs'), (mw, 'mf')]:
            if len(w):
                c, f = bin_metric(w, theta, v_face, metric='F')
                axB[col].plot(c, f, color=colors[key], marker='o', ms=4, label=key)
        axB[col].plot(mu_map, frustration(mp, theta), color=colors['map'],
                      lw=2.5, label='MF MAP')
        axB[col].axhline(6, color='gray', ls=':', alpha=0.6)
        axB[col].axhline(4, color='gray', ls='--', alpha=0.6)
        axB[col].set_title('J = ' + str(j))
        axB[col].set_xlabel(r'Magnetization $\mu$')
        axB[col].set_ylabel(r'Frustration $F$')

        # --- Fig C: histogram of F at mu=0 crossing
        for w, key in [(gw, 'gibbs'), (mw, 'mf')]:
            if len(w):
                axC[col].hist(crossing_metric(w, theta, v_face, metric='F'),
                              bins=np.linspace(2, 8, 25), density=True, alpha=0.5,
                              color=colors[key], label=key)
        axC[col].axvline(6, color='gray', ls=':', alpha=0.6)
        axC[col].axvline(4, color='gray', ls='--', alpha=0.6)
        axC[col].set_title('J = ' + str(j))
        axC[col].set_xlabel(r'Frustration $F$ at $\mu=0$')
        axC[col].set_ylabel('Density')

        # --- Fig D: MF per-mode lambda=1 projections vs time from switch
        if len(mw):
            sb = mw.shape[1] // 2
            t = (np.arange(mw.shape[1]) - sb) * 1e-3
            mode_colors = ['darkorange', 'seagreen', 'purple']
            for jump in mw:
                proj, _ = projections(jump, v_face)        # (T, 3)
                sign = np.sign(proj[np.argmax(np.abs(proj).sum(1))])  # align leading sign
                for k in range(3):
                    axD[col].plot(t, proj[:, k] * sign[k], color=mode_colors[k],
                                  alpha=0.15)
            axD[col].set_title('J = ' + str(j))
            axD[col].set_xlabel('Time from switch (s)')
            axD[col].set_ylabel(r'$\lambda=1$ projection')

    axA[0].legend(markerscale=4, framealpha=1)
    axB[0].legend()
    axC[0].legend()
    for fig, name in [(figA, 'figA_norm_vs_mu'), (figB, 'figB_frustration_vs_mu'),
                      (figC, 'figC_crossing_hist'), (figD, 'figD_mf_modes')]:
        fig.tight_layout()
        fig.savefig(SV_FOLDER + name + '.png', dpi=400, bbox_inches='tight')
        fig.savefig(SV_FOLDER + name + '.pdf', dpi=400, bbox_inches='tight')
    return figA, figB, figC, figD


def hmc_paths(j, sigma, n_paths=480, T=12, dt=0.02, n_iter=4600, seed=1,
              theta=THETA, recompute=False):
    """
    Path-space HMC ensemble of mean-field transition paths at noise sigma.

    Samples bridges of the mean-field SDE dx = (tanh(J theta x) - x) dt + sigma dW,
    pinned from the all-down to the all-up well, by Hamiltonian Monte Carlo on the
    Onsager-Machlup action with a Fourier (DST) mass matrix. Seeded from the zero-noise
    lambda=-3 MAP (cached_bent_map), so low-sigma ensembles resolve the bend. Returns
    (n_paths, T/dt - 1, n_nodes) in mean-spin units, cached as full_J{j}_s{sigma}_r{seed}.
    Direct SDE switches (cached_mf) are too rare below sigma ~ 0.3; hence the bridges.
    """
    from scipy.fft import dst, idst

    def fn():
        A = theta * 1.0; nn = A.shape[0]; n = int(round(T / dt))
        seed_map = cached_bent_map(j, theta=theta)              # (numiters, n_nodes)
        xs = np.abs(seed_map).max()
        idx = np.linspace(0, len(seed_map) - 1, n - 1)
        base = np.array([np.interp(idx, np.arange(len(seed_map)), seed_map[:, k])
                         for k in range(nn)]).T                 # (n-1, n_nodes)
        rng = np.random.default_rng(int(1000 * j + 100 * sigma) + 77 * seed)
        C = n_paths; sm = 2 * sigma
        X = np.repeat(base[None], C, 0)
        e0 = np.full((C, 1, nn), -xs); e1 = -e0
        lam = (dt / sm ** 2) * ((2 - 2 * np.cos(np.pi * np.arange(1, n) / n)) / dt ** 2 + 4.)
        mass = lambda v, p: idst(dst(v, 1, axis=1, norm='ortho') * lam[None, :, None] ** p,
                                 1, axis=1, norm='ortho')

        def energy(X):
            Z = np.concatenate([e0, X, e1], 1); h = np.tanh(j * Z[:, :-1] @ A)
            r = np.diff(Z, axis=1) / dt - h + Z[:, :-1]
            G = np.zeros_like(Z); G[:, 1:] += r
            G[:, :-1] += -r + dt * r - dt * j * ((1 - h * h) * r) @ A
            return .5 * dt * (r ** 2).sum((1, 2)) / sm ** 2, G[:, 1:-1] / sm ** 2

        u, Gr = energy(X); eps = .25
        for it in range(n_iter):
            P = mass(rng.normal(size=X.shape), .5)
            K = .5 * (P * mass(P, -1)).sum((1, 2)); Y = X; Gy = Gr; Q = P
            for _ in range(rng.integers(4, 12)):
                Q = Q - .5 * eps * Gy; Y = Y + eps * mass(Q, -1); v, Gy = energy(Y)
                Q = Q - .5 * eps * Gy
            ok = np.log(rng.random(C)) < u + K - v - .5 * (Q * mass(Q, -1)).sum((1, 2))
            X = np.where(ok[:, None, None], Y, X); Gr = np.where(ok[:, None, None], Gy, Gr)
            u = np.where(ok, v, u)
            if it < 600:
                eps *= 1.03 if ok.mean() > .75 else .97
        return X.astype('f4')
    return cached('full_J{:g}_s{:g}_r{}'.format(j, sigma, seed), fn, recompute)


def plot_switch_eigengrid(j=2.0, sigma=0.1, dt=0.02, n_show=40, theta=THETA):
    """
    Switches in every eigendirection: 4x4 grid of sampled paths plus the
    RMS-projection-per-eigenvector panel, at noise sigma.

    Loads the sampled ensemble (full_J{j}_s{sigma}_r*.npy, mean spin, (N, T, n)); mu is
    the mean spin and the crossing is the last mu < 0. Diagonal cells: each eigenmode
    (lambda=3, 1, -1, -3) vs time from crossing. Lower triangle: the (col, row) eigenplane
    of each path, climb (before crossing, red) / descent (after, orange), over the squared
    mean-field drift, with the zero-noise lambda=-3 MAP (cached_bent_map, black). Large
    panel: RMS projection of each eigengroup vs mu (climb < 0 < descent) -- the bend is
    the lambda=-3 peak on the climb side, with lambda=1 small until the descent.
    """
    from matplotlib.lines import Line2D
    os.makedirs(SV_FOLDER, exist_ok=True)
    pre = 'full_J{:g}_s{:g}_r'.format(j, sigma)
    paths = np.concatenate([np.load(DATA_FOLDER + f) for f in sorted(os.listdir(DATA_FOLDER))
                            if f.startswith(pre)])
    w, V = np.linalg.eigh(theta * 1.0); o = np.argsort(-w); V = V[:, o]
    reps = [0, 1, 4, 7]; groups = [[0], [1, 2, 3], [4, 5, 6], [7]]
    labs = [3, 1, -1, -3]; lim = [3.05, 1.4, 1.4, 1.4]
    P = paths @ V                                           # (N, T, n)
    mu = paths.mean(2); n_t = paths.shape[1]; t = np.arange(n_t)
    k0 = np.array([np.where(m < 0)[0][-1] for m in mu])
    climb = t[None] <= k0[:, None]
    mp = cached_bent_map(j, theta=theta); mu_ref = mp.mean(1); ref3 = np.abs(mp @ V[:, 7])

    cen = np.arange(-.9, .91, .1); rms = np.zeros((4, len(cen)))
    for i, c in enumerate(cen):
        side = climb if c < -1e-9 else (~climb if c > 1e-9 else np.ones_like(climb))
        sel = (np.abs(mu - c) < .05) & side
        for g, ix in enumerate(groups):
            rms[g, i] = np.sqrt((P[sel][:, ix] ** 2).mean())

    def drift(x, y, vx, vy):                               # |tanh(J theta m) - m| over a plane
        m = x[..., None] * vx + y[..., None] * vy
        return np.sqrt(((np.tanh(j * m @ theta) - m) ** 2).sum(-1))

    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False})
    rng = np.random.default_rng(0); sel = rng.permutation(len(paths))[:n_show]
    c1, c2 = '#ff5a4d', '#ffb000'
    fig, ax = plt.subplots(4, 4, figsize=(15, 14))
    for i in range(4):
        for k in range(4):
            B = ax[i, k]
            if i == k:
                for q in sel:
                    B.plot((t - k0[q]) * dt, P[q, :, reps[i]], lw=.6, alpha=.35, color='gray')
                B.set_xlim(-4, 4); B.set_ylim(-lim[i], lim[i]); B.axvline(0, color='k', lw=.7, ls=':')
                B.set_xlabel(r'time from crossing ($\tau$)'); B.set_ylabel(r'$\lambda=%d$' % labs[i])
            elif i > k:
                x, y = np.meshgrid(np.linspace(-lim[k], lim[k], 70), np.linspace(-lim[i], lim[i], 70))
                B.contourf(x, y, drift(x, y, V[:, reps[k]], V[:, reps[i]]), levels=22, cmap='Blues_r')
                for q in sel:
                    g = k0[q]
                    B.plot(P[q, :g + 1, reps[k]], P[q, :g + 1, reps[i]], color=c1, lw=.6, alpha=.55)
                    B.plot(P[q, g:, reps[k]], P[q, g:, reps[i]], color=c2, lw=.6, alpha=.55)
                for s in ((1, -1) if i == 3 else (1,)):
                    B.plot(mp @ V[:, reps[k]], s * (mp @ V[:, reps[i]]), 'k', lw=2.3)
                B.set_xlim(-lim[k], lim[k]); B.set_ylim(-lim[i], lim[i])
                B.set_xlabel(r'$\lambda=%d$' % labs[k]); B.set_ylabel(r'$\lambda=%d$' % labs[i])
            else:
                B.axis('off')
    ax[0, 1].legend(handles=[Line2D([], [], color=c1, lw=2.5, label='climb (before crossing)'),
                             Line2D([], [], color=c2, lw=2.5, label='descent (after crossing)'),
                             Line2D([], [], color='k', lw=2.5, label='zero-noise path')],
                    frameon=False, loc='center', fontsize=12)
    gs = ax[0, 0].get_subplotspec().get_gridspec(); C = fig.add_subplot(gs[0:2, 2:4])
    for g, c in zip((1, 2, 3), ('seagreen', 'royalblue', 'firebrick')):
        C.plot(cen, rms[g], 'o-', color=c, lw=2.5, ms=5, label=r'$\lambda=%d$' % labs[g])
    C.plot(mu_ref, ref3, 'k--', lw=2, label=r'$\lambda=-3$, zero noise')
    C.axvline(0, color='k', lw=.7, ls=':'); C.set_ylim(0, 1.05)
    C.set_xlabel(r'magnetization $\mu$ (climb < 0 < descent)')
    C.set_ylabel('RMS projection per eigenvector'); C.legend(frameon=False)
    C.spines['right'].set_visible(False); C.spines['top'].set_visible(False)
    fig.suptitle(r'Switches in every eigendirection, J = %g, $\sigma$ = %g (sampled paths)'
                 % (j, sigma), y=.99)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_switch_eigengrid_J{:g}_s{:g}.png'.format(j, sigma), dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_switch_eigengrid_J{:g}_s{:g}.pdf'.format(j, sigma), bbox_inches='tight')
    return fig


def plot_bend_low_noise(j=2.0, sigmas=(0.3, 0.2, 0.1), theta=THETA):
    """
    The lambda=-3 bend of the mean-field switch across noise sigma (sampled paths).

    Loads p_J{j}_s{sigma}.npy = (N, T, 2) [mu, lambda=-3 projection]. Top row: sampled
    climbs (mu: - -> +), coloured by the sign of the leading bend, with the zero-noise
    lambda=-3 MAP overlaid (+/-). Bottom row: histogram of the bend at mu ~ -0.35 (climb)
    vs +0.35 (descent). The bend sharpens toward the zero-noise MAP as sigma falls.
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    w, V = np.linalg.eigh(theta * 1.0); o = np.argsort(-w); V = V[:, o]
    mp = cached_bent_map(j, theta=theta); mu_ref = mp.mean(1); d_ref = np.abs(mp @ V[:, 7])

    def climb(paths):
        out = []
        for y in paths:
            m = y[:, 0]; k = np.where(m < 0)[0][-1]
            a = np.where(m[:k] < -.9)[0]; a = a[-1] if len(a) else 0
            b = np.where(m[k:] > .9)[0]; b = k + b[0] if len(b) else len(m) - 1
            out.append((y[a:b + 1], k - a))
        return out

    def pm(paths, x0=-.35):
        r = []
        for y, k in climb(paths):
            s = y[:k + 1] if x0 < 0 else y[k + 1:]; msk = np.abs(s[:, 0] - x0) < .1
            if msk.any():
                r.append(s[msk, 1].mean())
        return np.array(r)

    data = {s: np.load(DATA_FOLDER + 'p_J{:g}_s{:g}.npy'.format(j, s)) for s in sigmas}
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(2, len(sigmas), figsize=(4.3 * len(sigmas), 7.6), sharey='row')
    rng = np.random.default_rng(1)
    for c, s in enumerate(sigmas):
        paths = data[s]; A = ax[0, c]
        for y, _ in climb([paths[i] for i in rng.permutation(len(paths))[:40]]):
            A.plot(y[:, 0], y[:, 1], lw=.7, alpha=.4,
                   color='firebrick' if pm([y])[:1].sum() > 0 else 'royalblue')
        for g in (1, -1):
            A.plot(mu_ref, g * d_ref, 'k', lw=2.5, label='zero-noise path' if g > 0 else None)
        A.set_xlim(-.9, .9); A.set_ylim(-1.6, 1.6); A.set_xlabel(r'magnetization $\mu$')
        A.set_title(r'$\sigma$ = %g' % s)
        B = ax[1, c]; e = np.linspace(-1.5, 1.5, 31)
        B.hist(pm(paths), e, density=True, color='firebrick', alpha=.55, label=r'climb, $\mu\approx-0.35$')
        B.hist(pm(paths, .35), e, density=True, histtype='step', color='gray', lw=2, label=r'descent, $\mu\approx+0.35$')
        tval = np.interp(-.35, mu_ref, d_ref)
        for g in (1, -1):
            B.plot([g * tval] * 2, [0, 7], 'k--', lw=2)
        B.set_xlabel(r'$\lambda=-3$ projection'); B.set_ylim(0, 7)
    ax[0, 0].set_ylabel(r'$\lambda=-3$ projection'); ax[1, 0].set_ylabel('density (one value per switch)')
    ax[0, 0].legend(frameon=False, fontsize=11, loc='upper right')
    ax[1, 0].legend(frameon=False, fontsize=11, loc='upper center')
    fig.suptitle('Switches of the mean-field cube at J = %g' % j)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_bend_low_noise_J{:g}.png'.format(j), dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_bend_low_noise_J{:g}.pdf'.format(j), bbox_inches='tight')
    return fig


def cube_messages(theta):
    """
    Directed-edge structure for fractional belief propagation on the graph.

    Returns, for the E directed edges i->j: in_edges (E, deg-1) the incoming edges
    k->i with k != j, node_in (n, deg) all incoming edges per node, and rev (E,) the
    index of the reverse edge j->i. The FBP cavity keeps a 1-alpha fraction of the
    reverse message, so the cavity field is sum_{k!=j} u_{k->i} + (1-alpha) u_{j->i}
    = (field into i) - alpha u_{j->i}; alpha=1 drops it (loopy BP), alpha->0 is mean field.
    """
    nbr = [np.where(theta[i])[0] for i in range(theta.shape[0])]
    edges = [(i, int(k)) for i in range(theta.shape[0]) for k in nbr[i]]
    eidx = {e: ii for ii, e in enumerate(edges)}
    in_edges = np.array([[eidx[(int(k), i)] for k in nbr[i] if k != j] for i, j in edges])
    node_in = np.array([[eidx[(int(k), i)] for k in nbr[i]] for i in range(theta.shape[0])])
    rev = np.array([eidx[(j, i)] for i, j in edges])
    return in_edges, node_in, rev


@njit(cache=True)
def fbp_chain(j, b, alpha, noise, tau, n_steps, dt, in_edges, node_in, rev, seed):
    """
    Noisy fractional-BP message flow, returned as node spins (n_steps, n).

    Cavity update u_{i->j} = (1/alpha) atanh(tanh(alpha J) tanh(b + h_{i->j})) with the
    FBP cavity field h_{i->j} = sum_{k!=j} u_{k->i} + (1-alpha) u_{j->i}, integrated as
    du = (update - u) dt / tau + noise dW. alpha=1 is loopy BP, alpha->0 is mean field.
    Node spin m_i = tanh(b + sum_{k} u_{k->i}).
    """
    np.random.seed(seed)
    E = in_edges.shape[0]
    n = node_in.shape[0]
    u = np.random.randn(E) * 0.1
    out = np.empty((n_steps, n), dtype=np.float32)
    c = noise * np.sqrt(dt / tau)
    tj = np.tanh(alpha * j)
    for t in range(n_steps):
        for e in range(E):
            s = b + (1.0 - alpha) * u[rev[e]]
            for a in range(in_edges.shape[1]):
                s += u[in_edges[e, a]]
            x = tj * np.tanh(s)
            f = (0.5 / alpha) * np.log((1 + x) / (1 - x))
            u[e] = u[e] + dt * (f - u[e]) / tau + c * np.random.randn()
        for i in range(n):
            h = b
            for a in range(node_in.shape[1]):
                h += u[node_in[i, a]]
            out[t, i] = np.tanh(h)
    return out


def fbp_switches(j, alpha, b=0, noise=0.4, tau=0.05, dt=1e-2, t_end=200000, n_chains=10,
                 max_switches=400, steps_back=250, steps_front=250, w_smooth=1000, theta=THETA):
    """Collect node-spin windows around spontaneous up-switches of the noisy FBP flow."""
    in_edges, node_in, rev = cube_messages(theta)
    n_steps = int(t_end / dt)
    cap = max_switches // n_chains + 1

    def one_chain(seed):
        m = fbp_chain(float(j), float(b), float(alpha), float(noise), float(tau),
                      n_steps, float(dt), in_edges, node_in, rev, seed)
        return subsample(switch_windows(m, m.mean(1), steps_back, steps_front, w_smooth), cap)
    out = Parallel(n_jobs=3)(delayed(one_chain)(s) for s in range(n_chains))
    out = [w for w in out if len(w)]
    return np.concatenate(out, axis=0) if out else np.empty((0, steps_back + steps_front, theta.shape[0]))


def cached_fbp(j, alpha, noise=0.4, recompute=False, theta=THETA, **kw):
    """FBP switch windows at (j, alpha, noise), saved to / loaded from DATA_FOLDER."""
    return cached('sw_fbp_j{}_a{}_n{}'.format(j, alpha, noise),
                  lambda: fbp_switches(j, alpha, noise=noise, theta=theta, **kw), recompute)


def crossing_group_rms(windows, V, groups):
    """RMS over switches of each eigengroup's projection norm at the mu=0 crossing."""
    if len(windows) == 0:
        return {k: np.nan for k in groups}
    P = np.array([w[np.argmin(np.abs(w.mean(1)))] @ V for w in windows])   # (n_sw, n)
    return {k: np.sqrt((P[:, ix] ** 2).sum(1).mean()) for k, ix in groups.items()}


def plot_projection_vs_alpha(js=(0.8, 1.0, 1.2, 1.3), alphas=(0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5),
                             noise=0.5, theta=THETA, include_mf=True, recompute=False, **kw):
    """
    Transition route vs the FBP exponent alpha: RMS projection of each eigengroup at
    the crossing, for FBP switches, with Gibbs (alpha-independent) dashed and mean field
    (the alpha -> 0 limit of FBP) as a star at alpha = 0.

    One panel per coupling J. Solid lines = FBP (lambda=1 face, lambda=-1, lambda=-3
    bipartite); dashed = Gibbs at the same J; stars = MF switches. Tests whether raising
    alpha turns the FBP switch route from the mean-field-like lambda=-3 bend toward the
    honest lambda=1 (domain-wall) crossing that Gibbs takes.
    """
    from matplotlib.lines import Line2D
    os.makedirs(SV_FOLDER, exist_ok=True)
    w, V = np.linalg.eigh(theta * 1.0); o = np.argsort(-w); V = V[:, o]
    groups = {1: [1, 2, 3], -1: [4, 5, 6], -3: [7]}
    colors = {1: 'seagreen', -1: 'royalblue', -3: 'firebrick'}
    fig, ax = plt.subplots(1, len(js), figsize=(5 * len(js), 4.5), sharey=True)
    ax = np.atleast_1d(ax)
    for c, j in enumerate(js):
        gc = crossing_group_rms(cached_gibbs(j, theta=theta), V, groups)
        mc = crossing_group_rms(cached_mf(j, theta=theta), V, groups) if include_mf else None
        fb = {k: [] for k in groups}
        for al in alphas:
            cc = crossing_group_rms(cached_fbp(j, al, noise=noise, theta=theta,
                                               recompute=recompute, **kw), V, groups)
            for k in groups:
                fb[k].append(cc[k])
        for k in groups:
            ax[c].plot(alphas, fb[k], 'o-', color=colors[k], lw=2.2)
            ax[c].axhline(gc[k], color=colors[k], ls='--', lw=1.8)
            if include_mf:
                ax[c].plot(0, mc[k], marker='*', ms=15, color=colors[k], ls='none')
        ax[c].axvline(1.0, color='gray', ls=':', alpha=0.6)
        ax[c].set_xlim(-0.12 if include_mf else min(alphas) - 0.05, max(alphas) + 0.05)
        ax[c].set_title('J = %g' % j)
        ax[c].set_xlabel(r'FBP exponent $\alpha$')
        ax[c].spines['right'].set_visible(False); ax[c].spines['top'].set_visible(False)
    ax[0].set_ylabel('RMS projection at crossing')
    handles = [Line2D([], [], color=colors[k], lw=2.2, label=r'$\lambda=%d$' % k) for k in groups]
    handles += [Line2D([], [], color='gray', ls='--', lw=1.8, label='Gibbs'),
                Line2D([], [], color='gray', marker='*', ms=12, ls='none', label=r'MF ($\alpha\to0$)')]
    ax[0].legend(handles=handles, frameon=False, fontsize=10)
    fig.suptitle('Transition route vs FBP exponent (solid FBP, dashed Gibbs, star MF)', y=1.02)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_projection_vs_alpha.png', dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_projection_vs_alpha.pdf', bbox_inches='tight')
    return fig


def fbp_percept(j, alpha, in_edges, rev, sign, n_iter=3000):
    """Stable FBP percept message vector (sign=+1 up, -1 down), by iterating the map."""
    u = sign * np.full(in_edges.shape[0], 2.0)
    tj = np.tanh(alpha * j)
    for _ in range(n_iter):
        s = (1 - alpha) * u[rev] + u[in_edges].sum(1)
        u = np.arctanh(tj * np.tanh(s)) / alpha
    return u


def fbp_map(j, alpha, eps=0.8, numiters=500, dt=5e-3, theta=THETA):
    """
    FBP minimum-action switch path (MAP), as node spins (numiters, n).

    Minimizes the Onsager-Machlup action of the message flow dM/dt = F(M) - M, pinned
    at the two FBP percept fixed points, from a lambda=-3 kicked seed and from the
    diagonal seed; returns whichever path has the lower action. Node spins are the
    marginals m_i = tanh(sum_k u_{k->i}). alpha->0 recovers the mean-field MAP, alpha=1
    is loopy BP. The MAP shape is independent of the noise/relaxation scale (time units).
    """
    import torch
    in_edges, node_in, rev = cube_messages(theta)
    E = in_edges.shape[0]
    w, v = np.linalg.eigh(theta * 1.)
    stag = v[:, 0]                                   # lambda=-3 node vector (staggered)
    src = np.array([i for i in range(theta.shape[0]) for _ in range(int(theta[i].sum()))])
    IE, RV = torch.tensor(in_edges), torch.tensor(rev)
    tj = np.tanh(alpha * j)
    up = fbp_percept(j, alpha, in_edges, rev, +1.)
    dn = fbp_percept(j, alpha, in_edges, rev, -1.)
    ends = torch.tensor(np.stack([dn, up]))

    def fun(y):
        y = torch.tensor(y, requires_grad=True)
        u = torch.cat([ends[:1], y.reshape(numiters - 2, E), ends[1:]])
        s = (1 - alpha) * u[:, RV] + u[:, IE].sum(-1)
        drift = torch.atanh(tj * torch.tanh(s)) / alpha - u
        r = (u[1:] - u[:-1]) / dt - 0.5 * (drift[1:] + drift[:-1])
        a = 0.5 * (r ** 2).sum() * dt
        a.backward()
        return a.item(), y.grad.numpy().ravel()

    line = np.linspace(dn, up, numiters)
    bump = eps * stag[src] * np.sin(np.pi * np.linspace(0, 1, numiters))[:, None]
    best, lo = None, np.inf
    for s0 in ((line + bump)[1:-1], line[1:-1]):     # kicked, then diagonal
        res = minimize(fun, s0.ravel(), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=8000, ftol=1e-14, gtol=1e-9))
        if res.fun < lo:
            lo, best = res.fun, res.x
    u = np.vstack([dn, best.reshape(numiters - 2, E), up])
    return np.tanh(u[:, node_in].sum(-1))


def cached_fbp_map(j, alpha, theta=THETA, recompute=False):
    """FBP min-action path (node spins), saved to / loaded from DATA_FOLDER."""
    return cached('fbpmap_j{:g}_a{:g}'.format(j, alpha),
                  lambda: fbp_map(j, alpha, theta=theta), recompute)


def fbp_routes(j, alpha, numiters=1600, dt=5e-3, theta=THETA):
    """
    The three candidate switch routes and their actions, as a (3, 5) array.

    Rows: diagonal (uniform), staggered (lambda=-3), nucleation (lambda=1 domain wall).
    Columns: peak projection onto the lambda=3,1,-1,-3 eigengroups, then the
    Onsager-Machlup action. Diagonal and staggered are end-pinned (straight vs a
    lambda=-3-kicked seed); nucleation pins the mid-path to a pure-lambda=1 (face)
    configuration of percept-matched magnitude. Needs numiters>=~1600 for the bend
    amplitude to converge in bridge time. alpha->0 is mean field, alpha=1 loopy BP.
    """
    import torch
    in_edges, node_in, rev = cube_messages(theta)
    E = in_edges.shape[0]
    w, vv = np.linalg.eigh(theta * 1.); Vd = vv[:, np.argsort(-w)]
    groups = [[0], [1, 2, 3], [4, 5, 6], [7]]
    src = np.array([i for i in range(theta.shape[0]) for _ in range(int(theta[i].sum()))])
    IE, RV = torch.tensor(in_edges), torch.tensor(rev)
    tj = np.tanh(alpha * j)
    up = fbp_percept(j, alpha, in_edges, rev, +1.)
    dn = fbp_percept(j, alpha, in_edges, rev, -1.)

    def route(pins, kick=0.0):
        free = [i for i in range(numiters) if i not in pins]
        fi = torch.tensor(free)
        pk = torch.tensor(sorted(pins)); pv = torch.tensor(np.stack([pins[i] for i in sorted(pins)]))

        def fun(y):
            y = torch.tensor(y, requires_grad=True)
            u = torch.zeros(numiters, E, dtype=torch.float64)
            u = u.index_copy(0, fi, y.reshape(len(free), E)).index_copy(0, pk, pv)
            s = (1 - alpha) * u[:, RV] + u[:, IE].sum(-1)
            drift = torch.atanh(tj * torch.tanh(s)) / alpha - u
            r = (u[1:] - u[:-1]) / dt - 0.5 * (drift[1:] + drift[:-1])
            a = 0.5 * (r ** 2).sum() * dt; a.backward()
            return a.item(), y.grad.numpy().ravel()

        ks = sorted(pins); seed = np.zeros((numiters, E))
        for a_, b_ in zip(ks[:-1], ks[1:]):
            seed[a_:b_ + 1] = np.linspace(pins[a_], pins[b_], b_ - a_ + 1)
        seed += kick * Vd[src, 7] * np.sin(np.pi * np.linspace(0, 1, numiters))[:, None]
        res = minimize(fun, seed[free].ravel(), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=8000, ftol=1e-14, gtol=1e-9))
        u = np.zeros((numiters, E)); u[free] = res.x.reshape(len(free), E)
        for i in pins:
            u[i] = pins[i]
        m = np.tanh(u[:, node_in].sum(-1))
        return [np.abs((m @ Vd)[:, g]).max() for g in groups] + [res.fun]

    M = np.median(np.abs(up))
    uface = np.sign(Vd[src, 1]) * M
    diag = route({0: dn, numiters - 1: up})
    bend = route({0: dn, numiters - 1: up}, kick=0.8)
    nuc = route({0: dn, numiters // 2: uface, numiters - 1: up})
    return np.array([diag, bend, nuc])


def cached_routes(j, alpha, numiters=1600, recompute=False, theta=THETA):
    """fbp_routes (3x5 array), saved to / loaded from DATA_FOLDER."""
    return cached('routes_j{:g}_a{:g}_n{}'.format(j, alpha, numiters),
                  lambda: fbp_routes(j, alpha, numiters=numiters, theta=theta), recompute)


def plot_action_vs_alpha(js=(0.8, 1.4, 2.0),
                         alphas=(0.05, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3),
                         numiters=1600, theta=THETA, recompute=False):
    """
    Action of the three switch routes vs the FBP exponent alpha, one panel per J.

    Diagonal (gray), staggered lambda=-3 (firebrick), nucleation lambda=1 (seagreen).
    The staggered route is the cheapest where it exists and merges into the diagonal
    above alpha*; nucleation is far costlier everywhere -- which is why no action
    minimizer takes the face (Gibbs) route. Uses the converged min-action paths.
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    lab = {0: ('diagonal', '0.5'), 1: (r'staggered $\lambda=-3$', 'firebrick'),
           2: (r'nucleation $\lambda=1$', 'seagreen')}
    fig, ax = plt.subplots(1, len(js), figsize=(5 * len(js), 4.5), sharey=False)
    ax = np.atleast_1d(ax)
    for c, j in enumerate(js):
        S = np.array([cached_routes(j, a, numiters=numiters, recompute=recompute, theta=theta)[:, 4]
                      for a in alphas])          # (n_alpha, 3)
        for r in (0, 1, 2):
            ax[c].plot(alphas, S[:, r], 'o-', color=lab[r][1], lw=2.2, ms=5, label=lab[r][0])
        ax[c].axvline(1.0, color='gray', ls=':', alpha=0.6)
        ax[c].set_title('J = %g' % j); ax[c].set_xlabel(r'FBP exponent $\alpha$')
        ax[c].spines['right'].set_visible(False); ax[c].spines['top'].set_visible(False)
    ax[0].set_ylabel('Onsager-Machlup action'); ax[0].legend(frameon=False, fontsize=10)
    fig.suptitle('Action of each switch route vs FBP exponent', y=1.02)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_action_vs_alpha.png', dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_action_vs_alpha.pdf', bbox_inches='tight')
    return fig


def plot_route_vs_alpha(js=(0.8, 1.4, 2.0),
                        alphas=(0.05, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3),
                        numiters=1600, theta=THETA, recompute=False):
    """
    Peak projection of each eigengroup along the FBP minimum-action switch path vs the
    exponent alpha, one panel per coupling J.

    Solid = FBP MAP (lambda=1 face, lambda=-1, lambda=-3 bipartite); star at alpha=0 =
    mean field; dashed = Gibbs (its mean switch path). The MAP is the lower-action of the
    diagonal and staggered routes (cached_routes). Shows the path-space pitchfork: the
    FBP MAP bends into lambda=-3 (the mean-field route) only below a J-dependent alpha*,
    straightening to the pure uniform route above it (no bend at alpha=1). The faces
    (lambda=1) stay empty for every MAP -- only the Gibbs sampler nucleates them.
    """
    from matplotlib.lines import Line2D
    os.makedirs(SV_FOLDER, exist_ok=True)
    w, V = np.linalg.eigh(theta * 1.); V = V[:, np.argsort(-w)]
    groups = {1: [1, 2, 3], -1: [4, 5, 6], -3: [7]}
    col = {1: 1, -1: 2, -3: 3}                       # column in the routes array
    colors = {1: 'seagreen', -1: 'royalblue', -3: 'firebrick'}
    gpeak = lambda m: {k: np.abs((m @ V)[:, ix]).max() for k, ix in groups.items()}
    map_peaks = lambda r: r[int(np.argmin(r[:2, 4]))]   # lower-action of diag/bend
    fig, ax = plt.subplots(1, len(js), figsize=(5 * len(js), 4.5), sharey=True)
    ax = np.atleast_1d(ax)
    for c, j in enumerate(js):
        mf = map_peaks(cached_routes(j, 0.02, numiters=numiters, recompute=recompute, theta=theta))
        gb = gpeak(mean_aligned_switch(cached_gibbs(j, theta=theta), theta=theta))
        fb = {k: [] for k in groups}
        for al in alphas:
            p = map_peaks(cached_routes(j, al, numiters=numiters, recompute=recompute, theta=theta))
            for k in groups:
                fb[k].append(p[col[k]])
        for k in groups:
            ax[c].plot(alphas, fb[k], 'o-', color=colors[k], lw=2.2, ms=5)
            ax[c].plot(0, mf[col[k]], marker='*', ms=16, color=colors[k], ls='none')
            ax[c].axhline(gb[k], color=colors[k], ls='--', lw=1.6)
        ax[c].axvline(1.0, color='gray', ls=':', alpha=0.6)
        ax[c].set_xlim(-0.08, max(alphas) + 0.05)
        ax[c].set_title('J = %g' % j)
        ax[c].set_xlabel(r'FBP exponent $\alpha$')
        ax[c].spines['right'].set_visible(False); ax[c].spines['top'].set_visible(False)
    ax[0].set_ylabel('peak projection along MAP')
    handles = [Line2D([], [], color=colors[k], lw=2.2, label=r'$\lambda=%d$' % k) for k in groups]
    handles += [Line2D([], [], color='gray', ls='--', lw=1.6, label='Gibbs'),
                Line2D([], [], color='gray', marker='*', ms=12, ls='none', label=r'MF ($\alpha\to0$)')]
    ax[0].legend(handles=handles, frameon=False, fontsize=10)
    fig.suptitle('Switch route vs FBP exponent (solid FBP MAP, star MF, dashed Gibbs)', y=1.02)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_route_vs_alpha.png', dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_route_vs_alpha.pdf', bbox_inches='tight')
    return fig


def gmam_route(j, alpha, seed, npts=180, theta=THETA, n_rounds=30, inner=300):
    """
    One gMAM geometric-action switch route for the FBP dynamics from a given seed.

    Minimizes the arc-length geometric action Shat = int(|b| dl - b.dl) over the curve
    with endpoints pinned to the two percepts (string method: L-BFGS on Shat, then
    re-space the points to equal arc length each round). Time drops out, so there is no
    bridge time to converge. Returns (peaks[4], Shat, path).
    """
    import torch
    in_edges, node_in, rev = cube_messages(theta)
    E = in_edges.shape[0]
    IE, RV = torch.tensor(in_edges), torch.tensor(rev)
    tj = np.tanh(alpha * j)
    up = fbp_percept(j, alpha, in_edges, rev, +1.)
    dn = fbp_percept(j, alpha, in_edges, rev, -1.)
    dnt, upt = torch.tensor(dn)[None], torch.tensor(up)[None]
    w, vv = np.linalg.eigh(theta * 1.); Vd = vv[:, np.argsort(-w)]
    groups = [[0], [1, 2, 3], [4, 5, 6], [7]]

    def shat(y):
        y = torch.tensor(y, requires_grad=True)
        u = torch.cat([dnt, y.reshape(npts - 2, E), upt])
        s = (1 - alpha) * u[:, RV] + u[:, IE].sum(-1)
        b = torch.atanh(tj * torch.tanh(s)) / alpha - u
        nb = torch.sqrt((b ** 2).sum(-1) + 1e-12)              # |b| per node
        d = u[1:] - u[:-1]
        dl = torch.sqrt((d ** 2).sum(-1) + 1e-12)              # |dphi| per segment
        bl = (0.5 * (b[:-1] + b[1:]) * d).sum(-1)              # b.dphi per segment
        a = (0.5 * (nb[:-1] + nb[1:]) * dl - bl).sum(); a.backward()
        return a.item(), y.grad.numpy().ravel()

    sg = np.linspace(0, 1, npts)
    path = seed.copy()
    for _ in range(n_rounds):
        res = minimize(shat, path[1:-1].ravel(), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=inner, ftol=1e-14, gtol=1e-9))
        path = np.vstack([dn, res.x.reshape(npts - 2, E), up])
        ell = np.concatenate([[0], np.cumsum(np.sqrt(((path[1:] - path[:-1]) ** 2).sum(-1)))])
        path = np.vstack([np.interp(sg, ell / ell[-1], path[:, e]) for e in range(E)]).T
    m = np.tanh(path[:, node_in].sum(-1))
    return [np.abs((m @ Vd)[:, g]).max() for g in groups], res.fun, path


def geom_action(path, j, alpha, in_edges, rev):
    """Geometric action Shat = sum(|b| dl - b.dl) of a message-space path (npts, E)."""
    s = (1 - alpha) * path[:, rev] + path[:, in_edges].sum(-1)
    b = np.arctanh(np.tanh(alpha * j) * np.tanh(s)) / alpha - path
    nb = np.sqrt((b ** 2).sum(-1) + 1e-12)
    d = path[1:] - path[:-1]
    dl = np.sqrt((d ** 2).sum(-1) + 1e-12)
    bl = (0.5 * (b[:-1] + b[1:]) * d).sum(-1)
    return float((0.5 * (nb[:-1] + nb[1:]) * dl - bl).sum())


def fbp_gmam(j, alpha, npts=180, theta=THETA):
    """
    The three gMAM switch routes as message-space paths, (3, npts, E).

    Rows: diagonal, staggered (lambda=-3), nucleation (lambda=1) seeds, each the arc-length
    geometric min-action curve from that seed (gmam_route). Time-independent counterpart of
    fbp_routes: no numiters / bridge time to tune. Peaks and actions are read off with
    gmam_summary. alpha->0 is mean field, alpha=1 loopy BP.
    """
    in_edges, node_in, rev = cube_messages(theta)
    w, vv = np.linalg.eigh(theta * 1.); Vd = vv[:, np.argsort(-w)]
    src = np.array([i for i in range(theta.shape[0]) for _ in range(int(theta[i].sum()))])
    up = fbp_percept(j, alpha, in_edges, rev, +1.)
    dn = fbp_percept(j, alpha, in_edges, rev, -1.)
    s = np.linspace(0, 1, npts)[:, None]
    line = dn * (1 - s) + up * s
    bump = np.sin(np.pi * s)
    stag = Vd[src, 7]; face = np.sign(Vd[src, 1]) * np.median(np.abs(up))
    seeds = [line, line + 0.8 * stag * bump, line + face * bump]
    return np.array([gmam_route(j, alpha, sd, npts=npts, theta=theta)[2] for sd in seeds])


def cached_gmam_paths(j, alpha, npts=180, recompute=False, theta=THETA):
    """fbp_gmam message paths (3, npts, E), saved to / loaded from DATA_FOLDER."""
    return cached('gmam_j{:g}_a{:g}_n{}'.format(j, alpha, npts),
                  lambda: fbp_gmam(j, alpha, npts=npts, theta=theta), recompute)


def gmam_summary(paths, j, alpha, theta=THETA):
    """(3, 5) array from gMAM message paths: peak proj lambda=3,1,-1,-3 then Shat."""
    in_edges, node_in, rev = cube_messages(theta)
    w, vv = np.linalg.eigh(theta * 1.); Vd = vv[:, np.argsort(-w)]
    groups = [[0], [1, 2, 3], [4, 5, 6], [7]]
    rows = []
    for p in paths:
        m = np.tanh(p[:, node_in].sum(-1))
        rows.append([np.abs((m @ Vd)[:, g]).max() for g in groups]
                    + [geom_action(p, j, alpha, in_edges, rev)])
    return np.array(rows)


def cached_gmam(j, alpha, npts=180, recompute=False, theta=THETA):
    """gMAM route summary (3x5: peak proj lambda=3,1,-1,-3, Shat), from cached paths."""
    return gmam_summary(cached_gmam_paths(j, alpha, npts=npts, recompute=recompute, theta=theta),
                        j, alpha, theta=theta)


def plot_gmam_route_vs_alpha(js=(0.8, 1.4, 2.0),
                             alphas=(0.05, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3),
                             npts=180, theta=THETA, recompute=False):
    """
    Peak eigengroup projection along the gMAM geometric min-action route vs the FBP
    exponent alpha, one panel per J.

    Time-independent counterpart of plot_route_vs_alpha: the plotted route is the lowest
    geometric-action of the three seeds (no bridge time to tune). Star at alpha->0 is
    mean field. Settles lambda=-3 vs lambda=1 without the numiters ambiguity.
    """
    from matplotlib.lines import Line2D
    os.makedirs(SV_FOLDER, exist_ok=True)
    groups = {1: 1, -1: 2, -3: 3}                        # column in the gmam array
    colors = {1: 'seagreen', -1: 'royalblue', -3: 'firebrick'}
    best = lambda r: r[int(np.argmin(r[:, 4]))]          # lowest-action of the 3 routes
    fig, ax = plt.subplots(1, len(js), figsize=(5 * len(js), 4.5), sharey=True)
    ax = np.atleast_1d(ax)
    for c, j in enumerate(js):
        mf = best(cached_gmam(j, 0.02, npts=npts, recompute=recompute, theta=theta))
        fb = {k: [] for k in groups}
        for al in alphas:
            p = best(cached_gmam(j, al, npts=npts, recompute=recompute, theta=theta))
            for k in groups:
                fb[k].append(p[groups[k]])
        for k in groups:
            ax[c].plot(alphas, fb[k], 'o-', color=colors[k], lw=2.2, ms=5)
            ax[c].plot(0, mf[groups[k]], marker='*', ms=16, color=colors[k], ls='none')
        ax[c].axvline(1.0, color='gray', ls=':', alpha=0.6)
        ax[c].set_xlim(-0.08, max(alphas) + 0.05)
        ax[c].set_title('J = %g' % j); ax[c].set_xlabel(r'FBP exponent $\alpha$')
        ax[c].spines['right'].set_visible(False); ax[c].spines['top'].set_visible(False)
    ax[0].set_ylabel('peak projection along gMAM route')
    handles = [Line2D([], [], color=colors[k], lw=2.2, label=r'$\lambda=%d$' % k) for k in groups]
    handles += [Line2D([], [], color='gray', marker='*', ms=12, ls='none', label=r'MF ($\alpha\to0$)')]
    ax[0].legend(handles=handles, frameon=False, fontsize=10)
    fig.suptitle('gMAM switch route vs FBP exponent (time-independent)', y=1.02)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_gmam_route_vs_alpha.png', dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_gmam_route_vs_alpha.pdf', bbox_inches='tight')
    return fig


def plot_gmam_eigengrid(j, alpha, npts=180, recompute=False, theta=THETA):
    """
    4x4 eigenplane grid of the three gMAM routes at coupling j, exponent alpha.

    Diagonal (gray), staggered lambda=-3 (firebrick), nucleation lambda=1 (seagreen). Off-
    diagonal cell (a, c): each route in the (lambda_c, lambda_a) eigenplane over the MF drift
    quiver; diagonal cell a: each route's lambda_a projection vs path progress. Shows the
    nucleation route threading lambda=1 and the staggered route threading lambda=-3.
    """
    from matplotlib.lines import Line2D
    os.makedirs(SV_FOLDER, exist_ok=True)
    in_edges, node_in, rev = cube_messages(theta)
    w, v = np.linalg.eigh(theta * 1.); o = np.argsort(-w); evals, V = w[o], v[:, o]
    reps = [0, 1, 4, 7]; labs = [int(round(evals[r])) for r in reps]
    rng = {3: 2.9, 1: 1.6, -1: 1.6, -3: 1.6}
    paths = cached_gmam_paths(j, alpha, npts=npts, recompute=recompute, theta=theta)
    proj = [np.tanh(p[:, node_in].sum(-1)) @ V for p in paths]        # (npts, n) eigen-coords
    cols = ['0.5', 'firebrick', 'seagreen']
    names = ['diagonal', r'staggered $\lambda=-3$', r'nucleation $\lambda=1$']
    fig, ax = plt.subplots(4, 4, figsize=(15, 15))
    for a in range(4):
        for c in range(4):
            axc = ax[a, c]
            axc.spines['right'].set_visible(False); axc.spines['top'].set_visible(False)
            if a == c:
                for pr, cl in zip(proj, cols):
                    axc.plot(np.linspace(0, 1, npts), pr[:, reps[a]], color=cl, lw=2)
                axc.set_xlabel('path'); axc.set_ylabel(r'$\lambda=%d$' % labs[a]); continue
            vx, vy = V[:, reps[c]], V[:, reps[a]]
            qX, qY = np.meshgrid(np.linspace(-rng[labs[c]], rng[labs[c]], 13),
                                 np.linspace(-rng[labs[a]], rng[labs[a]], 11))
            U, W = np.zeros_like(qX), np.zeros_like(qY)
            for p in range(qX.shape[0]):
                for q in range(qX.shape[1]):
                    m = qX[p, q] * vx + qY[p, q] * vy
                    f = mf_flow(np.clip((m + 1) / 2, 1e-4, 1 - 1e-4), j, 0, theta)
                    U[p, q] = (2 * f) @ vx; W[p, q] = (2 * f) @ vy
            axc.quiver(qX, qY, U, W, color='lightgray', alpha=0.7)
            for pr, cl in zip(proj, cols):
                axc.plot(pr[:, reps[c]], pr[:, reps[a]], color=cl, lw=2)
            axc.set_xlabel(r'$\lambda=%d$' % labs[c]); axc.set_ylabel(r'$\lambda=%d$' % labs[a])
    handles = [Line2D([], [], color=cl, lw=2, label=nm) for cl, nm in zip(cols, names)]
    ax[0, 3].legend(handles=handles, frameon=False, fontsize=11, loc='upper right')
    fig.suptitle('gMAM routes on eigenplanes (J=%g, $\\alpha$=%g)' % (j, alpha), y=1.0)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_gmam_eigengrid_j{:g}_a{:g}.png'.format(j, alpha),
                dpi=300, bbox_inches='tight')
    return fig


def plot_gmam_vs_alpha(js=(0.8, 1.4, 2.0),
                       alphas=(0.05, 0.2, 0.4, 0.6, 0.8, 1.0, 1.3),
                       npts=180, theta=THETA, recompute=False):
    """
    gMAM geometric action and winning-route eigendirection norms vs FBP exponent alpha,
    one column per coupling J.

    Top row: geometric action Shat of the diagonal (gray), staggered lambda=-3 (firebrick)
    and nucleation lambda=1 (seagreen) routes. Bottom row: peak eigendirection norm
    (lambda=1,-1,-3) of the lowest-action route vs alpha, star at alpha->0 = mean field.
    Nucleation is cheapest throughout, so the switch threads lambda=1, not lambda=-3.
    """
    from matplotlib.lines import Line2D
    os.makedirs(SV_FOLDER, exist_ok=True)
    arow = {0: ('diagonal', '0.5'), 1: (r'staggered $\lambda=-3$', 'firebrick'),
            2: (r'nucleation $\lambda=1$', 'seagreen')}
    gcol = {1: 1, -1: 2, -3: 3}
    gc = {1: 'seagreen', -1: 'royalblue', -3: 'firebrick'}
    best = lambda r: r[int(np.argmin(r[:, 4]))]
    fig, ax = plt.subplots(2, len(js), figsize=(5 * len(js), 8))
    for c, j in enumerate(js):
        S = np.array([cached_gmam(j, a, npts=npts, recompute=recompute, theta=theta) for a in alphas])
        mf = best(cached_gmam(j, 0.02, npts=npts, recompute=recompute, theta=theta))
        for r in (0, 1, 2):
            ax[0, c].plot(alphas, S[:, r, 4], 'o-', color=arow[r][1], lw=2.2, ms=5, label=arow[r][0])
        for k in gcol:
            ax[1, c].plot(alphas, [best(s)[gcol[k]] for s in S], 'o-', color=gc[k], lw=2.2, ms=5)
            ax[1, c].plot(0, mf[gcol[k]], marker='*', ms=16, color=gc[k], ls='none')
        for r in (0, 1):
            ax[r, c].axvline(1.0, color='gray', ls=':', alpha=0.6)
            ax[r, c].spines['right'].set_visible(False); ax[r, c].spines['top'].set_visible(False)
        ax[0, c].set_title('J = %g' % j); ax[1, c].set_xlabel(r'FBP exponent $\alpha$')
    ax[0, 0].set_ylabel('geometric action $\\hat S$'); ax[0, 0].legend(frameon=False, fontsize=10)
    ax[1, 0].set_ylabel('peak norm along min-action route')
    handles = [Line2D([], [], color=gc[k], lw=2.2, label=r'$\lambda=%d$' % k) for k in gcol]
    handles += [Line2D([], [], color='gray', marker='*', ms=12, ls='none', label=r'MF ($\alpha\to0$)')]
    ax[1, 0].legend(handles=handles, frameon=False, fontsize=10)
    fig.suptitle('gMAM action and route eigen-norms vs FBP exponent', y=1.0)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_gmam_vs_alpha.png', dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_gmam_vs_alpha.pdf', bbox_inches='tight')
    return fig


def plot_bend_boundary(js=np.linspace(0.9, 2.4, 13), numiters=200, tol=0.08, theta=THETA):
    """
    Path-space pitchfork boundary alpha*(J): the largest FBP exponent whose minimum-action
    switch path still bends into lambda=-3.

    Below the curve the FBP MAP is mean-field-like (staggered bend); above it the path is
    the straight uniform route. For each J, bisects alpha until the peak lambda=-3
    projection of the min-action path (fbp_map) drops below tol. The curve rises from the
    mean-field bend onset in J and crosses alpha=1 (loopy BP) only at strong coupling.
    """
    os.makedirs(SV_FOLDER, exist_ok=True)
    w, v = np.linalg.eigh(theta * 1.); lam3 = v[:, 0]
    amp = lambda j, a: np.abs(fbp_map(j, a, numiters=numiters, theta=theta) @ lam3).max()
    astar = []
    for j in js:
        if amp(j, 0.02) < tol:
            astar.append(0.0); continue
        lo, hi = 0.02, 1.5
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if amp(j, mid) > tol else (lo, mid)
        astar.append(0.5 * (lo + hi))
    astar = np.array(astar)

    fig, ax = plt.subplots(figsize=(6.6, 5))
    ax.fill_between(js, 0, astar, color='firebrick', alpha=0.15)
    ax.fill_between(js, astar, 1.5, color='0.92')
    ax.plot(js, astar, 'o-', color='firebrick', lw=2.3, ms=5)
    ax.axhline(1.0, color='gray', ls=':', lw=1.2)
    ax.text(js[0] + 0.03, 1.03, 'LBP', color='gray', fontsize=11)
    ax.text(js[-5], 0.12, r'bends ($\lambda=-3$, MF-like)', color='firebrick', fontsize=12)
    ax.text(js[1], 1.25, r'straight ($\lambda=3$)', color='0.4', fontsize=12)
    ax.set_xlabel('coupling $J$'); ax.set_ylabel(r'FBP exponent $\alpha^*$')
    ax.set_title(r'Path-space pitchfork boundary $\alpha^*(J)$')
    ax.set_ylim(0, 1.5); ax.set_xlim(js[0], js[-1])
    ax.spines['right'].set_visible(False); ax.spines['top'].set_visible(False)
    fig.tight_layout()
    fig.savefig(SV_FOLDER + 'fig_bend_boundary.png', dpi=400, bbox_inches='tight')
    fig.savefig(SV_FOLDER + 'fig_bend_boundary.pdf', bbox_inches='tight')
    return fig, js, astar


if __name__ == '__main__':
    # plot_transitions(j_list=(0.6, 1.3))
    # plot_eigen_traces(j=1.2, theta=THETA, n_show=80, smooth_mf=21)
    # plot_eigen_traces(j=0.6, theta=THETA, n_show=80, smooth_mf=21)
    # plot_nucleation_grid(js=(1.7, 2.0, 2.5, 3.0), face=(0, 0, 0, 0, 1, 1, 1, 1), theta=THETA)
    # plot_eigen_traces(j=0.6, theta=THETA, n_show=80, smooth_mf=21)
    # plot_everything(j=1.2)
    # plot_everything(j=0.6)
    # plot_phase_grid(j=2.0, b=0, theta=THETA, path=None, name='MAP')
    # plot_variance_envelope()
    # plot_peak_projection_vs_J()
    plot_n_fixed_points()
    # plot_nucleation_eigengrid(0.8, with_sim=True)
    # plot_nucleation_eigengrid(1.2, with_sim=True)
    # j = 2
    # plot_cost_comparison(j, cost='energy', face=(0, 0, 0, 0, 1, 1, 1, 1), theta=THETA,
    #                           recompute=False, with_sim=True)
    # plot_cost_comparison(j, cost='action', face=(0, 0, 0, 0, 1, 1, 1, 1), theta=THETA,
    #                           recompute=False, with_sim=True)
    # plot_path_stability(js=np.arange(0.4, 2.01, 0.05), b=0, theta=THETA, numiters=500,
    #                     dt=5e-3, noise=0.1)
    # plot_pitchfork(recompute=False)
    # plot_onset_vs_T(recompute=False)
    # plot_sims_vs_map(recompute=False)
    # plot_sims_vs_map(recompute=False, idx=0)
    # plot_sims_vs_map(recompute=False, idx=6)
    # plot_sims_vs_map(recompute=False, idx=7)
    # plot_gmam_eigengrid(2.0, 0.05)
    # plot_route_vs_alpha(numiters=1600)
    # plot_route_vs_alpha(numiters=600)
    # plot_action_vs_alpha(numiters=1600)
    # plot_action_vs_alpha(numiters=600)
    
