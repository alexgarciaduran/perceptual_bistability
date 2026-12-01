# -*- coding: utf-8 -*-
"""
Created on Mon Dec  1 2026

@author: alexg

FBP bifurcation analysis for the Necker cube.

Part A -- homogeneous pitchfork: the symmetric message fixed point of
Fractional Belief Propagation splits at J*(alpha), interpolating from the
mean-field value 1/3 (alpha->0) to loopy BP's (1/2)log 3 ~ 0.549 (alpha=1).

Part B -- message-space structure: at the symmetric fixed point the Jacobian of
the FBP map factorizes as (tanh(alpha J)/alpha) * H_alpha, where H_alpha is the
alpha-weighted message operator of the cube (local block ones3 - alpha*I3). The
uniform (Perron) mode, eigenvalue 3-alpha, crosses +1 at J*, recovering the
Part-A onset. The 2nd eigenvalue stays below for alpha >= 1/2 (single pitchfork)
but crosses at finite J2 = arctanh(2 alpha)/alpha for alpha < 1/2.
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import analyze_transitions as at
import posterior_computation_comparison as pcc
from tqdm import tqdm


mpl.rcParams['font.size'] = 15
plt.rcParams['legend.fontsize'] = 13
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False


DATA_FOLDER = 'C:/Users/alexg/Onedrive/Escritorio/phd/folder_save/comparison_algorithms/'  # Alex
THEME = '#a21d66'
N_NEIGH = 3

THETA = (at.THETA != 0).astype(float)          # cube adjacency, 0/1
N = THETA.shape[0]
EDGES = [(i, j) for i in range(N) for j in range(N) if THETA[i, j]]  # directed
E = len(EDGES)
EIDX = {e: k for k, e in enumerate(EDGES)}

SRC = np.array([i for (i, j) in EDGES])         # source node of each edge
DST = np.array([j for (i, j) in EDGES])         # destination node
REV = np.array([EIDX[(j, i)] for (i, j) in EDGES])   # index of the reverse edge
S_CACHE = {}


def wiring(alpha):
    """message_operator(alpha), cached (it is constant for fixed alpha)."""
    if alpha not in S_CACHE:
        S_CACHE[alpha] = message_operator(alpha)
    return S_CACHE[alpha]


# ----------------------------
# Part A -- homogeneous pitchfork
# ----------------------------
def jstar_closed(alpha, n=N_NEIGH):
    """Closed-form bistability onset J*(alpha) at zero field."""
    return 1.0 / (2.0 * alpha) * np.log(n / (n - 2.0 * alpha))


def marginal_branches(alpha, js, b=0., n=N_NEIGH):
    """Marginal fixed points q(J) per J, sorted ascending.

    Each entry has 1 root below onset (q=1/2) and 3 above (lower stable,
    q=1/2 unstable, upper stable)."""
    out = []
    for j in js:
        r = pcc.find_solution_bp(j, b, n_neigh=n, alpha=alpha,
                                 max_r=50, w_size=0.02, max_sols=5)
        q = np.sort(pcc._q_of_r(np.array(r), b, n)) if r else np.array([])
        out.append((j, q))
    return out


def plot_bifurcation(alphas=(0.25, 0.5, 0.75, 1.0), js=None, b=0., n=N_NEIGH,
                     name='fbp_bifurcation'):
    """Bifurcation diagram q*(J) per alpha, plus the J*(alpha) onset curve."""
    if js is None:
        js = np.linspace(0.2, 1.3, 2021)
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(alphas)))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for a, c in zip(alphas, colors):
        lo, hi, mid = [], [], []
        for j, q in marginal_branches(a, js, b, n):
            if q.size == 3:
                lo.append((j, q[0])); mid.append((j, q[1])); hi.append((j, q[2]))
            elif q.size == 1:
                mid.append((j, q[0]))
        lo, hi, mid = map(np.array, (lo, hi, mid))
        ax[0].plot(lo[:, 0], lo[:, 1], '-', color=c, lw=2,
                   label=r'$\alpha=%.2f$' % a)
        ax[0].plot(hi[:, 0], hi[:, 1], '-', color=c, lw=2)
        ax[0].plot(mid[:, 0], mid[:, 1], '--', color=c, lw=1.3)
        ax[0].plot(jstar_closed(a, n), 0.5, 'o', color=c, ms=7, zorder=5)
    ax[0].axhline(0.5, color='gray', lw=0.6, ls=':')
    ax[0].set_xlabel('coupling $J$'); ax[0].set_ylabel('marginal $q^*$')
    ax[0].set_title(r'FBP pitchfork: $q^*(J)$ per $\alpha$')
    ax[0].legend(frameon=False, loc='center right')

    ag = np.linspace(0.02, 1., 200)
    ax[1].plot(ag, [jstar_closed(a, n) for a in ag], color=THEME, lw=2.5,
               label='closed form')
    ax[1].axhline(1 / 3, color='C0', ls='--', lw=1.2, label='MF $1/3$')
    ax[1].axhline(0.5 * np.log(3), color='0.3', ls='--', lw=1.2,
                  label=r'BP $\frac{1}{2}\log 3$')
    ax[1].set_xlabel(r'fractional exponent $\alpha$')
    ax[1].set_ylabel('onset $J^*$')
    ax[1].set_title(r'bistability onset $J^*(\alpha)$')
    ax[1].legend(frameon=False)

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(DATA_FOLDER + '%s.%s' % (name, ext), dpi=400,
                    bbox_inches='tight')
    return fig


# ----------------------------
# Part B -- message-space structure
# ----------------------------
def message_operator(alpha):
    """Alpha-weighted (fractional non-backtracking) FBP operator H_alpha (24x24).

    Row (i->j) collects incoming messages (k->i): weight 1 for the forward
    edges (k != j) and 1-alpha for the reverse edge (k = j), i.e. T_i - alpha*m_ji
    with T_i the total message into i. At alpha=1 the reverse weight is 0: the
    standard non-backtracking (Hashimoto) matrix. Its eigenvalues are generally
    COMPLEX and follow the quadratic per adjacency eigenvalue -- see eigs_analytic."""
    H = np.zeros((E, E))
    for a, (i, j) in enumerate(EDGES):
        for k in range(N):
            if THETA[k, i]:
                H[a, EIDX[(k, i)]] = (1 - alpha) if k == j else 1.0
    return H


def eigs_analytic(alpha, theta=None, degree=N_NEIGH):
    """Eigenvalues mu of H_alpha, in closed form (no matrix needed).

    For each adjacency eigenvalue lam_A, two message modes solve
        mu^2 - lam_A*mu + alpha*(degree - alpha) = 0,
    so mu = [lam_A +/- sqrt(lam_A^2 - 4 alpha(degree-alpha))]/2. The uniform
    mode lam_A=degree gives the real pair {degree-alpha (Perron), alpha};
    smaller lam_A give complex pairs with |mu| = sqrt(alpha(degree-alpha)).
    Remaining edges (cycle modes) sit at +/- sqrt(alpha(degree-alpha))."""
    theta = at.THETA if theta is None else theta
    lam = np.linalg.eigvals(theta).real
    mu = []
    for la in lam:
        root = np.sqrt(complex(la ** 2 - 4 * alpha * (degree - alpha)))
        mu += [(la + root) / 2, (la - root) / 2]
    return np.array(mu)


def fbp_message_step(m, j, alpha, b=0.):
    """One simultaneous FBP sweep on the directed-edge vector m (vectorized).

    field[i] = messages into i; cavity h = field[src] - alpha*(reverse message)."""
    m = np.asarray(m, float)
    field = b + np.bincount(DST, weights=m, minlength=N)
    h = field[SRC] - alpha * m[REV]
    return (1. / alpha) * np.arctanh(np.tanh(j * alpha) * np.tanh(h))


def sym_message(j, alpha, b=0.):
    """Scalar uniform message m* at the symmetric fixed point (m*=0 below J*)."""
    from scipy.optimize import brentq
    g = lambda m: (1. / alpha) * np.arctanh(
        np.tanh(j * alpha) * np.tanh(b + (N_NEIGH - alpha) * m)) - m
    try:
        return brentq(g, 1e-9, 5.)
    except ValueError:
        return 0.


def message_eigs(j, alpha):
    """Map eigenvalues at the m*=0 symmetric fixed point (generally complex).

    Exact factorization: Jacobian = (tanh(alpha J)/alpha) * H_alpha, so J only
    rescales the fixed spectrum of H_alpha by the scalar tanh(alpha J)/alpha.
    Stability of the FBP iteration is |eig| < 1; of the flow dM/dt=F-M, Re < 1."""
    return np.tanh(alpha * j) / alpha * np.linalg.eigvals(message_operator(alpha))


def second_crossing(alpha):
    """J at which the 2nd eigenvalue crosses 0, or inf if it never does.

    2nd flow eigenvalue = (tanh(alpha J)/alpha) * mu2 - 1, crossing 0 when
    tanh(alpha J) = alpha/mu2 (needs mu2 > alpha)."""
    mu = np.unique(np.round(np.linalg.eigvals(message_operator(alpha)).real, 6))[::-1]
    mu2 = mu[1]
    x = alpha / mu2
    return np.arctanh(x) / alpha if 0 < x < 1 else np.inf


def plot_second_eig(alphas=(0.2, 0.35, 0.5, 1.0), js=None,
                    name='fbp_second_eig'):
    """Leading two flow eigenvalues vs J, and the two-threshold phase diagram.

    The Perron (percept) mode always crosses 0 at J*(alpha). The 2nd mode
    crosses only for alpha < 1/2 (at J2 = arctanh(2 alpha)/alpha); for alpha >=
    1/2 it saturates below 0 -- FBP keeps a single pitchfork."""
    if js is None:
        js = np.linspace(0., 2., 300)
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(alphas)))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for a, c in zip(alphas, colors):
        mu = np.unique(np.round(np.linalg.eigvals(message_operator(a)).real, 6))[::-1]
        fac = np.tanh(a * js) / a
        ax[0].plot(js, fac * mu[0] - 1, color=c, lw=2.3,
                   label=r'$\alpha=%.2f$' % a)        # Perron
        ax[0].plot(js, fac * mu[1] - 1, color=c, lw=1.4, ls='--')  # 2nd
        jc = second_crossing(a)
        if np.isfinite(jc):
            ax[0].plot(jc, 0, 'o', color=c, ms=7, zorder=5)
    ax[0].axhline(0, color='k', lw=0.9, ls=':')
    ax[0].set_xlabel('coupling $J$'); ax[0].set_ylabel('flow eigenvalue')
    ax[0].set_title('Perron (solid) and 2nd (dashed) modes')
    ax[0].set_xlim(0, 2); ax[0].set_ylim(-1.5, 1.2)
    ax[0].legend(frameon=False, fontsize=11)

    ag = np.linspace(0.05, 1., 200)
    ax[1].plot(ag, [jstar_closed(a) for a in ag], color=THEME, lw=2.5,
               label=r'$J^*$ (percept)')
    j2 = np.array([second_crossing(a) for a in ag])
    ax[1].plot(ag, j2, color='C0', lw=2.5, label=r'$J_2$ (2nd mode)')
    ax[1].axvline(0.5, color='gray', lw=0.8, ls=':')
    ax[1].text(0.52, 1.7, r'$\alpha=\frac{1}{2}$', fontsize=12)
    ax[1].set_xlabel(r'fractional exponent $\alpha$')
    ax[1].set_ylabel('bifurcation $J$')
    ax[1].set_title(r'two-threshold diagram ($J_2\to\infty$ at $\alpha=\frac{1}{2}$)')
    ax[1].set_ylim(0, 5.1)
    ax[1].legend(frameon=False)

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(DATA_FOLDER + '%s.%s' % (name, ext), dpi=400,
                    bbox_inches='tight')
    return fig


def plot_message_spectrum(alphas=(1.0, 0.5), js=None, name='fbp_message_spectrum'):
    """Map multipliers |c*mu| vs J (left per alpha) and the H_alpha spectrum."""
    if js is None:
        js = np.linspace(0.1, 1.2, 150)

    fig, ax = plt.subplots(1, len(alphas) + 1, figsize=(6 * (len(alphas)) + 4, 4.6))
    for col, a in enumerate(alphas):
        mu = np.unique(np.round(np.abs(np.linalg.eigvals(message_operator(a))), 6))[::-1]  # CHANGED: moduli, largest first
        fac = np.tanh(a * js) / a
        for m in mu:
            c = THEME if abs(m - mu[0]) < 1e-6 else ('C0' if abs(m - mu[1]) < 1e-6 else '0.6')  # NEW: blue = next modulus
            ax[col].plot(js, fac * m, color=c, lw=1.2 if c == '0.6' else 2.2)
        ax[col].axhline(1, color='k', lw=0.8, ls=':')
        ax[col].axvline(jstar_closed(a), color=THEME, lw=1.2, ls='--')
        if a / mu[1] < 1:                                                  # NEW: 2nd crossing
            ax[col].axvline(np.arctanh(a / mu[1]) / a, color='C0', lw=1.2, ls='--')
        ax[col].set_xlabel('coupling $J$'); ax[col].set_ylabel(r'$|$map eigenvalue$|$')  # CHANGED
        ax[col].set_title(r'$\alpha=%.2f$: $\pm(3-\alpha)$ cross $|\cdot|=1$' % a)       # CHANGED
        ax[col].set_ylim(0, 1.8)                                                         # CHANGED

    axs = ax[-1]
    for col, a in enumerate(alphas):
        ev = np.linalg.eigvals(message_operator(a))                        # CHANGED: keep complex
        axs.plot(ev.real, ev.imag, 'o', color=plt.cm.viridis(0.2 + 0.5 * col),
                 ms=6, label=r'$\alpha=%.2f$' % a)
    axs.axhline(0, color='k', lw=0.5); axs.axvline(0, color='k', lw=0.5)  # CHANGED
    axs.set_xlabel(r'Re $\mu$'); axs.set_ylabel(r'Im $\mu$')               # CHANGED
    axs.set_title(r'spectrum of $H_\alpha$'); axs.legend(frameon=False)    # CHANGED

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(DATA_FOLDER + '%s.%s' % (name, ext), dpi=400,
                    bbox_inches='tight')
    return fig


# ----------------------------
# Part C -- transitions (message flow dM/dt = F(M) - M)
# ----------------------------
def marginals(m):
    """Node marginals q_i = sigma(2 sum_k M[k,i]) from the message vector."""
    M = np.zeros((N, N))
    for k, (i, p) in enumerate(EDGES):
        M[i, p] = m[k]
    return 1. / (1. + np.exp(-2. * (M * THETA).sum(0)))


def message_flow(m, j, alpha, b=0.):
    """Relaxational message flow whose fixed points are the FBP solutions."""
    return fbp_message_step(m, j, alpha, b) - m


def flow_jacobian(m, j, alpha, b=0., h=1e-6):
    """Numerical Jacobian of the message flow at m (finite differences)."""
    jm = np.zeros((E, E))
    for k in range(E):
        d = np.zeros(E); d[k] = h
        jm[:, k] = (message_flow(m + d, j, alpha, b)
                    - message_flow(m - d, j, alpha, b)) / (2 * h)
    return jm


def edge_slopes(m, j, alpha, b=0.):
    """Per-edge slope g'(h_{i->j}) of the FBP update at the message vector m.

    The FBP analog of mean field's (1 - m_i^2) diagonal. At q=1/2 every h=0 and
    all slopes equal tanh(alpha J)/alpha; away from it they vary edge to edge."""
    m = np.asarray(m, float)
    field = b + np.bincount(DST, weights=m, minlength=N)
    u = np.tanh(field[SRC] - alpha * m[REV])
    t = np.tanh(j * alpha)
    return t * (1 - u ** 2) / (alpha * (1 - (t * u) ** 2))


def message_jacobian(m, j, alpha, b=0.):
    """Analytic flow Jacobian at ANY fixed point: diag(slopes) @ S - I.

    S = message_operator(alpha) is the fixed wiring (cached); diag(edge_slopes)
    is the per-edge gain. Eigenvalues: Re < 0 stable, #(Re>0) = index."""
    return edge_slopes(m, j, alpha, b)[:, None] * wiring(alpha) - np.eye(E)


def fixed_points(j, alpha, b=0., n_seed=200, seed=0, atol=1e-3):
    """Distinct FBP fixed points and their index (# unstable eigen-directions).

    Roots of the message flow from many random seeds; index from the analytic
    Jacobian. At J=2, alpha=1 this returns 3 points (2 percepts + q=1/2 saddle),
    vs mean field's 41 -- loopy BP erases the frustrated face fixed points."""
    from scipy.optimize import fsolve
    rng = np.random.default_rng(seed)
    seeds = [np.zeros(E)] + [rng.standard_normal(E) * s
                             for s in (0.3, 0.8, 1.5, 3.) for _ in range(n_seed)]
    fps = []
    for s in seeds:
        m, _, ok, _ = fsolve(message_flow, s, args=(j, alpha, b), full_output=True)
        if ok == 1 and np.abs(message_flow(m, j, alpha, b)).max() < 1e-9:
            if not any(np.allclose(m, u, atol=atol) for u, _ in fps):
                ev = np.linalg.eigvals(message_jacobian(m, j, alpha, b)).real
                fps.append((m, int((ev > 1e-7).sum())))
    return fps


def fbp_percepts(j, alpha, b=0.):
    """The two percept fixed points and the symmetric q=1/2 saddle."""
    from scipy.optimize import fsolve
    g = lambda m: message_flow(m, j, alpha, b)
    m_up = fsolve(g, np.full(E, 2.))
    m_dn = fsolve(g, np.full(E, -2.))
    return m_up, m_dn, np.zeros(E)


def heteroclinic(j, alpha, b=0., dt=2e-3, nsteps=20000):
    """[0] -> symmetric saddle -> [1] by descending the saddle unstable manifold.

    Above J*(alpha) the symmetric FP has a single unstable direction (the Perron
    message mode); integrating the flow along +/- it lands in the two percepts."""
    m_sym = np.zeros(E)
    w, V = np.linalg.eig(flow_jacobian(m_sym, j, alpha, b))
    u = np.real(V[:, np.argmax(w.real)]); u /= np.linalg.norm(u)

    def descend(sgn):
        p = m_sym + sgn * 1e-4 * u; tr = [p.copy()]
        for _ in range(nsteps):
            p = p + dt * message_flow(p, j, alpha, b); tr.append(p.copy())
            if np.abs(message_flow(p, j, alpha, b)).max() < 1e-8:
                break
        return np.array(tr)

    return np.vstack([descend(-1)[::-1], descend(1)])


def plot_transition(j=2.0, alpha=1.0, b=0., name='fbp_transition'):
    """FBP heteroclinic: marginals along the path and theta-mode projections.

    The path is purely uniform (lambda=3); the face modes (lambda=1) stay at
    zero -- FBP switches straight through the ambiguous state, never nucleating
    a face, in contrast to mean field at the same J."""
    path = heteroclinic(j, alpha, b)
    q = np.array([marginals(m) for m in path])
    spins = 2 * q - 1
    w, Vt = np.linalg.eigh(at.THETA)
    Vt = Vt[:, np.argsort(-w)]
    proj = spins @ Vt
    s = np.arange(len(path)) / (len(path) - 1)          # path coordinate
    grp = {3: ([0], THEME), 1: ([1, 2, 3], 'C0'),
           -1: ([4, 5, 6], '0.7'), -3: ([7], 'k')}

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].plot(s, q, color=THEME, lw=1, alpha=0.5)
    ax[0].plot(s, q.mean(1), color='k', lw=2.5, label='mean')
    ax[0].axhline(0.5, color='gray', lw=0.6, ls=':')
    ax[0].set_xlabel('path coordinate'); ax[0].set_ylabel('marginals $q_i$')
    ax[0].set_title(r'FBP switch $[0]\to[1]$ (J=%.1f, $\alpha$=%.1f)' % (j, alpha))
    ax[0].legend(frameon=False)

    for lam, (idx, c) in grp.items():
        ax[1].plot(s, np.abs(proj[:, idx]).max(1), color=c, lw=2.2,
                   label=r'$\lambda=%d$' % lam)
    ax[1].set_xlabel('path coordinate')
    ax[1].set_ylabel(r'$|$proj onto $\theta$ mode$|$')
    ax[1].set_title('only the uniform mode is used')
    ax[1].legend(frameon=False)

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(DATA_FOLDER + '%s.%s' % (name, ext), dpi=400,
                    bbox_inches='tight')
    return fig


def belief_modes(alpha, degree=N_NEIGH):
    """FBP message modes that move the beliefs, labelled by adjacency eigenvalue.

    For each adjacency eigenvalue lam: the roots of
        mu^2 - lam*mu + alpha*(degree - alpha) = 0
    whose eigenvector is nonzero (2 per lam, except lam = +/-degree, 1 each).
    These are the only modes that change node totals sum_k m_{k->i}, i.e. the
    beliefs; they are the FBP counterparts of MF's mode lam. The other
    2|E| - len(mu) modes sit at +/-alpha (loop currents, zero node totals)."""
    lams, mus = [], []
    for la in np.linalg.eigvalsh(THETA):
        root = np.sqrt(complex(la ** 2 - 4 * alpha * (degree - alpha)))
        for m in ((la + root) / 2, (la - root) / 2):
            if abs(abs(la) - degree) < 1e-6 and abs(m - np.sign(la) * alpha) < 1e-6:
                continue                     # zero eigenvector: value belongs to a loop mode
            lams.append(la); mus.append(m)
    return np.array(lams), np.array(mus)


def plot_flow_spectrum_beliefs(alpha=1.0, js=None, j_show=None, name='fbp_flow_spectrum'):
    """MF vs FBP flow spectra over J, compared mode by mode in belief space.

    MF: J*lambda - 1, one mode per adjacency eigenvalue lambda.
    FBP: (tanh(aJ)/a)*Re(mu) - 1 for the belief modes (belief_modes), coloured by
    the same lambda as MF -- each MF mode becomes a pair of FBP modes. Dotted:
    the +/-alpha loop modes, which leave all beliefs unchanged and never cross.
    Right: all 24 FBP flow eigenvalues at j_show (hollow = loop modes)."""
    j2 = second_crossing(alpha)
    if js is None:
        js = np.linspace(0., max(2., 1.2 * j2) if np.isfinite(j2) else 2., 300)
    lam = np.linalg.eigvals(at.THETA).real
    lam_b, mu_b = belief_modes(alpha)                                    # NEW
    col = lambda l: THEME if abs(l - N_NEIGH) < 1e-6 else ('C0' if abs(l - 1) < 1e-6 else '0.6')  # NEW: colour by lambda

    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
    for l in np.unique(np.round(lam, 6)):
        ax[0].plot(js, js * l - 1, color=col(l), lw=1.2 if col(l) == '0.6' else 2.2)
    for j0, lab in [(1 / 3, '1/3'), (1., '1')]:
        ax[0].axvline(j0, color='k', lw=0.6, ls='--')
        ax[0].text(j0 + 0.02, 1.6, '$J=%s$' % lab, fontsize=12)
    ax[0].set_title(r'MF: $J\lambda-1$,  $\lambda\in$spec$(\theta)$')

    fac = np.tanh(alpha * js) / alpha
    for l, m in set(zip(np.round(lam_b, 6), np.round(mu_b.real, 6))):    # CHANGED: belief modes by lambda
        ax[1].plot(js, fac * m - 1, color=col(l), lw=1.2 if col(l) == '0.6' else 2.2)
    for s in (1, -1):                                                    # NEW: loop modes, dotted
        ax[1].plot(js, s * fac * alpha - 1, color='0.75', lw=1, ls=':')
    ax[1].axvline(jstar_closed(alpha), color='k', lw=0.6, ls='--')
    ax[1].text(jstar_closed(alpha) + 0.02, 1.6, r'$J^*=%.3f$' % jstar_closed(alpha),
               fontsize=12)
    if np.isfinite(j2):
        ax[1].axvline(j2, color='C0', lw=0.6, ls='--')
        ax[1].text(j2 + 0.02, 1.3, r'$J_2=%.3f$' % j2, fontsize=12, color='C0')
    ax[1].set_title(r'FBP ($\alpha=%.1f$): belief modes, coloured by $\lambda$' % alpha)

    for a in ax[:2]:
        a.axhline(0, color='k', lw=0.9, ls=':')
        a.set_xlabel('coupling $J$'); a.set_xlim(0, js[-1]); a.set_ylim(-2.2, 1.9)
    ax[0].set_ylabel('flow eigenvalue (real part)')

    if j_show is None:
        j_show = js[-1]
    c_show = np.tanh(alpha * j_show) / alpha
    ax[2].axvspan(0, 10, color=THEME, alpha=0.08, lw=0)
    ax[2].axvline(0, color='k', lw=0.9, ls=':')
    ax[2].axhline(0, color='k', lw=0.5)
    pts = [(c_show * m - 1, l) for l, m in zip(lam_b, mu_b)] + \
          [(s * c_show * alpha - 1, None) for s in (1, -1) for _ in range((E - len(mu_b)) // 2)]  # CHANGED: belief + loop
    keys = [(round(z.real, 5), round(z.imag, 5), l if l is None else round(l, 5)) for z, l in pts]
    for k in set(keys):
        z, l = complex(k[0], k[1]), k[2]
        n = keys.count(k)
        if l is None:
            ax[2].plot(z.real, z.imag, 'o', mfc='w', mec='0.5', ms=9)
            ax[2].text(z.real + 0.06, z.imag - 0.18, r'$\times%d$' % n, fontsize=10, color='0.5')
        else:
            ax[2].plot(z.real, z.imag, 'o', color=col(l), ms=9)
            ax[2].text(z.real + 0.06, z.imag + 0.06, r'$\times%d$' % n, fontsize=11, color=col(l))
    zr = [z.real for z, _ in pts]
    ax[2].set_xlim(min(-2.2, min(zr) - 0.3), max(1.2, max(zr) + 0.4))
    ax[2].set_xlabel('Re (growth rate)'); ax[2].set_ylabel('Im (oscillation frequency)')
    ax[2].set_title(r'FBP flow spectrum at $J=%.2f$ (hollow: loop)' % j_show)

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(DATA_FOLDER + '%s.%s' % (name, ext), dpi=400,
                    bbox_inches='tight')
    return fig


def plot_flow_spectrum(alpha=1.0, js=None, j_show=None, name='fbp_flow_spectrum'):  # CHANGED: j_show
    """MF vs FBP flow-Jacobian spectra over J, crossing the zero stability line.

    MF: eigenvalues J*lambda - 1 of J*theta - I at the center (lambda in
    spec(theta)). FBP: real parts (tanh(aJ)/a)*Re(mu) - 1 of the flow
    dM/dt=F(M)-M at the symmetric FP, all mu in spec(H_alpha). Right: all 24
    FBP flow eigenvalues at one coupling j_show (default: largest J), with
    multiplicities; right of the dotted line = unstable. Purple: percept
    (crosses at J*). Blue: next mode by real part."""
    j2 = second_crossing(alpha)
    if js is None:
        js = np.linspace(0., max(2., 1.2 * j2) if np.isfinite(j2) else 2., 300)
    lam = np.linalg.eigvals(at.THETA).real
    ev = np.linalg.eigvals(message_operator(alpha))                     # NEW: keep complex
    mu = np.unique(np.round(ev.real, 6))[::-1]                          # CHANGED: from ev

    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))                     # CHANGED: 3 panels
    for l in np.unique(np.round(lam, 6)):
        lead = abs(l - N_NEIGH) < 1e-6 or abs(l - 1) < 1e-6
        ax[0].plot(js, js * l - 1, color=THEME if abs(l - N_NEIGH) < 1e-6 else
                   ('C0' if abs(l - 1) < 1e-6 else '0.6'), lw=2.2 if lead else 1.2)
    for j0, lab in [(1 / 3, '1/3'), (1., '1')]:
        ax[0].axvline(j0, color='k', lw=0.6, ls='--')
        ax[0].text(j0 + 0.02, 1.6, '$J=%s$' % lab, fontsize=12)
    ax[0].set_title(r'MF: $J\lambda-1$,  $\lambda\in$spec$(\theta)$')

    fac = np.tanh(alpha * js) / alpha
    for m in mu:
        c = THEME if abs(m - mu[0]) < 1e-6 else ('C0' if abs(m - mu[1]) < 1e-6 else '0.6')
        ax[1].plot(js, fac * m - 1, color=c, lw=1.2 if c == '0.6' else 2.2)
    ax[1].axvline(jstar_closed(alpha), color='k', lw=0.6, ls='--')
    ax[1].text(jstar_closed(alpha) + 0.02, 1.6, r'$J^*=%.3f$' % jstar_closed(alpha),
               fontsize=12)
    if np.isfinite(j2):
        ax[1].axvline(j2, color='C0', lw=0.6, ls='--')
        ax[1].text(j2 + 0.02, 1.3, r'$J_2=%.3f$' % j2, fontsize=12, color='C0')
    ax[1].set_title(r'FBP ($\alpha=%.1f$): $\frac{\tanh\alpha J}{\alpha}$Re$\,\mu-1$,'
                    r'  $\mu\in$spec$(H_\alpha)$' % alpha)

    for a in ax[:2]:                                                     # CHANGED: first two only
        a.axhline(0, color='k', lw=0.9, ls=':')
        a.set_xlabel('coupling $J$'); a.set_xlim(0, js[-1]); a.set_ylim(-2.2, 1.9)
    ax[0].set_ylabel('flow eigenvalue (real part)')

    if j_show is None:                                                   # NEW: complex-plane snapshot
        j_show = js[-1]
    z = np.tanh(alpha * j_show) / alpha * ev - 1                         # all 24 flow eigenvalues at j_show
    ax[2].axvspan(0, 10, color=THEME, alpha=0.08, lw=0)                  # unstable half-plane
    ax[2].axvline(0, color='k', lw=0.9, ls=':')
    ax[2].axhline(0, color='k', lw=0.5)
    vals, cnt = np.unique(np.round(z, 6), return_counts=True)            # merge degenerate modes
    for v, n in zip(vals, cnt):
        m = (v + 1) * alpha / np.tanh(alpha * j_show)                    # back to mu, for the colour
        c = THEME if abs(m - mu[0]) < 1e-4 else ('C0' if abs(m.real - mu[1]) < 1e-4 else '0.5')
        ax[2].plot(v.real, v.imag, 'o', color=c, ms=9)
        ax[2].text(v.real + 0.06, v.imag + 0.06, r'$\times%d$' % n, fontsize=11, color=c)
    ax[2].set_xlim(min(-2.2, z.real.min() - 0.3), max(1.2, z.real.max() + 0.4))
    ax[2].set_xlabel('Re (growth rate)'); ax[2].set_ylabel('Im (oscillation frequency)')
    ax[2].set_title(r'FBP flow spectrum at $J=%.2f$' % j_show)

    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(DATA_FOLDER + '%s.%s' % (name, ext), dpi=400,
                    bbox_inches='tight')
    return fig


def merge_solutions(existing, new, atol=1e-3):
    """Append only the genuinely new solution vectors (dedup by closeness)."""
    for q in new:
        if not any(np.allclose(q, u, atol=atol) for u in existing):
            existing.append(q)
    return existing


def mf_fp_solutions(j, scales=(0.2, 0.5, 1., 1.8, 3.), noise=0.15, seed=0,
                    theta=None):
    """Distinct MF fixed-point spin vectors via dense -1/0/+1 corner seeding.

    Seeds every node pattern at several magnitudes (plus jitter) and root-finds
    m = tanh(J theta m). Recovers the full count (41 at J=2)."""
    import itertools
    from scipy.optimize import fsolve
    theta = at.THETA if theta is None else theta
    n = theta.shape[0]
    rng = np.random.default_rng(seed)
    sols = []
    for c in itertools.product([-1., 0., 1.], repeat=n):
        for s in scales:
            m, _, ok, _ = fsolve(at.mf_flow, np.array(c) * s + noise *
                                 rng.standard_normal(n), args=(j, 0, theta),
                                 full_output=True)
            if ok == 1 and np.abs(at.mf_flow(m, j, 0, theta)).max() < 1e-9:
                merge_solutions(sols, [m])
    return sols


def fbp_fp_solutions(j, alpha, nrand=700, seed=0):
    """Distinct FBP fixed points as MARGINAL vectors, from thousands of seeds.

    Seeds messages from random -1/0/+1 node patterns at magnitudes that scale
    with J (saturated percept messages ~J must be reachable); root-finds with the
    analytic Jacobian; dedups by MARGINALS (two message vectors with the same
    beliefs are one solution -- removes the saturation artifacts that otherwise
    explode the count at large J). Different seed => fresh seeds (accumulates)."""
    from scipy.optimize import fsolve
    rng = np.random.default_rng(seed)
    jac = lambda x, *a: message_jacobian(x, j, alpha)
    scales = (0.5, 1.5, max(3., 1.1 * j))
    seeds = [np.zeros(E)]
    for _ in range(nrand):
        p = rng.choice([-1., 0., 1.], N)
        for s in scales:
            seeds.append(np.array([s * p[i] for (i, _) in EDGES]))
    margs = []
    with np.errstate(all='ignore'):
        for s in seeds:
            m = fsolve(message_flow, s, args=(j, alpha, 0.), fprime=jac)
            if np.all(np.isfinite(m)) and np.abs(message_flow(m, j, alpha)).max() < 1e-8:
                merge_solutions(margs, [marginals(m)])
    return margs


def mf_fp_count(j, **kw):
    """Number of distinct MF fixed points (see mf_fp_solutions)."""
    return len(mf_fp_solutions(j, **kw))


def fbp_fp_count(j, alpha, nrand=700, seed=0):
    """Number of distinct FBP fixed points (see fbp_fp_solutions)."""
    return len(fbp_fp_solutions(j, alpha, nrand=nrand, seed=seed))


FP_CACHE = DATA_FOLDER + 'fp_count_sets.pkl'


def accumulate_fp_counts(js_mf, js_fbp, alphas, nrand=700, seed=0, reset=False,
                         only_missing=False, n_jobs=16, backend='loky',
                         cache=FP_CACHE):
    """Add one pass of seeds to the on-disk solution sets, per cell; counts grow.

    Call repeatedly with a DIFFERENT seed each time to pile on more seeds -- each
    (alpha, J) cell keeps the union of all distinct fixed points ever found, so
    the count is monotone and never loses earlier work. MF (dense + stable) is
    computed once per cell; FBP cells grow on every call. Cells run in parallel
    across cores (n_jobs=-1 = all; 1 = serial), with a tqdm progress bar. reset
    wipes the cache; only_missing fills just empty cells (for plotting). The
    cache is saved once per pass -- a kill loses at most the current pass, never
    the passes already accumulated."""
    import os
    import pickle
    from joblib import Parallel, delayed
    data = {} if (reset or not os.path.exists(cache)) \
        else pickle.load(open(cache, 'rb'))

    mf_tasks = [(('mf', round(j, 4)), j) for j in js_mf
                if ('mf', round(j, 4)) not in data]            # MF: compute once
    fbp_tasks = [(('fbp', round(a, 4), round(j, 4)), j, a)
                 for a in alphas for j in js_fbp
                 if not (only_missing and ('fbp', round(a, 4), round(j, 4)) in data)]

    def run(tasks, fn, desc):
        if not tasks:
            return []
        jobs = (delayed(fn)(t) for t in tasks)
        if n_jobs == 1:
            return [fn(t) for t in tqdm(tasks, desc=desc)]
        gen = Parallel(n_jobs=n_jobs, backend=backend,
                       return_as='generator')(jobs)
        return list(tqdm(gen, total=len(tasks), desc=desc))

    mf_res = run(mf_tasks, lambda t: mf_fp_solutions(t[1], seed=seed), 'MF')
    fbp_res = run(fbp_tasks,
                  lambda t: fbp_fp_solutions(t[1], t[2], nrand=nrand, seed=seed),
                  'FBP')

    for (key, _), sols in zip(mf_tasks, mf_res):
        data[key] = sols
    for (key, _, _), new in zip(fbp_tasks, fbp_res):
        data[key] = merge_solutions(data.get(key, []), new)
    pickle.dump(data, open(cache, 'wb'))

    mf = [len(data[('mf', round(j, 4))]) for j in js_mf]
    fbp = {a: [len(data[('fbp', round(a, 4), round(j, 4))]) for j in js_fbp]
           for a in alphas}
    return mf, fbp


def plot_fp_count(js_mf=None, js_fbp=None, alphas=(0.2, 0.3, 0.5, 1.0),
                  nrand=700, recompute=False, n_jobs=-1, name='fbp_fp_count'):
    """Number of fixed points vs J: mean field and FBP (colored by alpha).

    Reads the accumulated solution-set cache (run accumulate_fp_counts to fill or
    grow it); any missing cell is filled with one seed pass. recompute=True wipes
    and rebuilds. MF proliferates (-> 41 by J=2). FBP: alpha >= 1/2 stays at 3
    (single pitchfork); alpha < 1/2 grows face-type states at large J, heading
    back to the MF count as alpha -> 0."""
    if js_mf is None:
        js_mf = np.linspace(0.2, 2.5, 9)
    if js_fbp is None:
        js_fbp = np.linspace(0.2, 10., 20)
    mf, fbp = accumulate_fp_counts(js_mf, js_fbp, alphas, nrand=nrand, seed=0,
                                   reset=recompute, only_missing=True, n_jobs=n_jobs)
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(alphas)))

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(js_mf, mf, '-o', color='k', lw=2.5, ms=3, label='mean field', zorder=5)
    for a, c in zip(alphas, colors):
        ax.plot(js_fbp, fbp[a], '-o', color=c, lw=2, ms=4,
                label=r'FBP $\alpha=%.1f$' % a)
    ax.set_xlabel('coupling $J$')
    ax.set_ylabel('number of fixed points found')
    ax.set_title('fixed-point proliferation: mean field vs FBP')
    ax.legend(frameon=False, fontsize=12)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(DATA_FOLDER + '%s.%s' % (name, ext), dpi=400,
                    bbox_inches='tight')
    return fig


if __name__ == '__main__':
    # plot_bifurcation()
    plot_message_spectrum()
    plot_flow_spectrum_beliefs(alpha=0.1)
    plot_flow_spectrum_beliefs(alpha=1)
    plot_flow_spectrum_beliefs(alpha=1.4)
    plot_flow_spectrum_beliefs(alpha=2)
    # plot_transition()
    # plot_second_eig(alphas=(0.2, 0.35, 0.5, 1.0), js=None,
    #                     name='fbp_second_eig')
    # plt.show()
    g=(np.linspace(0.2,8,101), np.linspace(0.2,8,101),
       (0.1, 0.2, 0.4, 0.5, 1.0, 1.2))
    # g is j for mf, j for FBP and alphas for FBP
    # accumulate_fp_counts(*g, nrand=10_000, seed=0, reset=False)
    # plot_fp_count(*g)
