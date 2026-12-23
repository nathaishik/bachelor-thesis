"""Fast LAMMPS trajectory reader + FFT time correlations (replaces the per-frame OVITO loop)."""
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=2)
def read_lammpstrj(filename):
    """Read a text LAMMPS dump with a constant atom count and box.

    Returns (steps, pos, mu, box, types): steps (T,), unwrapped xy positions (T, N, 2) sorted by id,
    xy dipole orientation (T, N, 2) or None, box lengths (Lx, Ly), particle types (N,) int from the
    first frame (all ones if the dump has no type column).
    """
    with open(filename) as f:
        lines = f.read().splitlines()

    n_atoms = int(lines[3])
    F = 9 + n_atoms                          # lines per frame
    T = len(lines) // F
    assert lines[(T - 1) * F] == "ITEM: TIMESTEP", "atom count changes between frames?"
    lines = lines[:T * F]                    # drop a partially written last frame, if any

    cols = lines[8].split()[2:]              # "ITEM: ATOMS id type x y z mux muy muz"
    lo_hi = [np.array(lines[k].split()[:2], dtype=float) for k in (5, 6)]
    box = np.array([hi - lo for lo, hi in lo_hi])

    steps = np.array(lines[1::F], dtype=np.int64)

    atom_lines = [lines[k * F + 9 + j] for k in range(T) for j in range(n_atoms)]
    data = np.array(" ".join(atom_lines).split(), dtype=float).reshape(T, n_atoms, len(cols))
    del atom_lines, lines

    order = np.argsort(data[:, :, cols.index("id")], axis=1)
    data = np.take_along_axis(data, order[:, :, None], axis=1)

    if "xu" in cols:                         # already unwrapped
        pos = data[:, :, [cols.index("xu"), cols.index("yu")]]
    else:
        if "x" in cols:
            pos = data[:, :, [cols.index("x"), cols.index("y")]]
        else:                                # scaled coordinates
            pos = data[:, :, [cols.index("xs"), cols.index("ys")]] * box
        # unwrap: minimum image on each frame-to-frame jump (needs jump < L/2 between dumps)
        d = np.diff(pos, axis=0)
        d -= box * np.round(d / box)
        pos = np.concatenate([pos[:1], pos[:1] + np.cumsum(d, axis=0)])

    mu = data[:, :, [cols.index("mux"), cols.index("muy")]] if "mux" in cols else None
    types = (data[0, :, cols.index("type")].astype(np.int64) if "type" in cols
             else np.ones(n_atoms, dtype=np.int64))
    return steps, pos, mu, box, types


def uniform_tail(steps):
    """Index of the first frame of the trailing run with uniform output spacing."""
    dstep = np.diff(steps)
    bad = np.where(dstep != dstep[-1])[0]
    return bad[-1] + 1 if len(bad) else 0


def _autocorr_sum(x):
    """sum_{t} x(t) . x(t+m) over t, for every lag m. x: (T, ...) -> (T, ...) summed over the last axis."""
    T = len(x)
    n = 1 << (2 * T - 1).bit_length()        # zero-padded, power of two
    X = np.fft.rfft(x, n=n, axis=0)
    ac = np.fft.irfft(X * np.conj(X), n=n, axis=0)[:T]
    return ac.sum(axis=-1)


def msd_fft(r):
    """MSD(m) = < |r(t+m) - r(t)|^2 > over t and particles. r: (T, N, D). O(T log T)."""
    T = len(r)
    r = r - r.mean(axis=0)                                 # MSD is shift-invariant; keeps FFT round-off small
    D = (r ** 2).sum(axis=-1)                              # (T, N)
    P = np.concatenate([np.zeros((1,) + D.shape[1:]), np.cumsum(D, axis=0)])   # P[j] = sum_{k<j} D[k]
    m = np.arange(T)
    count = (T - m)[:, None]
    S1 = (P[T - m] + P[T] - P[m]) / count                  # <|r(t)|^2 + |r(t+m)|^2>
    S2 = _autocorr_sum(r) / count                          # <r(t) . r(t+m)>
    return (S1 - 2 * S2).mean(axis=1)


def corr_fft(u):
    """C(m) = < u(t) . u(t+m) > over t and particles. u: (T, N, D). O(T log T)."""
    T = len(u)
    return (_autocorr_sum(u) / (T - np.arange(T))[:, None]).mean(axis=1)

def rdf_fft(pos, box, dr=0.5, rmax=None, h=None, pos_b=None):
    """Radial distribution function g(r) in a periodic 2D box via FFT density autocorrelation.

    pos: (T, N, 2) positions (wrapped or unwrapped), box: (Lx, Ly). Each frame's particles are
    binned onto a grid of cell size ~h (default dr/4); |FFT|^2 of that density gives the pair
    counts at every grid displacement (minimum image comes free from the periodic FFT), O(M log M)
    per frame for M grid cells instead of O(N^2). The self term is removed and each r-shell is
    normalised by the number of grid cells it contains, so an ideal gas gives g = 1 exactly.
    With pos_b (T, N_b, 2), gives the cross g_ab(r) between pos and pos_b instead (from the
    cross-spectrum R_a R_b*, no self term, pair density N_a N_b / A).
    Returns (r, g): bin centres and g(r) averaged over frames, for r < rmax (default min(box)/2).
    """
    pos = np.asarray(pos, dtype=float)
    T, N, _ = pos.shape
    cross = pos_b is not None
    if cross:
        pos_b = np.asarray(pos_b, dtype=float)
        Nb = pos_b.shape[1]
        if N < 1 or Nb < 1:
            raise ValueError(f"cross g(r) needs particles of both kinds, got {N} and {Nb}")
    elif N < 2:
        raise ValueError(f"g(r) needs at least 2 particles, got {N}")
    box = np.asarray(box, dtype=float)
    if rmax is None:
        rmax = box.min() / 2
    if h is None:
        h = dr / 4
    nx, ny = (int(np.ceil(L / h)) for L in box)
    hx, hy = box[0] / nx, box[1] / ny

    # pair counts summed over frames at every grid displacement
    acc = np.zeros((nx, ny))
    def cells_of(p):
        ix = np.floor((p[..., 0] % box[0]) / hx).astype(np.int64) % nx    # (T, N)
        iy = np.floor((p[..., 1] % box[1]) / hy).astype(np.int64) % ny
        return ix * ny + iy

    def spectrum(flat_k):
        rho = np.bincount(flat_k, minlength=nx * ny).reshape(nx, ny).astype(float)
        return np.fft.rfft2(rho)

    flat = cells_of(pos)
    flat_b = cells_of(pos_b) if cross else None
    for k in range(T):
        R = spectrum(flat[k])
        if cross:
            # sum_ij delta(x - (r_bj - r_ai)): counts b-particles at displacement x from a-particles
            acc += np.fft.irfft2(np.conj(R) * spectrum(flat_b[k]), s=(nx, ny))
        else:
            power = R.real ** 2 + R.imag ** 2      # |R|^2, real
            acc += np.fft.irfft2(power, s=(nx, ny))
    if not cross:
        acc[0, 0] -= T * N                  # remove i == j

    # |displacement| of every grid cell (signed, minimum image), then shell sums
    dx = np.fft.fftfreq(nx) * nx * hx
    dy = np.fft.fftfreq(ny) * ny * hy
    dist = np.hypot(dx[:, None], dy[None, :]).ravel()
    nbins = int(np.floor(rmax / dr))
    keep = dist < nbins * dr
    b = (dist[keep] / dr).astype(np.int64)
    pairs = np.bincount(b, weights=acc.ravel()[keep], minlength=nbins)
    cells = np.bincount(b, minlength=nbins)

    density = (N * Nb if cross else N * (N - 1)) / (box[0] * box[1])        # pair density per unit area, per frame
    with np.errstate(invalid="ignore", divide="ignore"):
        g = pairs / (T * density * cells * hx * hy)
    r = (np.arange(nbins) + 0.5) * dr
    return r, g
