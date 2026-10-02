"""Independent check of the q2d_atomic plane screening written by XATU.

Only the plane heights, the G list, the q points and the susceptibility P are
taken from the `*_q2d_atomic.dat` file. Everything else is rebuilt here and
compared with what XATU wrote:

    B[g*n+a, g*n+b] = c_g exp(-|q+G_g| |z_a - z_b|),  c_g = e / (2 eps0 A |q+G_g|)
    R = (I - P B)^-1 P
    W = B + B R B

The cell area A comes from the G list (the two shortest non parallel G span the
reciprocal cell), or from --area when the file holds G = 0 only.

With --averaged, the q2d_averaged response to a z-uniform external potential,

    M[g, g'] = delta_gg' + (1/L) integral_lo^hi dz sum_ab v_g(z, z_a) R[ga, g'b],

is computed by Gauss-Legendre quadrature instead of XATU's closed form and
compared with a `*_invepsilon.dat` written by write_screening in q2d_averaged
mode for the same q points.

With --smearing, each plane is replaced by a normalized Gaussian of width sigma
and the Dyson equation is solved on a z grid. This is the continuous-z problem
the plane model is the sigma -> 0 limit of, so the printed error must fall as
sigma shrinks.

    python test/check_atomic_screening.py <prefix>_q2d_atomic.dat [--area A]
        [--zmin Z --zmax Z] [--averaged <prefix>_invepsilon.dat] [--smearing]
"""

import argparse
import itertools
import sys

import numpy as np
from scipy.linalg import block_diag

HEADER = "# xatu_q2d_atomic_v1"
MATRICES = ("P", "B", "R", "W", "epsilon_at", "inverse_epsilon_at")

# Same rounded constants as SystemTB.hpp, so the comparison is not limited by them.
ELECTRON_CHARGE = 1.6021766e-19
VACUUM_PERMITTIVITY = 8.8541878e-12
# e / (2 eps0) in eV Angstrom: with A in Angstrom^2 and |q+G| in 1/Angstrom, c_g is in eV.
COULOMB = ELECTRON_CHARGE / (2 * VACUUM_PERMITTIVITY) * 1e10
# XATU drops the Coulomb block of any |q+G| below this; the BSE adds that head separately.
SINGULAR_CUTOFF = 1e-7

TOLERANCE = 1e-9
QUADRATURE_NODES = 64
SIGMAS = (0.4, 0.2, 0.1, 0.05)
POINTS_PER_SIGMA = 4
GAUSSIAN_REACH = 5


def read_floats(tokens, count):
    values = list(itertools.islice(tokens, count))
    if len(values) != count:
        raise ValueError("file ends in the middle of a block")
    return np.array(values, dtype=float)


def expect(tokens, label):
    found = next(tokens, None)
    if found != label:
        raise ValueError("expected %r, found %r" % (label, found))


def read_atomic_screening(path):
    """Return plane heights, G list and one (q, matrices) pair per q point."""
    with open(path) as handle:
        if handle.readline().strip() != HEADER:
            raise ValueError("%s is not a %s file" % (path, HEADER[2:]))
        tokens = iter([token for line in handle if not line.startswith("#") for token in line.split()])

    expect(tokens, "planes")
    z = read_floats(tokens, int(next(tokens)))
    expect(tokens, "G")
    G = read_floats(tokens, 3 * int(next(tokens))).reshape(-1, 3)

    points = []
    for label in tokens:
        if label != "q":
            raise ValueError("expected 'q', found %r" % label)
        next(tokens)
        q = read_floats(tokens, 3)
        matrices = {}
        for name in MATRICES:
            expect(tokens, name)
            size = int(next(tokens))
            pairs = read_floats(tokens, 2 * size * size).reshape(size, size, 2)
            matrices[name] = pairs[..., 0] + 1j * pairs[..., 1]
        points.append((q, matrices))
    if not points:
        raise ValueError("%s holds no q points" % path)
    return z, G, points


def read_averaged_inverse(path, ng):
    """Stacked ng x ng complex matrices, one per q point, as write_screening writes them."""
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != 2 * ng or values.shape[0] % ng:
        raise ValueError("%s does not hold %d x %d matrices" % (path, ng, ng))
    matrices = values[:, 0::2] + 1j * values[:, 1::2]
    return matrices.reshape(-1, ng, ng)


def cell_area(G):
    """Real space cell area from the G list; every G must be an integer combination of the two used."""
    vectors = G[np.linalg.norm(G, axis=1) > 1e-9, :2]
    vectors = vectors[np.argsort(np.linalg.norm(vectors, axis=1))]
    for b1, b2 in itertools.combinations(vectors, 2):
        reciprocal_area = abs(b1[0] * b2[1] - b1[1] * b2[0])
        if reciprocal_area > 1e-6 * np.linalg.norm(b1) * np.linalg.norm(b2):
            coefficients = np.linalg.solve(np.column_stack([b1, b2]), vectors.T)
            if not np.allclose(coefficients, np.round(coefficients), atol=1e-6):
                raise ValueError("the G list is not a lattice; pass --area")
            return (2 * np.pi) ** 2 / reciprocal_area
    raise ValueError("the G list does not span the plane; pass --area")


def coulomb_prefactors(q, G, area):
    """|q+G| and c_g for every G, with the singular channel set to zero."""
    k = np.linalg.norm(q + G, axis=1)
    c = np.where(k >= SINGULAR_CUTOFF, COULOMB / (area * np.maximum(k, SINGULAR_CUTOFF)), 0.0)
    return k, c


def coulomb_blocks(q, G, area, left, right):
    """Block diagonal in G: c_g exp(-|q+G| |left_i - right_j|)."""
    distance = np.abs(left[:, None] - right[None, :])
    k, c = coulomb_prefactors(q, G, area)
    return block_diag(*[cg * np.exp(-kg * distance) for kg, cg in zip(k, c)]).astype(complex)


def screened_interaction(R, q, G, planes, area, z, zp):
    """W(z, z') = v(z, z') + A(z) R A(z')^T at any heights, from the plane solve.

    Index order G*len(z)+i by G*len(zp)+j, as for the plane matrices.
    """
    to_planes = coulomb_blocks(q, G, area, z, planes)
    from_planes = coulomb_blocks(q, G, area, planes, zp)
    return coulomb_blocks(q, G, area, z, zp) + to_planes @ R @ from_planes


def solve_planes(P, B):
    identity = np.eye(len(P))
    R = np.linalg.solve(identity - P @ B, P)
    return {
        "B": B,
        "R": R,
        "W": B + B @ R @ B,
        "epsilon_at": identity - B @ P,
        "inverse_epsilon_at": identity + B @ R,
    }


def window_average(k, c, sources, lo, hi):
    """(1/(hi-lo)) integral_lo^hi c exp(-k |z - s|) dz for every source height s.

    Gauss-Legendre on each piece between the kinks at the sources.
    """
    nodes, weights = np.polynomial.legendre.leggauss(QUADRATURE_NODES)
    kinks = sources[(sources > lo) & (sources < hi)]
    breaks = np.unique(np.concatenate(([lo, hi], kinks)))
    total = np.zeros(len(sources))
    for start, end in zip(breaks[:-1], breaks[1:]):
        z = 0.5 * (end - start) * nodes + 0.5 * (end + start)
        total += 0.5 * (end - start) * weights @ np.exp(-k * np.abs(z[:, None] - sources[None, :]))
    return c * total / (hi - lo)


def averaged_inverse(R, q, G, heights, area, lo, hi, measure=1.0):
    """M = I + J R T, with R acting on densities sampled at `heights`.

    `measure` is the integration weight of one height: 1 for delta planes,
    the grid step for a density sampled on a z grid.
    """
    n, ng = len(heights), len(G)
    k, c = coulomb_prefactors(q, G, area)
    J = np.zeros((ng, ng * n))
    T = np.zeros((ng * n, ng))
    for g in range(ng):
        J[g, g * n:(g + 1) * n] = window_average(k[g], c[g], heights, lo, hi)
        T[g * n:(g + 1) * n, g] = 1
    return np.eye(ng) + measure ** 2 * J @ R @ T


def smeared_response(P, q, G, z, area, sigma):
    """Density response with each plane smeared into a Gaussian of width sigma.

    P_ab still fixes how much charge each plane responds with; the Gaussians only
    spread it in z. The Dyson equation is solved on a z grid, rho = P (phi + V rho),
    with every z integral a sum times the grid step. Returns the grid, the response
    R on it, and the step, which is the integration weight of one grid point.
    """
    step = sigma / POINTS_PER_SIGMA
    reach = GAUSSIAN_REACH * sigma
    grid = np.arange(z.min() - reach, z.max() + reach + step / 2, step)
    grid = grid[np.abs(grid[:, None] - z[None, :]).min(axis=1) <= reach]

    shape = np.exp(-0.5 * ((grid[:, None] - z[None, :]) / sigma) ** 2)
    shape /= step * shape.sum(axis=0)
    spread = block_diag(*[shape] * len(G))

    P_grid = spread @ P @ spread.T
    V_grid = coulomb_blocks(q, G, area, grid, grid)
    R_grid = np.linalg.solve(np.eye(len(P_grid)) - step ** 2 * P_grid @ V_grid, P_grid)
    return grid, R_grid, step


def smeared_inverse(P, q, G, z, area, lo, hi, sigma):
    """Averaged response M of the Gaussian-smeared planes; see smeared_response."""
    grid, R_grid, step = smeared_response(P, q, G, z, area, sigma)
    return averaged_inverse(R_grid, q, G, grid, area, lo, hi, measure=step)


def relative_error(reference, value):
    scale = np.linalg.norm(value)
    return np.linalg.norm(reference - value) / (scale if scale > 0 else 1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dump", help="<prefix>_q2d_atomic.dat written by xatu")
    parser.add_argument("--area", type=float, help="cell area in Angstrom^2 (default: from the G list)")
    parser.add_argument("--zmin", type=float, help="averaging window bottom (default: lowest plane)")
    parser.add_argument("--zmax", type=float, help="averaging window top (default: highest plane)")
    parser.add_argument("--averaged", help="<prefix>_invepsilon.dat from write_screening in q2d_averaged mode")
    parser.add_argument("--smearing", action="store_true", help="show convergence of a Gaussian-smeared solve")
    args = parser.parse_args()

    z, G, points = read_atomic_screening(args.dump)
    area = args.area if args.area else cell_area(G)
    lo = z.min() if args.zmin is None else args.zmin
    hi = z.max() if args.zmax is None else args.zmax
    averaging = hi > lo
    xatu_averaged = read_averaged_inverse(args.averaged, len(G)) if args.averaged else None
    if xatu_averaged is not None and len(xatu_averaged) != len(points):
        raise ValueError("%s has %d q points, the dump has %d" % (args.averaged, len(xatu_averaged), len(points)))

    print("%d planes, %d G, %d q points, cell area %.10g Angstrom^2" % (len(z), len(G), len(points), area))
    if averaging:
        print("averaging window [%.10g, %.10g] Angstrom" % (lo, hi))
    print("relative errors against XATU, tolerance %.0e" % TOLERANCE)

    worst = 0.0
    for iq, (q, xatu) in enumerate(points):
        B = coulomb_blocks(q, G, area, z, z)
        ours = solve_planes(xatu["P"], B)
        errors = {name: relative_error(ours[name], xatu[name]) for name in ours}
        line = "q = (%.6g, %.6g):" % (q[0], q[1])
        line += "".join("  %s %.1e" % (name, error) for name, error in errors.items())
        if averaging:
            M = averaged_inverse(ours["R"], q, G, z, area, lo, hi)
            line += "  epsilon_M %.10g" % (1 / M[0, 0].real)
            if xatu_averaged is not None:
                errors["averaged"] = relative_error(M, xatu_averaged[iq])
                line += "  averaged %.1e" % errors["averaged"]
        print(line)
        worst = max(worst, max(errors.values()))

        if args.smearing and averaging:
            for sigma in SIGMAS:
                M_smeared = smeared_inverse(xatu["P"], q, G, z, area, lo, hi, sigma)
                print("    sigma %.3f Angstrom: epsilon_M %.10g, |M_sigma - M_planes| / |M_planes| %.2e"
                      % (sigma, 1 / M_smeared[0, 0].real, relative_error(M_smeared, M)))

    passed = worst <= TOLERANCE
    print("%s: largest relative error %.2e" % ("PASS" if passed else "FAIL", worst))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
