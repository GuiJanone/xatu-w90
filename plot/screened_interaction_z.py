"""Induced screened interaction along z at fixed in-plane q, from a q2d_atomic dump.

    Wbar(z, z') = W(z, z') - v(z, z') = A(z) R A(z')^T,    G = G' = 0 block,

evaluated with screened_interaction() of test/check_atomic_screening.py on a
fine z grid, for a source density on the atomic planes:

    point source on one plane (--plane Z):      Wbar(z) = Wbar(z, z_a)
    valence band maximum (--tb, --occupied):    Wbar(z) = sum_a w_a Wbar(z, z_a)

w_a is the sum of |c|^2 over the orbitals on plane a, summed over the bands
degenerate with the top valence band at --k and normalised to sum 1. With
overlaps in the tb.dat the coefficients are the Lowdin-orthogonalised ones, as
in XATU. Each curve is divided by max_z |v(z)| of the same source.

Expected: cusps at the atomic planes, from the delta-plane density of the
point-orbital model, and a smooth curve between them. The amplitude depends on
the screening band window and is not converged.

--smearing SIGMA adds the same source with every plane of the response smeared
into a Gaussian of width SIGMA (smeared_response), to show the point-plane limit.
The source itself stays a point charge, so its own cusp remains.

    python plot/screened_interaction_z.py <label>_q2d_atomic.dat --plane Z
        [--tb tb.dat --occupied N [--k KX KY KZ]] [--q-index I] [--area A]
        [--smearing SIGMA ...] [--output figure.png]

The figure is written to --output and the curves, as columns, next to it with
the extension .dat.
"""

import argparse
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "test"))
from check_atomic_screening import (  # noqa: E402
    cell_area,
    coulomb_blocks,
    read_atomic_screening,
    screened_interaction,
    smeared_response,
)

GRID_POINTS = 2001
GRID_MARGIN = 6.0  # Angstrom beyond the outermost planes
PLANE_TOLERANCE = 1e-6  # Angstrom, orbital centre to plane height
SOURCE_TOLERANCE = 0.05  # Angstrom, --plane to the nearest plane
DEGENERACY = 1e-4  # eV, bands taken as the valence band maximum
CAPTION = ("Cusps at atomic planes: delta-plane density of the point-orbital model. "
           "Amplitude depends on the screening band window; not converged.")


def read_tb(path):
    """Lattice, integer R, H(R), orbital centres and S(R) (None if absent) of a tb.dat.

    Same layout as Wannier90Configuration: header, lattice, num_wann, nrpts, the
    degeneracies, the H blocks, the r blocks, then the optional S blocks that
    crystal2wannier appends. H and S are divided by the degeneracies.
    """
    with open(path) as handle:
        handle.readline()
        lattice = np.array([handle.readline().split() for _ in range(3)], dtype=float)
        n = int(handle.readline())
        nR = int(handle.readline())
        degeneracy = []
        while len(degeneracy) < nR:
            degeneracy += [int(value) for value in handle.readline().split()]
        lines = (line for line in handle if line.strip())

        def block(columns):
            header = next(lines, None)
            if header is None:
                return None, None
            values = " ".join(itertools.islice(lines, n * n)).split()
            if len(values) != n * n * columns:
                raise ValueError("%s ends in the middle of a block" % path)
            values = np.array(values, dtype=float).reshape(n * n, columns)
            return np.array(header.split(), dtype=int), values

        def matrices(first):
            R, blocks = [], np.zeros((nR, n, n), dtype=complex)
            for r in range(nR):
                vector, values = block(4) if r or first is None else first
                i, j = values[:, 0].astype(int) - 1, values[:, 1].astype(int) - 1
                blocks[r, i, j] = (values[:, 2] + 1j * values[:, 3]) / degeneracy[r]
                R.append(vector)
            return np.array(R), blocks

        R, H = matrices(None)
        centres = None
        for r in range(nR):
            vector, values = block(8)
            if vector is None or (vector != R[r]).any():
                raise ValueError("%s: position blocks do not follow the Hamiltonian R order" % path)
            if not vector.any():
                diagonal = values[:, 0] == values[:, 1]
                order = np.argsort(values[diagonal, 0])
                centres = values[diagonal][order][:, [2, 4, 6]]
        first = block(4)
        S = None
        if first[0] is not None:
            R_overlap, S = matrices(first)
            if (R_overlap != R).any():
                raise ValueError("%s: overlap blocks do not follow the Hamiltonian R order" % path)
    return lattice, R, H, centres, S


def bloch(blocks, R, lattice, k):
    """sum_R M(R) exp(i k . R), with R in Cartesian coordinates."""
    phases = np.exp(1j * (R @ lattice) @ k)
    matrix = np.tensordot(phases, blocks, axes=1)
    if not np.allclose(matrix, matrix.conj().T, atol=1e-8):
        raise ValueError("Bloch matrix is not Hermitian at k = %s" % k)
    return matrix


def plane_index(heights, planes):
    """Index of the plane each height lies on."""
    distance = np.abs(heights[:, None] - planes[None, :])
    index = distance.argmin(axis=1)
    if (distance[np.arange(len(heights)), index] > PLANE_TOLERANCE).any():
        raise ValueError("an orbital centre lies on no plane of the dump; wrong tb.dat?")
    return index


def vbm_plane_weights(path, occupied, k, planes):
    """Per-plane weight of the valence band maximum at k, and the energies of its bands."""
    lattice, R, H, centres, S = read_tb(path)
    Hk = bloch(H, R, lattice, k)
    if S is not None:
        values, vectors = np.linalg.eigh(bloch(S, R, lattice, k))
        if values.min() <= 0:
            raise ValueError("overlap matrix is not positive definite at k = %s" % k)
        root = vectors @ np.diag(values ** -0.5) @ vectors.conj().T
        Hk = root @ Hk @ root
    energies, coefficients = np.linalg.eigh(Hk)
    top = occupied - 1
    bands = [band for band in range(occupied) if energies[top] - energies[band] < DEGENERACY]
    orbital_weight = (np.abs(coefficients[:, bands]) ** 2).sum(axis=1)
    weight = np.bincount(plane_index(centres[:, 2], planes), weights=orbital_weight, minlength=len(planes))
    print("tb.dat: %d orbitals, %s, VBM bands %s at E = %s eV"
          % (len(centres), "Lowdin-orthogonalised (overlaps present)" if S is not None else "no overlaps",
             [band + 1 for band in bands], np.round(energies[bands], 6)))
    return weight / weight.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dump", help="<label>_q2d_atomic.dat written by xatu")
    parser.add_argument("--plane", type=float, action="append", default=[],
                        help="height (Angstrom) of a plane holding a unit point source; may repeat")
    parser.add_argument("--tb", help="tb.dat of the same system, for the VBM source")
    parser.add_argument("--occupied", type=int, help="number of occupied bands (the xatu -w value)")
    parser.add_argument("--k", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                        help="k of the VBM, Cartesian 1/Angstrom (default Gamma)")
    parser.add_argument("--q-index", type=int, default=0, help="q point of the dump (default 0)")
    parser.add_argument("--area", type=float, help="cell area in Angstrom^2 (default: from the G list)")
    parser.add_argument("--smearing", type=float, action="append", default=[],
                        help="also plot with the planes smeared to Gaussians of this width; may repeat")
    parser.add_argument("--output", default="screened_interaction_z.png", help="figure file")
    args = parser.parse_args()
    if (args.tb is None) != (args.occupied is None):
        parser.error("--tb and --occupied go together")
    if not args.plane and args.tb is None:
        parser.error("give a source: --plane and/or --tb with --occupied")

    planes, G, points = read_atomic_screening(args.dump)
    q, matrices = points[args.q_index]
    if np.linalg.norm(q) < 1e-7:
        raise ValueError("q = 0: the G = 0 block is not defined there")
    area = args.area if args.area else cell_area(G)
    print("%d planes at %s Angstrom, %d G, q = %s 1/Angstrom (|q| = %.6g), cell area %.6g Angstrom^2"
          % (len(planes), np.round(planes, 4), len(G), q, np.linalg.norm(q), area))

    sources, labels = [], []
    for height in args.plane:
        index = np.abs(planes - height).argmin()
        if abs(planes[index] - height) > SOURCE_TOLERANCE:
            raise ValueError("no plane within %g Angstrom of %g" % (SOURCE_TOLERANCE, height))
        weight = np.zeros(len(planes))
        weight[index] = 1.0
        sources.append(weight)
        labels.append("point source, z = %.3f" % planes[index])
    if args.tb:
        weight = vbm_plane_weights(args.tb, args.occupied, np.array(args.k), planes)
        print("VBM plane weights: %s" % np.round(weight, 6))
        sources.append(weight)
        labels.append("VBM source")
    sources = np.array(sources).T

    z = np.linspace(planes.min() - GRID_MARGIN, planes.max() + GRID_MARGIN, GRID_POINTS)
    z = np.unique(np.concatenate((z, planes)))
    # G = G' = 0 block, from every grid height to every plane
    block = (slice(0, len(z)), slice(0, len(planes)))
    bare = coulomb_blocks(q, G, area, z, planes)
    induced = (screened_interaction(matrices["R"], q, G, planes, area, z, planes) - bare)[block]
    bare = bare[block].real
    if np.abs(induced.imag).max() > 1e-8 * np.abs(induced).max():
        raise ValueError("G = 0 block of W - v is not real")
    scale = np.abs(bare @ sources).max(axis=0)
    columns = [(induced.real @ sources) / scale]
    names = list(labels)

    for sigma in args.smearing:
        grid, R_grid, step = smeared_response(matrices["P"], q, G, planes, area, sigma)
        smeared = step ** 2 * coulomb_blocks(q, G, area, z, grid) @ R_grid @ coulomb_blocks(q, G, area, grid, planes)
        columns.append((smeared[block].real @ sources) / scale)
        names += ["%s, sigma %.3f" % (label, sigma) for label in labels]
    curves = np.hstack(columns)

    stem = os.path.splitext(args.output)[0]
    header = "|q| = %.6g 1/Angstrom; Wbar(z) / max|v(z)|. %s\nz(Angstrom)  %s" % (
        np.linalg.norm(q), CAPTION, "  |  ".join(names))
    np.savetxt(stem + ".dat", np.column_stack((z, curves)), header=header)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    for height in planes:
        axis.axvline(height, color="0.75", linestyle=":", linewidth=0.8)
    for index, name in enumerate(names):
        axis.plot(z, curves[:, index], linestyle="-" if index < len(labels) else "--", label=name)
    axis.axhline(0, color="0.5", linewidth=0.5)
    axis.set_xlabel(r"$z$ ($\AA$)")
    axis.set_ylabel(r"$\bar W(z)\,/\,|V|_\mathrm{max}$")
    axis.set_title(r"$|q| = %.3f\ \AA^{-1}$, dotted: atomic planes" % np.linalg.norm(q))
    axis.legend(fontsize=8)
    figure.text(0.01, 0.01, CAPTION, fontsize=6, wrap=True)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(args.output, dpi=200)
    print("wrote %s and %s.dat" % (args.output, stem))


if __name__ == "__main__":
    main()
