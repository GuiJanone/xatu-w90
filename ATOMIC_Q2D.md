# Analytically integrated point-density screening

`q2d_atomic` is an opt-in experimental backend. It preserves the current
point-orbital density model and electronic transition sums, but integrates its
atomic delta functions analytically before inversion. `q2d_averaged` now projects this inverse response after the atomic solve;
other screening modes are retained. This is an implementation of the atomic-space reformulation in
the PhD notes, not a finite-order rearrangement of the Chebyshev collocation
matrix.

## Equations and implementation

For the inverse-first `q2d_averaged` definition, configuration compatibility,
and matrix-output semantics, see [Q2D_AVERAGED.md](Q2D_AVERAGED.md).

Indices are ordered as `G*Nplanes + plane`. Only exactly equal atomic heights
are grouped. The full complex, phase-bearing orbital transition amplitudes are
summed within a plane **before** forming the outer products in the RPA sum.
The resulting matrix `P` is the point-density susceptibility, with the same
band denominators, auxiliary k mesh, spin factor, and in-plane phases as the
existing Chebyshev implementation.

For each non-singular in-plane transfer, define

```text
B[Ga,G'b] = delta[G,G'] c(q+G) exp(-|q+G| |za-zb|)
A[Gi,G'a] = delta[G,G'] c(q+G) exp(-|q+G| |zi-za|)
R = solve(I - P B, P)
W_at = B + B R B
W(z,z') = v(z,z') + A(z) R A(z')^T
```

`c` is the existing `coulomb_2D_FT` prefactor. The transpose in the final
expression concerns the real bare kernel; conjugation of electronic densities
belongs to their outer products and BSE contraction.

The direct BSE term is `t_c† W_at t_v / totalCells`, with the original reduced
q/BZ mapping and reciprocal-vector shifts. It samples the physical screened
interaction at the atomic planes. It does not reconstruct or sample a
distribution-valued inverse-dielectric kernel.

No Chebyshev polynomial enters this backend's screening solve or BSE contraction.
Arbitrary output coordinates can be supplied to `sampleAtomicScreenedInteraction`;
even these values are evaluated analytically. Chebyshev interpolation can still
be used externally to represent smooth output, but is not required. The old
`q2d_chebyshev` mode remains the finite-order comparison.

Source locations:

- `src/AtomicScreening.cpp`: bare kernel, linear solve, residual checks, exact
  thickness average.
- `src/ExcitonTBAtomic.cpp`: phase-preserving plane amplitudes, electronic RPA
  sum, q preparation, W cache, sampling, export, and BSE contraction.
- `src/ExcitonTB.cpp`: mode dispatch and cache invalidation.

## Gamma and output semantics

The existing `|q+G| < 1e-7` convention is retained: that bare Coulomb block is
omitted. At q=0 the stored W head and wings are therefore zero. The BSE adds
the existing scalar head prescription separately:

```text
W00_at_0 = 2 Re[double thickness average of W00(q0,z,z')]
q0 = percentage * nearest nonzero BSE mesh vector
```

The double average is now analytic, rather than a Chebyshev quadrature.
`percentage=0` disables that scalar correction. This preserves the prescription;
it does not establish its physical convergence. `cheb.zmin`, `cheb.zmax`, and
`cheb.margin` are reused **only for this averaging interval**. `cheb.order` is
unused and can be omitted. Nonzero-q W is independent of that interval.

The distinct `*_q2d_atomic.dat` format exports the plane heights, G vectors, q
points, and `P`, `B`, `R`, `W`, `epsilon_at=I-BP`, and
`inverse_epsilon_at=I+B R`. The latter two act on potentials **at the planes**;
they are not the old collocation operator, its continuum kernel, or epsilon_M.
The file excludes the separate scalar Gamma correction. Each matrix is written
in row-major order as real/imaginary pairs, following a `name dimension` line.
`test/compare_atomic_reference.py` contains a reader.

Legacy inverse-dielectric files cannot be loaded into this backend. It currently
supports lattice gauge only, matching the production diagnostic runs. Requests
for another gauge fail explicitly: the inherited public gauge accessor is a
value snapshot, so changing the shared gauge pipeline requires a separate fix
and validation. In-plane q and G are required.

## Running and testing

Build from a clean directory when changing the ExcitonTB class layout: the
existing Makefile does not track header dependencies.

```sh
make -j4 build
make xatu
bin/xatu examples/material_models/hBN.model \
  examples/excitonconfig/hBN_q2d_atomic.txt \
  -z examples/screeningconfig/hBN_q2d_atomic_screening.txt
```

The example computes screening. Change `function` to `exciton` to run the tiny
3x3 demonstration BSE. For library use, configure screening, initialize the BZ
mesh and Hamiltonian, then call `computeAtomicScreening(qPoints)`.

Bounded numerical tests, from the repository root:

```sh
g++ -O2 -Iinclude test/atomic_screening.cpp -L. -lxatu \
  -larmadillo -lopenblas -llapack -larpack -fopenmp -lgfortran \
  -o bin/atomic_screening_test
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 timeout 180 bin/atomic_screening_test unit
```

The tests compare two independent Dyson formulations; test complex local fields,
vacuum, translation/permutation covariance, singular-block omission, analytic
averaging against numerical integration, small-q stability, and singular-solve
rejection. A buckled two-plane hBN toy model tests BSE contraction at zero and
finite total momentum, one and seven G vectors, Gamma regularization, and
Chebyshev-order independence. High-order Chebyshev BSE comparisons approach the
atomic result without requiring monotonic convergence.

The MoS2 driver computes only three screening transfers, never a production BSE:

```sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 timeout 900 \
  bin/atomic_screening_test mos2 /path/to/mos2_tb.dat 46 /path/to/screening.config
python test/compare_atomic_reference.py atomic_mos2.dat \
  /path/to/convergence_diagnostics reference_comparison.json
```

For long remote work, dispatch these bounded commands through `nohup`, with
stdin detached and a log/status file, rather than leaving a foreground SSH
calculation running. The large MoS2 exciton benchmark remains for HPC.

## Validation scope

The native MoS2 `P` reproduces the independently recovered old-run susceptibility
within 5.6e-14 relative error at q=0.001, 0.2, and 1 inverse Angstrom. Atomic-plane
W agrees with that reference within 2.5e-10 (the largest error is at the smallest
q). This checks the full seven-G, six-plane electronic calculation, not only the
small model. The bilayer's 158 centres reduce exactly to six planes, yielding
42-dimensional screening matrices.

The existing parser regression suite gives the same six passes and one failure
(`FileParsing.W90fileParsing`, Hamiltonian hashes at tests.cpp:229) on the original
build and this branch. The pre-existing failure is not fixed or hidden here.

These tests establish implementation agreement for the specified cases. They
do not converge the band window, k mesh, G cutoff, BSE mesh, or Gamma prescription,
and do not validate production MoS2 exciton energies.
