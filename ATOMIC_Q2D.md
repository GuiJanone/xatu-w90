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
- `src/ExcitonTBAtomic.cpp`: also the optional z-site decomposition of the direct
  term and its writer; `src/ScreeningConfiguration.cpp` parses its two keys.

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

## Optional z-site decomposition of the BSE direct term

This is a read-only diagnostic on top of the BSE above. It is disabled unless
requested and changes nothing when it is off.

For a converged exciton `lambda` it evaluates

```text
E_ab(lambda) = <A^lambda| K^d_ab |A^lambda>
```

`K^d` is the direct-interaction part of the Bethe-Salpeter Hamiltonian exactly as
`BShamiltonian` assembles it, `K^d_ij = -D_ij`, so a bound exciton has a negative
`E_direct` and the sign convention is that of `HBS`. `K^d_ab` retains only the
ordered z-site pair `(a,b)` of `W[Ga,G'b]`; the full `G,G'` local-field sum stays
inside each entry. By construction

```text
sum_ab E_ab(lambda) = E_direct(lambda) = <A^lambda| K^d |A^lambda>
```

Sites are the same groups of exactly equal atomic heights the screening already
uses, in the same order. No species, layer or plane grouping is done here;
`a`, `z_a`, `b`, `z_b` and `E_ab` are written out and everything downstream
(layer assignment, intra/interlayer sums, plots) stays in post-processing.

The decomposition reuses the production contraction rather than reproducing it.
`atomicRPAInteractionTerm` takes an optional output matrix; on the production path
that pointer is null and the routine is unchanged. When it is set, the same
`rho_c`, `rho_v`, `W`, q folding, G and site ordering, gauge, `1/totalCells`
normalization and `q=0` scalar head are regrouped so each ordered site pair keeps
its own entry. The `q=0` head enters only through the `G=0` block, so it splits
site by site and is included in the `a,b` sum; it is not left out because
production handles it separately.

The contraction with `A^lambda` repeats the triangular basis-pair loop of
`BShamiltonian` with the same coefficients and the same Hermitization: `-D_ij`
above the diagonal, its conjugate below, `-Re(D_ii)` on it. The `(i,j)` and
`(j,i)` elements therefore drop conjugate contributions into the same `(a,b)`
entry, so each `E_ab` comes out real and the total is real. Nothing is discarded
by that: the imaginary column is still written, and each `E_ab` is stored complex
so the file can carry a complex decomposition unchanged. `E_ab` is not symmetric
in `a,b` -- `rho_c` sits on the `a` side and `rho_v` on the `b` side -- and that
asymmetry is preserved.

Enable it from the screening configuration, which already selects `q2d_atomic`:

```text
# zdecomposition.states
3
# zdecomposition.statelist
5
```

`zdecomposition.states` decomposes the lowest N exciton states;
`zdecomposition.statelist` adds explicit 1-based indices, matching the printed
spectrum. Either key alone is enough; both require `screening.mode = q2d_atomic`
and `function = exciton`. Only states actually stored by the diagonalization
(`-n`) can be requested. The cost is roughly one extra BSE assembly pass, so
request a few states, not hundreds.

Output goes to `<label>_zdecomposition.dat` in the
`xatu_q2d_atomic_zdecomposition_v1` format: the site heights, then one block per
exciton with its index, energy, `E_direct`, `sum_ab E_ab`, the absolute and
relative reconstruction residual, and `|E_direct - (E_lambda - <H0>)|`, followed
by `Nsites*Nsites` rows of `a b z_a z_b Re(E_ab) Im(E_ab)`. The last residual is
an independent check against the diagonalized Hamiltonian and is only defined
without exchange, where the BSE kernel is the direct term alone; with exchange it
is written as `nan`. `test/read_zdecomposition.py` reads the file and re-checks
the reconstruction outside XATU.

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

The z-site decomposition runs through the ordinary binary. Add the two
`zdecomposition.*` keys to a `function = exciton`, `screening.mode = q2d_atomic`
screening file and run as usual; a small bilayer MoS2 check takes well under a
minute on one node:

```sh
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 bin/xatu --w90 46 mos2_tb.dat \
  exciton.config -e -n 12 -z screening.config
python test/read_zdecomposition.py <label>_zdecomposition.dat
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

The z-site decomposition was checked on the toy two-plane model at one and seven
G vectors, at zero and finite total momentum, and with the `q=0` head both active
and disabled. In every case `sum_ab E_ab` reproduces the production direct term to
roundoff, `E_direct` matches `E_lambda - <H0>` of the diagonalized BSE to about
`1e-14` eV, and running the diagnostic leaves `HBS` and its eigenpairs bitwise
unchanged. Two separate BSE builds of the same input agree only to about `1e-17`
relative because the polarizability sum already depends on OpenMP scheduling; that
is pre-existing and is not fixed or hidden here.

On the native bilayer at a 6x6 BSE mesh, a 6x6 screening mesh, seven G vectors,
six atomic planes and an eight-band screening window, the four decomposed states
reconstruct the direct term to about `1e-15` eV absolute and relative, with
`|E_direct - (E_lambda - <H0>)|` of the same order and an exactly zero imaginary
total. The last digits move between runs with the thread count, for the same
reason the polarizability sum does. That mesh is far from converged and its
exciton energies are not production numbers; the check is on the decomposition, not on the spectrum.

Running the same bilayer input through the unmodified baseline binary and through
this branch, with the diagnostic off and then on, gives bitwise identical
`.eigval`, `.states` and `.kwf` files and bitwise identical excitonic and
single-particle conductivity outputs (`_ex`, `_ex_imag`, `_ex_osc`, `_sp`,
`_sp_imag`). The gtest parser suite was not rebuilt for this change: gtest is not
available in the environment used here.

These tests establish implementation agreement for the specified cases. They
do not converge the band window, k mesh, G cutoff, BSE mesh, or Gamma prescription,
and do not validate production MoS2 exciton energies.
