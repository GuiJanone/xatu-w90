# Analytically integrated point-density screening

`q2d_atomic` is an opt-in experimental backend. It preserves the current
point-orbital density model and electronic transition sums, but integrates its
atomic delta functions analytically before inversion. `q2d_averaged` now projects this inverse response after the atomic solve;
other screening modes are retained. This is an implementation of the atomic-space reformulation in
the PhD notes.

## Equations and implementation

For the inverse-first `q2d_averaged` definition, configuration compatibility,
and matrix-output semantics, see [Q2D_AVERAGED.md](Q2D_AVERAGED.md).

Indices are ordered as `G*Nplanes + plane`. Only exactly equal atomic heights
are grouped. The full complex, phase-bearing orbital transition amplitudes are
summed within a plane **before** forming the outer products in the RPA sum.
The resulting matrix `P` is the point-density susceptibility, built from the
band denominators, auxiliary k mesh, spin factor, and in-plane phases of the
electronic structure.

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

W(z,z') at arbitrary heights follows from the `R` written to `*_q2d_atomic.dat`;
`screened_interaction` in `test/check_atomic_screening.py` evaluates it. The former finite-order comparison,
the `q2d_chebyshev` collocation backend, was removed after validating this one; it
is kept at the `chebyshev-final` tag, and `test/check_atomic_screening.py` repeats
the plane solve independently and shows it is the zero-width limit of a smeared
continuous-z solve.

Source locations:

- `src/AtomicScreening.cpp`: bare kernel, linear solve, residual checks, exact
  thickness average.
- `src/ExcitonTBAtomic.cpp`: phase-preserving plane amplitudes, electronic RPA
  sum, q preparation, W cache, sampling, export, and BSE contraction.
- `src/ExcitonTB.cpp`: mode dispatch and cache invalidation.
- `src/ExcitonTBAtomic.cpp`: also the optional z-plane decomposition of the direct
  term and its writer; `src/ScreeningConfiguration.cpp` parses its two keys.

## Gamma and output semantics

The existing `|q+G| < 1e-7` convention is retained: that bare Coulomb block is
omitted. At q=0 the stored W head and wings are therefore zero. The BSE adds
the scalar head separately, by the rule every screening mode shares
(`regularizedHead`, `setRegularizedHead`):

```text
q0      = percentage * nearest nonzero BSE mesh vector
V0      = bare 2D Coulomb interaction at q0
epsilon = bare / screened interaction at q0, both in the mode's own contraction
x       = epsilon - 1
W00(0)  = 2 V0 ln(1 + x) / x
```

This is the disk average of W over |q| < q0 (Pedro's thesis, Eq. C.20), evaluated
exactly for the Rytova-Keldysh form W = V/(1 + r0 q). At first order in x it is the
thesis's Eq. C.21, (2 - x) V0; unlike that truncation it stays positive for x >= 2.
For q2d_atomic, epsilon is the sum of the G=0 block of B over the sum of the G=0
block of W at q0, i.e. every ordered pair of planes weighted equally, because the
q=0 term multiplies plane-summed densities. No averaging window enters, so the
`zaverage.*` keys do not affect q2d_atomic. The other modes use: coulomb,
epsilon = 1 (head 2 V0); keldysh, 1 + r0 q0; 2d and q2d_legacy, epsilon_M(q0);
q2d_averaged, its window-averaged bare over screened interaction. The disk average
covers every direction, so with `isotropic false` in the screening file every rpa mode
averages epsilon over q0 and the perpendicular direction, which is exact to first order
for anisotropic screening; hexagonal and square lattices are isotropic at that order.
The log prints V0, epsilon, x and the head.

The head enters the BSE as -W00(0)/N_k times the identity, so it shifts every
exciton level rigidly and changes neither splittings, wavefunctions nor oscillator
strengths. This replaces two earlier conventions: 2 W(q0) in the atomic modes,
which screens at the disk edge and depended on the averaging window, and
(2 + x) V0 in 2d, q2d_legacy and keldysh, which carries the sign slip in the text
after the thesis's Eq. (6.18). `percentage=0` disables the head. The formula
assumes W keeps the Keldysh form inside the disk; for very thick slabs at small N
a numerical disk average of W may be needed.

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

## Optional z-plane decomposition of the BSE direct term

This is a read-only diagnostic on top of the BSE above. It is disabled unless
requested and changes nothing when it is off.

For a converged exciton `lambda` it evaluates

```text
E_ab(lambda) = <A^lambda| K^d_ab |A^lambda>
```

`K^d` is the direct-interaction part of the Bethe-Salpeter Hamiltonian exactly as
`BShamiltonian` assembles it, `K^d_ij = -D_ij`, so a bound exciton has a negative
`E_direct` and the sign convention is that of `HBS`. `K^d_ab` retains only the
ordered z-plane pair `(a,b)` of `W[Ga,G'b]`; the full `G,G'` local-field sum stays
inside each entry. By construction

```text
sum_ab E_ab(lambda) = E_direct(lambda) = <A^lambda| K^d |A^lambda>
```

`a` and `b` index z-planes, not individual atoms: the q2d_atomic screening already
groups atoms into one plane per distinct atomic height, and the diagnostic reuses
that grouping and its order unchanged. It introduces no grouping rule of its own,
and does no species or layer assignment. `a`, `z_a`, `b`, `z_b` and `E_ab` are
written out; everything downstream (layer assignment, degeneracy grouping,
intra/interlayer sums, plots) stays in post-processing.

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
above the diagonal, its conjugate below, `-Re(D_ii)` on it. It indexes basis rows
by `assembledBasis()`, the rows `BShamiltonian` actually used, because
`BShamiltonian(subset)` accepts a caller-supplied subset or reordering of the same
dimension. Using the default `basisStates` there instead gives a wrong `E_direct`
whose `sum_ab E_ab` reconstruction residual is still exactly zero, so that
reconstruction is not on its own evidence of correctness, and dimension agreement
is never used as the check.

Two guards run per state. The eigenpairs must solve the currently assembled `HBS`,
which rejects eigenvectors left over from an earlier assembly. Without exchange the
BSE kernel is the direct term alone, so

```text
<A|K^d|A> = <A|HBS|A> - <A|H0|A>
```

holds identically for any vector `A`, independently of how well the eigenvector
converged; that is asserted internally and is what fails loudly on a basis
mismatch. With exchange the kernel is `D - X`, the identity is unavailable, and
only the eigenpair guard applies. Neither guard is a reported quantity: they abort
the run rather than emit a number a reader would have to interpret.

Because of that Hermitization the `(i,j)` and `(j,i)` elements drop conjugate
contributions into the same `(a,b)` entry, so each `E_ab` comes out real and the
total is real. Nothing is discarded
by that: the imaginary column is still written, and each `E_ab` is stored complex
so the file can carry a complex decomposition unchanged. `E_ab` is not symmetric
in `a,b` -- `rho_c` sits on the `a` side and `rho_v` on the `b` side -- and that
asymmetry is preserved.

What the output looks like, on the coarse bilayer MoS2 check below: for the
lowest state the Mo-plane intralayer pairs dominate at `-0.249` eV each, the
largest interlayer pair is the Mo-Mo one across the gap at `-7.6e-4` eV, and the
interlayer pairs together are `-2.4e-3` eV, about `0.35%` of `E_direct`. That state
is predominantly intralayer *interaction energy*. The fifth level, requested
explicitly through `zdecomposition.statelist`, is the opposite: about `99%` of its
direct term is interlayer. These are contributions to the direct
interaction expectation value and nothing more: they are not electron or hole
layer-occupation probabilities, and reading occupations off them is not valid.
A layer-resolved occupation would need a separate wavefunction-based diagnostic.
The mesh used there is far from converged, so treat the split as an illustration
of the output, not as a converged result.

Enable it from the screening configuration, which already selects `q2d_atomic`:

```text
# zdecomposition.states
1 2 3 5
```

One optional key. The values are explicit 1-based exciton indices, matching the
printed spectrum; they are deduplicated and sorted. Absent key means the
diagnostic is disabled and nothing extra is computed. There is no range syntax
and no separate enable flag. It requires `screening.mode = q2d_atomic` and
`function = exciton`, and only states actually stored by the diagonalization
(`-n`) can be requested. The cost is roughly one extra BSE assembly pass, so
request a few states, not hundreds.

Each row carries the same quantity for two interactions. `W` is the screened
atomic interaction `W[Ga,G'b](q)`; `V` is the bare atomic Coulomb kernel
`delta_{G,G'} v_G(q; z_a, z_b)`, which is the `B` matrix the screening solve
already builds. Both are contracted with the **same** exciton eigenvector, the
same plane-resolved density factors, the same `G` sums, normalization,
Hermitization and `q=0` prescription, so

```text
Delta E_ab = E_ab[W] - E_ab[V]
```

isolates the effect of screening on that plane pair. `V` is **not** a second BSE
solve: reusing `A^lambda` is the whole point, since re-diagonalizing with `V`
would change the eigenvector and mix a wavefunction change into the difference.
`E_sum_V` is therefore the bare operator's expectation value on the screened
exciton state. It is not an exciton energy and not a binding energy.

The `q=0` treatment is shared by construction: the bare head is the same rule with
no screening (epsilon = 1), i.e. 2 V0 at the same `q0`.

Output goes to `<label>_zdecomposition.dat` in the
`xatu_q2d_atomic_zdecomposition_v4` format: the plane and state counts, the plane
heights, then one block per exciton with its index, energy, `E_direct_W`,
`E_sum_W`, `E_sum_V`, and the absolute and relative reconstruction residual,
followed by `Nplanes*Nplanes` rows of
`a b z_a z_b Re(E_ab_W) Im(E_ab_W) Re(E_ab_V) Im(E_ab_V)`, one per ordered pair.
`Delta E_ab` is deliberately not stored: it is exactly the difference of two
columns already present, so it belongs in post-processing.

The validation of the decomposition is `sum_ab E_ab = E_direct` to numerical
precision, and that is what the residual columns report. The bare side is checked
the same way and by the same construction: `E_sum_V` comes from the plane-resolved
matrices while `E_direct_V` comes from an independent scalar contraction, and they
must agree or the run aborts. An earlier
`hamiltonian_residual` column comparing `E_direct` against `E_lambda - <H0>` was
removed: it is undefined whenever exchange is active, so it was not an always
meaningful check. The equivalent identity is still asserted internally, where it
can abort rather than be silently written as `nan` (see below).

The `states` count lets a reader detect truncation. Without it a file whose final
state block is missing entirely is indistinguishable from a complete one.
Versions `v1` to `v3` are rejected by the reader rather than partially validated. `test/read_zdecomposition.py` reads the file, rejects it
unless both counts are declared, at least one state is present and every ordered
`(a,b)` pair of every state has exactly one finite row, and then re-checks the
reconstruction outside XATU. It rejects `v1` files rather than partially validating
them; regenerate them. `test/test_read_zdecomposition.py` covers valid output,
missing and miscounted states, truncated matrices, duplicate rows, out-of-range
indices, non-finite values and the version policy, and can be pointed at a real
output file to mutate it.

## Layers: exciton character and isolated-layer approximations

`# layer.split` in the exciton file groups the atomic planes into layers. The planes
are the distinct motif heights (exactly equal heights merged, as in the screening),
numbered from 1 at the lowest z; each value is a plane after which a new layer
starts, so `3` splits a six-plane bilayer into planes 1-3 and 4-6. `# layer.zcuts`
gives the same boundaries as heights between planes instead, converted to indices
(`splitsFromHeights`); a height on a plane is rejected. Each orbital
belongs to the layer of its atom, and xatu prints the plane table. Two features
use it, both opt-in and off by default:

- `xatu -l` writes `<label>.layers`, the joint probability `P(Le, Lh)` of the
  electron in layer `Le` and the hole in layer `Lh` for each of the `-n` states
  (`ResultTB::layerCharacter`). Per k block of the basis that `BShamiltonian`
  assembled, `P(Le, Lh) = sum_k A_k^dagger [E_Le(k) (x) H_Lh(k)] A_k`, with
  `E_L(k)_ij = <c_i,k+Q|Pi_L|c_j,k+Q>` and the transposed hole element
  `H_L(k)_ij = <v_j,k|Pi_L|v_i,k>`. It is contracted block by block, never as a
  dense BSE-sized operator, and must sum to 1 for every state or the run stops.
  It uses the band eigenvectors of the BSE, which is why it cannot be recomputed
  from `.states`. With overlaps, the weights are Lowdin populations.
- Two q2d_atomic screening keys remove, one at a time, the approximations of
  screening built from isolated layers. `decouple.hoppings true` computes `P`
  from bands with every interlayer element of `H(k)` and `S(k)` set to zero
  (`SystemTB::solveBands` with a mask, used only on the screening paths).
  `decouple.localfields true` solves `R = (I - P B')^-1 P` with `B'` the bare
  kernel without its `G != 0` blocks between planes of different layers, so the
  layers screen each other only through the in-plane average of the potential;
  `W = B + B R B` keeps the full `B`. (Zeroing interlayer `G != G'` blocks of `P`
  instead is not a valid approximation here: with one site per plane, the `G`
  dependence of `P` is a pure phase, and the masked `P` is no longer negative
  semidefinite.) The BSE bands are untouched. With decoupled identical layers every band
  is twofold degenerate, so a band window ending inside a pair is rejected.

Post-processing scripts:

- `plot/screened_interaction_z.py` plots `Wbar(z) = (W - v)(z, z_s)` from a
  `*_q2d_atomic.dat`, for a point source on one plane or the valence band maximum
  of a `tb.dat`, with `screened_interaction()` of `test/check_atomic_screening.py`.
- `plot/layer_spectrum.py` combines `<label>.layers` with the `*_ex_osc.dat` of `-a`
  into an absorption spectrum coloured by intralayer weight.

`test/layers.cpp` checks all of this on a toy hBN bilayer (see `test/README.md`).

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
finite total momentum, one and seven G vectors, and Gamma regularization. Its
Hamiltonians are compared with stored references from the build that agreed with
the Chebyshev backend (Gamma to 1.4e-4, seven-G finite Q to 6.2e-5).

The MoS2 driver computes only three screening transfers, never a production BSE:

```sh
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 timeout 900 \
  bin/atomic_screening_test mos2 /path/to/mos2_tb.dat 46 /path/to/screening.config
python test/compare_atomic_reference.py atomic_mos2.dat \
  /path/to/convergence_diagnostics reference_comparison.json
```

The z-plane decomposition runs through the ordinary binary. Add the two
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

The z-plane decomposition was checked on the toy two-plane model at one and seven
G vectors, at zero and finite total momentum, with the `q=0` head both active and
disabled, and with a permuted BSE basis. Adding the bare-kernel columns left the
screened side bit-for-bit identical: across three states of the toy model every
`E_ab[W]` entry and every `W` scalar differ from the previous version by exactly
zero. In every case `sum_ab E_ab` reproduces the production direct term to
roundoff, `E_direct` matches `E_lambda - <H0>` of the diagonalized BSE to about
`1e-14` eV, and running the diagnostic leaves `HBS` and its eigenpairs bitwise
unchanged. Assembling from a permuted basis of the same dimension leaves the
spectrum, `E_direct` and every `E_ab` unchanged to about `1e-15` relative, and
eigenpairs of a superseded Hamiltonian are refused. Reintroducing the default-basis
indexing in a throwaway build moves `E_direct` from `-5.29189256` to `-5.07122226`
eV with a still-zero reconstruction residual, and the `<A|HBS|A>` identity guard
rejects it. Two separate BSE builds of the same input agree only to about `1e-17`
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
this branch, with the diagnostic off and then on, gives bitwise identical `.eigval`
and `.kwf` files, bitwise identical single-particle conductivity (`_sp`,
`_sp_imag`), and the same set of output files except for the new
`_zdecomposition.dat`, which appears only when the diagnostic is on.

`.states` and the excitonic conductivity (`_ex`, `_ex_imag`, `_ex_osc`) are **not**
bitwise reproducible on this input, and that is pre-existing rather than an effect
of the diagnostic: the unmodified baseline binary, run twice on identical inputs,
differs in exactly the same files by the same order of magnitude (`1e-7` absolute
in `.states`, which is its printed precision, and `~1e-8` relative in `_ex_osc`).
The lowest two levels here are degenerate to about `5e-7` eV, so the eigenvector
basis inside that subspace is not determined and the excitonic conductivity, which
is built from the eigenvectors, inherits it. The branch-off versus branch-on
differences sit inside that pre-existing run-to-run spread. Reproducibility of
those two outputs is a separate pre-existing issue and is not addressed here.

`test/test_read_zdecomposition.py` passes 26 checks, 23 of them on constructed
files and 3 on mutations of the real bilayer output.

The gtest parser suite in `test/tests.cpp` has *not* been run for this work. gtest
is not installed in the environment used here, so the suite could not be built. Its
status is therefore unknown, not passing; the previously recorded six passes and one
failure are from earlier runs elsewhere and are not evidence about this change. It
needs `libgtest-dev` installed and the suite actually run before anything can be
claimed about it.

These tests establish implementation agreement for the specified cases. They
do not converge the band window, k mesh, G cutoff, BSE mesh, or Gamma prescription,
and do not validate production MoS2 exciton energies.
