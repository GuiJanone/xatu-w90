# Historical Chebyshev Q2D Dielectric Implementation Summary

> **Historical development notes, preserved on 2026-08-28.** The text below
> describes an earlier implementation and contains outdated paths, mode lists,
> cache names, and Gamma-point behavior. It is not a specification or proof of
> correctness for the current checkout. In particular, current code accepts
> `q2d_averaged` and contains a scalar BSE head regularization rather than the
> cached head block described below. See [DEVELOPMENT.md](DEVELOPMENT.md) and
> inspect the current source before relying on these notes. The original body
> is retained for provenance.

Note: in the current `/home/visitor/Projects/xatu/xatu-pedro` checkout there are no `q2d_chebyshev` symbols. This summary describes the implementation inspected in the sibling tree `/home/visitor/Projects/xatu/xatu-cheby`.

## Configuration

The Chebyshev quasi-2D dielectric path is opt-in:

```text
# screening.mode
q2d_chebyshev
# cheb.order
Nz
```

Old screening files remain compatible because `screeningMode` defaults to `2d`. The accepted modes are:

```text
2d
q2d_legacy
q2d_chebyshev
```

The Chebyshev path also supports:

```text
# cheb.zmin
# cheb.zmax
# cheb.margin
# screening.write_zresolved
# screening.zgrid_npoints
# screening.write_projected_epsilon
# screening.projection_mode
# screening.zcluster_z_tol
```

`cheb.zmin` and `cheb.zmax` are optional. If one or both are absent, the interval is inferred from the physical atomic z positions in `system->motif`:

```cpp
cheb_zmin = z_atom_min - cheb_margin;
cheb_zmax = z_atom_max + cheb_margin;
```

For strictly planar motifs, the interval is instead:

```cpp
cheb_zmin = z_center - cheb_margin;
cheb_zmax = z_center + cheb_margin;
```

The default margin is `1.0 Angstrom`. The final interval is printed, and all motif z positions are validated to lie inside it.

## Chebyshev Grid

The implementation defines a `ChebGrid` containing:

```cpp
Nz
zmin, zmax
x_nodes
z_nodes
weights
C
Cinv
atomChebEval
atomDelta
```

The collocation nodes are:

```cpp
x_j = cos(pi * (j + 0.5) / Nz)
z_j = z_center + z_halfwidth * x_j
```

The composite index is:

```cpp
index = iG * Nz + iz
```

Thus the Chebyshev dielectric matrices have dimension:

```cpp
Ntot = nGs * Nz
```

The grid stores quadrature weights and an atom-centered delta representation `atomDelta`. Atom positions are represented through interpolation/quadrature, not by nearest-node assignment.

## Representation Convention

The corrected implementation performs the dielectric inversion in Chebyshev collocation/node space, not in Chebyshev coefficient space.

Naming convention:

```text
*_grid   : sampled two-point kernel values at Chebyshev nodes
*_op     : integral-operator matrix, including column quadrature weights
*_coeff  : interpolation coefficients only; not used for inversion
```

The dielectric operator is built as:

```cpp
K_op(i,j) = K_grid(i,j) * weight(j);
epsilon_op = I - K_op;
```

The screened interaction is solved as:

```cpp
W_grid = solve(epsilon_op, v_grid);
```

Chebyshev coefficient matrices are used only for interpolation or reconstruction checks.

## Bare Coulomb Matrix

`compute_chebyshev_CoulombMatrix(q, reciprocalVectors, grid, gamma_body_only)` builds the bare Coulomb kernel in node space.

For each reciprocal vector `G`, the matrix is block diagonal in `G`:

```cpp
v_grid_block(j,k) =
    coulomb_2D_FT(q + G) * exp(-|q+G| * |z_j - z_k|);
```

The block is inserted into the full `(nGs*Nz) x (nGs*Nz)` matrix.

The code also computes:

```cpp
v_coeff = Cinv * v_grid_block * Cinv.t();
reconstructed_grid = C * v_coeff * C.t();
```

but this is only a reconstruction diagnostic. The inversion uses `v_grid`, not `v_coeff`.

The singular `q+G=0` sector is guarded. In `gamma_body_only` mode, the head block can be skipped and supplied later by the regularized `W00` block.

## Dielectric Correction

`compute_chebyshev_DielectricCorrection(...)` returns the full dielectric correction kernel `K_grid`, not a bare standalone polarizability.

The current code path is:

1. Diagonalize `k+q` states into local stacks.
2. Build a node-space transition kernel `Pi_grid`.
3. Use explicit complex outer products with the convention:

```cpp
D_delta * arma::trans(arma::conj(D_delta))
```

4. Apply the spin and k-point normalization:

```cpp
Pi_grid *= g_s / nk;
```

5. Insert the intermediate z-integration quadrature weights:

```cpp
weightedPi.row(L) *= grid.weights(z_l);
```

6. Form:

```cpp
K_grid = v_grid * weightedPi;
```

The current implementation uses `blochChebyshevDensityFactor(...)` and the node-space Coulomb convolution in the main dielectric correction. `blochChebyshevSmearedFactor(...)` exists, but it is not the active main construction path in the inspected code.

## Dielectric Matrix

`compute_chebyshev_DielectricMatrix(q, reciprocalVectors, grid, gamma_body_only)` computes:

```cpp
K_grid = compute_chebyshev_DielectricCorrection(...);
K_op = K_grid with column quadrature weights;
epsilon_op = I - K_op;
```

and returns `epsilon_op`.

The q-list overload:

```cpp
compute_chebyshev_DielectricMatrix(std::string kpointsfile)
```

reads requested q-points from a file, prints:

```text
q2d_chebyshev: number of requested q-points = N
```

allocates:

```cpp
epsilonmatrix_(nGs*Nz, nGs*Nz, Nqpoints)
```

fills one slice per q-point, then calls `invertDielectricMatrix()`.

The no-argument overload writes all `system->kpoints` to a temporary file and then calls the q-list overload.

## Inverse Dielectric Matrix

`invertDielectricMatrix()` is generalized for `q2d_chebyshev`. Instead of assuming the old `nGs x nGs` size, it uses the actual row dimension of `epsilonmatrix_`.

It computes:

```cpp
Invepsilonmatrix_.slice(iq) = solve(epsilonmatrix_.slice(iq), I);
```

For Chebyshev mode it checks:

```cpp
|| epsilon * epsilon_inverse - I ||_F / ||I||_F
```

and prints a warning if the residual is larger than `1e-8`.

## Screened Interaction

`compute_chebyshev_ScreenedInteraction(...)` computes:

```cpp
epsilon_op = compute_chebyshev_DielectricMatrix(...);
v_grid = compute_chebyshev_CoulombMatrix(...);
W_grid = solve(epsilon_op, v_grid);
```

This uses the node-space operator solve. No full `Wcheb(q)` cube is written by default.

For BSE use, a vector cache exists:

```cpp
WchebGridCache_
WchebGridCacheReady_
```

This cache is keyed by BZ q-point index and stores `W_grid` matrices as needed.

## Gamma-Point Regularization

For BSE calculations using `q2d_chebyshev` with RPA interactions, the code computes a regularized `W00(q=0)` block through:

```cpp
compute_chebyshev_ScreenedPotential_regularization(...)
```

If `percentage == 0.0`, the regularized head block is set to zero, following the old scalar convention.

Otherwise, a small finite vector `q0` is chosen from the BZ mesh:

```cpp
q0 = percentage * k_mat_aux.row(1);
```

The code computes `W(q0)`, extracts the `G=G'=0` block, and stores it as:

```cpp
W00_cheb_at_0_grid_
```

For anisotropic systems, it also computes the perpendicular small-q direction and averages the two head blocks.

## BSE Coupling

The BSE path adds:

```cpp
reciprocalInteractionTermChebyshev(...)
```

It uses the same momentum-transfer logic as the old reciprocal RPA path:

```cpp
k_dif = k - k2;
k_eff = folded equivalent point in the BZ;
```

Then it obtains:

```cpp
W_grid = cached_chebyshev_ScreenedInteraction(k_eff_index, ...);
```

The BSE contraction uses density/evaluation factors on both sides:

```cpp
Ic = blochChebyshevDensityFactor(...);
Iv = blochChebyshevDensityFactor(...);
```

The contraction is explicit over `G`, `G'`, `z`, and `z'`:

```cpp
term += weight(n) * conj(Ic(n)) * W_grid(I,J) * weight(m) * Iv(m);
```

At `q = 0`, the head block uses `W00_cheb_at_0_grid_`. The `G=0, G'!=0` and `G!=0, G'=0` wings are skipped to match the older scalar convention.

## Outputs

The Chebyshev full-operator writers are:

```cpp
writeChebyshevDielectricOperator(...)
writeChebyshevInverseDielectricOperator(...)
writeChebyshevScreenedInteraction(...)
```

The dielectric operator output contains headers such as:

```text
# screening.mode = q2d_chebyshev
# object = epsilon_operator
# representation = G,z_collocation_operator
# index_map = iG * Nz + iz
```

The inverse dielectric output uses:

```text
# object = inverse_epsilon_operator
```

The generic writers dispatch Chebyshev filenames to:

```text
*_q2d_cheb_epsilon.dat
*_q2d_cheb_invepsilon.dat
```

`write_screening.cpp` dispatches by screening mode:

```text
q2d_chebyshev -> compute_chebyshev_DielectricMatrix(q_points_file)
q2d_legacy    -> compute_quasi2D_DielectricMatrix(q_points_file)
2d            -> compute_2D_DielectricMatrix(q_points_file)
```

For `q2d_chebyshev`, it writes both the dielectric and inverse dielectric operators through the Chebyshev-aware writers.

In standalone `xatu.cpp`, the `function = dielectric` and `function = inversedielectric` Chebyshev branches write a one-q temporary file from `# momentum`, so one momentum line runs exactly one Chebyshev q-point.

## Optional Diagnostics

Optional z-resolved and projected outputs include:

```text
screening_q2d_cheb_W_zgrid_qXXXX.dat
screening_q2d_cheb_K_zgrid_qXXXX.dat
screening_q2d_cheb_eps_projected.dat
screening_q2d_cheb_zclusters.dat
```

Projected epsilon is diagnostic only:

```text
eps_proj(q) = <rho|v_00(q)|rho'> / <rho|W_00(q)|rho'>
```

Available projection profiles are:

```text
slab
atom
zcluster_i
```

The default projected epsilon profile is `atom`.

Automatic z-coordinate groups are named `zclusters`, not physical layers. The output headers state that these groups are constructed only from adjacent atomic z separations and should not be interpreted as physical layers unless verified by the user.

## Validation And Checks

The implementation includes checks for:

```text
Cinv * C - I
quadrature weight sum
atom positions inside the Chebyshev interval
atom-delta interpolation consistency
Coulomb reconstruction from coefficients
dielectric solve residual
inverse dielectric residual
weak-screening first-order limit
W symmetry
BSE Hermiticity
```

Some checks are warnings; others throw runtime errors if the residual is too large.

## Parallelization

OpenMP is enabled in the Makefile with:

```make
OMPFLAGS = -fopenmp
CFLAGS += $(OMPFLAGS)
LIBS += $(OMPFLAGS)
```

Parallelized sections include:

```text
transition accumulation in compute_chebyshev_DielectricCorrection
Coulomb block construction over G
inverse dielectric slices in invertDielectricMatrix
```

The q-point loop itself remains serial, which keeps q-resolved diagnostics and file output straightforward.
