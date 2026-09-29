# q2d_averaged: inverse first, then average

On the `q2d_atomic` branch, `q2d_averaged` now retains the full atomic-plane
and in-plane G response through the screening solve. Only the solved inverse
response is averaged in z. This deliberately changes the meaning of this mode
relative to its former average-before-inversion implementation.

For a z-uniform external potential, define T[Ga,G'] = delta[G,G'] and
J[G,G'a] = delta[G,G'] integral_lo^hi dz v_G(z,z_a)/(hi-lo).
With the native atomic solve R = solve(I-PB,P), the projected response is

```
M = I + J R T                       # average of the full inverse response
epsilon_M(q) = 1 / M[0,0]          # scalar reciprocal, not a matrix inverse head
epsilon_effective = solve(M, I)    # paired G-space dielectric output
```

The previous implementation computed epsilon_old = I-J_N P T and then
inverted that reduced matrix. It discarded feedback through nonuniform
vertical fields. The new method integrates the point-density distributions
analytically, in both the solve and the average. In-plane local-field channels are retained in R before projection.

## Inputs and outputs

- `screening.mode = q2d_averaged` selects the new definition in both `xatu`
  and `write_screening`.
- `function = inversedielectric` writes M to `_invepsilon.dat`.
- `function = dielectric` writes inverse(M) to `_epsilon.dat`. It does **not**
  write an average of microscopic epsilon. Its head need not equal epsilon_M.
- Files retain the existing stacked G-matrix layout, with explicit whitespace
  and 17-digit precision. Take the reciprocal of the inverse-file head to plot
  epsilon_M. Old files have no definition metadata and must not be mixed with
  new results; retain their original configuration/run provenance.
- The averaging interval defaults to the extreme atomic heights themselves, so the
  average spans exactly the planes the model provides. `zaverage.margin` (default
  0) widens it by the same amount below and above, which scales with the structure;
  `zaverage.zmin`, `zaverage.zmax` replace the bound on their side. All atomic planes
  must lie inside the interval, and it must have non-zero width: a single-plane
  structure needs a margin or both bounds. The result depends on this choice, since
  the off-diagonal entries of the projected response scale as 1/(zmax-zmin): for
  the MoS2 monolayer model at q = 0.2 1/Angstrom, a 1 Angstrom margin lowers
  epsilon_M from 2.09 to 1.91.
  The log prints the interval and where each bound came from. `thickness` is not
  the averaging width in this mode. The former `cheb.*` keys are rejected with an error.
- Atomic averaging currently requires lattice gauge and reciprocal-space mode.
- The existing |q+G| < 1e-7 zero-prefactor convention remains: the projected
  inverse head is 1 at exactly q=0. Fit slopes at small **nonzero** q; this is
  not a newly derived Gamma prescription.

The public API is `computeAveragedDielectricMatrix(qPointsOrFilename)`.
Both paired matrices are populated; calling the existing `invertDielectricMatrix()`
remains valid.

This scalar is for a uniform external potential and the specified observation
interval. It is not a universal replacement for W between arbitrary charge
profiles. The full `q2d_atomic` exciton path still contracts W with atomic
transition densities.

## Exciton (BSE) interaction

M is not a charge-charge interaction: it averages only the observation side and
carries one Coulomb factor. The averaged-mode BSE therefore does **not** use M.
It contracts the screened interaction with both coordinates averaged uniformly
over the same interval, from the same atomic solve:

```
Wbar = Vbar + J R J^dagger          # G x G', all couplings, Coulomb factors included
Vbar[G,G] = c_G 2(x-1+exp(-x))/x^2, x = |q+G| (hi-lo)
```

The previous BSE input was `vc_average * sqrt(v_G) M[G,G'] sqrt(v_G')`, which
double-counts the Coulomb factor (elements scale as v_G^{3/2} v_G'^{1/2}), is not
Hermitian for G != G', and applied a `thickness` factor on top. Its q=0 head came
from the strict-2D polarizability, a different screening model. That combination
gave unphysical exciton energies; runs made with it should be discarded.

Now the finite-q elements come from Wbar with no further factors. The q=0 head
follows the rule shared by every mode (see `ATOMIC_Q2D.md`), with epsilon(q0) the
window-averaged bare interaction over Wbar[0,0](q0), on the same interval.
`computeAveragedDielectricMatrix` checks that each Wbar is Hermitian to 1e-10
relative and fails otherwise; it does not Hermitize. The BSE requires Wbar on
exactly the BSE k mesh. Dielectric outputs (M, inverse(M)) are unchanged. This
is still a uniform-z approximation; its energies need not match `q2d_atomic`.

## Validation

`test/atomic_screening.cpp` checks the analytic inverse average against an
independent potential-space solve followed by numerical integration, including
complex local fields, vacuum, translation and omitted-singular-head limits.
A buckled hBN toy verifies the public averaged API, Gamma, seven G channels,
multiple q points and paired file outputs. The same suite retains the existing
atomic BSE regressions.

The MoS2 production-mode sweep is compared against the independent analytic
postprocessing of all 60 native qx/qy results in `atomic_averaged_sweep`, checking
the complete seven-by-seven reduced inverse matrix, not just its head. See the
run's validation report for the measured errors and build/test status.

UAM validation (2026-09-04): all 60 fresh full matrices agree with the reference
within 3.77e-10 relative error; the largest scalar epsilon_M difference is
9.99e-12. On identical stored R matrices, `test/averaged_projection.cpp`
reproduces the independent projection exactly at the saved precision. A repeat
at qy=0.001 finds P differences of 1.71e-15 and R differences of 4.95e-13,
consistent with amplified inter-run roundoff in the small-q wings. Paired
matrix inverse residuals are below 1.16e-15; both CLI outputs agree within
2.78e-17. These are implementation checks at fixed electronic settings, not
electronic convergence or production exciton-energy tests.
