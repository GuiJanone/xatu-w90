# Local Chebyshev development

## Scope and provenance

This repository develops full quasi-2D screening with Chebyshev collocation in
the out-of-plane coordinates. The scientific target is to retain the mixed
dielectric operator through inversion and use the resulting full screened
interaction in the BSE. This branch is experimental, not a validated release.

The surrounding workspace has separate roles:

```text
XATU/
  xatu-cheby/   This Git repository; active development.
  xatu-pedro/   Separate legacy Git repository; reference only.
  refs/         Shared reference documents; not assumed to be a repository.
  backups/      Local backup archives; not a repository.
```

Do not initialize a Git repository at `XATU/`, include sibling directories in
this repository, or modify `xatu-pedro` or `refs` as part of Chebyshev changes.
Pedro's thesis and the Ninhos manuscript remain in `../refs/`.

| Reference | Meaning |
| --- | --- |
| `4503de3` / `pedro-baseline-4503de3` | Pedro baseline; also the inspected clean `xatu-pedro` HEAD on 2026-08-28. |
| `68c31a1` | Earlier local Chebyshev development commit, parented directly on that baseline. |
| `ad5a952` / `chebyshev-checkpoint-20260828` | Preserved development work before housekeeping; not scientifically validated. |
| `q2d_chebyshev` | Active development branch. |
| `master` | Retained at the Pedro baseline. |

The older `q2_chebyshev` branch is also retained at the baseline. No existing
branches, history, or internal checkpoint references were deleted or rewritten.

## Local Git setup

No new remote repository was created, and nothing was pushed or fetched during
cleanup. Pedro's existing remote was renamed from `origin` to `upstream`.
Its fetch URL remains `https://github.com/Peteracn96/xatu.git`.

These settings apply only to this checkout, not to global Git configuration:

| Setting | Value and purpose |
| --- | --- |
| `core.fileMode` | `false`: ignore unsupported executable-bit changes on this Windows checkout. Existing committed modes remain intact. |
| `core.longpaths` | `true`: allow Git to read the deeply nested existing checkpoint references. |
| `core.autocrlf` | `input`: clean CRLF text on addition without converting future checkouts to CRLF. Existing files were not rewritten or renormalized. |
| `push.default` | `nothing`: disable implicit pushes. |
| `remote.upstream.pushurl` | `DISABLED`: prevent use of Pedro's GitHub URL for configured pushes. |

The push settings prevent accidental configured pushes; they are not an access
control against deliberately supplying a different URL. Keeping all development
local is supported. If a personal remote is wanted later, configure it explicitly
without changing the Pedro baseline. Local settings are not transferred by a clone.

The cleanup commits reuse the name and email recorded on `68c31a1` through
per-command settings; no global author identity was changed.

## Backup and outputs

The full pre-cleanup archive and checksums are in
`../backups/xatu-cheby-precleanup-20260828/`. It includes Git metadata, untracked
files, ignored outputs, and compiled artifacts. Every archived file was verified
against its original SHA-256 and size. See the backup directory's README for
recovery instructions. This is a local safety copy, not an off-device backup.

The ignore rules cover build products, Python bytecode, generated Doxygen files,
editor metadata, and the two existing run outputs. Those outputs were kept on
disk. Source under `main/`, documentation sources, and `Makefile` are no longer
hidden by broad ignore rules. Scientific `.dat` inputs and fixtures are not
globally ignored. Promote a run output to a tracked fixture only after checking
its provenance and intended role.

## Implementation notes and validation status

The existing [implementation summary](CHEBYSHEV_Q2D_IMPLEMENTATION_SUMMARY.md)
is historical. Its original body has been preserved, but it does not accurately
describe every current function or option. Current source is the implementation
source of truth; physical correctness still requires derivation and tests.

A limited source inspection during organization found:

- The parser accepts `2d`, `q2d_legacy`, `q2d_averaged`, and `q2d_chebyshev`.
- Full Chebyshev dielectric, screened-interaction, and BSE integration code is
  present, including `buildChebyshevWStack` and the reciprocal BSE contraction.
- The standalone screened-interaction routine rejects the singular `q=0` case,
  while the BSE has a separate scalar `W00_at_0_` construction from a finite-q
  interaction averaged over z. Its validity for the full mixed formulation is
  an open physics question; code presence does not establish correctness.
- The checkpoint also contains pre-existing changes to shared configuration
  parsing and legacy-mode validation. Regression isolation has not been shown.

No scientific source was edited during organization. No compilation, numerical
test suite, convergence study, or BSE benchmark was run as part of this cleanup.
Repository integrity and file preservation are separate from physics validation.

Before changing the implementation:

1. Map the current code to the intended mixed-space formulation and report any
   discrepancies, especially the Gamma head/wings and BSE treatment.
2. Preserve strict-2D and legacy-Q2D behavior as regression references. Existing
   checkpoint changes must themselves be audited against the baseline.
3. Audit quadrature placement, combined G/z indexing, complex conjugation,
   exact q/BZ mapping, and contraction at atomic vertical centers.
4. Distinguish sampled kernels from weighted operators. Derive any physics
   change before implementing it; do not impose symmetry or average away the
   full z dependence merely to repair numerical behavior.
5. Verify interpolation, delta action, physical quadrature, inverse/W residuals,
   and the relevant physical limits. Check Nz, z domain, G cutoff, band counts,
   screening mesh, and BSE mesh independently.

## Day-to-day work

Work inside `xatu-cheby` on `q2d_chebyshev` or a focused branch created from it.
Use small commits that separate physics changes, tests, and housekeeping.
Review `git diff` and `git diff --cached` before committing explicitly selected
files; avoid sweeping run artifacts into a checkpoint. Do not call a checkpoint
stable or validated until the corresponding numerical evidence exists.

Useful read-only checks:

```sh
git status --short --branch
git log --oneline --decorate -6
git diff pedro-baseline-4503de3 -- src/ include/ main/
git fsck --full --no-dangling
```
