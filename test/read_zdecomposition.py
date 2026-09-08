"""Reader for xatu_q2d_atomic_zdecomposition_v2 files.

The file holds E_ab(lambda) = <A^lambda|K^d_ab|A^lambda> in eV, the z-site-pair
decomposition of the BSE direct term. Layer grouping, plotting and physical
interpretation stay outside XATU and outside this reader; this only parses the
file, validates that it is structurally complete, and checks the reconstruction
sum_ab E_ab = E_direct that XATU reports.

A file is rejected unless it declares its site and state counts, carries at least
one state block, and gives exactly one finite row for every ordered (a,b) pair of
every state. `hamiltonian_residual` may be nan: XATU writes that when exchange is
active, where the direct and exchange kernels cannot be separated.

Compatibility: v1 files, written before the `states` count existed, are rejected
rather than partially validated, because a v1 file whose final state block is
missing entirely is indistinguishable from a complete one. Regenerate them.

    python test/read_zdecomposition.py <file> [tolerance]
"""

import sys

import numpy as np

HEADER = "xatu_q2d_atomic_zdecomposition_v2"
STATE_KEYS = (
    "energy", "E_direct_re", "E_direct_im", "E_sum_re", "E_sum_im",
    "residual_abs", "residual_rel", "hamiltonian_residual",
)


class InvalidFile(Exception):
    """The file is not a structurally complete decomposition."""


def _finite(value, what, allow_nan=False):
    if allow_nan and np.isnan(value):
        return value
    if not np.isfinite(value):
        raise InvalidFile("%s is not finite: %r" % (what, value))
    return value


def _check_complete(state, seen, nsites, path):
    if not seen.all():
        missing = [(int(a), int(b)) for a, b in zip(*np.nonzero(~seen))]
        raise InvalidFile("%s: state %d is missing %d of %d site-pair rows, first %r"
                          % (path, state["index"], len(missing), nsites * nsites, missing[0]))


def read(path):
    """Parse and validate one file. Returns (z, states).

    z is an (Nsites,) array of site heights and states a list of dicts, each
    carrying the declared scalars plus an (Nsites, Nsites) complex "Eab".
    Raises InvalidFile on anything incomplete, duplicated or out of range.
    """
    header = None
    nsites = nstates = None
    z, states, seen = [], [], []

    with open(path) as handle:
        for number, raw in enumerate(handle, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                if header is None:
                    header = line[1:].strip()
                continue
            fields = line.split()
            where = "%s:%d" % (path, number)

            if fields[0] == "sites":
                if nsites is not None:
                    raise InvalidFile("%s: duplicate 'sites' count" % where)
                nsites = int(fields[1])
                if nsites < 1:
                    raise InvalidFile("%s: 'sites' must be positive" % where)
            elif fields[0] == "states":
                if nstates is not None:
                    raise InvalidFile("%s: duplicate 'states' count" % where)
                nstates = int(fields[1])
                if nstates < 1:
                    raise InvalidFile("%s: 'states' must be positive" % where)
            elif fields[0] == "z":
                if nsites is None:
                    raise InvalidFile("%s: site height before the 'sites' count" % where)
                if int(fields[1]) != len(z):
                    raise InvalidFile("%s: site heights must be listed as 0..Nsites-1" % where)
                z.append(_finite(float(fields[2]), "%s: site height" % where))
            elif fields[0] == "state":
                if nsites is None or nstates is None:
                    raise InvalidFile("%s: state block before the 'sites'/'states' counts" % where)
                if len(z) != nsites:
                    raise InvalidFile("%s: expected %d site heights, found %d" % (where, nsites, len(z)))
                if states:
                    _check_complete(states[-1], seen[-1], nsites, path)
                keys, values = fields[2::2], fields[3::2]
                if len(keys) != len(values) or tuple(keys) != STATE_KEYS:
                    raise InvalidFile("%s: state block keys are %r, expected %r"
                                      % (where, tuple(keys), STATE_KEYS))
                state = {"index": int(fields[1])}
                for key, value in zip(keys, values):
                    state[key] = _finite(float(value), "%s: %s" % (where, key),
                                         allow_nan=key == "hamiltonian_residual")
                state["Eab"] = np.zeros((nsites, nsites), dtype=complex)
                states.append(state)
                seen.append(np.zeros((nsites, nsites), dtype=bool))
            else:
                if not states:
                    raise InvalidFile("%s: matrix row before any state block" % where)
                if len(fields) != 6:
                    raise InvalidFile("%s: expected 6 fields in a matrix row, found %d"
                                      % (where, len(fields)))
                a, b = int(fields[0]), int(fields[1])
                if not (0 <= a < nsites and 0 <= b < nsites):
                    raise InvalidFile("%s: site indices (%d,%d) outside 0..%d"
                                      % (where, a, b, nsites - 1))
                if seen[-1][a, b]:
                    raise InvalidFile("%s: duplicate row for site pair (%d,%d) in state %d"
                                      % (where, a, b, states[-1]["index"]))
                for column, expected in ((2, z[a]), (3, z[b])):
                    if not np.isclose(float(fields[column]), expected, rtol=0, atol=1e-9):
                        raise InvalidFile("%s: z column %d disagrees with the site height table"
                                          % (where, column))
                states[-1]["Eab"][a, b] = complex(
                    _finite(float(fields[4]), "%s: Re(E_ab)" % where),
                    _finite(float(fields[5]), "%s: Im(E_ab)" % where))
                seen[-1][a, b] = True

    if header != HEADER:
        raise InvalidFile("not a %s file (header %r); v1 files predate the 'states' count "
                          "and cannot be checked for a missing final block -- regenerate them"
                          % (HEADER, header))
    if nsites is None or nstates is None:
        raise InvalidFile("%s: missing the 'sites' or 'states' count" % path)
    if len(z) != nsites:
        raise InvalidFile("%s: expected %d site heights, found %d" % (path, nsites, len(z)))
    if not states:
        raise InvalidFile("%s: no state blocks" % path)
    _check_complete(states[-1], seen[-1], nsites, path)
    if len(states) != nstates:
        raise InvalidFile("%s: declared %d state blocks, found %d" % (path, nstates, len(states)))
    indices = [state["index"] for state in states]
    if len(set(indices)) != len(indices):
        raise InvalidFile("%s: repeated exciton index in %r" % (path, indices))
    return np.array(z), states


def main(argv):
    if not 2 <= len(argv) <= 3:
        raise SystemExit(__doc__)
    tolerance = float(argv[2]) if len(argv) == 3 else 1e-10
    try:
        z, states = read(argv[1])
    except (InvalidFile, ValueError, IndexError, OSError) as error:
        raise SystemExit("invalid z-site decomposition file: %s" % error)
    print("sites (Angstrom): " + " ".join("%d:%.6f" % (i, zi) for i, zi in enumerate(z)))
    failures = 0
    for state in states:
        total = state["Eab"].sum()
        direct = state["E_direct_re"] + 1j * state["E_direct_im"]
        residual = abs(total - direct)
        relative = residual / max(abs(direct), np.finfo(float).tiny)
        imaginary = abs(total.imag)
        ok = relative <= tolerance and imaginary <= tolerance * max(abs(direct), 1.0)
        failures += not ok
        print(
            "state %d  E = %.9f eV  E_direct = %.9f eV  |sum_ab E_ab - E_direct| = %.3e "
            "(rel %.3e)  |Im sum_ab E_ab| = %.3e  %s"
            % (state["index"], state["energy"], direct.real, residual, relative,
               imaginary, "ok" if ok else "FAILED")
        )
    if failures:
        raise SystemExit("%d state(s) failed the reconstruction check" % failures)
    print("all %d state(s) reconstruct the direct term within %g" % (len(states), tolerance))


if __name__ == "__main__":
    main(sys.argv)
