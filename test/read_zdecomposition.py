"""Reader for xatu_q2d_atomic_zdecomposition_v4 files.

The file holds the z-plane-pair decomposition of the BSE direct term, in eV, for
two interactions on the same exciton state:

    E_ab[W] = <A^lambda|K^d_ab[W]|A^lambda>   screened atomic interaction
    E_ab[V] = <A^lambda|K^d_ab[V]|A^lambda>   bare atomic Coulomb kernel

Both use the same A^lambda, density factors, G sums, normalization, Hermitization
and q=0 prescription, so E_ab[W] - E_ab[V] isolates the effect of screening on
that plane pair. E_ab[V] is the bare operator's expectation value on the screened
exciton state; it is not an exciton energy and not a binding energy, and it does
not come from a second BSE solve.

a and b index the z-planes the q2d_atomic screening already groups atoms into, one
per distinct atomic height. E_ab is an ordered-pair quantity and is not
symmetrized. Layer grouping, degeneracy grouping, plotting and physical
interpretation stay outside XATU and outside this reader; this only parses the
file, validates that it is structurally complete, and checks the reconstructions
XATU reports.

A file is rejected unless it declares its plane and state counts, carries at least
one state block, and gives exactly one finite row for every ordered (a,b) pair of
every state.

Compatibility: v1, v2 and v3 files are rejected rather than partially validated.
They carry a different schema (v1 predates the `states` count, v2 uses `sites` and
a `hamiltonian_residual` field, v3 has no bare-kernel columns). Regenerate them.

    python test/read_zdecomposition.py <file> [tolerance]
"""

import sys

import numpy as np

HEADER = "xatu_q2d_atomic_zdecomposition_v4"
STATE_KEYS = (
    "energy", "E_direct_W_re", "E_direct_W_im", "E_sum_W_re", "E_sum_W_im",
    "E_sum_V_re", "E_sum_V_im", "residual_abs", "residual_rel",
)
# Number of whitespace-separated fields in a plane-pair row:
# a b z_a z_b Re(E_ab_W) Im(E_ab_W) Re(E_ab_V) Im(E_ab_V)
ROW_FIELDS = 8


class InvalidFile(Exception):
    """The file is not a structurally complete decomposition."""


def _finite(value, what):
    if not np.isfinite(value):
        raise InvalidFile("%s is not finite: %r" % (what, value))
    return value


def _check_complete(state, seen, nplanes, path):
    if not seen.all():
        missing = [(int(a), int(b)) for a, b in zip(*np.nonzero(~seen))]
        raise InvalidFile("%s: state %d is missing %d of %d plane-pair rows, first %r"
                          % (path, state["index"], len(missing), nplanes * nplanes, missing[0]))


def read(path):
    """Parse and validate one file. Returns (z, states).

    z is an (Nplanes,) array of plane heights and states a list of dicts, each
    carrying the declared scalars plus (Nplanes, Nplanes) complex "Eab" and "Eab_V".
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

            if fields[0] == "planes":
                if nsites is not None:
                    raise InvalidFile("%s: duplicate 'planes' count" % where)
                nsites = int(fields[1])
                if nsites < 1:
                    raise InvalidFile("%s: 'planes' must be positive" % where)
            elif fields[0] == "states":
                if nstates is not None:
                    raise InvalidFile("%s: duplicate 'states' count" % where)
                nstates = int(fields[1])
                if nstates < 1:
                    raise InvalidFile("%s: 'states' must be positive" % where)
            elif fields[0] == "z":
                if nsites is None:
                    raise InvalidFile("%s: plane height before the 'planes' count" % where)
                if int(fields[1]) != len(z):
                    raise InvalidFile("%s: plane heights must be listed as 0..Nplanes-1" % where)
                z.append(_finite(float(fields[2]), "%s: plane height" % where))
            elif fields[0] == "state":
                if nsites is None or nstates is None:
                    raise InvalidFile("%s: state block before the 'planes'/'states' counts" % where)
                if len(z) != nsites:
                    raise InvalidFile("%s: expected %d plane heights, found %d" % (where, nsites, len(z)))
                if states:
                    _check_complete(states[-1], seen[-1], nsites, path)
                keys, values = fields[2::2], fields[3::2]
                if len(keys) != len(values) or tuple(keys) != STATE_KEYS:
                    raise InvalidFile("%s: state block keys are %r, expected %r"
                                      % (where, tuple(keys), STATE_KEYS))
                state = {"index": int(fields[1])}
                for key, value in zip(keys, values):
                    state[key] = _finite(float(value), "%s: %s" % (where, key))
                state["Eab"] = np.zeros((nsites, nsites), dtype=complex)
                state["Eab_V"] = np.zeros((nsites, nsites), dtype=complex)
                states.append(state)
                seen.append(np.zeros((nsites, nsites), dtype=bool))
            else:
                if not states:
                    raise InvalidFile("%s: matrix row before any state block" % where)
                if len(fields) != ROW_FIELDS:
                    raise InvalidFile("%s: expected %d fields in a matrix row, found %d"
                                      % (where, ROW_FIELDS, len(fields)))
                a, b = int(fields[0]), int(fields[1])
                if not (0 <= a < nsites and 0 <= b < nsites):
                    raise InvalidFile("%s: plane indices (%d,%d) outside 0..%d"
                                      % (where, a, b, nsites - 1))
                if seen[-1][a, b]:
                    raise InvalidFile("%s: duplicate row for plane pair (%d,%d) in state %d"
                                      % (where, a, b, states[-1]["index"]))
                for column, expected in ((2, z[a]), (3, z[b])):
                    if not np.isclose(float(fields[column]), expected, rtol=0, atol=1e-9):
                        raise InvalidFile("%s: z column %d disagrees with the plane height table"
                                          % (where, column))
                states[-1]["Eab"][a, b] = complex(
                    _finite(float(fields[4]), "%s: Re(E_ab_W)" % where),
                    _finite(float(fields[5]), "%s: Im(E_ab_W)" % where))
                states[-1]["Eab_V"][a, b] = complex(
                    _finite(float(fields[6]), "%s: Re(E_ab_V)" % where),
                    _finite(float(fields[7]), "%s: Im(E_ab_V)" % where))
                seen[-1][a, b] = True

    if header != HEADER:
        raise InvalidFile("not a %s file (header %r); v1, v2 and v3 files use a different "
                          "schema and are not partially validated -- regenerate them"
                          % (HEADER, header))
    if nsites is None or nstates is None:
        raise InvalidFile("%s: missing the 'planes' or 'states' count" % path)
    if len(z) != nsites:
        raise InvalidFile("%s: expected %d plane heights, found %d" % (path, nsites, len(z)))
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
        raise SystemExit("invalid z-plane decomposition file: %s" % error)
    print("planes (Angstrom): " + " ".join("%d:%.6f" % (i, zi) for i, zi in enumerate(z)))
    failures = 0
    for state in states:
        total = state["Eab"].sum()
        direct = state["E_direct_W_re"] + 1j * state["E_direct_W_im"]
        bare_total = state["Eab_V"].sum()
        bare_declared = state["E_sum_V_re"] + 1j * state["E_sum_V_im"]
        residual = abs(total - direct)
        relative = residual / max(abs(direct), np.finfo(float).tiny)
        # sum_ab (E_ab[W] - E_ab[V]) must equal E_sum_W - E_sum_V; with both sums taken from
        # the same rows this is an arithmetic identity, so check the declared totals instead.
        bare_residual = abs(bare_total - bare_declared)
        bare_relative = bare_residual / max(abs(bare_declared), np.finfo(float).tiny)
        delta = total - bare_total
        declared_delta = direct - bare_declared
        delta_residual = abs(delta - declared_delta)
        imaginary = abs(total.imag)
        ok = (relative <= tolerance and bare_relative <= tolerance
              and imaginary <= tolerance * max(abs(direct), 1.0)
              and delta_residual <= tolerance * max(abs(declared_delta), 1.0))
        failures += not ok
        print(
            "state %d  E = %.9f eV  E_direct[W] = %.9f eV  E_sum[V] = %.9f eV  "
            "delta = %.9f eV\n"
            "          |sum E_ab[W] - E_direct[W]| = %.3e (rel %.3e)  "
            "|sum E_ab[V] - E_sum[V]| = %.3e (rel %.3e)\n"
            "          |sum delta - declared delta| = %.3e  |Im sum E_ab[W]| = %.3e  %s"
            % (state["index"], state["energy"], direct.real, bare_declared.real,
               declared_delta.real, residual, relative, bare_residual, bare_relative,
               delta_residual, imaginary, "ok" if ok else "FAILED")
        )
    if failures:
        raise SystemExit("%d state(s) failed a reconstruction check" % failures)
    print("all %d state(s) reconstruct both the screened and bare direct terms within %g"
          % (len(states), tolerance))


if __name__ == "__main__":
    main(sys.argv)
