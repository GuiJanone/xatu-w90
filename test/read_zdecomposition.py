"""Reader for xatu_q2d_atomic_zdecomposition_v1 files.

The file holds E_ab(lambda) = <A^lambda|K^d_ab|A^lambda> in eV, the z-site-pair
decomposition of the BSE direct term. Layer grouping, plotting and physical
interpretation stay outside XATU and outside this reader; this only parses the
file and checks the reconstruction sum_ab E_ab = E_direct that XATU reports.

    python test/read_zdecomposition.py <file> [tolerance]
"""

import sys

import numpy as np


def read(path):
    """Return (z, states), z an (Nsites,) array and states a list of dicts."""
    z, states, header = [], [], None
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                if header is None and line.startswith("# xatu_q2d_atomic_zdecomposition"):
                    header = line[1:].strip()
                continue
            fields = line.split()
            if fields[0] == "sites":
                nsites = int(fields[1])
            elif fields[0] == "z":
                z.append(float(fields[2]))
            elif fields[0] == "state":
                state = {"index": int(fields[1])}
                state.update({k: float(v) for k, v in zip(fields[2::2], fields[3::2])})
                state["Eab"] = np.zeros((nsites, nsites), dtype=complex)
                states.append(state)
            else:
                a, b = int(fields[0]), int(fields[1])
                states[-1]["Eab"][a, b] = float(fields[4]) + 1j * float(fields[5])
    if header != "xatu_q2d_atomic_zdecomposition_v1":
        raise ValueError("not a v1 z-site decomposition file: %s" % path)
    if len(z) != nsites:
        raise ValueError("expected %d site heights, found %d" % (nsites, len(z)))
    return np.array(z), states


def main(argv):
    if not 2 <= len(argv) <= 3:
        raise SystemExit(__doc__)
    tolerance = float(argv[2]) if len(argv) == 3 else 1e-10
    z, states = read(argv[1])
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
