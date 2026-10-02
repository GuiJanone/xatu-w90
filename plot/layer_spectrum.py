"""Absorption spectrum coloured by the intralayer character of the excitons.

Inputs are the <label>.layers file written by `xatu -l` and the exciton
oscillator file written with -a (the `_osc` variant of the kubo_w.in exciton
spectrum name). Each line of the latter holds one exciton, in the order of the
BSE solutions: its energy in eV and the complex exciton velocity matrix element
v = (vx, vy, vz). As in skubo_w.f90, the state enters the spectrum with weight

    f_n = |v_n . e|^2 / E_n,    e the polarization (--polarization, default x),

times a lineshape (Lorentzian of half width --eta). The intralayer weight of a
state is I_n = sum_L P_n(L, L), its interlayer weight 1 - I_n. The colour at
each energy is the f_n x lineshape weighted average of I_n:

    S(w) = sum_n f_n L(w - E_n),    C(w) = sum_n f_n I_n L(w - E_n) / S(w).

Every state below the top of the plotted range must be in the .layers file
(xatu -n must reach that energy), otherwise the script stops.

--indirect <label>.layers marks the lowest state of a finite-momentum run
(totalmomentum) and prints its P(Le, Lh).

    python plot/layer_spectrum.py <label>.layers <name>_osc.dat
        [--indirect <label_Q>.layers] [--polarization x|y|xy] [--eta 0.025]
        [--range EMIN EMAX] [--output spectrum.png]
"""

import argparse
import os

import numpy as np

HEADER = "# xatu_layer_character_v1"
ENERGY_TOLERANCE = 1e-5  # eV, same state in both files
POINTS = 4000
CAPTION = "Diagnostic; not converged in k-mesh, band window or screening."


def read_layers(path):
    """Energies (n,) and joint layer probabilities P (n, L, L) of a .layers file."""
    with open(path) as handle:
        if handle.readline().strip() != HEADER:
            raise ValueError("%s is not a %s file" % (path, HEADER[2:]))
        tokens = iter([token for line in handle if not line.startswith("#") for token in line.split()])

    def expect(label):
        found = next(tokens, None)
        if found != label:
            raise ValueError("%s: expected %r, found %r" % (path, label, found))

    expect("layers")
    nlayers = int(next(tokens))
    expect("zcuts")
    for _ in range(nlayers - 1):
        next(tokens)
    expect("states")
    nstates = int(next(tokens))
    energies = np.zeros(nstates)
    P = np.zeros((nstates, nlayers, nlayers))
    for n in range(nstates):
        expect("state")
        if int(next(tokens)) != n + 1:
            raise ValueError("%s: states out of order" % path)
        energies[n] = float(next(tokens))
        P[n] = np.array([float(next(tokens)) for _ in range(nlayers * nlayers)]).reshape(nlayers, nlayers)
    if next(tokens, None) is not None:
        raise ValueError("%s: unexpected content after the last state" % path)
    return energies, P


def read_oscillators(path):
    """Energies (N,) and velocity matrix elements (N, 3) of an exciton _osc file."""
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != 7:
        raise ValueError("%s: expected 7 columns (E, Re/Im of vx, vy, vz)" % path)
    return values[:, 0], values[:, 1::2] + 1j * values[:, 2::2]


def oscillator_weights(energies, velocity, polarization):
    """|v . e|^2 / E for one in-plane polarization, or the x + y sum for 'xy'."""
    components = {"x": [0], "y": [1], "xy": [0, 1]}[polarization]
    return (np.abs(velocity[:, components]) ** 2).sum(axis=1) / energies


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("layers", help="<label>.layers from xatu -l")
    parser.add_argument("oscillators", help="exciton _osc file from xatu -a")
    parser.add_argument("--indirect", help=".layers file of a finite-momentum run, to mark its lowest state")
    parser.add_argument("--polarization", choices=("x", "y", "xy"), default="x")
    parser.add_argument("--eta", type=float, default=0.025, help="Lorentzian half width, eV")
    parser.add_argument("--range", type=float, nargs=2, metavar=("EMIN", "EMAX"),
                        help="energy range, eV (default: lowest state - 0.2 to lowest + 1.5)")
    parser.add_argument("--output", default="layer_spectrum.png", help="figure file")
    args = parser.parse_args()

    energies, P = read_layers(args.layers)
    oscillator_energies, velocity = read_oscillators(args.oscillators)
    if len(oscillator_energies) < len(energies):
        raise ValueError("the oscillator file has fewer states than the .layers file")
    mismatch = np.abs(oscillator_energies[:len(energies)] - energies).max()
    if mismatch > ENERGY_TOLERANCE:
        raise ValueError("the two files disagree on the state energies by %.2e eV; not the same run?" % mismatch)

    emin, emax = args.range if args.range else (energies[0] - 0.2, energies[0] + 1.5)
    if energies[-1] < emax + 5 * args.eta and len(energies) < len(oscillator_energies):
        raise ValueError("the .layers file stops at %.4f eV, below the range top %.4f eV plus 5 eta; "
                         "rerun with a larger -n" % (energies[-1], emax))
    f = oscillator_weights(oscillator_energies[:len(energies)], velocity[:len(energies)], args.polarization)
    intralayer = np.trace(P, axis1=1, axis2=2)

    omega = np.linspace(emin, emax, POINTS)
    lineshape = (args.eta / np.pi) / ((omega[:, None] - energies[None, :]) ** 2 + args.eta ** 2)
    spectrum = lineshape @ f
    colour = (lineshape @ (f * intralayer)) / spectrum
    spectrum /= spectrum.max()

    print("%d states, %d layers, polarization %s" % (len(energies), P.shape[1], args.polarization))
    print("brightest states in range (f normalised to the largest):")
    print("   n    E (eV)       f     intralayer   P(Le, Lh)")
    inside = np.where((energies >= emin) & (energies <= emax))[0]
    for n in inside[np.argsort(f[inside])[::-1][:8]]:
        print("%4d  %9.5f  %8.4f  %9.4f   %s" % (n + 1, energies[n], f[n] / f[inside].max(), intralayer[n],
                                                np.array2string(P[n], precision=4).replace("\n", "")))

    indirect = None
    if args.indirect:
        indirect_energies, indirect_P = read_layers(args.indirect)
        indirect = indirect_energies[0]
        print("lowest finite-momentum state: E = %.5f eV, intralayer %.4f, P(Le, Lh) = %s"
              % (indirect, np.trace(indirect_P[0]), np.array2string(indirect_P[0], precision=4).replace("\n", "")))

    stem = os.path.splitext(args.output)[0]
    np.savetxt(stem + ".dat", np.column_stack((omega, spectrum, colour)),
               header="polarization %s, eta %g eV. %s\nomega(eV)  spectrum(normalised)  intralayer_weight"
               % (args.polarization, args.eta, CAPTION))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    figure, axis = plt.subplots(figsize=(6.4, 4.0))
    segments = np.stack([np.column_stack((omega[:-1], spectrum[:-1])), np.column_stack((omega[1:], spectrum[1:]))], axis=1)
    line = LineCollection(segments, cmap="coolwarm_r", norm=plt.Normalize(0, 1), linewidth=2)
    line.set_array(0.5 * (colour[:-1] + colour[1:]))
    axis.add_collection(line)
    if indirect is not None:
        axis.axvline(indirect, color="0.3", linestyle="--", linewidth=1, label="lowest indirect exciton")
        axis.legend(fontsize=8)
    axis.set_xlim(emin, emax)
    axis.set_ylim(0, 1.05)
    axis.set_xlabel("Energy (eV)")
    axis.set_ylabel("Absorption (normalised, %s polarization)" % args.polarization)
    figure.colorbar(line, ax=axis, label="intralayer weight (1 intra, 0 inter)")
    figure.text(0.01, 0.01, CAPTION, fontsize=6)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(args.output, dpi=200)
    print("wrote %s and %s.dat" % (args.output, stem))


if __name__ == "__main__":
    main()
