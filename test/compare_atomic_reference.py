"""Compare native atomic screening with independently recovered old-run P and W.

Usage: python test/compare_atomic_reference.py atomic_mos2.dat convergence_diagnostics output.json
Only needs numpy. The reference directory is the existing MoS2 diagnostic archive.
"""
from pathlib import Path
import json
import sys
import numpy as np


def read_atomic(path):
    lines = iter(line.strip() for line in Path(path).read_text().splitlines()
                 if line.strip() and not line.startswith('#'))
    key, n = next(lines).split()
    assert key == 'planes'
    z = np.array([float(next(lines)) for _ in range(int(n))])
    key, n = next(lines).split()
    assert key == 'G'
    G = np.array([[float(x) for x in next(lines).split()] for _ in range(int(n))])
    results = []
    for line in lines:
        tag, iq, *q = line.split()
        assert tag == 'q' and int(iq) == len(results)
        item = {'q': np.array(q, float)}
        for expected in ('P', 'B', 'R', 'W', 'epsilon_at', 'inverse_epsilon_at'):
            key, n = next(lines).split()
            assert key == expected
            n = int(n)
            data = np.array([[float(v) for v in next(lines).split()] for _ in range(n*n)])
            item[key] = (data[:, 0] + 1j*data[:, 1]).reshape(n, n)
        results.append(item)
    return z, G, results


def relative(a, b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-30))


def compare(native, reference):
    z, G, results = read_atomic(native)
    old = np.load(Path(reference)/'Nz96/operators.npz')
    assert np.allclose(G, old['G'], rtol=0, atol=1e-12)
    report = []
    for iq, a in enumerate(results):
        q = float(np.linalg.norm(a['q']))
        ref = np.load(Path(reference)/f'analysis/data/atomic_reference_q{q:g}.npz')
        assert np.allclose(z, ref['atom_z'], rtol=0, atol=1e-12)
        assert np.allclose(a['q'], old['q'][iq], rtol=0, atol=1e-12)
        nz = len(old['z'])
        B = np.zeros_like(a['B'])
        for g in range(len(G)):
            kg = np.linalg.norm(G[g]+a['q'])
            c = old['v'][iq, g*nz, g*nz]
            B[g*len(z):(g+1)*len(z), g*len(z):(g+1)*len(z)] = c*np.exp(-kg*abs(z[:, None]-z))
        W_at_ref = np.linalg.solve(np.eye(len(B))-B@ref['S'], B)
        sample = ref['z']
        left = np.zeros((len(sample), len(B)), complex)
        c = B[0, 0]
        left[:, :len(z)] = c*np.exp(-q*abs(sample[:, None]-z))
        W_head = c*np.exp(-q*abs(sample[:, None]-sample))+left@a['R']@left.T
        row = dict(q_Ainv=q, native_P_vs_recovered=relative(a['P'], ref['S']),
                   native_B_vs_analytic=relative(a['B'], B),
                   native_W_at_vs_reference=relative(a['W'], W_at_ref),
                   native_W_head_vs_reference=relative(W_head.real, ref['W']),
                   W_hermiticity=relative(a['W'], a['W'].conj().T),
                   inverse_residual=relative(a['epsilon_at']@a['inverse_epsilon_at'], np.eye(len(B))))
        report.append(row)
        assert max(row[k] for k in row if k != 'q_Ainv') < 1e-8, row
    return report


if __name__ == '__main__':
    report = compare(sys.argv[1], sys.argv[2])
    Path(sys.argv[3]).write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
