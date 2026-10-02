We provide a battery of regression tests to ease the development of the code. As regression tests, they ensure that the simulations done are
reproducible, i.e. repeating the same simulation with the same parameters returns the same physical values. To this end, the tests are done
using the model files under ```/models```, meaning that any change in these files will results in the tests failing. The exciton configuration files,
on the other hand, are not used by the tests and can be modified freely.

The separate `atomic_screening.cpp` suite covers atomic screening and the
inverse-first `q2d_averaged` API. Run it from the repository root after building
the library; compile with the same include/link flags as the application.
Its small-model tests also use the example configurations. `averaged_sweep.cpp`
is a bounded MoS2 screening integration driver (no production BSE).
The `unit` task of `atomic_screening.cpp` also covers the optional z-plane
decomposition of the BSE direct term: reconstruction of the production direct
expectation value, agreement with `E_lambda - <H0>` of the diagonalized BSE, and
that enabling the diagnostic leaves the Hamiltonian and eigenpairs untouched.
It also covers assembly from a reordered custom BSE basis, which has the same
dimension as the default one but a different row-to-(v,c,k) map.
`read_zdecomposition.py` parses the resulting `*_zdecomposition.dat`, rejects
structurally incomplete files, and repeats the reconstruction check outside XATU;
`test_read_zdecomposition.py` tests that reader and needs no test framework:

```
python test/test_read_zdecomposition.py [path/to/output_zdecomposition.dat]
```

`layers.cpp` covers the layer features on a toy bilayer made of two hBN layers.
For `ResultTB::layerCharacter` it checks:
- the normalization;
- a brute-force sum of `|Psi|^2` built from the basis rows;
- spinX-style one-body marginals;
- the existing real-space route (`realSpaceWavefunction`) summed over the supercell;
- a permuted assembly basis;
- the mirror symmetry `P(1,1) = P(2,2)`, `P(1,2) = P(2,1)` per degenerate multiplet.

For `decouple.hoppings` and `decouple.localfields` it checks that the right
polarizability entries vanish and nothing else changes, and that both options
reject invalid setups. Build it like `atomic_screening.cpp` and run it from the
repository root:

```
g++ -O2 -Iinclude test/layers.cpp -L. -lxatu -larmadillo -lopenblas -llapack -larpack -fopenmp -lgfortran -o test/bin/layers.x
OMP_NUM_THREADS=4 test/bin/layers.x
```

`check_atomic_screening.py` is an independent check of a `*_q2d_atomic.dat` file:
it takes only P, the plane heights, G and q from it, rebuilds the bare kernel B
and the solve R = (I-PB)^-1 P, W = B+BRB with numpy, and compares with what XATU
wrote (tolerance 1e-9 relative). `--averaged` also compares the q2d_averaged
`*_invepsilon.dat` of the same q against a quadrature average instead of XATU's
closed form, and `--smearing` shows the Gaussian-smeared continuous-z solve
converging to the plane result. The Chebyshev backend it stands in for is kept at
the `chebyshev-final` tag.

```
python test/check_atomic_screening.py <label>_q2d_atomic.dat --averaged <q>_invepsilon.dat --smearing
```

The gtest suite in `tests.cpp` needs `libgtest-dev`, which is not installed in
every development environment; when it is missing that suite cannot be built and
its status is unknown rather than passing.

To use the tests correctly, first build the library with the changes to be tested from the root of the repository:
```
make build
```

Then build and run the test from the ```test/``` folder:
```
cd test/
make tests
./bin/tests.x
```

You will get a string for each test with its description, and whether it was succesful or not, and a final summary with the total amount of passed and failed tests.
The testing is based on the Catch2 library, so we refer to its documentation for further information on how to deploy additional tests. Lastly, the library provides
a very useful ```help``` flag for the executable:
```
./bin/tests.x -h
```

which will list parameters that can be passed to the test executable to tune the testing process (for instance, to run only one test if you know which one is failing).
