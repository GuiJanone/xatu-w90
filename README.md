# Xatu

<div align=center>

![GitHub release (with filter)](https://img.shields.io/github/v/release/Peteracn96/xatu)
[![contributions welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg?style=flat)](https://github.com/Peteracn96/xatu/issues)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![arXiv](https://img.shields.io/badge/arXiv-2603.10966-red.svg)](https://arxiv.org/abs/2603.10966)
[![Documentation Status](https://readthedocs.org/projects/xatu-documentation/badge/?version=latest&style=flat)](https://xatu-documentation.readthedocs.io/en/latest/)

</div>  

Xatu (_eXcitons from ATomistic calcUlations_) is a program and library designed to solve the **Bethe-Salpeter equation** (BSE) of any material. Starting with electronic band structures from either tight-binding or DFT based on local orbitals, the BSE is constructed. Its diagonalization then yields the exciton spectrum, which can then be postprocessed to characterize the excitons and their optical properties.

<p align="center">
  <img src="hbn_xatu_example.png" width="90%" height="90%">
</p>

The theory behind the code plus details about the implementation and some usage examples can be found in our paper [Efficient computation of optical excitations in two-dimensional materials with the Xatu code](https://doi.org/10.1016/j.cpc.2023.109001). If you find 
our paper or the code useful, please consider citing us.

The new version of the code computes the exciton states without the need of any external model parameters through a 2D implementation of the microscopic dielectric function within the random-phase approximation (RPA). The RPA macroscopic dielectric function faithfully reproduces that from first-principles calculations. Both strict 2D or quasi-2D calculations can be used to compute the dielectric function and the excitons. The theory behind this new version can be found in the paper [Microscopic screening theory for excitons in two-dimensional materials: A bridge between effective models and _ab initio_ descriptions](https://arxiv.org/abs/2603.10966). If you find the paper or the code useful, please consider citing it.

<p align="center">
  <img src="epsilon_vs_q_hBN.jpg" width="75%" height="75%">
</p>

## Installation
Xatu is built upon the Armadillo C++ library for linear algebra, which is also based on the standard libraries por linear algebra, namely BLAS, LAPACK and ARPACK.
### Ubuntu 22.04 LTS native and WSL
Install the required libraries:
```
sudo apt-get install libopenblas-dev liblapack-dev libarpack2-dev libarmadillo-dev
```

The library (```libxatu.a```) can be automatically built running the following command:
```
make build
```

Then, the Xatu binary is built running:
```
make xatu
```

Alternatively, one can define scripts that make use of the functions defined in the library. To compile them, it suffices to put the script in the ```/main```folder and run
```
make [script]
```

### MacOS
For MacOS the dependencies can be installed via ```brew```. To build the library it is recommended to use brew's ```gcc``` compiler instead of ```clang```.
```
brew install gcc openblas lapack arpack armadillo
```

Then, specify in the Makefile the new compiler as well as the location of the libraries:
```
CC = g++-13
INCLUDE = -I$(PWD)/include -I/opt/homebrew/include -I/opt/homebrew/opt/openblas/include
LIBS = -DARMA_DONT_USE_WRAPPER -L$(PWD) -L/opt/homebrew/lib -L/opt/homebrew/opt/openblas/lib -lxatu -larmadillo -lopenblas -llapack -fopenmp -lgfortran -larpack
```

### General
In case that the libraries are not available through repositories, it is always possible to manually download and compile them. For specific instructions on how to install each library we refer to the documentation provided by each of these libraries. For instance, for Armadillo:

Clone the Armadillo library repository:
```git clone https://gitlab.com/conradsnicta/armadillo-code.git```

To install Armadillo run:
```
cd armadillo-code
cmake .
make install
```

Once they are compiled, to link the libraries we have to modify the Makefile to specify the directories where they are installed (e.g. Armadillo and OpenBLAS):
```
INCLUDE = -I/dir/armadillo/include -I/another_dir/OpenBLAS/include/
LIBS = -L/another_dir/OpenBLAS/lib
```

## Coulomb potential and point orbitals
With `potential coulomb` the direct term can be screened by a constant dielectric tensor given in the exciton file as `coulomb.epsilon eps_par eps_perp` (in-plane and along z, default `1 1`); the exchange is never screened by it. In three-dimensional crystals this is the intended way to screen excitons, since the reciprocal-space mode accepts only the Coulomb potential there.

Tight-binding orbitals are treated as point charges, so the interaction between charges on the same atom is the Coulomb potential at r = 0. Both modes replace it by its value at the `regularization` length a (default: the lattice parameter). In real space the lattice sum is then truncated beyond `cutoff`, so weakly bound excitons, and the exchange in 3D, must be converged in it. In reciprocal space the Coulomb kernel, direct and exchange, is evaluated with an Ewald split: a Gaussian-damped part summed over the G vectors inside `gcutoff` and a short-range part summed over neighbouring atoms, so the results converge in `gcutoff` to the same point-orbital model without a real-space cutoff. Results depend on a whenever the exciton is localized enough for the on-site term to matter. The default a (the lattice parameter) is usually longer than the bonds, which makes the on-site interaction weaker than the nearest-neighbour one: the point-charge kernel is then not positive definite and the bare exchange can become attractive (in LiF it lowers a singlet instead of raising it). Do not rely on the default. In reciprocal space, `formfactor.file` (the crystal2wannier `--spread` sidecar) replaces the regularized on-site value by that of Gaussian orbitals with the given variances, e^2/(4 pi eps0) sqrt(2/pi)/sqrt(sigma_a^2 + sigma_b^2) for each orbital pair at one centre (sigma^2 = trace/3; in 2D the in-plane form sqrt(pi/2)/sqrt(sigma_a^2 + sigma_b^2) with the in-plane variances). It is the same key and file as the form factor of the q2d screening modes: with a screening file it is read from there by every part of the calculation that uses orbital spreads (the q2d densities, the Coulomb on-site value) and the exciton-file key is ignored; without one it is read from the exciton file. Beyond the on-site term the Coulomb kernel keeps point charges. Without spreads, a = sqrt(pi) sigma reproduces the on-site interaction of Gaussian orbitals of spread sigma. Transition densities are built orbital by orbital, from products of the same orbital in both bands (with or without the form factor), so a transition between different orbitals of one atom carries no density and gets no exchange: in ionic crystals such as LiF the bright F 2p -> s exciton has none, while transitions whose bands share orbital character are unaffected.

The bare exchange inside a finite BSE window lacks the screening of the bands outside it, which can push bright states to unphysically high energies. `exchange.potential ccoulomb` (reciprocal space, any direct potential) screens the Coulomb exchange with those bands only. Their polarizability is evaluated at q -> 0 from all band pairs except the BSE ones, giving a dielectric tensor in 3D and a screening length r0 in 2D, and it is switched off below the nearest-neighbour distance, where the exchange stays bare. Set `spin false` in the exciton file for spinless models when no screening file gives it.

## HDF5 output
With HDF5 support (`libhdf5-dev`), build with `make build HDF5=1` and `make xatu HDF5=1`. The `-H` (`--hdf5`) flag then writes all
exciton outputs to one compressed archive, `<label>.h5`, instead of the separate text files. The energies are always stored;
`-c`, `-k`, `-r` and `-s` add the states, the k-space and real-space wavefunctions and the spin, as they do for the text output.
`--compression` sets the gzip level (0-9, default 4). The absorption spectrum (`-a`) and the self-energy (`-i`) are still written as text.
```
xatu system.model exciton.txt -n 100 -c -k -r 1 -s -H
```
Layout (energies in eV, lengths in the units of the system file, arrays in C order, band and k indices 0-based):
```
/                    attributes: calculation parameters (k mesh, bands, potential, dielectric, cutoff, TDA, command line, ...)
/system              bravais_lattice, reciprocal_lattice, motif, orbitals
/kpoints             (nk, 3) BZ mesh of the BSE
/bands               indices, energies (nk, nbands), eigenvectors (nk, nbands, norb) with -c
/basis               (dim, 3) electron-hole basis: valence band, conduction band, k index (with -c)
/realspace           positions, cell, atom of the sites of the real-space wavefunction (with -r)
/summary             energies, degeneracy_group, spin of all stored states
/excitons/0001 ...   one group per state, ordered by energy: eigval, state, state_antiresonant (no TDA),
                     kwf (nk), rswf (nsites), spin (total, hole, electron)
```
Here `kwf` is the probability per k point, summing to 1 (the text `.kwf` divides it by the spacing of the first two k points
and replicates it over the neighbouring zones), and `rswf[site]` is the electron probability at `/realspace/positions[site]`.
Reading it from Python:
```python
import h5py
with h5py.File("hBN.h5") as f:
    E = f["summary/energies"][()]
    X = f["excitons/0001/state"][()]      # complex128, indexed like /basis
    kwf = f["excitons/0001/kwf"][()]      # on f["kpoints"]
```
`test/check_hdf5_export.py` compares the archive with the text outputs of the same run.

## Documentation
The documentation for the library is generated using Doxygen. To build it, we have to install Doxygen and then run from the ```/docs```folder:
```
doxygen docs.cfg
```

The documentation can be accessed then in ```/docs/html```, by opening ```index.html```.
