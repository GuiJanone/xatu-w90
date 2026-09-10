#include "xatu/ChebyshevGrid.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

// Same literal as the PI macro in ExcitonTB.hpp; this translation unit deliberately does
// not include that header, so the value is repeated rather than shared.
#define CHEB_PI 3.141592653589793

namespace xatu {

/**
 * Build the Chebyshev collocation grid. Moved verbatim from ExcitonTB::buildChebGrid; the
 * interval resolution and the configuration checks stay with the caller.
 */
ChebGrid makeChebGrid(const arma::vec& atomZ, int Nz, double zmin, double zmax) {
    if (Nz <= 0) {
        throw std::runtime_error("Chebyshev order must be positive.");
    }
    if (!(zmax > zmin)) {
        throw std::runtime_error("Invalid Chebyshev interval: zmax must be greater than zmin.");
    }
    if (atomZ.is_empty() || !atomZ.is_finite()) {
        throw std::runtime_error("Chebyshev grid requires finite centre heights.");
    }
    if (atomZ.min() < zmin - 1E-10 || atomZ.max() > zmax + 1E-10) {
        throw std::runtime_error("Atomic z positions must lie inside the Chebyshev interval.");
    }

    ChebGrid grid;
    grid.Nz = Nz;
    grid.zmin = zmin;
    grid.zmax = zmax;

    grid.x_nodes.set_size(Nz);
    grid.z_nodes.set_size(Nz);
    grid.weights.set_size(Nz);
    grid.C.set_size(Nz, Nz);

    for (int j = 0; j < Nz; ++j) {
        double x = std::cos(CHEB_PI * (j + 0.5) / Nz);
        grid.x_nodes(j) = x;
        grid.z_nodes(j) = 0.5 * (grid.zmax + grid.zmin) + 0.5 * (grid.zmax - grid.zmin) * x;

        double theta = std::acos(x);
        for (int n = 0; n < Nz; ++n) {
            grid.C(j, n) = std::cos(n * theta);
        }
    }

    grid.Cinv = arma::inv(grid.C);

    arma::vec moments(Nz, arma::fill::zeros);
    const double zscale = 0.5 * (grid.zmax - grid.zmin);
    for (int n = 0; n < Nz; ++n) {
        if (n == 0) {
            moments(n) = 2.0 * zscale;
        }
        else if (n % 2 == 0) {
            moments(n) = 2.0 * zscale / (1.0 - n * n);
        }
        else {
            moments(n) = 0.0;
        }
    }
    grid.weights = arma::solve(grid.C.t(), moments);

    const int natoms = atomZ.n_elem;
    grid.atomChebEval.set_size(natoms, Nz);
    grid.atomDelta.set_size(natoms, Nz);

    for (int a = 0; a < natoms; ++a) {
        double z = atomZ(a);
        double x = (2.0 * z - (grid.zmax + grid.zmin)) / (grid.zmax - grid.zmin);
        x = std::max(-1.0, std::min(1.0, x));
        double theta = std::acos(x);

        for (int n = 0; n < Nz; ++n) {
            grid.atomChebEval(a, n) = std::cos(n * theta);
        }

        for (int j = 0; j < Nz; ++j) {
            if (std::abs(grid.weights(j)) < 1E-14) {
                throw std::runtime_error("Chebyshev quadrature weight is too close to zero.");
            }

            double delta = 0.0;
            for (int n = 0; n < Nz; ++n) {
                delta += grid.atomChebEval(a, n) * grid.Cinv(n, j);
            }
            grid.atomDelta(a, j) = delta / grid.weights(j);
        }
    }

    return grid;
}

/**
 * Eq.(1.16) validation. Moved verbatim from ExcitonTB::validateChebGrid; the centre count
 * now comes from atomZ rather than from the system.
 */
void validateChebGrid(const ChebGrid& grid, const arma::vec& atomZ) {
    const int natoms = atomZ.n_elem;
    double max_error = 0.0;

    for (int a = 0; a < natoms; ++a) {
        for (int n = 0; n < grid.Nz; ++n) {
            double reconstructed = 0.0;
            for (int j = 0; j < grid.Nz; ++j) {
                reconstructed += grid.weights(j) * grid.atomDelta(a, j) * grid.C(j, n);
            }

            double exact = grid.atomChebEval(a, n);
            double error = std::abs(reconstructed - exact);
            max_error = std::max(max_error, error);

            if (n <= 2 && error > 1E-6) {
                throw std::runtime_error("Catastrophic atomDelta validation error for a low-order Chebyshev polynomial.");
            }
            if (error > 1E-8) {
                std::cout << "Warning: atomDelta Chebyshev polynomial validation error for atom "
                          << a << ", order " << n << " is " << error << std::endl;
            }
        }
    }

    if (max_error > 1E-10) {
        std::cout << "Warning: maximum atomDelta validation error = " << max_error << std::endl;
    }
}

}
