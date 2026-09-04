#pragma once
#include <armadillo>

namespace xatu {
// Point-density RPA in (G, atomic plane) order. No quadrature weights or deltas.
struct AtomicScreeningResult {
    arma::cx_mat P, B, R, W;
    double residual = 0.0;
};

AtomicScreeningResult solveAtomicScreening(const arma::cx_mat& P, const arma::cx_mat& B);
// Block-diagonal bare kernel. Singular channels have a zero prefactor.
arma::cx_mat atomicCoulombKernel(const arma::vec& magnitudes, const arma::vec& prefactors,
                                const arma::vec& leftZ, const arma::vec& rightZ);
// Uniform double thickness average of the head of W, with all G local fields in R.
std::complex<double> averageAtomicHead(const AtomicScreeningResult&, const arma::vec& planeZ,
                                      double k, double prefactor, double zmin, double zmax);
}
