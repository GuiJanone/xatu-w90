#pragma once
#include <armadillo>

namespace xatu {
// Point-density RPA in (G, atomic plane) order. No quadrature weights or deltas.
// With the orbital form factor (formfactor.file) the planes become channels: each carries a
// Gaussian z profile of rms sigma about its height. A channel of sigma = 0 is a point plane,
// and every function below then evaluates exactly the point-plane expression.
struct AtomicScreeningResult {
    arma::cx_mat P, B, R, W;
    double residual = 0.0;
};

AtomicScreeningResult solveAtomicScreening(const arma::cx_mat& P, const arma::cx_mat& B);
// Average the output of the full inverse response to a z-uniform input.
// Returns M = I + J R T in G space, not inverse(I - J P T).
arma::cx_mat averageAtomicInverseDielectric(const AtomicScreeningResult&, const arma::vec& planeZ,
                                           const arma::vec& planeSigma,
                                           const arma::vec& magnitudes, const arma::vec& prefactors,
                                           double zmin, double zmax);
// Screened interaction with both z coordinates averaged uniformly over [zmin,zmax]:
// Wbar = Vbar + J R J^dagger in G space, Coulomb factors included. Singular channels are zero.
arma::cx_mat averageAtomicScreenedInteraction(const AtomicScreeningResult&, const arma::vec& planeZ,
                                             const arma::vec& planeSigma,
                                             const arma::vec& magnitudes, const arma::vec& prefactors,
                                             double zmin, double zmax);
// Block-diagonal bare kernel. Singular channels have a zero prefactor.
arma::cx_mat atomicCoulombKernel(const arma::vec& magnitudes, const arma::vec& prefactors,
                                const arma::vec& leftZ, const arma::vec& rightZ,
                                const arma::vec& leftSigma, const arma::vec& rightSigma);
// Uniform double thickness average of the head of W, with all G local fields in R.
std::complex<double> averageAtomicHead(const AtomicScreeningResult&, const arma::vec& planeZ,
                                      const arma::vec& planeSigma,
                                      double k, double prefactor, double zmin, double zmax);
// F(k,dz,t): exp(-k|z-z'|) averaged over two Gaussian profiles whose centres differ by dz and
// whose variances add to t^2. exp(-k|dz|) exactly when t = 0.
double gaussianCoulombFactor(double k, double dz, double t);
// Mean of |X| for X ~ N(dz, t^2): the q -> 0 finite part of the same kernel. |dz| when t = 0.
double gaussianMeanDistance(double dz, double t);
}
