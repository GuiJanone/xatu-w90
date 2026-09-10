#pragma once
#include <armadillo>

namespace xatu {

/**
 * Chebyshev collocation grid over an out-of-plane interval [zmin, zmax].
 * @details Nodes, the Chebyshev matrix C and its inverse, the quadrature weights, and per
 * centre the polynomial values atomChebEval and the collocation deltas atomDelta.
 */
struct ChebGrid {
    int Nz = 0;
    double zmin = 0.0;
    double zmax = 0.0;
    arma::vec x_nodes;
    arma::vec z_nodes;
    arma::vec weights;
    arma::mat C;
    arma::mat Cinv;
    arma::mat atomChebEval;
    arma::mat atomDelta;
};

/// Composite (G, z-node) index used by every z-resolved matrix on this grid.
inline int chebIndex(int iG, int iz, int Nz) {
    return iG * Nz + iz;
}

/**
 * Build the grid from a list of out-of-plane centre heights. Pure mathematics: no XATU
 * state, no configuration, and no caching. Throws if Nz is not positive, if the interval
 * is empty, if a centre lies outside it, or if a quadrature weight is too near zero.
 */
ChebGrid makeChebGrid(const arma::vec& atomZ, int Nz, double zmin, double zmax);

/**
 * Check Eq.(1.16): sum_j weights(j) atomDelta(a,j) C(j,n) must reproduce atomChebEval(a,n)
 * for every centre a and order n. Throws for a large error at low order, warns otherwise.
 */
void validateChebGrid(const ChebGrid& grid, const arma::vec& atomZ);

}
