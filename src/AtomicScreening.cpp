#include "xatu/AtomicScreening.hpp"
#include <cmath>
#include <stdexcept>

namespace xatu {
namespace {
void checkAverageInputs(const AtomicScreeningResult& result, const arma::vec& z,
                        const arma::vec& k, const arma::vec& c, double lo, double hi) {
    const arma::uword n=z.n_elem, ng=k.n_elem;
    if (n==0 || ng==0 || c.n_elem!=ng || !(hi>lo) || !std::isfinite(lo+hi) ||
        !z.is_finite() || !k.is_finite() || !c.is_finite() || arma::any(k<0) ||
        z.min()<lo || z.max()>hi || result.R.n_rows!=n*ng || result.R.n_cols!=n*ng ||
        !result.R.is_finite())
        throw std::invalid_argument("Atomic inverse average: invalid interval, coordinates or response.");
}

// J[G,G'a] = delta[G,G'] (1/(hi-lo)) integral_lo^hi dz B_G(z,z_a): the bare kernel from a
// plane to a uniformly averaged coordinate. B is symmetric in its two heights, so the same
// J averages either the observation or the source coordinate.
arma::cx_mat uniformPlaneAverage(const arma::vec& z, const arma::vec& k, const arma::vec& c,
                                 double lo, double hi) {
    const arma::uword n=z.n_elem, ng=k.n_elem;
    arma::cx_mat J(ng,ng*n,arma::fill::zeros);
    for (arma::uword g=0;g<ng;++g)
        for (arma::uword a=0;a<n;++a)
            // Stable as k tends to zero; a singular Coulomb channel has c=0.
            J(g,g*n+a)=k(g)==0 ? c(g) : c(g)*
                (-std::expm1(-k(g)*(z(a)-lo))-std::expm1(-k(g)*(hi-z(a))))/(k(g)*(hi-lo));
    return J;
}

// (1/L^2) double integral of exp(-k|z-z'|) over [lo,hi]^2 = 2*(x-1+exp(-x))/x^2, x=kL,
// evaluated without subtractive cancellation.
double uniformBareFactor(double x) {
    return x<1e-3 ? 1-x/3+x*x/12-x*x*x/60+x*x*x*x/360
                  : 2*(x+std::expm1(-x))/(x*x);
}
}

arma::cx_mat averageAtomicInverseDielectric(const AtomicScreeningResult& result, const arma::vec& z,
                                           const arma::vec& k, const arma::vec& c, double lo, double hi) {
    checkAverageInputs(result,z,k,c,lo,hi);
    const arma::uword n=z.n_elem, ng=k.n_elem;
    const arma::cx_mat J=uniformPlaneAverage(z,k,c,lo,hi);
    arma::cx_mat T(ng*n,ng,arma::fill::zeros);
    for (arma::uword g=0;g<ng;++g)
        for (arma::uword a=0;a<n;++a)
            T(g*n+a,g)=1;
    return arma::eye<arma::cx_mat>(ng,ng)+J*result.R*T;
}

arma::cx_mat averageAtomicScreenedInteraction(const AtomicScreeningResult& result, const arma::vec& z,
                                             const arma::vec& k, const arma::vec& c, double lo, double hi) {
    checkAverageInputs(result,z,k,c,lo,hi);
    const arma::uword ng=k.n_elem;
    const arma::cx_mat J=uniformPlaneAverage(z,k,c,lo,hi);
    // The bare kernel is diagonal in G; a singular channel (c=0) contributes nothing.
    arma::cx_mat Wbar(ng,ng,arma::fill::zeros);
    for (arma::uword g=0;g<ng;++g)
        if (c(g)!=0) Wbar(g,g)=c(g)*uniformBareFactor(k(g)*(hi-lo));
    // Both coordinates averaged over the same interval, all G,G' couplings kept.
    Wbar+=J*result.R*J.t();
    return Wbar;
}

AtomicScreeningResult solveAtomicScreening(const arma::cx_mat& P, const arma::cx_mat& B) {
    if (P.is_empty() || P.n_rows != P.n_cols || B.n_rows != P.n_rows || B.n_cols != P.n_cols ||
        !P.is_finite() || !B.is_finite())
        throw std::invalid_argument("Atomic screening: invalid P or B.");
    AtomicScreeningResult result;
    result.P = P;
    result.B = B;
    const arma::cx_mat dielectricCharge = arma::eye<arma::cx_mat>(P.n_rows,P.n_cols) - P*B;
    if (!arma::solve(result.R, dielectricCharge, P, arma::solve_opts::no_approx))
        throw std::runtime_error("Atomic screening: singular I-PB.");
    result.W = B + B*result.R*B;
    result.residual = arma::norm(dielectricCharge*result.R-P,"fro") / std::max(1.0,arma::norm(P,"fro"));
    const double wResidual = arma::norm(result.W-B-B*P*result.W,"fro") / std::max(1.0,arma::norm(B,"fro"));
    if (!result.W.is_finite() || !result.R.is_finite() || result.residual > 1e-10 || wResidual > 1e-10)
        throw std::runtime_error("Atomic screening: failed Dyson residual check.");
    return result;
}

arma::cx_mat atomicCoulombKernel(const arma::vec& k, const arma::vec& c,
                                const arma::vec& leftZ, const arma::vec& rightZ) {
    if (k.n_elem != c.n_elem || !k.is_finite() || !c.is_finite() ||
        !leftZ.is_finite() || !rightZ.is_finite() || arma::any(k < 0))
        throw std::invalid_argument("Atomic screening: invalid Coulomb coordinates.");
    arma::cx_mat result(k.n_elem*leftZ.n_elem,k.n_elem*rightZ.n_elem,arma::fill::zeros);
    for (arma::uword g=0; g<k.n_elem; ++g)
        for (arma::uword i=0; i<leftZ.n_elem; ++i)
            for (arma::uword j=0; j<rightZ.n_elem; ++j)
                result(g*leftZ.n_elem+i,g*rightZ.n_elem+j) = c(g)*std::exp(-k(g)*std::abs(leftZ(i)-rightZ(j)));
    return result;
}

std::complex<double> averageAtomicHead(const AtomicScreeningResult& result, const arma::vec& z,
                                      double k, double c, double lo, double hi) {
    if (!(k>0) || !(hi>lo) || !std::isfinite(k+c+lo+hi) || z.is_empty() ||
        !z.is_finite() || z.min()<lo || z.max()>hi || result.R.n_rows<z.n_elem)
        throw std::invalid_argument("Atomic screening: invalid head averaging interval.");
    const double x=k*(hi-lo);
    const double bareFactor = uniformBareFactor(x);
    arma::vec a(z.n_elem);
    for (arma::uword i=0; i<z.n_elem; ++i)
        a(i)=c*(-std::expm1(-k*(z(i)-lo))-std::expm1(-k*(hi-z(i))))/x;
    return c*bareFactor + arma::as_scalar(a.t()*result.R.submat(0,0,z.n_elem-1,z.n_elem-1)*a);
}
}
