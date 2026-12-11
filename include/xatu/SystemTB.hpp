#pragma once
#include "xatu/System.hpp"

#ifndef constants
#define PI 3.141592653589793
#define ec 1.6021766E-19
#define eps0 8.8541878E-12
#endif

namespace xatu {

/**
 * The System class contains all information regarding the system where we want to compute
 * the exciton spectrum. It is defined as a sub-class of Crystal.
*/
class SystemTB : public System {
    
    //// Attributes
    protected:
        bool isTriangular_ = false;
        bool isAU_ = false;

    // Const references to expose relevant attributes in a read-only way
    public:
        // Returns true if the system matrices (hamiltonian and overlap) are triangular
        const bool& isTriangular = isTriangular_;
        // Returns true if the system is in atomic units 
        const bool& isAU = isAU_;
    
    //// Methods
    /* Constructors and destructor */
    protected:
        SystemTB(){}; // Protected so that SystemTB cannot be initialized without parameters
    public:
        SystemTB(const SystemTB&);
        SystemTB(const SystemConfiguration&);  
        ~SystemTB(){};

        /* Setters */
        void setTriangular(bool);
        void setAU(bool);

        /* Bloch Hamiltonian */
        arma::cx_mat hamiltonian(arma::rowvec k) const;
        arma::cx_mat overlap(arma::rowvec k) const;
        using System::solveBands;
        void solveBands(arma::rowvec&, arma::vec&, arma::cx_mat&) const;
        // Same, with H(k) and S(k) kept only where mask is 1, e.g. to cut the coupling between layers.
        void solveBands(const arma::rowvec& k, const arma::mat& mask, arma::vec&, arma::cx_mat&) const;
        // S(k)^-1/2. solveBands returns eigenvectors of the Lowdin-transformed Hamiltonian,
        // so multiplying by this recovers their coefficients in the original local orbital basis.
        arma::cx_mat lowdinMatrix(const arma::rowvec&) const;
        void solveBands(std::string kpointsfile, bool bandTracking = false, double spinTol = 0.1) const;
        void trackBands(const std::vector<arma::cx_mat>& prevEigvecs,
                        const std::vector<arma::vec>&    prevSpinZs,
                        const std::vector<arma::vec>&    prevEigvals,
                        arma::cx_mat& eigvec,
                        arma::vec&    eigval,
                        double        spinTol) const;

        /* Gauge */
        arma::cx_vec latticeToAtomicGauge(const arma::cx_vec&, const arma::rowvec&);
        arma::cx_vec atomicToLatticeGauge(const arma::cx_vec&, const arma::rowvec&);

        /* Observables */
        double expectedSpinZValue(const arma::cx_vec&) const;
        double expectedSpinYValue(const arma::cx_vec&);
        double expectedSpinXValue(const arma::cx_vec&);      

        arma::cx_vec velocity(const arma::rowvec, int, int) const;  
    
    private:
        void orthogonalize_hamiltonian(const arma::rowvec&, arma::cx_mat&) const;
        arma::cx_mat inverseSquareRoot(const arma::cx_mat& s, const arma::rowvec& k) const;
        // Fixed basis inside degenerate groups of eigenstates (spin pure, reproducible).
        void fixDegenerateBasis(const arma::vec&, arma::cx_mat&) const;
};

}
