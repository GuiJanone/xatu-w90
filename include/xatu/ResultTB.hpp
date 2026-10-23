#ifndef RESULTTB_HPP
#define RESULTTB_HPP

#pragma once
#include <armadillo>
#include "xatu/SystemTB.hpp"
#include "xatu/Result.hpp"

// Both routines expect every array in the local orbital basis: hhop, shop and motif as stored,
// and eigvec_stack holding the eigenvector coefficients on those same non-orthogonal orbitals.
// With an overlap present that is not what solveBands returns, so callers must undo the Lowdin
// transformation first; see ResultTB::localOrbitalEigenvectors.
extern "C" {
    void skubo_w_(int* nR, int* norb, int* norb_ex, int* nstates_ex, int* nv, int* nc, int* filling,
                  double* Rvec, double* bravaisLattice, std::complex<double>* motif, 
                  std::complex<double>* hhop, double* shop, int* nk, double* rkx, 
                  double* rky, double* rkz, std::complex<double>* fk_ex, double* e_ex, 
                  double* eigval_stack, std::complex<double>* eigvec_stack, double* eigval_qp_stack, int* nkmesh);

    void exciton_oscillator_strength_(int* nR, int* norb, int* norb_ex, int* nstates_ex, int* nv, int* nc, int* filling, 
                  double* Rvec, double* bravaisLattice, std::complex<double>* motif, 
                  std::complex<double>* hhop, double* shop, int* nk, double* rkx, 
                  double* rky, double* rkz, std::complex<double>* fk_ex, double* e_ex, 
                  double* eigval_stack, std::complex<double>* eigvec_stack, double* eigval_qp_stack, std::complex<double>* vme,
                  std::complex<double>* vme_ex, int* convert_to_au);
}

namespace xatu {

class ExcitonTB;

class ResultTB : public Result<SystemTB> {

    public:
        //// Constructor
        ResultTB(ExcitonTB* exciton_, arma::vec& eigval_, arma::cx_mat& eigvec_);
        ~ResultTB() = default;
        
        //// Observables
        // First recover hidden methods from Result<SystemTB>
        using Result<SystemTB>::spinX; // Add overload for spinX
        using Result<SystemTB>::writeRealspaceAmplitude;

        // Define additional methods
        arma::cx_vec spinX(const arma::cx_vec&);
        arma::mat velocity(int);
        arma::cx_vec velocitySingleParticle(int, int, int, std::string);
        arma::cx_mat excitonOscillatorStrength();
        arma::cube layerCharacter(int nstates);
        double realSpaceWavefunction(const arma::cx_vec&, int, int,
                                     const arma::rowvec&, const arma::rowvec&);

        // Output and plotting
        void writeRealspaceAmplitude(const arma::cx_vec&, int, const arma::rowvec&, FILE*, int ncells = 3);
        void writeAbsorptionSpectrum();        
        void writeLayerCharacter(int nstates, FILE*);
        
    private:
        arma::cx_vec addExponential(arma::cx_vec&, const arma::rowvec&);
        arma::cx_cube localOrbitalEigenvectors() const;
        arma::cx_cube positionMatrices() const;
};


}

#endif