#ifndef RESULTTB_HPP
#define RESULTTB_HPP

#pragma once
#define ARMA_MAX_ELEM 0x200000000ULL
#define ARMA_64BIT_WORD
#include <armadillo>
#include "xatu/SystemTB.hpp"
#include "xatu/Result.hpp"

// Both routines expect every array in the local orbital basis: hhop, shop and motif as stored,
// and eigvec_stack holding the eigenvector coefficients on those same non-orthogonal orbitals.
// With an overlap present that is not what solveBands returns, so callers must undo the Lowdin
// transformation first; see ResultTB::localOrbitalEigenvectors.
extern "C" {
    void skubo_w_(int* nR, int* norb, int* norb_ex, int* nv, int* nc, int* filling,
                  double* Rvec, double* bravaisLattice, std::complex<double>* motif,
                  std::complex<double>* hhop, double* shop, int* nk, double* rkx,
                  double* rky, double* rkz, std::complex<double>* fk_ex, int* ldfk, double* e_ex,
                  double* eigval_stack, std::complex<double>* eigvec_stack, double* eigval_qp_stack, int* nkmesh);

    void exciton_oscillator_strength_(int* nR, int* norb, int* norb_ex, int* nv, int* nc, int* filling,
                  double* Rvec, double* bravaisLattice, std::complex<double>* motif,
                  std::complex<double>* hhop, double* shop, int* nk, double* rkx,
                  double* rky, double* rkz, std::complex<double>* fk_ex, int* ldfk, double* e_ex,
                  double* eigval_stack, std::complex<double>* eigvec_stack, double* eigval_qp_stack, std::complex<double>* vme,
                  std::complex<double>* vme_ex, int* convert_to_au);
}

namespace xatu {

class ExcitonTB;

// Settings of the photoluminescence spectrum, from the pl.* keys of the exciton file.
struct PLSettings {
    arma::rowvec direction = {0., 0., 1.};  // Detection axis, pointing from the layer to the detector
    double temperature = 4.0;               // K: Boltzmann populations of the excitons
    double broadening = 0.005;              // eV: half width of the Lorentzian lines
    double na = 0.0;                        // Numerical aperture of the collecting objective (vacuum)
    arma::vec window;                       // emin, emax (eV), number of points; empty: around the lowest exciton
};

// Radiative recombination of the Q = 0 excitons of a 2D crystal in vacuum and its photoluminescence.
// Polarization j of the analyzer: u1, u2, (u1 + i u2)/sqrt(2), (u1 - i u2)/sqrt(2).
struct PLResult {
    PLSettings settings;
    arma::cx_mat P;              // (nstates, 3) <0|v|X>, atomic units of velocity
    arma::vec gamma0;            // (nstates) radiative rate at Q = 0, 1/ps
    arma::vec population;        // (nstates) Boltzmann occupation relative to the lowest exciton
    arma::cx_mat polarizations;  // (4, 3) analyzer vectors
    arma::mat lines;             // (nstates, 4) emitted photons per time, solid angle and area, 1/(ps sr nm^2)
    arma::vec energies;          // (npoints) eV
    arma::mat spectrum;          // (npoints, 4) lines broadened, 1/(ps sr nm^2 eV)
};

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
        arma::cx_mat cachedSpinHole_;
        arma::cx_mat cachedSpinElectron_;
        std::vector<arma::cx_mat> spinHoleBlocks_;    // nk blocks of size npairs×npairs
        std::vector<arma::cx_mat> spinElectronBlocks_;
        bool spinMatricesInitialized_ = false;
        
        void initializeSpinMatrices();
        arma::mat velocity(int);
        arma::cx_vec velocitySingleParticle(int, int, int, std::string);
        arma::cx_mat excitonOscillatorStrength();
        PLResult photoluminescence(const PLSettings&);
        arma::cube layerCharacter(int nstates);
        double realSpaceWavefunction(const arma::cx_vec&, int, int,
                                     const arma::rowvec&, const arma::rowvec&);
        arma::vec realSpaceDensity(const arma::cx_vec&, int, const arma::mat&, const arma::rowvec&);

        // Output and plotting
        void writeRealspaceAmplitude(const arma::cx_vec&, int, const arma::rowvec&, FILE*, int ncells = 3);
        void writeAbsorptionSpectrum();
        void writePhotoluminescence(const PLResult&, FILE* spectrum, FILE* states) const;
        void writeLayerCharacter(int nstates, FILE*);
        
    private:
        arma::cx_vec addExponential(arma::cx_vec&, const arma::rowvec&);
        arma::cx_cube localOrbitalEigenvectors() const;
        arma::cx_cube positionMatrices() const;
};


}

#endif