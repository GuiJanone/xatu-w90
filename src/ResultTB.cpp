#ifndef RESULTTB_CPP
#define RESULTTB_CPP

#include <complex>
#include <map>
#include "xatu/ResultTB.hpp"
#include "xatu/ExcitonTB.hpp"

#pragma omp declare reduction(+: std::complex<double>: omp_out += omp_in) \
initializer(omp_priv = std::complex<double>(0,0))

namespace xatu {

/* -------------------- Observables -------------------- */

ResultTB::ResultTB(ExcitonTB* exciton_, arma::vec& eigval_, arma::cx_mat& eigvec_) : 
    Result<SystemTB>( (Exciton<SystemTB> *)exciton_, eigval_, eigvec_){};

/** 
* Initializes the spin matrices needed for the spinX computation. No reason to recompute at every call
*/    
void ResultTB::initializeSpinMatrices(){
    if(spinMatricesInitialized_) return;
    
    #pragma omp critical
    {
        if(!spinMatricesInitialized_){
            
            if(system->basisdim % 2 != 0){
                throw std::invalid_argument(
                    "initializeSpinMatrices: system basis must include spin.");
            }
            int nk      = system->kpoints.n_rows;
            int nvbands = exciton->valenceBands.n_elem;
            int ncbands = exciton->conductionBands.n_elem;
            int npairs  = nvbands * ncbands;
            
            arma::cx_vec spinEigvalues = {0.5, -0.5};
            arma::cx_vec spinVector    = arma::kron(
                arma::ones<arma::cx_vec>(system->basisdim / 2), spinEigvalues);
            
            arma::cx_mat vMatrix = arma::eye<arma::cx_mat>(nvbands, nvbands);
            arma::cx_mat cMatrix = arma::eye<arma::cx_mat>(ncbands, ncbands);
            
            spinHoleBlocks_.resize(nk);
            spinElectronBlocks_.resize(nk);
            
            for(int k = 0; k < nk; k++){
                arma::cx_mat spinHoleReduced(nvbands, nvbands,
                                             arma::fill::zeros);
                arma::cx_mat spinElectronReduced(ncbands, ncbands,
                                                 arma::fill::zeros);
                
                // Hole spin matrix elements in valence band subspace
                for(int i = 0; i < nvbands; i++){
                    int vi = exciton_->bandToIndex[exciton->valenceBands(i)];
                    arma::cx_vec psi_i  = exciton->eigvecKStack.slice(k).col(vi);
                    arma::cx_vec s_psi_i = psi_i % spinVector;  // S_z |psi_i>
                    for(int j = 0; j < nvbands; j++){
                        int vj = exciton_->bandToIndex[exciton->valenceBands(j)];
                        arma::cx_vec psi_j = exciton->eigvecKStack.slice(k).col(vj);
                        spinHoleReduced(i, j) = arma::cdot(psi_j, s_psi_i);
                    }
                }
                
                // Electron spin matrix elements in conduction band subspace
                for(int i = 0; i < ncbands; i++){
                    int ci = exciton_->bandToIndex[exciton->conductionBands(i)];
                    arma::cx_vec psi_i = exciton->eigvecKQStack.slice(k).col(ci);
                    for(int j = 0; j < ncbands; j++){
                        int cj = exciton_->bandToIndex[exciton->conductionBands(j)];
                        arma::cx_vec psi_j  = exciton->eigvecKQStack.slice(k).col(cj);
                        arma::cx_vec s_psi_j = psi_j % spinVector;  // S_z |psi_j>
                        spinElectronReduced(i, j) = arma::cdot(psi_i, s_psi_j);
                    }
                }
                
                // Expand to full pair space via Kronecker products
                // Hole:     acts on valence index → kron(c_identity, S_v)
                // Electron: acts on conduction index → kron(S_c, v_identity)
                spinHoleBlocks_[k]     = arma::kron(cMatrix, spinHoleReduced);
                spinElectronBlocks_[k] = arma::kron(spinElectronReduced, vMatrix);
            }
            
            spinMatricesInitialized_ = true;
        }
    } // end omp critical
}
    
/** 
 * Routine to compute the expected Sz spin value of the electron
 * and hole that form a given exciton->
 * @param coefs Coefficients of the exciton state. Note that the coefficients must be given
 * in the exact ordering used in the exciton basis. Otherwise, wrong results will be obtained.
 * @return Vector with the total spin of the exciton, the spin of the hole and that of the electron
 */
// arma::cx_vec ResultTB::spinX(const arma::cx_vec& coefs){
// 
//     if (system->basisdim % 2 != 0){
//         throw std::invalid_argument("Error: System basis must include spin.");
//     }
//     // Initialize Sz for both electron and hole to zero
//     arma::cx_double electronSpin = 0;
//     arma::cx_double holeSpin = 0;
//     double totalSpin = 0;
//     arma::uword dimX = exciton->basisStates.n_rows;
//     
//     // Extract only the resonant part if full BSE 
//     // not needed anymore
//     arma::cx_vec coefsRes = (!exciton->TDA && coefs.n_elem == 2*dimX) ? arma::cx_vec(coefs.head(dimX)) : coefs;
// 
//     arma::cx_vec spinEigvalues = {1./2, -1./2};
//     arma::cx_vec spinVector = arma::kron(arma::ones(system->basisdim/2), spinEigvalues);    
//     arma::cx_vec eigvec, spinEigvec;
// 
//     // Initialize hole spin and electron spin operators
//     int nvbands = exciton->valenceBands.n_elem;
//     int ncbands = exciton->conductionBands.n_elem;
//     int npairs = nvbands*ncbands;
// 
//     arma::cx_mat spinHole = arma::zeros<arma::cx_mat>(dimX, dimX);
//     arma::cx_mat spinElectron = arma::zeros<arma::cx_mat>(dimX, dimX);
// 
//     arma::cx_mat vMatrix = arma::eye<arma::cx_mat>(nvbands, nvbands);
//     arma::cx_mat cMatrix = arma::eye<arma::cx_mat>(ncbands, ncbands);
// 
//     // Initialize list of pairs of valence-conduction bands
//     arma::mat bandPairs = arma::zeros(npairs, 2);
//     int i = 0;
//     for(double v : exciton->valenceBands){
//         for(double c : exciton->conductionBands){
//             bandPairs.row(i) = arma::rowvec{v, c};
//             i++;
//         }
//     }
// 
//     for(unsigned int k = 0; k < system->kpoints.n_rows; k++){
//         arma::cx_mat spinHoleReduced = arma::zeros<arma::cx_mat>(nvbands, nvbands);
//         arma::cx_mat spinElectronReduced = arma::zeros<arma::cx_mat>(ncbands, ncbands);
//         for(int i = 0; i < nvbands; i++){
//             int vIndex = exciton_->bandToIndex[exciton->valenceBands(i)];
//             for(int j = 0; j < nvbands; j++){
//                 int vIndex2 = exciton_->bandToIndex[exciton->valenceBands(j)];
//                 eigvec = exciton->eigvecKStack.slice(k).col(vIndex);
//                 spinEigvec = eigvec % spinVector;
//                 eigvec = exciton->eigvecKStack.slice(k).col(vIndex2);
//                 spinHoleReduced(i,j) = arma::cdot(eigvec, spinEigvec);
//             }
//         }
//         for(int i = 0; i < ncbands; i++){
//             int cIndex = exciton_->bandToIndex[exciton->conductionBands(i)];
//             for(int j = 0; j < ncbands; j++){
//                 int cIndex2 = exciton_->bandToIndex[exciton->conductionBands(j)];
//                 eigvec = exciton->eigvecKQStack.slice(k).col(cIndex2);
//                 spinEigvec = eigvec % spinVector;
//                 eigvec = exciton->eigvecKQStack.slice(k).col(cIndex);
//                 spinElectronReduced(i,j) = arma::cdot(eigvec, spinEigvec);
//             }
//         }
//                 
//         spinHole.submat(k*npairs, k*npairs, (k+1)*npairs - 1, (k+1)*npairs - 1) = arma::kron(cMatrix, spinHoleReduced);
//         spinElectron.submat(k*npairs, k*npairs, (k+1)*npairs - 1, (k+1)*npairs - 1) = arma::kron(spinElectronReduced, vMatrix);
//     }
// 
//     // Perform tensor products with the remaining quantum numbers
//     holeSpin     = -arma::cdot(coefsRes, spinHole * coefsRes);
//     electronSpin =  arma::cdot(coefsRes, spinElectron * coefsRes);
//     // holeSpin = -arma::cdot(coefs, spinHole*coefs);
//     // electronSpin = arma::cdot(coefs, spinElectron*coefs);
//     totalSpin = real((holeSpin + electronSpin));
//     
//     arma::cx_vec results = {totalSpin, holeSpin, electronSpin};
//     return results;
// }

arma::cx_vec ResultTB::spinX(const arma::cx_vec& coefs){
    if(system->basisdim % 2 != 0)
        throw std::invalid_argument("Error: System basis must include spin.");
    
    initializeSpinMatrices();
    
    int npairs = exciton->valenceBands.n_elem * exciton->conductionBands.n_elem;
    int nk     = system->kpoints.n_rows;
    
    // Sanity check before entering parallel region
    if((int)coefs.n_elem != nk * npairs){
        throw std::invalid_argument(
            "spinX: coefs size " + std::to_string(coefs.n_elem) +
            " does not match nk*npairs=" + std::to_string(nk*npairs));
    }
    if((int)spinHoleBlocks_.size() != nk){
        throw std::invalid_argument(
            "spinX: spinHoleBlocks_ size " + std::to_string(spinHoleBlocks_.size()) +
            " does not match nk=" + std::to_string(nk));
        }
    arma::cx_double holeSpin = 0, electronSpin = 0;
        
    #pragma omp parallel for reduction(+:holeSpin, electronSpin)
    for(int k = 0; k < nk; k++){
        int start = k * npairs;
        // Each thread makes its own copy of ck — no shared state
        arma::cx_vec ck = coefs.subvec(start, start + npairs - 1);
        holeSpin     -= arma::cdot(ck, spinHoleBlocks_[k]     * ck);
        electronSpin += arma::cdot(ck, spinElectronBlocks_[k] * ck);
    }

    double totalSpin = real(holeSpin + electronSpin);
    return arma::cx_vec{totalSpin, holeSpin, electronSpin};
}


/**
 * Joint probability that the electron of an exciton is in layer Le and its hole in layer Lh.
 * @details Exact per k block of the exciton basis:
 *   P(Le, Lh) = sum_k A_k^dagger [E_Le(k) (x) H_Lh(k)] A_k,
 *   E_L(k)_ij = <c_i,k+Q| Pi_L |c_j,k+Q>,   H_L(k)_ij = <v_j,k| Pi_L |v_i,k>,
 * with Pi_L the 0/1 mask of the orbitals in layer L (ExcitonTB::orbitalLayers). The hole element
 * is transposed and has no sign, since it counts an occupation. It equals the sum over all cells
 * of |Psi(electron on an orbital of Le, hole on an orbital of Lh)|^2. With A_k stored as the
 * nc x nv matrix A(c, v), each term is the sum of the entries of conj(A) % (E_Le A V_Lh), where
 * V_L = H_L^T = <v_i|Pi_L|v_j>. The coefficients are those of the Lowdin-orthogonalized orbitals
 * held in the band stacks, so with an overlap the weights are Lowdin populations. Basis rows are
 * read from the basis BShamiltonian assembled HBS from.
 * @param nstates Number of states, from the lowest.
 * @return nlayers x nlayers x nstates cube; slice n holds P(Le, Lh) of state n.
 */
arma::cube ResultTB::layerCharacter(int nstates){

    const ExcitonTB* excitonTB = static_cast<const ExcitonTB*>(exciton);
    if (nstates < 1 || nstates > (int)eigvec.n_cols){
        throw std::invalid_argument("layerCharacter: nstates must be between 1 and the number of computed states.");
    }
    const arma::uvec orbitalLayer = excitonTB->orbitalLayers();
    const arma::uword nlayers = excitonTB->layerSplits().n_elem + 1;
    const arma::imat& basis = excitonTB->assembledBasis().is_empty() ? exciton->basisStates : excitonTB->assembledBasis();
    if (basis.n_rows != eigvec.n_rows){
        throw std::runtime_error("layerCharacter: the exciton coefficients do not match the assembled basis.");
    }

    const arma::uword nv = exciton->valenceBands.n_elem;
    const arma::uword nc = exciton->conductionBands.n_elem;
    const arma::uword nk = system->nk;
    const arma::uword npairs = nc*nv;

    // Stack column of each band, and its position in the coefficient block A_k(c, v)
    arma::uvec valenceColumns(nv), conductionColumns(nc);
    std::map<int, arma::uword> valencePosition, conductionPosition;
    for (arma::uword i = 0; i < nv; i++){
        valenceColumns(i) = exciton_->bandToIndex[exciton->valenceBands(i)];
        valencePosition[exciton->valenceBands(i)] = i;
    }
    for (arma::uword i = 0; i < nc; i++){
        conductionColumns(i) = exciton_->bandToIndex[exciton->conductionBands(i)];
        conductionPosition[exciton->conductionBands(i)] = i;
    }

    // Entry of the stacked blocks A_k(c, v), column-major, filled by each basis row {v, c, k}
    arma::uvec slot(basis.n_rows);
    for (arma::uword row = 0; row < basis.n_rows; row++){
        const arma::uword k = basis(row, 2);
        if (k >= nk){
            throw std::runtime_error("layerCharacter: basis k index out of range.");
        }
        slot(row) = conductionPosition.at(basis(row, 1)) + nc*valencePosition.at(basis(row, 0)) + npairs*k;
    }
    if (arma::uvec(arma::unique(slot)).n_elem != slot.n_elem){
        throw std::runtime_error("layerCharacter: an electron-hole pair appears twice in the basis.");
    }

    // Layer-projected band overlaps, shared by all states; slice L + nlayers*k
    arma::cx_cube E(nc, nc, nlayers*nk), V(nv, nv, nlayers*nk);
    for (arma::uword k = 0; k < nk; k++){
        const arma::cx_mat c = exciton->eigvecKQStack.slice(k).cols(conductionColumns);
        const arma::cx_mat v = exciton->eigvecKStack.slice(k).cols(valenceColumns);
        for (arma::uword layer = 0; layer < nlayers; layer++){
            const arma::uvec orbitals = arma::find(orbitalLayer == layer);
            E.slice(layer + nlayers*k) = c.rows(orbitals).t() * c.rows(orbitals);
            V.slice(layer + nlayers*k) = v.rows(orbitals).t() * v.rows(orbitals);
        }
    }

    arma::cube P(nlayers, nlayers, nstates, arma::fill::zeros);
    #pragma omp parallel for schedule(dynamic)
    for (int n = 0; n < nstates; n++){
        arma::cx_vec A(npairs*nk, arma::fill::zeros);
        A(slot) = eigvec.col(n);
        for (arma::uword k = 0; k < nk; k++){
            const arma::cx_mat Ak = arma::reshape(A.subvec(npairs*k, npairs*(k + 1) - 1), nc, nv);
            for (arma::uword Le = 0; Le < nlayers; Le++){
                const arma::cx_mat EA = E.slice(Le + nlayers*k) * Ak;
                for (arma::uword Lh = 0; Lh < nlayers; Lh++){
                    P(Le, Lh, n) += std::real(arma::accu(arma::conj(Ak) % (EA * V.slice(Lh + nlayers*k))));
                }
            }
        }
    }

    // The masks partition the orbitals and the bands are orthonormal, so sum P = |A|^2 = 1
    const double tolerance = 1E-9;
    for (int n = 0; n < nstates; n++){
        const double total = arma::accu(P.slice(n));
        if (std::abs(total - 1) > tolerance){
            throw std::runtime_error("layerCharacter: the layer weights of state " + std::to_string(n + 1) +
                                     " sum to " + std::to_string(total) + " instead of 1.");
        }
    }

    return P;
}

/**
 * Method to compute the velocity of an exciton eigenstate.
 * @details Computes the expectation value of the velocity operator, 
 * using the eigenvector of the exciton state, assuming an underlying tight-binding basis.
 * @param stateindex Index of exciton eigenstate.
 * @return Outputs a matrix where the first column is the center-of-mass velocity of the exciton,
 * and the second is the relative velocity of the exciton->
 */
arma::mat ResultTB::velocity(int index){
    
    int dimX = exciton->basisStates.n_rows; // N
    // int eigvecDim = (!exciton->TDA) ? 2*dimX : dimX;
    // Extract resonant block of the eigenvector for this state
    arma::cx_vec stateCoefs = eigvec.col(index).head(dimX); // always take first N components
    
    arma::cx_mat velocity = arma::zeros<arma::cx_mat>(3, 2);

    arma::cx_vec total_e_velocity = arma::zeros<arma::cx_vec>(3);
    arma::cx_vec total_h_velocity = arma::zeros<arma::cx_vec>(3);

    #pragma omp parallel for collapse(3)
    for (arma::uword n = 0; n < system->nk; n++){
    for (arma::uword j = 0; j < exciton->conductionBands.n_elem; j++){
    for (arma::uword i = 0; i < exciton->valenceBands.n_elem; i++){

        arma::cx_vec local_e_velocity = arma::zeros<arma::cx_vec>(3);
        arma::cx_vec local_h_velocity = arma::zeros<arma::cx_vec>(3);

        int v = exciton->valenceBands(i);
        int c = exciton->conductionBands(j);
        int eigvecIndex = n*exciton->valenceBands.n_elem * exciton->conductionBands.n_elem + j*exciton->valenceBands.n_elem + i;

        std::complex<double> coef = stateCoefs(eigvecIndex);

        for (arma::uword jp = 0; jp < exciton->conductionBands.n_elem; jp++){
            int cp = exciton->conductionBands(jp);
            arma::cx_vec velocitySP = velocitySingleParticle(cp, c, n, "conduction");

            int eigvecIndexP = n*exciton->valenceBands.n_elem * exciton->conductionBands.n_elem + jp*exciton->valenceBands.n_elem + i;
            local_e_velocity += velocitySP * coef * std::conj(stateCoefs(eigvecIndexP));
        }

        for (arma::uword ip = 0; ip < exciton->valenceBands.n_elem; ip++){
            int vp = exciton->valenceBands(ip);
            arma::cx_vec velocitySP = velocitySingleParticle(v, vp, n, "valence");

            int eigvecIndexP = n*exciton->valenceBands.n_elem * exciton->conductionBands.n_elem + j*exciton->valenceBands.n_elem + ip;
            local_h_velocity += velocitySP * coef * std::conj(stateCoefs(eigvecIndexP));
        }

        #pragma omp critical
        {
            total_e_velocity += local_e_velocity;
            total_h_velocity += local_h_velocity;
        }
    }}}

    arma::cout << "Total e velocity: " << total_e_velocity << arma::endl;
    arma::cout << "Total h velocity: " << total_h_velocity << arma::endl;

    velocity.col(0) = total_e_velocity + total_h_velocity;
    velocity.col(1) = total_e_velocity - total_h_velocity;

    return arma::real(velocity);
}

/*
 * Method to compute the velocity of a single particle.
 * @details Computes the matrix elements of the velocity operator in the
 * single particle basis.
 * @param fIndex First index.
 * @param sIndex Second index.
 * @param kIndex Index of the kpoint.
 * @param bandType Type of band, either 'valence' or 'conduction'.
 */
arma::cx_vec ResultTB::velocitySingleParticle(int fIndex, int sIndex, int kIndex, std::string bandType){

    if (bandType != "valence" && bandType != "conduction"){
        throw std::invalid_argument("bandType must be either 'valence' or 'conduction'");
    }

    arma::cx_cube hkDerivative = arma::zeros<arma::cx_cube>(system->basisdim, system->basisdim, 3);
    arma::cx_cube iHt = arma::zeros<arma::cx_cube>(system->basisdim, system->basisdim, 3);

    arma::rowvec k = system->kpoints.row(kIndex);
    std::complex<double> imag(0, 1);

    arma::rowvec Q = arma::zeros<arma::rowvec>(3);
    if (bandType == "conduction"){
        Q = exciton->Q;
    }

    // First compute Hk derivative
    for (int j = 0; j < 3; j++){
        for (int i = 0; i < system->ncells; i++){
            arma::rowvec cell = system->unitCellList.row(i);
            hkDerivative.slice(j) += system->hamiltonianMatrices.slice(i) * 
                                     std::exp(imag*arma::dot(k + Q, cell)) * cell(j) * imag;
	    };
    }

    // Next compute iH(t-t') matrix
    arma::cx_cube motifDifference = arma::zeros<arma::cx_cube>(system->basisdim, system->basisdim, 3);
    arma::cx_mat extendedMotif = arma::zeros<arma::cx_mat>(system->basisdim, 3);
    int currentIndex = 0;
    for (int i = 0; i < system->natoms; i++){
        int norbitals = system->orbitals(system->motif.row(i)(3));
        extendedMotif.rows(currentIndex, currentIndex + norbitals - 1) = arma::kron(system->motif.row(i).subvec(0, 2),
                                                                         arma::ones<arma::cx_vec>(norbitals));
        currentIndex += norbitals;
    }

    arma::cx_mat blochHamiltonian = system->hamiltonian(k + Q);
    for (int j = 0; j < 3; j++){
        motifDifference.slice(j) = arma::kron(extendedMotif.col(j), arma::ones<arma::cx_rowvec>(system->basisdim)) -
                                   arma::kron(extendedMotif.col(j).t(), arma::ones<arma::cx_vec>(system->basisdim));
        iHt.slice(j) = imag * blochHamiltonian % motifDifference.slice(j).t();
    }

    // Finally compute velocity matrix elements
    arma::cx_vec velocityMatrixElement = arma::zeros<arma::cx_vec>(3);
    arma::cx_vec fState, sState;
    int n = exciton_->bandToIndex[fIndex];
    int m = exciton_->bandToIndex[sIndex];

    if (bandType == "valence"){
        fState = exciton->eigvecKStack.slice(kIndex).col(n);
        sState = exciton->eigvecKStack.slice(kIndex).col(m);
    }
    else{
        fState = exciton->eigvecKQStack.slice(kIndex).col(n);
        sState = exciton->eigvecKQStack.slice(kIndex).col(m);
    }
    for (int j = 0; j < 3; j++){
        velocityMatrixElement(j) = arma::cdot(fState, (hkDerivative.slice(j) + iHt.slice(j)) * sState);
    }

    return velocityMatrixElement;
}

/**
 * Method to compute the oscillator strength of the exciton->
 * @details Computes the oscillator strength of the exciton, which is a measure of the brightness
 * of the exciton, and it is used to obtain the optical conducitivity.
 * @return Matrix with all the oscillator strenghts in all three directions for all excitons.
 */
arma::cx_mat ResultTB::excitonOscillatorStrength(){

    int nR = system->unitCellList.n_rows;
    int norb = system->basisdim;
    int norb_ex = exciton->excitonbasisdim;
    // Full BSE: each eigenvector column holds (X, Y), and with negative-energy partners in the spectrum
    // the excitations are its upper half (resonantOffset)
    const int offset = resonantOffset();
    int ldfk = m_eigvec.n_rows;
    int nstates_ex = m_eigval.n_elem - offset;
    arma::cx_mat eigvec_pos = m_eigvec.cols(offset, offset + nstates_ex - 1);
    int filling = system->filling;
    int nv = exciton->valenceBands.n_elem;
    int nc = exciton->conductionBands.n_elem;
    

    arma::mat Rvec = system->unitCellList;
    // Extend bravais lattice to 3x3 matrix
    arma::mat R = arma::zeros(3, 3);
    for (arma::uword i = 0; i < system->bravaisLattice.n_rows; i++){
        R.row(i) = system->bravaisLattice.row(i);
    }

    arma::cx_cube positions = positionMatrices();

    arma::cx_cube hhop = system->hamiltonianMatrices;
    arma::cube shop(arma::size(hhop));
    if (system->overlapMatrices.empty()){
        for (arma::uword i = 0; i < hhop.n_slices; i++){
            shop.slice(i) = arma::eye(size(hhop.slice(i)));
        }
    }
    else{
        shop = arma::real(system->overlapMatrices);
    }
    int nk = system->nk;
    arma::vec rkx = system->kpoints.col(0);
    arma::vec rky = system->kpoints.col(1);
    arma::vec rkz = system->kpoints.col(2);

    // The velocities are built from the eigenvalues of H itself, so the scissor of the conduction
    // bands is removed; the Fortran then rescales the interband ones to the scissored energies
    arma::mat eigval_qp = exciton->eigvalKStack;
    arma::mat eigval_sp = eigval_qp;
    eigval_sp.tail_rows(nc) -= exciton->scissor;
    arma::cx_cube eigvec_sp = localOrbitalEigenvectors();
    // The Fortran converts the exciton energies to Hartree in place, so it gets a copy
    arma::vec eigval_ex = m_eigval.subvec(offset, m_eigval.n_elem - 1);

    arma::cx_cube vme_ex = arma::zeros<arma::cx_cube>(3, nstates_ex, 2);

    std::complex<double>* vme = new std::complex<double>[3*nk*(nv + nc)*(nv + nc)];
    int convert_to_au = 1;

    exciton_oscillator_strength_(&nR, &norb, &nstates_ex, &nv, &nc, &filling,
             Rvec.memptr(), R.memptr(), positions.memptr(), hhop.memptr(), shop.memptr(), &nk, rkx.memptr(),
             rky.memptr(), rkz.memptr(), eigvec_pos.memptr(), &ldfk, eigval_ex.memptr(), eigval_sp.memptr(), eigvec_sp.memptr(),
             eigval_qp.memptr(), vme, vme_ex.memptr(), &convert_to_au);

    delete[] vme;
    return vme_ex.slice(0);
}

/**
 * Method to compute the radiative recombination of the excitons and the photoluminescence spectrum.
 * @details Q = 0 excitons of a 2D crystal in vacuum (documentation: methods/photoluminescence): the exciton
 * matrix element P = <0|v|X> of the velocity, which couples to light also with non-local Hamiltonians,
 * gives the rate Gamma_0 = e^2 (|Px|^2 + |Py|^2)/(eps0 c N_k A_uc E) and the photons emitted per
 * time, solid angle and area along q with polarization e, n E |e*.P|^2 e^2/(8 pi^2 eps0 hbar^2 c^3 N_k A_uc).
 * Each exciton has the Boltzmann occupation n relative to the lowest one. The detection axis and its
 * analyzer define the polarizations; with a numerical aperture, the rays of the collection cone are averaged,
 * each split into its s and p fields, which the objective maps onto the azimuthal and radial directions of
 * its pupil. P is used as computed: in a spinless model the bright singlet carries an extra factor 2.
 * @param settings Detection geometry, temperature, broadening and energy window.
 * @return Rates, line intensities and spectra.
 */
PLResult ResultTB::photoluminescence(const PLSettings& settings){

    const double alpha = 1/137.035999084, hartree = 27.211386245988, bohr = 0.529177210903;  // eV, Angstrom
    const double perPs = 1/2.4188843265857e-5;        // atomic unit of rate in 1/ps
    const double perNm2 = 100/(bohr*bohr);            // 1/bohr^2 in 1/nm^2
    const double kB = 8.617333262e-5;                 // eV/K
    const std::complex<double> imag(0, 1);

    PLResult pl;
    pl.settings = settings;
    pl.P = excitonOscillatorStrength().st();
    const arma::vec E = m_eigval;
    const arma::vec Eh = E/hartree;
    const double area = exciton->totalCells*system->unitCellArea/(bohr*bohr);  // N_k A_uc, bohr^2

    pl.gamma0 = 4*PI*alpha*(arma::square(arma::abs(pl.P.col(0))) + arma::square(arma::abs(pl.P.col(1))))/(area*Eh)*perPs;
    pl.population = arma::exp(-(E - E.min())/(kB*settings.temperature));

    // Analyzer: u1 in plane (along x at normal detection), u2 completing the transverse basis
    const arma::rowvec d = arma::normalise(settings.direction), z = {0., 0., 1.};
    const arma::rowvec u1 = arma::norm(arma::cross(z, d)) < 1E-8 ? arma::rowvec{1., 0., 0.} : arma::normalise(arma::cross(z, d));
    const arma::rowvec u2 = arma::cross(d, u1);
    pl.polarizations = arma::cx_mat(4, 3);
    pl.polarizations.row(0) = arma::conv_to<arma::cx_rowvec>::from(u1);
    pl.polarizations.row(1) = arma::conv_to<arma::cx_rowvec>::from(u2);
    pl.polarizations.row(2) = (pl.polarizations.row(0) + imag*pl.polarizations.row(1))/std::sqrt(2.);
    pl.polarizations.row(3) = (pl.polarizations.row(0) - imag*pl.polarizations.row(1))/std::sqrt(2.);

    // Collection cone: rings of equal solid angle around d, uniform in azimuth
    const int nrings = settings.na > 0 ? 32 : 1, nazimuths = settings.na > 0 ? 32 : 1;
    const double cosmax = std::sqrt(1 - settings.na*settings.na);
    arma::mat weight(E.n_elem, 4, arma::fill::zeros);
    for (int ir = 0; ir < nrings; ir++){
        const double c = settings.na > 0 ? 1 - (ir + 0.5)*(1 - cosmax)/nrings : 1, sn = std::sqrt(1 - c*c);
        for (int ia = 0; ia < nazimuths; ia++){
            const double phi = 2*PI*ia/nazimuths;
            const arma::rowvec radial = std::cos(phi)*u1 + std::sin(phi)*u2;
            const arma::rowvec q = c*d + sn*radial;
            const arma::rowvec es = std::cos(phi)*u2 - std::sin(phi)*u1;  // s: normal to the plane of d and q
            const arma::rowvec ep = arma::cross(es, q);                    // p: in that plane, transverse to q
            const arma::cx_vec fieldS = pl.P*es.t(), fieldP = pl.P*ep.t();
            for (int j = 0; j < 4; j++){
                const arma::cx_rowvec u = pl.polarizations.row(j);
                const std::complex<double> us = arma::cdot(u, arma::conv_to<arma::cx_rowvec>::from(es));
                const std::complex<double> ur = arma::cdot(u, arma::conv_to<arma::cx_rowvec>::from(radial));
                weight.col(j) += arma::square(arma::abs(us*fieldS + ur*fieldP));
            }
        }
    }
    weight /= nrings*nazimuths;

    pl.lines = weight.each_col() % (pl.population % Eh);
    pl.lines *= std::pow(alpha, 3)/(2*PI*area)*perPs*perNm2;

    const arma::vec window = settings.window.is_empty() ? arma::vec{E.min() - 0.1, E.min() + 0.4, 2001} : settings.window;
    pl.energies = arma::linspace(window(0), window(1), (arma::uword)window(2));
    const double eta = settings.broadening;
    arma::mat lorentzian(pl.energies.n_elem, E.n_elem);
    for (arma::uword s = 0; s < E.n_elem; s++){
        lorentzian.col(s) = (eta/PI)/(arma::square(pl.energies - E(s)) + eta*eta);
    }
    pl.spectrum = lorentzian*pl.lines;

    return pl;
}

/**
 * Method to compute the real-space amplitude of an exciton state (not necessarily an eigenstate).
 * @details Used by writeRealSpaceAmplitude to write the probability density over several unit cells.
 * @param BSEcoefs State whose real-space amplitude we want to obtain.
 * @param electronIndex Index of the atom where we put the electron.
 * @param holeIndex Index of atom where we put the hole.
 * @param eCell Unit cell of the electron.
 * @param hCell Unit cell of the hole.
 * @return Real-space amplitude evaluated at those electron and hole positions.
 */
double ResultTB::realSpaceWavefunction(const arma::cx_vec& BSEcoefs, int electronIndex, int holeIndex,
                             const arma::rowvec& eCell, const arma::rowvec& hCell){

    std::complex<double> imag(0, 1);
    double totalAmplitude = 0;
    arma::uword dimX = exciton->basisStates.n_rows;
    // Project to resonant block if full BSE eigenvector is passed
    arma::cx_vec eigvec = (!exciton->TDA && BSEcoefs.n_elem == 2*dimX) ? arma::cx_vec(BSEcoefs.head(dimX)) : arma::cx_vec(BSEcoefs);
    int eOrbitals = system->orbitals(system->motif.row(electronIndex)(3));
    int hOrbitals = system->orbitals(system->motif.row(holeIndex)(3));

    

    // Compute index corresponding to electron and hole
    int eIndex = 0;
    int hIndex = 0;
    for(int i = 0; i < electronIndex; i++){
        eIndex += system->orbitals(system->motif.row(i)(3));
    }
    for(int i = 0; i < holeIndex; i++){
        hIndex += system->orbitals(system->motif.row(i)(3));
    }
    eigvec = addExponential(eigvec, eCell - hCell);

    for(int alpha = 0; alpha < eOrbitals; alpha++){
        for(int beta = 0; beta < hOrbitals; beta++){

        arma::cx_cube c = exciton->eigvecKQStack.tube(eIndex + alpha, exciton->valenceBands.n_elem, 
                                eIndex + alpha, exciton->valenceBands.n_elem + exciton->conductionBands.n_elem - 1);
        arma::cx_rowvec cFlat = arma::reshape(c, 1, c.n_elem, 1);
        arma::cx_rowvec cExtended = arma::kron(cFlat, arma::ones<arma::cx_rowvec>(exciton->valenceBands.n_elem));

        arma::cx_cube v = exciton->eigvecKStack.tube(hIndex + beta, 0, 
                                hIndex + beta, exciton->valenceBands.n_elem - 1);

        arma::cx_rowvec vFlat = arma::reshape(v, 1, v.n_elem, 1);
        arma::cx_rowvec vExtended = arma::zeros<arma::cx_rowvec>(vFlat.n_elem*exciton->conductionBands.n_elem);
        int blockSize = exciton->conductionBands.n_elem * exciton->valenceBands.n_elem;
        for(unsigned int i = 0; i < system->nk; i++){
            vExtended.subvec(i*blockSize, (i + 1)*blockSize - 1) = arma::kron(arma::ones<arma::cx_rowvec>(exciton->conductionBands.n_elem), 
                                                        vFlat.subvec(i*exciton->valenceBands.n_elem, (i + 1)*exciton->valenceBands.n_elem - 1));
        }
        
        arma::cx_rowvec coefs = cExtended % arma::conj(vExtended);

        totalAmplitude += std::norm(arma::dot(coefs, eigvec));    
        }
    }

    return totalAmplitude;
};

/**
 * Method to compute the real-space amplitude of an exciton state on every atom of a list of unit cells at once.
 * @details Same quantity as realSpaceWavefunction, for all electron positions: with
 * F_{alpha beta}(k) = sum_{c,v} A_{kcv} C_alpha(c,k) conj(V_beta(v,k)) (alpha: electron orbital, beta: orbital of the
 * hole atom), the amplitude on atom e of cell R is sum_{alpha in e, beta} |sum_k F_{alpha beta}(k) exp(ik.(R - Rh))|^2.
 * F is built once per state and the sum over k is one matrix product with the phases, instead of rebuilding the
 * band coefficients for every cell, atom and orbital pair (MoS2 36x36, 20 states: ~240 s -> < 1 s).
 * @param BSEcoefs State whose real-space amplitude we want to obtain.
 * @param holeIndex Index of atom where we put the hole.
 * @param cells Unit cells of the electron, one per row.
 * @param hCell Unit cell of the hole.
 * @return Amplitudes, index atom + cell*natoms.
 */
arma::vec ResultTB::realSpaceDensity(const arma::cx_vec& BSEcoefs, int holeIndex,
                                     const arma::mat& cells, const arma::rowvec& hCell){

    arma::uword dimX = exciton->basisStates.n_rows;
    // Project to resonant block if full BSE eigenvector is passed
    arma::cx_vec eigvec = (!exciton->TDA && BSEcoefs.n_elem == 2*dimX) ? arma::cx_vec(BSEcoefs.head(dimX)) : arma::cx_vec(BSEcoefs);
    const arma::uword nv = exciton->valenceBands.n_elem, nc = exciton->conductionBands.n_elem;
    const arma::uword nk = system->nk, norb = system->basisdim, natoms = system->motif.n_rows;
    if (eigvec.n_elem != nk*nv*nc){
        throw std::runtime_error(
            "realSpaceDensity: coefs length " + std::to_string(eigvec.n_elem) +
            " does not match nk*nv*nc = " + std::to_string(nk*nv*nc) +
            ". Pass only the resonant block when tammdancoff is off.");
    }
    int hIndex = 0;
    for(int i = 0; i < holeIndex; i++){
        hIndex += system->orbitals(system->motif.row(i)(3));
    }
    const arma::uword hOrbitals = system->orbitals(system->motif.row(holeIndex)(3));

    // F(alpha + norb*beta, k); the coefficients of k are ordered (c, v) with v fastest
    arma::cx_mat F(norb*hOrbitals, nk);
    #pragma omp parallel for
    for(arma::uword k = 0; k < nk; k++){
        const arma::cx_mat Ak(eigvec.memptr() + k*nc*nv, nv, nc);
        const arma::cx_mat C = exciton->eigvecKQStack.slice(k).cols(nv, nv + nc - 1);
        const arma::cx_mat V = exciton->eigvecKStack.slice(k).submat(hIndex, 0, hIndex + hOrbitals - 1, nv - 1);
        F.col(k) = arma::vectorise(C * Ak.st() * V.t());
    }

    // Sum over k with exp(ik.(R - Rh)), in chunks of cells to bound the size of the phase matrix
    arma::vec amplitudes(cells.n_rows*natoms, arma::fill::zeros);
    const std::complex<double> imag(0, 1);
    const arma::uword chunk = 256;
    for(arma::uword c0 = 0; c0 < cells.n_rows; c0 += chunk){
        const arma::uword c1 = std::min<arma::uword>(cells.n_rows, c0 + chunk) - 1;
        arma::mat R = cells.rows(c0, c1);
        R.each_row() -= hCell;
        const arma::mat G2 = arma::square(arma::abs(F * arma::exp(imag*(system->kpoints * R.t()))));
        for(arma::uword c = c0; c <= c1; c++){
            arma::uword eIndex = 0;
            for(arma::uword atom = 0; atom < natoms; atom++){
                const arma::uword eOrbitals = system->orbitals(system->motif.row(atom)(3));
                double sum = 0;
                for(arma::uword beta = 0; beta < hOrbitals; beta++){
                    for(arma::uword alpha = eIndex; alpha < eIndex + eOrbitals; alpha++){
                        sum += G2(alpha + norb*beta, c - c0);
                    }
                }
                amplitudes(atom + c*natoms) = sum;
                eIndex += eOrbitals;
            }
        }
    }
    return amplitudes;
}

/* -------------------- Output -------------------- */

/**
 * Writes the probability density of finding the electron at a given position, having
 * fixed the position of the hole.
 * @param statecoefs State whose probability density we want to determine.
 * @param holeIndex Index of atom of the motif where we fix the hole.
 * @param holeCell Unit cell where we fix the hole.
 * @param textfile File to write the amplitudes.
 * @param ncells Number of unit cells where we compute the amplitudes.
 * @return void
 */
void ResultTB::writeRealspaceAmplitude(const arma::cx_vec& statecoefs, int holeIndex,
                                     const arma::rowvec& holeCell, FILE* textfile, int ncells){

    arma::rowvec holePosition = system->motif.row(holeIndex).subvec(0, 2) + holeCell;
    fprintf(textfile, "%11.8lf\t%11.8lf\t%11.8lf\n", holePosition(0), holePosition(1), holePosition(2));

    double radius = arma::norm(system->bravaisLattice.row(0)) * ncells;
    arma::mat cellCombinations = system->truncateSupercell(exciton->ncell, radius);
    // Compute probabilities
    arma::vec coefs = realSpaceDensity(statecoefs, holeIndex, cellCombinations, holeCell);

    // Write probabilities to file
    for(unsigned int cellIndex = 0; cellIndex < cellCombinations.n_rows; cellIndex++){
        arma::rowvec cell = cellCombinations.row(cellIndex);
        for(unsigned int atomIndex = 0; atomIndex < system->motif.n_rows; atomIndex++){
            int idx = atomIndex + cellIndex*system->motif.n_rows;
            arma::rowvec position = system->motif.row(atomIndex).subvec(0, 2) + cell;
            fprintf(textfile, "%11.8lf\t%11.8lf\t%11.8lf\t%14.11lf\n",
                            position(0), position(1), position(2), coefs(idx));
        }
    }
    fprintf(textfile, "#\n");                              
}

/**
 * Method to compute and write the absorption spectra to a file.
 * @details This method computes both the single particle absorption, and the absorption
 * from the exciton spectrum. All the required parameters must be specified in a separate text file
 * named kubo_w.in
 * @return void 
 */
void ResultTB::writeAbsorptionSpectrum(){

    int nR = system->unitCellList.n_rows;
    int norb = system->basisdim;
    int norb_ex = exciton->excitonbasisdim;
    // Full BSE: each eigenvector column holds (X, Y), and with negative-energy partners in the spectrum
    // the excitations are its upper half (resonantOffset)
    const int offset = resonantOffset();
    int ldfk = m_eigvec.n_rows;
    int nstates_ex = m_eigval.n_elem - offset;
    arma::cx_mat eigvec_pos = m_eigvec.cols(offset, offset + nstates_ex - 1);
    int filling = system->filling;
    int nv = exciton->valenceBands.n_elem;
    int nc = exciton->conductionBands.n_elem;

    arma::mat Rvec = system->unitCellList;
    // Extend bravais lattice to 3x3 matrix
    arma::mat R = arma::zeros(3, 3);
    for (arma::uword i = 0; i < system->bravaisLattice.n_rows; i++){
        R.row(i) = system->bravaisLattice.row(i);
    }

    arma::cx_cube positions = positionMatrices();

    arma::cx_cube hhop = system->hamiltonianMatrices;
    arma::cube shop(arma::size(hhop));
    if (system->overlapMatrices.empty()){
        for (int i = 0; i < hhop.n_slices; i++){
            shop.slice(i) = arma::eye(size(hhop.slice(i)));
        }
    }
    else{
        shop = arma::real(system->overlapMatrices);
    }
    int nk = system->nk;
    arma::vec rkx = system->kpoints.col(0);
    arma::vec rky = system->kpoints.col(1);
    arma::vec rkz = system->kpoints.col(2);

    // The velocities are built from the eigenvalues of H itself, so the scissor of the conduction
    // bands is removed; the Fortran then rescales the interband ones to the scissored energies
    arma::mat eigval_qp = exciton->eigvalKStack;
    arma::mat eigval_sp = eigval_qp;
    eigval_sp.tail_rows(nc) -= exciton->scissor;
    arma::cx_cube eigvec_sp = localOrbitalEigenvectors();
    // The Fortran converts the exciton energies to Hartree in place, so it gets a copy
    arma::vec eigval_ex = m_eigval.subvec(offset, m_eigval.n_elem - 1);

    // BZ sums are weighted by the full mesh: a submesh keeps its spacing but covers part of the BZ
    int nkmesh = exciton->totalCells;

    if (nstates_ex < norb_ex){
        std::printf("Absorption from the lowest %d of %d BSE states: the excitonic spectrum is only valid below %.4f eV.\n",
                    nstates_ex, norb_ex, m_eigval.max());
    }

    skubo_w_(&nR, &norb, &nstates_ex, &nv, &nc, &filling,
             Rvec.memptr(), R.memptr(), positions.memptr(), hhop.memptr(), shop.memptr(), &nk, rkx.memptr(),
             rky.memptr(), rkz.memptr(), eigvec_pos.memptr(), &ldfk, eigval_ex.memptr(), eigval_sp.memptr(), eigvec_sp.memptr(),
             eigval_qp.memptr(), &nkmesh);
}

/**
 * Writes the photoluminescence spectrum and the radiative properties of each exciton.
 * @param pl Result of photoluminescence.
 * @param spectrum File for the spectrum: energy and the intensity for the four analyzer polarizations.
 * @param states File for the states: energy, population, P, Gamma_0, tau_0 and line intensities.
 * @return void
 */
void ResultTB::writePhotoluminescence(const PLResult& pl, FILE* spectrum, FILE* states) const {

    const PLSettings& st = pl.settings;
    auto vector = [](const arma::cx_rowvec& u){
        std::string out;
        for (const auto& x : u){
            char buffer[48];
            std::snprintf(buffer, sizeof(buffer), std::imag(x) == 0 ? " %.4f" : " %.4f%+.4fi", std::real(x), std::imag(x));
            out += buffer;
        }
        return out;
    };
    auto header = [&](FILE* f){
        std::fprintf(f, "# Q = 0 excitons, 2D crystal in vacuum; Boltzmann populations relative to the lowest exciton\n");
        std::fprintf(f, "# detection axis %.4f %.4f %.4f, NA %.3f, T %.2f K, Lorentzian half width %.4f eV\n",
                     st.direction(0), st.direction(1), st.direction(2), st.na, st.temperature, st.broadening);
        for (int j = 0; j < 4; j++){
            std::fprintf(f, "# polarization %d:%s\n", j + 1, vector(pl.polarizations.row(j)).c_str());
        }
    };

    header(spectrum);
    std::fprintf(spectrum, "# energy (eV), intensity for polarizations 1-4 (photons / (ps sr nm^2 eV))\n");
    for (arma::uword i = 0; i < pl.energies.n_elem; i++){
        std::fprintf(spectrum, "%.6f %.6e %.6e %.6e %.6e\n", pl.energies(i),
                     pl.spectrum(i, 0), pl.spectrum(i, 1), pl.spectrum(i, 2), pl.spectrum(i, 3));
    }

    header(states);
    std::fprintf(states, "# P = <0|v|X> in atomic units, as computed (a spinless model has an extra factor 2 in |P|^2 for singlets)\n");
    std::fprintf(states, "# state, energy (eV), population, Re Px, Im Px, Re Py, Im Py, Re Pz, Im Pz, Gamma_0 (1/ps), tau_0 (ps), "
                         "line intensity for polarizations 1-4 (photons / (ps sr nm^2))\n");
    for (arma::uword s = 0; s < pl.P.n_rows; s++){
        std::fprintf(states, "%d %.6f %.6e", (int)s + 1, eigval(s), pl.population(s));
        for (int j = 0; j < 3; j++){
            std::fprintf(states, " %.6e %.6e", std::real(pl.P(s, j)), std::imag(pl.P(s, j)));
        }
        std::fprintf(states, " %.6e %.6e", pl.gamma0(s), 1/pl.gamma0(s));
        for (int j = 0; j < 4; j++){
            std::fprintf(states, " %.6e", pl.lines(s, j));
        }
        std::fprintf(states, "\n");
    }
}

/**
 * Writes the joint layer probability P(Le, Lh) of the electron and the hole of each state.
 * @details One block per state: its 1-based index and energy, then P with rows Le (electron)
 * and columns Lh (hole). Layers are numbered from the lowest z up. See layerCharacter.
 * @param nstates Number of states, from the lowest.
 * @param textfile File to write to.
 * @return void
 */
void ResultTB::writeLayerCharacter(int nstates, FILE* textfile){

    const arma::cube P = layerCharacter(nstates);
    const ExcitonTB* excitonTB = static_cast<const ExcitonTB*>(exciton);

    fprintf(textfile, "# xatu_layer_character_v1\n");
    fprintf(textfile, "# P(Le, Lh): probability of the electron in layer Le and the hole in layer Lh\n");
    fprintf(textfile, "# rows Le, columns Lh; layers from the lowest z up, split after the listed planes; Lowdin populations if overlaps exist\n");
    fprintf(textfile, "layers %d\n", (int)P.n_rows);
    fprintf(textfile, "split");
    for (arma::uword plane : excitonTB->layerSplits()){
        fprintf(textfile, " %d", (int)plane);
    }
    fprintf(textfile, "\nstates %d\n", nstates);
    for (int n = 0; n < nstates; n++){
        fprintf(textfile, "state %d %.10f\n", n + 1, eigval(n));
        for (arma::uword Le = 0; Le < P.n_rows; Le++){
            for (arma::uword Lh = 0; Lh < P.n_cols; Lh++){
                fprintf(textfile, " %.12f", P(Le, Lh, n));
            }
            fprintf(textfile, "\n");
        }
    }
}

/**
 * Method to add exponentials to some vector of coefficients.
 * @details Used in realSpaceWavefunction to compute the real-space exciton amplitudes.
 * Basically multiplies each coefficient by an exponential with phase ikR.
 * @param coefs Vector of electron-hole pair coefficients.
 * @param cell Unit cell used in the exponential.
 * @return Coefficients with the added exponential.
 */
/**
 * Method to obtain the single-particle eigenvectors in the local orbital basis.
 * @details The Fortran optics routines build their kernels from the non-orthogonal hoppings,
 * overlaps and motif, and Eq.(43) of the Xatu paper contracts them with the coefficients on those
 * same orbitals. eigvecKStack instead holds the eigenvectors of the Lowdin-transformed
 * Hamiltonian, so it is mapped back here with S(k)^-1/2. Without an overlap both bases coincide
 * and the stack is returned unchanged. eigvecKStack itself is never modified: the BSE uses the
 * orthogonalized coefficients deliberately.
 * @return Eigenvector stack in the local orbital basis.
*/
arma::cx_cube ResultTB::localOrbitalEigenvectors() const {

    arma::cx_cube eigvec = exciton->eigvecKStack;
    if (system->overlapMatrices.empty()){
        return eigvec;
    }

    for (arma::uword i = 0; i < eigvec.n_slices; i++){
        eigvec.slice(i) = system->lowdinMatrix(system->kpoints.row(i)) * eigvec.slice(i);
    }

    return eigvec;
}

/**
 * Method to obtain the position matrices <alpha 0| r |alpha' R> in the layout of the Fortran optics routines.
 * @details Cube (nR, norb*norb, 3) with the pair (alpha, alpha') flattened as alpha*norb + alpha'. They are
 * read from the Wannier90 tb.dat when present, kept complex since spinor orbitals have complex elements.
 * Otherwise only the orbital centres are known: the diagonal of R = 0 holds the motif positions.
 * @return Position matrices.
*/
arma::cx_cube ResultTB::positionMatrices() const {

    const int nR = system->unitCellList.n_rows;
    const int norb = system->basisdim;
    arma::cx_cube positions(nR, norb*norb, 3, arma::fill::zeros);

    if (!system->Rhop.empty()){
        for (int iR = 0; iR < nR; iR++){
            for (int j = 0; j < 3; j++){
                const arma::cx_mat& r = system->Rhop(iR).slice(j);
                for (int a = 0; a < norb; a++){
                    for (int b = 0; b < norb; b++){
                        positions(iR, a*norb + b, j) = r(a, b);
                    }
                }
            }
        }
        return positions;
    }

    int it = 0;
    for (int i = 0; i < system->natoms; i++){
        const arma::rowvec atom = system->motif.row(i).subvec(0, 2);
        const int species = system->motif.row(i)(3);
        for (int o = 0; o < system->orbitals(species); o++){
            for (int j = 0; j < 3; j++){
                positions(0, it*norb + it, j) = atom(j);
            }
            it++;
        }
    }
    return positions;
}


arma::cx_vec ResultTB::addExponential(arma::cx_vec& coefs, const arma::rowvec& cell){
    arma::vec product = system->kpoints * cell.t();
    std::complex<double> imag(0, 1);
    arma::cx_vec exponentials = arma::exp(imag * product);
    int nBandCombinations = exciton->valenceBands.n_elem * exciton->conductionBands.n_elem;
    exponentials = arma::kron(exponentials, arma::ones<arma::cx_vec>(nBandCombinations));
    
    // Guard against size mismatch
    if (coefs.n_elem != exponentials.n_elem){
        throw std::runtime_error(
            "addExponential: coefs length " + std::to_string(coefs.n_elem) +
            " does not match exponentials length " + std::to_string(exponentials.n_elem) +
            ". Pass only the resonant block when tammdancoff is off.");
    }
    coefs = coefs % exponentials;
    return coefs;
}

/**
 * Method to get only the resonant block of the BSE
 * @return resonant block
 */
// arma::cx_vec resonantBlock(const arma::cx_vec& v) const {
//     int dimX = exciton->basisStates.n_rows;
//     return (!exciton->TDA && (int)v.n_elem == 2*dimX) ? arma::cx_vec(v.head(dimX)) : v;
// }

}

#endif