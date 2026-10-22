#ifndef RESULTTB_CPP
#define RESULTTB_CPP

#include <complex>
#include <map>
#include "xatu/ResultTB.hpp"
#include "xatu/ExcitonTB.hpp"

namespace xatu {

/* -------------------- Observables -------------------- */

ResultTB::ResultTB(ExcitonTB* exciton_, arma::vec& eigval_, arma::cx_mat& eigvec_) : 
    Result<SystemTB>( (Exciton<SystemTB> *)exciton_, eigval_, eigvec_){};

/** 
 * Routine to compute the expected Sz spin value of the electron
 * and hole that form a given exciton->
 * @param coefs Coefficients of the exciton state. Note that the coefficients must be given
 * in the exact ordering used in the exciton basis. Otherwise, wrong results will be obtained.
 * @return Vector with the total spin of the exciton, the spin of the hole and that of the electron
 */
arma::cx_vec ResultTB::spinX(const arma::cx_vec& coefs){

    if (system->basisdim % 2 != 0){
        throw std::invalid_argument("Error: System basis must include spin.");
    }
    
    // Initialize Sz for both electron and hole to zero
    arma::cx_double electronSpin = 0;
    arma::cx_double holeSpin = 0;
    double totalSpin = 0;
    int dimX = exciton->basisStates.n_rows;

    arma::cx_vec spinEigvalues = {1./2, -1./2};
    arma::cx_vec spinVector = arma::kron(arma::ones(system->basisdim/2), spinEigvalues);    
	arma::cx_vec eigvec, spinEigvec;

    // Initialize hole spin and electron spin operators
    int nvbands = exciton->valenceBands.n_elem;
    int ncbands = exciton->conductionBands.n_elem;
    int npairs = nvbands*ncbands;

    arma::cx_mat spinHole = arma::zeros<arma::cx_mat>(dimX, dimX);
    arma::cx_mat spinElectron = arma::zeros<arma::cx_mat>(dimX, dimX);

    arma::cx_mat vMatrix = arma::eye<arma::cx_mat>(nvbands, nvbands);
    arma::cx_mat cMatrix = arma::eye<arma::cx_mat>(ncbands, ncbands);

    // Initialize list of pairs of valence-conduction bands
    arma::mat bandPairs = arma::zeros(npairs, 2);
    int i = 0;
    for(double v : exciton->valenceBands){
        for(double c : exciton->conductionBands){
            bandPairs.row(i) = arma::rowvec{v, c};
            i++;
        }
    }

    for(unsigned int k = 0; k < system->kpoints.n_rows; k++){
        arma::cx_mat spinHoleReduced = arma::zeros<arma::cx_mat>(nvbands, nvbands);
        arma::cx_mat spinElectronReduced = arma::zeros<arma::cx_mat>(ncbands, ncbands);
        for(int i = 0; i < nvbands; i++){
            int vIndex = exciton_->bandToIndex[exciton->valenceBands(i)];
            for(int j = 0; j < nvbands; j++){
                int vIndex2 = exciton_->bandToIndex[exciton->valenceBands(j)];
                eigvec = exciton->eigvecKStack.slice(k).col(vIndex);
                spinEigvec = eigvec % spinVector;
                eigvec = exciton->eigvecKStack.slice(k).col(vIndex2);
                spinHoleReduced(i,j) = arma::cdot(eigvec, spinEigvec);
            }
        }
        for(int i = 0; i < ncbands; i++){
            int cIndex = exciton_->bandToIndex[exciton->conductionBands(i)];
            for(int j = 0; j < ncbands; j++){
                int cIndex2 = exciton_->bandToIndex[exciton->conductionBands(j)];
                eigvec = exciton->eigvecKQStack.slice(k).col(cIndex2);
                spinEigvec = eigvec % spinVector;
                eigvec = exciton->eigvecKQStack.slice(k).col(cIndex);
                spinElectronReduced(i,j) = arma::cdot(eigvec, spinEigvec);
            }
        }
                
        spinHole.submat(k*npairs, k*npairs, (k+1)*npairs - 1, (k+1)*npairs - 1) = arma::kron(cMatrix, spinHoleReduced);
        spinElectron.submat(k*npairs, k*npairs, (k+1)*npairs - 1, (k+1)*npairs - 1) = arma::kron(spinElectronReduced, vMatrix);
    }

    // Perform tensor products with the remaining quantum numbers
    holeSpin = -arma::cdot(coefs, spinHole*coefs);
    electronSpin = arma::cdot(coefs, spinElectron*coefs);
    totalSpin = real((holeSpin + electronSpin));
    
    arma::cx_vec results = {totalSpin, holeSpin, electronSpin};
    return results;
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

    arma::cx_mat velocity = arma::zeros<arma::cx_mat>(3, 2);

    arma::cx_vec total_e_velocity = arma::zeros<arma::cx_vec>(3);
    arma::cx_vec total_h_velocity = arma::zeros<arma::cx_vec>(3);

    #pragma omp parallel for collapse(3)
    for (int n = 0; n < system->nk; n++){
    for (int j = 0; j < exciton->conductionBands.n_elem; j++){
    for (int i = 0; i < exciton->valenceBands.n_elem; i++){

        arma::cx_vec local_e_velocity = arma::zeros<arma::cx_vec>(3);
        arma::cx_vec local_h_velocity = arma::zeros<arma::cx_vec>(3);

        int v = exciton->valenceBands(i);
        int c = exciton->conductionBands(j);
        int eigvecIndex = n*exciton->valenceBands.n_elem * exciton->conductionBands.n_elem + j*exciton->valenceBands.n_elem + i;

        std::complex<double> coef = eigvec.col(index)(eigvecIndex);

        for (int jp = 0; jp < exciton->conductionBands.n_elem; jp++){
            int cp = exciton->conductionBands(jp);
            arma::cx_vec velocitySP = velocitySingleParticle(cp, c, n, "conduction");

            int eigvecIndexP = n*exciton->valenceBands.n_elem * exciton->conductionBands.n_elem + jp*exciton->valenceBands.n_elem + i;
            local_e_velocity += velocitySP * coef * std::conj(eigvec.col(index)(eigvecIndexP));
        }

        for (int ip = 0; ip < exciton->valenceBands.n_elem; ip++){
            int vp = exciton->valenceBands(ip);
            arma::cx_vec velocitySP = velocitySingleParticle(v, vp, n, "valence");

            int eigvecIndexP = n*exciton->valenceBands.n_elem * exciton->conductionBands.n_elem + j*exciton->valenceBands.n_elem + ip;
            local_h_velocity += velocitySP * coef * std::conj(eigvec.col(index)(eigvecIndexP));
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
    int nstates_ex = m_eigval.n_elem;
    int filling = system->filling;
    int nv = exciton->valenceBands.n_elem;
    int nc = exciton->conductionBands.n_elem;

    arma::mat Rvec = system->unitCellList;
    // Extend bravais lattice to 3x3 matrix
    arma::mat R = arma::zeros(3, 3);
    for (int i = 0; i < system->bravaisLattice.n_rows; i++){
        R.row(i) = system->bravaisLattice.row(i);
    }

    // arma::mat B = system->motif.cols(0, 2);
    arma::mat extendedMotif = arma::zeros(system->basisdim, 3);
    // arma::field<arma::cx_cube> nonConstRhop = system->Rhop;

    // Full extendedMotif for off-diagonal elements
    arma::Cube<double> extendedMotifFull(nR, norb * norb, 3, arma::fill::zeros); // Create a flattened version

    if (!system->Rhop.empty()) {
        std::cout << "Rhop is NOT empty! Filling extendedMotif with it..." << std::endl;

        // Iterate over Rhop to populate extendedMotif
        for (int iFock = 0; iFock < nR; iFock++) {
            arma::cx_cube currentCube = system->Rhop(iFock); // Extract current cx_cube from Rhop

            // Iterate over the 3 slices (components)
            for (int slice = 0; slice < 3; slice++) {
                arma::mat realPart = arma::real(currentCube.slice(slice)); // Extract real part of the slice

                // Flatten the norb x norb matrix into norb * norb
                for (int row = 0; row < norb; row++) {
                    for (int col = 0; col < norb; col++) {
                        int flattenedIndex = row * norb + col; // Flatten (row, col) into a 1D index
                        extendedMotifFull(iFock, flattenedIndex, slice) = realPart(row, col);
                    }
                }
            }
        }
    } else {
        std::cout << "Rhop is empty! Extending motif with zeros..." << std::endl;
        //--------------------original ExtendedMotif----------------//
        int it = 0;
        for (int i = 0; i < system->natoms; i++) {
            arma::rowvec atom = system->motif.row(i).subvec(0, 2); // Extract XYZ coordinates
            int species = system->motif.row(i)(3);
            
            for (int j = 0; j < system->orbitals(species); j++) {
                // Fill the diagonal of the first slice of the cube matrix
                int diagonalIndex = it * system->basisdim + it; // Calculate the flattened diagonal index
                extendedMotifFull(0, diagonalIndex, 0) = atom(0); // X coordinate
                extendedMotifFull(0, diagonalIndex, 1) = atom(1); // Y coordinate
                extendedMotifFull(0, diagonalIndex, 2) = atom(2); // Z coordinate
                it++;
            }
        }

    }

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
    arma::vec eigval_ex = m_eigval;

    arma::cx_cube vme_ex = arma::zeros<arma::cx_cube>(3, nstates_ex, 2);

    std::complex<double>* vme = new std::complex<double>[3*nk*(nv + nc)*(nv + nc)];
    int convert_to_au = 1;

    exciton_oscillator_strength_(&nR, &norb, &norb_ex, &nstates_ex, &nv, &nc, &filling, 
             Rvec.memptr(), R.memptr(), extendedMotifFull.memptr(), hhop.memptr(), shop.memptr(), &nk, rkx.memptr(),
             rky.memptr(), rkz.memptr(), m_eigvec.memptr(), eigval_ex.memptr(), eigval_sp.memptr(), eigvec_sp.memptr(),
             eigval_qp.memptr(), vme, vme_ex.memptr(), &convert_to_au);

    delete[] vme;
    return vme_ex.slice(0);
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
    arma::cx_vec eigvec = arma::cx_vec(BSEcoefs);
    int eOrbitals = system->orbitals(system->motif.row(electronIndex)(3));
    int hOrbitals = system->orbitals(system->motif.row(holeIndex)(3));

    // Compute index corresponding to electron and hole
    int eIndex = 0;
    int hIndex = 0;
    for(unsigned int i = 0; i < electronIndex; i++){
        eIndex += system->orbitals(system->motif.row(i)(3));
    }
    for(unsigned int i = 0; i < holeIndex; i++){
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
    fprintf(textfile, "%11.8lf\t%11.8lf\t%14.11lf\n", holePosition(0), holePosition(1), 0.0);

    double radius = arma::norm(system->bravaisLattice.row(0)) * ncells;
    arma::mat cellCombinations = system->truncateSupercell(exciton->ncell, radius);
    arma::vec coefs = arma::zeros(cellCombinations.n_rows*system->motif.n_rows);
    int it = 0;

    // Compute probabilities
    #pragma omp parallel for
    for(unsigned int cellIndex = 0; cellIndex < cellCombinations.n_rows; cellIndex++){
        arma::rowvec cell = cellCombinations.row(cellIndex);
        for (unsigned int atomIndex = 0; atomIndex < system->motif.n_rows; atomIndex++){
            int idx = atomIndex + cellIndex*system->motif.n_rows;
            //coefs(it) = atomCoefficientSquared(atomIndex, cell, holeCell, RScoefs);
            coefs(idx) = realSpaceWavefunction(statecoefs, atomIndex, holeIndex, cell, holeCell);
        }
    }

    // Write probabilities to file
    for(unsigned int cellIndex = 0; cellIndex < cellCombinations.n_rows; cellIndex++){
        arma::rowvec cell = cellCombinations.row(cellIndex);
        for(unsigned int atomIndex = 0; atomIndex < system->motif.n_rows; atomIndex++){
            int idx = atomIndex + cellIndex*system->motif.n_rows;
            arma::rowvec position = system->motif.row(atomIndex).subvec(0, 2) + cell;
            fprintf(textfile, "%11.8lf\t%11.8lf\t%14.11lf\n",
                            position(0), position(1), coefs(idx));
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
    int nstates_ex = m_eigval.n_elem;
    int filling = system->filling;
    int nv = exciton->valenceBands.n_elem;
    int nc = exciton->conductionBands.n_elem;

    arma::mat Rvec = system->unitCellList;
    // Extend bravais lattice to 3x3 matrix
    arma::mat R = arma::zeros(3, 3);
    for (int i = 0; i < system->bravaisLattice.n_rows; i++){
        R.row(i) = system->bravaisLattice.row(i);
    }

    // standard extendendMotif for other inputs
    // arma::mat extendedMotif = arma::zeros(system->basisdim, 3);

    arma::field<arma::cx_cube> nonConstRhop = system->Rhop;

    // Full extendedMotif for off-diagonal elements
    arma::Cube<double> extendedMotifFull(nR, norb * norb, 3, arma::fill::zeros); // Create a flattened version

    if (!system->Rhop.empty()) {
        std::cout << "Rhop is NOT empty! Filling extendedMotif with it..." << std::endl;

        // Iterate over Rhop to populate extendedMotif
        for (int iFock = 0; iFock < nR; iFock++) {
            arma::cx_cube currentCube = system->Rhop(iFock); // Extract current cx_cube from Rhop

            // Iterate over the 3 slices (components)
            for (int slice = 0; slice < 3; slice++) {
                arma::mat realPart = arma::real(currentCube.slice(slice)); // Extract real part of the slice

                // Flatten the norb x norb matrix into norb * norb
                for (int row = 0; row < norb; row++) {
                    for (int col = 0; col < norb; col++) {
                        int flattenedIndex = row * norb + col; // Flatten (row, col) into a 1D index
                        extendedMotifFull(iFock, flattenedIndex, slice) = realPart(row, col);
                    }
                }
            }
        }
    } else {
        std::cout << "Rhop is empty! Extending motif with zeros..." << std::endl;
        //--------------------original ExtendedMotif----------------//
        int it = 0;
        for (int i = 0; i < system->natoms; i++) {
            arma::rowvec atom = system->motif.row(i).subvec(0, 2); // Extract XYZ coordinates
            int species = system->motif.row(i)(3);
            
            for (int j = 0; j < system->orbitals(species); j++) {
                // Fill the diagonal of the first slice of the cube matrix
                int diagonalIndex = it * system->basisdim + it; // Calculate the flattened diagonal index
                extendedMotifFull(0, diagonalIndex, 0) = atom(0); // X coordinate
                extendedMotifFull(0, diagonalIndex, 1) = atom(1); // Y coordinate
                extendedMotifFull(0, diagonalIndex, 2) = atom(2); // Z coordinate
                it++;
            }
        }

    }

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
    arma::vec eigval_ex = m_eigval;

    // BZ sums are weighted by the full mesh: a submesh keeps its spacing but covers part of the BZ
    int nkmesh = exciton->totalCells;

    if (nstates_ex < norb_ex){
        std::printf("Absorption from the lowest %d of %d BSE states: the excitonic spectrum is only valid below %.4f eV.\n",
                    nstates_ex, norb_ex, m_eigval.max());
    }

    skubo_w_(&nR, &norb, &norb_ex, &nstates_ex, &nv, &nc, &filling, 
             Rvec.memptr(), R.memptr(), extendedMotifFull.memptr(), hhop.memptr(), shop.memptr(), &nk, rkx.memptr(),
             rky.memptr(), rkz.memptr(), m_eigvec.memptr(), eigval_ex.memptr(), eigval_sp.memptr(), eigvec_sp.memptr(),
             eigval_qp.memptr(), &nkmesh);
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

arma::cx_vec ResultTB::addExponential(arma::cx_vec& coefs, const arma::rowvec& cell){

    arma::vec product = system->kpoints * cell.t();
    std::complex<double> imag(0, 1);
    arma::cx_vec exponentials = arma::exp(imag*product);
    int nBandCombinations = exciton->valenceBands.n_elem*exciton->conductionBands.n_elem;
    exponentials = arma::kron(exponentials, arma::ones<arma::cx_vec>(nBandCombinations));

    coefs = coefs % exponentials;

    return coefs;
}

}

#endif