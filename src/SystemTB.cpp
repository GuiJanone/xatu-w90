#include <complex>
#include <math.h>
#include <stdlib.h>
#include "xatu/SystemTB.hpp"
#include "xatu/utils.hpp"

namespace xatu {

// Hartree to eV, as used when the Fock matrices come from CRYSTAL in atomic units
static const double auToEV = 27.2;

// -------------------- Constructors and destructor --------------------

/**
 * Copy constructor.
 * @details Initializes one default System objects, and afterwards copies
 * its attributes to be the same as those of the given SystemTB object to copy.
 * @param system SystemTB object to copy.
 */ 
SystemTB::SystemTB(const SystemTB& system) : System(system) {

	isTriangular_ = system.isTriangular;
	isAU_     	  = system.isAU;
}

/**
 * Configuration constructor.
 * @details Constructor which takes in a SystemConfiguration object, i.e.
 * to init a SystemTB from a configuration file.
 * @param configuration SystemConfiguration object obtained from config. file.
 */
SystemTB::SystemTB(const SystemConfiguration& configuration) : System(configuration){
	this->isTriangular_ = checkIfTriangular(this->hamiltonianMatrices.slice(0));
};

// --------------------------------- Methods ---------------------------------

/**
 * Method to set the triangularity of the Fock matrices.
 * @param isTriangular Whether the Fock matrices are triangular or not. 
 */
void SystemTB::setTriangular(bool isTriangular){
	isTriangular_ = isTriangular;
};

/**
 * Method to set the type of system (CRYSTAL or not).
 * @details The isCRYSTAL attribute ensures proper handling of the energies (to be given in eV).
 * @param isCRYSTAL Whether the system is CRYSTAL or not.
 */
void SystemTB::setAU(bool isAU){
	isAU_ = isAU;
};

/**
 * Bloch Hamiltonian.
 * @details The Bloch Hamiltonian is constructed at each k point using the Fock
 * matrices of the system, H(R). The Fock matrices can be either complete or triangular.
 * @param k kpoint where we want to evaluate H(k).
 * @param isTriangular Whether the Fock matrices are triangular or complete.
 * @returns Bloch Hamiltonian matrix at k.
 */
arma::cx_mat SystemTB::hamiltonian(arma::rowvec k) const{

	arma::cx_mat h = arma::zeros<arma::cx_mat>(basisdim, basisdim);
	std::complex<double> imag(0, 1);
	for (int i = 0; i < ncells; i++){
		arma::rowvec cell = unitCellList.row(i);
		h += hamiltonianMatrices.slice(i) * std::exp(imag*arma::dot(k, cell));
	};

	if (isTriangular){
		h.diag() -= h.diag()/2;
		h += h.t();
	}

	return h;
};

/**
 * Overlap matrix in reciprocal space.
 * @details The reciprocal overlap matrix S(k) is required to solve the generalized
 * eigenvalue problem, which appears with non-orthonormal basis. It is built from the
 * overlap matrices in real space S(R).
 * @param k kpoint where we want to evaluate S(k).
 * @param isTriangular To specify whether the overlap matrices are triangular.
 * @returns Reciprocal overlap matrix S(k).
 */
arma::cx_mat SystemTB::overlap(arma::rowvec k) const{

	arma::cx_mat s = arma::zeros<arma::cx_mat>(basisdim, basisdim);
	std::complex<double> imag(0, 1);
	for (int i = 0; i < ncells; i++){
		arma::rowvec cell = unitCellList.row(i);
		s += overlapMatrices.slice(i) * std::exp(imag*arma::dot(k, cell));
	};

	if (isTriangular){
		s.diag() -= s.diag()/2;
		s += s.t();
	}

	return s;
}

/**
 * Method to obtain the energy bands and eigenvectors at a given k.
 * @details Depending on whether the Fock and overlap matrices are tringular
 * or not (if they are triangular also it is assumed that the basis is non-orthonormal),
 * the returning eigenvectors are orthonormalized.
 * @param k kpoint where we want the eigenvalues and eigenvectors.
 * @param eigval Vector to store the energies of the system.
 * @param eigvec Complex matrix to store eigenvectors.
 * @param triangular To specifiy if the matrices are triangular.
*/
void SystemTB::solveBands(arma::rowvec& k, arma::vec& eigval, arma::cx_mat& eigvec) const {
	arma::cx_mat h = hamiltonian(k);

	if (!overlapMatrices.empty()){
		if (isAU){
			h *= auToEV;
		}
		orthogonalize_hamiltonian(k, h);	
	}
	// Enforce Hermiticity to suppress numerical noise
	h = (h + h.t()) / 2.0;
	
	arma::eig_sym(eigval, eigvec, h);
	fixDegenerateBasis(eigval, eigvec);
}

/**
 * Deterministic basis inside degenerate groups of eigenstates of H(k): inside every group of degenerate eigenvalues (|dE| < 1e-7 eV,
 * chained) the eigensolver returns an arbitrary basis -- for a collinear model (e.g. a PT-symmetric antiferromagnet)
 * an arbitrary mixture of spin-up and spin-down states, and an arbitrary one inside a same-spin degenerate block
 * (zone-folding degeneracies of a supercell). Diagonalise O = Sz + 1e-3 T inside the group, ascending: Sz (basis
 * order {|1,up>, |1,down>, ...}, as expectedSpinZValue) makes every band spin pure; T is a fixed generic real
 * symmetric matrix, T_ij = frac(g (i+1)(j+1)), g = (sqrt(5) - 1)/2, set to zero between orbitals of opposite spin,
 * so it does not mix spins and fixes the basis inside a same-spin block (a diagonal T cannot: degenerate states
 * related by a symmetry can have identical orbital weights). Energies are unchanged; the bands, and the exciton
 * coefficients built on them, become reproducible from the model alone.
 * @param eigval Eigenvalues, ascending (unchanged).
 * @param eigvec Eigenvectors, rotated in place inside each degenerate group.
*/
void SystemTB::fixDegenerateBasis(const arma::vec& eigval, arma::cx_mat& eigvec) const {
	const double g = 0.5*(std::sqrt(5.0) - 1.0);
	const bool spinful = (basisdim % 2 == 0);
	arma::cx_mat O = arma::zeros<arma::cx_mat>(basisdim, basisdim);
	for (int a = 0; a < basisdim; a++){
		for (int b = 0; b < basisdim; b++){
			if (spinful && (a % 2) != (b % 2)) continue;
			double t = g*(double)(a + 1)*(double)(b + 1);
			O(a, b) = 1E-3*(t - std::floor(t));
		}
		if (spinful) O(a, a) += (a % 2 == 0) ? 0.5 : -0.5;
	}
	arma::uword i = 0;
	while (i < eigval.n_elem){
		arma::uword j = i + 1;
		while (j < eigval.n_elem && std::abs(eigval(j) - eigval(j - 1)) < 1E-7) j++;
		if (j - i > 1){
			arma::cx_mat V = eigvec.cols(i, j - 1);
			arma::cx_mat S = V.t() * O * V;
			S = (S + S.t())/2.0;
			arma::vec w; arma::cx_mat U;
			arma::eig_sym(w, U, S);
			eigvec.cols(i, j - 1) = V * U;
		}
		i = j;
	}
}

/**
 * Method to obtain the bands at k with part of the Bloch matrices removed.
 * @details Every element of H(k) and S(k) where mask is 0 is set to zero before solving, with
 * the same energy units and Lowdin orthogonalization as solveBands. A mask that is 1 between
 * orbitals of the same layer and 0 otherwise gives the bands of the decoupled layers.
 * @param k kpoint where we want the eigenvalues and eigenvectors.
 * @param mask basisdim x basisdim matrix of zeros and ones.
 * @param eigval Vector to store the energies of the system.
 * @param eigvec Complex matrix to store eigenvectors.
*/
void SystemTB::solveBands(const arma::rowvec& k, const arma::mat& mask, arma::vec& eigval, arma::cx_mat& eigvec) const {
	arma::cx_mat h = hamiltonian(k) % mask;

	if (!overlapMatrices.empty()){
		if (isAU){
			h *= auToEV;
		}
		const arma::cx_mat sRoot = inverseSquareRoot(overlap(k) % mask, k);
		h = sRoot * h * sRoot;
	}
	h = (h + h.t()) / 2.0;

	arma::eig_sym(eigval, eigvec, h);
	fixDegenerateBasis(eigval, eigvec);
}

/**
 * Method to orthogonalize the basis.
 * @details This method acts directly over the eigenstates of the system, giving us
 * their coefficients if they were written in an orthonormal basis. The technique used
 * is Lowdin orthogonalization.
 * @param k kpoint of eigenvectors to orthonormalize.
 * @param hamiltonian Matrix of eigenstates.
 * @param Triangular To specify if the Hamiltonian is triangular.
*/
void SystemTB::orthogonalize_hamiltonian(const arma::rowvec& k, arma::cx_mat& hamiltonian) const {
	arma::cx_mat sRoot = lowdinMatrix(k);

	// states = arma::inv_sympd(eigvec) * states;
	hamiltonian = sRoot * hamiltonian * sRoot;
}

/**
 * Method to compute the Lowdin transformation matrix S(k)^-1/2.
 * @details solveBands diagonalizes the transformed Hamiltonian S^-1/2 H S^-1/2, so its
 * eigenvectors are coefficients in the orthogonalized basis. Multiplying them by this matrix
 * returns the coefficients in the original local orbital basis, which are the ones required by
 * any expression involving the non-orthogonal matrices, e.g. the velocity matrix elements.
 * @param k kpoint where the overlap is evaluated.
 * @return S(k)^-1/2.
*/
arma::cx_mat SystemTB::lowdinMatrix(const arma::rowvec& k) const {
	return inverseSquareRoot(overlap(k), k);
}

/**
 * S^-1/2 of a Hermitian, positive definite overlap matrix.
 * @param s Overlap matrix.
 * @param k kpoint it belongs to, for the error messages.
 * @return S^-1/2.
*/
arma::cx_mat SystemTB::inverseSquareRoot(const arma::cx_mat& sIn, const arma::rowvec& k) const {
	// Enforce Hermiticity on the overlap before diagonalizing
	const arma::cx_mat s = (sIn + sIn.t()) / 2.0;
	arma::vec eigval;
	arma::cx_mat eigvec;
	const std::string kLabel = "k = (" + std::to_string(k(0)) + ", " + std::to_string(k(1)) + ", " + std::to_string(k(2)) + ")";
	if (!arma::eig_sym(eigval, eigvec, s)){
		throw std::runtime_error("Overlap matrix could not be diagonalized at " + kLabel + "; check that S(R) is hermitian.");
	}

	// Armadillo returns NaN instead of throwing for a negative square root, which would
	// propagate silently into the bands. Usually a sign of a truncated set of S(R) matrices.
	if (eigval.min() <= 0){
		throw std::invalid_argument("Overlap matrix is not positive definite at " + kLabel +
			": smallest eigenvalue is " + std::to_string(eigval.min()));
	}
	eigval = 1./arma::sqrt(eigval);

	arma::cx_mat sRoot = arma::zeros<arma::cx_mat>(eigval.n_elem, eigval.n_elem);
	sRoot.diag() = arma::conv_to<arma::cx_vec>::from(eigval);

	return eigvec*sRoot*eigvec.t();
}

// /*------------------ Utilities/Additional observables ------------------*/

/** 
 * Routine to calculate the coefficients corresponding to wavefunctions in the atomic gauge.
 * @param coefs Lattice gauge state coefficients on which we perform the gauge transformation.
 * @param k kpoint required to perform the transformation.
 * @return Atomic gauge state coefficients.
 */
arma::cx_vec SystemTB::latticeToAtomicGauge(const arma::cx_vec& coefs, const arma::rowvec& k){

    arma::cx_vec phases(basisdim);
    std::complex<double> imag(0, 1);
    int it = 0;
    for(int atomIndex = 0; atomIndex < natoms; atomIndex++){
        int species = motif.row(atomIndex)(3);
        for(int orbIndex = 0; orbIndex < orbitals(species); orbIndex++){
            arma::rowvec atomPosition = motif.row(atomIndex).subvec(0, 2);
            phases(it) = exp(-imag*arma::dot(k, atomPosition));
            it++;
        }
    }

    arma::cx_vec atomicCoefs = coefs % phases;
    return atomicCoefs;
}

/**
 * Method to transform the single-particle state coefficients from atomic to lattice gauge.
 * @param coefs Atomic gauge coefficients.
 * @param k kpoint used in the transformation.
 * @return Lattice gauge coefficients.
 */
arma::cx_vec SystemTB::atomicToLatticeGauge(const arma::cx_vec& coefs, const arma::rowvec& k){

    arma::cx_vec phases(basisdim);
    std::complex<double> imag(0, 1);
    int it = 0;
    for(int atomIndex = 0; atomIndex < natoms; atomIndex++){
        int species = motif.row(atomIndex)(3);
        for(int orbIndex = 0; orbIndex < orbitals(species); orbIndex++){
            arma::rowvec atomPosition = motif.row(atomIndex).subvec(0, 2);
            phases(it) = exp(-imag*arma::dot(k, atomPosition));
            it++;
        }
    }

    arma::cx_vec atomicCoefs = coefs % phases;
    return atomicCoefs;
}

/** 
 * Routine to calculate the expected value of the spin projection Sz of an eigenstate.
 * @details Note that this assumes a certain basis ordering of the system to produce
 * a correct spin value. The ordering assumed is {|1,up>, |1,down>, |2,up>, ...}, i.e.
 * alternating spin consecutively.
 * @param eigvec State.
 * @returns Expectation value of Sz.
 * */
double SystemTB::expectedSpinZValue(const arma::cx_vec& eigvec) const{

	arma::cx_vec spinEigvalues = {1./2, -1./2};
    arma::cx_vec spinVector = arma::kron(arma::ones(basisdim/2), spinEigvalues);
	arma::cx_vec spinEigvec = eigvec % spinVector;

	return real(arma::cdot(eigvec, spinEigvec));
};

/**
 * Routine to calculate the expected value of the spin component Sy.
 * TODO: Not correctly implemented yet (incorrect basis ordering).
 * @param eigvec State.
 * @returns Expectation value of Sy.
 */
double SystemTB::expectedSpinYValue(const arma::cx_vec& eigvec){

	std::complex<double> i(0,1);
	arma::cx_mat operatorSy = arma::zeros<arma::cx_mat>(basisdim, basisdim);
	operatorSy(0,1) = -i;
	operatorSy(1,0) = i;
	operatorSy.submat(2,5, 4,7) = -i*arma::eye<arma::cx_mat>(3,3);
	operatorSy.submat(5,2, 7,4) = i*arma::eye<arma::cx_mat>(3,3);
	
};

/**
 * Routine to calculate the expected value of the spin component Sx.
 * TODO: Not correctly implemented yet (incorrect basis ordering).
 * @param eigvec State.
 * @returns Expectation value of Sx.
 */
double SystemTB::expectedSpinXValue(const arma::cx_vec& eigvec){

	arma::cx_mat operatorSx = arma::zeros<arma::cx_mat>(basisdim, basisdim);
	operatorSx(0,1) = 1;
	operatorSx(1,0) = 1;
	operatorSx.submat(2,5, 4,7) = arma::eye<arma::cx_mat>(3,3);
	operatorSx.submat(5,2, 7,4) = arma::eye<arma::cx_mat>(3,3);

};

/**
 * Routine to calculate the velocity matrix element between two bands.
 * @details This routine is intended to work with tight-binding systems only, and will produce
 * incorrect results otherwise.
 * TODO: Duplicity with velocitySingleParticle in the Result class, merge both routines.
 * @param k kpoint where we want to evaluate the velocity.
 * @param fBand Index of the first (row) band.
 * @param sBand Index of the second (column) band.
*/
arma::cx_vec SystemTB::velocity(const arma::rowvec k, int fBand, int sBand) const {
	arma::cx_mat h = hamiltonian(k);
	arma::vec eigval;
	arma::cx_mat eigvec;
	arma::eig_sym(eigval, eigvec, h);

	arma::cx_vec fBandEigvec = eigvec.col(fBand);
	arma::cx_vec sBandEigvec = eigvec.col(sBand);

    arma::cx_cube hkDerivative = arma::zeros<arma::cx_cube>(basisdim, basisdim, 3);
    arma::cx_cube iHt = arma::zeros<arma::cx_cube>(basisdim, basisdim, 3);

    std::complex<double> imag(0, 1);

    // First compute Hk derivative
    for (int j = 0; j < 3; j++){
        for (int i = 0; i < ncells; i++){
            arma::rowvec cell = unitCellList.row(i);
            hkDerivative.slice(j) += hamiltonianMatrices.slice(i) * 
                                     std::exp(imag*arma::dot(k, cell)) * cell(j) * imag;
	    };
    }

    // Next compute iH(t-t') matrix
    arma::cx_cube motifDifference = arma::zeros<arma::cx_cube>(basisdim, basisdim, 3);
    arma::cx_mat extendedMotif = arma::zeros<arma::cx_mat>(basisdim, 3);
    int currentIndex = 0;
    for (int i = 0; i < natoms; i++){
        int norbitals = orbitals(motif.row(i)(3));
        extendedMotif.rows(currentIndex, currentIndex + norbitals - 1) = arma::kron(motif.row(i).subvec(0, 2),
                                                                         arma::ones<arma::cx_vec>(norbitals));
        currentIndex += norbitals;
    }

    arma::cx_mat blochHamiltonian = hamiltonian(k);
    for (int j = 0; j < 3; j++){
        motifDifference.slice(j) = arma::kron(extendedMotif.col(j), arma::ones<arma::cx_rowvec>(basisdim)) -
                                   arma::kron(extendedMotif.col(j).t(), arma::ones<arma::cx_vec>(basisdim));
        iHt.slice(j) = imag * blochHamiltonian % motifDifference.slice(j).t();
    }

    // Finally compute velocity matrix elements
    arma::cx_vec velocityMatrixElement = arma::zeros<arma::cx_vec>(3);
	for (int j = 0; j < 3; j++){
		velocityMatrixElement(j) = arma::cdot(fBandEigvec, (hkDerivative.slice(j) + iHt.slice(j)) * sBandEigvec);
	}

    return velocityMatrixElement;
};

/**
 * Method to track bands and eliminate weird relabeling. 
 * Same-spin bands are ordered by energy.
 * Opposite spin bands use overlap to eliminate label switching when crossing.
 */
void SystemTB::trackBands(const std::vector<arma::cx_mat>& prevEigvecs,
						  const std::vector<arma::vec>&    prevSpinZs,
						  const std::vector<arma::vec>&    prevEigvals,
						  arma::cx_mat&                    eigvec,
						  arma::vec&                       eigval,
						  double                           spinTol) const {
							  
	int nbands  = eigvec.n_cols;
	int history = prevEigvecs.size();
	
	arma::vec newSpinZ(nbands);
	for (int j = 0; j < nbands; j++)
		newSpinZ(j) = expectedSpinZValue(eigvec.col(j));
	
	arma::mat absOverlap(nbands, nbands, arma::fill::zeros);
	double totalWeight = 0;
	for (int h = 0; h < history; h++) {
		double weight = std::pow(2.0, h);
		absOverlap += weight * arma::abs(arma::cx_mat(prevEigvecs[h].t() * eigvec));
		totalWeight += weight;
	}
	absOverlap /= totalWeight;
	
	arma::vec referenceEigval = prevEigvals.back();
	
	double maxEnergyDiff = 0;
	for (int i = 0; i < nbands; i++){
		for (int j = 0; j < nbands; j++){
			maxEnergyDiff = std::max(maxEnergyDiff, std::abs(eigval(j) - referenceEigval(i)));
		}
	}
	if (maxEnergyDiff < 1e-12) maxEnergyDiff = 1.0;
			
	const double energyPenaltyScale   = 1e-3;
	const double spinPenaltyScale     = 1e-3;
	const double sameSpinBlockPenalty = 1e6;
	
	// Build cost matrix — block all same-spin assignments initially
	arma::mat cost(nbands, nbands, arma::fill::value(sameSpinBlockPenalty));
	
	// For opposite-spin pairs: use overlap + energy proximity
	for (int i = 0; i < nbands; i++) {
		for (int j = 0; j < nbands; j++) {
			double spinDiff = std::abs(newSpinZ(j) - prevSpinZs.back()(i));
			if (spinDiff >= 0.1) {
				double energyDiff = std::abs(eigval(j) - referenceEigval(i)) / maxEnergyDiff;
				cost(i, j) = -absOverlap(i, j)
				+ spinPenaltyScale  * spinDiff
				+ energyPenaltyScale * energyDiff;
			}
		}
	}
	
	// For same-spin pairs: assign k-th by energy to k-th by energy (no swapping)
	std::vector<int> prevUpIdx, prevDownIdx, newUpIdx, newDownIdx;
	for (int i = 0; i < nbands; i++) {
		if (prevSpinZs.back()(i) > 0) prevUpIdx.push_back(i);
		else                           prevDownIdx.push_back(i);
	}
	for (int j = 0; j < nbands; j++) {
		if (newSpinZ(j) > 0) newUpIdx.push_back(j);
		else                  newDownIdx.push_back(j);
	}
	std::sort(prevUpIdx.begin(), prevUpIdx.end(),
			[&](int a, int b){ return referenceEigval(a) < referenceEigval(b); });
	std::sort(prevDownIdx.begin(), prevDownIdx.end(),
			[&](int a, int b){ return referenceEigval(a) < referenceEigval(b); });
	std::sort(newUpIdx.begin(), newUpIdx.end(),
			[&](int a, int b){ return eigval(a) < eigval(b); });
	std::sort(newDownIdx.begin(), newDownIdx.end(),
			[&](int a, int b){ return eigval(a) < eigval(b); });
	
	for (int k = 0; k < (int)prevUpIdx.size() && k < (int)newUpIdx.size(); k++) {
		int i = prevUpIdx[k], j = newUpIdx[k];
		double energyDiff = std::abs(eigval(j) - referenceEigval(i)) / maxEnergyDiff;
		cost(i, j) = -absOverlap(i, j) + energyPenaltyScale * energyDiff;
	}
	for (int k = 0; k < (int)prevDownIdx.size() && k < (int)newDownIdx.size(); k++) {
		int i = prevDownIdx[k], j = newDownIdx[k];
		double energyDiff = std::abs(eigval(j) - referenceEigval(i)) / maxEnergyDiff;
		cost(i, j) = -absOverlap(i, j) + energyPenaltyScale * energyDiff;
	}
	
	// Hungarian algorithm
	std::vector<int> rowAssignment(nbands);
	std::vector<int> p(nbands + 1, 0);
	arma::vec u(nbands + 1, arma::fill::zeros);
	arma::vec v(nbands + 1, arma::fill::zeros);
	std::vector<int> way(nbands + 1, 0);
	
	for (int i = 1; i <= nbands; i++) {
		p[0] = i;
		int j0 = 0;
		arma::vec minVal(nbands + 1, arma::fill::value(std::numeric_limits<double>::max()));
		std::vector<bool> used(nbands + 1, false);
		do {
			used[j0] = true;
			int i0 = p[j0], j1 = -1;
			double delta = std::numeric_limits<double>::max();
			for (int j = 1; j <= nbands; j++) {
				if (!used[j]) {
					double cur = cost(i0 - 1, j - 1) - u(i0) - v(j);
					if (cur < minVal(j)) {
						minVal(j) = cur;
						way[j] = j0;
					}
					if (minVal(j) < delta) {
						delta = minVal(j);
						j1 = j;
					}
				}
			}
			for (int j = 0; j <= nbands; j++) {
				if (used[j]) { u(p[j]) += delta; v(j) -= delta; }
				else          { minVal(j) -= delta; }
			}
			j0 = j1;
		} while (p[j0] != 0);
		do {
			int j1 = way[j0];
			p[j0] = p[j1];
			j0 = j1;
		} while (j0);
	}
	for (int j = 1; j <= nbands; j++){
		if (p[j] != 0) rowAssignment[p[j] - 1] = j - 1;
	}
		
	arma::cx_mat reorderedEigvec(eigvec.n_rows, nbands);
	arma::vec    reorderedEigval(nbands);
	for (int i = 0; i < nbands; i++) {
		reorderedEigvec.col(i) = eigvec.col(rowAssignment[i]);
		reorderedEigval(i)     = eigval(rowAssignment[i]);
	}
	eigvec = reorderedEigvec;
	eigval = reorderedEigval;
}

/**
 * Method to write energy bands to file with optional spin-continuity tracking.
 * @details Overrides System::solveBands(string) to add band tracking via
 * spin quantum number, which requires SystemTB-specific methods.
 * @param kpointsfile File with the kpoints where we want to obtain the bands.
 * @param bandTracking Whether to reorder eigenstates at each k to preserve
 *                     spin character through crossings.
 */
void SystemTB::solveBands(std::string kpointsfile, bool bandTracking, double spinTol) const {
	std::ifstream inputfile;
	std::string line;
	double kx, ky, kz;
	
	// Read all kpoints first
	std::vector<arma::rowvec> kpoints;
	try {
		inputfile.open(kpointsfile.c_str());
		while (std::getline(inputfile, line)) {
			std::istringstream iss(line);
			iss >> kx >> ky >> kz;
			kpoints.push_back(arma::rowvec{kx, ky, kz});
		}
	}
	catch (const std::exception& e) {
		std::cerr << e.what() << std::endl;
		return;
	}
	
	int nk = kpoints.size();
	arma::vec eigval;
	arma::cx_mat eigvec;
	
	solveBands(kpoints[0], eigval, eigvec);
	int nbands = eigval.n_elem;
	
	std::vector<arma::vec>    allEigvals(nk);
	std::vector<arma::cx_mat> allEigvecs(nk);
	allEigvals[0] = eigval;
	allEigvecs[0] = eigvec;
	
	const int historySize = 4;
	std::vector<arma::cx_mat> prevEigvecs;
	std::vector<arma::vec>    prevSpinZs;
	std::vector<arma::vec>    prevEigvals;
	arma::rowvec prevStep(3, arma::fill::zeros);
	arma::rowvec prevKpoint = kpoints[0];
	
	arma::vec spinZ(nbands);
	for (int ib = 0; ib < nbands; ib++)
		spinZ(ib) = expectedSpinZValue(eigvec.col(ib));
	prevEigvecs.push_back(eigvec);
	prevSpinZs.push_back(spinZ);
	prevEigvals.push_back(eigval);
	
	for (int ik = 1; ik < nk; ik++) {
		solveBands(kpoints[ik], eigval, eigvec);
		
		arma::rowvec step = kpoints[ik] - prevKpoint;
		double stepNorm     = arma::norm(step);
		double prevStepNorm = arma::norm(prevStep);
		bool segmentChange  = false;
		
		if (stepNorm > 1e-10 && prevStepNorm > 1e-10) {
			double cosAngle = arma::dot(step / stepNorm, prevStep / prevStepNorm);
			segmentChange = (cosAngle < 0.99);
		}
		
		if (bandTracking) {
			trackBands(prevEigvecs, prevSpinZs, prevEigvals, eigvec, eigval, spinTol);
			if (segmentChange) {
				prevEigvecs.clear();
				prevSpinZs.clear();
				prevEigvals.clear();
			}
		}
		
		allEigvals[ik] = eigval;
		allEigvecs[ik] = eigvec;
		
		if (bandTracking) {
			arma::vec sz(nbands);
			for (int ib = 0; ib < nbands; ib++)
				sz(ib) = expectedSpinZValue(eigvec.col(ib));
			prevEigvecs.push_back(eigvec);
			prevSpinZs.push_back(sz);
			prevEigvals.push_back(eigval);
			if ((int)prevEigvecs.size() > historySize) {
				prevEigvecs.erase(prevEigvecs.begin());
				prevSpinZs.erase(prevSpinZs.begin());
				prevEigvals.erase(prevEigvals.begin());
			}
		}
		
		prevStep = (stepNorm > 1e-10) ? step / stepNorm : prevStep;
		prevKpoint = kpoints[ik];
	}
	
	// Backward correction pass
	if (bandTracking) {
		std::vector<arma::vec> allSpinZ(nk, arma::vec(nbands));
		for (int ik = 0; ik < nk; ik++)
			for (int ib = 0; ib < nbands; ib++)
				allSpinZ[ik](ib) = expectedSpinZValue(allEigvecs[ik].col(ib));
		
		bool anySwap = true;
		int maxIter = 20;
		while (anySwap && maxIter-- > 0) {
			anySwap = false;
			for (int ik = 1; ik < nk - 1; ik++) {
				for (int a = 0; a < nbands - 1; a++) {
					for (int b = a + 1; b < nbands; b++) {
						// Only same-spin pairs — but per new directive, do NOT swap same-spin
						// so skip this block entirely; backward pass only corrects opposite-spin
						if (std::abs(allSpinZ[ik](a) - allSpinZ[ik](b)) < 0.1) continue;
						
						int window = std::min(4, std::min(ik, nk - 1 - ik));
						double costNoSwap = 0, costSwap = 0;
						for (int w = 1; w <= window; w++) {
							double wa = 1.0 / w;
							costNoSwap +=
							wa * std::pow(allEigvals[ik](a) - allEigvals[ik-w](a), 2) +
							wa * std::pow(allEigvals[ik](b) - allEigvals[ik-w](b), 2) +
							wa * std::pow(allEigvals[ik+w](a) - allEigvals[ik](a), 2) +
							wa * std::pow(allEigvals[ik+w](b) - allEigvals[ik](b), 2);
							costSwap +=
							wa * std::pow(allEigvals[ik](b) - allEigvals[ik-w](a), 2) +
							wa * std::pow(allEigvals[ik](a) - allEigvals[ik-w](b), 2) +
							wa * std::pow(allEigvals[ik+w](a) - allEigvals[ik](b), 2) +
							wa * std::pow(allEigvals[ik+w](b) - allEigvals[ik](a), 2);
						}
						
						if (costSwap < costNoSwap * 0.99) {
							std::swap(allEigvals[ik](a), allEigvals[ik](b));
							arma::cx_vec tmp = allEigvecs[ik].col(a);
							allEigvecs[ik].col(a) = allEigvecs[ik].col(b);
							allEigvecs[ik].col(b) = tmp;
							std::swap(allSpinZ[ik](a), allSpinZ[ik](b));
							anySwap = true;
						}
					}
				}
			}
		}
	}
	
	// Write output
	std::string outputfilename = kpointsfile + ".bands";
	FILE* bandfile = fopen(outputfilename.c_str(), "w");
	for (int ik = 0; ik < nk; ik++) {
		for (int i = 0; i < (int)allEigvals[ik].n_elem; i++)
			fprintf(bandfile, "%12.6f\t", allEigvals[ik](i));
		fprintf(bandfile, "\n");
	}
	fclose(bandfile);
	arma::cout << "Done" << arma::endl;
}

}