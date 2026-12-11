#define ARMA_MAX_ELEM 0x200000000ULL
#define ARMA_64BIT_WORD
#include <armadillo>
#include <fstream>
#include <complex>
#include <iomanip>

#include "xatu/Result.hpp"
#include "xatu/utils.hpp"

namespace xatu {

void writeVectorToFile(arma::vec vector, FILE* file){
	for (unsigned int i = 0; i < vector.n_elem; i++){
		fprintf(file, "%f\t", vector(i));
	}
	fprintf(file, "\n");
}

void writeVectorToFile(arma::rowvec vector, FILE* file){
	for (unsigned int i = 0; i < vector.n_elem; i++){
		fprintf(file, "%f\t", vector(i));
	}
	fprintf(file, "\n");
}

void writeVectorsToFile(const arma::mat& vectors, FILE* textfile, std::string mode){
	if (mode == "row"){
		for(unsigned int i = 0; i < vectors.n_rows; i++){
			writeVectorToFile((arma::rowvec)vectors.row(i), textfile);
		}
	}
	else if (mode == "col"){
		for(unsigned int i = 0; i < vectors.n_cols; i++){
			writeVectorToFile((arma::vec)vectors.col(i), textfile);
		}
	}
	else{
		std::cout << "Error: writeVectorsToFile: mode not recognized" << std::endl;
	}
}

arma::vec readVectorFromFile(std::string filename){
    std::ifstream file(filename.c_str());
    std::string line;
    std::vector<double> vector;
    double value;
    while(std::getline(file, line)){
        std::istringstream iss(line);
        while(iss >> value){
            vector.push_back(value);
        };
    };

    arma::vec coefs(vector);
    return coefs;
};

/* Definition of non-interacting retarded Green function */
std::complex<double> rGreenF(double energy, double delta, double eigEn){

	std::complex<double> i(0,1);
	return 1./((energy + i*delta) - eigEn);
};

/* Routine to calcule the density of states at a given energy,
associated to a given set of eigenvalues (e.g. bulk or edge).
NB: It is NOT normalized. */
double densityOfStates(double energy, double delta, const arma::mat& energies){

		double dos = 0;
		for(int i = 0; i < (int)energies.n_rows; i++){
			for(int j = 0; j < (int)energies.n_cols; j++){
				double eigEn = energies(i,j);
				dos += -PI*imag(rGreenF(energy, delta, eigEn));
			};
		};
        // Divide by number of k's and length a (currently a is missing)
		dos /= energies.n_cols; 

		return dos;
}

/* Routine to calculate and write the density of states associated 
to a given set of eigenenergies. Density of states is normalized to 1
(integral of DOS over energies equals 1)
Input: mat energies (eigenvalues), double delta (convergence parameter),
FILE* dosfile output file
Output: void (write results to output file) */
void writeDensityOfStates(const arma::mat& energies, double delta, FILE* dosfile){

	double minE = energies.min();
	double maxE = energies.max();
	int nE = 2000; // Number of points in energy mesh

	arma::vec energyMesh = arma::linspace(minE - 0.5, maxE + 0.5, nE);

	// Main loop
	double totalDos = 0;
	double dos = 0;
	// First loop over energies to normalize
	for(int n = 0; n < (int)energyMesh.n_elem; n++){
		double energy = energyMesh(n);
		double deltaE = energyMesh(1) - energyMesh(0);

		dos = densityOfStates(energy, delta, energies);
		totalDos += dos*deltaE;
	};
	// Main loop to write normalized DOS
	for(int n = 0; n < (int)energyMesh.n_elem; n++){
		double dos = 0;
		double energy = energyMesh(n);

		dos = densityOfStates(energy, delta, energies);
		dos = dos/totalDos; // Normallise
		fprintf(dosfile, "%lf\t%lf\n", energy, dos);
	};
	return;
};

/* Intended to be used within printEnergies, not in an standalone way. Computes degeneracy of each 
up to a given precision with cost O(n) */
std::vector<std::vector<double>> detectDegeneracies(const arma::vec& eigval, int n, int precision, int nstart = 0){
	if(n < 0){
		throw std::invalid_argument("detectDegeneracies: n must be non-negative");
	}
	// if(nstart < 0 || (arma::uword)nstart >= eigval.n_elem){
	if(nstart < 0){
		std::cout << "nstart: " << nstart << std::endl;
		throw std::invalid_argument("detectDegeneracies: nstart out of bounds");
	}
	if((arma::uword)(nstart + n) > eigval.n_elem){
		throw std::invalid_argument("detectDegeneracies: nstart + n exceeds number of eigenstates");
	}
	
	std::vector<std::vector<double>> pairs;
	if(n == 0) return pairs;  // guard: nothing to print
	
	double threshold   = std::pow(10.0, -precision);
	double prevEnergy  = eigval(nstart);
	int    degeneracy  = 1;
	
	for(int i = nstart + 1; i < nstart + n; i++){
		double energy = eigval(i);
		if(std::abs(energy - prevEnergy) < threshold){
			degeneracy++;
		}
		else{
			pairs.push_back({prevEnergy, (double)degeneracy});
			degeneracy = 1;
		}
		prevEnergy = energy;
	}
	pairs.push_back({prevEnergy, (double)degeneracy});  // flush last group
	
	return pairs;
}

/**
 * Prints the header of the code with the credits.
 */
void printHeader(){
    std::cout << "+---------------------------------------------------------------------------+" << std::endl;
    std::cout << "|                                                                           |" << std::endl;
    std::cout << "|                                     Xatu                                  |" << std::endl;
    std::cout << "|                              v1.3.1 - 28/03/2024                          |" << std::endl;
    std::cout << "|                    https://github.com/alejandrojuria/xatu                 |" << std::endl;
    std::cout << "|                                                                           |" << std::endl;
    std::cout << "|                                  [Authors]                                |" << std::endl;
    std::cout << "| A. J. Uría-Álvarez, J. J. Esteve-Paredes, M. A. García-Blázquez,          |" << std::endl;
    std::cout << "| J. J. Palacios                                                            |" << std::endl;
    std::cout << "| Universidad Autónoma de Madrid, Spain                                     |" << std::endl;
    std::cout << "+---------------------------------------------------------------------------+" << std::endl;
}

/**
 * Auxiliary routine used to check if a matrix is triangular (either upper or lower)
 * @details Used in System when constructed from SystemConfiguration objects to determine
 * how to build H(k) and S(k).
*/
bool checkIfTriangular(const arma::cx_mat& matrix){
	return (matrix.is_trimatu() != matrix.is_trimatl());
}

/**
 * Regularized q = 0 head of the screened interaction: the average of W over the disk |q| < q0
 * (Pedro's thesis, Eq. C.20), evaluated exactly for the Rytova-Keldysh form W = V/(1 + r0 q).
 * With x = r0 q0 = epsilon - 1 it is 2 V0 ln(1 + x)/x, which is 2 V0 for x = 0 and reduces to
 * Eq. C.21, (2 - x) V0, at first order in x. Unlike that truncation it stays positive for x >= 2.
 * @param V0 Bare 2D Coulomb interaction at q0, eV.
 * @param epsilon Bare over screened interaction at q0, the same contraction for both.
 * @return W00(q = 0), eV.
 */
double regularizedHead(double V0, double epsilon){
    if (!std::isfinite(V0) || !std::isfinite(epsilon) || epsilon <= 0){
        throw std::invalid_argument("regularizedHead: V0 and a positive epsilon are required.");
    }
    const double x = epsilon - 1;
    const double diskFactor = std::abs(x) < 1E-8 ? 1 - x/2 : std::log1p(x)/x;
    return 2*V0*diskFactor;
}

/**
 * Layer of each height, for layers made of consecutive atomic planes.
 * @details The planes are the distinct values of z, numbered from 1 at the lowest; only exactly
 * equal heights are merged, as in the q2d_atomic screening. A new layer starts after each plane
 * listed in splits: layer 0 holds planes 1 to splits(0), and so on up to the last layer, which
 * holds the planes above the last split. Every layer therefore holds at least one plane.
 * @param z Heights, e.g. the motif z column.
 * @param splits Strictly increasing plane indices, between 1 and the number of planes - 1.
 * @return Zero-based layer index of each height.
 */
arma::uvec layerIndices(const arma::vec& z, const arma::uvec& splits){
    const arma::vec planes = arma::unique(z);
    for (arma::uword i = 0; i < splits.n_elem; i++){
        if (splits(i) < 1 || splits(i) >= planes.n_elem || (i > 0 && splits(i) <= splits(i - 1))){
            throw std::invalid_argument("layer.split: plane indices must increase strictly and lie between 1 and " +
                                        std::to_string(planes.n_elem - 1) + ", one less than the number of planes.");
        }
    }
    arma::uvec layer(z.n_elem);
    for (arma::uword i = 0; i < z.n_elem; i++){
        const arma::uword plane = arma::as_scalar(arma::find(planes == z(i), 1)) + 1;
        layer(i) = arma::accu(splits < plane);
    }
    return layer;
}

/**
 * Converts layer boundaries given as heights into the plane indices used by layerIndices.
 * @details A cut at height zc starts a new layer after the planes below it, so its index is the
 * number of distinct heights below zc. A cut on a plane, outside the planes, or in the same gap
 * as another cut would leave the layer assignment ambiguous or a layer empty, and is rejected.
 * @param z Heights, e.g. the motif z column.
 * @param zcuts Strictly increasing cut heights, in the units of z.
 * @return Plane index of each cut, counted from 1 at the lowest plane.
 */
arma::uvec splitsFromHeights(const arma::vec& z, const arma::vec& zcuts){
    const double tolerance = 1E-6;
    const arma::vec planes = arma::unique(z);
    arma::uvec splits(zcuts.n_elem);
    for (arma::uword i = 0; i < zcuts.n_elem; i++){
        const std::string cut = "layer.zcuts: the cut at z = " + std::to_string(zcuts(i));
        if (arma::any(arma::abs(planes - zcuts(i)) < tolerance)){
            throw std::invalid_argument(cut + " lies on an atomic plane; put it between two planes.");
        }
        splits(i) = arma::accu(planes < zcuts(i));
        if (splits(i) == 0 || splits(i) == planes.n_elem){
            throw std::invalid_argument(cut + " is not between the lowest and the highest atomic plane.");
        }
        if (i > 0 && splits(i) == splits(i - 1)){
            throw std::invalid_argument(cut + " is in the same gap between planes as the previous cut.");
        }
    }
    return splits;
}

}
