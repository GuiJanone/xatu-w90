#pragma once
#define ARMA_MAX_ELEM 0x200000000ULL
#define ARMA_64BIT_WORD
#include <armadillo>
#include <atomic>
#include <chrono>
#include "xatu/Result.hpp"

#ifndef constants
#define PI 3.141592653589793
#define ec 1.6021766E-19
#define eps0 8.8541878E-12
#endif

namespace xatu {


/* Output */
void writeVectorToFile(arma::vec, FILE*);
void writeVectorToFile(arma::rowvec, FILE*);
void writeVectorsToFile(const arma::mat&, FILE*, std::string mode = "row");
std::vector<std::vector<double>>  detectDegeneracies(const arma::vec&, int, int, int);
void printHeader();

/* Input */
arma::vec readVectorFromFile(std::string);

/* Routines for DoS calculation */
std::complex<double> rGreenF(double, double, double);
double densityOfStates(double, double, const arma::mat&);
void writeDensityOfStates(const arma::mat&, double, FILE*);

/* Matrix properties */
bool checkIfTriangular(const arma::cx_mat&);

/* Screening */
double regularizedHead(double V0, double epsilon);

/* Layers */
arma::uvec layerIndices(const arma::vec& z, const arma::uvec& splits);
arma::uvec splitsFromHeights(const arma::vec& z, const arma::vec& zcuts);

/**
 * Progress report for a long loop: the task on one line, then, once the loop has run for
 * more than a few seconds, one line per 10% of the iterations, and the total time at the end.
 * Short loops therefore print only the task and its time. tick() may be called from inside
 * an OpenMP parallel loop.
 */
class Progress {
    public:
        Progress(const std::string& task, uint64_t total)
            : total_(total), start_(std::chrono::steady_clock::now()) {
            std::cout << task << "..." << std::endl;
        }
        void tick() {
            const uint64_t count = ++count_;
            const uint64_t tenth = total_ == 0 ? 10 : 10*count/total_;
            uint64_t reported = reported_.load();
            while (tenth > reported) {
                if (reported_.compare_exchange_weak(reported, tenth)) {
                    if (tenth < 10 && seconds() > quietSeconds) {
                        #pragma omp critical(xatu_progress)
                        std::cout << "  " << 10*tenth << "% done (" << formatSeconds() << ")" << std::endl;
                    }
                    break;
                }
            }
        }
        void finish() const {
            std::cout << "  Done in " << formatSeconds() << std::endl;
        }
    private:
        static constexpr double quietSeconds = 2.0;
        double seconds() const {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
        }
        std::string formatSeconds() const {
            char text[32];
            std::snprintf(text, sizeof(text), "%.1f s", seconds());
            return text;
        }
        uint64_t total_;
        std::atomic<uint64_t> count_{0};
        std::atomic<uint64_t> reported_{0};
        std::chrono::steady_clock::time_point start_;
};

/** Routine to pretty print the eigenenergies from the BSE calculation. Computes number of degenerate states 
* corresponding to each energy level. 
* @param results Unique pointer to Result object
* @param n Number of energies 
* @param precision Number of decimals (sets degeneracy threshold)
**/
template<typename T>
void printEnergies(const std::unique_ptr<T>& results, int n = 8, int precision = 6){
    
    int offset = results->resonantOffset();
    int navail = (int)results->eigval.n_elem - offset;
    int newn   = (n == 0) ? navail : std::min(n, navail);
    
    arma::vec resonant_eigval = results->eigval.subvec(offset, offset + newn - 1);
    std::vector<std::vector<double>> pairs = detectDegeneracies(resonant_eigval, newn, precision, 0);
    
    printf("+---------------+-----------------------------+-----------------------------+\n");
    printf("|       N       |          Eigval (eV)        |          Degeneracy         |\n");
    printf("+---------------+-----------------------------+-----------------------------+\n");
    
    int it = 1;
    for(const auto& pair : pairs){
        printf("|%15d|%29.*lf|%29d|\n", it, precision, pair[0], (int)pair[1]);
        printf("+---------------+-----------------------------+-----------------------------+\n");
        it++;
    }
}


/* Routines for tests */
template<typename T>
double array2hash(const T& array){
    T copyArray(array);
    for (unsigned int i = 0; i < array.n_rows; i++){
        for(unsigned int j = 0; j < array.n_cols; j++){
            copyArray(i, j) *= i*j + j + 1;
        }   
    }

    auto realArray = arma::abs(array);
    double hash    = (arma::accu(realArray)+ 
                      arma::accu(array != 0) + 
                      arma::accu(arma::real(copyArray)*1.5) + 
                      arma::accu(arma::imag(copyArray)*1.5) + 
                      arma::accu(arma::imag(copyArray) % arma::real(copyArray)))/array.n_elem;
                    
    return hash;
};


}