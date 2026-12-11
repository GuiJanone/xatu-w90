#include <exception>
#include <math.h>
#include <cmath>
#include <fstream>
#include <sys/resource.h>
#include <iomanip>
#include <limits>
#include <map>
#include <cstdint>
#include <omp.h>
#include <sstream>
#include <stdlib.h>
#include <stdexcept>
#include <vector>
#include "xatu/ExcitonTB.hpp"
#include "xatu/utils.hpp"
#include "xatu/davidson.hpp"
#include "xatu/lapack_int.hpp"
#include <limits>
#include <algorithm>
#include <vector>

// LAPACK / BLAS used by the full-BSE (Casida) reduction
extern "C" {
    void zpotrf_(char* uplo, lapack_int* n, std::complex<double>* a, lapack_int* lda, lapack_int* info);
    void zpstrf_(char* uplo, lapack_int* n, std::complex<double>* a, lapack_int* lda, lapack_int* piv, lapack_int* rank,
                 double* tol, double* work, lapack_int* info);
    void zherk_(char* uplo, char* trans, lapack_int* n, lapack_int* k, double* alpha, std::complex<double>* a, lapack_int* lda,
                double* beta, std::complex<double>* c, lapack_int* ldc);
    void ztrsm_(char* side, char* uplo, char* transa, char* diag, lapack_int* m, lapack_int* n, std::complex<double>* alpha,
                std::complex<double>* a, lapack_int* lda, std::complex<double>* b, lapack_int* ldb);
}

using namespace arma;
using namespace std::chrono;

/** 
 *Method to prompt user to continue
 *@param message
 *@return void 
*/
void continueprompt(std::string message){

    std::string to_continue = "_";

    while(to_continue != "y" && to_continue != "n"){
        std::cout << message;
        std::getline(std::cin, to_continue);
        if (to_continue == "n"){
            std::cout << "You have chosen not to continue. Exiting.\n";
            exit(1);
        } else if (to_continue == "y") {
            continue;
        } else {
            std::cout << "Option not recognized. Please enter 'y' or 'n' (without the ticks).\n";
            continue;
        }
    }
}

namespace xatu {

/**
 * Method to set the values of the attributes of an exciton object.
 * @param ncell Number of unit cells per axis.
 * @param bands Vector with the indices of the bands that form the exciton.
 * @param parameters Dielectric constants and screening length.
 * @param Q Center-of-mass momentum of the exciton.
 * @return void 
 */
void ExcitonTB::initializeExcitonAttributes(int ncell, const arma::ivec& bands, 
                                      const arma::rowvec& parameters, const arma::rowvec& Q){
    this->ncell_ = ncell;
    this->totalCells_ = pow(ncell, system_->ndim);
    this->Q_          = Q;
    this->bands_      = bands;
    // if there are <= than 3 elements, it's hubbard
    if (parameters.n_elem  >= 1) {
        this->hubbardU_    = parameters(0);
        this->hubbardU1_   = 0.0;
        this->hubbarddist_ = 0.0;
    }
    if (parameters.n_elem  >= 2) {
        this->hubbardU1_   = parameters(0);
        this->hubbarddist_ = parameters(1);
    }
    if (parameters.n_elem  >= 3) {
        this->hubbardU1_   = parameters(1);
        this->hubbarddist_ = parameters(2);
    }
    // if there are 5 elements, it's keldysh'
    if (parameters.n_elem  >= 5) {
        this->eps_m_       = parameters(0);
        this->eps_s_       = parameters(1);
        this->r0_          = parameters(2);
        this->ry_          = parameters(3);
        this->rz_          = parameters(4);
    } 
    // if there are more than 5 elements, it's both (not tested)
    if (parameters.n_elem  >= 6) {
        this->hubbardU_    = parameters(5);
        this->hubbardU1_   = parameters(5);
        this->hubbarddist_ = 0.0; 
    }
    if (parameters.n_elem  >= 7) {
        this->hubbardU1_   = parameters(5);
        this->hubbarddist_ = parameters(6); 
    }
    if (parameters.n_elem  >= 8) {
        this->hubbardU1_   = parameters(6);
        this->hubbarddist_ = parameters(7); 
    }

    this->cutoff_     = ncell/2.5; // Default value, seems to preserve crystal point group
    if((parameters.n_elem > 3) && (r0 == 0)){
        throw std::invalid_argument("Error: r0 must be non-zero");
    }

}

/**
 * Method to set the attributes of an exciton object from a ExcitonConfiguration object.
 * @details Overload of the method to use a configuration object. Based on the parametric method.
 * @param cfg ExcitonConfiguration object from parsed file.
 * @return void
 */
void ExcitonTB::initializeExcitonAttributes(const ExcitonConfiguration& cfg){

    uint64_t ncell        = cfg.excitonInfo.ncell;
    uint64_t nbands       = cfg.excitonInfo.nbands;
    arma::ivec bands = cfg.excitonInfo.bands;
    arma::rowvec parameters = arma::conv_to<arma::rowvec>::from(join_cols(cfg.excitonInfo.eps, cfg.excitonInfo.hubbardU));
    arma::rowvec Q   = cfg.excitonInfo.Q;
    double percentage = cfg.excitonInfo.percentage;

    if (2*nbands > system->basisdim){
        std::cout << "Error: Number of bands cannot be higher than actual material bands" << std::endl;
        exit(1);
    }

    if (bands.empty()){
        bands = arma::regspace<arma::ivec>(- nbands + 1, nbands);
    }

    initializeExcitonAttributes(ncell, bands, parameters, Q);
    if (cfg.excitonInfo.cutoff > 0){
        this->cutoff_ = cfg.excitonInfo.cutoff;
        this->defaultCutoff_ = false;
    }

    std::vector<arma::s64> valence, conduction;
    for(arma::uword i = 0; i < bands.n_elem; i++){
        if (bands(i) <= 0){
            valence.push_back(bands(i) + system->fermiLevel);
        }
        else{
            conduction.push_back(bands(i) + system->fermiLevel);
        }
    }
    this->valenceBands_ = arma::ivec(valence);
    this->conductionBands_ = arma::ivec(conduction);
    this->bandList_ = arma::conv_to<arma::uvec>::from(arma::join_cols(valenceBands, conductionBands));

    // Set flags
    this->exchange = cfg.excitonInfo.exchange;
    this->selfenergy = cfg.excitonInfo.selfenergy;
    this->scissor_ = cfg.excitonInfo.scissor;
    this->mode_    = cfg.excitonInfo.mode;
    this->Gc_exciton_ = cfg.excitonInfo.Gc_ReciprocalVectors;
    this->regularization_ = cfg.excitonInfo.regularization;
    if (regularization_ == 0){
        regularization_ = system->a;
    }
    this->potential_ = cfg.excitonInfo.potential;
    this->exchangePotential_ = cfg.excitonInfo.exchangePotential;
    this->epsPar_  = cfg.excitonInfo.epsPar;
    this->epsPerp_ = cfg.excitonInfo.epsPerp;
    this->g_s_ = cfg.excitonInfo.spin ? 1 : 2;  // the screening file, when given, sets it again
    this->spreadFile_ = cfg.excitonInfo.formfactorFile;
    this->selfenergyPotential_ = cfg.excitonInfo.selfenergyPotential;
    this->tammdancoff_ = cfg.excitonInfo.tammdancoff;
    this->bandTracking_ = cfg.excitonInfo.bandTracking;
    this->bandTrackingThreshold_ = cfg.excitonInfo.bandTrackingThreshold;

    this->percentage_ = percentage;
    this->layerSplits_ = cfg.excitonInfo.layerZcuts.is_empty()
                         ? cfg.excitonInfo.layerSplits
                         : splitsFromHeights(system->motif.col(2), cfg.excitonInfo.layerZcuts);
    invalidateScreeningCaches();

    if (cfg.excitonInfo.Gcutoff_found){
        this->Gc_exciton_ = cfg.excitonInfo.Gc_ReciprocalVectors;
    } else {
        this->Gc_exciton_ = 3.0;
    }

    if (this->mode == "reciprocalspace"){
        if (this->trunreciprocalLattice_.is_empty()){

            this->trunreciprocalLattice_ = system_->truncateReciprocalSupercell(this->Gc_exciton_);

            this->nReciprocalVectors_ = this->trunreciprocalLattice_.n_rows;
        }
    } else if (this->mode == "realspace"){
        std::cout << "Doing nothing for now\n";
    }
}

/**
 * Layer of every orbital of the basis, from the layer.split of the exciton file.
 * @details Each atom is assigned by its atomic plane (see layerIndices), and its orbitals
 * inherit that layer.
 * @return Zero-based layer index of each of the basisdim orbitals.
 */
arma::uvec ExcitonTB::orbitalLayers() const {
    if (layerSplits_.is_empty()){
        throw std::invalid_argument("Layer assignment requires 'layer.split' or 'layer.zcuts' in the exciton file.");
    }
    const arma::uvec atomLayer = layerIndices(system_->motif.col(2), layerSplits_);

    arma::uvec orbitalLayer(system_->basisdim);
    arma::uword orbital = 0;
    for (int atom = 0; atom < system_->natoms; atom++){
        const int norbitals = system_->orbitals(system_->motif(atom, 3));
        orbitalLayer.subvec(orbital, orbital + norbitals - 1).fill(atomLayer(atom));
        orbital += norbitals;
    }
    return orbitalLayer;
}

/**
 * Prints every atomic plane, from the lowest, with its height, number of atoms and layer, so
 * that the layer assignment from layer.split or layer.zcuts can be checked.
 */
void ExcitonTB::printLayers() const {
    orbitalLayers();
    const arma::vec z = system_->motif.col(2);
    const arma::vec planes = arma::unique(z);
    const arma::uvec planeLayer = layerIndices(planes, layerSplits_);
    std::cout << "Layers (planes counted from the lowest z, new layer after planes";
    for (arma::uword plane : layerSplits_){
        std::cout << " " << plane;
    }
    std::cout << "):" << std::endl;
    std::cout << "  plane          z    atoms  layer" << std::endl;
    for (arma::uword p = 0; p < planes.n_elem; p++){
        const arma::uword atoms = arma::accu(z == planes(p));
        std::printf("  %5d %12.6f %6d %6d\n", (int)p + 1, planes(p), (int)atoms, (int)planeLayer(p) + 1);
    }
    std::fflush(stdout);
}

/*
 * Method to verify that the potentials agree with the screening file.
 * @details The rpa potential needs a screening file, and an exciton calculation with a screening file
 * needs the rpa potential in the direct term. The exchange term cannot use that W, which would include
 * the BSE transitions both explicitly and through the screening. It uses the Keldysh model (any mode),
 * the bare interaction (2d, q2d_atomic) or, in q2d_atomic, the interaction screened only by the
 * transitions outside the BSE window (crpa). The slab-averaged modes have no bare exchange kernel yet.
 * @return void
*/
void ExcitonTB::verifypotential(){
    if (system->ndim == 3 && this->mode == "reciprocalspace" &&
        (this->potential_ != "coulomb" || (this->exchange && this->exchangePotential_ != "coulomb" && this->exchangePotential_ != "ccoulomb"))) {
        std::cout << "3D crystals in reciprocal space support only the coulomb potential, and the coulomb or ccoulomb exchange." << std::endl;
        exit(1);
    }
    if (this->potential_ == "rpa" && this->isscreeningset == false) {
        std::cout << "To use the rpa potential, a screening configuration file must be provided." << std::endl;
        exit(1);
    }

    if (this->isscreeningset == true && this->function_ == "exciton") {
        if (this->potential_ != "rpa") {
            std::cout << "You have provided a screening file, yet you have not chosen the rpa potential." << std::endl;
            exit(1);
        }
        if (this->exchange && this->exchangePotential_ == "coulomb" &&
            (this->screeningMode_ == "q2d_averaged" || this->screeningMode_ == "q2d_legacy")) {
            std::cout << "The bare exchange term is not implemented for screening.mode " << this->screeningMode_
                      << ": it needs the bare interaction averaged over the slab. Use exchange.potential keldysh, "
                      << "or screening.mode 2d or q2d_atomic." << std::endl;
            exit(1);
        }
    }
    if (this->exchange && this->exchangePotential_ == "crpa") {
        if (this->potential_ != "rpa" || this->screeningMode_ != "q2d_atomic") {
            std::cout << "exchange.potential crpa needs the rpa potential with screening.mode q2d_atomic." << std::endl;
            exit(1);
        }
        // The window is excluded from the screening by band index, which must label the same bands there.
        if (this->decoupleHoppings_) {
            std::cout << "exchange.potential crpa is not available with decouple.hoppings." << std::endl;
            exit(1);
        }
    }
}

/**
 * Method to set the screening attributes of an exciton object from a ScreeningConfiguration object.
 * @details Overload of the method to use a configuration object. Based on the parametric method.
 * @param cfg ScreeningConfiguration object from parsed file.
 * @return void
 */
void ExcitonTB::initializeScreeningAttributes(const ScreeningConfiguration& cfg){
    uint nvalencebands        = cfg.screeningInfo.nvbands;
    uint nconductionbands     = cfg.screeningInfo.ncbands;
    arma::rowvec q            = cfg.screeningInfo.q;
    arma::ivec gs             = cfg.screeningInfo.Gs;
    std::string function      = cfg.screeningInfo.function;
    uint ncell_aux            = cfg.screeningInfo.ncell_aux;
    bool model_has_spin       = cfg.screeningInfo.spin;
    bool isotropic            = cfg.screeningInfo.isotropic;
    double Gcutoff            = cfg.screeningInfo.Gcutoff;
    double d                  = cfg.screeningInfo.d;
    std::string screeningMode = cfg.screeningInfo.screeningMode;

    this->isscreeningset      = true;
    this->function_           = function;
    this->ncell_aux_          = ncell_aux;
    this->nk_aux_             = pow(ncell_aux, 2);
    this->Gcutoff_            = Gcutoff;
    this->isotropic           = isotropic;
    this->screeningMode_      = screeningMode;
    this->d_                  = screeningMode == "q2d_legacy" ? d : 0.0;
    this->zaverage_zmin_set_  = !std::isnan(cfg.screeningInfo.zaverage_zmin);
    this->zaverage_zmax_set_  = !std::isnan(cfg.screeningInfo.zaverage_zmax);
    this->zaverage_zmin_      = cfg.screeningInfo.zaverage_zmin;
    this->zaverage_zmax_      = cfg.screeningInfo.zaverage_zmax;
    this->zaverage_margin_    = cfg.screeningInfo.zaverage_margin;
    this->setAtomicZDecomposition(cfg.screeningInfo.zdecomposition_states);
    this->decoupleHoppings_    = cfg.screeningInfo.decoupleHoppings;
    this->decoupleLocalFields_ = cfg.screeningInfo.decoupleLocalFields;
    this->sameLayerOrbitals_.reset();
    if (decoupleHoppings_ || decoupleLocalFields_){
        const arma::uvec orbitalLayer = orbitalLayers();
        if (decoupleHoppings_){
            sameLayerOrbitals_.zeros(orbitalLayer.n_elem, orbitalLayer.n_elem);
            for (arma::uword i = 0; i < orbitalLayer.n_elem; i++){
                for (arma::uword j = 0; j < orbitalLayer.n_elem; j++){
                    sameLayerOrbitals_(i, j) = orbitalLayer(i) == orbitalLayer(j) ? 1 : 0;
                }
            }
        }
    }

    if (screeningMode == "q2d_atomic" && function == "exciton" && this->potential_ != "rpa") {
        throw std::invalid_argument("This screening mode with function = exciton requires potential = rpa.");
    }

    if ((screeningMode == "q2d_atomic" || screeningMode == "q2d_averaged") && mode != "reciprocalspace")
        throw std::invalid_argument("Atomic screening requires reciprocalspace mode.");
    this->invalidateScreeningCaches();
    this->atomicPlaneZ_.reset();
    this->orbitalPlane_.reset();
    this->orbitalHeight_.reset();
    this->formFactor_ = !cfg.screeningInfo.formfactor_file.empty();
    this->formFactorFile_ = cfg.screeningInfo.formfactor_file;
    this->formFactorZtol_ = this->formFactor_ ? cfg.screeningInfo.formfactor_ztol : 0.01;
    this->orbitalSpread_.reset();
    this->channelsReported_ = false;
    if (screeningMode == "q2d_atomic" || screeningMode == "q2d_averaged") this->resolveOrbitalHeights();
    if (this->formFactor_) this->readFormFactor(this->formFactorFile_);
    if (screeningMode == "q2d_atomic" || screeningMode == "q2d_averaged") this->eigvalKStack_.reset();

    if (screeningMode == "q2d_legacy" && this->d_ <= 0.0) {
        throw std::runtime_error("Averaged Q2D screening requires a positive thickness.");
    }

    uint totalvbands = system->fermiLevel + 1;
    uint totalcbands = system->basisdim - totalvbands;

    if (nvalencebands > totalvbands  || nconductionbands > totalcbands){
        std::cout << "Number of included bands cannot be higher than the number of material bands" << std::endl;
        std::cout << "Number of total valence bands = " << totalvbands<< std::endl;
        std::cout << "Number of total conduction bands = " << totalcbands << std::endl;
    
        exit(1);
    }

    if (nvalencebands + nconductionbands > (uint)system->basisdim){
        std::cout << "Error: Number of bands cannot be higher than actual material" << std::endl;
        std::cout << "Total number of bands is " << system->basisdim << std::endl;
        exit(1);
    }

    this->q_ = q;

    this->nvalencebands_ = nvalencebands;
    this->nconductionbands_ = nconductionbands;

    this->Gs_ = gs;

    if (model_has_spin) {
        this->g_s = 1;
    } else {
        this->g_s = 2;
    }

    std::vector<arma::s64> valence, conduction;
    int basisdim = system->basisdim;

    for(int i = 0; i < basisdim; i++){
        if (i <= system->fermiLevel){
            valence.push_back(i);
        }
        else{
            conduction.push_back(i);
        }
    }
    
    this->valencebands_ = arma::ivec(valence);
    this->conductionbands_ = arma::ivec(conduction);

    std::cout << "Creating the coarser BZ mesh... " << std::flush;
    buildAuxiliaryMesh();
    this->nk_aux_ = this->kpoints_aux_.n_rows;

    std::cout << "Done. Number of k points in the coarser BZ mesh: " << nk_aux << "\n" << std::endl;

    this->eigveckStack_  = arma::cx_cube(basisdim, basisdim, nk_aux); // For the dielectric function
    this->eigvalkStack_  = arma::mat(basisdim, nk_aux);

    if (this->mode == "realspace"){
        if (cfg.screeningInfo.function == "exciton"){
            std::cout << "Numerical screening in real space not implemented." << std::endl;
        }
    } else if (this->mode == "reciprocalspace"){
        double radius = this->Gcutoff_;
        this->trunreciprocalLattice_ = system_->truncateReciprocalSupercell(radius);

        uint ngs = this->nGs = this->trunreciprocalLattice_.n_rows;

        if (ngs < (uint) this->nReciprocalVectors) {
            std::cout << "Warning: Number of reciprocal lattice vectors for the screening (" + std::to_string(ngs) + ") may not be less than the number of vectors included for the exciton (" + std::to_string(this->nReciprocalVectors_) + "). Defaulting the exciton G cutoff to the screening G cutoff.\n" << std::endl;
            this->Gc_exciton_ = this->Gcutoff_;
            this->nReciprocalVectors_ = ngs;
        }

        if (cfg.screeningInfo.function == "dielectric" || cfg.screeningInfo.function == "polarizability"){
            if (gs(0) >= ngs || gs(1) >= ngs){
                std::cout << "Error: Index of the reciprocal vector must not be higher than number of reciprocal vectors" << std::endl;
                std::cout << "Number of reciprocal vectors is " << ngs << std::endl;

                exit(1);
            }
        }

        if (cfg.screeningInfo.function == "exciton"){
            int nks = this->ncell*this->ncell;
            if (this->screeningMode_ == "q2d_atomic") {
                this->Chimatrix_.reset();
                this->epsilonmatrix_.reset();
                this->Invepsilonmatrix_.reset();
            }
            else {
                this->Chimatrix_ = arma::cx_cube(ngs, ngs, nks, arma::fill::zeros);
                this->epsilonmatrix_ = arma::cx_cube(ngs, ngs, nks, arma::fill::zeros);
                this->Invepsilonmatrix_ = arma::cx_cube(ngs, ngs, nks, arma::fill::zeros);
            }
        }
    }
}

/**
 * Method to set the screening attributes of an exciton object from a ScreeningConfiguration object and the mode specified.
 * @details Overload of the method to use a configuration object. Based on the parametric method.
 * @param cfg ScreeningConfiguration object from parsed file.
 * @param mode Real space or reciprocal space mode
 * @return void
 */
void ExcitonTB::initializeScreeningAttributes(const ScreeningConfiguration& cfg, const std::string mode){
    
    if (cfg.screeningInfo.screeningMode == "q2d_atomic" || cfg.screeningInfo.screeningMode == "q2d_averaged") this->setMode(mode);
    this->initializeScreeningAttributes(cfg);
    this->setMode(mode);
}

/**
 * Exciton constructor from a SystemConfiguration object and a vector with the bands that form
 * the exciton, as well as the other parameters.
 * @param config SystemConfiguration object from config file.
 * @param ncell Number of unit cells along each axis.
 * @param bands Vector with the indices of the bands that form the exciton.
 * @param parameters Vector with dielectric constants and screening length.
 * @param Q Center-of-mass momentum.
 */
ExcitonTB::ExcitonTB(const SystemConfiguration& config, int ncell, const arma::ivec& bands, 
                     const arma::rowvec& parameters, const arma::rowvec& Q) {

    system_.reset(new SystemTB(config));

    initializeExcitonAttributes(ncell, bands, parameters, Q);

    if (bands.n_elem > excitonbasisdim){
        std::cout << "Error: Number of bands cannot be higher than actual material bands" << endl;
        exit(1);
    }

    // arma::ivec is implemented with typedef s64
    std::vector<arma::s64> valence, conduction;
    for(arma::uword i = 0; i < bands.n_elem; i++){
        if (bands(i) <= 0){
            valence.push_back(bands(i) + system->fermiLevel);
        }
        else{
            conduction.push_back(bands(i) + system->fermiLevel);
        }
    }
    this->valenceBands_ = arma::ivec(valence);
    this->conductionBands_ = arma::ivec(conduction);
    this->bandList_ = arma::conv_to<arma::uvec>::from(arma::join_cols(valenceBands, conductionBands));
};


/**
 * Exciton constructor from a SystemConfiguration object. One specifies the number of valence and conduction
 * bands, as well as the other parameters.
 * @param config SystemConfiguration object from config file.
 * @param ncell Number of unit cells along each axis.
 * @param nbands Number of bands (same number for both valence and conduction) that form the exciton.
 * @param nrmbands Number of bands to be removed with respect to the Fermi level. 
 * @param parameters Vector with dielectric constants and screening length.
 * @param Q Center-of-mass momentum.
 */
ExcitonTB::ExcitonTB(const SystemConfiguration& config, int ncell, int nbands, int nrmbands, 
                     const arma::rowvec& parameters, const arma::rowvec& Q) : 
                     ExcitonTB(config, ncell, {}, parameters, Q){
    
    if (2*nbands > system->basisdim){
        std::cout << "Error: Number of bands cannot be higher than actual material bands" << endl;
        exit(1);
    }

    int fermiLevel = system->fermiLevel;
    this->valenceBands_ = arma::regspace<arma::ivec>(fermiLevel - nbands - nrmbands + 1, 
                                                     fermiLevel - nrmbands);
    this->conductionBands_ = arma::regspace<arma::ivec>(fermiLevel + 1 + nrmbands, 
                                                        fermiLevel + nbands + nrmbands);
    this->bands_ = arma::join_cols(valenceBands, conductionBands) - fermiLevel;
    this->bandList_ = arma::conv_to<arma::uvec>::from(arma::join_cols(valenceBands, conductionBands));
};

/**
 * Exciton constructor from a SystemConfiguration object and a vector with the bands that form
 * the exciton, as well as the other parameters.
 * @param config SystemConfiguration object from config file.
 * @param ncell Number of unit cells along each axis.
 * @param bands Vector with the indices of the bands that form the exciton.
 * @param parameters Vector with dielectric constants and screening length.
 * @param Q Center-of-mass momentum.
 */
ExcitonTB::ExcitonTB(const SystemConfiguration& config, int ncell, int nbands, int nrmbands,
                     const arma::rowvec& parameters, const arma::rowvec& Q, const uint ncell_aux, const uint nvbands, const uint ncbands, const double Gcutoff, const double Gc_exciton, const double d, const bool spin, const bool isotropic) : ExcitonTB(config, ncell, {}, parameters, Q)
{
    if (2 * nbands > system->basisdim)
    {
        std::cout << "Error: Number of bands cannot be higher than actual material bands" << endl;
        exit(1);
    }

    int fermiLevel = system->fermiLevel;
    this->valenceBands_ = arma::regspace<arma::ivec>(fermiLevel - nbands - nrmbands + 1,
                                                     fermiLevel - nrmbands);
    this->conductionBands_ = arma::regspace<arma::ivec>(fermiLevel + 1 + nrmbands,
                                                        fermiLevel + nbands + nrmbands);
    this->bands_ = arma::join_cols(valenceBands, conductionBands) - fermiLevel;
    this->bandList_ = arma::conv_to<arma::uvec>::from(arma::join_cols(valenceBands, conductionBands));
    this->Gcutoff_ = Gcutoff;
    this->Gc_exciton_ = Gc_exciton;
    this->mode_ = "reciprocalspace";
    this->nReciprocalVectors_ = system_->truncateReciprocalSupercell(this->Gc_exciton_).n_rows;
    this->trunreciprocalLattice_ = system_->truncateReciprocalSupercell(this->Gcutoff_);
    this->isscreeningset = true;
    
    if (this->nReciprocalVectors_ > (int) this->trunreciprocalLattice_.n_rows) {
        std::cout << "Warning: Number of reciprocal lattice vectors for the exciton (" + std::to_string(this->nReciprocalVectors_) + ") may not exceed the number of vectors included in the screening (" + std::to_string(this->trunreciprocalLattice_.n_rows) + "). Defaulting the exciton G cutoff to the screening G cutoff." << std::endl;
        this->Gc_exciton_ = this->Gcutoff_;
    }

    uint totalvbands = system->fermiLevel + 1;
    uint totalcbands = (uint)system->basisdim - totalvbands;

    if (nvbands > totalvbands  || ncbands > totalcbands){
        std::cout << "Number of included bands cannot be higher than the number of material bands" << std::endl;
        std::cout << "Number of total valence bands = " << totalvbands<< std::endl;
        std::cout << "Number of total conduction bands = " << totalcbands << std::endl;
    
        exit(1);
    }

    if (nvbands + ncbands > (uint)system->basisdim){
        std::cout << "Error: Number of bands cannot be higher than actual material" << std::endl;
        std::cout << "Total number of bands is " << system->basisdim << std::endl;
        exit(1);
    }

    this->nvalencebands_ = nvbands;
    invalidateScreeningCaches();
    this->nconductionbands_ = ncbands;
    invalidateScreeningCaches();

    if (spin) {
        this->g_s = 1;
    } else {
        this->g_s = 2;
    }

    this->isotropic_ = isotropic;
    this->d_ = d;

    uint basisdim = system_->basisdim;
    this->ncell_aux_ = ncell_aux;
    uint nk_aux = pow(ncell_aux, 2);
    this->nk_aux_ = nk_aux; 
    this->eigveckStack_  = arma::cx_cube(basisdim, basisdim, nk_aux); // For the dielectric function
    this->eigvalkStack_  = arma::mat(basisdim, nk_aux);
};

/**
 * Exciton constructor from SystemConfiguration and ExcitonConfiguration.
 * @param config SystemConfiguration object.
 * @param excitonConfig ExcitonConfiguration object.
 */ 
ExcitonTB::ExcitonTB(const SystemConfiguration& config, const ExcitonConfiguration& excitonConfig){

    system_.reset(new SystemTB(config));
    initializeExcitonAttributes(excitonConfig);
}

/**
 * Exciton constructor from SystemConfiguration, ScreeningConfiguration and ExcitonConfiguration.
 * @param config SystemConfiguration object.
 * @param excitonConfig ExcitonConfiguration object.
 * @param screeningConfig ExcitonConfiguration object.
 */ 
ExcitonTB::ExcitonTB(const SystemConfiguration& config, const ExcitonConfiguration& excitonConfig, const ScreeningConfiguration& screeningConfig){

    system_.reset(new SystemTB(config));
    initializeExcitonAttributes(excitonConfig);
    initializeScreeningAttributes(screeningConfig, excitonConfig.excitonInfo.mode);
}

ExcitonTB::ExcitonTB(std::shared_ptr<SystemTB> sys, int ncell, const arma::ivec& bands, 
                     const arma::rowvec& parameters, const arma::rowvec& Q){

    
    system_ = sys;
    initializeExcitonAttributes(ncell, bands, parameters, Q);

    if ((int) bands.n_elem > system->basisdim){
        std::cout << "Error: Number of bands cannot be higher than actual material bands" << std::endl;
        exit(1);
    }

    // arma::ivec is implemented with typedef s64
    std::vector<arma::s64> valence, conduction;
    for(uint i = 0; i < bands.n_elem; i++){
        if (bands(i) <= 0){
            valence.push_back(bands(i) + system->fermiLevel);
        }
        else{
            conduction.push_back(bands(i) + system->fermiLevel);
        }
    }
    this->valenceBands_ = arma::ivec(valence);
    this->conductionBands_ = arma::ivec(conduction);
    this->bandList_ = arma::conv_to<arma::uvec>::from(arma::join_cols(valenceBands, conductionBands));
};

/**
 * Exciton constructor from an already initialized System object, and all the exciton parameters.
 * @param system System object where excitons are computed.
 * @param ncell Number of unit cells along each axis.
 * @param nbands Number of bands (same for valence and conduction) that form the exciton.
 * @param nrmbands Number of bands to be removed with respect to the Fermi level. 
 * @param parameters Dielectric constant and screening length.
 * @param Q Center-of-mass momentum of the exciton.
 */
ExcitonTB::ExcitonTB(std::shared_ptr<SystemTB> sys, int ncell, int nbands, int nrmbands, 
                     const arma::rowvec& parameters, const arma::rowvec& Q) : 
                     ExcitonTB(sys, ncell, {}, parameters, Q) {
    
    if (2*nbands > system->basisdim){
        std::cout << "Error: Number of bands cannot be higher than actual material bands" << endl;
        exit(1);
    }

    int fermiLevel = system->fermiLevel;
    this->valenceBands_ = arma::regspace<arma::ivec>(fermiLevel - nbands - nrmbands + 1, 
                                                     fermiLevel - nrmbands);
    this->conductionBands_ = arma::regspace<arma::ivec>(fermiLevel + 1 + nrmbands, 
                                                        fermiLevel + nbands + nrmbands);
    this->bands_ = arma::join_cols(valenceBands, conductionBands) - fermiLevel;
    this->bandList_ = arma::conv_to<arma::uvec>::from(arma::join_cols(valenceBands, conductionBands));
};

/** 
 * Exciton destructor.
 * @details Used mainly for debugging; the message should be removed at some point.
 */
// ExcitonTB::~ExcitonTB(){};


/* ------------------------------ Setters ------------------------------ */

/**
 * Method to set the parameters of the Keldysh potential, namely the environmental
 * dielectric constants and the effective screening lengths.
 * @param parameters Vector with 3 to 5 parameters: '{eps_m, eps_s, r0[, ry[, rz]]}'.
 * @return void
 */
void ExcitonTB::setParameters(const arma::rowvec& parameters) {
    if (parameters.n_elem < 3) {
        std::cout << "parameters array must be at least 3D (eps_m, eps_s, r0)" << std::endl;
        return;
    }

    eps_m_ = parameters(0);
    eps_s_ = parameters(1);
    r0_    = parameters(2);

    // Set ry
    if (parameters.n_elem >= 4) {
        ry_ = parameters(3);
    } else {
        ry_ = r0_;
    }

    // Set rz
    if (parameters.n_elem >= 5) {
        rz_ = parameters(4);
    } else {
        rz_ = 0.5 * (r0_ + ry_);
    }
}


/**
 * Sets the parameters of the Keldysh potential.
 * @param eps_m Dielectric constant of embedding medium.
 * @param eps_s Dielectric constant of substrate.
 * @param r0 Effective screeening length.
 * @return void 
 */
void ExcitonTB::setParameters(double eps_m, double eps_s, double r0, double ry, double rz){
    eps_m_ = eps_m;
    eps_s_ = eps_s;
    r0_    = r0;

    // Set ry
    if (ry != 0) {
        ry_ = ry;
    } else {
        ry_ = r0;
    }

    // Set rz
    if (rz != 0) {
        rz_ = rz;
    } else {
        rz_ = 0.5 * (r0 + ry);
    }
}

/**
 * Sets the gauge used for the Bloch basis, either 'lattice' or 'atomic'.
 * @param gauge Gause to be used, default to 'lattice'.
 * @return void
 */
void ExcitonTB::setGauge(std::string gauge){
    if(gauge != "lattice" && gauge != "atomic"){
        throw std::invalid_argument("setGauge(): gauge must be either lattice or atomic");
    }
    this->gauge_ = gauge;
    invalidateScreeningCaches();
}

/**
 * Sets the number of valence bands included in the computation of the screening.
 * @param nvbands
 * @return void
 */
void ExcitonTB::setValenceBands(int nvbands){
    if(nvbands <= 0){
        throw std::invalid_argument("setValenceBands(): number of valence bands must be a positive integer");
    }
    this->nvalencebands_ = nvbands;
    invalidateScreeningCaches();
}

/**
 * Sets the number of conduction bands included in the computation of the screening.
 * @param ncbands
 * @return void
 */
void ExcitonTB::setConductionBands(int ncbands){
    if(ncbands <= 0){
        throw std::invalid_argument("setConductionBands(): number of valence bands must be a positive integer");
    }
    this->nconductionbands_ = ncbands;
    invalidateScreeningCaches();
}

/**
 * Sets the type of calculation used to obtain the exciton spectrum. It can be 'realspace' (default) 
 * or 'reciprocalspace'.
 * @param mode Calculation model.
 * @return void 
 */
void ExcitonTB::setMode(std::string mode){
    if(mode != "realspace" && mode != "reciprocalspace"){
        throw std::invalid_argument("setMode(): mode must be either realspace or reciprocalspace");
    }

    if (mode == "reciprocalspace" && this->trunreciprocalLattice_.is_empty()) {
        this->trunreciprocalLattice_ = this->system->truncateReciprocalSupercell(this->Gcutoff_);
    }

    this->mode_ = mode;
}

/**
 * Sets the regularization distance for the Coulomb potential divergence at r=0.
 * @param regularization Distance in Angstroms.
 * @return void
*/
void ExcitonTB::setRegularization(double regularization){
    this->regularization_ = regularization;
}

/**
 * Sets the cutoff in length for truncation of the reciprocal lattice.
 * @param Gcutoff Cutoof in Angstroms^-1.
 * @return void
*/
void ExcitonTB::setGcutoff(double Gcutoff){
    if(Gcutoff < 0){
        throw std::invalid_argument("setGcutoff(): G cutoff for the screening must be positive");
    }

    uint nGs_aux = this->trunreciprocalLattice_.n_rows;
    arma::mat reciprocalLattice_old = this->trunreciprocalLattice_;

    if (Gcutoff != this->Gcutoff_) {
        this->trunreciprocalLattice_ = this->system->truncateReciprocalSupercell(Gcutoff); // Reset the truncated reciprocal lattice if Gcutoff changes
        this->invalidateScreeningCaches();
    }

    this->Gcutoff_ = Gcutoff;
    uint nGs = this->trunreciprocalLattice_.n_rows;
    this->nGs = nGs;
    this->Gc_exciton_ = Gcutoff;
    this->nReciprocalVectors_ = nGs;
    if (nGs_aux < nGs) {
        this->trunreciprocalLattice_.submat(0, 0, nGs_aux - 1, 2) = reciprocalLattice_old; // When increasing the G cutoff, conserves the order of the G vectors
    }

    std::cout << "Updated reciprocal lattice:" << std::endl;
    printReciprocalLattice();
}

/**
 * Sets the vectors of the real/reciprocal lattice, where the polarizability will be computed at.
 * @details Receives as argument an arma::ivec object.
 * @param indeces_vec Vector containing the two indices.
 * @return void
*/
void ExcitonTB::setVectors(arma::ivec indeces_vec){
    if(indeces_vec(0) < 0 || indeces_vec(1) < 0){
        throw std::invalid_argument("setVectors(arma::ivec): Both vectors must have a positive index");
    }
    this->Gs_ = indeces_vec;
}

/**
 * Sets the vectors of the real/reciprocal lattice, where the polarizability will be computed at.
 * @param index1 Index of the first vector.
 * @param index2 Index of the second vector.
 * @return void
*/
void ExcitonTB::setVectors(int index1, int index2){
    if(index1 < 0 || index2 < 0){
        throw std::invalid_argument("setVectors(int,int): Both vectors must have a positive index");
    }
    setVectors(arma::ivec({index1, index2}));
}

/**
 * Sets the potential for the direct interaction matrix elements.
 * @param potential Type of potential to be used.
 * @return void 
 */
void ExcitonTB::setPotential(std::string potential){
    if(potential != "keldysh" && potential != "coulomb" && potential != "rpa"){
        throw std::invalid_argument("setPotential(): potential must be either keldysh, coulomb or rpa");
    }

    this->potential_ = potential;
}

/**
 * Sets the exchange potential for the exchange interaction matrix elements.
 * @param potential Type of potential to be used.
 * @return void 
 */
void ExcitonTB::setExchangePotential(std::string potential){
    if(potential != "keldysh" && potential != "coulomb" && potential != "ccoulomb" && potential != "rpa"){
        throw std::invalid_argument("setExchangePotential(): potential must be either keldysh, coulomb, ccoulomb or rpa");
    }

    this->exchangePotential_ = potential;
}

/**
 * Sets the matrix that stores the q points at which we compute the dielectric matrix.
 * @param q_points Matrix storing the q points.
 * @return void
 */
void ExcitonTB::setq_points_list(arma::mat q_points)
{
    if (this->qpoints_list_.is_empty()) {
        this->qpoints_list_.set_size(q_points.n_rows, q_points.n_cols);
    }
    
    this->qpoints_list_ = q_points;
    this->invalidateScreeningCaches();
}

/**
 * Sets the percentage for regularization radius q0 for reciprocal space calculation of the exciton
 * @param percentage
 * @return void
*/
void ExcitonTB::setPercentage(double percentage){
    this->percentage_ = percentage;
    invalidateScreeningCaches();
}

/**
 * Sets the bandtracking flag.
 * @bool bandTracking.
 * @return void
 */
void ExcitonTB::setBandTracking(bool bandTracking){
    bandTracking_ = bandTracking;
}
void ExcitonTB::setBandTrackingThreshold(double threshold){
    bandTrackingThreshold_ = threshold;
}
/*---------------------------------------- Potentials ----------------------------------------*/

/** 
 * Purpose: Compute Struve function H0(x).
 * Source: http://jean-pierre.moreau.pagesperso-orange.fr/Cplus/mstvh0_cpp.txt 
 * @param X x --- Argument of H0(x) ( x ò 0 )
 * @param SH0 SH0 --- H0(x). The return value is written to the direction of the pointer.
*/
void ExcitonTB::STVH0(double X, double *SH0) {
    double A0,BY0,P0,Q0,R,S,T,T2,TA0;
	int K, KM;

        S=1.0;
        R=1.0;
        if (X <= 20.0) {
           A0=2.0*X/PI;
           for (K=1; K<61; K++) {
              R=-R*X/(2.0*K+1.0)*X/(2.0*K+1.0);
              S=S+R;
              if (fabs(R) < fabs(S)*1.0e-12) goto e15;
           }
    e15:       *SH0=A0*S;
        }
        else {
           KM=int(0.5*(X+1.0));
           if (X >= 50.0) KM=25;
           for (K=1; K<=KM; K++) {
              R=-R*pow((2.0*K-1.0)/X,2);
              S=S+R;
              if (fabs(R) < fabs(S)*1.0e-12) goto e25;
           }
    e25:       T=4.0/X;
           T2=T*T;
           P0=((((-.37043e-5*T2+.173565e-4)*T2-.487613e-4)*T2+.17343e-3)*T2-0.1753062e-2)*T2+.3989422793;
           Q0=T*(((((.32312e-5*T2-0.142078e-4)*T2+0.342468e-4)*T2-0.869791e-4)*T2+0.4564324e-3)*T2-0.0124669441);
           TA0=X-0.25*PI;
           BY0=2.0/sqrt(X)*(P0*sin(TA0)+Q0*cos(TA0));
           *SH0=2.0/(PI*X)*S+BY0;
        }
}

/** 
 * Calculate value of interaction potential (Keldysh). Units are eV.
 * @details If the distance is zero, then the interaction is renormalized to be V(a) since
 * V(0) is infinite, where a is the lattice parameter. Also, for r > cutoff the interaction is taken to be zero.
 * @param r Distance at which we evaluate the potential.
 * @return Value of Keldysh potential, V(r).
 */
double ExcitonTB::keldysh(arma::rowvec r){
    double cutoff = arma::norm(system->bravaisLattice.row(0)) * cutoff_ + 1E-5;
    double r_norm = arma::norm(r);
    if(r_norm >= 1E-10 && r_norm > cutoff){
        return 0.0;
    }
    return keldyshBare(r);
};

/**
 * Keldysh potential without the interaction cutoff (on-site value regularised as in keldysh()). Units are eV.
 * @details Used where a lattice sum must be converged rather than truncated (hartreeMotifFT).
 * @param r Distance at which we evaluate the potential.
 * @return Value of Keldysh potential, V(r).
 */
double ExcitonTB::keldyshBare(arma::rowvec r){
    double eps_bar = (eps_m + eps_s)/2;
    double SH0;
    arma::rowvec R0 = {r0,ry,rz};
    double R = arma::norm(r/R0);
    double r_norm = arma::norm(r);
    double r0avg = (r0 + ry + rz)/3;
    double potential_value;
    if(r_norm < 1E-10){
        STVH0(regularization/r0, &SH0);
        potential_value = ec/(8E-10*eps0*eps_bar*r0avg)*(SH0 - y0(regularization/r0avg));
    }
    else{
        STVH0(R, &SH0);
        potential_value = ec/(8E-10*eps0*eps_bar*r0avg)*(SH0 - y0(R));
    };

    return potential_value;
};

/**
 * Coulomb potential in real space.
 * @param r Distance at which we evaluate the potential.
 * @param regularization Regularization distance to remove divergence at r=0.
 * @return Value of Coulomb potential, V(r).
 */
double ExcitonTB::coulomb(arma::rowvec r){
    double cutoff = arma::norm(system->bravaisLattice.row(0)) * cutoff_ + 1E-5;
    double R = abs(arma::norm(r));
/*    if (R > cutoff){
        return 0.0;
    }
    return (R != 0) ? ec/(4E-10*PI*eps0*R) : ec*1E10/(4*PI*eps0*regularization);   */ 
    if (R >= 1E-5 && R > 2.5*cutoff){
        return 0.0;
    }
    return coulombBare(r);
}

/**
 * Coulomb potential without the interaction cutoff (on-site value regularised as in coulomb()). Units are eV.
 * @details Used where a lattice sum must be converged rather than truncated (hartreeMotifFT).
 * @param r Distance at which we evaluate the potential.
 * @return Value of Coulomb potential, V(r).
 */
double ExcitonTB::coulombBare(arma::rowvec r){
    double R = abs(arma::norm(r));
    double eps_bar = (eps_m + eps_s)/2;
    double potential_value;
    if(R < 1E-5){
        potential_value =ec/(4E-10*PI*eps0*eps_bar*regularization);
    }
    else{
        potential_value = ec*1E10/(4*PI*eps0*eps_bar*R);   
    };

    return potential_value;
}

/**
 * Hubbard potential in real space.
 * @param r Distance at which we evaluate the potential.
 * @param strength Hubbard U parameter.
 * @return Value of Coulomb potential, V(r).
 */


double ExcitonTB::hubbard(arma::rowvec r){
    double R = abs(arma::norm(r));
    if (R > hubbarddist){
        return 0.0;
    }
    if ((R > 0.0) && (R <= hubbarddist)){
        return hubbardU1;
    }
    return hubbardU;
}

/**
 * Coulomb potential screened by the constant dielectric tensor diag(eps_par, eps_par, eps_perp),
 * e^2/(4 pi eps0 sqrt(eps_par) sqrt(eps_perp rho^2 + eps_par z^2)), in eV. With eps = 1 it is coulomb().
 * @details At r = 0 the regularization distance is taken in-plane, giving e^2/(4 pi eps0 sqrt(eps_par eps_perp) a).
 * @param r Distance at which we evaluate the potential.
 * @return Value of the screened Coulomb potential, V(r).
 */
double ExcitonTB::screenedCoulomb(arma::rowvec r){
    double cutoff = arma::norm(system->bravaisLattice.row(0)) * cutoff_ + 1E-5;
    double R = arma::norm(r);
    if (R > cutoff){
        return 0.0;
    }
    double rho2 = (R != 0) ? r(0)*r(0) + r(1)*r(1) : regularization*regularization;
    double distance = std::sqrt(epsPar_)*std::sqrt(epsPerp_*rho2 + epsPar_*r(2)*r(2));
    return ec/(4E-10*PI*eps0*distance);
}

/**
 * Method to select the potential to be used in the of the exciton calculation.
 * @param potential Potential to be used in the direct term.
 * @return Pointer to function representing the potential.
 */

potptr ExcitonTB::selectPotential(std::string potential){
    if(potential == "keldysh"){
        return &ExcitonTB::keldysh;
    }
    else if(potential == "coulomb"){
        return &ExcitonTB::coulomb;
    }
    else if(potential == "hubbard"){
        return &ExcitonTB::hubbard;
    }
    else{
        throw std::invalid_argument("selectPotential(): potential must be either 'keldysh', 'coulomb' or 'hubbard'");
    }
}

/*---------------------------------------- Fourier transforms ----------------------------------------*/
/**
 * Evaluates the 2D Fourier transform of the Coulomb potential, which is an analytical expression.
 * @param k kpoint where we evaluate the FT.
 * @return 2D Fourier transform of the potential at q, FT[V](q).
 */
double ExcitonTB::coulomb_2D_FT(const arma::rowvec& k) const {

    double potential = 0;
    double eps = 1E-12; //arma::norm(system->reciprocalLattice.row(0))*1E-3/totalCells;

    double knorm = arma::norm(k);
    if (knorm < eps){
        potential = 0;
    }
    else{
        potential = 1/knorm;
    }
    
    potential = potential*ec*1E10/(2*eps0*system->unitCellArea);
    
    return potential;
}  

/**
 * Fourier transform of the Coulomb potential for the dimension of the system, in eV.
 * @details 3D: e^2/(eps0 Omega q.eps.q) with eps = diag(eps_par, eps_par, eps_perp); 2D: coulomb_2D_FT
 * divided by sqrt(eps_par eps_perp), the in-plane transform of the screened 3D potential.
 * At q = 0 it is 0, except the screened 3D head, W00_at_0_.
 * With ewaldSigma_ > 0 it is the long-range part of the Ewald split, erf(r/2 sigma)/r: the 3D kernel times
 * exp(-sigma^2 q.eps.q), the 2D one times erfc(q sigma). ewaldShortRange holds the rest.
 * @param q Momentum transfer.
 * @param screened True for the direct term (coulomb.epsilon), false for the bare exchange.
 * @return FT[V](q).
 */
double ExcitonTB::coulombFT(const arma::rowvec& q, bool screened) const {
    const double par = screened ? epsPar_ : 1, perp = screened ? epsPerp_ : 1;
    if (system->ndim != 3){
        return coulomb_2D_FT(q)/std::sqrt(par*perp)*std::erfc(arma::norm(q)*ewaldSigma_);
    }
    if (arma::norm(q) < 1E-12){
        return screened ? this->W00_at_0_ : 0.0;
    }
    const double qeq = par*(q(0)*q(0) + q(1)*q(1)) + perp*q(2)*q(2);
    return ec*1E10/(eps0*std::abs(system->unitCellArea)*qeq)*std::exp(-ewaldSigma_*ewaldSigma_*qeq);
}

/**
 * Short-range part of the Ewald split of the Coulomb potential between point orbitals, eV.
 * @details 3D: erfc(rho/2 sigma)/(sqrt(det eps) rho), rho = |eps^(-1/2) d|; 2D: erfc(d/2 sigma)/(eps d) with
 * the in-plane d and eps = sqrt(eps_par eps_perp), as the strict 2D kernel ignores z. At d = 0 it is the
 * regularized on-site value of the real-space potential minus the long-range part at 0, so that the sum of
 * both parts is the real-space point-orbital model at every distance.
 * @param d Separation between the orbitals, Angstrom.
 * @param screened True for the direct term (coulomb.epsilon), false for the bare exchange.
 */
double ExcitonTB::ewaldShortPotential(const arma::rowvec& d, bool screened) const {
    const double K = ec*1E10/(4*PI*eps0);  // e^2/(4 pi eps0), eV Angstrom
    const double par = screened ? epsPar_ : 1, perp = screened ? epsPerp_ : 1;
    const double s = ewaldSigma_;
    if (system->ndim == 3){
        const double rho = std::sqrt((d(0)*d(0) + d(1)*d(1))/par + d(2)*d(2)/perp);
        const double det = std::sqrt(par*par*perp);
        if (rho < 1E-10) return K*(1/(std::sqrt(par*perp)*regularization) - 1/(det*s*std::sqrt(PI)));
        return K*std::erfc(rho/(2*s))/(det*rho);
    }
    const double eps = std::sqrt(par*perp), r = std::sqrt(d(0)*d(0) + d(1)*d(1));
    if (r < 1E-10) return K*(1/regularization - 1/(s*std::sqrt(PI)))/eps;
    return K*std::erfc(r/(2*s))/(eps*r);
}

/**
 * Short-range Ewald matrices S_ab(q) = sum_R V_S(tau_a - tau_b + R) exp(-i q.R) between atoms a, b.
 * @details Periodic in q, so the direct term reads them on the BZ mesh. V_S has decayed to 1E-8 of the
 * bare potential at 8 sigma (times the largest eps in 3D), where the lattice sum stops.
 * @param qs Momenta, one per row.
 * @param screened True for the direct term (coulomb.epsilon), false for the bare exchange.
 * @return Cube (natoms, natoms, nq).
 */
arma::cx_cube ExcitonTB::ewaldShortRange(const arma::mat& qs, bool screened) const {
    const int natoms = system->natoms;
    const double stretch = system->ndim == 3 && screened ? std::sqrt(std::max(epsPar_, epsPerp_)) : 1;
    const arma::mat cells = bondCells(8*ewaldSigma_*stretch);

    arma::mat V(cells.n_rows, natoms*natoms);
    for (arma::uword iR = 0; iR < cells.n_rows; iR++){
        for (int a = 0; a < natoms; a++){
            for (int b = 0; b < natoms; b++){
                const arma::rowvec d = system->motif.row(a).subvec(0, 2) - system->motif.row(b).subvec(0, 2) + cells.row(iR);
                V(iR, a + natoms*b) = ewaldShortPotential(d, screened);
            }
        }
    }
    const arma::cx_mat phases = arma::exp(std::complex<double>(0, -1)*(qs*cells.t()));
    const arma::cx_mat S = (phases*V).st();
    return arma::cx_cube(S.memptr(), natoms, natoms, qs.n_rows);
}

/**
 * Ewald split of the k-space Coulomb kernel, set up for the direct term (potential coulomb) and the
 * Coulomb exchange (coulomb, ccoulomb).
 * @details The images k - k' + G outside the exciton cutoff are dropped, so sigma is chosen for the
 * long-range part to be 1E-7 of the bare kernel there; with gcutoff 0 at half the shortest G. The sum of
 * both parts then converges in gcutoff to the real-space point-orbital model, on-site value e^2/(4 pi eps0 a)
 * with a the regularization, without the real-space interaction cutoff.
 */
void ExcitonTB::initializeEwald(){
    double Gmin = arma::norm(system->reciprocalLattice.row(0));
    for (int j = 1; j < system->ndim; j++) Gmin = std::min(Gmin, arma::norm(system->reciprocalLattice.row(j)));
    this->ewaldSigma_ = 4/(this->Gc_exciton_ > 1E-6 ? this->Gc_exciton_ : Gmin/2);

    this->orbitalAtom_.set_size(system->basisdim);
    for (int a = 0, it = 0; a < system->natoms; a++){
        for (arma::uword o = 0; o < system->orbitals(system->motif.row(a)(3)); o++) orbitalAtom_(it++) = a;
    }
    // formfactor.file: same-centre orbital pairs (in-plane centre for the strict 2D kernel) interact as Gaussians of
    // variance tr(s)/3 (3D) or (s_xx + s_yy)/2 (2D), not via the regularization. With a screening file it is that
    // file's key, and the exciton-file one is ignored.
    onsiteGroup_.reset(); onsiteClusters_.clear(); onsiteDelta_.clear();
    const std::string spreads = this->isscreeningset ? formFactorFile_ : spreadFile_;
    if (!spreads.empty()){
        const arma::mat s = readOrbitalSpreads(spreads, "formfactor.file");
        const bool bulk = system->ndim == 3;
        const arma::vec sigma2 = bulk ? arma::vec(arma::mean(s, 1)) : arma::vec(0.5*(s.col(0) + s.col(1)));
        const double K = ec*1E10/(4*PI*eps0), shape = bulk ? std::sqrt(2/PI) : std::sqrt(PI/2);
        const arma::uword norb = system->basisdim;
        arma::mat centre(norb, 3);
        for (arma::uword i = 0; i < norb; i++){
            centre.row(i) = system->motif.row(orbitalAtom_(i)).subvec(0, 2);
            if (!bulk) centre(i, 2) = 0;
        }
        std::vector<arma::rowvec> centres; std::vector<double> groupSigma2; std::vector<arma::uword> groupCentre;
        onsiteGroup_.set_size(norb);
        for (arma::uword i = 0; i < norb; i++){
            arma::uword c = 0;
            while (c < centres.size() && arma::norm(centres[c] - centre.row(i)) > 1E-6) c++;
            if (c == centres.size()) centres.push_back(centre.row(i));
            arma::uword g = 0;
            while (g < groupSigma2.size() && !(groupCentre[g] == c && std::abs(groupSigma2[g] - sigma2(i)) <= 1E-10*sigma2(i))) g++;
            if (g == groupSigma2.size()){ groupSigma2.push_back(sigma2(i)); groupCentre.push_back(c); }
            onsiteGroup_(i) = g;
        }
        for (arma::uword c = 0; c < centres.size(); c++){
            const arma::uvec groups = arma::find(arma::uvec(groupCentre) == c);
            arma::mat delta(groups.n_elem, groups.n_elem);
            for (arma::uword x = 0; x < groups.n_elem; x++){
                for (arma::uword y = 0; y < groups.n_elem; y++){
                    const double variance = groupSigma2[groups(x)] + groupSigma2[groups(y)];
                    if (variance <= 0) throw std::invalid_argument("formfactor.file: zero spread for an orbital pair at one centre.");
                    delta(x, y) = K*(shape/std::sqrt(variance) - 1/regularization);
                }
            }
            onsiteClusters_.push_back(groups);
            onsiteDelta_.push_back(delta);
        }
        std::cout << "On-site Coulomb from orbital spreads (" << spreads << "): " << groupSigma2.size()
                  << " groups at " << centres.size() << " centres" << std::endl;
    }
    if (this->potential_ == "coulomb") this->ewaldShortDirect_ = ewaldShortRange(system->meshBZ, true);
    if (this->exchange && (this->exchangePotential_ == "coulomb" || this->exchangePotential_ == "ccoulomb"))
        this->ewaldShortExchange_ = ewaldShortRange(this->Q, false).slice(0);
    std::cout << "Ewald split of the Coulomb kernel: sigma = " << ewaldSigma_ << " Angstrom" << std::endl;
}

/**
 * Remote-band screening of the ccoulomb exchange: the q -> 0 head of the polarizability of every band pair
 * except the BSE pairs (v and c both in the window), from the same point-orbital densities as the exchange.
 * @details 3D: eps_ii = 1 - v(q) P(q) along x, y, z, giving eps_par = (eps_xx + eps_yy)/2 and eps_perp = eps_zz.
 * 2D: eps(q) = 1 + r0 q, r0 averaged over x and y. lambda is the nearest-neighbour distance.
 */
void ExcitonTB::computeRemoteScreening(){
    const double dq = 1E-4;
    const int ndir = system->ndim == 3 ? 3 : 2, nbands = system->basisdim, fermi = system->fermiLevel;
    const arma::uword nk = system->meshBZ.n_rows;
    const arma::mat tau = arma::conv_to<arma::mat>::from(system->motif.cols(0, 2)).rows(orbitalAtom_);
    std::vector<bool> inWindowV(nbands, false), inWindowC(nbands, false);
    for (arma::sword v : valenceBands) inWindowV[v] = true;
    for (arma::sword c : conductionBands) inWindowC[c] = true;

    arma::vec P(ndir, arma::fill::zeros);
    for (arma::uword ik = 0; ik < nk; ik++){
        arma::rowvec k = system->meshBZ.row(ik);
        arma::vec Ek; arma::cx_mat Uk;
        system_->solveBands(k, Ek, Uk);
        applyScissor(Ek);
        for (int dir = 0; dir < ndir; dir++){
            arma::rowvec q(3, arma::fill::zeros); q(dir) = dq;
            arma::rowvec kq = k + q;
            arma::vec Ekq; arma::cx_mat Ukq;
            system_->solveBands(kq, Ekq, Ukq);
            applyScissor(Ekq);
            // rho(n at k+q, m at k) = sum_alpha conj(U_k+q) U_k exp(i q.tau), lattice gauge
            const arma::cx_mat rho = Ukq.t()*(Uk.each_col() % arma::exp(std::complex<double>(0, 1)*(tau*q.t())));
            for (int v = 0; v <= fermi; v++){
                for (int c = fermi + 1; c < nbands; c++){
                    if (inWindowV[v] && inWindowC[c]) continue;
                    P(dir) += std::norm(rho(c, v))/(Ek(v) - Ekq(c)) + std::norm(rho(v, c))/(Ekq(v) - Ek(c));
                }
            }
        }
    }
    P *= static_cast<double>(this->g_s)/nk;

    if (system->ndim == 3){
        const arma::vec eps = 1 - ec*1E10/(eps0*std::abs(system->unitCellArea)*dq*dq)*P;
        this->epsOutPar_ = (eps(0) + eps(1))/2;
        this->epsOutPerp_ = eps(2);
    } else {
        this->r0Out_ = -arma::mean(P)*coulomb_2D_FT(arma::rowvec{dq, 0, 0})/dq;
    }

    const arma::mat cells = bondCells(4*arma::norm(system->bravaisLattice.row(0)));
    double nearest = 1E10;
    for (arma::uword iR = 0; iR < cells.n_rows; iR++){
        for (int a = 0; a < system->natoms; a++){
            for (int b = 0; b < system->natoms; b++){
                const double d = arma::norm(system->motif.row(a).subvec(0, 2) - system->motif.row(b).subvec(0, 2) + cells.row(iR));
                if (d > 1E-8) nearest = std::min(nearest, d);
            }
        }
    }
    this->lambdaOut_ = nearest;
    std::cout << "ccoulomb remote-band screening: ";
    if (system->ndim == 3) std::cout << "eps_par = " << epsOutPar_ << ", eps_perp = " << epsOutPerp_;
    else std::cout << "r0 = " << r0Out_ << " Angstrom";
    std::cout << ", lambda = " << lambdaOut_ << " Angstrom (g_s = " << this->g_s << ")" << std::endl;
}

/**
 * Remote-band screening subtracted from the bare exchange: W_out(q) = v(q) - [v(q) - v_out(q)]/(1 + q^2 lambda^2),
 * with v_out = e^2/(eps0 Omega q.eps_out.q) in 3D and v_2D/(1 + r0 q) in 2D. Screened at long range, bare
 * below lambda; the subtracted part decays as 1/q^3 or faster and is finite at r = 0, so it needs no Ewald split.
 * @param q Momentum transfer.
 * @return v(q) - W_out(q), eV; 0 at q = 0, which the exchange drops.
 */
double ExcitonTB::constrainedCoulombCorrection(const arma::rowvec& q) const {
    const double qn = arma::norm(q);
    if (qn < 1E-12) return 0.0;
    double removed;
    if (system->ndim == 3){
        const double C = ec*1E10/(eps0*std::abs(system->unitCellArea));
        const double qeq = epsOutPar_*(q(0)*q(0) + q(1)*q(1)) + epsOutPerp_*q(2)*q(2);
        removed = C/(qn*qn) - C/qeq;
    } else {
        removed = coulomb_2D_FT(q)*r0Out_*qn/(1 + r0Out_*qn);
    }
    return removed/(1 + qn*qn*lambdaOut_*lambdaOut_);
}

/**
 * Evaluates the Fourier transform of the Keldysh potential, which is an analytical expression.
 * @param q kpoint where we evaluate the FT.
 * @return Fourier transform of the potential at q, FT[V](q).
 */
double ExcitonTB::keldyshFT(arma::rowvec q) const {

    double potential = 0;
    double eps_bar = (eps_m + eps_s)/2;
    double eps = 10E-12;

    double qnorm = arma::norm(q);

    if (qnorm < eps){
        return this->W00_at_0_;
    }
    else{
        potential = 1/(qnorm*(1 + r0*qnorm));
    }
    
    potential = potential*ec*1E10/(2*eps0*eps_bar*system->unitCellArea);

    return potential;
}

/**
 * Evaluates the RPA potential in reciprocal space.
 * @param q kpoint where we evaluate the FT.
 * @param g index of vector G.
 * @param g2 index of vector G'.
 * @return W_(G,G')(q) matrix element of the screened potential
 */
std::complex<double> ExcitonTB::rpaFT(int g, int g2, arma::rowvec q) const {

    if (this->Invepsilonmatrix_.is_empty()){
        std::cerr << "Inverse of dielectric matrix has not been computed yet. Terminating." << std::endl;
    }

    std::complex<double> potential = 0;
    double eps = 1E-12;
    double qnorm = arma::norm(q);

    if (qnorm < eps && g == 0 && g2 == 0){
        potential = this->W00_at_0_;
    }
    else if ((qnorm < eps && g == 0 && g2 != 0) || (qnorm < eps && g != 0 && g2 == 0))
    {
        potential = 0.0;
    }
    else if (this->screeningMode_ == "q2d_averaged")
    {
        // Wbar already contains both Coulomb factors and both z averages; no sqrt(v) or
        // thickness factor may be applied again.
        int iq = system->findEquivalentPointBZ(q, this->ncell_);
        potential = this->averagedWmatrix_(g, g2, iq);
    }
    else
    {
        int iq = system->findEquivalentPointBZ(q, this->ncell_);
        double vc_average = 1.0;
        double d = this->d_;

        arma::rowvec G = this->trunreciprocalLattice_.row(g);
        arma::rowvec G2 = this->trunreciprocalLattice_.row(g2);
        
        if (d > 1E-4) {                        
            vc_average = 2*std::sqrt(std::exp(-arma::norm(q + G)*d) - 1 + d*arma::norm(q+G))*std::sqrt(std::exp(-arma::norm(q + G2)*d) - 1 + d*arma::norm(q+G2))/(arma::norm(q + G)*arma::norm(q + G2)*d*d);
        }

        potential = vc_average * std::sqrt(coulomb_2D_FT(q + G)) * this->Invepsilonmatrix_.slice(iq).row(g)(g2) * std::sqrt(coulomb_2D_FT(q + G2));
    }

    return potential;
}

void ExcitonTB::invalidateScreeningCaches() {
    this->screeningCache_ = ScreeningCache{};
}

/**
 * Auxiliary (coarser) BZ mesh of ncell_aux x ncell_aux points, used by the screening.
 */
void ExcitonTB::buildAuxiliaryMesh() {
    const int ndim = 2;
    arma::mat kpoints(pow(ncell_aux, ndim), 3);
    arma::mat combinations = system->generateCombinations(ncell_aux, ndim);
    if (ncell_aux % 2 == 1)
    {
        combinations += 1. / 2;
    }

    for (arma::uword i = 0; i < kpoints.n_rows; i++)
    {
        arma::rowvec kpoint = arma::zeros<arma::rowvec>(3);
        for (int j = 0; j < ndim; j++)
        {
            kpoint += (2 * combinations.row(i)(j) - ncell_aux) / (2 * ncell_aux) * system->reciprocalLattice_.row(j);
        }
        kpoints.row(i) = kpoint;
    }
    this->kpoints_aux_ = kpoints;
}

/**
 * Diagonalizes H0 on the auxiliary mesh only if those states are not already stored.
 */
void ExcitonTB::ensureAuxiliaryKStates() {
    const arma::uword basisdim = this->system_->basisdim;
    const arma::uword nk = this->nk_aux_;
    if (this->eigveckStack_.n_rows == basisdim && this->eigveckStack_.n_cols == basisdim &&
        this->eigveckStack_.n_slices == nk && this->eigvalkStack_.n_rows == basisdim &&
        this->eigvalkStack_.n_cols == nk) {
        return;
    }
    diagonalizeAuxiliaryMesh();
}

void ExcitonTB::diagonalizeAuxiliaryMesh() {
    const arma::uword basisdim = this->system_->basisdim;
    const arma::uword nk = this->nk_aux_;
    this->eigveckStack_.set_size(basisdim, basisdim, nk);
    this->eigvalkStack_.set_size(basisdim, nk);
    Progress diagonalization("Diagonalizing H0 at the " + std::to_string(nk) + " k points of the auxiliary screening mesh", nk);
    // Parallel over k points; an exception thrown inside the loop is rethrown after it
    std::exception_ptr failure = nullptr;
    #pragma omp parallel for schedule(dynamic)
    for (arma::uword ik = 0; ik < nk; ik++) {
        try {
            arma::vec eigenvalues(basisdim);
            arma::cx_mat eigenvectors(basisdim, basisdim);
            arma::rowvec k = this->kpoints_aux_.row(ik);
            solveScreeningBands(k, eigenvalues, eigenvectors);
            eigenvectors = this->fixGlobalPhase(eigenvectors);
            this->eigvalkStack_.col(ik) = eigenvalues;
            this->eigveckStack_.slice(ik) = eigenvectors;
        }
        catch (...) {
            #pragma omp critical(xatu_h0_failure)
            {
                if (!failure) {
                    failure = std::current_exception();
                }
            }
        }
        diagonalization.tick();
    }
    if (failure) {
        std::rethrow_exception(failure);
    }
    diagonalization.finish();
    checkDecoupledWindow(this->eigvalkStack_);
}

/**
 * Bands entering the screening polarizability at k.
 * @details Those of H0, or with decouple.hoppings those of the layers with every interlayer
 * element of H(k) and S(k) removed. The BSE always uses the bands of H0.
 */
void ExcitonTB::solveScreeningBands(arma::rowvec& k, arma::vec& eigval, arma::cx_mat& eigvec) const {
    if (decoupleHoppings_){
        system_->solveBands(k, sameLayerOrbitals_, eigval, eigvec);
    }
    else{
        system_->solveBands(k, eigval, eigvec);
    }
    applyScissor(eigval);
}

/**
 * Scissor cut: rigid shift of every band above the Fermi level, applied right after each
 * diagonalization so that the BSE, the screening and every other use of the band energies see
 * the same corrected gap. The eigenvectors are unchanged.
 * @param eigval Eigenvalues of H(k), in ascending order over the full basis.
 */
void ExcitonTB::applyScissor(arma::vec& eigval) const {
    for (arma::uword i = system_->fermiLevel + 1; i < eigval.n_elem; i++){
        eigval(i) += this->scissor_;
    }
}

/**
 * With decouple.hoppings, identical layers make every band degenerate with its copy in the
 * other layer, and eig_sym returns an arbitrary combination of the two. The polarizability is
 * still well defined if both bands of each pair are inside the screening window or both out,
 * so a window edge between degenerate bands is rejected.
 * @param energies Bands (rows) at each auxiliary k point (columns).
 */
void ExcitonTB::checkDecoupledWindow(const arma::mat& energies) const {
    if (!decoupleHoppings_){
        return;
    }
    const double tolerance = 1E-6;
    const int lowest = system_->fermiLevel + 1 - nvalencebands_;
    const int highest = system_->fermiLevel + nconductionbands_;
    for (arma::uword k = 0; k < energies.n_cols; k++){
        const bool lowerEdge = lowest > 0 && energies(lowest, k) - energies(lowest - 1, k) < tolerance;
        const bool upperEdge = highest + 1 < (int)energies.n_rows && energies(highest + 1, k) - energies(highest, k) < tolerance;
        if (lowerEdge || upperEdge){
            throw std::invalid_argument("decouple.hoppings: the screening band window ends inside a degenerate pair "
                                        "of bands. Change valence.bands or conduction.bands so that each pair is "
                                        "entirely inside or outside the window.");
        }
    }
}

/**
 * Routine to compute the lattice Fourier transform with the potential displaced by some
 * vectors of the motif.
 * @param fAtomIndex Index of first atom of the motif.
 * @param sAtomIndex Index of second atom of the motif.
 * @param k kpoint where we evaluate the FT.
 * @param cells Matrix with the unit cells over which we sum to compute the lattice FT.
 * @param potential Pointer to potential function.
 * @return Motif lattice Fourier transform of the Keldysh potential at k.
 */
std::complex<double> ExcitonTB::motifFourierTransform(int fAtomIndex, int sAtomIndex, const arma::rowvec& k, 
                                                      const arma::mat& cells, potptr potential, bool taper){

    std::complex<double> imag(0,1);
    std::complex<double> Vk = 0.0;
    arma::rowvec firstAtom = system->motif.row(fAtomIndex).subvec(0, 2);
    arma::rowvec secondAtom = system->motif.row(sAtomIndex).subvec(0, 2);

    // Truncate on a disc centred on the PAIR separation, |R + t_i - t_j| <= cutoff, not on the cell
    // index R. A point-group operation maps a motif pair onto another pair only up to a lattice vector
    // L (t_i' - t_j' = g(t_i - t_j) + L), and only a pair-centred truncation is invariant under that
    // shift; truncating on |R| (the cell list) as well made the summed region the intersection of two
    // offset discs, which broke the point-group symmetry of the interaction at O(1) -- e.g. C3 in
    // monolayer TMDs, where the Q = 0 exchange then split the bright E' exciton doublets. The cell
    // list must contain this disc for every pair: see interactionCells().
    // With taper = true (used for the Q = 0 EXCHANGE kernel only) the edge is a cosine over the outer half of
    // the cutoff instead of a sharp step. The exchange couples charge-NEUTRAL transition densities, whose
    // monopole and dipole parts cancel in the far-field lattice sum only if every pair sees the same
    // boundary; with a sharp pair-centred edge each pair gains or loses whole lattice points independently,
    // leaving an O(1) remainder that changes erratically with the cutoff (i.e. with ncell): on MoS2 the
    // Q = 0 exchange matrix still differed by 54% between ncell = 60 and 90. Tapered, it is converged to
    // 0.07% by ncell = 45. The direct term is left untapered: its densities are not neutral, its truncation
    // is the long-standing design, and tapering it moved exchange-off MoS2 spectra by 27% at ncell = 30.
    double pairCutoff = arma::norm(system->bravaisLattice.row(0)) * cutoff_ + 1E-5;
    double taperStart = 0.5 * pairCutoff;
    for(int n = 0; n < cells.n_rows; n++){
        arma::rowvec cell = cells.row(n);
        arma::rowvec dist = cell + firstAtom - secondAtom;
        double r = arma::norm(dist);
        if (r > pairCutoff) continue;
        double weight = 1.0;
        if (taper && r > taperStart){
            weight = 0.5*(1. + std::cos(PI*(r - taperStart)/(pairCutoff - taperStart)));
        }
        Vk += weight*(this->*potential)(dist)*std::exp(imag*arma::dot(k, cell));
    }
    Vk /= pow(totalCells, 1);

    return Vk;
}

/**
 * Method to compute the motif FT matrix at a given k vector.
 * @param k k vector where we compute the motif FT.
 * @param cells Matrix of unit cells over which the motif FT is computed.
 * @param potential Pointer to potential function.
 * @return void
 */
arma::cx_mat ExcitonTB::motifFTMatrix(const arma::rowvec& k, const arma::mat& cells, potptr potential, bool taper){
    // Uses hermiticity of V
    int natoms = system->natoms;
    arma::cx_mat motifFT = arma::zeros<arma::cx_mat>(natoms, natoms);

    for(int fAtomIndex = 0; fAtomIndex < natoms; fAtomIndex++){
        for(int sAtomIndex = fAtomIndex; sAtomIndex < natoms; sAtomIndex++){
            motifFT(fAtomIndex, sAtomIndex) = motifFourierTransform(fAtomIndex, sAtomIndex, k, cells, potential, taper);
            motifFT(sAtomIndex, fAtomIndex) = conj(motifFT(fAtomIndex, sAtomIndex));
        }   
    }

    return motifFT;
}

/**
 * Lattice vectors R over which the real-space interaction is summed.
 * @details keldysh() and coulomb() truncate the interaction at the bond cutoff
 * |R + tau_b - tau_a| < r_c, with r_c = cutoff * |a1|. That is the only truncation: a disc
 * centred on atom a is mapped onto itself by the point group, so the lattice sums keep the
 * crystal symmetry. The list therefore holds every R that meets the cutoff for some pair of
 * atoms, |R| < r_c + max |tau_b - tau_a| (in-plane part for 2D), and is not limited to the Born-von Karman supercell
 * (exp(ik.R) is periodic on the k mesh). A disc of diameter 2 r_c at least as large as the
 * shortest supercell vector would count a bond twice, so that case is rejected.
 * @return Cartesian lattice vectors, one per row.
 */
arma::mat ExcitonTB::interactionCells() const {
    const double rc = arma::norm(system->bravaisLattice.row(0)) * cutoff_;

    const arma::mat neighbours = system_->truncateSupercell(5, 1E10);
    arma::vec lengths = arma::sqrt(arma::sum(arma::square(neighbours), 1));
    const double shortest = lengths(arma::find(lengths > 1E-8)).min();
    const int nsupercell = ncell * system->factor;
    if (2*rc >= nsupercell*shortest){
        throw std::invalid_argument("Real-space cutoff r_c = " + std::to_string(rc) + " Angstrom (cutoff " +
            std::to_string(cutoff_) + " |a1|): 2 r_c must be smaller than the shortest supercell vector, " +
            std::to_string(nsupercell*shortest) + " Angstrom, or a bond is counted twice. Lower cutoff below " +
            std::to_string(nsupercell*shortest/(2*arma::norm(system->bravaisLattice.row(0)))) + ".");
    }
    return bondCells(rc);
}

/**
 * Lattice vectors R with |R + tau_b - tau_a| < rc for some pair of atoms (in-plane part for 2D).
 * @param rc Bond length cutoff, Angstrom.
 * @return Cartesian lattice vectors, one per row.
 */
arma::mat ExcitonTB::bondCells(double rc) const {
    // A 2D lattice spans the xy plane, so only the in-plane part of tau_b - tau_a can bring a
    // bond R + tau_b - tau_a inside the cutoff
    const arma::uword components = system->ndim == 2 ? 1 : 2;
    double separation = 0;
    for (int a = 0; a < system->natoms; a++){
        for (int b = 0; b < system->natoms; b++){
            const arma::rowvec bond = system->motif.row(b) - system->motif.row(a);
            separation = std::max(separation, arma::norm(bond.subvec(0, components)));
        }
    }
    const double radius = rc + separation + 1E-4;

    // Centred box of lattice coefficients large enough to hold the whole disc
    int bound = 0;
    for (int j = 0; j < system->ndim; j++){
        bound = std::max(bound, (int)std::ceil(radius*arma::norm(system->reciprocalLattice.row(j))/(2*PI)));
    }
    return system_->truncateSupercell(2*bound + 2, radius);
}

/**
 * Method to compute the motif Fourier transform at several k points at once.
 * @details The potential V(R + t_i - t_j) does not depend on k, so it is tabulated once per cell and motif
 * pair. The real and imaginary parts of the transform at all k points are then two matrix products,
 * cos(k.R) V and sin(k.R) V. Equal to motifFTMatrix for each k point.
 * @param kpts Matrix with the k points as rows.
 * @param cells Matrix of unit cells over which the motif FT is computed.
 * @param potential Pointer to potential function.
 * @param taper Cosine taper over the outer half of the cutoff (see motifFourierTransform).
 * @param out Cube to store the motif FT matrices, one slice per k point.
 * @return void
 */
void ExcitonTB::motifFTStack(const arma::mat& kpts, const arma::mat& cells, potptr potential, bool taper, arma::cx_cube& out){

    int natoms = system->natoms;
    int nk = kpts.n_rows;
    int ncells = cells.n_rows;
    out.set_size(natoms, natoms, nk);

    // Motif pairs (i <= j)
    std::vector<std::pair<int, int>> pairs;
    for(int i = 0; i < natoms; i++){
        for(int j = i; j < natoms; j++){
            pairs.push_back(std::make_pair(i, j));
        }
    }
    int npairs = pairs.size();
    double pairCutoff = arma::norm(system->bravaisLattice.row(0)) * cutoff_ + 1E-5;
    double taperStart = 0.5*pairCutoff;
    double norm = (double)totalCells;

    // Blocks of pairs and k points, so that each table holds at most 2^24 elements
    int blockSize = std::max(1, (1 << 24)/std::max(ncells, 1));

    for(int p0 = 0; p0 < npairs; p0 += blockSize){
        int np = std::min(blockSize, npairs - p0);

        // Potential table, V(n, p) = V(R_n + t_i - t_j)
        arma::mat V(ncells, np);
        #pragma omp parallel for schedule(dynamic)
        for(int p = 0; p < np; p++){
            arma::rowvec firstAtom = system->motif.row(pairs[p0 + p].first).subvec(0, 2);
            arma::rowvec secondAtom = system->motif.row(pairs[p0 + p].second).subvec(0, 2);
            for(int n = 0; n < ncells; n++){
                arma::rowvec dist = cells.row(n) + firstAtom - secondAtom;
                double r = arma::norm(dist);
                if(r > pairCutoff){
                    V(n, p) = 0.0;
                    continue;
                }
                double weight = 1.0;
                if(taper && r > taperStart){
                    weight = 0.5*(1. + std::cos(PI*(r - taperStart)/(pairCutoff - taperStart)));
                }
                V(n, p) = weight*(this->*potential)(dist);
            }
        }

        for(int k0 = 0; k0 < nk; k0 += blockSize){
            int nkb = std::min(blockSize, nk - k0);
            arma::mat phase = kpts.rows(k0, k0 + nkb - 1)*cells.t();
            arma::mat realPart = arma::cos(phase)*V;
            arma::mat imagPart = arma::sin(phase)*V;

            #pragma omp parallel for
            for(int ik = 0; ik < nkb; ik++){
                for(int p = 0; p < np; p++){
                    int i = pairs[p0 + p].first;
                    int j = pairs[p0 + p].second;
                    std::complex<double> value(realPart(ik, p)/norm, imagPart(ik, p)/norm);
                    out(i, j, k0 + ik) = value;
                    // Same convention as motifFTMatrix, also for i = j
                    out(j, i, k0 + ik) = std::conj(value);
                }
            }
        }
    }
}

/**
 * Method to extend the motif Fourier transform matrix to match the dimension of the
 * one-particle basis. 
 * @param motifFT Matrix storing the motif Fourier transform to be extended.
 * @return Extended matrix.
 */
arma::cx_mat ExcitonTB::extendMotifFT(const arma::cx_mat& motifFT){
    arma::cx_mat extendedMFT = arma::zeros<arma::cx_mat>(system->basisdim, system->basisdim);
    int rowIterator = 0;
    int colIterator = 0;
    for(unsigned int atom_index_r = 0; atom_index_r < system->motif.n_rows; atom_index_r++){
        int species_r = system->motif.row(atom_index_r)(3);
        int norbitals_r = system->orbitals(species_r);
        colIterator = 0;
        for(unsigned int atom_index_c = 0; atom_index_c < system->motif.n_rows; atom_index_c++){
            int species_c = system->motif.row(atom_index_c)(3);
            int norbitals_c = system->orbitals(species_c);
            extendedMFT.submat(rowIterator, colIterator, 
                               rowIterator + norbitals_r - 1, colIterator + norbitals_c - 1) = 
                          motifFT(atom_index_r, atom_index_c) * arma::ones(norbitals_r, norbitals_c);
            colIterator += norbitals_c;
        }
        rowIterator += norbitals_r;
    }

    return extendedMFT;
}


/*------------------------------------ Interaction matrix elements ------------------------------------*/

/** 
 * Real space implementation of interaction term, valid for both direct and exchange.
 * To compute the direct term, the expected order is (ck,v'k',c'k',vk).
 * For the exchange term, the order is (ck,v'k',vk,c'k').
 * @param coefsK1 First eigenstate vector.
 * @param coefsK2 Second eigenstate vector.
 * @param coefsK3 Third eigenstate vector.
 * @param coefsK4 Fourth eigenstate vector.
 * @param motifFT Motif Fourier transform.
 * @return Interaction term. 
 */
std::complex<double> ExcitonTB::realSpaceInteractionTerm(const arma::cx_vec& coefsK1, 
                                     const arma::cx_vec& coefsK2,
                                     const arma::cx_vec& coefsK3, 
                                     const arma::cx_vec& coefsK4,
                                     const arma::cx_mat& motifFT){
    
    arma::cx_vec firstCoefArray =  arma::conj(coefsK1) % coefsK3;
    arma::cx_vec secondCoefArray = arma::conj(coefsK2) % coefsK4;
    /* Old implementation; one below should be faster */
    // std::complex<double> term = arma::dot(firstCoefArray, extendMotifFT(motifFT) * secondCoefArray);

    /* Instead of extending the motifFT matrix, reduce the coefs vectors */
    arma::cx_vec reducedFirstCoefArray = arma::zeros<arma::cx_vec>(system->natoms);
    arma::cx_vec reducedSecondCoefArray = arma::zeros<arma::cx_vec>(system->natoms);

    int iterator = 0;
    for(unsigned int atom_index = 0; atom_index < system->motif.n_rows; atom_index++){
        int norbitals = system->orbitals(system->motif.row(atom_index)(3));

        reducedFirstCoefArray(atom_index) = arma::sum(firstCoefArray.subvec(iterator, iterator + norbitals - 1));
        reducedSecondCoefArray(atom_index) = arma::sum(secondCoefArray.subvec(iterator, iterator + norbitals - 1));

        iterator += norbitals;
    }

    std::complex<double> term = arma::dot(reducedFirstCoefArray, motifFT * reducedSecondCoefArray);

    return term;
};

/**
 * Reciprocal space implementation of interaction term, valid for both direct and exchange.
 * @param coefsK Vector of eigenstate |v,k>.
 * @param coefsK2 Vector of eigenstate |v',k'>.
 * @param coefsKQ Vector of eigenstate |c,k+Q>.
 * @param coefsK2Q Vector of eigenstate |c',k'+Q>.
 * @param k kpoint corresponding to k.
 * @param k2 kpoint corresponding to k'.
 * @param kQ kpoint corresponding to k + Q.
 * @param k2Q kpoint corresponding to k' + Q.
 * @param potential Potential used to compute the matrix element (Coulomb, Keldysh or dielectric function within RPA)
 * @param nGs Number of reciprocal vectors included in the sum over G (and G')
 * @return Interaction term.
 */
std::complex<double> ExcitonTB::reciprocalInteractionTerm(const arma::cx_vec& coefsK, 
                                     const arma::cx_vec& coefsK2,
                                     const arma::cx_vec& coefsKQ, 
                                     const arma::cx_vec& coefsK2Q,
                                     const arma::rowvec& k, 
                                     const arma::rowvec& k2,
                                     const arma::rowvec& kQ, 
                                     const arma::rowvec& k2Q,
                                     std::string potential,
                                     int nGs,
                                     bool screened) {
    std::complex<double> Ic, Iv;
    std::complex<double> term = 0;
    arma::mat reciprocalVectors = this->trunreciprocalLattice_;

    arma::rowvec null_vector(3,arma::fill::zeros);

    arma::rowvec k_dif = k - k2;
    arma::rowvec kQ_dif = kQ - k2Q;

    int k_eff_index = system_->findEquivalentPointBZ(k_dif, ncell);
    int kQ_eff_index = system_->findEquivalentPointBZ(kQ_dif, ncell);
    arma::rowvec k_eff = system_->meshBZ.row(k_eff_index);
    arma::rowvec kQ_eff = system_->meshBZ.row(kQ_eff_index);

    arma::rowvec g = k_dif - k_eff;

    // If the Gcutoff for the exciton is 0, then only G=G'=0 and G=G'=g enter in the sum, and there is no shift G->G-g and G'->G'-g in the sum, as there is no sum    
    if (this->Gc_exciton_ < 1E-6){        
        g = null_vector;
    }

    if (potential == "coulomb" || potential == "ccoulomb" || potential == "keldysh"){
        double weight;
        for (arma::uword ig : transferImages(k_dif, weight)){
            arma::rowvec G = imageGVectors_.row(ig);

            Ic = blochCoherenceFactor(coefsK2Q, coefsKQ, kQ, k2Q, G);
            Iv = blochCoherenceFactor(coefsK2, coefsK, k, k2, G);

            double V = potential == "keldysh" ? this->keldyshFT(k - k2 + G) : this->coulombFT(k - k2 + G, screened);
            if (potential == "ccoulomb") V -= this->constrainedCoulombCorrection(k - k2 + G);
            term += weight*conj(Ic)*V*Iv;
        }
        if (potential != "keldysh"){
            // Short-range Ewald part: conj(A_a) S_ab B_b, with the coherence factors summed per atom without phases
            arma::cx_vec A(system->natoms, arma::fill::zeros), B(system->natoms, arma::fill::zeros);
            for (arma::uword i = 0; i < orbitalAtom_.n_elem; i++){
                A(orbitalAtom_(i)) += std::conj(coefsK2Q(i))*coefsKQ(i);  // as blochCoherenceFactor, conj(c1) c2
                B(orbitalAtom_(i)) += std::conj(coefsK2(i))*coefsK(i);
            }
            const arma::cx_mat& S = screened ? ewaldShortDirect_.slice(k_eff_index) : ewaldShortExchange_;
            term += arma::cdot(A, S*B);
            // The 2D direct term drops the q = 0 Fourier component (coulomb_2D_FT(0) = 0): drop its short-range
            // share, 4 sqrt(pi) sigma e^2/(4 pi eps0 eps A), too. In the exchange sum(A) = sum(B) = 0 at Q = 0.
            if (!onsiteDelta_.empty()){
                // Spread-based on-site value, replacing the regularized one held by S at d = 0
                arma::cx_vec Ag(onsiteGroup_.max() + 1, arma::fill::zeros), Bg(onsiteGroup_.max() + 1, arma::fill::zeros);
                for (arma::uword i = 0; i < onsiteGroup_.n_elem; i++){
                    Ag(onsiteGroup_(i)) += std::conj(coefsK2Q(i))*coefsKQ(i);
                    Bg(onsiteGroup_(i)) += std::conj(coefsK2(i))*coefsK(i);
                }
                const double scale = screened ? 1/std::sqrt(epsPar_*epsPerp_) : 1;
                for (std::size_t c = 0; c < onsiteClusters_.size(); c++){
                    const arma::uvec& g = onsiteClusters_[c];
                    term += scale*arma::cdot(arma::cx_vec(Ag(g)), onsiteDelta_[c]*arma::cx_vec(Bg(g)));
                }
            }
            if (screened && system->ndim != 3 && arma::norm(k_eff) < 1E-10){
                term -= ec*1E10/(4*PI*eps0)*4*std::sqrt(PI)*ewaldSigma_/(std::sqrt(epsPar_*epsPerp_)*system->unitCellArea)
                        *std::conj(arma::sum(A))*arma::sum(B);
            }
        }
    } else if (potential == "rpa"){
        // rpaFT() takes G,G'-only interactions. q2d_atomic stores W with composite
        // (G,plane) indices and needs a z-resolved density contraction.
        if (this->screeningMode_ == "q2d_atomic") {
            return this->atomicRPAInteractionTerm(coefsK, coefsK2, coefsKQ, coefsK2Q, k, k2, kQ, k2Q, nGs);
        }

        for(int ig = 0; ig < nGs; ig++){
            
            auto G = reciprocalVectors.row(ig) - g;
            
            for(int ig2 = 0; ig2 < nGs; ig2++){

                auto G2 = reciprocalVectors.row(ig2) - g;

                Ic = blochCoherenceFactor(coefsK2Q, coefsKQ, kQ, k2Q, G);
                Iv = blochCoherenceFactor(coefsK2, coefsK, k, k2, G2);

                term += conj(Ic)*this->rpaFT(ig, ig2, k_eff)*Iv;
            }
        }       
    } else {
        std::cout << "Potential not valid" << std::endl;
        exit(1);
    }

    return term/((std::complex<double>)totalCells);
};

/**
 * Images q + G of a momentum transfer inside the exciton cutoff, |q + G| < Gc.
 * @details The set depends only on q modulo G, so the truncation respects the lattice symmetry, unlike
 * a sphere |G| < Gc around an unfolded q. With Gc = 0 it holds the shortest images, averaged if tied.
 * @param q Momentum transfer, k - k' for the direct term and Q for the exchange term.
 * @param weight Weight of each image in the sum.
 * @return Rows of imageGVectors_.
 */
arma::uvec ExcitonTB::transferImages(const arma::rowvec& q, double& weight) const {
    const arma::mat images = imageGVectors_.each_row() + q;
    const arma::vec lengths = arma::sqrt(arma::sum(arma::square(images), 1));
    const double radius = (this->Gc_exciton_ < 1E-6 ? lengths.min() : this->Gc_exciton_) + 1E-5;
    const arma::uvec inside = arma::find(lengths < radius);
    weight = this->Gc_exciton_ < 1E-6 ? 1.0/inside.n_elem : 1.0;
    return inside;
}

/**
 * Calculation of Bloch coherence factors, required to compute the interaction terms in reciprocal space.
 * @param coefs1 Vector of eigenstate |n,k>.
 * @param coefs2 Vector of eigenstate |n',k'>.
 * @param k1 kpoint k.
 * @param k2 kpoint k'.
 * @param G Reciprocal lattice vector used to compute the coherence factor.
 * @return Bloch coherence factor I = <n'k'| e^{-i(q + G).r} |nk> evaluated at G for states |nk>, |n'k'>.
 */
std::complex<double> ExcitonTB::blochCoherenceFactor(const arma::cx_vec& coefs1, const arma::cx_vec& coefs2,
                                                    const arma::rowvec& k1, const arma::rowvec& k2,
                                                    const arma::rowvec& G){

    std::complex<double> imag(0, 1);
    arma::cx_vec coefs = arma::conj(coefs1) % coefs2;
    arma::cx_vec phases = arma::ones<arma::cx_vec>(system->basisdim);

    int index_min = 0;
    int index_max = -1;

    for(int i = 0; i < system->natoms; i++){
        int species = system->motif.row(i)(3);
        arma::rowvec atomPosition = system->motif.row(i).subvec(0, 2); 

        index_max += system->orbitals(species);
        phases.subvec(index_min, index_max) *= exp(-imag*arma::dot(k1 - k2 + G, atomPosition));

        index_min = index_max + 1;
    }

    std::complex<double> factor = arma::dot(coefs, phases);

    return factor;
}


/**
 * Calculation of Bloch coherence factor taking into account the material's finite thickness d
 * @param coefs1 Vector of eigenstate |n,k>.
 * @param coefs2 Vector of eigenstate |n',k'>.
 * @param k1 kpoint k.
 * @param k2 kpoint k'.
 * @param G Reciprocal lattice vector used to compute the coherence factor.
 * @param d 2D material thickness.
 * @return Bloch coherence factor I = <n'k'| e^{-i(q + G).r} |nk> evaluated at G for states |nk>, |n'k'>, for finite thickness.
 */
std::complex<double> ExcitonTB::blochCoherenceFactor(const arma::cx_vec &coefs1, const arma::cx_vec &coefs2,
                                                     const arma::rowvec &k1, const arma::rowvec &k2,
                                                     const arma::rowvec &G, const double d) const {

    std::complex<double> imag(0, 1);
    arma::cx_vec coefs = arma::conj(coefs1) % coefs2;
    arma::cx_vec phases = arma::ones<arma::cx_vec>(system->basisdim);

    int index_min = 0;
    int index_max = -1;

    for (int i = 0; i < system->natoms; i++)
    {
        int species = system->motif.row(i)(3);
        arma::rowvec atomPosition = system->motif.row(i).subvec(0, 2);

        double extra_factor = std::sqrt(2*(1 - exp(-arma::norm(k1 - k2 + G) * d/2) * cosh(arma::norm(k1 - k2 + G) * atomPosition(2)))/(d*arma::norm(k1 - k2 + G)));

        index_max += system->orbitals(species);
        phases.subvec(index_min, index_max) *= extra_factor * exp(-imag * arma::dot(k1 - k2 + G, atomPosition));

        index_min = index_max + 1;
    }

    std::complex<double> factor = arma::dot(coefs, phases);

    return factor;
}

/*------------------------------------ Electron-hole pair basis ------------------------------------*/

/**
 * Method to generate a basis which is a subset of the basis considered for the
 * exciton. Its main purpose is to allow computation of Fermi golden rule between
 * two specified subbasis. 
 * @param bands Band subset of the originally specified for the exciton.
 * @return Matrix with the states corresponding to the specified subset.
 */
arma::imat ExcitonTB::specifyBasisSubset(const arma::ivec& bands){

    // Check if given bands vector corresponds to subset of bands
    try{
        for (const auto& band : bands){
            for (const auto& reference_band : bandList){
                if ((band + system->fermiLevel - reference_band) == 0) {
                    continue;
                }
            }
            throw "Error: Given band list must be a subset of the exciton one"; 
        };
    }
    catch (std::string e){
        std::cerr << e;
    };

    std::vector<arma::s64> valence, conduction;
    for(uint i = 0; i < bands.n_elem; i++){
        if (bands(i) <= 0){
            valence.push_back(bands(i) + system->fermiLevel);
        }
        else{
            conduction.push_back(bands(i) + system->fermiLevel);
        }
    }
    arma::ivec valenceBands = arma::ivec(valence);
    arma::ivec conductionBands = arma::ivec(conduction);

    arma::imat states = createBasis(conductionBands, valenceBands);

    return states;
}

/**
 * Criterium to fix the phase of the single-particle eigenstates after diagonalization.
 * @details The prescription is that a fixed weighted sum of the coefficients, sum_i w_i c_i with
 * w_i = exp(2 pi i g i), g = (sqrt(5) - 1)/2, is real and positive. The plain sum used before vanishes for
 * symmetric/antisymmetric orbital combinations (13% of the bands of the hydrogenated-graphene models), and its
 * argument is then rounding noise: the band phase, and with it the exciton coefficients, were not reproducible.
 * The incommensurate weights make an accidental zero non-generic.
 * @return Fixed coefficients.
 */
arma::cx_mat ExcitonTB::fixGlobalPhase(arma::cx_mat& coefs){

    std::complex<double> imag(0, 1);
    const double g = 0.5*(std::sqrt(5.0) - 1.0);
    arma::cx_rowvec w(coefs.n_rows);
    for(arma::uword i = 0; i < coefs.n_rows; i++){
        w(i) = std::exp(2.0*M_PI*imag*g*(double)i);
    }
    arma::cx_rowvec sums = w * coefs;
    for(int j = 0; j < sums.n_elem; j++){
        double phase = arg(sums(j));
        coefs.col(j) *= exp(-imag*phase);
    }

    return coefs;
}

/*------------------------------------ Initializers ------------------------------------*/

/**
 * Method to initialize the motif Fourier transform for all possible motif combination 
 * at a given kpoint.
 * @param i Index of kpoint.
 * @param cells Matrix of unit cells over which the motif FT is computed.
 * @param potential Pointer to potential function.
 * @return void
 */
void ExcitonTB::initializeMotifFT(int i, const arma::mat& cells, potptr potential){
    ftMotifStack.slice(i) = motifFTMatrix(system->meshBZ.row(i), cells, potential);
}

/**
 * q = 0 motif Fourier transform of the Hartree term of the band self-energy (selfenergyTerm),
 * H_ij = (1/N) sum_R V(R + t_i - t_j) exp(-|R + t_i - t_j|^2 / L^2),  N = totalCells.
 * @details The Hartree term is the potential of the valence electrons alone. A q = 0 lattice sum of a long-range
 * potential converges only for a neutral charge distribution, so with the sharp cutoff of motifFourierTransform its
 * site-to-site differences, which are what shift the bands relative to each other, depended on where the boundary
 * fell: in hBN, sum_R V(R) - sum_R V(R + t_BN) scattered by several eV with the mesh (cutoff = ncell/2.5 lattice
 * constants) around its converged value -1.398 eV (Keldysh r0 = 10 A), and moved the lowest exciton between 7.3 and
 * 10.8 eV for ncell = 24..60 (4.98 eV with the earlier truncation on |R| as well, which converges to a different,
 * wrong limit). The Gaussian damping converges those differences (L = 100 -> 200 A changes the hBN exciton by
 * 5e-5 eV; it is then mesh independent, 8.7449 eV for ncell = 24..60). The divergent uniform part, sum_R V ~ L in 2D,
 * is the same for every pair, shifts all bands rigidly and cancels in every transition energy, but it is included in
 * the absolute band self-energies written with --printSelfEnergy. The Fock term needs no such treatment: the
 * density matrix decays with |R|. A Hubbard potential is short ranged and keeps the truncated transform.
 * @return natoms x natoms matrix (Keldysh or Coulomb: damped sum; Hubbard: the BSE transform at Gamma).
 */
arma::cx_mat ExcitonTB::hartreeMotifFT(){

    if (this->potential_ == "hubbard"){
        uint64_t k_index_0 = system_->findEquivalentPointBZ(arma::rowvec{0,0,0}, ncell);
        return ftMotifStack.slice(k_index_0);
    }
    potptr bare = (this->potential_ == "coulomb") ? &ExcitonTB::coulombBare : &ExcitonTB::keldyshBare;
    double rScale = (this->potential_ == "keldysh") ? std::max({r0, ry, rz}) : 0.0;
    double L = std::max(200.0, 20.0*rScale);
    double rmax = 5.0*L;   // exp(-25): negligible
    std::cout << "Self-energy Hartree term: Gaussian-damped lattice sum, L = " << L << " A... " << std::flush;

    int ndim = system->ndim;
    arma::ivec nr = arma::zeros<arma::ivec>(3);
    for (int d = 0; d < ndim; d++){
        double height = 2.*PI/arma::norm(system->reciprocalLattice.row(d));
        nr(d) = (int)std::ceil(rmax/height) + 2;
    }
    int natoms = system->natoms;
    arma::cx_mat H = arma::zeros<arma::cx_mat>(natoms, natoms);
    std::vector<std::pair<int,int>> pairs;
    for (int i = 0; i < natoms; i++){
        for (int j = i; j < natoms; j++){
            pairs.push_back({i, j});
        }
    }
    arma::mat A = arma::zeros(3, 3);
    for (int d = 0; d < ndim; d++){
        A.row(d) = system->bravaisLattice.row(d);
    }
    for (size_t p = 0; p < pairs.size(); p++){
        int i = pairs[p].first, j = pairs[p].second;
        const double dx = system->motif(i, 0) - system->motif(j, 0);
        const double dy = system->motif(i, 1) - system->motif(j, 1);
        const double dz = system->motif(i, 2) - system->motif(j, 2);
        double sum = 0.0;
        #pragma omp parallel for collapse(2) reduction(+:sum) schedule(dynamic, 16)
        for (int n1 = -nr(0); n1 <= nr(0); n1++){
            for (int n2 = -nr(1); n2 <= nr(1); n2++){
                for (int n3 = -nr(2); n3 <= nr(2); n3++){
                    double x = dx + n1*A(0, 0) + n2*A(1, 0) + n3*A(2, 0);
                    double y = dy + n1*A(0, 1) + n2*A(1, 1) + n3*A(2, 1);
                    double z = dz + n1*A(0, 2) + n2*A(1, 2) + n3*A(2, 2);
                    double r = std::sqrt(x*x + y*y + z*z);
                    if (r > rmax) continue;
                    sum += (this->*bare)(arma::rowvec{x, y, z})*std::exp(-(r/L)*(r/L));
                }
            }
        }
        // V even: the sum over the full lattice is the same for (i, j) and (j, i)
        H(i, j) = sum/totalCells;
        H(j, i) = H(i, j);
    }
    std::cout << "Done" << std::endl;
    return H;
}



/**
 * Main method to compute all the relevant single-particle quantities (bands, eigenstates and fourier transforms),
 * to compute the Bethe-Salpeter equation. Updated to keep track of band spin and prevent weird relabelings whenever bandtracking is set to true.
 * @details It precomputes and saves the relevant data in the heap for later computations.
 * @param triangular Boolean to specify whether the Hamiltonian matrices are triangular (default = false).
 * @return void
 */ 
void ExcitonTB::initializeResultsH0(){
    int nTotalBands = bandList.n_elem;
    // Only the real-space lattice sums (direct term and exchange) use the cells
    const arma::mat cells = this->mode == "realspace" ? interactionCells() : arma::mat();

    uint nk = system->nk;

    int natoms = system->natoms;
    int basisdim = system->basisdim;
    this->eigvecKStack_  = arma::cx_cube(basisdim, nTotalBands, nk);
    this->eigvecKQStack_ = arma::cx_cube(basisdim, nTotalBands, nk);
    this->eigvalKStack_  = arma::mat(nTotalBands, nk);
    this->eigvalKQStack_ = arma::mat(nTotalBands, nk);
    this->ftMotifStack   = arma::cx_cube(natoms, natoms, system->meshBZ.n_rows);
    this->ftMotifQ       = arma::cx_mat(natoms, natoms);
    if(this->selfenergy){
        this->ftMotifQ3 = arma::cx_cube(natoms, natoms, system->meshBZ.n_rows);      
    }
    const int historySize = 4;
    std::vector<arma::cx_mat> prevEigvecs,  prevEigvecsQ;
    std::vector<arma::vec>    prevSpinZs,   prevSpinZsQ;
    std::vector<arma::vec>    prevEigvals,  prevEigvalsQ;
    
    system_->calculateInverseReciprocalMatrix();
    std::complex<double> imag(0, 1);

    Progress diagonalization("Diagonalizing H0 at the " + std::to_string(nk) + " k points of the BSE mesh", nk);
    // Parallel over k points, except with band tracking (each k point is compared with the previous ones).
    // An exception thrown inside the loop is rethrown after it.
    std::exception_ptr failure = nullptr;
    #pragma omp parallel for schedule(dynamic) if(!bandTracking_)
    for (uint i = 0; i < nk; i++){
      try {
        arma::vec auxEigVal(basisdim);
        arma::cx_mat auxEigvec(basisdim, basisdim);
        arma::rowvec k = system->kpoints.row(i);
        system->solveBands(k, auxEigVal, auxEigvec);
        applyScissor(auxEigVal);
        
        if (bandTracking_ && !prevEigvecs.empty()) {
            system->trackBands(prevEigvecs, prevSpinZs, prevEigvals,
                               auxEigvec, auxEigVal, bandTrackingThreshold_);
        }
        if (bandTracking_) {
            arma::vec spinZ(basisdim);
            for (int ib = 0; ib < basisdim; ib++){
                spinZ(ib) = system->expectedSpinZValue(auxEigvec.col(ib));
            }
            prevEigvecs.push_back(auxEigvec);
            prevSpinZs.push_back(spinZ);
            prevEigvals.push_back(auxEigVal);
            if ((int)prevEigvecs.size() > historySize) {
                prevEigvecs.erase(prevEigvecs.begin());
                prevSpinZs.erase(prevSpinZs.begin());
                prevEigvals.erase(prevEigvals.begin());
            }
            if (i == 0) {
                std::cout << "Band tracking active, checking spin consistency..." << std::endl;
                std::cout << "basisdim=" << basisdim << " nbands=" << bandList.n_elem << std::endl;
                for (int ib = 0; ib < basisdim; ib++) {
                    std::cout << "  band=" << ib 
                    << " Sz=" << system->expectedSpinZValue(auxEigvec.col(ib))
                    << " Eval=" << auxEigVal(ib) << std::endl;
                }
            }
            
            for (int ib = 0; ib < basisdim - 2; ib++) {
                double szA = system->expectedSpinZValue(auxEigvec.col(ib));
                double szB = system->expectedSpinZValue(auxEigvec.col(ib + 2));
                if (std::abs(szA - szB) < 0.1) {
                    if (auxEigVal(ib) > auxEigVal(ib + 2) + 1e-6) {
                        std::cerr << "WARNING: energy inversion at k=" << i
                        << " bands " << ib << "," << ib + 2
                        << " Eval=" << auxEigVal(ib)
                        << "," << auxEigVal(ib + 2) << std::endl;
                    }
                }
            }
        }
        
        
        
        auxEigvec = fixGlobalPhase(auxEigvec);
        eigvalKStack_.col(i) = auxEigVal(bandList);
        eigvecKStack_.slice(i) = auxEigvec.cols(bandList);
        
        if(arma::norm(Q) != 0){
            arma::rowvec kQ = system->kpoints.row(i) + Q;
            system->solveBands(kQ, auxEigVal, auxEigvec);
            applyScissor(auxEigVal);
            
            if (bandTracking_ && !prevEigvecsQ.empty()) {
                system->trackBands(prevEigvecsQ, prevSpinZsQ, prevEigvalsQ,
                                   auxEigvec, auxEigVal, bandTrackingThreshold_);
            }
            if (bandTracking_) {
                arma::vec spinZQ(basisdim);
                for (int ib = 0; ib < basisdim; ib++){
                    spinZQ(ib) = system->expectedSpinZValue(auxEigvec.col(ib));
                }
                prevEigvecsQ.push_back(auxEigvec);
                prevSpinZsQ.push_back(spinZQ);
                prevEigvalsQ.push_back(auxEigVal);
                if ((int)prevEigvecsQ.size() > historySize) {
                    prevEigvecsQ.erase(prevEigvecsQ.begin());
                    prevSpinZsQ.erase(prevSpinZsQ.begin());
                    prevEigvalsQ.erase(prevEigvalsQ.begin());
                }
            }
            
            auxEigvec = fixGlobalPhase(auxEigvec);
            eigvalKQStack_.col(i) = auxEigVal(bandList);
            eigvecKQStack_.slice(i) = auxEigvec.cols(bandList);
        }
        else{
            eigvecKQStack_.slice(i) = eigvecKStack_.slice(i);
            eigvalKQStack_.col(i) = eigvalKStack_.col(i);
        };
        diagonalization.tick();
      }
      catch (...) {
        #pragma omp critical(xatu_h0_failure)
        {
            if (!failure) {
                failure = std::current_exception();
            }
        }
      }
    };
    if (failure) {
        std::rethrow_exception(failure);
    }
    diagonalization.finish();

    if(this->mode == "realspace"){
        Progress transform("Computing the lattice Fourier transform at the " + std::to_string(system->meshBZ.n_rows) + " k points", 1);

        potptr directPotential = this->potential_ == "coulomb" ? &ExcitonTB::screenedCoulomb : selectPotential(this->potential_);
        // Motif FT at all k points at once
        motifFTStack(system->meshBZ, cells, directPotential, false, this->ftMotifStack);
        if(this->selfenergy && arma::norm(Q) != 0){
            arma::mat kQ = system->kpoints.rows(0, system->meshBZ.n_rows - 1);
            kQ.each_row() -= this->Q;
            motifFTStack(kQ, cells, selectPotential(this->selfenergyPotential_), false, this->ftMotifQ3);
        }
        if(this->selfenergy && arma::norm(Q) == 0){
            this->ftMotifQ3 = this->ftMotifStack;
        }
        transform.tick();
        transform.finish();
        if(this->selfenergy){
            this->ftMotifHartree = hartreeMotifFT();
        }
    }

    if (this->mode == "reciprocalspace" && this->isscreeningset == true){

        if (this->kpoints_aux.is_empty()) {
            std::cout << "Creating the coarser BZ mesh. " << std::flush;
            buildAuxiliaryMesh();
        }
       
        diagonalizeAuxiliaryMesh();
    }

    if(this->exchange && this->mode == "realspace"){
        potptr exchangePotential = selectPotential(this->exchangePotential_);
        // realSpaceInteractionTerm(c1, c2, c3, c4, M) = <c1 c2|c3 c4> requires M = motifFT(k3 - k1), with
        // motifFT(q) = sum_R V(R + t_i - t_j) exp(i q.R) and Bloch states sum_R exp(i k.R) C |R>. The exchange
        // density of the resonant pair |v k, c k+Q> is c*_{k+Q} v_k, so k3 - k1 = -Q: the transform is taken at
        // -Q. (It was taken at +Q, which is right only when the spectrum is invariant under k -> -k; with time
        // reversal broken it moved spin-conserving excitons at finite Q by tens of meV, checked against a 3x1
        // supercell, whose Q = 0 spectrum must equal the primitive spectra at Q = 0, b1/3 and 2b1/3.)
        this->ftMotifQ = motifFTMatrix(-this->Q, cells, exchangePotential, true);   // tapered: see motifFourierTransform
    }
};

/**
 * Routine to initialize the required variables to construct the Bethe-Salpeter Hamiltonian.
 * @param triangular Boolean to specify whether the single-particle Hamiltonian matrices are triangular.
 * @return void.
 */
void ExcitonTB::initializeHamiltonian(){
    // Unconditional: any mode's cached screening is stale once the Hamiltonian is rebuilt.
    invalidateScreeningCaches();
    if (screeningMode_ == "q2d_atomic" || screeningMode_ == "q2d_averaged") {
        atomicPlaneZ_.reset();
        // The BSE W cache releases these auxiliary states after screening.
        eigveckStack_.set_size(system_->basisdim, system_->basisdim, nk_aux_);
        eigvalkStack_.set_size(system_->basisdim, nk_aux_);
    }

    if(bands.empty()){
        throw std::invalid_argument("Error: Exciton object must have some bands");
    }
    if(system->nk == 0){
        throw std::invalid_argument("Error: BZ mesh must be initialized first");
    }

    if (this->regularization_ < 1E-10){
        regularization_ = system->a;
    }

    this->excitonbasisdim_ = system->nk*valenceBands.n_elem*conductionBands.n_elem;
    this->totalCells_ = pow(ncell*system->factor, system->ndim);
    // The default real-space cutoff follows the Born-von Karman supercell, which a submesh enlarges
    if (this->defaultCutoff_){
        this->cutoff_ = ncell*system->factor/2.5;
    }

    std::cout << "Initializing basis for BSE... " << std::flush;
    initializeBasis();
    generateBandDictionary();

    if (this->mode == "reciprocalspace") {
        printReciprocalLattice();
    }
    
    initializeResultsH0();
}

/*------------------------------------ Static dielectric function matrix elements ------------------------------------*/
/**
 * Method to compute the (G,G') matrix element of the static polarizability at the specified momentum vector q in the input file.
 * @details Writes the polarizability in the file polarizability_convergence.dat as a 
 * function of the number of included conduction bands. The polarizability is the purely 2D version.
 * @param q Momentum vector q specified in the input file
 * @return Polarizability
*/
std::complex<double> ExcitonTB::computesinglePolarizabilityMatrixElement(arma::rowvec &q, arma::rowvec &G, arma::rowvec& G2)
{
    std::ofstream polarfile("polarizability_convergence.dat"); 

    if (!polarfile.is_open()) { // check if the file was opened successfully
        std::cerr << "Error opening file\n";
    }

    uint nk = this->nk_aux;
    
    if (this->kpoints_aux.is_empty()) {
        std::cout << "Creating the coarser BZ mesh... " << std::flush;
        buildAuxiliaryMesh();
    }
    arma::mat k_points = this->kpoints_aux_;

    int nvbands = system->fermiLevel + 1;

    int nvbandsincluded = this->nvalencebands_;
    int ncbandsincluded = this->nconductionbands_;

    int upperindexcband = nvbands + ncbandsincluded - 1;

    std::complex<double> g_s = this->g_s; // Spin degeneracy

    std::complex<double> term_aux = 0.;

    std::cout << "Done \n";
    
    arma::cx_vec coefskq, coefsk;
    arma::cx_vec coefskq_c, coefsk_v;

    for (int ic = nvbands; ic <= upperindexcband; ic++){
    
        for (int iv = nvbands - 1; iv >= nvbands - nvbandsincluded; iv--){

            for (uint ik = 0; ik < nk; ik++){

                arma::rowvec k = k_points.row(ik);
                arma::rowvec kq = k + q;
        
                // Using the atomic gauge
                if(gauge == "atomic"){
                    coefskq = system_->latticeToAtomicGauge(eigveckqStack_.slice(ik).col(iv), kq);
                    coefsk = system_->latticeToAtomicGauge(eigveckStack_.slice(ik).col(ic), k);
                
                    coefskq_c = system_->latticeToAtomicGauge(eigveckqStack_.slice(ik).col(ic), kq);
                    coefsk_v = system_->latticeToAtomicGauge(eigveckStack_.slice(ik).col(iv), k);
                }
                else{                            
                    coefskq = eigveckqStack_.slice(ik).col(iv);
                    coefsk = eigveckStack_.slice(ik).col(ic);

                    coefskq_c = eigveckqStack_.slice(ik).col(ic);
                    coefsk_v = eigveckStack_.slice(ik).col(iv);
                }

                std::complex<double> IvcG = blochCoherenceFactor(coefsk, coefskq, kq, k, G);
                std::complex<double> IvcG2 = blochCoherenceFactor(coefsk, coefskq, kq, k, G2);

                std::complex<double> IcvG = blochCoherenceFactor(coefsk_v, coefskq_c, kq, k, G);
                std::complex<double> IcvG2 = blochCoherenceFactor(coefsk_v, coefskq_c, kq, k, G2);
       
                term_aux += (IvcG*std::conj(IvcG2) / (eigvalkqStack_.col(ik)(iv) - eigvalkStack_.col(ik)(ic))) - (IcvG*std::conj(IcvG2) / (eigvalkqStack_.col(ik)(ic) - eigvalkStack_.col(ik)(iv)));
            }

            polarfile << nvbands - iv << " " << ic - nvbands + 1 << " " << real(g_s) * real(term_aux) / (nk) << " " << real(g_s) * imag(term_aux) / (nk) << "\n";
        }
    }

    polarfile.close();

    std::cout << "The value of the polarizability is = " << g_s*term_aux/((std::complex<double>)nk) << std::endl;

    return g_s*term_aux/((std::complex<double>)nk);
}

/**
 * Method to compute the (G,G') matrix element of the static 2D polarizability at the specified arbitrary momentum vector q.
 * @details The purely 2D polarizability is computed
 * @param G Reciprocal lattice vector G
 * @param G2 Reciprocal lattice vector G2
 * @param q Momentum vector q
 * @return Polarizability
*/
inline std::complex<double> ExcitonTB::compute_2D_PolarizabilityMatrixElement(const arma::rowvec& q, const arma::rowvec& G, const arma::rowvec& G2) {

    uint nk = this->nk_aux;

    int nvbands = system->fermiLevel + 1;
    int nvbandsincluded = this->nvalencebands_;
    int ncbandsincluded = this->nconductionbands_;
    int upperindexcband = nvbands + ncbandsincluded - 1;

    arma::cx_vec coefskq, coefsk;

    std::complex<double> term = 0.;    
    std::complex<double> g_s = this->g_s; // Spin degeneracy

    if (this->eigveckqStack_.is_empty() && this->eigvalkqStack_.is_empty()) {
        std::cout << "Bloch Hamiltonian has to be diagonalized at every k+q point before computing polarizability matrix elements. Terminating" << std::endl;
        exit(0);
    }

    for (int ic = nvbands; ic <= upperindexcband; ic++){
    
        for (int iv = nvbands - 1; iv >= nvbands - nvbandsincluded; iv--){

            for (uint ik = 0; ik < nk; ik++){

                arma::rowvec k = this->kpoints_aux.row(ik);
                arma::rowvec kq = k + q;
        
               // Using the atomic gauge
                if(gauge == "atomic"){
                    coefskq = system_->latticeToAtomicGauge(eigveckqStack_.slice(ik).col(iv), kq);
                    coefsk = system_->latticeToAtomicGauge(eigveckStack_.slice(ik).col(ic), k);                                    
                }
                else{                            
                    coefskq = eigveckqStack_.slice(ik).col(iv);
                    coefsk = eigveckStack_.slice(ik).col(ic);
                }

                std::complex<double> IvcG = blochCoherenceFactor(coefsk, coefskq, kq, k, G);
                std::complex<double> IvcG2 = blochCoherenceFactor(coefsk, coefskq, kq, k, G2);

                term += IvcG*std::conj(IvcG2) / (eigvalkqStack_.col(ik)(iv) - eigvalkStack_.col(ik)(ic));
            }
        }
    }

    return g_s*2.0*term/((std::complex<double>)nk); // Factor of 2 from TRS
}

/**
 * Method to compute the (G,G') matrix element of the static Q2D polarizability at the specified momentum q.
 * @details The Q2D polarizability computed has meaning only when multiplied by the Coulomb potential
 * @param G Reciprocal lattice vector G
 * @param G2 Reciprocal lattice vector G2
 * @param q Momentum vector q
 * @param d Thickness of the 2D system
 * @return Polarizability
*/
inline std::complex<double> ExcitonTB::compute_quasi2D_PolarizabilityMatrixElement(const arma::rowvec& q, const arma::rowvec& G, const arma::rowvec& G2, const double d) {

    uint nk = this->nk_aux;

    int nvbands = system->fermiLevel + 1;

    int nvbandsincluded = this->nvalencebands_;
    int ncbandsincluded = this->nconductionbands_;

    int upperindexcband = nvbands + ncbandsincluded - 1;

    arma::cx_vec coefskq, coefsk;
    arma::cx_vec coefskq_c, coefsk_v;

    std::complex<double> term_aux = 0.;
    std::complex<double> term_aux_2 = 0.;    
    std::complex<double> g_s = this->g_s; // Spin degeneracy

    if (arma::norm(q) < 1E-7 && (arma::norm(G) < 1E-7 || arma::norm(G2) < 1E-7)){
        return 0.;
    }

    if (this->eigveckqStack_.is_empty() && this->eigvalkqStack_.is_empty()) {       
        std::cout << "Bloch Hamiltonian has to be diagonalized at every k+q point before computing polarizability matrix elements. Terminating" << std::endl;
        exit(0);
    }

    for (int ic = nvbands; ic <= upperindexcband; ic++){
    
        for (int iv = nvbands - 1; iv >= nvbands - nvbandsincluded; iv--){

            for (uint ik = 0; ik < nk; ik++){

                arma::rowvec k = this->kpoints_aux.row(ik);
                arma::rowvec kq = k + q;
        
               // Using the atomic gauge
                if(gauge == "atomic"){
                    coefskq = system_->latticeToAtomicGauge(eigveckqStack_.slice(ik).col(iv), kq);
                    coefsk = system_->latticeToAtomicGauge(eigveckStack_.slice(ik).col(ic), k);
                
                    coefskq_c = system_->latticeToAtomicGauge(eigveckqStack_.slice(ik).col(ic), kq);
                    coefsk_v = system_->latticeToAtomicGauge(eigveckStack_.slice(ik).col(iv), k);
                }
                else{                            
                    coefskq = eigveckqStack_.slice(ik).col(iv);
                    coefsk = eigveckStack_.slice(ik).col(ic);

                    coefskq_c = eigveckqStack_.slice(ik).col(ic);
                    coefsk_v = eigveckStack_.slice(ik).col(iv);
                }

                std::complex<double> IvcG_d = blochCoherenceFactor(coefsk_v, coefskq_c, kq, k, G, d);
                std::complex<double> IcvG_d = blochCoherenceFactor(coefsk, coefskq, kq, k, G, d);
               
                std::complex<double> IvcG2_d = blochCoherenceFactor(coefsk_v, coefskq_c, kq, k, G2, d);
                std::complex<double> IcvG2_d = blochCoherenceFactor(coefsk, coefskq, kq, k, G2, d);


                term_aux += IvcG_d*std::conj(IvcG2_d) / (eigvalkStack_.col(ik)(iv) - eigvalkqStack_.col(ik)(ic));
                term_aux_2 += IcvG_d*std::conj(IcvG2_d)  / (eigvalkStack_.col(ik)(ic) - eigvalkqStack_.col(ik)(iv));
            }
        }
    }

    return g_s*(term_aux - term_aux_2)/((std::complex<double>)nk);
}

arma::mat ExcitonTB::readQPointsFile(std::string kpointsfile) const {
    std::ifstream inputfile(kpointsfile);
    if (!inputfile) {
        throw std::runtime_error("File for q points failed to open or does not exist: " + kpointsfile);
    }

    std::string line;
    arma::mat q_points;
    while (std::getline(inputfile, line)) {
        if (line.empty()) {
            continue;
        }

        std::istringstream iss(line);
        double qx, qy, qz;
        if (!(iss >> qx >> qy >> qz)) {
            continue;
        }

        arma::rowvec qpoint{qx, qy, qz};
        q_points.insert_rows(q_points.n_rows, qpoint);
    }

    if (q_points.n_rows == 0) {
        throw std::runtime_error("No q points were read from file: " + kpointsfile);
    }

    return q_points;
}

/**
 * Per-centre Bloch orbital amplitude, shared by both z-resolved density factors.
 * @details w(a) = [ sum_{alpha in a} conj(c1(alpha)) c2(alpha) ] exp(-i (phase_k1 - phase_k2 + G) . t_a).
 * The atomic backend scatters w onto the planes.
 * @return Vector of length natoms.
 */
arma::cx_vec ExcitonTB::blochAtomOrbitalAmplitudes(const arma::cx_vec& coefs1,
                                                   const arma::rowvec& k_coefs1,
                                                   const arma::cx_vec& coefs2,
                                                   const arma::rowvec& k_coefs2,
                                                   const arma::rowvec& phase_k1,
                                                   const arma::rowvec& phase_k2,
                                                   const arma::rowvec& G,
                                                   bool applyGaugeConversion) const {
    std::complex<double> imag(0, 1);
    arma::cx_vec c1 = coefs1;
    arma::cx_vec c2 = coefs2;

    if (applyGaugeConversion && this->gauge == "atomic") {
        c1 = this->system_->latticeToAtomicGauge(coefs1, k_coefs1);
        c2 = this->system_->latticeToAtomicGauge(coefs2, k_coefs2);
    }

    arma::cx_vec amplitudes(this->system->natoms);
    int index_min = 0;
    int index_max = -1;

    for (int a = 0; a < this->system->natoms; ++a) {
        int species = this->system->motif.row(a)(3);
        arma::rowvec atomPosition = this->system->motif.row(a).subvec(0, 2);
        index_max += this->system->orbitals(species);

        std::complex<double> orbital_sum = 0.0;
        for (int alpha = index_min; alpha <= index_max; ++alpha) {
            orbital_sum += std::conj(c1(alpha)) * c2(alpha);
        }

        std::complex<double> phase = std::exp(-imag * arma::dot(phase_k1 - phase_k2 + G, atomPosition));
        amplitudes(a) = orbital_sum * phase;

        index_min = index_max + 1;
    }

    return amplitudes;
}

/**
 * Method to compute the (G,G') static 2D polarizability in the BZ mesh.
 * @details Opens 'polarizability_mesh.dat' file and writes in it the values of the polarizability at each point in the BZ mesh
 * @return void
*/
void ExcitonTB::PolarizabilityMesh() {

    auto start = high_resolution_clock::now();

    if (this->mode == "realspace"){
        std::cout << "Numerical screening in real space not implemented. Terminating." << std::flush;
        exit(0);
    }

    if (this->mode == "reciprocalspace"){
        std::cout << "Computing polarizability in the BZ mesh... \n" << std::flush;

        std::ofstream polarfile; 

        polarfile.open("polarizability_mesh.dat");

        if (!polarfile.is_open()) { // check if the file was opened successfully
            std::cerr << "Error opening file\n";
            std::cerr << errno << "\n";
            
            exit(1);
        }

        uint nq = system->nk;
        uint nk_aux = this->nk_aux;
        int basisdim = system->basisdim;

        arma::cx_vec Chi(nq, arma::fill::zeros);

        arma::mat reciprocalVectors = this->trunreciprocalLattice_;

        arma::rowvec g = reciprocalVectors.row(this->Gs(0)); // Sets G
        arma::rowvec g2 = reciprocalVectors.row(this->Gs(1)); // Sets G'

        if (this->eigveckqStack_.is_empty() && this->eigvalkqStack_.is_empty()) {
            this->eigveckqStack_ = arma::cx_cube(basisdim, basisdim, nk_aux);
            this->eigvalkqStack_ = arma::mat(basisdim, nk_aux);
        }

        #pragma omp parallel for
        for (uint iq = 0; iq < nq; iq++){

            vec auxEigVal(basisdim);
            arma::cx_mat auxEigvec(basisdim, basisdim);

            arma::rowvec q = system->kpoints.row(iq);

            for (uint i = 0; i < nk_aux; i++)
            {
                arma::rowvec kq = this->kpoints_aux.row(i) + q;
                system->solveBands(kq, auxEigVal, auxEigvec);
                applyScissor(auxEigVal);
                auxEigvec = fixGlobalPhase(auxEigvec);
                this->eigvalkqStack_.col(i) = auxEigVal;
                this->eigveckqStack_.slice(i) = auxEigvec;
            };
            
            Chi(iq) = this->compute_2D_PolarizabilityMatrixElement(g, g2, q);
        }

        std::cout << "\n Chi computed" << std::endl;
        
        for (uint iq = 0; iq < nq; iq++){
            auto q = system_->kpoints.row(iq);
            polarfile << q(0) << " " << q(1) << " " << q(2) << " " << real(Chi(iq)) << " " << imag(Chi(iq)) << "\n";
        }

        polarfile.close();
    }

    auto stop = high_resolution_clock::now();
    auto duration = duration_cast<milliseconds>(stop - start);

    std::cout << "Done in " << duration.count()/1000.0 << " s." << std::endl;
}

/**
 * Method to fetch the index of a reciprocal lattice vector.
 * @details returns -1 if not found.
 * @return int
*/
int ExcitonTB::fetchReciprocalLatticeVector(arma::rowvec G){

    uint nGs = this->trunreciprocalLattice_.n_rows;

	for (uint i = 0; i < nGs; ++i){
        if (arma::norm(G - this->trunreciprocalLattice_.row(i)) < 1E-7){
            return i;
        }
    }

    std::cout << "Reciprocal lattice vector G = (" << G(0) << ", " << G(1) << ") not found in the reciprocal lattice." << std::endl;

    return -1; // G not found
}

/**
 * Diagonalizes H(k+q) on the auxiliary mesh for one q, into eigvalkqStack_ and eigveckqStack_.
 * @details This is the state compute_2D_PolarizabilityMatrixElement reads for that q.
 * @param q Momentum transfer.
 * @return void
*/
void ExcitonTB::diagonalizeKQ(const arma::rowvec& q){

    const uint nk = this->nk_aux;
    const uint basisdim = system->basisdim;
    this->eigvalkqStack_.set_size(basisdim, nk);
    this->eigveckqStack_.set_size(basisdim, basisdim, nk);

    #pragma omp parallel for
    for (uint ik = 0; ik < nk; ik++){
        arma::vec auxEigVal;
        arma::cx_mat auxEigvec;
        arma::rowvec kq = this->kpoints_aux.row(ik) + q;
        system->solveBands(kq, auxEigVal, auxEigvec);
        applyScissor(auxEigVal);

        auxEigvec = fixGlobalPhase(auxEigvec);
        this->eigvalkqStack_.col(ik) = auxEigVal;
        this->eigveckqStack_.slice(ik) = auxEigvec;
    }
}

/**
 * Method to compute the static 2D dielectric matrix in the BZ mesh.
 * @details H(k+q) is diagonalized one q at a time, right before that q is used, and only for
 * the q actually computed: the others follow from chi(-q) and are never diagonalized.
 * @return void
*/
void ExcitonTB::compute_2D_DielectricMatrix(){

    auto start = high_resolution_clock::now();

    if (this->mode == "realspace"){
        std::cout << "Numerical screening in real space not implemented. Terminating" << std::endl;
        exit(0);
    }
    
    if (this->mode == "reciprocalspace"){

        arma::mat ReciprocalVectors = this->trunreciprocalLattice_;
        uint nGs = ReciprocalVectors.n_rows;
        uint Ncells = this->ncell_ * system->factor; // Points per axis of the full BZ mesh
        uint odd = Ncells % 2;
        uint nq = odd == 1 ? Ncells * (Ncells - odd) / 2 + (Ncells - odd) / 2 + 1 : (2 * Ncells - 1) + (Ncells - 1) * (Ncells - 2) / 2 + Ncells / 2 + 1; // Only half of the BZ

        std::cout << "\nNumber of G vectors included in the calculation of the screening: " << nGs << std::endl;

        // The BSE needs W at q = k - k', which lies on the full Gamma-centred mesh even with a submesh or a shift
        this->setq_points_list(system->meshBZ);
        uint Nqpoints = this->qpoints_list_.n_rows;
        arma::mat q_points(Nqpoints, 3, arma::fill::zeros);

        uint Nktotal = Nqpoints;

        q_points = this->qpoints_list_; 
        if (this->Chimatrix_.n_slices != Nqpoints){
            this->Chimatrix_.zeros(nGs, nGs, Nqpoints);
            this->epsilonmatrix_.zeros(nGs, nGs, Nqpoints);
            this->Invepsilonmatrix_.zeros(nGs, nGs, Nqpoints);
        }
        uint nq_count = 0;

        const bool is_q2d_legacy = this->screeningMode_ == "q2d_legacy";
        const double d = this->d_;
        if (is_q2d_legacy && d <= 0.0) {
            throw std::runtime_error("Averaged Q2D dielectric matrix requires positive thickness.");
        }
        const bool is_d_finite = is_q2d_legacy && std::abs(d) > 1E-4;
        if (is_q2d_legacy) {
            std::cout << "Using analytical averaged Q2D dielectric matrix." << std::endl;
        }
        
        std::cout << "Calculation of the dielectric matrix in the BZ mesh at... \n" << std::flush;

        arma::cx_mat auxvecsol(nGs,nGs,arma::fill::zeros);
        arma::cx_mat auxvec(nGs,nGs,arma::fill::eye);

        arma::imat indecesqg(nq*nGs*(nGs+1)/2,3,arma::fill::zeros);

        if (odd == 0){ // If Ncells is even, then q points at the boundaries of the BZ with no symmetric counterpart are computed separately
            int i=0;
            
            for (uint iq = 0; iq < Ncells; iq++){ // 1st BZ boundary
                for (uint g = 0; g < nGs; g++){
                    for (uint g2 = g; g2 < nGs; g2++){
                        indecesqg.row(i)(0) = iq;
                        indecesqg.row(i)(1) = g;
                        indecesqg.row(i)(2) = g2;
                        i++;
                    }
                }
            }

            for (uint iq = 1; iq < Ncells; iq++){ // 2nd BZ boundary
                for (uint g = 0; g < nGs; g++){
                    for (uint g2 = g; g2 < nGs; g2++){
                        indecesqg.row(i)(0) = iq*Ncells;
                        indecesqg.row(i)(1) = g;
                        indecesqg.row(i)(2) = g2;
                        i++;
                    }
                }
            }

            for (uint iq = 1; iq < Ncells/2; iq++){ // Centrosymmetric submesh of the whole BZ mesh
                for (uint iq2 = 1; iq2 < Ncells; iq2++){    
                    for (uint g = 0; g < nGs; g++){
                        for (uint g2 = g; g2 < nGs; g2++){
                            indecesqg.row(i)(0) = iq2 + iq*Ncells;
                            indecesqg.row(i)(1) = g;
                            indecesqg.row(i)(2) = g2;
                            i++;
                        }
                    }
                }
            }

            for (uint iq = 0; iq < Ncells/2; iq++){ // Centrosymmetric submesh of the whole BZ mesh
                for (uint g = 0; g < nGs; g++){
                    for (uint g2 = g; g2 < nGs; g2++){
                        indecesqg.row(i)(0) = 1 + iq + Ncells*Ncells/2;
                        indecesqg.row(i)(1) = g;
                        indecesqg.row(i)(2) = g2;
                        i++;
                    }
                }
            }
        } else if (odd == 1) { // If Ncells is odd, the full BZ mesh is automatically centrosymmetric
            int i=0;
            
            for (uint iq = 0; iq < nq; iq++){
                for (uint g = 0; g < nGs; g++){
                    for (uint g2 = g; g2 < nGs; g2++){
                        indecesqg.row(i)(0) = iq;
                        indecesqg.row(i)(1) = g;
                        indecesqg.row(i)(2) = g2;
                        i++;
                    }
                }
            }
        }

        if (odd == 0){            
            uint iq_test = 0;
            arma::rowvec q_test = q_points.row(iq_test);            
            
            for (uint ik = 0; ik < (2 * Ncells - 1); ik++)
            {
                uint iq = indecesqg.row(ik*nGs*(nGs+1)/2)(0);
                arma::rowvec q = q_points.row(iq);

                diagonalizeKQ(q);

                #pragma omp parallel for
                for (uint ig = 0; ig < nGs * (nGs + 1) / 2; ig++)
                {
                    uint g  = indecesqg.row(ig)(1);
                    uint g2 = indecesqg.row(ig)(2);

                    arma::rowvec G = ReciprocalVectors.row(g);
                    arma::rowvec G2 = ReciprocalVectors.row(g2);

                    std::complex<double> Chi = 0.0;
                    
                    if (is_d_finite) {
                        Chi = compute_quasi2D_PolarizabilityMatrixElement(q, G, G2, d);
                    }
                    else {
                        Chi = compute_2D_PolarizabilityMatrixElement(q, G, G2);
                    }

                    double potentialg =  std::sqrt(coulomb_2D_FT(q + G)) * std::sqrt(coulomb_2D_FT(q + G2));
                    double potentialg2 = potentialg;

                    this->Chimatrix_.slice(iq).row(g)(g2) = Chi;
                    this->Chimatrix_.slice(iq).row(g2)(g) = std::conj(Chi);

                    double kroneckerdelta = g == g2 ? 1 : 0;

                    this->epsilonmatrix_.slice(iq).row(g)(g2) = kroneckerdelta - potentialg * Chi;
                    this->epsilonmatrix_.slice(iq).row(g2)(g) = kroneckerdelta - potentialg2 * std::conj(Chi);
                }
                nq_count++;
            }

            uint iq_i = (2 * Ncells - 1);
            uint ik_f = (Ncells - 1)*(Ncells - 2)/2 + Ncells/2;
            
            for (uint ik = 0; ik < ik_f; ik++)
            {
                uint iq = indecesqg.row(iq_i*nGs*(nGs + 1)/2 + ik*nGs*(nGs + 1)/2)(0); // indecesqg.row(i_aux)(0);
                arma::rowvec q = q_points.row(iq);

                diagonalizeKQ(q);

                uint negativeqindex = -1;

                for (uint i = 0; i < Nqpoints; ++i)
                {
                    if (arma::norm(q + q_points.row(i)) < 1E-7)
                    {
                        negativeqindex = i;
                        break;
                    }
                }

                #pragma omp parallel for
                for (uint ig = 0; ig < nGs * (nGs + 1) / 2; ig++)
                {
                    //uint iq = ik; //indecesqg.row(i_aux)(0);
                    uint g  = indecesqg.row(ig)(1);
                    uint g2 = indecesqg.row(ig)(2);

                    arma::rowvec G = ReciprocalVectors.row(g);
                    arma::rowvec G2 = ReciprocalVectors.row(g2);
                    
                    uint negativeG = fetchReciprocalLatticeVector(-G);
                    uint negativeG2 = fetchReciprocalLatticeVector(-G2);
                    
                    std::complex<double> Chi = 0.0;

                    if (is_d_finite) {
                        Chi = compute_quasi2D_PolarizabilityMatrixElement(q, G, G2, d);
                    }
                    else {
                        Chi = compute_2D_PolarizabilityMatrixElement(q, G, G2);
                    }

                    this->Chimatrix_.slice(iq).row(g)(g2) = Chi;
                    this->Chimatrix_.slice(iq).row(g2)(g) = std::conj(Chi);
                    
                    this->Chimatrix_.slice(negativeqindex).row(negativeG2)(negativeG) = Chi;
                    this->Chimatrix_.slice(negativeqindex).row(negativeG)(negativeG2) = std::conj(Chi);

                    double potentialg  = std::sqrt(coulomb_2D_FT(q + G)) * std::sqrt(coulomb_2D_FT(q + G2));
                    double potentialg2 = potentialg;

                    double potentialnegativeG  = std::sqrt(coulomb_2D_FT(q_points.row(negativeqindex) - G)) * std::sqrt(coulomb_2D_FT(q_points.row(negativeqindex) - G2));
                    double potentialnegativeG2 = potentialnegativeG;
                    double kroneckerdelta = g == g2 ? 1 : 0;

                    this->epsilonmatrix_.slice(iq).row(g)(g2) = kroneckerdelta - potentialg * this->Chimatrix_.slice(iq).row(g)(g2);
                    this->epsilonmatrix_.slice(iq).row(g2)(g) = kroneckerdelta - potentialg2 * std::conj(Chi);

                    this->epsilonmatrix_.slice(negativeqindex).row(negativeG2)(negativeG) = kroneckerdelta - potentialnegativeG2 * Chi;
                    this->epsilonmatrix_.slice(negativeqindex).row(negativeG)(negativeG2) = kroneckerdelta - potentialnegativeG * std::conj(Chi);
                }
                
                int nq_count_aux = nq_count + 1;
                double percentage_aux = 2*(double)nq_count_aux/nq*100.0;
                double percentage = 2*(double)nq_count/nq*100.0;
                
                if (((int) percentage_aux != (int) percentage) && ((int) percentage) % 5 == 0) {
                    std::cout << (int) percentage << "%" << std::endl;
                }
                nq_count++;                                
            }
        }
        
        if (odd == 1){

            for (uint ik = 0; ik < nq; ik++)
            {
                uint iq = indecesqg.row(ik*nGs*(nGs + 1)/2)(0); 
                arma::rowvec q = q_points.row(iq);

                diagonalizeKQ(q);

                #pragma omp parallel for
                for (uint ig = 0; ig < nGs * (nGs + 1) / 2; ig++)
                {
                    uint g = indecesqg.row(ig)(1);
                    uint g2 = indecesqg.row(ig)(2);

                    arma::rowvec G = ReciprocalVectors.row(g);
                    arma::rowvec G2 = ReciprocalVectors.row(g2);
                    arma::rowvec q = q_points.row(iq);

                    uint negativeG = fetchReciprocalLatticeVector(-G);
                    uint negativeG2 = fetchReciprocalLatticeVector(-G2);

                    std::complex<double> Chi = 0.0;

                    if (is_d_finite) {
                        Chi = compute_quasi2D_PolarizabilityMatrixElement(q, G, G2, d);
                    }
                    else {
                        Chi = compute_2D_PolarizabilityMatrixElement(q, G, G2);
                    }

                    this->Chimatrix_.slice(iq).row(g)(g2) = Chi;
                    this->Chimatrix_.slice(iq).row(g2)(g) = std::conj(Chi);

                    this->Chimatrix_.slice(Nktotal - iq - 1).row(negativeG2)(negativeG) = Chi;
                    this->Chimatrix_.slice(Nktotal - iq - 1).row(negativeG)(negativeG2) = std::conj(Chi);

                    double potentialg = std::sqrt(coulomb_2D_FT(q + G)) * std::sqrt(coulomb_2D_FT(q + G2));
                    double potentialg2 = potentialg;

                    double potentialnegativeG = std::sqrt(coulomb_2D_FT(q_points.row(Nktotal - iq - 1)-G)) * std::sqrt(coulomb_2D_FT(q_points.row(Nktotal - iq - 1)-G2));
                    double potentialnegativeG2 = potentialnegativeG;

                    double kroneckerdelta = g == g2 ? 1 : 0;

                    this->epsilonmatrix_.slice(iq).row(g)(g2) = kroneckerdelta - potentialg * Chi;
                    this->epsilonmatrix_.slice(iq).row(g2)(g) = kroneckerdelta - potentialg2 * std::conj(Chi);

                    this->epsilonmatrix_.slice(Nktotal - iq - 1).row(negativeG2)(negativeG) = kroneckerdelta - potentialnegativeG2 * Chi;
                    this->epsilonmatrix_.slice(Nktotal - iq - 1).row(negativeG)(negativeG2) = kroneckerdelta - potentialnegativeG * std::conj(Chi);
                }

                int nq_count_aux = nq_count + 1;
                double percentage_aux = 2*(double)nq_count_aux/nq*100.0;
                double percentage = 2*(double)nq_count/nq*100.0;
                
                if (((int) percentage_aux != (int) percentage) && ((int) percentage) % 5 == 0) {
                    std::cout << (int) percentage << "%" << std::endl;
                }
                nq_count++;      
            }
        }
    }


    auto stop_dielectric_matrix_mesh = high_resolution_clock::now();
    auto duration_dielectric_matrix_mesh = duration_cast<milliseconds>(stop_dielectric_matrix_mesh - start);

    std::cout << ") Done. \nCalculation of dielectric matrix completed in " << duration_dielectric_matrix_mesh.count()/1000.0  << " s." << std::endl << std::flush;
}

/**
 * Method to augment the static 2D dielectric matrix in the BZ mesh.
 * @return void
*/
void ExcitonTB::augment_2D_DielectricMatrix(double Gcutoff){

    auto start = high_resolution_clock::now();

    if (this->mode == "realspace"){
        std::cout << "Numerical screening in real space not available. Terminating" << std::endl;
        exit(0);
    }
    
    if (this->mode == "reciprocalspace"){
       
        uint Ncells = this->ncell_ * system->factor; // Points per axis of the full BZ mesh
        uint odd = Ncells % 2;
        uint nq = odd == 1 ? Ncells * (Ncells - odd) / 2 + (Ncells - odd) / 2 + 1 : (2 * Ncells - 1) + (Ncells - 1) * (Ncells - 2) / 2 + Ncells / 2 + 1; // Only half of the BZ
                      
        std::cout << "Number of G vectors included in the calculation: " << nGs << std::endl;
        printReciprocalLattice();

        // The BSE needs W at q = k - k', which lies on the full Gamma-centred mesh even with a submesh or a shift
        this->setq_points_list(system->meshBZ);
        uint Nqpoints = this->qpoints_list_.n_rows;
        arma::mat q_points(Nqpoints, 3, arma::fill::zeros);

        uint nk_aux = this->nk_aux;
        uint Nktotal = Nqpoints;

        q_points = this->qpoints_list_;     
        
        uint basisdim = system->basisdim;

        const bool is_q2d_legacy = this->screeningMode_ == "q2d_legacy";
        const double d = this->d_;
        if (is_q2d_legacy && d <= 0.0) {
            throw std::runtime_error("Averaged Q2D dielectric matrix requires positive thickness.");
        }
        const bool is_d_finite = is_q2d_legacy && std::abs(d) > 1E-4;

        if (this->Invepsilonmatrix_.is_empty())
        {
            std::cout << "No inverse dielectric matrix exists. One must be provided before augmenting it. Terminating." << std::endl;
            exit(0);
        }

        uint nq_points = this->Invepsilonmatrix_.n_slices;

        if (nq_points != Nqpoints)
        {
            std::cout << "The number of q points in the provided inverse dielectric matrix does not match the number of q points in the BZ mesh. Terminating." << std::endl;
            exit(0);
        }        

        arma::cx_cube Invepsilonmatrix_provided = this->Invepsilonmatrix_;

        if (this->epsilonmatrix_.is_empty())
        {
            this->epsilonmatrix_ = arma::cx_cube(Invepsilonmatrix_provided.n_rows, Invepsilonmatrix_provided.n_cols, Invepsilonmatrix_provided.n_slices, arma::fill::zeros);
        }
        else
        {
            if (this->epsilonmatrix_.n_rows != Invepsilonmatrix_provided.n_rows || this->epsilonmatrix_.n_cols != Invepsilonmatrix_provided.n_cols || this->epsilonmatrix_.n_slices != Invepsilonmatrix_provided.n_slices)
            {
                this->epsilonmatrix_.reshape(Invepsilonmatrix_provided.n_rows, Invepsilonmatrix_provided.n_cols, Invepsilonmatrix_provided.n_slices);
            }
        }

        std::cout << "Inverting the provided inverse dielectric matrix... " << std::flush;
        for (uint iq = 0; iq < Nqpoints; iq++) // inverts the inverse dielectric matrix to obtain the direct dielectric matrix
        {
            this->epsilonmatrix_.slice(iq) = arma::inv(Invepsilonmatrix_provided.slice(iq));
        }
        std::cout << "Done." << std::endl;

        arma::cx_cube dielectricmatrix_provided = this->epsilonmatrix_;

        uint nGs_existing = this->Invepsilonmatrix_.slice(0).n_rows;
         
        setGcutoff(Gcutoff);        

        arma::mat ReciprocalVectors = this->trunreciprocalLattice_;
        uint nGs_new = ReciprocalVectors.n_rows;
        
        if (nGs_existing >= nGs_new)
        {
            std::cout << "The cutoff of the augmented dielectric matrix has to be higher than the existing one. Terminating." << std::endl;
            exit(0);
        }
        
        this->Chimatrix_.reshape(nGs_new, nGs_new, Nqpoints);
        this->epsilonmatrix_.reshape(nGs_new, nGs_new, Nqpoints);
        this->Invepsilonmatrix_.reshape(nGs_new, nGs_new, Nqpoints);

        for (uint iq = 0; iq < Nqpoints; iq++)
        {                       
            this->epsilonmatrix_.slice(iq).submat(arma::span(0, nGs_existing - 1), arma::span(0, nGs_existing - 1)) = dielectricmatrix_provided.slice(iq);
        }
        arma::cx_mat auxvecsol(nGs_new,nGs_new,arma::fill::zeros);
        arma::cx_mat auxvec(nGs_new,nGs_new,arma::fill::eye);
        uint nGs_new_combinations = nGs_existing*(nGs_new-nGs_existing) +  (nGs_new-nGs_existing)*(nGs_new-nGs_existing+1)/2;
        arma::imat indecesqg(nq*nGs_new_combinations,3,arma::fill::zeros);
        
        std::cout << "Number of extra GG' combinations to compute: " << nGs_new_combinations << std::endl;
        std::cout << "Diagonalizing H(k+q) for every point q, for every point k... " << std::flush;

        if (this->eigvalkqStack_test.is_empty() || this->eigveckqStack_test.empty())
        {
            this->eigvalkqStack_test = arma::cube(basisdim, nk_aux, Nqpoints, arma::fill::zeros);

            std::vector<arma::cx_cube> vector_aux;
            vector_aux.resize(Nqpoints);
            this->eigveckqStack_test = vector_aux;

            for (uint iq = 0; iq < Nqpoints; ++iq)
            {
                this->eigveckqStack_test[iq] = arma::cx_cube(basisdim, basisdim, nk_aux, arma::fill::zeros);
            }
        }
        else
        {
            this->eigvalkqStack_test.set_size(basisdim, nk_aux, Nqpoints);
            this->eigveckqStack_test.resize(Nqpoints);

            for (uint iq = 0; iq < Nqpoints; ++iq)
            {
                this->eigveckqStack_test[iq] = arma::cx_cube(basisdim, basisdim, nk_aux, arma::fill::zeros);
            }
        }

        arma::vec auxEigVal(basisdim);
        arma::cx_mat auxEigvec(basisdim, basisdim);
        
        std::cout << "q point " << std::flush;

        for (uint iq = 0; iq < Nqpoints; ++iq)
        {
            arma::rowvec q = q_points.row(iq);

            for (uint i = 0; i < nk_aux; i++)
            {
                arma::rowvec kq = this->kpoints_aux.row(i) + q;
                system->solveBands(kq, auxEigVal, auxEigvec);
                applyScissor(auxEigVal);

                auxEigvec = fixGlobalPhase(auxEigvec);
                this->eigvalkqStack_test.slice(iq).col(i) = auxEigVal;
                this->eigveckqStack_test[iq].slice(i) = auxEigvec;
            }

            std::cout << iq + 1 << ", " << std::flush;
            if ((iq + 1) % 150 == 0) {
                std::cout << std::endl;
            }
        }

        std::cout << "\nDone. \nComputing the remaining dielectric function matrix elements in the BZ mesh... \n" << std::flush;
        
        if (odd == 0){ // If Ncells is even, then q points at the boundaries of the BZ with no symmetric counterpart are computed seperately
            int i=0;
            
            for (uint iq = 0; iq < Ncells; iq++){ // 1st BZ boundary, right block the dielectric matrix
                for (uint g = nGs_existing; g < nGs_new; g++){
                    for (uint g2 = 0; g2 <= g; g2++){
                        indecesqg.row(i)(0) = iq;
                        indecesqg.row(i)(1) = g;
                        indecesqg.row(i)(2) = g2;
                        i++;
                    }
                }
            }

            for (uint iq = 1; iq < Ncells; iq++){ // 2nd BZ boundary, right block the dielectric matrix
                for (uint g = nGs_existing; g < nGs_new; g++){
                    for (uint g2 = 0; g2 <= g; g2++){
                        indecesqg.row(i)(0) = iq*Ncells;
                        indecesqg.row(i)(1) = g;
                        indecesqg.row(i)(2) = g2;
                        i++;
                    }
                }
            }

            for (uint iq = 1; iq < Ncells/2; iq++){ // Centro-symmetric submesh of the full BZ mesh, right block the dielectric matrix
                for (uint iq2 = 1; iq2 < Ncells; iq2++){    
                    for (uint g = nGs_existing; g < nGs_new; g++){
                        for (uint g2 = 0; g2 <= g; g2++){
                                indecesqg.row(i)(0) = iq2 + iq*Ncells;
                                indecesqg.row(i)(1) = g;
                                indecesqg.row(i)(2) = g2;
                                i++;
                        }
                    }
                }
            }

            for (uint iq = 0; iq < Ncells/2; iq++){ // Centro-symmetric submesh of the full BZ mesh, right block of the dielectric matrix
                for (uint g = nGs_existing; g < nGs_new; g++){
                        for (uint g2 = 0; g2 <= g; g2++){
                        indecesqg.row(i)(0) = 1 + iq + Ncells*Ncells/2;
                        indecesqg.row(i)(1) = g;
                        indecesqg.row(i)(2) = g2;
                        i++;
                    }
                }
            }

        } else if (odd == 1) { // If Ncells is odd, the full BZ mesh is automatically center-symmetric
            int i=0;
            
            for (uint iq = 0; iq < nq; iq++){
                for (uint g = nGs_existing; g < nGs_new; g++){
                        for (uint g2 = 0; g2 <= g; g2++){
                        indecesqg.row(i)(0) = iq;
                        indecesqg.row(i)(1) = g;
                        indecesqg.row(i)(2) = g2;
                        i++;
                    }
                }
            }
        }

        if (odd == 0){

            uint iq_test = 0;
            arma::rowvec q_test = q_points.row(iq_test);
            
            for (uint ik = 0; ik < (2 * Ncells - 1); ik++)
            {
                uint iq = indecesqg.row(ik*nGs_new_combinations)(0);
                arma::rowvec q = q_points.row(iq);

                this->eigvalkqStack_ = this->eigvalkqStack_test.slice(iq);
                this->eigveckqStack_ = this->eigveckqStack_test[iq];

                #pragma omp parallel for
                for (uint ig = 0; ig < nGs_new_combinations; ig++)
                {
                    uint g  = indecesqg.row(ig)(1);
                    uint g2 = indecesqg.row(ig)(2);                    
                                        
                    arma::rowvec G = ReciprocalVectors.row(g);
                    arma::rowvec G2 = ReciprocalVectors.row(g2);

                    std::complex<double> Chi = 0.0;

                    if (is_d_finite) {
                        Chi = compute_quasi2D_PolarizabilityMatrixElement(q, G, G2, d);
                    }
                    else {
                        Chi = compute_2D_PolarizabilityMatrixElement(q, G, G2);
                    }                        
                    double potentialg =  std::sqrt(coulomb_2D_FT(q + G)) * std::sqrt(coulomb_2D_FT(q + G2));                    

                    double kroneckerdelta = g == g2 ? 1 : 0;

                    std::complex<double> epsilon_gg2_element = kroneckerdelta - potentialg * Chi;

                    this->epsilonmatrix_.slice(iq).row(g)(g2) = epsilon_gg2_element;
                    this->epsilonmatrix_.slice(iq).row(g2)(g) = std::conj(epsilon_gg2_element);                           
                }               
            }

            // Computes the dielectric matrix at the centrosymmetric submesh of the BZ            

            uint iq_i = (2 * Ncells - 1);
            uint ik_f = (Ncells - 1)*(Ncells - 2)/2 + Ncells/2;
            for (uint ik = 0; ik < ik_f; ik++)
            {
                uint iq = indecesqg.row(iq_i*nGs_new_combinations + ik*nGs_new_combinations)(0);
                arma::rowvec q = q_points.row(iq);

                this->eigvalkqStack_ = this->eigvalkqStack_test.slice(iq);
                this->eigveckqStack_ = this->eigveckqStack_test[iq];

                uint negativeqindex = -1;

                for (uint i = 0; i < Nqpoints; ++i)
                {
                    if (arma::norm(q + q_points.row(i)) < 1E-7)
                    {
                        negativeqindex = i;                        
                        break;
                    }
                }

                #pragma omp parallel for
                for (uint ig = 0; ig < nGs_new_combinations; ig++)
                {                    
                    uint g  = indecesqg.row(ig)(1);
                    uint g2 = indecesqg.row(ig)(2);                                       

                    arma::rowvec G = ReciprocalVectors.row(g);
                    arma::rowvec G2 = ReciprocalVectors.row(g2);
                    
                    uint negativeG = fetchReciprocalLatticeVector(-G);
                    uint negativeG2 = fetchReciprocalLatticeVector(-G2);

                    std::complex<double> Chi = 0.0;
                    if (is_d_finite) {
                        Chi = compute_quasi2D_PolarizabilityMatrixElement(q, G, G2, d);
                    }
                    else {
                        Chi = compute_2D_PolarizabilityMatrixElement(q, G, G2);
                    }        
                    
                    double potentialg  = std::sqrt(coulomb_2D_FT(q + G)) * std::sqrt(coulomb_2D_FT(q + G2));
                    double potentialg2 = potentialg;

                    double potentialnegativeG  = std::sqrt(coulomb_2D_FT(q_points.row(negativeqindex) - G)) * std::sqrt(coulomb_2D_FT(q_points.row(negativeqindex) - G2));
                    double potentialnegativeG2 = potentialnegativeG;
                    
                    double kroneckerdelta = g == g2 ? 1 : 0;

                    this->epsilonmatrix_.slice(iq).row(g)(g2) = kroneckerdelta - potentialg * Chi;
                    this->epsilonmatrix_.slice(iq).row(g2)(g) = kroneckerdelta - potentialg2 * std::conj(Chi);

                    this->epsilonmatrix_.slice(negativeqindex).row(negativeG2)(negativeG) = kroneckerdelta - potentialnegativeG2 * Chi;
                    this->epsilonmatrix_.slice(negativeqindex).row(negativeG)(negativeG2) = kroneckerdelta - potentialnegativeG * std::conj(Chi);                             
                }               
            }
        }
        
        if (odd == 1){
            
            for (uint ik = 0; ik < nq; ik++)
            {
                uint iq = indecesqg.row(ik*nGs_new_combinations)(0); 
                arma::rowvec q = q_points.row(iq);

                this->eigvalkqStack_ = this->eigvalkqStack_test.slice(iq);
                this->eigveckqStack_ = this->eigveckqStack_test[iq];

                #pragma omp parallel for
                for (uint ig = 0; ig < nGs_new_combinations; ig++)
                {
                    uint g = indecesqg.row(ig)(1);
                    uint g2 = indecesqg.row(ig)(2);

                    arma::rowvec G = ReciprocalVectors.row(g);
                    arma::rowvec G2 = ReciprocalVectors.row(g2);
                    arma::rowvec q = q_points.row(iq);

                    uint negativeG = fetchReciprocalLatticeVector(-G);
                    uint negativeG2 = fetchReciprocalLatticeVector(-G2);

                    this->eigvalkqStack_ = this->eigvalkqStack_test.slice(iq);
                    this->eigveckqStack_ = this->eigveckqStack_test[iq];

                    std::complex<double> Chi = 0.0;
                    if (is_d_finite) {
                        Chi = compute_quasi2D_PolarizabilityMatrixElement(q, G, G2, d);
                    }
                    else {
                        Chi = compute_2D_PolarizabilityMatrixElement(q, G, G2);
                    }

                    this->Chimatrix_.slice(iq).row(g)(g2) = Chi;
                    this->Chimatrix_.slice(iq).row(g2)(g) = std::conj(Chi);

                    this->Chimatrix_.slice(Nktotal - iq - 1).row(negativeG2)(negativeG) = Chi;
                    this->Chimatrix_.slice(Nktotal - iq - 1).row(negativeG)(negativeG2) = std::conj(Chi);

                    double potentialg = std::sqrt(coulomb_2D_FT(q + G)) * std::sqrt(coulomb_2D_FT(q + G2));
                    double potentialg2 = potentialg;

                    double potentialnegativeG = std::sqrt(coulomb_2D_FT(q_points.row(Nktotal - iq - 1) - G)) * std::sqrt(coulomb_2D_FT(q_points.row(Nktotal - iq - 1) - G2));
                    double potentialnegativeG2 = potentialnegativeG;
                    
                    double kroneckerdelta = g == g2 ? 1 : 0;

                    this->epsilonmatrix_.slice(iq).row(g)(g2) = kroneckerdelta - potentialg * Chi;
                    this->epsilonmatrix_.slice(iq).row(g2)(g) = kroneckerdelta - potentialg2 * std::conj(Chi);

                    this->epsilonmatrix_.slice(Nktotal - iq - 1).row(negativeG2)(negativeG) = kroneckerdelta - potentialnegativeG2 * Chi;
                    this->epsilonmatrix_.slice(Nktotal - iq - 1).row(negativeG)(negativeG2) = kroneckerdelta - potentialnegativeG * std::conj(Chi);
                }                
            }
        }
    }

    auto stop_dielectric_matrix_mesh = high_resolution_clock::now();
    auto duration_dielectric_matrix_mesh = duration_cast<milliseconds>(stop_dielectric_matrix_mesh - start);

    std::cout << "Done. \nCalculation of dielectric matrix completed in " << duration_dielectric_matrix_mesh.count()/1000.0  << " s." << std::endl << std::flush;
}

/**
 * Method to compute the strictly 2D static polarizability matrix and dielectric matrix in a set of user specified q points. More useful for isotropic systems.
 * @return void
*/
void ExcitonTB::compute_2D_DielectricMatrix(std::string kpointsfile){
    arma::mat q_points = readQPointsFile(kpointsfile);
    compute_2D_DielectricMatrix(q_points);
}

void ExcitonTB::compute_2D_DielectricMatrix(const arma::mat& q_points){
    auto start = high_resolution_clock::now();

    if (this->mode == "realspace"){

        std::cout << "Numerical screening in real space not implemented. Terminating." << std::endl;

        std::exit(0);
    }
    
    if (this->mode == "reciprocalspace"){
        if (q_points.n_rows == 0) {
            throw std::runtime_error("No q points were provided for the 2D dielectric matrix.");
        }

        const bool is_q2d_legacy =
            (this->screeningMode_ == "q2d_legacy");

        const double d = this->d_;
        if (is_q2d_legacy && d <= 0.0) {
            throw std::runtime_error("Averaged Q2D dielectric matrix requires positive thickness.");
        }

        const bool is_d_finite = is_q2d_legacy && std::abs(d) > 1E-4;
        if (is_q2d_legacy) {
            std::cout << "Using analytical averaged Q2D dielectric matrix." << std::endl;
        }

        setq_points_list(q_points);

        uint Nqpoints = q_points.n_rows;

        std::cout << "Computing 2D dielectric matrix in the specified q points... \n" << std::flush;

        arma::mat ReciprocalVectors = this->trunreciprocalLattice_;
        uint nGs = ReciprocalVectors.n_rows;

        // In case the polarizability/dielectric matrix have been computed before with another routine, reshape to account for a different number of k points
        if (this->Chimatrix_.is_empty()) {
            this->Chimatrix_ = arma::cx_cube(nGs,nGs,Nqpoints,arma::fill::zeros);
        } else {
            this->Chimatrix_.reshape(nGs,nGs,Nqpoints);
        }

        if (this->epsilonmatrix_.is_empty()) {
            this->epsilonmatrix_ = arma::cx_cube(nGs,nGs,Nqpoints,arma::fill::zeros);
        } else {
            this->epsilonmatrix_.reshape(nGs,nGs,Nqpoints);
        }

        arma::cx_cube epsilonmatrix(Nqpoints,nGs,nGs,arma::fill::zeros);
        arma::cx_mat auxvec(nGs,nGs,arma::fill::eye);

        arma::imat indecesqg(Nqpoints*nGs*(nGs+1)/2,3,arma::fill::zeros);

        arma::imat indecesg(nGs*(nGs+1)/2,2,arma::fill::zeros);

        // Generates all the combinations of (G,G') indices
        uint i = 0;
        for (uint g = 0; g < nGs; g++){
            for (uint g2 = g; g2 < nGs; g2++){
                indecesqg.row(i)(0) = g;
                indecesqg.row(i)(1) = g2;
                i++;
            }
        }

        for (uint iq = 0; iq < Nqpoints; iq++){

            arma::rowvec q = q_points.row(iq);
            diagonalizeKQ(q);

            #pragma omp parallel for 
            for (uint ig = 0; ig < nGs*(nGs+1)/2; ig++){
                uint g  = indecesqg.row(ig)(0);
                uint g2 = indecesqg.row(ig)(1);

                arma::rowvec G = ReciprocalVectors.row(g);                
                arma::rowvec G2 = ReciprocalVectors.row(g2);

                std::complex<double> Chi = 0.0;

                if (is_d_finite) {
                    Chi = compute_quasi2D_PolarizabilityMatrixElement(q, G, G2, d);
                }
                else {
                    Chi = compute_2D_PolarizabilityMatrixElement(q, G, G2);
                }
                
                this->Chimatrix_.slice(iq).row(g)(g2) = Chi;
                this->Chimatrix_.slice(iq).row(g2)(g) = std::conj(Chi);

                double potentialg = std::sqrt(coulomb_2D_FT(q + G)) * std::sqrt(coulomb_2D_FT(q + G2)); // double potentialg = coulomb_2D_FT(q + G);
                double kroneckerdelta = g == g2? 1 : 0;

                this->epsilonmatrix_.slice(iq).row(g)(g2) = kroneckerdelta - potentialg*Chi;
                this->epsilonmatrix_.slice(iq).row(g2)(g) = kroneckerdelta - potentialg*std::conj(Chi);
            }

        }

        std::cout << "Done.\n" << std::endl;
    }

    auto stop_dielectric_matrix_mesh = high_resolution_clock::now();
    auto duration_dielectric_matrix_mesh = duration_cast<milliseconds>(stop_dielectric_matrix_mesh - start);

    std::cout << "Done in " << duration_dielectric_matrix_mesh.count()/1000.0  << " s." << std::endl << std::flush;
}

/**
 * Method to invert the static dielectric matrix in the list of q points.
 * @return void
*/
void ExcitonTB::invertDielectricMatrix(){

    auto start = high_resolution_clock::now();

    if (this->mode_ == "realspace"){
        std::cout << "Numerical screening in real space not available yet. Terminating." << std::endl;
        std::exit(0);
    }

    if (this->mode_ == "reciprocalspace"){

        if (this->epsilonmatrix_.n_rows != this->epsilonmatrix_.n_cols) {
            throw std::runtime_error("epsilonmatrix_ slices must be square");
        }

        uint dim = this->epsilonmatrix_.n_rows;
        uint Nqtotal = this->epsilonmatrix_.n_slices; // The number of q points can be different from the BZ mesh size

        if (Nqtotal < 1) {
            std::cout << "Dielectric matrix must have been computed at least at one point." << std::endl;
            exit(0);
        }

        arma::cx_mat auxvec(dim, dim, arma::fill::eye);

        std::cout << "\nInverting the dielectric matrix... " << std::flush;

        this->invalidateScreeningCaches();
        this->Invepsilonmatrix_.set_size(dim, dim, Nqtotal);

        #pragma omp parallel for
        for (uint iq = 0; iq < Nqtotal; iq++){
            this->Invepsilonmatrix_.slice(iq) = arma::solve(this->epsilonmatrix_.slice(iq),auxvec);
        }
    }

    auto stop = high_resolution_clock::now();
    auto duration_inversion = duration_cast<milliseconds>(stop - start);

    std::cout << "Done in " << duration_inversion.count()/1000.0 << " s." << std::endl;
}

/**
 * Method to compute the (G,G') matrix element of the static dielectric function at the specified momentum vector q.
 * @details Computes the 2D version.
 * @return void
*/
std::complex<double> ExcitonTB::computesingleDielectricFunctionMatrixElement() {

    if(mode == "realspace"){
        std::cout << "Numerical screening in real space not implemented. Terminating." << std::endl;
        std::exit(0);
    }

    if(mode == "reciprocalspace"){

        std::complex<double> Chi;

        arma::rowvec q = this->q_;

        arma::rowvec g = this->trunreciprocalLattice_.row(this->Gs_(0)); // Sets G
        arma::rowvec g2 = this->trunreciprocalLattice_.row(this->Gs_(1)); // Sets G'

        uint nk = this->nk_aux;
        int basisdim = system->basisdim;

        if (this->kpoints_aux.is_empty()) {
            std::cout << "Creating the coarser BZ mesh... " << std::flush;
            buildAuxiliaryMesh();
        }    
        arma::mat k_points = this->kpoints_aux_;

        this->eigveckqStack_ = arma::cx_cube(basisdim, basisdim, nk);
        this->eigvalkqStack_ = arma::mat(basisdim, nk);

        vec auxEigVal(basisdim);
        arma::cx_mat auxEigvec(basisdim, basisdim);

        std::cout << "Diagonalizing H0 for all k+q points ... " << std::flush;

        for (uint i = 0; i < nk; i++){
            arma::rowvec kq = k_points.row(i) + q;
            system->solveBands(kq, auxEigVal, auxEigvec);
            applyScissor(auxEigVal);

            auxEigvec = fixGlobalPhase(auxEigvec);
            this->eigvalkqStack_.col(i) = auxEigVal;
            this->eigveckqStack_.slice(i) = auxEigvec;
        };

        Chi = computesinglePolarizabilityMatrixElement(q, g, g2);

        double potential = std::sqrt(coulomb_2D_FT(q + g))*std::sqrt(coulomb_2D_FT(q + g2));

        std::complex<double> kroneckerdelta = this->Gs_(0) == this->Gs_(1) ? 1. : 0.;

        std::complex<double> epsilon =  kroneckerdelta - potential*Chi;

        std::cout << "\nepsilon_2D(q = " << std::setprecision(10) << q(0) << "," << q(1) << "," << q(2) << ") = " << std::setprecision(30) << std::real(epsilon) << " + i" << std::imag(epsilon) << std::endl;

        if (this->screeningMode_ == "q2d_legacy") {
            const double d = this->d_;
            if (d <= 0.0) {
                throw std::runtime_error("Averaged Q2D dielectric matrix requires positive thickness.");
            }
            std::complex<double> epsilon_Q2D =  kroneckerdelta - potential*compute_quasi2D_PolarizabilityMatrixElement(q, g, g2, d);
            std::cout << "\nepsilon_Q2D(d = " << d << ") = " << std::setprecision(17) << std::real(epsilon_Q2D) << " + i" << std::imag(epsilon_Q2D) << std::endl;
        }
    
        return epsilon;
    }  
    
    return 0.0;
}

/**
 * Method to compute the regularization of the screened potential W_00(q) at q = 0
 * @details Computes numerically the head element of the inverse dielectric matrix at q = 0
 */
void ExcitonTB::compute_ScreenedPotential_regularization(bool is_system_isotropic)
{
    if (system->ndim == 3){
        // Average of the screened kernel 1/(q.eps.q) over the sphere with the volume of one mesh cell, (2 pi)^3/(N Omega),
        // minus the q = 0 component of the Ewald short-range part, C sigma^2, which the short-range sum already holds
        const double volume = std::abs(system->unitCellArea);
        const double q0 = std::cbrt(6*PI*PI/(totalCells*volume)), C = ec*1E10/(eps0*volume);
        const int nu = 2000;
        double angular = 0;
        for (int i = 0; i < nu; i++){
            const double u = (i + 0.5)/nu;
            angular += 1/(epsPar_ + (epsPerp_ - epsPar_)*u*u)/nu;
        }
        this->W00_at_0_ = 3*C/(q0*q0)*angular - C*ewaldSigma_*ewaldSigma_;
        std::cout << "\nW00(q = 0) = " << this->W00_at_0_ << " eV (3D sphere average, q0 = " << q0 << " 1/Angstrom)" << std::endl;
        return;
    }

    std::cout << "\nComputing regularization for term W00(q = 0)... " << std::flush;

    // Takes the smallest nonzero q of the full mesh, whose spacing the submesh keeps
    arma::mat k_mat_aux = system->meshBZ;
    sortVectors(k_mat_aux);
    arma::rowvec q0 = this->percentage*k_mat_aux.row(1); 


    uint basisdim = this->system->basisdim;
    uint nk = this->nk_aux;

    double q0_norm = arma::norm(q0);
    arma::rowvec null_vector = {0., 0., 0.};

    std::cout << "\nchosen percentage = " << this->percentage << " " <<std::endl;
    std::cout << "regularization radius q0 = " << q0_norm << " " << std::endl;

    arma::mat ReciprocalVectors = this->trunreciprocalLattice_;

    if (this->percentage == 0.0) {
        this->W00_at_0_ = 0.0;
        std::cout << "W00(q = 0) = " << this->W00_at_0_ << " eV " << std::endl;
        return;
    }

    // Bare over screened interaction at q0 for each potential; the head follows from it.
    if (this->potential_ == "coulomb"){
        setRegularizedHead(q0_norm, coulomb_2D_FT(q0), 1.0);
        std::cout << "Done.\n" << std::endl;
        return;
    }

    if (this->potential_ == "keldysh"){
        setRegularizedHead(q0_norm, coulomb_2D_FT(q0), 1 + this->r0*q0_norm);
        std::cout << "Done.\n" << std::endl;
        return;
    }

    // Calculates the head element of the dielectric matrix at q = q_0

    arma::cx_mat auxvecsol(nGs,nGs,arma::fill::zeros);
    arma::cx_mat auxvec(nGs,nGs,arma::fill::eye);
    arma::cx_mat dielectric_matrix(nGs, nGs, arma::fill::zeros);

    arma::imat indecesg(nGs*(nGs+1)/2,2,arma::fill::zeros);
    
    int i = 0;
    for (uint g = 0; g < nGs; g++){
        for (uint g2 = g; g2 < nGs; g2++){
            indecesg.row(i)(0) = g;
            indecesg.row(i)(1) = g2;
            i++;
        }
    }

    vec auxEigVal(basisdim);
    arma::cx_mat auxEigvec(basisdim, basisdim);    

    if (this->eigveckqStack_.is_empty() && this->eigvalkqStack_.is_empty())
    {
        this->eigveckqStack_ = arma::cx_cube(basisdim, basisdim, nk);
        this->eigvalkqStack_ = arma::mat(basisdim, nk);
    }
    else if ((this->eigveckqStack_.n_slices != nk || (uint) this->eigvalkqStack_.n_rows != basisdim || (uint) this->eigvalkqStack_.n_cols != basisdim) || ((uint) this->eigvalKQStack_.n_rows != basisdim || this->eigvalKQStack_.n_cols != nk))
    {
        this->eigveckqStack_.reshape(basisdim, basisdim, nk);
        this->eigvalkqStack_.reshape(basisdim, nk);
    }

    const bool is_q2d_legacy = this->screeningMode_ == "q2d_legacy";
    const double d = this->d_;
    if (is_q2d_legacy && d <= 0.0) {
        throw std::runtime_error("Averaged Q2D dielectric matrix requires positive thickness.");
    }
    const bool is_d_finite = is_q2d_legacy && std::abs(d) > 1E-4;

    // Real part of 1/[epsilon^-1(q)]_00: diagonalize H(k+q) on the auxiliary mesh, fill the
    // (G,G') dielectric matrix at q and invert it.
    auto macroscopicDielectric = [&](const arma::rowvec& q) {
        std::cout << "Diagonalizing H(k+q) for every point k... " << std::flush;
        for (uint i = 0; i < (uint) nk; i++)
        {
            arma::rowvec kq = this->kpoints_aux.row(i) + q;
            system->solveBands(kq, auxEigVal, auxEigvec);
            applyScissor(auxEigVal);
            auxEigvec = fixGlobalPhase(auxEigvec);
            this->eigvalkqStack_.col(i) = auxEigVal;
            this->eigveckqStack_.slice(i) = auxEigvec;
        }

        #pragma omp parallel for
        for (uint i = 0; i < nGs*(nGs+1)/2; i++){

            int g = indecesg.row(i)(0);
            int g2 = indecesg.row(i)(1);

            arma::rowvec G = ReciprocalVectors.row(g);
            arma::rowvec G2 = ReciprocalVectors.row(g2);

            std::complex<double> Chi = 0.0;
            if (is_d_finite) {
                Chi = compute_quasi2D_PolarizabilityMatrixElement(q, G, G2, d);
            }
            else {
                Chi = compute_2D_PolarizabilityMatrixElement(q, G, G2);
            }

            double potentialg = std::sqrt(coulomb_2D_FT(q + G))*std::sqrt(coulomb_2D_FT(q + G2));
            double kroneckerdelta = g == g2? 1 : 0;

            dielectric_matrix.row(g)(g2) = kroneckerdelta - potentialg*Chi;
            dielectric_matrix.row(g2)(g) = kroneckerdelta - potentialg*std::conj(Chi);
        }

        auxvecsol = arma::solve(dielectric_matrix,auxvec);
        std::complex<double> head_element = 1.0/auxvecsol.row(0)(0);
        return std::real(head_element);
    };

    const double Re_head_element = macroscopicDielectric(q0);
    // If the system is anisotropic, repeat for a vector perpendicular to q0 with the same norm.
    const double Re_head_element_perp = is_system_isotropic ? Re_head_element
                                                            : macroscopicDielectric(arma::rowvec{-q0(1), q0(0), 0});

    // epsilon_M(q0) = 1/[epsilon^-1(q0)]_00, averaged over the two directions.
    setRegularizedHead(q0_norm, coulomb_2D_FT(q0), 0.5*(Re_head_element + Re_head_element_perp));
}

/**
 * Sets the q = 0 head W00_at_0_ by the disk-average rule shared by every screening mode, and
 * prints its inputs in one format.
 * @param q0 Radius of the disk around Gamma, 1/Angstrom.
 * @param V0 Bare 2D Coulomb interaction at q0, eV.
 * @param epsilon The mode's bare over screened interaction at q0.
 */
void ExcitonTB::setRegularizedHead(double q0, double V0, double epsilon){
    this->W00_at_0_ = regularizedHead(V0, epsilon);
    const std::streamsize precision = std::cout.precision(10);
    std::cout << "W00(q = 0) = " << this->W00_at_0_ << " eV (disk average: q0 = " << q0
              << " 1/Angstrom, V(q0) = " << V0 << " eV, epsilon(q0) = " << epsilon
              << ", x = " << epsilon - 1 << ")" << std::endl;
    std::cout.precision(precision);
}

/**
 * Method to initialize the BSE.
 * @details Calls the more general routine which allows
 * to specify a subset of the complete basis.
 */
void ExcitonTB::BShamiltonian()
{
    arma::imat basis = {};
    BShamiltonian(basis);
}

/**
 * Routine to compute the self-energy contribution to the bands used in the exciton computation.
 * @param Qtoggle toggle on whether to use Q in calculations. it is only set to zero when computing the correction to the band structure for exporting.
 * @param k/kp_index index of k/k' point for the computation of the shifted mot 
 * @param coefsK/Kp k/k' points in the definition of self-energy contribution
 * @return self energy contribution
 */
std::complex<double> ExcitonTB::selfenergyTerm(bool Qtoggle, uint64_t k_index, uint64_t kp_index, const arma::cx_vec& coefsK, const arma::cx_vec& coefsKp){

    std::complex<double> self = 0.0;
    if (this->selfenergy){
        // Hartree term at q = 0 from the converged (damped) lattice sum, see hartreeMotifFT
        const arma::cx_mat& motifFT0 = ftMotifHartree;
        arma::cx_vec coefsK3;
        arma::cx_mat motifFT3;
        if (mode == "realspace"){
            for (int v3 = 0; v3 < (int)valenceBands.n_elem; v3++){
                for (uint64_t k3_index = 0; k3_index < system->nk; k3_index++){
                    if (gauge == "atomic"){
                        coefsK3 = system_->latticeToAtomicGauge(eigvecKStack.slice(k3_index).col(v3), system->kpoints.row(k3_index));
                    }
                    else{
                        coefsK3 = eigvecKStack.slice(k3_index).col(v3);
                    }
                    uint64_t effective_k3_index = system_->findEquivalentPointBZ(system->kpoints.row(k3_index) - system->kpoints.row(k_index), ncell);
                    arma::cx_mat motifFT3 = (Qtoggle) ? this->ftMotifQ3.slice(effective_k3_index) : ftMotifStack.slice(effective_k3_index);
                    // if (Qtoggle){
                    //     arma::cx_mat motifFT3 = this->ftMotifQ3.slice(effective_k3_index);
                    // }
                    // else{
                    //     arma::cx_mat motifFT3 = ftMotifStack.slice(effective_k3_index);
                    //
                    // }
                    self = self + realSpaceInteractionTerm(coefsK, coefsK3 , coefsKp, coefsK3, motifFT0) - realSpaceInteractionTerm(coefsK, coefsK3, coefsK3, coefsKp, motifFT3);
                    
                };
            };
            return self;
        }
        else if (mode == "reciprocalspace"){
            for (int v3 = 0; v3 < (int)valenceBands.n_elem; v3++){
                for (uint64_t k3_index = 0; k3_index < system->nk; k3_index++){
                    if (gauge == "atomic"){
                        coefsK3 = system_->latticeToAtomicGauge(eigvecKStack.slice(k3_index).col(v3), system->kpoints.row(k3_index));
                    }
                    else{
                        coefsK3 = eigvecKStack.slice(k3_index).col(v3);
                    }
                    arma::rowvec k  = system->kpoints.row(k_index);
                    arma::rowvec k3 = system->kpoints.row(k3_index);
                    
                    // Direct (Hartree-like) term: q=0, analogous to motifFT0
                    std::complex<double> directTerm = reciprocalInteractionTerm(coefsK, coefsK3, coefsKp, coefsK3, k, k3, k, k3, this->potential_, this->nReciprocalVectors);
                    
                    // Exchange (Fock-like) term: q=k3-k, analogous to motifFT3
                    std::complex<double> exchangeTerm = reciprocalInteractionTerm(coefsK, coefsK3, coefsK3, coefsKp, k, k3, k3, k, this->potential_, this->nReciprocalVectors);
                    
                    self = self + directTerm - exchangeTerm;
                }
            }
            return self;
        }
        return self;
    }
    else{
        return self;
    }
};

/**
 * Completes, in place, a Hermitian matrix of which only the UPPER triangle (diagonal included, diagonal halved) has
 * been written, as the TDA loop of BShamiltonian does: H(j,i) = conj(H(i,j)) for i < j and H(i,i) = 2 Re H(i,i).
 * @details Gives the same matrix as H = H + H.t() (exactly; at most the sign of a zero imaginary part differs), but
 * without its full-size temporary: Armadillo evaluates H + H.t() into a second N x N matrix, so the peak memory of the
 * BSE was 2 x 16 N^2 bytes (measured), e.g. 282 GiB instead of 141 GiB at N = 97200. Tiled (64 x 64) so that the
 * strided reads of the upper triangle stay in cache; each thread writes its own column block of the lower triangle
 * and only reads the upper one, so there are no races.
 * @param H Square matrix, upper triangle filled, lower triangle overwritten.
 * @return void
 */
/**
 * Routine to list the bands present in a set of rows of the BSE basis.
 * @param rows Rows of the BSE basis.
 * @param col Band index (column of the band stack) of each row of the basis.
 * @return Sorted list of the bands, without repetitions.
 */
static std::vector<int> bandsOfRows(const std::vector<int>& rows, const std::vector<int>& col){
    std::vector<int> bands;
    for(unsigned int i = 0; i < rows.size(); i++){
        bands.push_back(col[rows[i]]);
    }
    std::sort(bands.begin(), bands.end());
    bands.erase(std::unique(bands.begin(), bands.end()), bands.end());
    return bands;
}

/**
 * Routine to find the position of a band in a sorted list of bands.
 * @param bands Sorted list of bands.
 * @param band Band to find.
 * @return Position of the band in the list.
 */
static int bandPosition(const std::vector<int>& bands, int band){
    return std::lower_bound(bands.begin(), bands.end(), band) - bands.begin();
}

static void hermitianCompleteUpperInPlace(arma::cx_mat& H){
    const arma::uword n = H.n_rows;
    const arma::uword bs = 64;
    #pragma omp parallel for schedule(dynamic)
    for(arma::uword jb = 0; jb < n; jb += bs){
        const arma::uword je = std::min(n, jb + bs);
        for(arma::uword ib = jb; ib < n; ib += bs){
            const arma::uword ie = std::min(n, ib + bs);
            for(arma::uword j = jb; j < je; j++){
                for(arma::uword i = std::max(ib, j + 1); i < ie; i++){
                    H.at(i, j) = std::conj(H.at(j, i));
                }
            }
        }
    }
    for(arma::uword i = 0; i < n; i++){
        H.at(i, i) = std::complex<double>(2.0*std::real(H.at(i, i)), 0.0);
    }
}

/**
 * Initialize BSE hamiltonian matrix and kinetic matrix.
 * @details Instead of calculating the energies and coeficients dinamically, which
 * is too expensive, instead we first calculate those for each k, save them
 * in the heap, and then call them consecutively as we build the matrix.
 * Analogously, we calculate the Fourier transform of the potential beforehand,
 * saving it in the stack so that it can be later called in the matrix element
 * calculation.
 * Also note that this routine involves a omp parallelization when building the matrix.
 * @param basis Subset of the exciton basis to build the BSE. If none, defaults to
 * the complete or original basis.
 * @return void
 */
/**
 * Method to build the Tamm-Dancoff BSE matrix in real space, k pair by k pair.
 * @details For a pair of k points the direct term of all the band pairs is D = Zc^T M(k' - k) Zv, where Zc and Zv
 * are the densities conj(c_k+Q) c_k'+Q and conj(v_k') v_k summed over the orbitals of each atom. The exchange
 * term is X = A^T M(-Q) conj(A), with A the density conj(c_k+Q) v_k of each basis element. Only the upper
 * triangle of the matrix (diagonal included) is written, as in BShamiltonian. Used without self-energy.
 * @param basis Matrix with the BSE basis elements {v, c, k} as rows.
 * @param K Matrix to store the BSE Hamiltonian.
 * @return void
 */
void ExcitonTB::realSpaceKernelTDA(const arma::imat& basis, arma::cx_mat& K){

    int N = basis.n_rows;
    int natoms = system->natoms;
    int norb = system->basisdim;
    int nk = system->nk;

    // Sum over the orbitals of each atom
    arma::mat atomSum(natoms, norb, arma::fill::zeros);
    int alpha = 0;
    for(int a = 0; a < natoms; a++){
        for(int o = 0; o < system->orbitals(system->motif(a, 3)); o++){
            atomSum(a, alpha) = 1.0;
            alpha++;
        }
    }
    // With one orbital per site (Wannier90 input) the sum over orbitals is the identity
    bool onePerSite = (natoms == norb);

    std::vector<int> vcol(N), ccol(N);
    std::vector<std::vector<int>> rowsOfK(nk);
    for(int i = 0; i < N; i++){
        vcol[i] = bandToIndex[basis(i, 0)];
        ccol[i] = bandToIndex[basis(i, 1)];
        rowsOfK[basis(i, 2)].push_back(i);
    }

    // Coefficients of every band at each k point, in the gauge used by BShamiltonian
    std::vector<arma::cx_mat> coefK(nk), coefKQ(nk);
    #pragma omp parallel for schedule(dynamic)
    for(int kk = 0; kk < nk; kk++){
        if(rowsOfK[kk].empty()){
            continue;
        }
        if(gauge == "atomic"){
            coefK[kk].set_size(norb, eigvecKStack.n_cols);
            coefKQ[kk].set_size(norb, eigvecKQStack.n_cols);
            for(unsigned int b = 0; b < eigvecKStack.n_cols; b++){
                coefK[kk].col(b) = system_->latticeToAtomicGauge(eigvecKStack.slice(kk).col(b), system->kpoints.row(kk));
            }
            for(unsigned int b = 0; b < eigvecKQStack.n_cols; b++){
                coefKQ[kk].col(b) = system_->latticeToAtomicGauge(eigvecKQStack.slice(kk).col(b), system->kpoints.row(kk));
            }
        }
        else{
            coefK[kk] = eigvecKStack.slice(kk);
            coefKQ[kk] = eigvecKQStack.slice(kk);
        }
    }

    // Exchange densities A and the product M(-Q) conj(A), computed once
    arma::cx_mat A, MA;
    if(this->exchange){
        A.set_size(natoms, N);
        #pragma omp parallel for
        for(int i = 0; i < N; i++){
            int kk = basis(i, 2);
            A.col(i) = atomSum*(arma::conj(coefKQ[kk].col(ccol[i])) % coefK[kk].col(vcol[i]));
        }
        MA = this->ftMotifQ*arma::conj(A);
    }

    // k pairs with some element i <= j
    std::vector<std::pair<int, int>> pairs;
    for(int ka = 0; ka < nk; ka++){
        for(int kb = 0; kb < nk; kb++){
            if(!rowsOfK[ka].empty() && !rowsOfK[kb].empty() && rowsOfK[ka].front() <= rowsOfK[kb].back()){
                pairs.push_back(std::make_pair(ka, kb));
            }
        }
    }

    #pragma omp parallel for schedule(dynamic)
    for(uint64_t p = 0; p < pairs.size(); p++){
        int ka = pairs[p].first;
        int kb = pairs[p].second;
        const std::vector<int>& rowsA = rowsOfK[ka];
        const std::vector<int>& rowsB = rowsOfK[kb];
        int kdiff = system_->findEquivalentPointBZ(system->kpoints.row(kb) - system->kpoints.row(ka), ncell);
        const arma::cx_mat M(const_cast<std::complex<double>*>(ftMotifStack.slice_memptr(kdiff)), natoms, natoms, false, true);

        // Bands present at each k point
        std::vector<int> cA = bandsOfRows(rowsA, ccol);
        std::vector<int> cB = bandsOfRows(rowsB, ccol);
        std::vector<int> vA = bandsOfRows(rowsA, vcol);
        std::vector<int> vB = bandsOfRows(rowsB, vcol);

        // Conduction densities conj(c_a(k)) c_b(k'), column a*|cB| + b
        arma::cx_mat P(norb, cA.size()*cB.size());
        for(unsigned int a = 0; a < cA.size(); a++){
            for(unsigned int b = 0; b < cB.size(); b++){
                P.col(a*cB.size() + b) = arma::conj(coefKQ[ka].col(cA[a])) % coefKQ[kb].col(cB[b]);
            }
        }
        arma::cx_mat Zc = onePerSite ? P : arma::cx_mat(atomSum*P);

        // Valence densities conj(v_b(k')) v_a(k), column a*|vB| + b
        P.set_size(norb, vA.size()*vB.size());
        for(unsigned int a = 0; a < vA.size(); a++){
            for(unsigned int b = 0; b < vB.size(); b++){
                P.col(a*vB.size() + b) = arma::conj(coefK[kb].col(vB[b])) % coefK[ka].col(vA[a]);
            }
        }
        arma::cx_mat Zv = onePerSite ? P : arma::cx_mat(atomSum*P);

        arma::cx_mat D = Zc.st()*M*Zv;

        arma::cx_mat X;
        if(this->exchange){
            arma::uvec ia(rowsA.size()), jb(rowsB.size());
            for(unsigned int r = 0; r < rowsA.size(); r++){
                ia(r) = rowsA[r];
            }
            for(unsigned int r = 0; r < rowsB.size(); r++){
                jb(r) = rowsB[r];
            }
            X = A.cols(ia).st()*MA.cols(jb);
        }

        for(unsigned int r = 0; r < rowsA.size(); r++){
            int i = rowsA[r];
            for(unsigned int s = 0; s < rowsB.size(); s++){
                int j = rowsB[s];
                if(i > j){
                    continue;
                }
                std::complex<double> Dij = D(bandPosition(cA, ccol[i])*cB.size() + bandPosition(cB, ccol[j]),
                                             bandPosition(vA, vcol[i])*vB.size() + bandPosition(vB, vcol[j]));
                std::complex<double> Xij = this->exchange ? X(r, s) : std::complex<double>(0.0);
                if(i == j){
                    K(i, j) = (eigvalKQStack.col(ka)(ccol[i]) - eigvalKStack.col(ka)(vcol[i]))/2. - (Dij - Xij)/2.;
                }
                else{
                    K(i, j) = - (Dij - Xij);
                }
            }
        }
    }
}

void ExcitonTB::BShamiltonian(const arma::imat& basis){

    arma::imat basisStates = this->basisStates;
    if (!basis.is_empty()){
        basisStates = basis;
    };
    // Any later quantity indexed by BSE basis row has to use these exact rows, not the
    // default basisStates: a subset or a reordering has the same dimension but a different
    // row-to-(v,c,k) map. Cleared here so a failed assembly cannot leave a stale basis behind.
    this->assembledBasis_.reset();

    if (this->mode == "reciprocalspace" && this->potential_ == "rpa") {
        if (this->screeningMode_ != "q2d_atomic" &&
            (this->Invepsilonmatrix_.is_empty() || this->Invepsilonmatrix_.is_zero())) {
            std::cout << "The Bethe-Salpeter Hamiltonian can not be initialized with the 'rpa' potential if the inverse of the dielectric matrix has not been computed. Terminating." << std::endl;
            exit(0);
        }
    }

    uint64_t basisDimBSE = basisStates.n_rows;

    // Full BSE (tammdancoff = false), Casida form. X lives on the resonant pairs P+ = {|v k, c k+Q>} and Y on the
    // antiresonant pairs P- = {c+_{v,k+Q} c_{c,k}} (momentum +Q as well, so the valence state sits at k+Q):
    //   M = [[A, B], [-B^H, -A2^*]],   K = s3 M = [[A, B], [B^H, A2^*]],   s3 = diag(1_N, -1_N),
    //   A_ij  = d_ij (e_c(k+Q) - e_v(k))   + <c_{k+Q} v'_{k'}   | v_k     c'_{k'+Q}> - <c_{k+Q} v'_{k'}   | c'_{k'+Q} v_k    >
    //   A2_ij = d_ij (e_c(k)   - e_v(k+Q)) + <c_k     v'_{k'+Q} | v_{k+Q} c'_{k'}  > - <c_k     v'_{k'+Q} | c'_{k'}   v_{k+Q}>
    //   B_ij  =                              <c_{k+Q} c'_{k'}   | v_k v'_{k'+Q}    > - <c_{k+Q} c'_{k'}   | v'_{k'+Q} v_k    >
    // (A2 = A(-Q) on P-, B rectangular P+ x P-; at Q = 0, A2 = A and B = B^T.) K is Hermitian; it is the Thouless
    // stability matrix, positive definite for a stable mean-field reference. The previous implementation used
    // Sander, Maggio & Kresse, PRB 92, 045209 (2015), Eq. 33 (Hermitian [[A,B],[B,A]]), but that form needs the
    // antiresonant orbitals at -k (their Eq. 32, phi_{n,-k} = phi*_{nk}); it was fed elements built at +k' and
    // completed with a conjugate transpose, which is gauge dependent and gapped the Goldstone mode of a
    // self-consistent Hartree-Fock ferromagnet by ~70 meV (exact TDHF: 0, Thouless 1960).
    // The band energies already carry the scissor (applyScissor right after each diagonalization).
    const bool fullBSE = !this->tammdancoff_;
    const bool finiteQ = arma::norm(this->Q) > 1E-12;
    if(fullBSE && mode != "realspace"){
        throw std::invalid_argument("BShamiltonian(): the full BSE (tammdancoff = false) is implemented in "
                                    "realspace mode only.");
    }
    if(fullBSE && finiteQ && this->selfenergy){
        throw std::invalid_argument("BShamiltonian(): the full BSE at finite Q with selfenergy = true is not "
                                    "implemented (the antiresonant block needs the self-energy at k+Q for the "
                                    "valence bands and at k for the conduction bands).");
    }

    // Full BSE: K (2N x 2N), factorized in place (L replaces it). The pivoted factorization (zero modes) and the
    // dense eigensolvers (S) need one more matrix of the same size; the block Krylov solver does not.
    double estimated_gb = fullBSE
    ? (2.0*(double)basisDimBSE)*(2.0*(double)basisDimBSE)*16.0/(1ULL<<30)
    : (double)basisDimBSE*(double)basisDimBSE*16.0/(1ULL<<30);
    std::cout << "BSE dimension: " << (fullBSE ? 2*basisDimBSE : basisDimBSE) << std::endl;
    std::cout << "Estimated memory requirement for Bethe-Salpeter matrix: " << estimated_gb << " GB"<< std::endl;

    if (this->mode == "reciprocalspace"){

        if (this->potential_ == "coulomb" || (this->exchange && (this->exchangePotential_ == "coulomb" || this->exchangePotential_ == "ccoulomb"))){
            this->initializeEwald();
        }
        if (this->exchange && this->exchangePotential_ == "ccoulomb"){
            this->computeRemoteScreening();
        }

        uint nGs = system->truncateReciprocalSupercell(this->Gc_exciton_).n_rows;

        if ((uint) this->nReciprocalVectors != nGs) {
            std::cout << "The number of G vectors to compute the exciton " << this->nReciprocalVectors << " does not match with the number of G vectors in the reciprocal sublattice " << nGs  << " for the cutoff " << this->Gc_exciton_  << " angstrom^{-1}." << std::endl;
        }

        if (this->potential_ == "rpa" && this->screeningMode_ == "q2d_atomic") {
            this->ensureAtomicPlanes();
            if (!this->screeningCache_.atomicReady) {
                this->ensureAuxiliaryKStates();
                this->computeAtomicRegularization();
                this->buildAtomicWStack();
            }
            // Rebuilt on every assembly: it depends on Q and the band window, which change without invalidating caches.
            if (this->exchange && this->exchangePotential_ == "crpa") {
                std::cout << "Computing the exchange interaction at Q screened by the transitions outside the BSE window" << std::endl;
                this->ensureAuxiliaryKStates();
                this->screeningCache_.atomicExchangeW = this->computeAtomicAtQ(this->Q, true).W;
                this->eigveckStack_.reset(); this->eigvalkStack_.reset();
                this->eigveckqStack_.reset(); this->eigvalkqStack_.reset();
            }
        }
        else if (this->potential_ == "rpa" && this->screeningMode_ == "q2d_averaged") {
            // rpaFT indexes Wbar slices by q = k - k' on the full mesh, so they must be exactly that mesh.
            if (this->averagedWmatrix_.n_slices != system->meshBZ.n_rows ||
                this->averagedWmatrix_.n_rows != this->trunreciprocalLattice_.n_rows ||
                !arma::approx_equal(this->qpoints_list_, system->meshBZ, "absdiff", 0.0))
                throw std::runtime_error("q2d_averaged BSE: averaged interaction missing or not on the full q mesh.");
            std::cout << "Using q2d_averaged screened interaction Wbar in BSE." << std::endl;
            // Same head as q2d_atomic: 2 Re of the double z average of W at finite q0,
            // on the same interval that defines Wbar.
            this->ensureAtomicPlanes();
            this->ensureAuxiliaryKStates();
            this->computeAtomicRegularization();
        }
        else {
            this->compute_ScreenedPotential_regularization(this->isotropic);
        }
    }
    if (this->mode == "reciprocalspace"){
        // |k - k'| < qmax, also with a shift or a submesh. An image k - k' + G inside the cutoff, or the
        // shortest one, has |G| < Gc + 2 qmax
        const double qmax = 2*arma::max(arma::sqrt(arma::sum(arma::square(system->meshBZ), 1))) + arma::norm(this->Q);
        this->imageGVectors_ = system_->truncateReciprocalSupercell(this->Gc_exciton_ + 2*qmax);
    }
    HBS_ = fullBSE ? arma::zeros<cx_mat>(2*basisDimBSE, 2*basisDimBSE) : arma::zeros<cx_mat>(basisDimBSE, basisDimBSE);
    HBSres_.reset();
    HBScoup_.reset();
    choleskyL_.reset();
    choleskyLinv_.reset();
    useCholesky_ = false;
    casidaNullity_ = 0;
    // Exchange transform at +Q, needed by the Y-Y block at finite Q (ftMotifQ is the transform at -Q)
    arma::cx_mat ftMotifPlusQ = (fullBSE && finiteQ && this->exchange) ? arma::cx_mat(arma::conj(this->ftMotifQ)) : arma::cx_mat();
    const uint64_t N = basisDimBSE;

    // Tamm-Dancoff in real space without self-energy: built k pair by k pair
    if(!fullBSE && mode == "realspace" && !this->selfenergy){
        Progress assembly("Initializing Bethe-Salpeter matrix (dimension " + std::to_string(basisDimBSE) + ")", 1);
        realSpaceKernelTDA(basisStates, HBS_);
        hermitianCompleteUpperInPlace(HBS_);
        this->assembledBasis_ = basisStates;
        assembly.tick();
        assembly.finish();
        return;
    }

    // q2d_atomic: the direct term, minus the crpa exchange, is built here k pair by k pair and read in the loop below.
    const bool atomicKernel = this->mode == "reciprocalspace" && this->potential_ == "rpa" && this->screeningMode_ == "q2d_atomic";
    const bool crpaExchange = atomicKernel && this->exchange && this->exchangePotential_ == "crpa";
    if (atomicKernel) {
        this->atomicDirectKernel(basisStates, HBS_);
        if (crpaExchange) this->subtractAtomicScreenedExchange(basisStates, HBS_);
    }
    const bool needCoefficients = !atomicKernel || (this->exchange && !crpaExchange) || this->selfenergy;

    // To be able to parallelize over the triangular matrix, we build
    uint64_t loopLength = basisDimBSE*(basisDimBSE + 1)/2.;
    Progress assembly("Initializing Bethe-Salpeter matrix (dimension " + std::to_string(fullBSE ? 2*basisDimBSE : basisDimBSE) + ")", loopLength);

    // https://stackoverflow.com/questions/242711/algorithm-for-index-numbers-of-triangular-matrix-coefficients
    #pragma omp parallel for
    for(uint64_t n = 0; n < loopLength; n++){

        arma::cx_vec coefsK, coefsK2, coefsKQ, coefsK2Q;

        uint64_t ii = loopLength - 1 - n;
        uint64_t m  = floor((sqrt(8*ii + 1) - 1)/2);
        uint64_t i = basisDimBSE - 1 - m;
        uint64_t j = basisDimBSE - 1 - ii + m*(m+1)/2;

        uint64_t k_index = basisStates(i, 2);
        uint64_t v = bandToIndex[basisStates(i, 0)];
        uint64_t c = bandToIndex[basisStates(i, 1)];
        uint64_t kQ_index = k_index;

        uint64_t k2_index = basisStates(j, 2);
        uint64_t v2 = bandToIndex[basisStates(j, 0)];
        uint64_t c2 = bandToIndex[basisStates(j, 1)];
        uint64_t k2Q_index = k2_index;

        // Using the atomic gauge
        if(!needCoefficients){}
        else if(gauge == "atomic"){
            coefsK = system_->latticeToAtomicGauge(eigvecKStack.slice(k_index).col(v), system->kpoints.row(k_index));
            coefsKQ = system_->latticeToAtomicGauge(eigvecKQStack.slice(kQ_index).col(c), system->kpoints.row(kQ_index));
            coefsK2 = system_->latticeToAtomicGauge(eigvecKStack.slice(k2_index).col(v2), system->kpoints.row(k2_index));
            coefsK2Q = system_->latticeToAtomicGauge(eigvecKQStack.slice(k2Q_index).col(c2), system->kpoints.row(k2Q_index));
        }
        else{
            coefsK = eigvecKStack.slice(k_index).col(v);
            coefsKQ = eigvecKQStack.slice(kQ_index).col(c);
            coefsK2 = eigvecKStack.slice(k2_index).col(v2);
            coefsK2Q = eigvecKQStack.slice(k2Q_index).col(c2);
        }

        std::complex<double> D = 0.0, X = 0.0, selfcond = 0.0, selfval = 0.0;
        arma::cx_mat motifFT;
        if (mode == "realspace"){
            uint64_t effective_k_index = system_->findEquivalentPointBZ(system->kpoints.row(k2_index) - system->kpoints.row(k_index), ncell);
            motifFT = ftMotifStack.slice(effective_k_index);
            // Direct and exchange terms for resonant block of BSE matrix
            D = realSpaceInteractionTerm(coefsKQ, coefsK2, coefsK2Q, coefsK, motifFT);
            if(this->exchange){
                X = realSpaceInteractionTerm(coefsKQ, coefsK2, coefsK, coefsK2Q, this->ftMotifQ);
            }
        }
        else if (mode == "reciprocalspace"){
            arma::rowvec k = system->kpoints.row(k_index);
            arma::rowvec k2 = system->kpoints.row(k2_index);
            D = atomicKernel ? HBS_(i, j) : reciprocalInteractionTerm(coefsK, coefsK2, coefsKQ, coefsK2Q, k, k2, k + Q, k2 + Q, this->potential_, this->nReciprocalVectors, true);
            if(this->exchange && !crpaExchange){
                if (atomicKernel && this->exchangePotential_ == "coulomb")
                    X = atomicExchangeTerm(coefsK2Q, coefsK2, coefsKQ, coefsK, k2 + Q, k2, k + Q, k);
                else
                    X = reciprocalInteractionTerm(coefsK2Q, coefsK2, coefsKQ, coefsK, k2 + Q, k2, k + Q, k, this->exchangePotential_, this->nReciprocalVectors);
            }
        }
        // Self-energy terms (diagonal in the band and k of the spectator particle)
        if(this->selfenergy){
            bool testval  = (kQ_index == k2Q_index and v == v2);
            bool testcond = (k_index  == k2_index  and c == c2);
            if (testval){
                selfcond = selfenergyTerm(true,  kQ_index, k2_index, coefsKQ, coefsK2Q);
            }
            if (testcond){
                selfval  = selfenergyTerm(false, k2_index, k_index,  coefsK2, coefsK);
            }
        }

        if(!fullBSE){
            if (i == j){
                HBS_(i, j) = ((eigvalKQStack.col(kQ_index)(c) + selfcond) - (eigvalKStack.col(k_index)(v) + selfval))/2.
                             - (D - X)/2.;
            }
            else{
                HBS_(i, j) = - (D - X);
            }
            assembly.tick();
            continue;
        }

        // ---- Full BSE: every element of K is written explicitly (no symmetrisation afterwards) ----
        // Coefficients in the same gauge convention as coefsK/coefsKQ above
        auto coefs = [&](bool shifted, uint64_t kidx, uint64_t band) -> arma::cx_vec {
            const arma::cx_cube& stack = shifted ? eigvecKQStack : eigvecKStack;
            if(gauge == "atomic"){
                return system_->latticeToAtomicGauge(stack.slice(kidx).col(band), system->kpoints.row(kidx));
            }
            return stack.slice(kidx).col(band);
        };
        // States of the antiresonant pairs: c at k, v at k+Q
        arma::cx_vec cY_i = coefs(false, k_index, c),  vY_i = coefs(true, k_index, v);
        arma::cx_vec cY_j = coefs(false, k2_index, c2), vY_j = coefs(true, k2_index, v2);

        // A (resonant-resonant)
        std::complex<double> Aij = - (D - X);
        if (i == j){
            Aij = std::real((eigvalKQStack.col(kQ_index)(c) + selfcond)
                            - (eigvalKStack.col(k_index)(v) + selfval) - (D - X));
        }
        HBS_(i, j) = Aij;
        HBS_(j, i) = std::conj(Aij);

        // A2 = A(-Q) on the antiresonant pairs; K holds A2^*
        std::complex<double> A2ij = Aij;
        if (finiteQ){
            std::complex<double> D2 = realSpaceInteractionTerm(cY_i, vY_j, cY_j, vY_i, motifFT);     // k3-k1 = k'-k
            std::complex<double> X2 = 0.0;
            if(this->exchange){
                X2 = realSpaceInteractionTerm(cY_i, vY_j, vY_i, cY_j, ftMotifPlusQ);                 // k3-k1 = +Q
            }
            A2ij = - (D2 - X2);
            if (i == j){
                A2ij = std::real(eigvalKStack.col(k_index)(c) - eigvalKQStack.col(kQ_index)(v) - (D2 - X2));
            }
        }
        HBS_(N + i, N + j) = std::conj(A2ij);
        HBS_(N + j, N + i) = A2ij;

        // B (resonant i, antiresonant j):  <c_{k+Q} c'_{k'}| v_k v'_{k'+Q}> - <c_{k+Q} c'_{k'}| v'_{k'+Q} v_k>
        std::complex<double> Bij = - realSpaceInteractionTerm(coefsKQ, cY_j, vY_j, coefsK, motifFT);    // k3-k1 = k'-k
        if(this->exchange){
            Bij += realSpaceInteractionTerm(coefsKQ, cY_j, coefsK, vY_j, this->ftMotifQ);                // k3-k1 = -Q
        }
        HBS_(i, N + j) = Bij;
        HBS_(N + j, i) = std::conj(Bij);
        if (i != j){
            // B (resonant j, antiresonant i); B = B^T at Q = 0
            std::complex<double> Bji = Bij;
            if (finiteQ){
                Bji = - realSpaceInteractionTerm(coefsK2Q, cY_i, vY_i, coefsK2, arma::conj(motifFT));   // k3-k1 = k-k'
                if(this->exchange){
                    Bji += realSpaceInteractionTerm(coefsK2Q, cY_i, coefsK2, vY_i, this->ftMotifQ);     // k3-k1 = -Q
                }
            }
            HBS_(j, N + i) = Bji;
            HBS_(N + i, j) = std::conj(Bji);
        }
        assembly.tick();
    }
    if(fullBSE){
        this->assembledBasis_ = basisStates;
        assembly.finish();
        reduceCasida();
        return;
    }

    // Lower triangle from the upper one in place, as HBS + HBS.t() without the full-size temporaries
    hermitianCompleteUpperInPlace(HBS_);
    if (this->screeningMode_ == "q2d_atomic" && this->potential_ == "rpa") {
        for (arma::uword row = 0; row < HBS_.n_rows; ++row) {
            for (arma::uword col = 0; col < HBS_.n_cols; ++col) {
                const std::complex<double> value = HBS_(row, col);
                if (!std::isfinite(std::real(value)) || !std::isfinite(std::imag(value))) {
                    throw std::runtime_error("q2d_atomic BSE: non-finite Hamiltonian element.");
                }
            }
        }

    }
    this->assembledBasis_ = basisStates;
    assembly.finish();
};

/**
 * Reduction of the full (Casida) BSE M = s3 K, K = [[A, B], [B^H, A2^*]] (built in HBS_), to a Hermitian problem.
 * @details If K = L L^H with L (2N x r) of full column rank, the nonzero eigenvalues of M = s3 L L^H are those of
 * S = L^H s3 L (r x r, Hermitian): S u = w u  <=>  M x = w x with x = s3 L u / sqrt|w|, normalised so that
 * x^H s3 x = sign(w). No inverse and no square root of w^2 is needed.
 *  - K positive definite (stable mean-field reference): plain Cholesky, r = 2N, S has N positive and N negative
 *    eigenvalues (Sylvester).
 *  - K positive SEMIdefinite (exact zero modes, e.g. the Goldstone mode of a self-consistent broken-symmetry
 *    reference, Thouless 1960): pivoted Cholesky (zpstrf), r = 2N - g. The g null vectors of K are the zero modes
 *    of M; they are not of the form s3 L u when their symplectic norm is nonzero (a ferromagnet's Goldstone mode:
 *    <[S+, S-]> ~ <Sz> != 0), so they are computed explicitly and stored in casidaNullVectors_ (orthonormal).
 *  - K indefinite: the reference is unstable for this kernel; no Hermitian reduction exists and HBS_ is set to the
 *    full non-Hermitian M (solved with eig_gen in diagonalizeRaw).
 * On return: useCholesky_ = true -> choleskyL_ = L (rows in the original order), casidaNullity_ = g, HBS_ empty;
 * S is formed only if a dense eigensolver needs it (formCasidaS). The plain factorization is done in place, so K
 * and L never coexist; if it fails, K is restored from its untouched upper triangle for the pivoted one.
 */
void ExcitonTB::reduceCasida(){

#ifdef XATU_ILP64
    check_lapack_ilp64();
#endif
    lapack_int n2 = HBS_.n_rows;
    lapack_int N = n2/2;
    char uplo = 'L';
    lapack_int info = 0;
    std::cout << "Reducing the full BSE (Casida form) to a Hermitian problem... " << std::flush;

    casidaNullVectors_.reset();
    choleskyTriangular_ = false;
    arma::cx_vec kdiag = HBS_.diag();
    zpotrf_(&uplo, &n2, HBS_.memptr(), &n2, &info);     // in place on the lower triangle
    arma::cx_mat L;
    lapack_int rank = n2;
    std::vector<lapack_int> piv;
    if (info == 0){
        L = std::move(HBS_);
        HBS_.reset();
        choleskyTriangular_ = true;
        std::cout << "K positive definite, Cholesky." << std::endl;
    }
    else{
        // Restore K (Hermitian) from its upper triangle, which zpotrf does not touch, and the saved diagonal
        HBS_.diag() = kdiag;
        #pragma omp parallel for
        for (lapack_int col = 0; col < n2; col++){
            for (lapack_int row = col + 1; row < n2; row++){
                HBS_(row, col) = std::conj(HBS_(col, row));
            }
        }
        // Pivoted Cholesky for the semidefinite case
        L = HBS_;
        piv.resize(n2);
        std::vector<double> work(2*n2);
        double tol = -1.0;            // LAPACK default: n * eps * max(diag K)
        zpstrf_(&uplo, &n2, L.memptr(), &n2, piv.data(), &rank, &tol, work.data(), &info);
        for (auto& p : piv) p -= 1;   // Fortran -> C indexing
        // Verify: the Schur complement left after `rank` steps must vanish, otherwise K is indefinite
        // Accept residuals up to 1e-8 max(diag K): a mean field converged to ~1e-11 eV (or on a denser mesh) leaves
        // K negative by ~1e-9 eV along its zero modes, which moves frequencies by <~1e-4 eV even for a Jordan pair;
        // a genuinely unstable reference leaves residuals of order the instability (e.g. 2.45 eV for an SCF stopped
        // 27 meV short of self-consistency).
        double maxdiag = std::max(1.0, arma::max(arma::abs(arma::real(HBS_.diag()))));
        double restol = std::max(10.0*n2*std::numeric_limits<double>::epsilon(), 1E-8)*maxdiag;
        double resmax = 0.0;
        lapack_int nt = n2 - rank;
        if (nt > 0){
            arma::uvec t(nt);
            for (int a = 0; a < nt; a++) t(a) = piv[rank + a];
            arma::cx_mat Lt = L.submat(rank, 0, n2 - 1, rank - 1);
            arma::cx_mat R = HBS_.submat(t, t) - Lt*Lt.t();
            resmax = arma::abs(R).max();
        }
        if (resmax > restol){
            std::cout << std::endl;
            std::cerr << "WARNING (full BSE): K = [[A,B],[B^H,A(-Q)^*]] is not positive semidefinite (Schur complement "
                      << resmax << " eV after " << rank << " of " << n2 << " pivots, tolerance " << restol << " eV). The mean-field reference is "
                      << "unstable for this interaction kernel (Thouless stability matrix), so some BSE frequencies "
                      << "are imaginary or belong to negative-energy modes. Usual cause: a mean-field solution that "
                      << "is not self-consistent with the BSE kernel (unconverged SCF, or a different interaction). "
                      << "Solving the full non-Hermitian problem instead." << std::endl;
            L.reset();
            // M = s3 K
            HBS_.rows(N, n2 - 1) *= -1.0;
            useCholesky_ = false;
            casidaNullity_ = 0;
            return;
        }
        HBS_.reset();
        // zpstrf leaves the original strict upper triangle in place
        #pragma omp parallel for
        for (int col = 1; col < rank; col++){
            L.col(col).head(col).zeros();
        }
        // Null vectors of K: P^T K P = L L^H with L = [L11; L21]  =>  y = [-L11^{-H} L21^H; I_g], z = P y
        lapack_int g = n2 - rank;
        if (g > 0){
            arma::cx_mat Y(n2, g, arma::fill::zeros);
            arma::cx_mat rhs = L.submat(rank, 0, n2 - 1, rank - 1).t();   // L21^H (rank x g)
            char side = 'L', lo = 'L', tr = 'C', dg = 'N';
            std::complex<double> alpha(1.0, 0.0);
            lapack_int ldb = rank;
            ztrsm_(&side, &lo, &tr, &dg, &rank, &g, &alpha, L.memptr(), &n2, rhs.memptr(), &ldb);
            for (int a = 0; a < rank; a++) Y.row(piv[a]) = -rhs.row(a);
            for (int b = 0; b < g; b++) Y(piv[rank + b], b) = 1.0;
            arma::cx_mat Rz;
            arma::qr_econ(casidaNullVectors_, Rz, Y);
        }
        // Undo the pivoting: K = (P L)(P L)^H, row a of L belongs to original index piv[a]
        arma::cx_mat Lp(n2, rank);
        for (int a = 0; a < n2; a++){
            Lp.row(piv[a]) = L.row(a).head(rank);
        }
        L = std::move(Lp);
        if (rank == n2){
            std::cout << "K positive definite (pivoted Cholesky)." << std::endl;
        }
        else{
            std::cout << "K positive semidefinite with " << n2 - rank << " zero mode(s), pivoted Cholesky "
                      << "(residual " << resmax << " eV, tolerance " << restol << " eV)." << std::endl;
        }
    }
    // Zero the strict upper triangle left by zpotrf (the pivoted factor was cleaned above)
    if (piv.empty()){
        #pragma omp parallel for
        for (int col = 1; col < n2; col++){
            L.col(col).head(col).zeros();
        }
    }
    choleskyL_ = std::move(L);
    casidaNullity_ = (uint64_t)(n2 - rank);
    useCholesky_ = true;
}

/**
 * S = L^H s3 L = L_+^H L_+ - L_-^H L_-  (L_+ / L_- = rows of the resonant / antiresonant pairs), into HBS_.
 * Needed only by the dense eigensolvers ('diag', 'zheevr_lapack', or 'zheevr' where the block Krylov solver does not
 * apply); costs two zherk and one more matrix of the size of K.
 */
void ExcitonTB::formCasidaS(){
    lapack_int n2 = choleskyL_.n_rows, N = n2/2, rank = choleskyL_.n_cols;
    arma::cx_mat S(rank, rank);
    char up = 'U', trans = 'C';
    lapack_int ld = n2;
    double one = 1.0, zero = 0.0, mone = -1.0;
    zherk_(&up, &trans, &rank, &N, &one,  choleskyL_.memptr(),     &ld, &zero, S.memptr(), &rank);
    zherk_(&up, &trans, &rank, &N, &mone, choleskyL_.memptr() + N, &ld, &one,  S.memptr(), &rank);
    #pragma omp parallel for
    for (lapack_int col = 0; col < rank; col++){
        for (lapack_int row = col + 1; row < rank; row++){
            S(row, col) = std::conj(S(col, row));
        }
    }
    HBS_ = std::move(S);
}

/**
 * Routine to write the self energy contribution to each band to a file. Creates a matrix named selfen with nk rows and bands columns.
 * Each row is organized as selfenergy(band0) selfenergy(band1) ....
 * @param file Pointer to file.
 * 
 * 
 * @return void
 */
void ExcitonTB::writeBandSelfEnergy(FILE* file){
    arma::cx_vec coefsK;
    arma::cx_mat selfen = arma::zeros<cx_mat>(system->nk, (int)bands.n_elem);
    for (uint64_t k_index = 0; k_index < system->nk; k_index++){
        arma::rowvec kpoint = system->kpoints.row(k_index);
        fprintf(file, "%11.7lf\t%11.7lf\t%11.7lf\t", kpoint(0), kpoint(1), kpoint(2));
        
        for (int bandindex = 0; bandindex < (int)bands.n_elem; bandindex++){
            if (gauge == "atomic"){
                coefsK = system_->latticeToAtomicGauge(eigvecKStack.slice(k_index).col(bandindex), system->kpoints.row(k_index));
            }
            else{
                coefsK = eigvecKStack.slice(k_index).col(bandindex);
            }
            selfen(k_index, bandindex) = selfenergyTerm(false, k_index, k_index, coefsK, coefsK);
            fprintf(file, "%11.7lf\t%11.7lf\t", real(selfen(k_index, bandindex)), imag(selfen(k_index, bandindex)));
        }
        fprintf(file, "\n");
    }
};


/**
 * Solves the full BSE prepared by reduceCasida().
 * @details Output convention (unchanged, used by Result::resonantOffset): eigval holds 2m values, m antiresonant
 * ones (negative, ascending) followed by m resonant ones (ascending); column j of eigvec is the 2N-vector (X; Y)
 * of eigval(j), normalised to X^H X - Y^H Y = +1 (resonant) or -1 (antiresonant). At finite Q the antiresonant
 * values are minus the excitation energies at -Q (on the k+Q-shifted mesh), not a mirror of the resonant ones.
 * Exact zero modes (pivoted case) are reported as resonant with energy ~0 and unit Euclidean norm (their
 * symplectic norm vanishes). Methods: 'diag' (all eigenvalues of S), 'zheevr' (nstates on each side of the
 * middle of the spectrum of S); 'davidson' is redirected to 'zheevr' (the wanted eigenvalues of S are interior).
 * At Q = 0 without zero modes the dense solver computes only the resonant side and the antiresonant states are
 * their exact mirrors (Y^*, X^*), -w.
 * 'zheevr' with a plain Cholesky factor and nstates small against the dimension uses the block Krylov solver on
 * S^-1 = L^-1 s3 L^-H (two triangular solves per block, no S, no tridiagonal reduction); otherwise, or with
 * 'zheevr_lapack', the dense LAPACK solver on S (zhetrd + MRRR for the wanted index range, see
 * hermitian_eig_index_range in davidson.cpp).
 */
void ExcitonTB::diagonalizeCasida(std::string method, int nstates, arma::vec& eigval, arma::cx_mat& eigvec){

    // The non-Hermitian solver (eig_gen) is enabled up to this dimension; it needs ~3 x 16 x n^2 bytes (96 GB
    // here) and has not been validated above it.
    const int64_t NONHERM_MAX_DIM = 46340;
    if (method == "sparse"){
        throw std::runtime_error("diagonalizeRaw(): Lanczos method is only supported with TDA. "
                                 "Use method='diag' or method='zheevr' for the full BSE.");
    }
    if (method == "davidson"){
        std::cout << "Note: Davidson targets extremal eigenvalues, the full BSE needs interior ones; using zheevr." << std::endl;
        method = "zheevr";
    }

    if (useCholesky_){
        int64_t r = choleskyL_.n_cols;
        int64_t N = choleskyL_.n_rows/2;
        // Zero modes (null vectors of K, pivoted case): split by the sign of their symplectic norm x^H s3 x.
        // With g+ / g- / g0 positive / negative / zero-norm ones, S = L^H s3 L has N - g- - g0 negative
        // eigenvalues, g0 zeros (the same zero-norm null vectors again, Jordan case; dropped) and N - g+ - g0
        // positive ones (Sylvester).
        arma::cx_mat Zres, Zneg;
        int64_t gp = 0, gm = 0, g0 = 0;
        if (casidaNullVectors_.n_cols > 0){
            arma::cx_mat sZ = casidaNullVectors_;
            sZ.rows(N, 2*N - 1) *= -1.0;
            arma::cx_mat Gm = casidaNullVectors_.t()*sZ;
            arma::vec mu;
            arma::cx_mat Cm;
            arma::eig_sym(mu, Cm, arma::cx_mat(0.5*(Gm + Gm.t())));
            arma::cx_mat Wz = casidaNullVectors_*Cm;
            std::vector<arma::uword> ip, im;
            for (arma::uword a = 0; a < mu.n_elem; a++){
                if (mu(a) > 1E-6){ Wz.col(a) /= std::sqrt(mu(a)); ip.push_back(a); gp++; }
                else if (mu(a) < -1E-6){ Wz.col(a) /= std::sqrt(-mu(a)); im.push_back(a); gm++; }
                else { ip.push_back(a); g0++; }
            }
            Zres = Wz.cols(arma::uvec(std::vector<arma::uword>(ip.begin(), ip.end())));
            Zneg = Wz.cols(arma::uvec(std::vector<arma::uword>(im.begin(), im.end())));
            std::cout << "Zero modes of K: " << gp << " with positive, " << gm << " with negative and " << g0
                      << " with zero symplectic norm." << std::endl;
            casidaNullVectors_.reset();
        }
        int64_t nNegS = N - gm - g0;    // ascending spectrum of S: [0, nNegS) negative, [nNegS, first) zeros
        int64_t first = N - gm;         // first positive eigenvalue of S
        // Scale of S, for the zero-mode tolerance: max_j (L^H L)_jj
        double scaleS = 1.0;
        for (arma::uword col = 0; col < choleskyL_.n_cols; col++){
            scaleS = std::max(scaleS, std::pow(arma::norm(choleskyL_.col(col)), 2));
        }
        arma::vec lam;
        arma::cx_mat U;
        int64_t i0 = 0;
        bool solved = false;
        // Finite Q only: at Q = 0 a broken-symmetry reference has (near-)zero modes (Goldstone, Thouless 1960). When
        // the plain factorization passes them through rounding, S^-1 is too ill conditioned for the iteration (on the
        // 9x9 AFM it stagnated at a relative residual of 5e-8), and zheevr handles them directly.
        if (method == "zheevr" && allowKrylov_ && choleskyTriangular_ && gp + gm + g0 == 0 && arma::norm(this->Q) > 1E-12
            && krylov_applicable(r, 2*(int64_t)nstates)){
            // Modes closest to zero frequency = both ends of the spectrum of S^-1 = L^-1 s3 L^-H
            int64_t m = nstates;
            std::cout << "Estimated memory requirement for BSE diagonalization: "
                      << (16.0*(double)r*(double)r + 2.0*16.0*(double)r*(2.0*m + 4.0*krylov_block_size(r)))/(1ULL << 30) << " GB" << std::endl;
            std::cout << "Solving BSE with block Krylov iteration on S^-1 = L^-1 s3 L^-H (dimension " << r << ", "
                      << m << " states on each side)... " << std::flush;
            const arma::cx_mat& Lc = choleskyL_;
            auto op = [&Lc, N](arma::cx_mat& X){
                solve_lower(Lc, X, true);
                X.rows(N, 2*N - 1) *= -1.0;
                solve_lower(Lc, X, false);
            };
            arma::vec mu;
            KrylovReport rep;
            if (block_krylov_extremal(op, r, m, m, mu, U, 1E-9, rep)){
                arma::vec om = 1.0/mu;
                arma::uvec o = arma::sort_index(om);
                lam = om(o);
                U = U.cols(o);
                i0 = nNegS - m;
                solved = true;
                std::cout << "converged (" << rep.iterations << " iterations, " << rep.applications
                          << " vector solves, block " << rep.block << ", relative residual " << rep.residual << ")... " << std::flush;
            }
            else{
                std::cout << std::endl << "Note: the block Krylov solver did not converge (relative residual "
                          << rep.residual << " after " << rep.iterations << " iterations); using the dense LAPACK solver." << std::endl;
                U.reset();
            }
        }
        if (!solved && (method == "diag" || method == "zheevr")){
            // 'diag': every eigenpair; 'zheevr': nstates on each side of zero. At Q = 0 without zero modes
            // K = [[A,B],[B^*,A^*]], so the antiresonant solutions are exactly the mirrors (Y^*, X^*) of the resonant
            // ones: only the positive side of S is computed and the mirrors are built below (half the eigenvectors).
            const bool mirror = arma::norm(this->Q) <= 1E-12 && gp + gm + g0 == 0;
            formCasidaS();
            int64_t m = (method == "diag" || nstates <= 0) ? N : std::min<int64_t>(nstates, N);
            int il = mirror ? (int)(first + 1) : (int)std::max<int64_t>(1, nNegS - m + 1);
            int iu = (int)std::min<int64_t>(r, first + m);
            // Factor L (2N x r), S (r x r, then the Householder vectors) and the eigenvectors
            std::cout << "Estimated memory requirement for BSE diagonalization: "
                      << 16.0*(double)r*(2.0*(double)N + (double)r + (double)(iu - il + 1))/(1ULL << 30) << " GB" << std::endl;
            std::cout << "Solving BSE with " << (method == "diag" ? "exact" : "partial") << " diagonalization (zhetrd + MRRR) "
                      << "of the reduced Hermitian problem (dimension " << r << ", eigenvalues " << il << ".." << iu
                      << (mirror ? ", antiresonant states by symmetry" : "") << ")... " << std::flush;
            diagonalize_partial_range(lam, U, HBS_, il, iu);
            i0 = il - 1;
        }
        else if (!solved){
            throw std::invalid_argument("diagonalizeRaw(): unknown method '" + method + "'");
        }
        HBS_.reset();

        // x = s3 L u / sqrt|w|
        arma::cx_mat V;
        if (choleskyTriangular_){
            V = std::move(U);
            multiply_lower(choleskyL_, V);
        }
        else{
            V = choleskyL_ * U;
        }
        U.reset();
        choleskyL_.reset();
        V.rows(N, 2*N - 1) *= -1.0;
        double zeroTol = 1E3*std::numeric_limits<double>::epsilon()*scaleS;
        std::vector<arma::uword> res, neg;
        int nzero = 0, nbad = 0;
        for (arma::uword col = 0; col < lam.n_elem; col++){
            int64_t idx = i0 + col;
            if (idx >= nNegS && idx < first) continue;       // duplicates of zero-norm null vectors
            bool resonant = idx >= first;
            if (std::abs(lam(col)) > zeroTol){
                V.col(col) /= std::sqrt(std::abs(lam(col)));
                if ((resonant && lam(col) < 0) || (!resonant && lam(col) > 0)) nbad++;
            }
            else{
                // numerically zero frequency in the plain-Cholesky case (K singular to rounding): its symplectic
                // norm is not resolved, keep the Euclidean normalisation
                V.col(col) /= arma::norm(V.col(col));
                if (resonant) nzero++;
            }
            (resonant ? res : neg).push_back(col);
        }
        nzero += gp + g0;
        if (nzero > 0){
            std::cout << std::endl << "Note (full BSE): " << nzero << " resonant zero mode(s) (e.g. the Goldstone mode of a "
                      << "self-consistent broken-symmetry reference), reported with energy 0." << std::endl;
        }
        if (nbad > 0){
            std::cerr << "WARNING (full BSE): " << nbad << " eigenvalue(s) on the wrong side of zero for their branch "
                      << "(unexpected inertia of S); check the results." << std::endl;
        }
        // Resonant: zero modes (energy 0) then the positive eigenvalues of S; antiresonant: those closest to zero
        int64_t nzr = Zres.n_cols, nzn = Zneg.n_cols;
        int64_t m = nzr + (int64_t)res.size();
        int64_t nnAvail = nzn + (int64_t)neg.size();
        int64_t nn = std::min<int64_t>(m, nnAvail);
        int64_t npad = m - nn;
        arma::vec resVal(m);
        arma::cx_mat resVec(2*N, m);
        for (int64_t a = 0; a < nzr; a++){ resVal(a) = 0.0; resVec.col(a) = Zres.col(a); }
        for (int64_t a = 0; a < (int64_t)res.size(); a++){ resVal(nzr + a) = lam(res[a]); resVec.col(nzr + a) = V.col(res[a]); }
        arma::vec negVal(nnAvail);
        arma::cx_mat negVec(2*N, nnAvail);
        for (int64_t a = 0; a < (int64_t)neg.size(); a++){ negVal(a) = lam(neg[a]); negVec.col(a) = V.col(neg[a]); }
        for (int64_t a = 0; a < nzn; a++){ negVal(neg.size() + a) = 0.0; negVec.col(neg.size() + a) = Zneg.col(a); }
        eigval.set_size(2*m);
        eigvec.set_size(2*N, 2*m);
        for (int64_t a = 0; a < npad; a++){
            // placeholders (mirrored partners) when fewer antiresonant states were computed
            eigval(a) = -resVal(m - 1 - a);
            eigvec.col(a) = arma::join_cols(arma::conj(resVec.col(m - 1 - a).tail(N)), arma::conj(resVec.col(m - 1 - a).head(N)));
        }
        for (int64_t a = 0; a < nn; a++){
            eigval(npad + a) = negVal(nnAvail - nn + a);
            eigvec.col(npad + a) = negVec.col(nnAvail - nn + a);
        }
        eigval.subvec(m, 2*m - 1) = resVal;
        eigvec.cols(m, 2*m - 1) = resVec;
        return;
    }

    // ---- K indefinite: full non-Hermitian problem, HBS_ = M = s3 K ----
    int64_t n2 = HBS_.n_rows;
    int64_t N = n2/2;
    if (n2 > NONHERM_MAX_DIM){
        throw std::runtime_error("diagonalizeRaw(): the full BSE of dimension " + std::to_string(n2) + " has no Hermitian "
                                 "reduction (K indefinite, unstable reference, see the warning above) and exceeds the "
                                 "largest dimension the non-Hermitian solver is enabled for (" + std::to_string(NONHERM_MAX_DIM) + ").");
    }
    if (method != "diag"){
        std::cout << "Note: no Hermitian reduction exists (K indefinite); method '" << method
                  << "' replaced by the full non-Hermitian solver." << std::endl;
    }
    std::cout << "Estimated memory requirement for BSE diagonalization: "
              << 3.0*16.0*(double)n2*(double)n2/(1ULL << 30) << " GB" << std::endl;
    std::cout << "Solving BSE with the non-Hermitian solver (eig_gen, dimension " << n2 << ")... " << std::flush;
    arma::cx_vec w;
    arma::cx_mat V;
    arma::eig_gen(w, V, HBS_);
    HBS_.reset();
    double wmax = std::max(1.0, arma::max(arma::abs(w)));
    double tolI = 1E-9*wmax, tolN = 1E-8;
    std::vector<arma::uword> res, neg;
    int ncomplex = 0, nnegres = 0;
    double minres = 0.0, maxim = 0.0;
    for (arma::uword j = 0; j < w.n_elem; j++){
        arma::cx_vec x = V.col(j).head(N), y = V.col(j).tail(N);
        double nrm = std::real(arma::cdot(x, x) - arma::cdot(y, y));
        bool resonant;
        if (std::abs(nrm) > tolN){
            resonant = nrm > 0;
            V.col(j) /= std::sqrt(std::abs(nrm));
        }
        else{
            resonant = (std::abs(w(j).imag()) > tolI) ? (w(j).imag() > 0) : (w(j).real() >= 0);
        }
        if (std::abs(w(j).imag()) > tolI && resonant){ ncomplex++; maxim = std::max(maxim, std::abs(w(j).imag())); }
        if (resonant && w(j).real() < -tolI){ nnegres++; minres = std::min(minres, w(j).real()); }
        (resonant ? res : neg).push_back(j);
    }
    std::cerr << "WARNING (full BSE, unstable reference): " << ncomplex << " mode(s) with complex frequency (largest "
              << "|Im w| = " << maxim << " eV) and " << nnegres << " positive-norm mode(s) at negative energy (lowest "
              << minres << " eV). Energies are reported as Re(w): an unstable mode can therefore print as 0." << std::endl;
    auto byReal = [&](arma::uword a, arma::uword b){ return w(a).real() < w(b).real(); };
    std::sort(res.begin(), res.end(), byReal);
    std::sort(neg.begin(), neg.end(), byReal);
    if (res.size() != neg.size()){
        std::cerr << "WARNING (full BSE): " << res.size() << " resonant vs " << neg.size() << " antiresonant modes." << std::endl;
    }
    int64_t m = std::min(res.size(), neg.size());
    eigval.set_size(2*m);
    eigvec.set_size(n2, 2*m);
    for (int64_t a = 0; a < m; a++){
        arma::uword s = neg[neg.size() - m + a];
        eigval(a) = w(s).real();
        eigvec.col(a) = V.col(s);
        eigval(m + a) = w(res[a]).real();
        eigvec.col(m + a) = V.col(res[a]);
    }
}

/**
 * Routine to diagonalize the BSE and return a Result object.
 * @param method Method to diagonalize the BSE, either 'diag' (standard diagonalization) 
 * 'davidson' (iterative diagonalization), 'sparse' (Lanczos) or 'zheevr' (lowest states only,
 * for BSE dimensions beyond the reach of 'diag').
 * @param nstates Number of states to be stored from the diagonalization.
 * @return Result object storing the exciton energies and states.
 */
ResultTB* ExcitonTB::diagonalizeRaw(std::string method, int nstates){

    const bool reduced = !this->tammdancoff_ && useCholesky_ && !choleskyL_.empty();   // full BSE, factor of K kept
    if (!reduced && (HBS.empty() || HBS.is_zero())){
        throw std::invalid_argument("diagonalizeRaw(): BSE Hamiltonian is not initialized.");
    }
    // 'zheevr_lapack': the dense LAPACK solver, never the block Krylov solver
    allowKrylov_ = true;
    if (method == "zheevr_lapack"){
        method = "zheevr";
        allowKrylov_ = false;
    }
#ifdef XATU_ILP64
    check_lapack_ilp64();
#endif

    const auto start = std::chrono::steady_clock::now();
    arma::vec eigval;
    arma::cx_mat eigvec;

    if (!this->tammdancoff_){
        diagonalizeCasida(method, nstates, eigval, eigvec);
        HBS_.reset();
        std::printf("Done in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        std::fflush(stdout);
        return new ResultTB(this, eigval, eigvec);
    }

    uint64_t basisDimBSE = this->basisStates.n_rows;
    // The z-plane decomposition needs HBS after the diagonalization: keep it unchanged
    const bool keepHBS = atomicZDecompositionRequested();
    // 'diag' (every eigenpair) takes the dense route of 'zheevr': tridiagonal reduction + MRRR + back-transformation,
    // O(N) workspace and the eigenvectors as the only other N x N matrix. zheevd (Armadillo's eig_sym) needs three
    // more N x N matrices and was ~5x slower (N = 8100: 217 s against 41 s).
    const bool allStates = (method == "diag");
    int64_t nwanted = allStates ? (int64_t)basisDimBSE : std::min<int64_t>(nstates, basisDimBSE);
    if (nwanted <= 0) nwanted = basisDimBSE;
    const bool useKrylov = (method == "zheevr") && allowKrylov_ && !keepHBS && krylov_applicable((long long)basisDimBSE, nwanted);
    const double gb = 1.0/(1ULL << 30), dimBSE = (double)basisDimBSE;
    double estimated_gb = 0.0;
    if (useKrylov){
        // H factorized in place + the Krylov basis and its image (basis size: wanted + 7 blocks)
        double dmax = std::min<double>(dimBSE, (double)nwanted + 7.0*krylov_block_size(basisDimBSE));
        estimated_gb = (16.0*dimBSE*dimBSE + 2.0*16.0*dimBSE*dmax + 16.0*dimBSE*nwanted)*gb;
    }
    else if (method == "diag" || method == "zheevr"){
        // H (holds the Householder vectors) + eigenvectors (+ a copy of H for the z-plane decomposition)
        estimated_gb = (16.0*dimBSE*dimBSE*(keepHBS ? 2.0 : 1.0) + 16.0*dimBSE*(double)nwanted)*gb;
    }
    else if (method == "davidson"){
        int max_sub = std::max(10 * nstates, 50);
        estimated_gb = 3.0*dimBSE*max_sub*16.0*gb;   // V, AV, ritz
    }
    if (estimated_gb > 0){
        std::cout << "Estimated memory requirement for BSE diagonalization: " << estimated_gb << " GB" << std::endl;
    }

    std::cout << "Solving BSE with ";
    if (method == "diag" || method == "zheevr"){
        bool solved = false;
        if (useKrylov){
            // Lowest states = largest eigenvalues of H^-1 = L^-H L^-1. The factorization is in place on the lower
            // triangle; the upper triangle (read by zheevr) and the saved diagonal keep H for the fallback.
            arma::cx_vec hdiag = HBS_.diag();
            long long info = cholesky_lower_inplace(HBS_);
            if (info == 0){
                std::cout << "block Krylov iteration on H^-1 (Cholesky factor, " << nwanted << " states)... " << std::flush;
                const arma::cx_mat& Lc = HBS_;
                auto op = [&Lc](arma::cx_mat& X){
                    solve_lower(Lc, X, false);
                    solve_lower(Lc, X, true);
                };
                arma::vec mu;
                KrylovReport rep;
                if (block_krylov_extremal(op, basisDimBSE, 0, nwanted, mu, eigvec, 1E-9, rep)){
                    arma::vec ev = 1.0/mu;
                    arma::uvec o = arma::sort_index(ev);
                    eigval = ev(o);
                    eigvec = eigvec.cols(o);
                    solved = true;
                    std::cout << "converged (" << rep.iterations << " iterations, " << rep.applications
                              << " vector solves, block " << rep.block << ", relative residual " << rep.residual << ")... " << std::flush;
                }
                else{
                    std::cout << std::endl << "Note: the block Krylov solver did not converge (relative residual "
                              << rep.residual << " after " << rep.iterations << " iterations); using the dense LAPACK solver... " << std::flush;
                }
            }
            else{
                std::cout << std::endl << "Note: the TDA matrix is not positive definite (Cholesky failed at column "
                          << info << "); using the dense LAPACK solver... " << std::flush;
            }
            if (!solved){
                HBS_.diag() = hdiag;
                eigvec.reset();
            }
        }
        if (!solved){
            std::cout << (allStates ? "exact diagonalization" : "partial diagonalization") << " (zhetrd + MRRR)... " << std::flush;
            arma::cx_mat HBS_mutable = keepHBS ? arma::cx_mat(HBS_) : std::move(HBS_);
            diagonalize_partial(eigval, eigvec, HBS_mutable, (int)nwanted);
        }
    }
    else if (method == "davidson"){
        std::cout << "Davidson method... " << std::flush;
        
        davidson_method_new(eigval, eigvec, HBS, nstates);
    }
    else if (method == "sparse"){
        std::cout << "Lanczos method... " << std::flush;
        
        arma::cx_vec cx_eigval;
        eigs_opts opts;
        opts.maxiter = 10000;
        opts.tol     = 1e-10;
        
        arma::eigs_gen(cx_eigval, eigvec, arma::sp_cx_mat(HBS), nstates, "sr", opts);
        
        double max_imag = arma::max(arma::abs(arma::imag(cx_eigval)));
        if(max_imag > 1e-6){
            std::cerr << "Warning: Lanczos returned significant imaginary eigenvalue "
            << "components (max=" << max_imag << "). "
            << "Results may be inaccurate for degenerate states. "
            << "Consider using method='diag' or method='zheevr/davidson'." << std::endl;
        }
        eigval = arma::real(cx_eigval);
        
        // eigs_gen does not guarantee sorted output
        arma::uvec idx = arma::sort_index(eigval, "ascend");
        eigval = eigval(idx);
        eigvec = eigvec.cols(idx);
    }
    
    std::printf("Done in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    std::fflush(stdout);

    return new ResultTB(this, eigval, eigvec);
}

/**
 * Routine to diagonalize the BSE and return a Result object.
 * @details Wrapper for the diagonalizeRaw method, which returns a raw pointer.
 * We wrap it into a unique pointer to avoid memory leaks.
 * @param method Method to diagonalize the BSE, either 'diag' (standard diagonalization) 
 * 'davidson' (iterative diagonalization) or 'sparse' (Lanczos).
 * @param nstates Number of states to be stored from the diagonalization.
 * @return Result object storing the exciton energies and states.
 */ 
std::unique_ptr<ResultTB> ExcitonTB::diagonalize(std::string method, int nstates){
    return std::unique_ptr<ResultTB>(diagonalizeRaw(method, nstates));
}

// ------------- Routines to compute Fermi Golden Rule -------------

/**
 * Method to compute density of states associated to non-interacting electron-hole pairs.
 * Considers only the bands defined as the basis for excitons.
 * @param energy Energy at which we evaluate the pair DoS.
 * @param delta Broadening used to smooth the DoS.
 * @return DoS at E.
 */
double ExcitonTB::pairDensityOfStates(double energy, double delta) const {
    
    double dos = 0;
    for(int v = 0; v < (int)valenceBands.n_elem; v++){
        for(int c = 0; c < (int)conductionBands.n_elem; c++){
            for(uint i = 0; i < system->nk; i++){

                uint vband = bandToIndex.at(valenceBands(v)); // Unsigned integer 
                uint cband = bandToIndex.at(conductionBands(c));

                double stateEnergy = eigvalKStack.col(i)(cband) - eigvalKStack.col(i)(vband);
                dos += -PI*imag(rGreenF(energy, delta, stateEnergy));
            };
        }
    }
    dos /= (system->a * totalCells);

    return dos;
}


/** 
 * Routine to compute and write to a file the density of states of non-interacting e-h pairs.
 * @param file Pointer to file.
 * @param delta DoS broadening.
 * @param n Number of points on which we evaluate the DoS.
 * @return void
 */
void ExcitonTB::writePairDOS(FILE* file, double delta, int n){

    double eMin = eigvalKStack.min();
    double eMax = eigvalKQStack.max();
    arma::vec energies = arma::linspace(0, (eMax - eMin)*1.1, n);
    for (double energy : energies){
        double dos = pairDensityOfStates(energy, delta);
        fprintf(file, "%f\t%f\n", energy, dos);
    }
}


/**
 * Routine to compute the non-interacting electron-hole edge pair associated to a given energy.
 * @details We run a search algorithm to find which k value matches the given energy.
 * @param energy Energy at which we want the non-interacting e-h pair.
 * @param gapEnergy Values of the gap at all kpoints.
 * @param side Whether to obtain the pair at +k or -k.
 * @return Vec of coefficients in e-h pair basis associated to desired pair.
 */
cx_vec ExcitonTB::ehPairCoefs(double energy, const vec& gapEnergy, std::string side){

    cx_vec coefs = arma::zeros<cx_vec>(system->nk);
    int closestKindex = -1;
    double eDiff;
    double currentEnergy = gapEnergy(0) - energy;

    for(uint n = 1; n < system->nk/2; n++){
        
        eDiff = gapEnergy(n) - energy;
        if(abs(eDiff) < abs(currentEnergy)){
            closestKindex = n;
            currentEnergy = eDiff;
        };
    };
    std::cout << closestKindex << std::endl;
    std::cout << "Selected k: " << system->kpoints(closestKindex) << "\t" << closestKindex << std::endl;
    std::cout << "Closest gap energy: " << gapEnergy(closestKindex) << std::endl;
    // By virtue of band symmetry, we expect n < nk/2

    if(side == "left"){
        coefs(closestKindex) = 1.;
    }
    else if(side == "right"){
        coefs(system->nk - 1 - closestKindex) = 1.;
    }

    std::cout << "Energy gap (-k): " << gapEnergy(closestKindex) << std::endl;
    std::cout << "Energy gap (k): " << gapEnergy(system->nk - 1 - closestKindex) << std::endl;

    return coefs;
};

/**
 * Method to compute the transition rate from one exciton to a general non-interacting electron-hole pair.
 * @param targetExciton Exciton object representing the final system->
 * @param initialState Exciton state (coefficients) from which the transition happens.
 * @param finalState Final exciton state in the transition.
 * @param energy Energy of the initial exciton state.
 * @return Transition rate from initialState to finalState.
 */ 
double ExcitonTB::fermiGoldenRule(const ExcitonTB& targetExciton, 
                                  const arma::cx_vec& initialState, 
                                  const arma::cx_vec& finalState, double energy){

    double transitionRate = 0;
    arma::imat initialBasis = basisStates;
    arma::imat finalBasis = targetExciton.basisStates;
    cx_mat W = arma::zeros<cx_mat>(finalBasis.n_rows, initialBasis.n_rows);

    // -------- Main loop (W initialization) --------
    #pragma omp parallel for schedule(static, 1) collapse(2)
    for (arma::uword i = 0; i < finalBasis.n_rows; i++){
        for (arma::uword j = 0; j < initialBasis.n_rows; j++){

            arma::cx_vec coefsK, coefsK2, coefsKQ, coefsK2Q;

            int vf = targetExciton.bandToIndex.at(finalBasis(i, 0));
            int cf = targetExciton.bandToIndex.at(finalBasis(i, 1));
            double kf_index = finalBasis(i, 2);
            
            int vi = bandToIndex[initialBasis(j, 0)];
            int ci = bandToIndex[initialBasis(j, 1)];
            double ki_index = initialBasis(j, 2);

            // Using the atomic gauge
            if(gauge == "atomic"){
                coefsK = system_->latticeToAtomicGauge(
                    targetExciton.eigvecKStack.slice(kf_index).col(vf), system->kpoints.row(kf_index));
                coefsKQ = system_->latticeToAtomicGauge(
                    targetExciton.eigvecKQStack.slice(kf_index).col(cf), system->kpoints.row(kf_index));
                coefsK2 = system_->latticeToAtomicGauge(
                    eigvecKStack.slice(ki_index).col(vi), system->kpoints.row(ki_index));
                coefsK2Q = system_->latticeToAtomicGauge(
                    eigvecKQStack.slice(ki_index).col(ci), system->kpoints.row(ki_index));
            }
            else{
                coefsK = targetExciton.eigvecKStack.slice(kf_index).col(vf);
                coefsKQ = targetExciton.eigvecKQStack.slice(kf_index).col(cf);
                coefsK2 = eigvecKStack.slice(ki_index).col(vi);
                coefsK2Q = eigvecKQStack.slice(ki_index).col(ci);
            }

            std::complex<double> D, X;
            if (mode == "realspace"){
                int effective_k_index = system_->findEquivalentPointBZ(
                    system->kpoints.row(ki_index) - system->kpoints.row(kf_index), ncell);
                arma::cx_mat motifFT = ftMotifStack.slice(effective_k_index);
                D = realSpaceInteractionTerm(coefsKQ, coefsK2, coefsK2Q, coefsK, motifFT);
                X = 0;

            }
            else if (mode == "reciprocalspace"){
                arma::rowvec k = system->kpoints.row(kf_index);
                arma::rowvec k2 = system->kpoints.row(ki_index);
                D = reciprocalInteractionTerm(coefsK, coefsK2, coefsKQ, coefsK2Q, k, k2, k, k2, this->potential_, this->nReciprocalVectors);
                X = 0;
            }
            
            W(i, j) = - (D - X);                
        };
    };

    double delta = 2.4/(2*ncell); // Adjust delta depending on number of k points
    double rho = targetExciton.pairDensityOfStates(energy, delta);
    std::cout << "DoS value: " << rho << endl;
    double hbar = 6.582119624E-16; // Units are eV*s

    transitionRate = 2*PI*std::norm(arma::cdot(finalState, W*initialState))*rho/hbar;

    return transitionRate;
}


/**
 * Method to identify a k point corresponding to a non-interacting electron-hole pair in the defined system
 * with the energy specified.
 * @param targetExciton Exciton object representing the general final states in the transition.
 * @param energy Energy of the initial state.
 * @param side Whether the transition takes place to an state with +k or -k.
 * @param increasing Used to specify whether the gap increases or decreases with k.
 * @return k vector of the equivalent electron-hole pair.
*/
arma::rowvec ExcitonTB::findElectronHolePair(const ExcitonTB& targetExciton,
                                             double energy, std::string side, bool increasing) {
    double n = 10;
    arma::rowvec min_k, max_k, kmin, kmax;
    arma::uword nk = system->nk;
    if (side == "right") {
        min_k = system->kpoints.row(nk/2);
        max_k = -system->kpoints.row(0);
    } else if (side == "left") {
        max_k = system->kpoints.row(0);
        min_k = system->kpoints.row(nk/2 - 1);
    }
    
    arma::rowvec k;
    double threshold = 1E-8;
    arma::vec eigval;
    arma::cx_mat eigvec;
    int currentIndex = 0;
    double currentEnergy = 0, vEnergy, cEnergy, gap, prevGap = 0;
    double prevEnergy = currentEnergy;
    const int historySize = 4;
    
    while (abs(currentEnergy - energy) > threshold) {
        std::vector<arma::cx_mat> prevEigvecs,  prevEigvecsQ;
        std::vector<arma::vec>    prevSpinZs,   prevSpinZsQ;
        std::vector<arma::vec>    prevEigvals,  prevEigvalsQ;
        
        for (double i = 0; i <= n; i++) {
            k = min_k * (1 - i/n) + max_k * i/n;
            
            targetExciton.system->solveBands(k, eigval, eigvec);
            targetExciton.applyScissor(eigval);
            if (bandTracking_ && !prevEigvecs.empty()) {
                targetExciton.system->trackBands(prevEigvecs, prevSpinZs, prevEigvals,
                                                 eigvec, eigval, bandTrackingThreshold_);
            }
            if (bandTracking_) {
                int nb = eigvec.n_cols;
                arma::vec sz(nb);
                for (int ib = 0; ib < nb; ib++)
                    sz(ib) = targetExciton.system->expectedSpinZValue(eigvec.col(ib));
                prevEigvecs.push_back(eigvec);
                prevSpinZs.push_back(sz);
                prevEigvals.push_back(eigval);
                if ((int)prevEigvecs.size() > historySize) {
                    prevEigvecs.erase(prevEigvecs.begin());
                    prevSpinZs.erase(prevSpinZs.begin());
                    prevEigvals.erase(prevEigvals.begin());
                }
            }
            
            arma::vec eigvalBands = eigval(targetExciton.bandList);
            vEnergy = eigvalBands(0);
            
            if (arma::norm(Q) != 0) {
                arma::rowvec kQ = k + Q;
                arma::cx_mat eigvecQ;
                arma::vec    eigvalQ;
                targetExciton.system->solveBands(kQ, eigvalQ, eigvecQ);
                targetExciton.applyScissor(eigvalQ);
                if (bandTracking_ && !prevEigvecsQ.empty()) {
                    targetExciton.system->trackBands(prevEigvecsQ, prevSpinZsQ, prevEigvalsQ,
                                                     eigvecQ, eigvalQ, bandTrackingThreshold_);
                }
                if (bandTracking_) {
                    int nb = eigvecQ.n_cols;
                    arma::vec szQ(nb);
                    for (int ib = 0; ib < nb; ib++)
                        szQ(ib) = targetExciton.system->expectedSpinZValue(eigvecQ.col(ib));
                    prevEigvecsQ.push_back(eigvecQ);
                    prevSpinZsQ.push_back(szQ);
                    prevEigvalsQ.push_back(eigvalQ);
                    if ((int)prevEigvecsQ.size() > historySize) {
                        prevEigvecsQ.erase(prevEigvecsQ.begin());
                        prevSpinZsQ.erase(prevSpinZsQ.begin());
                        prevEigvalsQ.erase(prevEigvalsQ.begin());
                    }
                }
                eigvalBands = eigvalQ(targetExciton.bandList);
            }
            
            cEnergy = eigvalBands(1);
            gap = cEnergy - vEnergy;
            
            if (!increasing && (gap <= energy) && (prevGap > energy)) {
                currentIndex = i;
                currentEnergy = gap;
                kmin = min_k * (1 - (currentIndex - 1)/n) + max_k * (currentIndex - 1)/n;
                kmax = min_k * (1 - (currentIndex + 1)/n) + max_k * (currentIndex + 1)/n;
            }
            if (increasing && (gap > energy) && (prevGap <= energy)) {
                currentIndex = i;
                currentEnergy = gap;
                kmin = min_k * (1 - (currentIndex - 1)/n) + max_k * (currentIndex - 1)/n;
                kmax = min_k * (1 - (currentIndex + 1)/n) + max_k * (currentIndex + 1)/n;
            }
            prevGap = gap;
        }
        
        k = min_k * (1 - currentIndex/n) + max_k * currentIndex/n;
        min_k = kmin;
        max_k = kmax;
        arma::cout << "Current edge pair energy: " << currentEnergy << arma::endl;
        arma::cout << "Target energy: " << energy << "\n" << arma::endl;
        if (currentEnergy == prevEnergy) n += 1;
        prevEnergy = currentEnergy;
    }
    
    arma::cout << "k: " << k << arma::endl;
    return k;
}

/**
 * Method to compute the transition to an edge e-h pair with the same energy (up to some error) as the bulk exciton.
 * @param targetExciton Exciton object representing the general final states in the transition.
 * @param initialState Exciton state from which the transition happens.
 * @param energy Energy of the initial state.
 * @param side Whether the transition takes place to an state with +k or -k.
 * @param increasing Used to specify whether the gap increases or decreases with k.
 * @return Transition rate from the initial exciton state to a non-interacting e-h pair.
 */
double ExcitonTB::edgeFermiGoldenRule(const ExcitonTB& targetExciton, 
                                      const arma::cx_vec& initialState, 
                                      double energy, std::string side, bool increasing){

    double transitionRate = 0;
    arma::imat initialBasis = basisStates;

    arma::rowvec k = findElectronHolePair(targetExciton, energy, side, increasing);

    arma::vec eigval;
    arma::cx_mat eigvec;
    arma::cx_vec coefsK, coefsKQ;

    targetExciton.system->solveBands(k, eigval, eigvec);
    targetExciton.applyScissor(eigval);

    eigvec = fixGlobalPhase(eigvec);
    eigvec = eigvec.cols(targetExciton.bandList);
    coefsK = eigvec.col(0);

    if(arma::norm(Q) != 0){
        arma::rowvec kQ = k + Q;
        targetExciton.system->solveBands(kQ, eigval, eigvec);
        targetExciton.applyScissor(eigval);

        eigvec = fixGlobalPhase(eigvec);
        eigvec = eigvec.cols(targetExciton.bandList);
    }
    coefsKQ = eigvec.col(1);

    bool computeOccupations = true;
    if (computeOccupations){
        //////// Specific for Bi ribbon; must be deleted afterwards.
        int N = targetExciton.system->basisdim;
        double l_e_edge_occ = arma::norm(coefsKQ.subvec(0, 15));
        double r_e_edge_occ = arma::norm(coefsKQ.subvec(N - 16, N - 1));
        double l_h_edge_occ = arma::norm(coefsK.subvec(0, 15));
        double r_h_edge_occ = arma::norm(coefsK.subvec(N - 16, N - 1));

        std::cout << "left e occ.: " << l_e_edge_occ << "\nright e occ: " << r_e_edge_occ << std::endl;
        std::cout << "Total e occ.: " << std::sqrt(l_e_edge_occ*l_e_edge_occ + r_e_edge_occ*r_e_edge_occ) << arma::endl;
        std::cout << "--------------------------------------" << std::endl;
        std::cout << "left h occ.: " << l_h_edge_occ << "\nright h occ: " << r_h_edge_occ << std::endl;
        std::cout << "Total h occ.: " << std::sqrt(l_h_edge_occ*l_h_edge_occ + r_h_edge_occ*r_h_edge_occ) << arma::endl;
        std::cout << "--------------------------------------" << std::endl;
        std::cout << "Total e-h pair edge occu.: " << std::sqrt(l_e_edge_occ*l_e_edge_occ + r_e_edge_occ*r_e_edge_occ) + 
                    std::sqrt(l_h_edge_occ*l_h_edge_occ + r_h_edge_occ*r_h_edge_occ) << std::endl;
    }
    
    // Now compute motif FT using k of edge pair
    const arma::mat cells = interactionCells();
    potptr potential = this->potential_ == "coulomb" ? &ExcitonTB::screenedCoulomb : selectPotential(this->potential_);

    int natoms = system->natoms;
    arma::cx_cube ftMotifStack = arma::cx_cube(natoms, natoms, system->kpoints.n_rows);
    
    #pragma omp parallel for collapse(2)
    for(uint i = 0; i < system->nk; i++){
        for(int fAtomIndex = 0; fAtomIndex < natoms; fAtomIndex++){
            for(int sAtomIndex = fAtomIndex; sAtomIndex < natoms; sAtomIndex++){
                ftMotifStack(fAtomIndex, sAtomIndex, i) = 
                motifFourierTransform(fAtomIndex, sAtomIndex, system->kpoints.row(i) - k, cells, potential);
                ftMotifStack(sAtomIndex, fAtomIndex, i) = conj(ftMotifStack(fAtomIndex, sAtomIndex, i));
            }   
        }
    }
    
    arma::cx_vec W = arma::zeros<arma::cx_vec>(initialBasis.n_rows);

    // -------- Main loop (W initialization) --------
    // #pragma omp parallel for
    for (uint i = 0; i < initialBasis.n_rows; i++){

        arma::cx_vec coefsK2, coefsK2Q;
        
        int vi = bandToIndex[initialBasis(i, 0)];
        int ci = bandToIndex[initialBasis(i, 1)];
        double ki_index = initialBasis(i, 2);

        // Using the atomic gauge
        if(gauge == "atomic"){
            coefsK2 = system_->latticeToAtomicGauge(eigvecKStack.slice(ki_index).col(vi), system->kpoints.row(ki_index));
            coefsK2Q = system_->latticeToAtomicGauge(eigvecKQStack.slice(ki_index).col(ci), system->kpoints.row(ki_index));
        }
        else{
            coefsK2 = eigvecKStack.slice(ki_index).col(vi);
            coefsK2Q = eigvecKQStack.slice(ki_index).col(ci);
        }

        std::complex<double> D, X;
        if (mode == "realspace"){
            arma::cx_mat motifFT = ftMotifStack.slice(ki_index);
            D = realSpaceInteractionTerm(coefsKQ, coefsK2, coefsK2Q, coefsK, motifFT);
            X = 0;

        }
        else if (mode == "reciprocalspace"){
            arma::rowvec k2 = system->kpoints.row(ki_index);
            D = reciprocalInteractionTerm(coefsK, coefsK2, coefsKQ, coefsK2Q, k, k2, k, k2, this->potential_, this->nReciprocalVectors);
            X = 0;
        }
        
        W(i) = - (D - X);                
    };

    double delta = 2.0/targetExciton.system->nk; // Adjust delta depending on number of k points
    double rho = targetExciton.pairDensityOfStates(energy, delta);
    std::cout << "DoS value: " << rho << endl;
    double hbar = 6.582119624E-16; // Units are eV*s

    transitionRate = (ncell*system->a)*2*PI*std::norm(arma::dot(W, initialState))*rho/hbar;


    return transitionRate;
}

/**
 * Method to print information about the exciton.
 * @return void 
 */
void ExcitonTB::printScreeningSummary() {
    if (!this->isscreeningset) {
        return;
    }

    const arma::uword expectedQPoints = this->function_ == "exciton"
                                            ? this->system_->meshBZ.n_rows
                                            : (this->qpoints_list_.is_empty() ? 1 : this->qpoints_list_.n_rows);
    std::cout << "\nScreening mode: " << this->screeningMode_ << std::endl;
    std::cout << "Screening function: " << this->function_ << std::endl;
    std::cout << "Interaction potential: " << this->potential_ << std::endl;
    std::cout << "Screening G vectors: " << this->trunreciprocalLattice_.n_rows << std::endl;
    std::cout << "Screening q points: " << expectedQPoints << std::endl;

    if (this->screeningMode_ == "q2d_atomic") {
        ensureAtomicPlanes();
        std::cout << "Matrix representation: (G,atomic plane), analytic point-density RPA" << std::endl;
        if (formFactor_) {
            std::cout << "Orbital form factor: " << formFactorFile_ << "; atomic planes: " << atomicPlaneZ_.n_elem
                      << "; channels: " << atomicChannelZ_.n_elem
                      << "; dimension: " << trunreciprocalLattice_.n_rows*atomicChannelZ_.n_elem << std::endl;
        }
        else {
            std::cout << "Atomic planes: " << atomicPlaneZ_.n_elem << "; dimension: " << trunreciprocalLattice_.n_rows*atomicPlaneZ_.n_elem << std::endl;
        }
        if (decoupleHoppings_) {
            std::cout << "Approximation: polarizability from layer-decoupled bands (decouple.hoppings); BSE bands unchanged" << std::endl;
        }
        if (decoupleLocalFields_) {
            std::cout << "Approximation: layers screen each other only through G = 0 (decouple.localfields); BSE bare interaction unchanged" << std::endl;
        }
        if (atomicZDecompositionRequested()) {
            std::cout << "z-plane-pair decomposition of the BSE direct term: enabled for "
                      << zDecompositionStates_.n_elem << " exciton state(s) (read-only diagnostic)" << std::endl;
        }
    }
    else {
        std::cout << "Matrix representation: G,G' dielectric matrix" << std::endl;
    }

    if (this->potential_ == "rpa") {
        std::cout << "The # Dielectric values of the exciton file are not used by the rpa potential." << std::endl;
    }
}

void ExcitonTB::printLoadedScreeningSummary() const {
    if (screeningMode_ == "q2d_atomic") {
        std::cout << "Stored atomic screening q points: " << screeningCache_.atomicResults.size() << "; BSE W cache: " << screeningCache_.atomicW.size() << std::endl;
        return;
    }
    const arma::cx_cube* matrix = nullptr;
    if (!this->Invepsilonmatrix_.is_empty()) {
        matrix = &this->Invepsilonmatrix_;
    }
    else if (!this->epsilonmatrix_.is_empty()) {
        matrix = &this->epsilonmatrix_;
    }

    const arma::uword rows = matrix == nullptr ? 0 : matrix->n_rows;
    const arma::uword cols = matrix == nullptr ? 0 : matrix->n_cols;
    const arma::uword slices = matrix == nullptr ? 0 : matrix->n_slices;
    std::cout << "Loaded matrix dimension: " << rows << " x " << cols << std::endl;
    std::cout << "Loaded matrix q slices: " << slices << std::endl;
    if (!this->epsilonmatrix_.is_empty() && !this->Invepsilonmatrix_.is_empty()) {
        std::cout << "Stored screening object: both epsilon and inverse epsilon" << std::endl;
    }
    else if (!this->Invepsilonmatrix_.is_empty()) {
        std::cout << "Stored screening object: inverse epsilon" << std::endl;
    }
    else if (!this->epsilonmatrix_.is_empty()) {
        std::cout << "Stored screening object: epsilon" << std::endl;
    }
    else {
        std::cout << "Stored screening object: none" << std::endl;
    }
}

void ExcitonTB::printInformation(){
    std::cout << std::left << std::setw(30) << "Number of cells: " << ncell << endl;
    std::cout << std::left << std::setw(30) << "Valence bands:";
    for (uint i = 0; i < valenceBands.n_elem; i++){
        std::cout << valenceBands(i) << " ";
    }
    std::cout << endl;

    std::cout << std::left << std::setw(30) << "Conduction bands: ";
    for (uint i = 0; i < conductionBands.n_elem; i++){
        std::cout << conductionBands(i) << " ";
    }
    std::cout << "\n" << endl;

    std::cout << std::left << std::setw(30) << "Gauge used: " << gauge << std::endl;
    std::cout << std::left << std::setw(30) << "Calculation mode: " << mode << std::endl;
    if(mode == "reciprocalspace"){
        std::cout << std::left << std::setw(30) << "Gc: " << Gc_exciton  << " (angstrom^-1)" << std::endl;
        std::cout << std::left << std::setw(30) << "nG: " << nReciprocalVectors << std::endl;
    }
    std::cout << std::left << std::setw(30) << "Potential: " << potential_ << std::endl;
    if(exchange){
        std::cout << std::left << std::setw(30) << "Exchange: " << (exchange ? "True" : "False") << std::endl;
        std::cout << std::left << std::setw(30) << "Exchange potential: " << exchangePotential_ << std::endl;
    }
    std::cout << std::left << std::setw(30) << "Dielectric constant of embedding medium: " << eps_m << std::endl;
    std::cout << std::left << std::setw(30) << "Dielectric constant of substrate: " << eps_s << std::endl;
    if(selfenergy){
        cout << std::left << std::setw(30) << "Self-Energy: " << (selfenergy ? "True" : "False") << endl;
        cout << std::left << std::setw(30) << "Self-Energy potential: " << selfenergyPotential_ << endl;
    }
    if(!tammdancoff_){
        cout << std::left << std::setw(30) << "Tamm-Dancoff Approximation: " << (tammdancoff_ ? "True" : "False") << endl;
    }
    if(bandTracking_){
        cout << std::left << std::setw(30) << "Band Tracking: " << (bandTracking_ ? "True" : "False") << endl;
    }
    if(arma::norm(Q) > 1E-7){
        std::cout << std::left << std::setw(30) << "Q: "; 
        for (auto qi : Q){
            std::cout << qi << "  ";
        }
        std::cout << std::endl;
    }
    std::cout << std::left << std::setw(30) << "Scissor cut: " << scissor_ << std::endl;

    if (this->isscreeningset == true){
        std::cout << std::left << std::setw(40) << "\nNumber of valence bands included: " << this->nvalencebands_ << std::endl;
        std::cout << std::left << std::setw(40) << "Number of conduction bands included: " << this->nconductionbands_ << std::endl;
        std::cout << std::left << std::setw(40) << "Gcutoff: " << this->Gcutoff_ << std::endl;
        if (this->function_ == "dielectric" || this->function_ == "polarizability"){
            if (this->mode == "reciprocalspace"){
                arma::rowvec vector(this->trunreciprocalLattice_.row(this->Gs_(0)));
                arma::rowvec vectorprime(this->trunreciprocalLattice_.row(this->Gs_(1)));

                std::cout << std::left << std::setw(0) << "Selected G(" << std::setw(0) << this->Gs_(0) << "): " << vector(0) << " " << vector(1) << " " << vector(2) << std::endl;
                std::cout << std::left << std::setw(0) << "Selected G'(" << std::setw(0) << this->Gs_(1) << "): " << vectorprime(0) << " " << vectorprime(1) << " " << vectorprime(2) << std::endl;
            }

            if (this->mode == "realspace"){
                std::cout << "Numerical screening in real space not implemented. Terminating." << std::endl;
                exit(0);
            }
           
        } else if (this->function_ == "none" || this->function_ == "inversedielectric") {
            std::cout << std::left << std::setw(40) << "Number of reciprocal lattice vectors: " << this->nGs << std::endl;
        }
    }
}

/**
 * Method to print reciprocal lattice
 * @return void 
 */
void ExcitonTB::printReciprocalLattice() {
    double cutoff = this->Gc_exciton;
    uint nGs_total = this->trunreciprocalLattice_.n_rows;

    std::cout << "Reciprocal lattice vectors within cutoff |G| <= " << cutoff << " (angstrom^-1):" << std::endl;

    for (uint i = 0; i < nGs_total; i++) 
    {
        arma::rowvec G = this->trunreciprocalLattice_.row(i);

        if (arma::norm(G) <= cutoff) {
            std::cout << "G = G(" << i << ") = (" << G(0) << ", " << G(1) << ", " << G(2) << ") |G| = " << arma::norm(G) << std::endl;
        } else {
            return;
        }
    }
}

/**
 * Method to write the BZ mesh to a file.
 * @return void
*/
void ExcitonTB::writeBZtofile() const {
    std::string filename_k_points = "kgrid_" + std::to_string(this->ncell) + ".dat";

    std::ofstream k_points_file; 

    k_points_file.open(filename_k_points);

    if (!k_points_file.is_open()) { // check if the file was opened successfully
        std::cerr << "Error opening file\n";
        std::cerr << errno << "\n";
    }


    for(unsigned int i = 0; i < this->ncell*this->ncell; i++){
        auto k = this->system->kpoints.row(i);
        k_points_file << k(0) << " " << k(1) << " " << k(2) << std::endl;
    }

    k_points_file.close();
}

/* Method to print information of the inverse of the dielectric matrix into a file.
 * @return void 
 */
void ExcitonTB::writeInverseDielectricMatrix(std::string filename_dielectric) {

    FILE* textfile = fopen(filename_dielectric.c_str(), "w");

    if (textfile == NULL){
        std::cout << "File for inverse of the dielectric matrix failed to open. Exiting" << std::endl;
        exit(0);
    }

    std::cout << "Writing inverse of dielectric matrix to file: " << filename_dielectric << std::endl;

    if (this->mode == "realspace"){
        std::cout << "Real space implementation ongoing. Terminating." << std::endl;
        exit(0);
    }

    if (this->mode == "reciprocalspace"){

        uint ngs = this->epsilonmatrix_.slice(0).n_rows; // The number of G vectors can in general be different from the number of generated G vectors
        uint nqs = this->epsilonmatrix_.n_slices; // The number of q points can in general be different from the size of the BZ mesh 

        if (ngs == 0 || nqs == 0){
            std::cout << "Dielectric matrix was not computed. Exiting." << std::endl;
            exit(0);
        }

        if (this->Invepsilonmatrix_.is_empty()) {

            std::cout << "\nInverse dielectric matrix was not computed." << std::endl;

            try{
                this->Invepsilonmatrix_ = arma::cx_cube(ngs,ngs,nqs,arma::fill::zeros);

                this->invertDielectricMatrix();

            } catch(const std::exception& e){
                std::cerr << e.what() << std::endl;
            }
        }

        
        for(uint i = 0; i < nqs; i++){
            for (uint g = 0; g < ngs; g++){
                for (uint g2 = 0; g2 < ngs; g2++){
                    std::complex<double> aux = this->Invepsilonmatrix_.slice(i).at(g,g2);
                    fprintf(textfile, screeningMode_ == "q2d_averaged" ? " %.17e %.17e" : "%11.7lf%11.7lf", real(aux), imag(aux));
                }
                fprintf(textfile, "\n");
            }
        }        
    }
    
    fclose(textfile);
}

/* Method to print information of the dielectric matrix into a file.
 * @return void
 */
void ExcitonTB::writeDielectricMatrix(std::string filename_dielectric) const
{

    FILE *textfile = fopen(filename_dielectric.c_str(), "w");

    if (textfile == NULL)
    {
        std::cout << "File for the dielectric matrix failed to open. Exiting" << std::endl;
        exit(0);
    }

    std::cout << "Writing dielectric matrix to file: " << filename_dielectric << std::endl;

    if (this->mode == "realspace")
    {
        std::cout << "Real space implementation ongoing. Terminating." << std::endl;
        exit(0);
    }

    if (this->mode == "reciprocalspace")
    {
        uint ngs = this->epsilonmatrix_.slice(0).n_rows; // The number of G vectors can in general be different from the number of generated G vectors
        uint nqs = this->epsilonmatrix_.n_slices;         // The number of q points can in general be different from the size of the BZ mesh

        for (unsigned int i = 0; i < nqs; i++)
        {
            for (unsigned int g = 0; g < ngs; g++)
            {
                for (unsigned int g2 = 0; g2 < ngs; g2++)
                {
                    std::complex<double> aux = this->epsilonmatrix_.slice(i).at(g, g2);
                    fprintf(textfile, screeningMode_ == "q2d_averaged" ? " %.17e %.17e" : "%11.7lf%11.7lf", real(aux), imag(aux));
                }
                fprintf(textfile, "\n");
            }
        }
    }

    fclose(textfile);
}

/* Method to print information of the polarizability matrix into a file.
 * @return void 
 */
void ExcitonTB::writePolarizabilityMatrix(std::string filename_dielectric) const {

    FILE* textfile = fopen(filename_dielectric.c_str(), "w");

    if (textfile == NULL){
        std::cout << "File for polarizability matrix failed to open. Exiting." << std::endl;
        exit(0);
    }

    std::cout << "Writing polarizability matrix fo file: " << filename_dielectric << std::endl;

    if (this->mode == "realspace"){
        std::cout << "Real space implementation ongoing. Terminating." << std::endl;
        exit(0);
    }

    if (this->mode == "reciprocalspace"){
        uint ngs = this->trunreciprocalLattice_.n_rows; // The number of G vectors can in general be different from the number of generated G vectors
        uint nqs = this->Chimatrix_.n_slices; // The number of q points can in general be different from the size of the BZ mesh 
        std::cout << "ngs = " << ngs << std::endl;
        for(unsigned int i = 0; i < nqs; i++){
            for (unsigned int g = 0; g < ngs; g++){
                for (unsigned int g2 = 0; g2 < ngs; g2++){
                    std::complex<double> aux = this->Chimatrix_.slice(i).at(g,g2);
                    fprintf(textfile, "%11.7lf%11.7lf", real(aux), imag(aux));
                }
                fprintf(textfile, "\n");
            }
        }
        std::cout << "Polarizability_00 =  " << this->Chimatrix_.slice(0).at(0,0) << std::endl;
    }
    
    fclose(textfile);
}

/* Method to read the inverse of the dielectric matrix from a pre-existent one stored in a file.
 * @return void 
 */
void ExcitonTB::readInverseDielectricMatrix(std::string filename_screening) {
    if (screeningMode_ == "q2d_atomic")
        throw std::invalid_argument("q2d_atomic cannot load a legacy G-only inverse dielectric file; compute atomic screening instead.");

    std::complex<double> imag(0,1);
    
    std::ifstream file;

    file.open(filename_screening);

    if (!file.is_open()){
        std::cout << "File for inverse of the dielectric matrix failed to open or does not exist. Terminating." << std::endl;
        exit(0);
    }

    std::cout << "Reading inverse of dielectric matrix from file: " << filename_screening << std::endl;

    if (this->mode == "realspace"){        
        std::cout << "Exciton computed with real space screening not implemented. Terminating." << std::endl;
        exit(0);
    }

    if (this->mode == "reciprocalspace"){

        uint ngs = this->trunreciprocalLattice_.n_rows;
        int nqs = system->nk;
        int line_counter = 0;
        uint column_counter = 0;
        int k_counter = 0;
        std::string line;

        std::string fl;
        std::getline(file, fl); // get first line

        std::istringstream iss(fl);
        double m_element;
        while(iss >> m_element) {
            column_counter++;
        }

        if (ngs != column_counter/2){
            std::cout << "The number of reciprocal vectors read from file and from the configuration do not coincide! Terminating." << std::endl;
            exit(0); 
        }

        file.seekg(0); // go back to the beginning of the file

        while (std::getline(file, line)) {
            ++line_counter;
        }

        file.clear(); // clear the error state

        int read_nqs = line_counter/ngs;

        if (nqs != read_nqs) {
            std::cout << "The number of k points read from data file  (" + std::to_string(read_nqs) + ")  and from the exciton configuration file (" + std::to_string(nqs) + ") do not coincide!\n The exciton can not be computed with the provided screening data file. Terminating." << std::endl;
            exit(0); 
        }

        file.seekg(0);

        if (this->Invepsilonmatrix_.is_empty()) {
            this->Invepsilonmatrix_ = arma::cx_cube(ngs,ngs,nqs,arma::fill::zeros);
        } else {
        
            this->Invepsilonmatrix_.reshape(ngs,ngs,nqs);
        }

        line_counter = 0;
        while (std::getline(file, line)) {
            std::istringstream ss(line);
            double Re_part = 0;
            double Im_part = 0;
            double aux;
            column_counter = 0;           

            while(ss >> aux) {   
                if (column_counter%2 == 0) {
                    Re_part = aux;
                } else {
                    Im_part = aux;
                    this->Invepsilonmatrix_.slice(k_counter)(line_counter%ngs, (column_counter - 1)/2) = Re_part + imag*Im_part;
                }
                column_counter++;
            }

            ++line_counter;
            if (line_counter%ngs == 0){
                k_counter++;
            } 
        }        
    }

    std::cout << "Inverse of dielectric matrix read from file with success." << std::endl;

    file.close();
}

/**
 * Size and FNV-1a hash of the bytes of an Armadillo array, to recognize the same input later.
 */
template <typename T>
static std::string arrayFingerprint(const T& array){
    std::uint64_t hash = 1469598103934665603ULL;
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(array.memptr());
    for (std::size_t i = 0; i < array.n_elem*sizeof(typename T::elem_type); i++){
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    std::ostringstream out;
    out << array.n_elem << ":" << std::hex << hash;
    return out.str();
}

/**
 * Every input the stored screening depends on, as key-value pairs written in the header of
 * the screening file and compared when it is read back.
 * @details The q=0 head is not stored but recomputed, so 'percentage' is not part of it.
 */
std::vector<std::pair<std::string, std::string>> ExcitonTB::screeningSignature() const {
    auto number = [](double x){ std::ostringstream s; s << std::setprecision(17) << x; return s.str(); };
    const bool decoupled = decoupleHoppings_ || decoupleLocalFields_;
    std::vector<std::pair<std::string, std::string>> signature = {
        {"screening.mode", screeningMode_},
        {"valence.bands", std::to_string(nvalencebands_)},
        {"conduction.bands", std::to_string(nconductionbands_)},
        {"ncell_aux", std::to_string(ncell_aux_)},
        {"spin_degeneracy", std::to_string(g_s_)},
        {"thickness", number(d_)},
        {"zaverage", (zaverage_zmin_set_ ? number(zaverage_zmin_) : "default") + " " +
                     (zaverage_zmax_set_ ? number(zaverage_zmax_) : "default") + " " + number(zaverage_margin_)},
        {"decouple.hoppings", decoupleHoppings_ ? "true" : "false"},
        {"decouple.localfields", decoupleLocalFields_ ? "true" : "false"},
        {"layers", decoupled ? arrayFingerprint(sameLayerOrbitals_) : "unused"},
        {"gauge", gauge_},
        {"scissor", number(scissor_)},
        // The q mesh of the screening; the key keeps its old name so earlier files still match
        {"bse_kpoints", arrayFingerprint(system->meshBZ)},
        {"aux_kpoints", arrayFingerprint(kpoints_aux_)},
        {"gvectors", arrayFingerprint(trunreciprocalLattice_)},
        {"basisdim", std::to_string(system->basisdim)},
        {"filling", std::to_string(system->filling)},
        {"lattice", arrayFingerprint(system->bravaisLattice)},
        {"motif", arrayFingerprint(system->motif)},
        {"cells", arrayFingerprint(system->unitCellList)},
        {"hamiltonian", arrayFingerprint(system->hamiltonianMatrices)},
        {"overlap", arrayFingerprint(system->overlapMatrices)}
    };
    // Non-orthogonal models only, so that files of orthonormal models keep matching.
    if ((screeningMode_ == "q2d_atomic" || screeningMode_ == "q2d_averaged") && !system->overlapMatrices.empty())
        signature.push_back({"orbitalcentres", "lowdin " + arrayFingerprint(orbitalHeight_)});
    // Only with the form factor, so that files written without it keep matching.
    if (formFactor_){
        signature.push_back({"formfactor", arrayFingerprint(orbitalSpread_) + " ztol " + number(formFactorZtol_)});
    }
    return signature;
}

/**
 * Writes the screening the BSE uses, so that later runs with the same screening inputs can
 * read it instead of computing it: a text header with screeningSignature, then the arrays in
 * Armadillo binary format, at full precision.
 * @param filename Screening file, the exciton key screening.file.
 */
void ExcitonTB::saveScreening(const std::string& filename) const {
    std::ofstream out(filename, std::ios::binary);
    if (!out){
        throw std::runtime_error("Could not open the screening file " + filename + " for writing.");
    }
    out << "xatu_screening_v1\n";
    for (const auto& entry : screeningSignature()){
        out << entry.first << " " << entry.second << "\n";
    }
    out << "end\n";

    bool ok = true;
    if (screeningMode_ == "q2d_atomic"){
        for (const arma::cx_mat& W : screeningCache_.atomicW){
            ok = ok && W.save(out, arma::arma_binary);
        }
    }
    else{
        ok = Invepsilonmatrix_.save(out, arma::arma_binary);
        if (screeningMode_ == "q2d_averaged"){
            ok = ok && averagedWmatrix_.save(out, arma::arma_binary);
        }
    }
    if (!ok || !out){
        throw std::runtime_error("Writing the screening file " + filename + " failed.");
    }
    std::cout << "Screening written to file: " << filename << std::endl;
}

/**
 * Reads the screening written by saveScreening, if the file exists.
 * @details Stops if the file was written for different screening inputs, listing them. The
 * q=0 head is recomputed as in BShamiltonian, which only takes one or two q points.
 * @param filename Screening file, the exciton key screening.file.
 * @return false if the file does not exist, so the screening has to be computed.
 */
bool ExcitonTB::loadScreening(const std::string& filename){
    std::ifstream in(filename, std::ios::binary);
    if (!in){
        return false;
    }
    if (atomicZDecompositionRequested()){
        throw std::invalid_argument("zdecomposition.states needs the bare kernel, which the screening file does not store. "
                                    "Remove one of zdecomposition.states or screening.file.");
    }

    std::string line;
    std::getline(in, line);
    if (line != "xatu_screening_v1"){
        throw std::runtime_error(filename + " is not a xatu screening file.");
    }
    std::map<std::string, std::string> stored;
    while (std::getline(in, line) && line != "end"){
        const std::size_t space = line.find(' ');
        stored[line.substr(0, space)] = space == std::string::npos ? "" : line.substr(space + 1);
    }
    if (line != "end"){
        throw std::runtime_error("The header of the screening file " + filename + " is incomplete.");
    }

    std::string mismatches;
    for (const auto& entry : screeningSignature()){
        const auto it = stored.find(entry.first);
        const std::string value = it == stored.end() ? "missing" : it->second;
        if (value != entry.second){
            mismatches += "\n  " + entry.first + ": file " + value + ", input " + entry.second;
        }
    }
    if (!formFactor_ && stored.count("formfactor")){
        mismatches += "\n  formfactor: file " + stored["formfactor"] + ", input none";
    }
    if (!mismatches.empty()){
        throw std::invalid_argument("The screening in " + filename + " was computed for different inputs:" + mismatches +
                                    "\nRemove the file, or point screening.file to a new one, to compute it again.");
    }

    const arma::uword nq = system->meshBZ.n_rows;
    if (screeningMode_ == "q2d_atomic"){
        std::vector<arma::cx_mat> stack(nq);
        for (arma::cx_mat& W : stack){
            if (!W.load(in, arma::arma_binary)){
                throw std::runtime_error("The screening file " + filename + " is truncated or corrupt.");
            }
        }
        // As BShamiltonian does before building the stack: planes, then the q=0 head.
        ensureAtomicPlanes();
        ensureAuxiliaryKStates();
        computeAtomicRegularization();
        setq_points_list(system->meshBZ);
        screeningCache_.atomicW = std::move(stack);
        screeningCache_.atomicV.clear();
        screeningCache_.atomicReady = true;
        eigveckStack_.reset(); eigvalkStack_.reset();
        eigveckqStack_.reset(); eigvalkqStack_.reset();
    }
    else{
        bool ok = Invepsilonmatrix_.load(in, arma::arma_binary) && Invepsilonmatrix_.n_slices == nq;
        if (screeningMode_ == "q2d_averaged"){
            ok = ok && averagedWmatrix_.load(in, arma::arma_binary) && averagedWmatrix_.n_slices == nq;
            setq_points_list(system->meshBZ);
        }
        if (!ok){
            throw std::runtime_error("The screening file " + filename + " is truncated or corrupt.");
        }
    }
    std::cout << "Screening read from file: " << filename << " (not recomputed)" << std::endl;
    return true;
}

}
