#pragma once
#include <complex>
#include <omp.h>
#include <stdlib.h>
#include <string>
#include "xatu/SystemTB.hpp"
#include "xatu/Exciton.hpp"
#include "xatu/ExcitonConfiguration.hpp"
#include "xatu/ScreeningConfiguration.hpp"
#include "xatu/ResultTB.hpp"
#include <array>
#include "xatu/AtomicScreening.hpp"
#ifndef constants
#define PI 3.141592653589793
#define ec 1.6021766E-19
#define eps0 8.8541878E-12
#endif

/** 
 *Method to prompt user to continue
 *@param message
 *@return void 
*/
void continueprompt(std::string);

namespace xatu {

// Definitions

// Define pointer to potential function type (f: R -> R) within those in ExcitonTB
typedef double (ExcitonTB::*potptr)(arma::rowvec);
class ResultTB;

/**
 * Read-only q2d_atomic diagnostic: the z-plane-pair decomposition of the BSE direct term.
 * @details Eab[s](a,b) = <A^lambda|K^d_ab|A^lambda> in eV, where K^d is the direct-interaction
 * part of the BSE Hamiltonian exactly as BShamiltonian assembles it (K^d_ij = -D_ij, Hermitized),
 * and K^d_ab retains only the z-plane pair (a,b) of the atomic screened interaction W_{Ga,G'b},
 * keeping the full G,G' local-field sum. By construction sum_ab Eab = Edirect.
 * a and b index the planes the q2d_atomic screening already groups atoms into, one per distinct
 * atomic height; no grouping rule is introduced here. Eab is an ordered-pair quantity and is not
 * symmetrized: rho_c sits on the a side and rho_v on the b side.
 */
struct AtomicZDecomposition {
    // Zero-based BSE eigenstate indices that were decomposed.
    arma::uvec states;
    // Exciton eigenvalues of those states, eV.
    arma::vec energies;
    // Heights of the atomic z-planes, Angstrom; the screening's own grouping, in its order.
    arma::vec planeZ;
    // Nz x Nz decomposition per requested state, eV, with the screened interaction W.
    std::vector<arma::cx_mat> Eab;
    // The same decomposition with the bare atomic Coulomb kernel V in place of W, eV.
    // Same A^lambda, same density factors, same G sums, same Hermitization, same q=0
    // prescription: only the interaction matrix differs, so Eab - Eab_V isolates screening.
    // This is an expectation value of the bare operator on the screened exciton state.
    // It is NOT an exciton energy, a binding energy, or the result of a second BSE.
    std::vector<arma::cx_mat> Eab_V;
    // Direct expectation value from the production scalar contraction, eV.
    arma::cx_vec Edirect;
    // Bare-kernel counterpart, from an independent scalar contraction, eV.
    arma::cx_vec Edirect_V;
    // Sum over plane pairs of Eab and of Eab_V, eV.
    arma::cx_vec Esum, Esum_V;
    // |Esum - Edirect| and its value relative to |Edirect|. This is the validation of the
    // decomposition: sum_ab Eab must reproduce the production direct term to numerical precision.
    arma::vec residual, relativeResidual;
};

/**
 * Screening results that depend on electronic-structure inputs, cleared as one unit.
 * @details Holds only what goes stale when the bands, gauge, gauge-dependent k states or
 * the q=0 percentage change. Deliberately excludes atomicPlaneZ_ and orbitalPlane_:
 * those follow from the motif, not from any of those inputs, so clearing them here
 * would be wrong.
 * W00_at_0_ and V00_at_0_ stay outside too: they are recomputed inside the same
 * if (!ready) block that rebuilds the W stack, so correct ready flags keep them in step.
 */
struct ScreeningCache {
    std::vector<AtomicScreeningResult> atomicResults;
    // atomicV is the bare kernel at the same q points, kept alongside atomicW only when the
    // z-plane diagnostic is requested, so it can contract with it without a second solve.
    std::vector<arma::cx_mat> atomicW, atomicV;
    // Exchange interaction at the exciton Q, screened only by transitions outside the BSE window.
    arma::cx_mat atomicExchangeW;
    bool atomicReady = false;
};

class ExcitonTB : public Exciton<SystemTB> {

    // ----------------------------------- Attributes -----------------------------------
    // Read-only parameters
    private:
        
        // Keldysh potential constants
        double eps_m_ = 0.0, eps_s_ = 0.0, r0_ = 0.0, ry_ = 0.0, rz_ = 0.0;
        // Constant dielectric tensor of the direct-term Coulomb potential (coulomb.epsilon)
        double epsPar_ = 1, epsPerp_ = 1;
        // Ewald split of the k-space Coulomb kernel: width, atom of each orbital, short-range matrices
        double ewaldSigma_ = 0;
        arma::uvec orbitalAtom_;
        arma::cx_cube ewaldShortDirect_;
        arma::cx_mat ewaldShortExchange_;
        // formfactor.file of the exciton file: on-site Coulomb from Gaussian orbitals. Orbitals of equal spread at one centre form a group;
        // onsiteDelta_ holds, per centre, U(group, group') - e^2/(4 pi eps0 a) over its groups.
        std::string spreadFile_;
        arma::uvec onsiteGroup_;
        std::vector<arma::uvec> onsiteClusters_;
        std::vector<arma::mat> onsiteDelta_;
        // ccoulomb exchange: remote-band screening (3D eps_par, eps_perp; 2D r0) and its switch-off length
        double epsOutPar_ = 1, epsOutPerp_ = 1, r0Out_ = 0, lambdaOut_ = 0;
        // 0 = not set: initializeHamiltonian() then uses the lattice parameter (as the configuration-file path does)
        double regularization_ = 0.0;
        
        // Hubbard interaction strength
        double hubbardU_;
        double hubbardU1_;
        double hubbarddist_;

        // Flags
        std::string gauge_ = "lattice";
        std::string mode_  = "realspace";
        std::string potential_ = "keldysh";
        std::string exchangePotential_ = "keldysh";
        std::string selfenergyPotential_ = "keldysh";

        // Internals for BSE
        arma::cx_mat ftMotifQ;
        arma::cx_cube ftMotifQ3;
        arma::cx_mat ftMotifHartree;   // q = 0 transform of the self-energy Hartree term (hartreeMotifFT)
        arma::cx_cube ftMotifStack;
        std::complex<double> ftX;
        arma::mat potentialMat;
        double Gc_exciton_ = 10.0;
        int nReciprocalVectors_ = 1;
        
        // Internals for dielectric function
        std::string function_;
        arma::ivec Gs_ = {0, 0};
        arma::rowvec q_ = {0.2, 0., 0.};
        uint nGs;
        double Gcutoff_ = 3.0;
        int Nqpoints = 1;   // Number of q points to compute the dielectric function at        
        double d_ = 0.0; // Effective thickness of the 2D system
        std::string screeningMode_ = "2d";
        double zaverage_zmin_ = 0.0;
        double zaverage_zmax_ = 0.0;
        double zaverage_margin_ = 0.0;
        bool zaverage_zmin_set_ = false;
        bool zaverage_zmax_set_ = false;
        arma::vec atomicPlaneZ_;
        // Per orbital: height of its charge and the plane it belongs to. For a non-orthogonal model
        // the height is that of the Lowdin orbital <phi|z|phi>, otherwise the motif height.
        arma::vec orbitalHeight_;
        arma::uvec orbitalPlane_;
        // Index space of the z-resolved matrices, index = G*Nchannels + channel. Without the
        // form factor the channels are the planes themselves, with zero width.
        arma::vec atomicChannelZ_, atomicChannelSigmaZ_;
        arma::uvec atomicChannelPlane_;
        // Optional orbital form factor (screening key formfactor.file): each orbital density is a
        // normalized Gaussian about its centre, with the variances of the crystal2wannier --spread
        // sidecar. orbitalSpread_ is basisdim x 3 (s_xx, s_yy, s_zz, Angstrom^2).
        bool formFactor_ = false;
        std::string formFactorFile_;
        double formFactorZtol_ = 0.01;
        arma::mat orbitalSpread_;
        // Per orbital: in-plane variance (s_xx + s_yy)/2 and channel.
        arma::vec orbitalSigmaPar2_;
        arma::uvec orbitalChannel_;
        bool channelsReported_ = false;
        ScreeningCache screeningCache_;
        // Exact basis rows BShamiltonian last assembled HBS from. This is the default
        // basisStates unless a subset or reordering was passed, and it is what any
        // per-basis-state quantity derived from HBS must be indexed by. Empty until a
        // successful assembly.
        arma::imat assembledBasis_;
        // Optional z-plane-pair diagnostic: zero-based exciton indices to decompose.
        // Empty means disabled and nothing extra is computed.
        arma::uvec zDecompositionStates_;
        // Plane indices after which a new layer starts, from the exciton key layer.split, or
        // converted from layer.zcuts; empty if neither is set.
        arma::uvec layerSplits_;
        // Optional q2d_atomic approximations of the screening (decouple.hoppings and
        // decouple.localfields). sameLayerOrbitals_ is 1 between orbitals of the same layer.
        bool decoupleHoppings_ = false;
        bool decoupleLocalFields_ = false;
        arma::mat sameLayerOrbitals_;
        AtomicZDecomposition zDecomposition_;
        uint ncell_aux_ = 10; // Number of unit cells used to compute the dielectric function
        uint nk_aux_ = ncell_aux_*ncell_aux_; // Number of k points used to compute the dielectric function
        uint g_s_ = 1; // Spin degeneracy
        arma::mat kpoints_aux_; // Auxiliar coarser BZ mesh to compute the dielectric function
        arma::mat qpoints_list_;
        arma::mat trunreciprocalLattice_;
        // G vectors long enough to reach every image k - k' + G inside the exciton cutoff (coulomb, keldysh)
        arma::mat imageGVectors_;

        // Internals for dielectric fucntion
        arma::mat eigvalkStack_, eigvalkqStack_;
        arma::cx_cube eigveckStack_, eigveckqStack_;

        arma::cx_cube Chimatrix_;
        arma::cx_cube epsilonmatrix_;
        arma::cx_cube Invepsilonmatrix_;
        // q2d_averaged only: Wbar(G,G';q) = Vbar + J R J^dagger, the screened interaction with
        // both z coordinates averaged. Kept beside the dielectric matrices rather than in
        // screeningCache_, because invertDielectricMatrix() clears that cache.
        arma::cx_cube averagedWmatrix_;

        double percentage_ = 0; // Percentage of norm of k0, where k0 is the k point in the BZ mesh closer to the origin, for regularization
        double W00_at_0_ = 0.0;
        // Bare counterpart of the scalar q=0 head, same prescription with the screening
        // correction removed, so the diagnostic's q=0 convention cannot drift from W's.
        double V00_at_0_ = 0.0;
        arma::rowvec q0_ = {0.2, 0.0, 0.0};
        bool isotropic_ = false; // Is system isotropic

    public:
        // Returns dielectric constant of embedding medium
        const double& eps_m = eps_m_;
        // Returns dielectric constante of substrate
        const double& eps_s = eps_s_;
        // Returns effective screening length r0
        const double& r0 = r0_;
        // Returns effective screening length ry
        const double& ry = ry_;
        // Returns effective screening length rz
        const double& rz = rz_;
        // Returns hubbard interaction strength U
        const double& hubbardU = hubbardU_;
        // Returns hubbard interaction strength J
        const double& hubbardU1 = hubbardU1_;
        // Returns range of hubbard interaction J
        const double& hubbarddist = hubbarddist_;
        // Returns regularization distance
        const double& regularization = regularization_;
        // Returns gauge for Bloch states
        const std::string gauge = gauge_;
        // Return type of interaction matrix elements
        const std::string& mode = mode_;
        // Return number of reciprocal lattice vectors to use in summations (mode="reciprocalspace")
        const int& nReciprocalVectors = nReciprocalVectors_;
        // Return Gc cutoff for reciprocal lattice vectors to use in summations (mode="reciprocalspace")
        const double& Gc_exciton = Gc_exciton_;
        // Returns auxiliar coarser BZ mesh to compute the dielectric function
        arma::mat& kpoints_aux = kpoints_aux_;
        // Returns percentage of norm of k0, where k0 is the k point in the BZ mesh closer to the origin, for regularization
        double& percentage = percentage_;
        // Returns whether system is isotropic
        bool& isotropic = isotropic_;

        // Returns spin degeneracy
        uint& g_s = g_s_;
        // Returns thickness
        double& d = d_;
        
        // Return momentum to compute the dielectric matrix at
        const arma::rowvec& q = q_;
        const arma::ivec& Gs = Gs_;

        // Return number of cells in each direction used to compute the dielectric function
        const uint& ncell_aux = ncell_aux_;
        // Return number of k points used to compute the dielectric function
        const uint& nk_aux = nk_aux_;
        
        arma::mat trunLattice_;
    // ----------------------------------- Methods -----------------------------------
    // Constructor & Destructor
    private:
        // Private constructor to leverage to another method parameter initialization
        ExcitonTB(int, const arma::ivec&, const arma::rowvec&, const arma::rowvec&);

    public:
        // Specify number of bands participating (int)
        ExcitonTB(const SystemConfiguration&, int ncell = 20, int nbands = 1, int nrmbands = 0, 
                 const arma::rowvec& parameters = {1, 5, 1, 1, 1, 1}, const arma::rowvec& Q = {0., 0., 0.});

        // Specify which bands participate (vector with band numbers)
        ExcitonTB(const SystemConfiguration&, int ncell = 20, const arma::ivec& bands = {0, 1}, 
                 const arma::rowvec& parameters = {1, 5, 1, 1, 1, 1}, const arma::rowvec& Q = {0., 0., 0.});
        
        // Use two files: the mandatory one for system config., and one for exciton config.
        ExcitonTB(const SystemConfiguration&, const ExcitonConfiguration&);

        // Use three files: the mandatory one for system config., one for the screening config. and one for exciton config.
        ExcitonTB(const SystemConfiguration&, const ExcitonConfiguration&, const ScreeningConfiguration&);

        // Initialize exciton passing directly a System object instead of a file using removed bands
        ExcitonTB(std::shared_ptr<SystemTB>, int ncell = 20, int nbands = 1, int nrmbands = 0, 
                 const arma::rowvec& parameters = {1, 5, 1, 1, 1, 1}, const arma::rowvec& Q = {0., 0., 0.});

        // Initialize exciton passing directly a System object instead of a file using bands vector
        ExcitonTB(std::shared_ptr<SystemTB>, int ncell = 20, const arma::ivec& bands = {0, 1}, 
                 const arma::rowvec& parameters = {1, 5, 1, 1, 1, 1}, const arma::rowvec& Q = {0., 0., 0.});

        // Initialize exciton passing directly a System object instead of a screening
        ExcitonTB(const SystemConfiguration&, int ncell, int nbands, int nrmbands,
                  const arma::rowvec& parameters, const arma::rowvec& Q, const uint ncell_aux, const uint nvbands, const uint ncbands, const double Gcutoff, const double Gc_exciton, const double d, const bool spin = true, const bool isotropic = false);

        // ~ExcitonTB();

        // Setters
        void setParameters(const arma::rowvec&);
        void setParameters(double, double, double, double, double);
        void setGauge(std::string);
        void setMode(std::string);
        void setRegularization(double);
        void setGcutoff(double);
        void setValenceBands(int);
        void setConductionBands(int);
        void setVectors(int,int);
        void setVectors(arma::ivec);
        void setPotential(std::string);
        void setExchangePotential(std::string);
        void setq_points_list(arma::mat);
        void setPercentage(double);
        void setBandTracking(bool);
        void setBandTrackingThreshold(double);

    private:
        // Potentials
        double keldysh(arma::rowvec);
        double keldyshBare(arma::rowvec);
        void STVH0(double, double*);
        double coulomb(arma::rowvec);
        double screenedCoulomb(arma::rowvec);
        double coulombBare(arma::rowvec);
        double hubbard(arma::rowvec);
        potptr selectPotential(std::string);

        // Fourier transforms
        double coulomb_2D_FT(const arma::rowvec&) const;
        double coulombFT(const arma::rowvec&, bool screened) const;
        double ewaldShortPotential(const arma::rowvec&, bool screened) const;
        arma::cx_cube ewaldShortRange(const arma::mat&, bool screened) const;
        void initializeEwald();
        void computeRemoteScreening();
        double constrainedCoulombCorrection(const arma::rowvec&) const;
        double keldyshFT(arma::rowvec) const;
        std::complex<double> rpaFT(int g, int g2, arma::rowvec) const;
        std::complex<double> motifFourierTransform(int, int, const arma::rowvec&, const arma::mat&, potptr, bool taper = false);
        arma::cx_mat motifFTMatrix(const arma::rowvec&, const arma::mat&, potptr, bool taper = false);
        // Motif FT matrices at several k points at once
        void motifFTStack(const arma::mat&, const arma::mat&, potptr, bool, arma::cx_cube&);
        // Lattice vectors for the real-space lattice sums of the interaction; see the definition.
        arma::mat interactionCells() const;
        arma::mat bondCells(double) const;
        arma::cx_mat hartreeMotifFT();
        arma::cx_mat extendMotifFT(const arma::cx_mat&);

        // Interaction matrix elements
        void realSpaceKernelTDA(const arma::imat&, arma::cx_mat&);
        std::complex<double> realSpaceInteractionTerm(const arma::cx_vec&, const arma::cx_vec&,
                                                      const arma::cx_vec&, const arma::cx_vec&,
                                                      const arma::cx_mat&);
        std::complex<double> reciprocalInteractionTerm(const arma::cx_vec&, const arma::cx_vec&,
                                                       const arma::cx_vec&, const arma::cx_vec&,
                                                       const arma::rowvec&, const arma::rowvec&,
                                                       const arma::rowvec&, const arma::rowvec&, 
                                                       std::string, int nrcells = 15, bool screened = false);
        arma::uvec transferImages(const arma::rowvec&, double&) const;
        std::complex<double> blochCoherenceFactor(const arma::cx_vec&, const arma::cx_vec&, 
                                                  const arma::rowvec&, const arma::rowvec&,
                                                  const arma::rowvec&);
        std::complex<double> blochCoherenceFactor(const arma::cx_vec &, const arma::cx_vec &,
                                                  const arma::rowvec &, const arma::rowvec &,
                                                  const arma::rowvec &, const double) const;

        // Initializers
        void initializeExcitonAttributes(int, const arma::ivec&, const arma::rowvec&, const arma::rowvec&);
        void initializeExcitonAttributes(const ExcitonConfiguration&);
        void initializeResultsH0();
        void initializeMotifFT(int, const arma::mat&, potptr);
        arma::imat specifyBasisSubset(const arma::ivec& bands);

        // Gauge fixing
        arma::cx_mat fixGlobalPhase(arma::cx_mat&);

        // Diagonalization
        ResultTB* diagonalizeRaw(std::string method = "diag", int nstates = 8) override;

        // Full BSE (Casida form): reduction of M = s3 K to a Hermitian problem, and its solution
        uint64_t casidaNullity_ = 0;     // number of zero modes of K (pivoted Cholesky)
        arma::cx_mat casidaNullVectors_; // orthonormal null vectors of K (pivoted Cholesky)
        bool choleskyTriangular_ = false; // choleskyL_ is the plain (unpivoted) lower-triangular factor of K
        bool allowKrylov_ = true;         // 'zheevr' may use the block Krylov solver ('zheevr_lapack' forbids it)
        void reduceCasida();
        void formCasidaS();
        void diagonalizeCasida(std::string method, int nstates, arma::vec& eigval, arma::cx_mat& eigvec);

        // Static dielectric function
        int fetchReciprocalLatticeVector(arma::rowvec);
        void diagonalizeKQ(const arma::rowvec&);
        std::complex<double> computesinglePolarizabilityMatrixElement(arma::rowvec &, arma::rowvec &, arma::rowvec &);
        std::complex<double> compute_2D_PolarizabilityMatrixElement(const arma::rowvec&, const arma::rowvec&, const arma::rowvec&);        
        std::complex<double> compute_quasi2D_PolarizabilityMatrixElement(const arma::rowvec&, const arma::rowvec&, const arma::rowvec&, const double);
        std::complex<double> compute_2D_PolarizabilityMatrixElement(const arma::rowvec&, const arma::rowvec&, const arma::rowvec&, const arma::rowvec&, const double);        
        void ensureAtomicPlanes();
        // Reads and checks the formfactor.file sidecar against the orbitals of the system.
        void readFormFactor(const std::string& filename);
        // Strict reader of a crystal2wannier --spread sidecar (formfactor.file): basisdim x 3 variances.
        arma::mat readOrbitalSpreads(const std::string& filename, const std::string& key) const;
        // Groups the orbitals of each plane into channels of equal z width (formfactor.ztol).
        void buildFormFactorChannels();
        // Uniform-z averaging interval of the atomic backends: the extent of the atomic
        // planes themselves, unless zaverage.zmin/zaverage.zmax override either bound.
        // No margin: a single plane spans nothing to average and is rejected here.
        std::array<double, 2> atomicAveragingInterval(const std::string& context) const;
        // Shared by both z-resolved density factors; see the definition for w(a).
        arma::cx_vec blochAtomOrbitalAmplitudes(const arma::cx_vec&, const arma::rowvec&, const arma::cx_vec&, const arma::rowvec&, const arma::rowvec&, const arma::rowvec&, const arma::rowvec&, bool) const;
        arma::cx_vec blochAtomicDensityFactor(const arma::cx_vec&, const arma::rowvec&, const arma::cx_vec&, const arma::rowvec&, const arma::rowvec&, const arma::rowvec&, const arma::rowvec&, bool applyGaugeConversion = true) const;
        arma::cx_mat computeAtomicPolarizability(const arma::rowvec&, bool excludeBSEWindow = false);
        AtomicScreeningResult computeAtomicAtQ(const arma::rowvec&, bool exchangeKernel = false);
        // Bare Coulomb kernel c(|q+G|) exp(-|q+G| |z-z'|) in g*nZ+i order, shared by both
        // z-resolved backends: nothing in it is specific to atomic planes. Uses
        // trunreciprocalLattice_, which is what every caller passed anyway. Nonzero widths
        // replace the exponential by its Gaussian average (gaussianCoulombFactor).
        arma::cx_mat bareCoulombKernel(const arma::rowvec&, const arma::vec&, const arma::vec&,
                                       const arma::vec&, const arma::vec&) const;
        void buildAtomicWStack();
        void computeAtomicRegularization();
        void setRegularizedHead(double q0, double V0, double epsilon);
        // The trailing pointers are optional diagnostic outputs: the z-plane-resolved
        // decomposition of the returned screened scalar, and the bare-kernel counterparts of
        // both. All are null on the production path, which is then bit-for-bit unchanged.
        std::complex<double> atomicRPAInteractionTerm(const arma::cx_vec&, const arma::cx_vec&, const arma::cx_vec&, const arma::cx_vec&, const arma::rowvec&, const arma::rowvec&, const arma::rowvec&, const arma::rowvec&, int, arma::cx_mat* siteResolved = nullptr, arma::cx_mat* bareResolved = nullptr, std::complex<double>* bareTerm = nullptr);
        // Exchange term of the q2d_atomic BSE with the bare interaction between atomic planes.
        std::complex<double> atomicExchangeTerm(const arma::cx_vec&, const arma::cx_vec&, const arma::cx_vec&, const arma::cx_vec&, const arma::rowvec&, const arma::rowvec&, const arma::rowvec&, const arma::rowvec&) const;
        arma::cx_vec bseCoefficients(const arma::cx_cube&, arma::uword kIndex, int column) const;
        void atomicDirectKernel(const arma::imat& basis, arma::cx_mat& K);
        void subtractAtomicScreenedExchange(const arma::imat& basis, arma::cx_mat& K) const;
        arma::mat atomicExchangeHead() const;
        void buildAuxiliaryMesh();
        void ensureAuxiliaryKStates();
        // Bands entering the screening polarizability; see decouple.hoppings.
        void solveScreeningBands(arma::rowvec&, arma::vec&, arma::cx_mat&) const;
        void applyScissor(arma::vec&) const;
        std::vector<std::pair<std::string, std::string>> screeningSignature() const;
        arma::vec lowdinOrbitalHeights() const;
        void resolveOrbitalHeights();
        void checkDecoupledWindow(const arma::mat& energies) const;
        void diagonalizeAuxiliaryMesh();
        void invalidateScreeningCaches();
        arma::mat readQPointsFile(std::string) const;

        public:
        // Static dielectric function, BSE initialization and energies
        // Requires initializeHamiltonian(), as for the existing dielectric methods.
        void computeAtomicScreening(const arma::mat& qPoints);
        void computeAtomicScreening(const std::string& qPointsFile);
        const std::vector<AtomicScreeningResult>& atomicScreeningResults() const { return screeningCache_.atomicResults; }
        const arma::vec& atomicPlanePositions() const { return atomicPlaneZ_; }
        // Channels of the z-resolved matrices: the planes, or the form-factor channels.
        const arma::vec& atomicChannelPositions() const { return atomicChannelZ_; }
        const arma::vec& atomicChannelWidths() const { return atomicChannelSigmaZ_; }
        void writeAtomicScreening(const std::string& filename) const;
        // Optional z-plane-pair decomposition of the BSE direct term (read-only diagnostic).
        // states holds explicit 1-based exciton indices; empty disables the diagnostic.
        void setAtomicZDecomposition(const arma::ivec& states);
        bool atomicZDecompositionRequested() const { return !zDecompositionStates_.is_empty(); }
        void computeAtomicZDecomposition(const arma::vec& eigval, const arma::cx_mat& eigvec);
        // Basis rows the current HBS was assembled from; empty before a successful BShamiltonian.
        const arma::imat& assembledBasis() const { return assembledBasis_; }
        const AtomicZDecomposition& atomicZDecomposition() const { return zDecomposition_; }
        // Layer assignment from layer.split or layer.zcuts: each atom by its plane, each orbital by its atom.
        const arma::uvec& layerSplits() const { return layerSplits_; }
        arma::uvec orbitalLayers() const;
        void printLayers() const;
        void writeAtomicZDecomposition(const std::string& filename) const;
        void initializeHamiltonian();
        void initializeScreeningAttributes(const ScreeningConfiguration&);
        void initializeScreeningAttributes(const ScreeningConfiguration&, const std::string);
        std::complex<double> computesingleDielectricFunctionMatrixElement();
        void PolarizabilityMesh();
        void compute_2D_DielectricMatrix();
        void compute_2D_DielectricMatrix(std::string);
        void compute_2D_DielectricMatrix(const arma::mat&);
        // Extends a dielectric matrix already computed or read from file to a larger G cutoff,
        // computing only the missing (G,G') elements.
        void augment_2D_DielectricMatrix(double);
        // q2d_averaged: atomic inverse first, then analytic uniform-z projection.
        // epsilonmatrix = inverse(projected inverse); Invepsilonmatrix = projected inverse.
        void computeAveragedDielectricMatrix(std::string);
        void computeAveragedDielectricMatrix(const arma::mat&);
        void compute_ScreenedPotential_regularization(bool);
        void invertDielectricMatrix();
        std::complex<double> selfenergyTerm(bool, uint64_t, uint64_t, const arma::cx_vec&, const arma::cx_vec&);
        void writeBandSelfEnergy(FILE*);
        void BShamiltonian();
        void BShamiltonian(const arma::imat& basis);
        std::unique_ptr<ResultTB> diagonalize(std::string method = "diag", int nstates = 8);

        // Fermi golden rule       
        double pairDensityOfStates(double, double) const;
        void writePairDOS(FILE*, double delta, int n = 100);
        arma::cx_vec ehPairCoefs(double, const arma::vec&, std::string side = "right");
        double fermiGoldenRule(const ExcitonTB&, const arma::cx_vec&, const arma::cx_vec&, double);
        double edgeFermiGoldenRule(const ExcitonTB&, const arma::cx_vec&, double, std::string side = "right", bool increasing = false);

        // Auxiliary routines for Fermi golden rule
        arma::rowvec findElectronHolePair(const ExcitonTB&, double, std::string, bool);

        // Print information
        void printInformation();
        void printReciprocalLattice();
     
        // Write BZ mesh in a file
        void writeBZtofile() const;
        // Write polarizability matrix in a file
        void writePolarizabilityMatrix(std::string) const;
        // Read inverse of dielectric matrix in a file
        void readInverseDielectricMatrix(std::string);
        // Write inverse of dielectric matrix in a file
        void writeInverseDielectricMatrix(std::string); // if the user did not compute the inverse dielectric matrix, then the method tries to do it
        // Write dielectric matrix in a file
        void writeDielectricMatrix(std::string) const;
        void printScreeningSummary();
        void printLoadedScreeningSummary() const;
        // Screening reuse (exciton key screening.file): written once, read back by later runs
        void saveScreening(const std::string&) const;
        bool loadScreening(const std::string&);

        // Verifies if potential chosen is 'rpa' and if a screening file was not provided
        void verifypotential();
};

}
