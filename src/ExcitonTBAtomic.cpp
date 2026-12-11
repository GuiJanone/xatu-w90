#include <exception>
#include "xatu/ExcitonTB.hpp"
#include "xatu/utils.hpp"
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <algorithm>

// BLAS Hermitian rank-k update, C = alpha A A^dagger + beta C
extern "C" void zherk_(char* uplo, char* trans, arma::blas_int* n, arma::blas_int* k, double* alpha,
                       std::complex<double>* a, arma::blas_int* lda, double* beta, std::complex<double>* c,
                       arma::blas_int* ldc, std::size_t, std::size_t);

namespace xatu {
void ExcitonTB::ensureAtomicPlanes() {
    if ((screeningMode_ != "q2d_atomic" && screeningMode_ != "q2d_averaged") || mode_ != "reciprocalspace")
        throw std::invalid_argument("Atomic screening requires q2d_atomic or q2d_averaged in reciprocalspace.");
    // The inherited public gauge accessor is a value snapshot, not a reference.
    // Until that shared pipeline is corrected, reject non-lattice requests explicitly.
    if (gauge_ != "lattice")
        throw std::invalid_argument("Atomic screening currently supports lattice gauge only.");
    if (!atomicPlaneZ_.is_empty()) return;
    const arma::vec z = system_->motif.col(2);
    if (z.is_empty() || !z.is_finite()) throw std::invalid_argument("Invalid atomic heights.");
    resolveOrbitalHeights();
    const arma::vec& zo = orbitalHeight_;
    orbitalPlane_.set_size(zo.n_elem);
    if (system_->overlapMatrices.empty()) {
        // Only exactly equal heights are merged; all complex in-plane phases survive.
        atomicPlaneZ_ = arma::unique(zo);
        for (arma::uword a=0; a<zo.n_elem; ++a)
            orbitalPlane_(a) = arma::uvec(arma::find(atomicPlaneZ_ == zo(a), 1))(0);
    }
    else {
        // Lowdin heights are never exactly equal: group within formfactor.ztol, each plane at the
        // mean height of its members.
        const arma::uvec order = arma::stable_sort_index(zo);
        std::vector<double> planes;
        for (arma::uword start=0, end; start<order.n_elem; start=end) {
            end = start;
            while (end<order.n_elem && zo(order(end))-zo(order(start))<formFactorZtol_) ++end;
            const arma::uvec group = order.subvec(start, end-1);
            orbitalPlane_(group).fill(planes.size());
            planes.push_back(arma::mean(zo(group)));
        }
        atomicPlaneZ_ = arma::vec(planes);
    }
    if (trunreciprocalLattice_.is_empty() || arma::norm(trunreciprocalLattice_.row(0))>1e-7)
        throw std::invalid_argument("Atomic screening requires G=0 first.");
    if (formFactor_) buildFormFactorChannels();
    else {
        atomicChannelZ_ = atomicPlaneZ_;
        atomicChannelSigmaZ_.zeros(atomicPlaneZ_.n_elem);
        atomicChannelPlane_ = arma::regspace<arma::uvec>(0, atomicPlaneZ_.n_elem - 1);
    }
}

/**
 * Reads the crystal2wannier --spread sidecar: a comment line, the orbital count, then one line
 * per orbital, idx atom Z l m tau_x tau_y tau_z s_xx s_yy s_zz (Angstrom, Angstrom^2), idx being
 * the 1-based orbital index of the Hamiltonian. Every line must match an orbital of the system,
 * in order and at the same centre to 1e-6 Angstrom. No line is skipped or guessed.
 */
arma::mat ExcitonTB::readOrbitalSpreads(const std::string& filename, const std::string& key) const {
    std::ifstream in(filename);
    if (!in) throw std::invalid_argument(key + ": cannot open " + filename);
    const arma::uword norb = system_->basisdim;
    std::string line;
    long declared = -1;
    while (std::getline(in, line)) {
        const std::size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') continue;
        std::istringstream header(line);
        if (!(header >> declared)) throw std::invalid_argument(key + ": expected the orbital count, got '" + line + "'.");
        break;
    }
    if (declared < 0) throw std::invalid_argument(key + ": no orbital count in " + filename);
    if (static_cast<arma::uword>(declared) != norb)
        throw std::invalid_argument(key + ": " + filename + " declares " + std::to_string(declared) +
            " orbitals, the Hamiltonian has " + std::to_string(norb) + ". (A spinor Hamiltonian counts both "
            "spin components; a sidecar declaring the spatial count only is not accepted.)");

    // Centre of each orbital as XATU places it: the motif position of its atom.
    arma::mat centre(norb, 3);
    for (int a = 0, alpha = 0; a < system_->natoms; ++a)
        for (arma::uword o = 0; o < system_->orbitals(system_->motif(a, 3)); ++o, ++alpha)
            centre.row(alpha) = system_->motif.row(a).subvec(0, 2);

    arma::mat spread(norb, 3);
    arma::uword read = 0, badCentres = 0, firstBad = 0;
    double worst = 0;
    while (std::getline(in, line)) {
        const std::size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos) continue;
        if (read == norb) throw std::invalid_argument(key + ": more than " + std::to_string(norb) + " orbital lines.");
        std::istringstream row(line);
        long idx, atom, Z, l, m;
        double tau[3], s[3];
        if (!(row >> idx >> atom >> Z >> l >> m >> tau[0] >> tau[1] >> tau[2] >> s[0] >> s[1] >> s[2]))
            throw std::invalid_argument(key + ": malformed orbital line '" + line + "'.");
        if (idx != static_cast<long>(read + 1))
            throw std::invalid_argument(key + ": orbital line " + std::to_string(read + 1) +
                                        " has index " + std::to_string(idx) + "; indices must run 1.." + std::to_string(norb) + " in order.");
        for (int x = 0; x < 3; ++x) {
            if (!std::isfinite(s[x]) || s[x] < 0)
                throw std::invalid_argument(key + ": orbital " + std::to_string(idx) + " has a negative or non-finite variance.");
            spread(read, x) = s[x];
        }
        const double distance = arma::norm(arma::rowvec{tau[0], tau[1], tau[2]} - centre.row(read));
        if (!(distance <= 1e-6)) {
            if (badCentres++ == 0) firstBad = read;
            worst = std::max(worst, distance);
        }
        ++read;
    }
    if (read != norb)
        throw std::invalid_argument(key + ": " + std::to_string(read) + " orbital lines, expected " + std::to_string(norb) + ".");
    if (badCentres > 0)
        throw std::invalid_argument(key + ": " + std::to_string(badCentres) + " orbital centre(s) differ from XATU's "
            "orbital positions by more than 1e-6 Angstrom (first: orbital " + std::to_string(firstBad + 1) +
            ", largest difference " + std::to_string(worst) + " Angstrom).");
    return spread;
}

/**
 * Height <phi_a|z|phi_a> = (1/N_k) sum_k [S^-1/2 Z S^-1/2]_aa of the Lowdin orbitals phi = chi S^-1/2, on
 * a Gamma-centred max(ncell,12)^ndim mesh. The BSE works in the Lowdin basis, so its orbital charge sits
 * at this height, not at the position of the non-orthogonal orbital chi. The k sum is serial so the
 * result does not depend on the thread count.
 */
arma::vec ExcitonTB::lowdinOrbitalHeights() const {
    if (system_->Rhop.n_elem != system_->unitCellList.n_rows)
        throw std::runtime_error("Non-orthogonal model without position matrices: the Lowdin orbital "
                                 "centres, which the q2d screening needs, cannot be computed.");
    const int n = std::max<int>(ncell, 12), ndim = system_->ndim;
    const arma::uword norb = system_->basisdim, nR = system_->unitCellList.n_rows;
    const arma::uword nk = static_cast<arma::uword>(std::llround(std::pow(n, ndim)));
    arma::mat contribution(norb, nk);
    #pragma omp parallel for schedule(static)
    for (arma::uword ik = 0; ik < nk; ++ik) {
        arma::rowvec k(3, arma::fill::zeros);
        arma::uword rest = ik;
        for (int j = ndim - 1; j >= 0; --j, rest /= n)
            k += (2.0*(rest % n) + (n % 2) - n)/(2.0*n) * system_->reciprocalLattice.row(j);
        arma::cx_mat Z(norb, norb, arma::fill::zeros);
        for (arma::uword iR = 0; iR < nR; ++iR)
            Z += system_->Rhop(iR).slice(2) * std::exp(std::complex<double>(0, arma::dot(k, system_->unitCellList.row(iR))));
        const arma::cx_mat sRoot = system_->lowdinMatrix(k);
        const arma::cx_mat T = sRoot*Z*sRoot;
        contribution.col(ik) = arma::real(T.diag());
    }
    arma::vec height(norb, arma::fill::zeros);
    for (arma::uword ik = 0; ik < nk; ++ik) height += contribution.col(ik);
    return height/static_cast<double>(nk);
}

void ExcitonTB::resolveOrbitalHeights() {
    const arma::uword norb = system_->basisdim;
    if (orbitalHeight_.n_elem == norb) return;
    arma::vec h(norb);
    for (int a = 0, alpha = 0; a < system_->natoms; ++a)
        for (arma::uword o = 0; o < system_->orbitals(system_->motif(a, 3)); ++o, ++alpha)
            h(alpha) = system_->motif(a, 2);
    if (!system_->overlapMatrices.empty()) {
        const arma::vec lowdin = lowdinOrbitalHeights();
        std::cout << "Non-orthogonal model: orbital charges placed at the Lowdin heights (largest shift from the "
                     "motif height " << arma::abs(lowdin - h).max() << " Angstrom)." << std::endl;
        h = lowdin;
    }
    orbitalHeight_ = h;
}

void ExcitonTB::readFormFactor(const std::string& filename) {
    orbitalSpread_ = readOrbitalSpreads(filename, "formfactor.file");
    orbitalSigmaPar2_ = 0.5*(orbitalSpread_.col(0) + orbitalSpread_.col(1));
}

/**
 * Channels of the form factor: on each atomic plane, the orbitals sorted by sigma_z = sqrt(s_zz)
 * are split greedily, a new channel starting whenever an orbital's sigma_z exceeds that of the
 * channel's first (smallest) member by formfactor.ztol or more. Every pair inside a channel then
 * differs by less than ztol. The channel width is the mean sigma_z of its members. Channels are
 * ordered by plane, then by width.
 */
void ExcitonTB::buildFormFactorChannels() {
    const arma::uword norb = system_->basisdim, nplanes = atomicPlaneZ_.n_elem;
    if (orbitalSpread_.n_rows != norb) throw std::runtime_error("Form factor: the sidecar was not read.");
    const arma::vec sigmaZ = arma::sqrt(orbitalSpread_.col(2));
    const arma::uvec& orbitalPlane = orbitalPlane_;

    std::vector<double> z, width;
    std::vector<arma::uword> plane, count;
    orbitalChannel_.set_size(norb);
    for (arma::uword p = 0; p < nplanes; ++p) {
        const arma::uvec members = arma::find(orbitalPlane == p);
        const arma::uvec order = members(arma::stable_sort_index(sigmaZ(members)));
        arma::uword start = 0;
        while (start < order.n_elem) {
            arma::uword end = start;
            while (end < order.n_elem && sigmaZ(order(end)) - sigmaZ(order(start)) < formFactorZtol_) ++end;
            const arma::uvec group = order.subvec(start, end - 1);
            orbitalChannel_(group).fill(z.size());
            z.push_back(atomicPlaneZ_(p));
            width.push_back(arma::mean(sigmaZ(group)));
            plane.push_back(p);
            count.push_back(group.n_elem);
            start = end;
        }
    }
    atomicChannelZ_ = arma::vec(z);
    atomicChannelSigmaZ_ = arma::vec(width);
    atomicChannelPlane_ = arma::uvec(plane);
    if (channelsReported_) return;
    channelsReported_ = true;
    std::cout << "Orbital form factor from " << formFactorFile_ << " (formfactor.ztol " << formFactorZtol_
              << " Angstrom): " << z.size() << " channels on " << nplanes << " planes" << std::endl;
    for (arma::uword p = 0; p < nplanes; ++p)
        std::cout << "  plane " << p << " z = " << atomicPlaneZ_(p) << ": "
                  << arma::accu(atomicChannelPlane_ == p) << " channel(s)" << std::endl;
    std::cout << "  channel  plane            z      sigma_z  orbitals" << std::endl;
    for (arma::uword c = 0; c < z.size(); ++c)
        std::cout << "  " << std::right << std::setw(7) << c << std::setw(7) << plane[c] << std::setw(13) << z[c]
                  << std::setw(13) << width[c] << std::setw(10) << count[c] << std::left << std::endl;
}

std::array<double, 2> ExcitonTB::atomicAveragingInterval(const std::string& context) const {
    if (atomicPlaneZ_.is_empty())
        throw std::runtime_error(context + ": atomic planes are not available yet.");
    const double lo = zaverage_zmin_set_ ? zaverage_zmin_ : atomicPlaneZ_.min() - zaverage_margin_;
    const double hi = zaverage_zmax_set_ ? zaverage_zmax_ : atomicPlaneZ_.max() + zaverage_margin_;
    if (!(hi > lo) || !std::isfinite(lo + hi))
        throw std::invalid_argument(context + ": the atomic planes span no thickness, so there is "
                                    "nothing to average over. Set zaverage.margin, or zaverage.zmin and zaverage.zmax.");
    if (atomicPlaneZ_.min() < lo || atomicPlaneZ_.max() > hi)
        throw std::invalid_argument(context + ": averaging interval must contain all atomic planes.");
    const std::string planes = "atomic planes, margin " + std::to_string(zaverage_margin_);
    std::cout << context << ": uniform-z average over [" << lo << ", " << hi << "]"
              << " (zmin from " << (zaverage_zmin_set_ ? "zaverage.zmin" : planes)
              << ", zmax from " << (zaverage_zmax_set_ ? "zaverage.zmax" : planes) << ")" << std::endl;
    return {lo, hi};
}

arma::cx_mat ExcitonTB::bareCoulombKernel(const arma::rowvec& q, const arma::vec& z, const arma::vec& zp,
                                          const arma::vec& sz, const arma::vec& szp) const {
    if (q.n_elem!=3 || !q.is_finite() || std::abs(q(2))>1e-12)
        throw std::invalid_argument("Bare Coulomb kernel requires finite in-plane q.");
    arma::vec k(trunreciprocalLattice_.n_rows), c(k.n_elem,arma::fill::zeros);
    for (arma::uword g=0; g<k.n_elem; ++g) {
        const arma::rowvec qg=q+trunreciprocalLattice_.row(g);
        if (std::abs(qg(2))>1e-12) throw std::invalid_argument("Bare Coulomb kernel requires in-plane G.");
        k(g)=arma::norm(qg);
        // Preserve the existing singular-block convention. The BSE adds its scalar head separately.
        if (k(g)>=1e-7) c(g)=coulomb_2D_FT(qg);
    }
    return atomicCoulombKernel(k,c,z,zp,sz,szp);
}

/**
 * Atomic-plane screening at momentum q.
 * @param exchangeKernel Build the interaction of the crpa exchange instead of the direct-term W: the
 * polarizability leaves out the BSE window, whose transitions the BSE already treats explicitly, and
 * the singular block q + G = 0 holds the finite part of the bare kernel (atomicExchangeHead), the
 * part that acts on neutral transition densities, instead of zero.
 */
AtomicScreeningResult ExcitonTB::computeAtomicAtQ(const arma::rowvec& q, bool exchangeKernel) {
    ensureAtomicPlanes();
    if (eigvalKStack_.is_empty())
        throw std::runtime_error("Call initializeHamiltonian after configuring atomic screening.");
    arma::cx_mat B=bareCoulombKernel(q,atomicChannelZ_,atomicChannelZ_,atomicChannelSigmaZ_,atomicChannelSigmaZ_);
    if (exchangeKernel) {
        const arma::uword n=atomicChannelZ_.n_elem;
        for (arma::uword g=0; g<trunreciprocalLattice_.n_rows; ++g)
            if (arma::norm(q+trunreciprocalLattice_.row(g))<1e-7)
                B.submat(g*n,g*n,g*n+n-1,g*n+n-1)=arma::conv_to<arma::cx_mat>::from(atomicExchangeHead());
    }
    const arma::uword nk=nk_aux_, dim=system_->basisdim;
    eigveckqStack_.set_size(dim,dim,nk);
    eigvalkqStack_.set_size(dim,nk);
    #pragma omp parallel for
    for (arma::uword ik=0; ik<nk; ++ik) {
        arma::vec ev;
        arma::cx_mat U;
        arma::rowvec kq=kpoints_aux_.row(ik)+q;
        solveScreeningBands(kq,ev,U);
        U=fixGlobalPhase(U);
        eigvalkqStack_.col(ik)=ev;
        eigveckqStack_.slice(ik)=U;
    }
    checkDecoupledWindow(eigvalkqStack_);
    const arma::cx_mat P=computeAtomicPolarizability(q,exchangeKernel);
    if (!decoupleLocalFields_) return solveAtomicScreening(P,B);

    // Layers screen each other only through the in-plane average of the potential: the
    // response R is solved with the G != 0 Coulomb coupling between layers removed (B is
    // block diagonal in G, G = 0 first). The electron-hole interaction keeps the full B.
    // Channels repeat the height of their plane, so they fall in that plane's layer.
    const arma::uvec planeLayer=layerIndices(atomicChannelZ_,layerSplits_);
    const arma::uword n=atomicChannelZ_.n_elem;
    arma::cx_mat screeningB=B;
    for (arma::uword i=n; i<B.n_rows; ++i)
        for (arma::uword j=n; j<B.n_cols; ++j)
            if (planeLayer(i%n)!=planeLayer(j%n)) screeningB(i,j)=0;
    AtomicScreeningResult result=solveAtomicScreening(P,screeningB);
    result.B=B;
    result.W=B+B*result.R*B;
    return result;
}

void ExcitonTB::computeAtomicScreening(const arma::mat& qPoints) {
    ensureAtomicPlanes();
    if (qPoints.n_cols!=3 || qPoints.n_rows==0 || !qPoints.is_finite())
        throw std::invalid_argument("Atomic screening needs an Nq x 3 q table.");
    setq_points_list(qPoints);
    ensureAuxiliaryKStates();
    std::vector<AtomicScreeningResult> results;
    results.reserve(qPoints.n_rows);
    Progress progress("Computing the atomic-plane screening at " + std::to_string(qPoints.n_rows) + " q points",
                      qPoints.n_rows);
    double largestResidual=0;
    for (arma::uword i=0; i<qPoints.n_rows; ++i) {
        results.push_back(computeAtomicAtQ(qPoints.row(i)));
        largestResidual=std::max(largestResidual,results.back().residual);
        progress.tick();
    }
    progress.finish();
    std::cout << "Largest relative residual of the screening solve: " << largestResidual << std::endl;
    screeningCache_.atomicResults=std::move(results);
    Chimatrix_.reset(); epsilonmatrix_.reset(); Invepsilonmatrix_.reset(); averagedWmatrix_.reset();
    eigveckqStack_.reset(); eigvalkqStack_.reset();
}

void ExcitonTB::computeAtomicScreening(const std::string& qPointsFile) {
    computeAtomicScreening(readQPointsFile(qPointsFile));
}

void ExcitonTB::computeAveragedDielectricMatrix(std::string filename) {
    computeAveragedDielectricMatrix(readQPointsFile(filename));
}

void ExcitonTB::computeAveragedDielectricMatrix(const arma::mat& qs) {
    if (screeningMode_ != "q2d_averaged")
        throw std::invalid_argument("Averaged dielectric response requires q2d_averaged mode.");
    ensureAtomicPlanes();
    const std::array<double,2> interval=atomicAveragingInterval("q2d_averaged");
    const double lo=interval[0], hi=interval[1];
    // Keep the full (G,plane) response through inversion; only then reduce z.
    computeAtomicScreening(qs);
    const arma::uword ng=trunreciprocalLattice_.n_rows;
    arma::cx_cube inverse(ng,ng,qs.n_rows), effective(ng,ng,qs.n_rows), interaction(ng,ng,qs.n_rows);
    const arma::cx_mat identity=arma::eye<arma::cx_mat>(ng,ng);
    for (arma::uword iq=0;iq<qs.n_rows;++iq) {
        arma::vec k(ng),c(ng);
        const auto& a=screeningCache_.atomicResults[iq];
        // The same prefactor bareCoulombKernel used, zero on the singular block. Not read off
        // the diagonal of B, which carries the same-channel factor F(k,0,t) with a form factor.
        for (arma::uword g=0;g<ng;++g) {
            const arma::rowvec qg=qs.row(iq)+trunreciprocalLattice_.row(g);
            k(g)=arma::norm(qg);
            c(g)=k(g)>=1e-7 ? coulomb_2D_FT(qg) : 0.0;
        }
        inverse.slice(iq)=averageAtomicInverseDielectric(a,atomicChannelZ_,atomicChannelSigmaZ_,k,c,lo,hi);
        // Preserve the existing paired matrix-output API. This inverse of the
        // reduced response is NOT an average of the microscopic epsilon.
        if (!arma::solve(effective.slice(iq),inverse.slice(iq),identity,arma::solve_opts::no_approx) ||
            !effective.slice(iq).is_finite() ||
            arma::norm(inverse.slice(iq)*effective.slice(iq)-identity,"fro")>1e-10*arma::norm(identity,"fro"))
            throw std::runtime_error("q2d_averaged: singular or inaccurate projected inverse response.");
        // What the BSE contracts: W between two uniform charge profiles, Coulomb factors
        // included. M above averages only the observation side and carries one Coulomb
        // factor, so it is not a charge-charge interaction.
        interaction.slice(iq)=averageAtomicScreenedInteraction(a,atomicChannelZ_,atomicChannelSigmaZ_,k,c,lo,hi);
        const arma::cx_mat& Wbar=interaction.slice(iq);
        // R is Hermitian for a Hermitian static P and B is real symmetric, so Wbar must be.
        // Checked, not enforced: a violation means the response is wrong, not noisy.
        if (!Wbar.is_finite() ||
            arma::norm(Wbar-Wbar.t(),"fro")>1e-10*std::max(1.0,arma::norm(Wbar,"fro")))
            throw std::runtime_error("q2d_averaged: averaged screened interaction is not Hermitian.");
    }
    Invepsilonmatrix_=std::move(inverse);
    epsilonmatrix_=std::move(effective);
    averagedWmatrix_=std::move(interaction);
    std::cout << "q2d_averaged: atomic inverse first, then the uniform-z average above.\n"
              << "epsilon_M = 1 / projected_inverse(0,0); epsilon output is inverse(projected_inverse).\n"
              << "BSE uses Wbar = Vbar + J R J^dagger, both coordinates averaged on the same interval."
              << std::endl;
}

void ExcitonTB::buildAtomicWStack() {
    if (screeningCache_.atomicReady) return;
    // q = k - k' of the BSE lies on the full Gamma-centred mesh, even with a submesh or a shift
    const arma::mat qs=system_->meshBZ;
    setq_points_list(qs);
    // The bare kernel B comes free with the solve. Only the optional z-plane diagnostic reads
    // it, so it is kept only when that diagnostic was requested.
    const bool keepBare=atomicZDecompositionRequested();
    std::vector<arma::cx_mat> stack(qs.n_rows), bare(keepBare ? qs.n_rows : 0);
    Progress progress("Computing the screened interaction W(q) at the " + std::to_string(qs.n_rows)
                      + " q points of the BSE k mesh", qs.n_rows);
    for (arma::uword iq=0; iq<qs.n_rows; ++iq) {
        AtomicScreeningResult r=computeAtomicAtQ(qs.row(iq));
        if (iq == 0) {
            // All matrices of the stack are allocated before the next q point: each solve frees temporaries of the
            // same size, and storing the results between them fragmented the heap (In2Se3, 483 x 483 per q: the
            // stack took 6.8 MB per q point instead of 3.7 MB)
            for (arma::uword jq=1; jq<qs.n_rows; ++jq) {
                stack[jq].set_size(r.W.n_rows, r.W.n_cols);
                if (keepBare) bare[jq].set_size(r.B.n_rows, r.B.n_cols);
            }
        }
        if (keepBare) bare[iq]=r.B;
        stack[iq]=r.W;
        progress.tick();
    }
    progress.finish();
    screeningCache_.atomicW=std::move(stack);
    screeningCache_.atomicV=std::move(bare);
    screeningCache_.atomicReady=true;
    Chimatrix_.reset(); epsilonmatrix_.reset(); Invepsilonmatrix_.reset();
    eigveckStack_.reset(); eigvalkStack_.reset();
    eigveckqStack_.reset(); eigvalkqStack_.reset();
}

void ExcitonTB::computeAtomicRegularization() {
    W00_at_0_=0;
    V00_at_0_=0;
    if (percentage_==0) return;
    if (!std::isfinite(percentage_) || percentage_<0)
        throw std::invalid_argument("Atomic q=0 regularization requires nonnegative percentage.");
    arma::mat ks=system_->meshBZ;
    sortVectors(ks);
    if (ks.n_rows<2) throw std::invalid_argument("Atomic regularization needs at least two k points.");
    const arma::rowvec q0=percentage_*ks.row(1);
    const double k=arma::norm(q0);
    if (k<1e-7) throw std::invalid_argument("Atomic regularization q0 falls inside the omitted singular block.");
    // The mode's own bare over screened scalar interaction at momentum q.
    auto epsilonAt=[&](const arma::rowvec& q) {
        const auto result=computeAtomicAtQ(q);
        double bare=0, screened=0;
        if (screeningMode_=="q2d_averaged") {
            // Both coordinates averaged over the window, as in the Wbar the BSE contracts.
            // averageAtomicHead returns c*bareFactor + a^T R a, so zeroing R leaves the bare part.
            const std::array<double,2> interval=atomicAveragingInterval("q2d_averaged W00(q=0)");
            AtomicScreeningResult bareResult=result;
            bareResult.R.zeros();
            bare=std::real(averageAtomicHead(bareResult,atomicChannelZ_,atomicChannelSigmaZ_,k,coulomb_2D_FT(q),interval[0],interval[1]));
            screened=std::real(averageAtomicHead(result,atomicChannelZ_,atomicChannelSigmaZ_,k,coulomb_2D_FT(q),interval[0],interval[1]));
        }
        else {
            // The q=0 term multiplies plane-summed densities, so weight every ordered pair of planes
            // (channels) equally in the G=0 block. No averaging window enters.
            const arma::uword n=atomicChannelZ_.n_elem;
            bare=arma::accu(arma::real(result.B.submat(0,0,n-1,n-1)));
            screened=arma::accu(arma::real(result.W.submat(0,0,n-1,n-1)));
        }
        return bare/screened;
    };
    // The head averages W over every direction of the disk. To first order in q the screening is
    // a rank-2 tensor, so for anisotropic systems the average over q0 and the perpendicular
    // direction is exact at that order, as in the 2d mode.
    const double epsilon=isotropic ? epsilonAt(q0)
                                   : 0.5*(epsilonAt(q0)+epsilonAt(arma::rowvec{-q0(1),q0(0),0}));
    setRegularizedHead(k,coulomb_2D_FT(q0),epsilon);
    if (!std::isfinite(W00_at_0_)) throw std::runtime_error("Non-finite atomic q=0 regularization.");
    // Bare counterpart for the optional z-plane diagnostic: the same rule with no screening.
    V00_at_0_=regularizedHead(coulomb_2D_FT(q0),1.0);
}

void ExcitonTB::writeAtomicScreening(const std::string& filename) const {
    if (screeningCache_.atomicResults.empty()) throw std::runtime_error("No atomic screening results to write.");
    std::ofstream out(filename);
    if (!out) throw std::runtime_error("Cannot open atomic screening output.");
    out << std::setprecision(17) << "# xatu_q2d_atomic_v1\n"
        << "# index = G*Nplanes+plane; coordinates Angstrom, q and G inverse Angstrom\n"
        << "# P electronic point-density susceptibility; B bare interaction; R=(I-PB)^-1 P; W=B+B R B\n"
        << "# epsilon_at=I-BP acts on potentials sampled at planes; NOT a collocation operator\n"
        << "# inverse_epsilon_at=I+B R; singular |q+G|<1e-7 Coulomb blocks omitted\n"
        << "# W in eV, P and R in inverse eV; q=0 scalar BSE correction is NOT included\n";
    if (formFactor_) {
        out << "# orbital form factor " << formFactorFile_ << ", formfactor.ztol " << formFactorZtol_ << " Angstrom:\n"
            << "#   'planes' lists channels, not planes: Nplanes below is the channel count and index = G*Nchannels+channel\n"
            << "#   each line: z sigma_z parent_plane; sigma_z is the rms z width of the channel's Gaussian profile,\n"
            << "#   parent_plane the 0-based index of its atomic plane in increasing z\n"
            << "#   P carries the in-plane factors exp(-|q+G|^2 sigma_par^2/2) of each orbital; B is the Coulomb\n"
            << "#   interaction between the channels' Gaussian profiles\n"
            << "planes " << atomicChannelZ_.n_elem << "\n";
        for (arma::uword c=0; c<atomicChannelZ_.n_elem; ++c)
            out << atomicChannelZ_(c) << " " << atomicChannelSigmaZ_(c) << " " << atomicChannelPlane_(c) << "\n";
    }
    else {
        out << "planes " << atomicPlaneZ_.n_elem << "\n";
        for (double z:atomicPlaneZ_) out << z << "\n";
    }
    out << "G " << trunreciprocalLattice_.n_rows << "\n";
    for (arma::uword g=0; g<trunreciprocalLattice_.n_rows; ++g)
        out << trunreciprocalLattice_(g,0) << " " << trunreciprocalLattice_(g,1) << " " << trunreciprocalLattice_(g,2) << "\n";
    for (arma::uword iq=0; iq<screeningCache_.atomicResults.size(); ++iq) {
        out << "q " << iq << " " << qpoints_list_(iq,0) << " " << qpoints_list_(iq,1) << " " << qpoints_list_(iq,2) << "\n";
        const auto& a=screeningCache_.atomicResults[iq];
        const arma::cx_mat identity=arma::eye<arma::cx_mat>(a.B.n_rows,a.B.n_cols);
        auto write=[&](const char* name,const arma::cx_mat& m) {
            out << name << " " << m.n_rows << "\n";
            for (arma::uword i=0;i<m.n_rows;++i)
                for (arma::uword j=0;j<m.n_cols;++j)
                    out << std::real(m(i,j)) << " " << std::imag(m(i,j)) << "\n";
        };
        write("P",a.P); write("B",a.B); write("R",a.R); write("W",a.W);
        write("epsilon_at",identity-a.B*a.P); write("inverse_epsilon_at",identity+a.B*a.R);
    }
    if (!out) throw std::runtime_error("Failed writing atomic screening output.");
}

arma::cx_vec ExcitonTB::blochAtomicDensityFactor(const arma::cx_vec& coefs1,
                                                    const arma::rowvec& k_coefs1,
                                                    const arma::cx_vec& coefs2,
                                                    const arma::rowvec& k_coefs2,
                                                    const arma::rowvec& phase_k1,
                                                    const arma::rowvec& phase_k2,
                                                    const arma::rowvec& G,
                                                    bool applyGaugeConversion) const {
    if (formFactor_) {
        // Per orbital: conj(c1) c2 f_alpha(|K|) exp(-i K . t_a), K = phase_k1 - phase_k2 + G, scattered
        // onto the orbital's channel. f_alpha(k) = exp(-k^2 sigma_par^2 / 2), 1 at K = 0.
        arma::cx_vec c1 = coefs1, c2 = coefs2;
        if (applyGaugeConversion && this->gauge == "atomic") {
            c1 = this->system_->latticeToAtomicGauge(coefs1, k_coefs1);
            c2 = this->system_->latticeToAtomicGauge(coefs2, k_coefs2);
        }
        const arma::rowvec K = phase_k1 - phase_k2 + G;
        const double K2 = arma::dot(K, K);
        arma::cx_vec density(atomicChannelZ_.n_elem, arma::fill::zeros);
        int alpha = 0;
        for (int a = 0; a < this->system->natoms; ++a) {
            const std::complex<double> phase = std::exp(std::complex<double>(0, -arma::dot(K, this->system->motif.row(a).subvec(0, 2))));
            const int norbitals = this->system->orbitals(this->system->motif(a, 3));
            for (int o = 0; o < norbitals; ++o, ++alpha)
                density(orbitalChannel_(alpha)) += std::conj(c1(alpha)) * c2(alpha) * std::exp(-0.5*K2*orbitalSigmaPar2_(alpha)) * phase;
        }
        return density;
    }
    arma::cx_vec c1 = coefs1, c2 = coefs2;
    if (applyGaugeConversion && this->gauge == "atomic") {
        c1 = this->system_->latticeToAtomicGauge(coefs1, k_coefs1);
        c2 = this->system_->latticeToAtomicGauge(coefs2, k_coefs2);
    }
    const arma::rowvec K = phase_k1 - phase_k2 + G;
    arma::cx_vec density(atomicPlaneZ_.n_elem, arma::fill::zeros);
    // Scatter each orbital onto its plane (its own height: orbitals of one atom may differ).
    for (int a = 0, alpha = 0; a < this->system->natoms; ++a) {
        const std::complex<double> phase = std::exp(std::complex<double>(0, -arma::dot(K, this->system->motif.row(a).subvec(0, 2))));
        for (arma::uword o = 0; o < this->system->orbitals(this->system->motif(a, 3)); ++o, ++alpha)
            density(orbitalPlane_(alpha)) += std::conj(c1(alpha)) * c2(alpha) * phase;
    }
    return density;
}

arma::cx_mat ExcitonTB::computeAtomicPolarizability(const arma::rowvec& q, bool excludeBSEWindow) {
    const arma::mat& reciprocalVectors = trunreciprocalLattice_;
    const arma::uword nGs = reciprocalVectors.n_rows;
    const arma::uword Nz = atomicChannelZ_.n_elem;
    const arma::uword dim = system->basisdim;
    const uint nk = this->nk_aux;

    if (this->eigveckqStack_.is_empty() || this->eigvalkqStack_.is_empty()) {
        throw std::runtime_error("H(k+q) must be diagonalized before computing atomic polarizability.");
    }

    // The density of a transition is D = S z: z(alpha) = conj(c1(alpha)) c2(alpha) depends on k,
    // S = f_alpha(|q+G|) exp(-i (q+G).t_alpha) on the orbital's channel does not. Hence
    // P = S M S^dagger with M = sum_k,t z_t z_t^dagger / dE_t, the same sum regrouped. Orbitals
    // with the same atom, channel and width share a column of S and are summed first ("sites").
    arma::uvec orbitalSite(dim);
    std::vector<arma::uword> siteAtom, siteChannel, siteOrbital;
    for (int a = 0, alpha = 0; a < system->natoms; ++a) {
        for (arma::uword o = 0; o < system->orbitals(system->motif(a, 3)); ++o, ++alpha) {
            const arma::uword channel = formFactor_ ? orbitalChannel_(alpha) : orbitalPlane_(alpha);
            arma::uword s = 0;
            while (s < siteAtom.size() && !(siteAtom[s] == static_cast<arma::uword>(a) && siteChannel[s] == channel &&
                   (!formFactor_ || orbitalSigmaPar2_(siteOrbital[s]) == orbitalSigmaPar2_(alpha)))) ++s;
            if (s == siteAtom.size()) { siteAtom.push_back(a); siteChannel.push_back(channel); siteOrbital.push_back(alpha); }
            orbitalSite(alpha) = s;
        }
    }
    const arma::uword nSites = siteAtom.size();

    // The atomic gauge multiplies conj(c1) c2 by exp(i k.t) exp(-i (k+q).t) = exp(-i q.t), also k-independent.
    const bool atomicGauge = this->gauge == "atomic";
    arma::cx_mat S(nGs*Nz, nSites, arma::fill::zeros);
    for (arma::uword ig = 0; ig < nGs; ++ig) {
        const arma::rowvec K = q + reciprocalVectors.row(ig);
        for (arma::uword s = 0; s < nSites; ++s) {
            const arma::rowvec t = system->motif.row(siteAtom[s]).subvec(0, 2);
            std::complex<double> value = std::exp(std::complex<double>(0, -arma::dot(K, t)));
            if (atomicGauge) value *= std::exp(std::complex<double>(0, -arma::dot(q, t)));
            if (formFactor_) value *= std::exp(-0.5*arma::dot(K, K)*orbitalSigmaPar2_(siteOrbital[s]));
            S(ig*Nz + siteChannel[s], s) = value;
        }
    }

    const int nvbands = system->fermiLevel + 1;
    const int nTransC = this->nconductionbands_;
    const int nTransV = this->nvalencebands_;

    // Band pairs (v,c) of the BSE window, skipped when excludeBSEWindow is set.
    arma::umat inWindow(system->basisdim, system->basisdim, arma::fill::zeros);
    if (excludeBSEWindow)
        for (arma::sword v : valenceBands_)
            for (arma::sword c : conductionBands_)
                inWindow(v, c) = 1;

    const int max_threads = omp_get_max_threads();
    std::vector<arma::cx_mat> M_local(max_threads, arma::cx_mat(nSites, nSites, arma::fill::zeros));

    // M = sum_t w_t z_t z_t^dagger with real weights w_t, as two rank-k updates (zherk, lower triangle):
    // the columns sqrt|w_t| z_t with w_t < 0 are stored from the front of Y, those with w_t > 0 from the back
    const arma::uword maxCols = 2*nTransV*nTransC;
    #pragma omp parallel
    {
        arma::cx_mat Y(nSites, std::max<arma::uword>(maxCols, 1));
        arma::cx_vec za(nSites), zb(nSites);
        arma::cx_mat& M = M_local[omp_get_thread_num()];

        #pragma omp for schedule(dynamic)
        for (int ik = 0; ik < static_cast<int>(nk); ++ik) {
            const arma::cx_mat& Uk = eigveckStack_.slice(ik);
            const arma::cx_mat& Ukq = eigveckqStack_.slice(ik);
            const arma::vec& Ek = eigvalkStack_.col(ik);
            const arma::vec& Ekq = eigvalkqStack_.col(ik);
            arma::uword nneg = 0, npos = 0;
            for (int jc = 0; jc < nTransC; ++jc) {
                for (int jv = 0; jv < nTransV; ++jv) {
                    const int iv = nvbands - 1 - jv, ic = nvbands + jc;
                    if (inWindow(iv, ic)) continue;
                    // c at k with v at k+q, then v at k with c at k+q
                    za.zeros();
                    zb.zeros();
                    for (arma::uword alpha = 0; alpha < dim; ++alpha) {
                        za(orbitalSite(alpha)) += std::conj(Uk(alpha, ic))*Ukq(alpha, iv);
                        zb(orbitalSite(alpha)) += std::conj(Uk(alpha, iv))*Ukq(alpha, ic);
                    }
                    double wa = 1.0/(Ekq(iv) - Ek(ic));
                    double wb = 1.0/(Ek(iv) - Ekq(ic));
                    if (wa < 0) {
                        Y.col(nneg) = std::sqrt(-wa)*za;
                        nneg++;
                    }
                    else {
                        Y.col(maxCols - 1 - npos) = std::sqrt(wa)*za;
                        npos++;
                    }
                    if (wb < 0) {
                        Y.col(nneg) = std::sqrt(-wb)*zb;
                        nneg++;
                    }
                    else {
                        Y.col(maxCols - 1 - npos) = std::sqrt(wb)*zb;
                        npos++;
                    }
                }
            }
            char uplo = 'L', trans = 'N';
            arma::blas_int n = nSites, lda = nSites;
            double beta = 1.0;
            if (nneg > 0) {
                arma::blas_int kk = nneg;
                double alpha = -1.0;
                zherk_(&uplo, &trans, &n, &kk, &alpha, Y.memptr(), &lda, &beta, M.memptr(), &n, 1, 1);
            }
            if (npos > 0) {
                arma::blas_int kk = npos;
                double alpha = 1.0;
                zherk_(&uplo, &trans, &n, &kk, &alpha, Y.colptr(maxCols - npos), &lda, &beta, M.memptr(), &n, 1, 1);
            }
        }
    }

    arma::cx_mat M(nSites, nSites, arma::fill::zeros);
    for (const arma::cx_mat& M_private : M_local) M += M_private;
    // Upper triangle from the lower one, filled by zherk
    for (arma::uword col = 0; col < nSites; col++) {
        for (arma::uword row = 0; row < col; row++) {
            M(row, col) = std::conj(M(col, row));
        }
    }
    arma::cx_mat P = S * M * S.t();
    P *= static_cast<double>(this->g_s) / static_cast<double>(nk);

    return P;
}

std::complex<double> ExcitonTB::atomicRPAInteractionTerm(const arma::cx_vec& coefsK,
                                                            const arma::cx_vec& coefsK2,
                                                            const arma::cx_vec& coefsKQ,
                                                            const arma::cx_vec& coefsK2Q,
                                                            const arma::rowvec& k,
                                                            const arma::rowvec& k2,
                                                            const arma::rowvec& kQ,
                                                            const arma::rowvec& k2Q,
                                                            int nGs,
                                                            arma::cx_mat* siteResolved,
                                                            arma::cx_mat* bareResolved,
                                                            std::complex<double>* bareTerm) {
    if (nGs > static_cast<int>(this->trunreciprocalLattice_.n_rows)) {
        throw std::runtime_error("q2d_atomic BSE: requested nGs exceeds available reciprocal vectors.");
    }

    if (!this->screeningCache_.atomicReady) {
        throw std::runtime_error("q2d_atomic BSE internal state error: W stack was not prepared before the parallel BSE loop.");
    }
    arma::mat reciprocalVectors = this->trunreciprocalLattice_;
    arma::rowvec null_vector(3, arma::fill::zeros);

    arma::rowvec k_dif = k - k2;
    int k_eff_index = system_->findEquivalentPointBZ(k_dif, ncell);
    if (k_eff_index < 0 || static_cast<size_t>(k_eff_index) >= screeningCache_.atomicW.size() ||
        static_cast<arma::uword>(k_eff_index) >= system_->meshBZ.n_rows) {
        throw std::runtime_error("q2d_atomic BSE: invalid screening q index.");
    }
    arma::rowvec k_eff = system_->meshBZ.row(k_eff_index);
    arma::rowvec g = k_dif - k_eff;

    if (this->Gc_exciton_ < 1E-6) {
        g = null_vector;
    }

    const int Nz = atomicChannelZ_.n_elem;
    const int nGs_exciton = nGs;
    const int nGs_screening = this->trunreciprocalLattice_.n_rows;
    const int Ntot = nGs_screening * Nz;
    const arma::cx_mat& W = screeningCache_.atomicW[k_eff_index];
    if (W.n_rows != static_cast<arma::uword>(Ntot) || W.n_cols != static_cast<arma::uword>(Ntot)) {
        throw std::runtime_error("q2d_atomic BSE: W dimension does not match nGs_screening*Nz.");
    }

    arma::cx_vec rho_c(Ntot, arma::fill::zeros);
    arma::cx_vec rho_v(Ntot, arma::fill::zeros);

    for (int ig = 0; ig < nGs_exciton; ++ig) {
        arma::rowvec G = reciprocalVectors.row(ig) - g;

        arma::cx_vec Dz_c = blochAtomicDensityFactor(coefsK2Q, k2Q,
                                                        coefsKQ, kQ,
                                                        kQ, k2Q,
                                                        G, false);
        arma::cx_vec Dz_v = blochAtomicDensityFactor(coefsK2, k2,
                                                        coefsK, k,
                                                        k, k2,
                                                        G, false);

        for (int iz = 0; iz < Nz; ++iz) {
            rho_c((ig * Nz + iz)) = Dz_c(iz);
            rho_v((ig * Nz + iz)) = Dz_v(iz);
        }
    }

    // rho_c^dagger M rho_v plus the scalar q=0 head, which enters only through the G=0 block.
    const bool atGamma = arma::norm(k_eff) < 1E-7;
    auto contract = [&](const arma::cx_mat& M, double head) {
        std::complex<double> value = arma::cdot(rho_c, M * rho_v);
        if (atGamma) {
            std::complex<double> rc = 0.0, rv = 0.0;
            for (int iz = 0; iz < Nz; ++iz) { rc += rho_c(iz); rv += rho_v(iz); }
            value += std::conj(rc) * head * rv;
        }
        return value;
    };
    // The same sum regrouped so that each ordered z-plane pair (a,b) keeps its own entry while
    // the full G,G' local-field sum stays inside it. The head decomposes pair by pair.
    auto resolve = [&](const arma::cx_mat& M, double head, arma::cx_mat& out) {
        out.zeros(Nz, Nz);
        for (int a = 0; a < Nz; ++a) {
            for (int ig = 0; ig < nGs_screening; ++ig) {
                const std::complex<double> ca = std::conj(rho_c(ig * Nz + a));
                if (ca == 0.0) continue;
                for (int b = 0; b < Nz; ++b) {
                    std::complex<double> acc = 0.0;
                    for (int jg = 0; jg < nGs_screening; ++jg) {
                        acc += M(ig * Nz + a, jg * Nz + b) * rho_v(jg * Nz + b);
                    }
                    out(a, b) += ca * acc;
                }
            }
        }
        if (atGamma) {
            for (int a = 0; a < Nz; ++a) {
                for (int b = 0; b < Nz; ++b) {
                    out(a, b) += std::conj(rho_c(a)) * head * rho_v(b);
                }
            }
        }
        out /= static_cast<std::complex<double>>(totalCells);
    };

    const std::complex<double> term = contract(W, this->W00_at_0_);
    if (!std::isfinite(std::real(term)) || !std::isfinite(std::imag(term))) {
        throw std::runtime_error("q2d_atomic BSE: non-finite screened interaction term.");
    }

    // Optional diagnostics: the same contraction resolved by plane pair, and with the bare
    // kernel V and head V00 in place of W and W00. None of them changes the returned term.
    if (siteResolved != nullptr) {
        resolve(W, this->W00_at_0_, *siteResolved);
        if (!siteResolved->is_finite())
            throw std::runtime_error("q2d_atomic BSE: non-finite z-plane-resolved interaction term.");
    }
    if (bareTerm != nullptr || bareResolved != nullptr) {
        if (screeningCache_.atomicV.size() != screeningCache_.atomicW.size())
            throw std::runtime_error("q2d_atomic BSE: bare kernel stack is missing; request the "
                                     "z-plane decomposition before building the screened interaction.");
        const arma::cx_mat& V = screeningCache_.atomicV[k_eff_index];
        if (V.n_rows != static_cast<arma::uword>(Ntot) || V.n_cols != static_cast<arma::uword>(Ntot))
            throw std::runtime_error("q2d_atomic BSE: V dimension does not match nGs_screening*Nz.");
        if (bareTerm != nullptr) {
            const std::complex<double> bare = contract(V, this->V00_at_0_);
            if (!std::isfinite(std::real(bare)) || !std::isfinite(std::imag(bare)))
                throw std::runtime_error("q2d_atomic BSE: non-finite bare interaction term.");
            *bareTerm = bare / static_cast<std::complex<double>>(totalCells);
        }
        if (bareResolved != nullptr) {
            resolve(V, this->V00_at_0_, *bareResolved);
            if (!bareResolved->is_finite())
                throw std::runtime_error("q2d_atomic BSE: non-finite bare z-plane-resolved term.");
        }
    }

    return term / static_cast<std::complex<double>>(totalCells);
};

/**
 * Finite part of the bare plane-resolved kernel at q + G = 0, C = e^2/(2 eps0 A_uc).
 * @details v_ab(q) = C exp(-|q| |z_a - z_b|)/|q| = C/|q| - C |z_a - z_b| + O(q). The divergent C/|q|, and any
 * constant added to the Green's function, multiply two neutral transition densities and drop out,
 * leaving -C |z_a - z_b|: the electrostatic energy of the z-resolved densities. With Gaussian channel
 * profiles |z_a - z_b| becomes the mean distance of the two profiles.
 * @return Plane (channel) matrix, eV.
 */
arma::mat ExcitonTB::atomicExchangeHead() const {
    const double C = ec*1E10/(2*eps0*system->unitCellArea);  // as in coulomb_2D_FT, eV Angstrom
    const arma::vec& z = atomicChannelZ_;
    const arma::vec& s = atomicChannelSigmaZ_;
    arma::mat head(z.n_elem, z.n_elem);
    for (arma::uword a = 0; a < z.n_elem; ++a)
        for (arma::uword b = 0; b < z.n_elem; ++b)
            head(a, b) = formFactor_ ? -C*gaussianMeanDistance(z(a) - z(b), std::sqrt(s(a)*s(a) + s(b)*s(b)))
                                     : -C*std::abs(z(a) - z(b));
    return head;
}

/**
 * Exchange term of the q2d_atomic BSE, with the bare interaction between atomic planes.
 * @details X = (1/N_k) sum_G sum_ab conj(rho_c^a) v_ab(Q + G) rho_v^b, with the plane-resolved transition
 * densities of the direct term and v_ab(q) = C exp(-|q| |z_a - z_b|)/|q| over the images Q + G of the
 * exciton cutoff, and atomicExchangeHead at Q + G = 0.
 * Arguments in the order reciprocalInteractionTerm takes them for the exchange term.
 * @return Exchange term, eV.
 */
std::complex<double> ExcitonTB::atomicExchangeTerm(const arma::cx_vec& coefsK,
                                                   const arma::cx_vec& coefsK2,
                                                   const arma::cx_vec& coefsKQ,
                                                   const arma::cx_vec& coefsK2Q,
                                                   const arma::rowvec& k,
                                                   const arma::rowvec& k2,
                                                   const arma::rowvec& kQ,
                                                   const arma::rowvec& k2Q) const {
    const double C = ec*1E10/(2*eps0*system->unitCellArea);
    const arma::vec& z = atomicChannelZ_;
    const arma::vec& s = atomicChannelSigmaZ_;
    const arma::mat head = atomicExchangeHead();

    double weight;
    std::complex<double> term = 0.0;
    for (arma::uword ig : transferImages(k - k2, weight)) {
        const arma::rowvec G = imageGVectors_.row(ig);
        const arma::cx_vec rho_c = blochAtomicDensityFactor(coefsK2Q, k2Q, coefsKQ, kQ, kQ, k2Q, G, false);
        const arma::cx_vec rho_v = blochAtomicDensityFactor(coefsK2, k2, coefsK, k, k, k2, G, false);
        const double q = arma::norm(k - k2 + G);
        arma::mat v(z.n_elem, z.n_elem);
        if (q < 1E-7) v = head;
        else
            for (arma::uword a = 0; a < z.n_elem; ++a)
                for (arma::uword b = 0; b < z.n_elem; ++b)
                    v(a, b) = formFactor_ ? C*gaussianCoulombFactor(q, z(a) - z(b), std::sqrt(s(a)*s(a) + s(b)*s(b)))/q
                                          : C*std::exp(-q*std::abs(z(a) - z(b)))/q;
        term += weight*arma::cdot(rho_c, v*rho_v);
    }

    return term/static_cast<double>(totalCells);
}

/**
 * BSE coefficients of one band at one k point, as BShamiltonian takes them: in the atomic gauge
 * with the phase of k, also for the k + Q stack.
 */
arma::cx_vec ExcitonTB::bseCoefficients(const arma::cx_cube& stack, arma::uword kIndex, int column) const {
    if (gauge == "atomic")
        return system_->latticeToAtomicGauge(stack.slice(kIndex).col(column), system->kpoints.row(kIndex));
    return stack.slice(kIndex).col(column);
}

/**
 * Direct term of the q2d_atomic BSE, atomicRPAInteractionTerm for every element i <= j of a basis.
 * @details For a pair of k points the densities depend only on the band pairs (c, c') and (v, v'), so
 * each is built once and all elements of the pair come from one product Rc^dagger W Rv. Equal to the
 * element-by-element term up to round-off.
 * @param basis BSE basis rows {v, c, k}.
 * @param K Receives D(i, j) for i <= j; other entries are left as they are.
 */
void ExcitonTB::atomicDirectKernel(const arma::imat& basis, arma::cx_mat& K) {
    const arma::uword Nz = atomicChannelZ_.n_elem;
    const arma::uword nGs = static_cast<arma::uword>(nReciprocalVectors);
    const arma::uword Ntot = trunreciprocalLattice_.n_rows*Nz;
    if (nGs > trunreciprocalLattice_.n_rows)
        throw std::runtime_error("q2d_atomic BSE: requested nGs exceeds available reciprocal vectors.");
    if (!screeningCache_.atomicReady)
        throw std::runtime_error("q2d_atomic BSE internal state error: W stack was not prepared before the BSE.");

    const arma::uword N = basis.n_rows;
    std::vector<int> vcol(N), ccol(N);
    std::vector<std::vector<arma::uword>> rowsOfK(system->nk);
    for (arma::uword i = 0; i < N; ++i) {
        vcol[i] = bandToIndex.at(basis(i, 0));
        ccol[i] = bandToIndex.at(basis(i, 1));
        rowsOfK[basis(i, 2)].push_back(i);
    }
    // Only the k pairs holding some i <= j: with createBasis (sorted by k) those with k <= k'.
    std::vector<std::pair<arma::uword, arma::uword>> pairs;
    for (arma::uword ka = 0; ka < rowsOfK.size(); ++ka)
        for (arma::uword kb = 0; kb < rowsOfK.size(); ++kb)
            if (!rowsOfK[ka].empty() && !rowsOfK[kb].empty() && rowsOfK[ka].front() <= rowsOfK[kb].back())
                pairs.emplace_back(ka, kb);

    auto bandsOf = [](const std::vector<arma::uword>& rows, const std::vector<int>& col) {
        std::vector<int> bands;
        for (arma::uword i : rows) bands.push_back(col[i]);
        std::sort(bands.begin(), bands.end());
        bands.erase(std::unique(bands.begin(), bands.end()), bands.end());
        return bands;
    };
    auto position = [](const std::vector<int>& bands, int band) {
        return static_cast<arma::uword>(std::lower_bound(bands.begin(), bands.end(), band) - bands.begin());
    };

    // Position of the atom of each orbital, and the row of the density it contributes to (as in
    // blochAtomicDensityFactor)
    const arma::uword dim = system->basisdim;
    arma::mat orbitalPosition(dim, 3);
    arma::uvec orbitalRow(dim);
    int orb = 0;
    for (int a = 0; a < system->natoms; a++) {
        for (arma::uword o = 0; o < system->orbitals(system->motif(a, 3)); o++) {
            orbitalPosition.row(orb) = system->motif.row(a).subvec(0, 2);
            orbitalRow(orb) = formFactor_ ? orbitalChannel_(orb) : orbitalPlane_(orb);
            orb++;
        }
    }

    // k pairs grouped by their screening point q = k - k': the pairs of one group share W(q), which then
    // multiplies the densities of up to chunkPairs pairs in a single product
    std::vector<int> qOfPair(pairs.size());
    for (arma::uword p = 0; p < pairs.size(); p++) {
        qOfPair[p] = system_->findEquivalentPointBZ(system->kpoints.row(pairs[p].first) - system->kpoints.row(pairs[p].second), ncell);
    }
    std::vector<arma::uword> order(pairs.size());
    for (arma::uword p = 0; p < order.size(); p++) {
        order[p] = p;
    }
    std::stable_sort(order.begin(), order.end(), [&](arma::uword x, arma::uword y) { return qOfPair[x] < qOfPair[y]; });
    const arma::uword chunkPairs = 32;
    // Chunks of the sorted list, [begin, end)
    std::vector<std::pair<arma::uword, arma::uword>> chunks;
    arma::uword s0 = 0;
    while (s0 < order.size()) {
        arma::uword e0 = s0;
        while (e0 < order.size() && e0 - s0 < chunkPairs && qOfPair[order[e0]] == qOfPair[order[s0]]) {
            e0++;
        }
        chunks.push_back(std::make_pair(s0, e0));
        s0 = e0;
    }

    // An exception thrown inside the parallel loop is rethrown after it
    std::exception_ptr failure = nullptr;
    #pragma omp parallel for schedule(dynamic)
    for (arma::uword ic = 0; ic < chunks.size(); ic++) {
      try {
        const arma::uword np = chunks[ic].second - chunks[ic].first;
        const int k_eff_index = qOfPair[order[chunks[ic].first]];
        if (k_eff_index < 0 || static_cast<size_t>(k_eff_index) >= screeningCache_.atomicW.size() ||
            static_cast<arma::uword>(k_eff_index) >= system_->meshBZ.n_rows)
            throw std::runtime_error("q2d_atomic BSE: invalid screening q index.");
        const arma::rowvec k_eff = system_->meshBZ.row(k_eff_index);
        const arma::cx_mat& W = screeningCache_.atomicW[k_eff_index];
        if (W.n_rows != Ntot || W.n_cols != Ntot)
            throw std::runtime_error("q2d_atomic BSE: W dimension does not match nGs_screening*Nz.");

        std::vector<arma::cx_mat> RcOf(np), RvOf(np);
        std::vector<std::vector<int>> cAOf(np), cBOf(np), vAOf(np), vBOf(np);
        std::vector<arma::uword> vOffset(np + 1, 0), cOffset(np + 1, 0);
        for (arma::uword t = 0; t < np; t++) {
            const arma::uword ka = pairs[order[chunks[ic].first + t]].first, kb = pairs[order[chunks[ic].first + t]].second;
            const std::vector<arma::uword>& A = rowsOfK[ka];
            const std::vector<arma::uword>& B = rowsOfK[kb];
            const arma::rowvec k = system->kpoints.row(ka), k2 = system->kpoints.row(kb);
            const arma::rowvec k_dif = k - k2;
            const arma::rowvec g = Gc_exciton_ < 1E-6 ? arma::rowvec(3, arma::fill::zeros) : arma::rowvec(k_dif - k_eff);

            cAOf[t] = bandsOf(A, ccol);
            cBOf[t] = bandsOf(B, ccol);
            vAOf[t] = bandsOf(A, vcol);
            vBOf[t] = bandsOf(B, vcol);
            // Densities of blochAtomicDensityFactor for all band pairs at once, R = Agg P, with
            // P(alpha, (a, b)) = conj(c_b(k', alpha)) c_a(k, alpha) and Agg the phase exp(-i K.t_alpha) (times the form
            // factor) of each orbital at K = k - k' + G - g. K is the same for the conduction and valence densities.
            arma::cx_mat Agg(Ntot, dim, arma::fill::zeros);
            for (arma::uword ig = 0; ig < nGs; ig++) {
                const arma::rowvec K = k - k2 + trunreciprocalLattice_.row(ig) - g;
                const double K2 = arma::dot(K, K);
                for (arma::uword alpha = 0; alpha < dim; alpha++) {
                    std::complex<double> value = std::exp(std::complex<double>(0, -arma::dot(K, orbitalPosition.row(alpha))));
                    if (formFactor_) {
                        value *= std::exp(-0.5*K2*orbitalSigmaPar2_(alpha));
                    }
                    Agg(ig*Nz + orbitalRow(alpha), alpha) += value;
                }
            }
            // Columns (a, b) -> a*|B bands| + b, with the density of atomicRPAInteractionTerm.
            auto densities = [&](const arma::cx_cube& stack, const std::vector<int>& bandsA, const std::vector<int>& bandsB) {
                arma::cx_mat P(dim, bandsA.size()*bandsB.size());
                for (arma::uword b = 0; b < bandsB.size(); b++) {
                    const arma::cx_vec coefsB = arma::conj(bseCoefficients(stack, kb, bandsB[b]));
                    for (arma::uword a = 0; a < bandsA.size(); a++) {
                        P.col(a*bandsB.size() + b) = coefsB % bseCoefficients(stack, ka, bandsA[a]);
                    }
                }
                return arma::cx_mat(Agg*P);
            };
            RcOf[t] = densities(eigvecKQStack, cAOf[t], cBOf[t]);
            RvOf[t] = densities(eigvecKStack, vAOf[t], vBOf[t]);
            vOffset[t + 1] = vOffset[t] + RvOf[t].n_cols;
            cOffset[t + 1] = cOffset[t] + RcOf[t].n_cols;
        }
        // W times the densities of all the pairs of the chunk in one product, on the side with fewer columns:
        // W Rv, or W^dagger Rc
        const bool rightSide = vOffset[np] <= cOffset[np];
        const std::vector<arma::cx_mat>& sideOf = rightSide ? RvOf : RcOf;
        const std::vector<arma::uword>& offset = rightSide ? vOffset : cOffset;
        arma::cx_mat R(Ntot, offset[np]);
        for (arma::uword t = 0; t < np; t++) {
            R.cols(offset[t], offset[t + 1] - 1) = sideOf[t];
        }
        const arma::cx_mat WR = rightSide ? arma::cx_mat(W*R) : arma::cx_mat(W.t()*R);

        for (arma::uword t = 0; t < np; t++) {
            const arma::uword ka = pairs[order[chunks[ic].first + t]].first, kb = pairs[order[chunks[ic].first + t]].second;
            const std::vector<arma::uword>& A = rowsOfK[ka];
            const std::vector<arma::uword>& B = rowsOfK[kb];
            const arma::cx_mat& Rc = RcOf[t];
            const arma::cx_mat& Rv = RvOf[t];
            // Rc^dagger W Rv; the q = 0 head enters only through the G = 0 block
            arma::cx_mat D = rightSide ? arma::cx_mat(Rc.t()*WR.cols(vOffset[t], vOffset[t + 1] - 1))
                                       : arma::cx_mat(WR.cols(cOffset[t], cOffset[t + 1] - 1).t()*Rv);
            if (arma::norm(k_eff) < 1E-7)
                D += W00_at_0_*(arma::sum(Rc.head_rows(Nz), 0).t()*arma::sum(Rv.head_rows(Nz), 0));
            D /= static_cast<double>(totalCells);
            if (!D.is_finite())
                throw std::runtime_error("q2d_atomic BSE: non-finite screened interaction term.");
            const std::vector<int>& cA = cAOf[t]; const std::vector<int>& cB = cBOf[t];
            const std::vector<int>& vA = vAOf[t]; const std::vector<int>& vB = vBOf[t];
            for (arma::uword i : A) {
                for (arma::uword j : B) {
                    if (i <= j) {
                        K(i, j) = D(position(cA, ccol[i])*cB.size() + position(cB, ccol[j]),
                                    position(vA, vcol[i])*vB.size() + position(vB, vcol[j]));
                    }
                }
            }
        }
      }
      catch (...) {
        #pragma omp critical(xatu_atomic_failure)
        {
            if (!failure) {
                failure = std::current_exception();
            }
        }
      }
    }
    if (failure) {
        std::rethrow_exception(failure);
    }
}

/**
 * Exchange term of the q2d_atomic BSE screened by the transitions outside the BSE window (crpa),
 * subtracted from K for the whole basis.
 * @details X_ij = (1/N_k) sum_GG' sum_ab conj(rho_i^a(Q + G)) W^out_ab(G, G') rho_j^b(Q + G'), with
 * W^out = (1 - v P_out)^{-1} v at the exciton Q from computeAtomicAtQ(Q, true) and rho_i the transition
 * density of basis row i. The element depends on i and j only through rho_i and rho_j, so X = R^dagger W R.
 * With point orbitals the densities never decay with G, so the G != 0 terms grow with the cutoff
 * without limit and only the long-range block Q + G = Q enters. With the orbital form factor the
 * densities decay and every G of the exciton cutoff enters, as in the direct term.
 * @param basis BSE basis rows {v, c, k}.
 * @param K Every entry (i, j) is decreased by X_ij.
 */
void ExcitonTB::subtractAtomicScreenedExchange(const arma::imat& basis, arma::cx_mat& K) const {
    const arma::cx_mat& W = screeningCache_.atomicExchangeW;
    const arma::uword Nz = atomicChannelZ_.n_elem;
    if (W.n_rows != trunreciprocalLattice_.n_rows*Nz)
        throw std::runtime_error("q2d_atomic crpa exchange: W^out was not prepared before the BSE.");
    // G = 0 is the first row of the truncated lattice.
    const arma::uword nGs = formFactor_ ? static_cast<arma::uword>(nReciprocalVectors) : 1;

    arma::cx_mat R(W.n_rows, basis.n_rows, arma::fill::zeros);
    #pragma omp parallel for
    for (arma::uword i = 0; i < basis.n_rows; ++i) {
        const arma::uword kIndex = basis(i, 2);
        const arma::rowvec k = system->kpoints.row(kIndex), kQ = k + Q;
        const arma::cx_vec coefsV = bseCoefficients(eigvecKStack, kIndex, bandToIndex.at(basis(i, 0)));
        const arma::cx_vec coefsC = bseCoefficients(eigvecKQStack, kIndex, bandToIndex.at(basis(i, 1)));
        for (arma::uword ig = 0; ig < nGs; ++ig)
            R.col(i).subvec(ig*Nz, ig*Nz + Nz - 1) =
                blochAtomicDensityFactor(coefsV, k, coefsC, kQ, kQ, k, trunreciprocalLattice_.row(ig), false);
    }
    const arma::cx_mat WR = W*R/static_cast<double>(totalCells);
    // In column blocks, so that no second basis-sized matrix is held.
    const arma::uword block = 1024;
    for (arma::uword j0 = 0; j0 < K.n_cols; j0 += block) {
        const arma::uword j1 = std::min(K.n_cols, j0 + block) - 1;
        K.cols(j0, j1) -= R.t()*WR.cols(j0, j1);
    }
}

/**
 * Request the optional z-plane-pair decomposition of the BSE direct term.
 * @details Purely additive diagnostic: it changes no screening, Hamiltonian or eigenpair.
 * @param nLowestStates Decompose the lowest N exciton states. Zero selects none.
 * @param stateList Additional explicit exciton indices, 1-based as printed by xatu.
 */
void ExcitonTB::setAtomicZDecomposition(const arma::ivec& states) {
    arma::uvec selected(states.n_elem);
    for (arma::uword i = 0; i < states.n_elem; ++i) {
        if (states(i) < 1) throw std::invalid_argument("z-decomposition state indices are 1-based.");
        selected(i) = static_cast<arma::uword>(states(i) - 1);
    }
    // Deduplicated and sorted here so the request is normalized once, not per call.
    zDecompositionStates_ = selected.is_empty() ? selected : arma::unique(selected);
    zDecomposition_ = AtomicZDecomposition();
}

/**
 * Evaluate E_ab^(lambda) = <A^lambda|K^d_ab|A^lambda> for the requested exciton states.
 * @details K^d is the direct-interaction part of the BSE Hamiltonian exactly as assembled by
 * BShamiltonian: the same pair loop, coefficients, gauge, q folding, G ordering, site ordering,
 * screened interaction stack, q=0 head and 1/totalCells normalization, and the same Hermitization
 * (K^d_{ij} = -D_{ij} above the diagonal, its conjugate below, -Re(D_{ii}) on it). Splitting the
 * z-plane pair sum inside D therefore reproduces the production kernel term by term. The sign
 * convention is that of HBS, so a bound exciton has a negative E_direct.
 * Basis rows come from assembledBasis(), the rows BShamiltonian actually used, not from the
 * default basisStates: BShamiltonian(subset) accepts a reordering or subset of the same
 * dimension, and indexing a row-dependent quantity by the wrong map silently produces a wrong
 * E_direct whose sum_ab E_ab reconstruction residual is still zero. Dimension agreement alone
 * does not detect that, so it is never used as the check.
 * Two guards run per state. The eigenpairs must actually solve the current HBS, which catches
 * eigenvectors left over from an earlier assembly. Without exchange the BSE kernel is the direct
 * term alone, so <A|K^d|A> = <A|HBS|A> - <A|H0|A> holds identically for any vector A; that is
 * verified and is what fails loudly on a basis mismatch. With exchange the kernel is D - X and
 * the identity is unavailable, so only the eigenpair guard applies there.
 * This routine only reads state; it never touches the screening, the Hamiltonian or the eigenpairs.
 * @param eigval Exciton eigenvalues of the current HBS.
 * @param eigvec Exciton eigenvectors of the current HBS, one column per state, ordered by the
 * rows of assembledBasis().
 */
void ExcitonTB::computeAtomicZDecomposition(const arma::vec& eigval, const arma::cx_mat& eigvec) {
    if (!atomicZDecompositionRequested())
        throw std::runtime_error("z-plane decomposition was not requested.");
    if (screeningMode_ != "q2d_atomic" || potential_ != "rpa" || mode_ != "reciprocalspace")
        throw std::invalid_argument("z-plane decomposition requires q2d_atomic with potential = rpa in reciprocalspace.");
    if (formFactor_)
        throw std::invalid_argument("z-plane decomposition is not available with formfactor.file.");
    ensureAtomicPlanes();
    if (!screeningCache_.atomicReady)
        throw std::runtime_error("z-plane decomposition needs the atomic W stack; run BShamiltonian first.");
    if (assembledBasis_.is_empty() || HBS_.is_empty())
        throw std::runtime_error("z-plane decomposition needs an assembled BSE; run BShamiltonian first.");
    const arma::imat& basis = assembledBasis_;
    const arma::uword basisDimBSE = basis.n_rows;
    if (HBS_.n_rows != basisDimBSE)
        throw std::runtime_error("z-plane decomposition: HBS does not match the assembled basis.");
    if (eigvec.n_rows != basisDimBSE || eigvec.n_cols == 0 || eigval.n_elem < eigvec.n_cols)
        throw std::invalid_argument("z-plane decomposition: eigenvectors do not match the assembled BSE basis.");

    // Explicit 1-based indices from the input, already normalized by the setter.
    const arma::uvec states = zDecompositionStates_;
    if (states.is_empty()) throw std::invalid_argument("z-plane decomposition: no states selected.");
    if (states.max() >= eigvec.n_cols)
        throw std::invalid_argument("z-plane decomposition: requested exciton index "
                                    + std::to_string(states.max() + 1) + " but only "
                                    + std::to_string(eigvec.n_cols) + " states are available.");

    const arma::uword Nz = atomicPlaneZ_.n_elem;
    const arma::uword nStates = states.n_elem;
    const int maxThreads = omp_get_max_threads();
    // Per-thread partial sums, merged after the loop. The bare-kernel members are accumulated
    // through the identical weights and Hermitization as the screened ones.
    struct Partial {
        arma::cx_cube site, bareSite;
        arma::cx_vec scalar, bareScalar;
    };
    const arma::cx_cube zeroSite(Nz, Nz, nStates, arma::fill::zeros);
    const arma::cx_vec zeroScalar(nStates, arma::fill::zeros);
    std::vector<Partial> partials(maxThreads, Partial{zeroSite, zeroSite, zeroScalar, zeroScalar});

    // Same triangular enumeration of BSE basis pairs as BShamiltonian.
    const uint64_t loopLength = basisDimBSE * (basisDimBSE + 1) / 2;
    std::cout << "z-plane decomposition of the BSE direct term for " << nStates
              << " exciton state(s) over " << Nz << " atomic z-planes... " << std::flush;

    #pragma omp parallel for
    for (uint64_t n = 0; n < loopLength; n++) {
        arma::cx_vec coefsK, coefsK2, coefsKQ, coefsK2Q;

        uint64_t ii = loopLength - 1 - n;
        uint64_t m  = floor((sqrt(8*ii + 1) - 1)/2);
        uint64_t i = basisDimBSE - 1 - m;
        uint64_t j = basisDimBSE - 1 - ii + m*(m+1)/2;

        uint32_t k_index = basis(i, 2);
        int v = bandToIndex[basis(i, 0)];
        int c = bandToIndex[basis(i, 1)];
        uint32_t kQ_index = k_index;

        uint32_t k2_index = basis(j, 2);
        int v2 = bandToIndex[basis(j, 0)];
        int c2 = bandToIndex[basis(j, 1)];
        uint32_t k2Q_index = k2_index;

        if(gauge == "atomic"){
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

        const arma::rowvec k = system->kpoints.row(k_index);
        const arma::rowvec k2 = system->kpoints.row(k2_index);
        arma::cx_mat Dab, Vab;
        std::complex<double> Dv = 0.0;
        const std::complex<double> D = atomicRPAInteractionTerm(coefsK, coefsK2, coefsKQ, coefsK2Q,
                                                               k, k2, k + Q, k2 + Q,
                                                               this->nReciprocalVectors, &Dab,
                                                               &Vab, &Dv);

        Partial& partial = partials[omp_get_thread_num()];
        for (arma::uword s = 0; s < nStates; ++s) {
            const std::complex<double> ai = eigvec(i, states(s));
            const std::complex<double> aj = eigvec(j, states(s));
            if (i == j) {
                // The diagonal of HBS carries -Re(D) after the Hermitizing HBS + HBS.t(). The
                // real part here is the value of that Hermitized element, not a truncation.
                const double weight = -std::norm(ai);
                partial.site.slice(s) += weight * arma::conv_to<arma::cx_mat>::from(arma::real(Dab));
                partial.scalar(s) += weight * std::real(D);
                partial.bareSite.slice(s) += weight * arma::conv_to<arma::cx_mat>::from(arma::real(Vab));
                partial.bareScalar(s) += weight * std::real(Dv);
            }
            else {
                // The pair (i,j) and (j,i) together give -2 Re(conj(A_i) D A_j); again the real
                // part is the summed pair of conjugate elements, not a discarded component.
                const std::complex<double> weight = std::conj(ai) * aj;
                partial.site.slice(s) -= 2.0 * arma::conv_to<arma::cx_mat>::from(arma::real(weight * Dab));
                partial.scalar(s) -= 2.0 * std::real(weight * D);
                partial.bareSite.slice(s) -= 2.0 * arma::conv_to<arma::cx_mat>::from(arma::real(weight * Vab));
                partial.bareScalar(s) -= 2.0 * std::real(weight * Dv);
            }
        }
    }

    AtomicZDecomposition out;
    out.states = states;
    out.planeZ = atomicPlaneZ_;
    out.energies.set_size(nStates);
    out.Eab.assign(nStates, arma::cx_mat(Nz, Nz, arma::fill::zeros));
    out.Eab_V.assign(nStates, arma::cx_mat(Nz, Nz, arma::fill::zeros));
    out.Edirect.zeros(nStates);
    out.Edirect_V.zeros(nStates);
    out.Esum.zeros(nStates);
    out.Esum_V.zeros(nStates);
    out.residual.set_size(nStates);
    out.relativeResidual.set_size(nStates);

    for (const Partial& partial : partials) {
        for (arma::uword s = 0; s < nStates; ++s) {
            out.Eab[s] += partial.site.slice(s);
            out.Eab_V[s] += partial.bareSite.slice(s);
        }
        out.Edirect += partial.scalar;
        out.Edirect_V += partial.bareScalar;
    }

    // Kinetic (H0) expectation value, from the same stacks (scissor included) and basis rows BShamiltonian used.
    arma::vec h0(basisDimBSE);
    for (arma::uword b = 0; b < basisDimBSE; ++b) {
        const uint32_t k_index = basis(b, 2);
        h0(b) = eigvalKQStack.col(k_index)(bandToIndex[basis(b, 1)])
              - eigvalKStack.col(k_index)(bandToIndex[basis(b, 0)]);
    }

    for (arma::uword s = 0; s < nStates; ++s) {
        const arma::cx_vec a = eigvec.col(states(s));
        const arma::cx_vec Ha = HBS_ * a;
        const double norm = std::real(arma::cdot(a, a));
        const double scale = std::max(1.0, std::abs(eigval(states(s))));
        if (!(norm > 0.5))
            throw std::runtime_error("z-plane decomposition: exciton eigenvector is not normalized.");
        // The eigenpairs must belong to the HBS currently assembled, not to an earlier one.
        if (arma::norm(Ha - eigval(states(s)) * a) > 1e-6 * scale)
            throw std::runtime_error("z-plane decomposition: eigenpairs do not solve the current BSE Hamiltonian; "
                                     "re-diagonalize after the last BShamiltonian call.");
        out.energies(s) = eigval(states(s));
        out.Esum(s) = arma::accu(out.Eab[s]);
        out.Esum_V(s) = arma::accu(out.Eab_V[s]);
        out.residual(s) = std::abs(out.Esum(s) - out.Edirect(s));
        out.relativeResidual(s) = out.residual(s) / std::max(std::abs(out.Edirect(s)), 1e-300);
        // The bare sum comes from the plane-resolved matrices and Edirect_V from an independent
        // scalar contraction, exactly as Esum and Edirect do, so agreeing is a real check.
        const double bareScale = std::max(std::abs(out.Edirect_V(s)), 1e-300);
        if (std::abs(out.Esum_V(s) - out.Edirect_V(s)) > 1e-9 * bareScale)
            throw std::runtime_error("z-plane decomposition: sum_ab E_ab[V] disagrees with the "
                                     "scalar bare contraction.");
        // Internal correctness assertion, not a reported quantity. Without exchange the BSE
        // kernel is the direct term alone, so <A|K^d|A> = <A|HBS|A> - <A|H0|A> holds identically
        // for any vector A, independently of eigenvector convergence. It is what fails when a
        // row-dependent quantity is indexed by a basis map other than the assembled one, which
        // the sum_ab Eab reconstruction cannot detect. With exchange the kernel is D - X, the
        // identity is unavailable, and only the eigenpair guard above applies.
        if (!this->exchange) {
            const double kinetic = arma::dot(h0, arma::square(arma::abs(a)));
            const double identity = std::abs(out.Edirect(s) - (std::real(arma::cdot(a, Ha)) - kinetic));
            if (identity > 1e-8 * scale)
                throw std::runtime_error("z-plane decomposition: <A|K^d|A> disagrees with <A|HBS|A> - <A|H0|A>; "
                                         "the direct term and the Hamiltonian disagree about the BSE basis.");
        }
    }
    zDecomposition_ = std::move(out);
    std::cout << "Done" << std::endl;
    for (arma::uword s = 0; s < nStates; ++s) {
        std::cout << "  state " << zDecomposition_.states(s) + 1
                  << ": E = " << zDecomposition_.energies(s)
                  << " eV, E_direct = " << std::real(zDecomposition_.Edirect(s))
                  << " eV, |sum_ab E_ab - E_direct| = " << zDecomposition_.residual(s)
                  << " eV (rel. " << zDecomposition_.relativeResidual(s) << ")"
                  << ", bare E_sum_V = " << std::real(zDecomposition_.Esum_V(s)) << " eV" << std::endl;
    }
}

/**
 * Write the z-plane-pair decomposition of the BSE direct term.
 * @details One compact block per exciton, with the site heights and the reconstruction residual,
 * for an external postprocessor to group into layers.
 */
void ExcitonTB::writeAtomicZDecomposition(const std::string& filename) const {
    const AtomicZDecomposition& d = zDecomposition_;
    if (d.states.is_empty()) throw std::runtime_error("No z-plane decomposition to write.");
    std::ofstream out(filename);
    if (!out) throw std::runtime_error("Cannot open z-plane decomposition output.");
    out << std::setprecision(17)
        << "# xatu_q2d_atomic_zdecomposition_v4\n"
        << "# E_ab(lambda) = <A^lambda|K^d_ab|A^lambda> in eV; sum_ab E_ab = E_direct\n"
        << "# K^d is the direct-interaction part of the XATU BSE Hamiltonian (K^d = -D, Hermitized\n"
        << "#   exactly as HBS), so a bound exciton has E_direct < 0\n"
        << "# K^d_ab keeps only the z-plane pair (a,b) of the interaction; the full G,G' sum stays inside\n"
        << "# a and b index the q2d_atomic screening's own z-planes, one per distinct atomic height,\n"
        << "#   in its order; this diagnostic introduces no grouping of its own\n"
        << "# E_ab is an ordered pair: rho_c is on the a side, rho_v on the b side. It is NOT symmetrized\n"
        << "# each row carries the same quantity twice: W is the screened atomic interaction\n"
        << "#   W_{G a,G' b}(q), V the bare atomic Coulomb kernel delta_{G,G'} v_G(q; z_a,z_b)\n"
        << "# both use the SAME exciton eigenvector, density factors, G sums, normalization,\n"
        << "#   Hermitization and q=0 prescription; only the interaction matrix differs, so\n"
        << "#   E_ab[W] - E_ab[V] isolates screening. V is NOT a second BSE solve\n"
        << "# E_sum_V is the bare operator's expectation value on the SCREENED exciton state.\n"
        << "#   It is not an exciton energy and not a binding energy\n"
        << "# the q=0 scalar head correction is included in both plane-pair sums, W with W00 and\n"
        << "#   V with the same average taken on the bare kernel\n"
        << "# z in Angstrom; state indices are 1-based, matching the printed exciton spectrum\n"
        << "# the 'states' count lets a reader detect a truncated or missing final block\n"
        << "# block: state <lambda> energy <eV> E_direct_W_re <> E_direct_W_im <>\n"
        << "#        E_sum_W_re <> E_sum_W_im <> E_sum_V_re <> E_sum_V_im <>\n"
        << "#        residual_abs <> residual_rel <>\n"
        << "# then Nplanes*Nplanes rows, one per ordered pair:\n"
        << "#        a b z_a z_b Re(E_ab_W) Im(E_ab_W) Re(E_ab_V) Im(E_ab_V)\n"
        << "# Delta E_ab = E_ab_W - E_ab_V is deliberately not stored; compute it downstream\n"
        << "planes " << d.planeZ.n_elem << "\n"
        << "states " << d.states.n_elem << "\n";
    for (arma::uword a = 0; a < d.planeZ.n_elem; ++a) out << "z " << a << " " << d.planeZ(a) << "\n";
    for (arma::uword s = 0; s < d.states.n_elem; ++s) {
        out << "state " << d.states(s) + 1
            << " energy " << d.energies(s)
            << " E_direct_W_re " << std::real(d.Edirect(s)) << " E_direct_W_im " << std::imag(d.Edirect(s))
            << " E_sum_W_re " << std::real(d.Esum(s)) << " E_sum_W_im " << std::imag(d.Esum(s))
            << " E_sum_V_re " << std::real(d.Esum_V(s)) << " E_sum_V_im " << std::imag(d.Esum_V(s))
            << " residual_abs " << d.residual(s) << " residual_rel " << d.relativeResidual(s) << "\n";
        for (arma::uword a = 0; a < d.planeZ.n_elem; ++a)
            for (arma::uword b = 0; b < d.planeZ.n_elem; ++b)
                out << a << " " << b << " " << d.planeZ(a) << " " << d.planeZ(b) << " "
                    << std::real(d.Eab[s](a, b)) << " " << std::imag(d.Eab[s](a, b)) << " "
                    << std::real(d.Eab_V[s](a, b)) << " " << std::imag(d.Eab_V[s](a, b)) << "\n";
    }
    if (!out) throw std::runtime_error("Failed writing z-plane decomposition output.");
}

}
