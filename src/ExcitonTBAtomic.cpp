#include "xatu/ExcitonTB.hpp"
#include "xatu/utils.hpp"
#include <fstream>
#include <iomanip>
#include <cmath>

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
    // Only exactly equal heights are merged; all complex in-plane phases survive.
    atomicPlaneZ_ = arma::unique(z);
    atomPlaneIndex_.set_size(z.n_elem);
    for (arma::uword a=0; a<z.n_elem; ++a) {
        const arma::uvec match = arma::find(atomicPlaneZ_ == z(a));
        atomPlaneIndex_(a) = match(0);
    }
    if (trunreciprocalLattice_.is_empty() || arma::norm(trunreciprocalLattice_.row(0))>1e-7)
        throw std::invalid_argument("Atomic screening requires G=0 first.");
}

arma::cx_mat ExcitonTB::atomicBareKernel(const arma::rowvec& q, const arma::vec& z, const arma::vec& zp) const {
    if (q.n_elem!=3 || !q.is_finite() || std::abs(q(2))>1e-12)
        throw std::invalid_argument("q2d_atomic requires finite in-plane q.");
    arma::vec k(trunreciprocalLattice_.n_rows), c(k.n_elem,arma::fill::zeros);
    for (arma::uword g=0; g<k.n_elem; ++g) {
        const arma::rowvec qg=q+trunreciprocalLattice_.row(g);
        if (std::abs(qg(2))>1e-12) throw std::invalid_argument("q2d_atomic requires in-plane G.");
        k(g)=arma::norm(qg);
        // Preserve the existing singular-block convention. The BSE adds its scalar head separately.
        if (k(g)>=1e-7) c(g)=coulomb_2D_FT(qg);
    }
    return atomicCoulombKernel(k,c,z,zp);
}

AtomicScreeningResult ExcitonTB::computeAtomicAtQ(const arma::rowvec& q) {
    ensureAtomicPlanes();
    if (eigvalKStack_.is_empty())
        throw std::runtime_error("Call initializeHamiltonian after configuring atomic screening.");
    const arma::cx_mat B=atomicBareKernel(q,atomicPlaneZ_,atomicPlaneZ_);
    const arma::uword nk=nk_aux_, dim=system_->basisdim;
    eigveckqStack_.set_size(dim,dim,nk);
    eigvalkqStack_.set_size(dim,nk);
    #pragma omp parallel for
    for (arma::uword ik=0; ik<nk; ++ik) {
        arma::vec ev;
        arma::cx_mat U;
        arma::rowvec kq=kpoints_aux_.row(ik)+q;
        system_->solveBands(kq,ev,U);
        U=fixGlobalPhase(U);
        eigvalkqStack_.col(ik)=ev;
        eigveckqStack_.slice(ik)=U;
    }
    return solveAtomicScreening(computeAtomicPolarizability(q),B);
}

void ExcitonTB::computeAtomicScreening(const arma::mat& qPoints) {
    ensureAtomicPlanes();
    if (qPoints.n_cols!=3 || qPoints.n_rows==0 || !qPoints.is_finite())
        throw std::invalid_argument("Atomic screening needs an Nq x 3 q table.");
    setq_points_list(qPoints);
    ensureChebyshevScreeningKStates();
    std::vector<AtomicScreeningResult> results;
    results.reserve(qPoints.n_rows);
    for (arma::uword i=0; i<qPoints.n_rows; ++i) {
        results.push_back(computeAtomicAtQ(qPoints.row(i)));
        std::cout << "q2d_atomic q " << i+1 << "/" << qPoints.n_rows
                  << ", solve residual " << results.back().residual << std::endl;
    }
    atomicResults_=std::move(results);
    Chimatrix_.reset(); epsilonmatrix_.reset(); Invepsilonmatrix_.reset();
    eigveckqStack_.reset(); eigvalkqStack_.reset();
}

arma::cx_mat ExcitonTB::sampleAtomicScreenedInteraction(arma::uword iq, const arma::vec& z, const arma::vec& zp) const {
    if (iq>=atomicResults_.size() || z.is_empty() || zp.is_empty())
        throw std::invalid_argument("Atomic W sampling: missing result or empty coordinates.");
    const arma::rowvec q=qpoints_list_.row(iq);
    const arma::cx_mat A=atomicBareKernel(q,z,atomicPlaneZ_);
    const arma::cx_mat right=atomicBareKernel(q,atomicPlaneZ_,zp);
    return atomicBareKernel(q,z,zp)+A*atomicResults_[iq].R*right;
}

void ExcitonTB::computeAveragedDielectricMatrix(std::string filename) {
    computeAveragedDielectricMatrix(readQPointsFile(filename));
}

void ExcitonTB::computeAveragedDielectricMatrix(const arma::mat& qs) {
    if (screeningMode_ != "q2d_averaged")
        throw std::invalid_argument("Averaged dielectric response requires q2d_averaged mode.");
    ensureAtomicPlanes();
    const double lo=cheb_zmin_set_ ? cheb_zmin_ : atomicPlaneZ_.min()-cheb_margin_;
    const double hi=cheb_zmax_set_ ? cheb_zmax_ : atomicPlaneZ_.max()+cheb_margin_;
    if (!(hi>lo) || !std::isfinite(lo+hi) || atomicPlaneZ_.min()<lo || atomicPlaneZ_.max()>hi)
        throw std::invalid_argument("q2d_averaged: averaging interval must contain all atomic planes.");
    // Keep the full (G,plane) response through inversion; only then reduce z.
    computeAtomicScreening(qs);
    const arma::uword ng=trunreciprocalLattice_.n_rows, n=atomicPlaneZ_.n_elem;
    arma::cx_cube inverse(ng,ng,qs.n_rows), effective(ng,ng,qs.n_rows);
    const arma::cx_mat identity=arma::eye<arma::cx_mat>(ng,ng);
    for (arma::uword iq=0;iq<qs.n_rows;++iq) {
        arma::vec k(ng),c(ng);
        const auto& a=atomicResults_[iq];
        for (arma::uword g=0;g<ng;++g) {
            k(g)=arma::norm(qs.row(iq)+trunreciprocalLattice_.row(g));
            c(g)=std::real(a.B(g*n,g*n));
        }
        inverse.slice(iq)=averageAtomicInverseDielectric(a,atomicPlaneZ_,k,c,lo,hi);
        // Preserve the existing paired matrix-output API. This inverse of the
        // reduced response is NOT an average of the microscopic epsilon.
        if (!arma::solve(effective.slice(iq),inverse.slice(iq),identity,arma::solve_opts::no_approx) ||
            !effective.slice(iq).is_finite() ||
            arma::norm(inverse.slice(iq)*effective.slice(iq)-identity,"fro")>1e-10*arma::norm(identity,"fro"))
            throw std::runtime_error("q2d_averaged: singular or inaccurate projected inverse response.");
    }
    Invepsilonmatrix_=std::move(inverse);
    epsilonmatrix_=std::move(effective);
    std::cout << "q2d_averaged: atomic inverse first, then uniform-z average on ["
              << lo << ", " << hi << "]; no Chebyshev interpolation.\n"
              << "epsilon_M = 1 / projected_inverse(0,0); epsilon output is inverse(projected_inverse)."
              << std::endl;
}

void ExcitonTB::buildAtomicWStack() {
    if (atomicWStackReady_) return;
    const arma::mat qs=system_->kpoints;
    setq_points_list(qs);
    std::vector<arma::cx_mat> stack(qs.n_rows);
    for (arma::uword iq=0; iq<qs.n_rows; ++iq) {
        stack[iq]=computeAtomicAtQ(qs.row(iq)).W;
        std::cout << "q2d_atomic BSE screening " << iq+1 << "/" << qs.n_rows << std::endl;
    }
    atomicWStack_=std::move(stack);
    atomicWStackReady_=true;
    Chimatrix_.reset(); epsilonmatrix_.reset(); Invepsilonmatrix_.reset();
    eigveckStack_.reset(); eigvalkStack_.reset();
    eigveckqStack_.reset(); eigvalkqStack_.reset();
}

void ExcitonTB::computeAtomicRegularization() {
    W00_at_0_=0;
    if (percentage_==0) return;
    if (!std::isfinite(percentage_) || percentage_<0)
        throw std::invalid_argument("Atomic q=0 regularization requires nonnegative percentage.");
    arma::mat ks=system_->kpoints;
    sortVectors(ks);
    if (ks.n_rows<2) throw std::invalid_argument("Atomic regularization needs at least two k points.");
    const arma::rowvec q0=percentage_*ks.row(1);
    const double k=arma::norm(q0);
    if (k<1e-7) throw std::invalid_argument("Atomic regularization q0 falls inside the omitted singular block.");
    const double lo=cheb_zmin_set_?cheb_zmin_:atomicPlaneZ_.min()-cheb_margin_;
    const double hi=cheb_zmax_set_?cheb_zmax_:atomicPlaneZ_.max()+cheb_margin_;
    const auto result=computeAtomicAtQ(q0);
    W00_at_0_=2*std::real(averageAtomicHead(result,atomicPlaneZ_,k,coulomb_2D_FT(q0),lo,hi));
    if (!std::isfinite(W00_at_0_)) throw std::runtime_error("Non-finite atomic q=0 regularization.");
    std::cout << "q2d_atomic scalar W00(q=0): " << W00_at_0_ << " eV; q0=" << k
              << "; averaging interval [" << lo << "," << hi << "]" << std::endl;
}

void ExcitonTB::writeAtomicScreening(const std::string& filename) const {
    if (atomicResults_.empty()) throw std::runtime_error("No atomic screening results to write.");
    std::ofstream out(filename);
    if (!out) throw std::runtime_error("Cannot open atomic screening output.");
    out << std::setprecision(17) << "# xatu_q2d_atomic_v1\n"
        << "# index = G*Nplanes+plane; coordinates Angstrom, q and G inverse Angstrom\n"
        << "# P electronic point-density susceptibility; B bare interaction; R=(I-PB)^-1 P; W=B+B R B\n"
        << "# epsilon_at=I-BP acts on potentials sampled at planes; NOT a collocation operator\n"
        << "# inverse_epsilon_at=I+B R; singular |q+G|<1e-7 Coulomb blocks omitted\n"
        << "# W in eV, P and R in inverse eV; q=0 scalar BSE correction is NOT included\n"
        << "planes " << atomicPlaneZ_.n_elem << "\n";
    for (double z:atomicPlaneZ_) out << z << "\n";
    out << "G " << trunreciprocalLattice_.n_rows << "\n";
    for (arma::uword g=0; g<trunreciprocalLattice_.n_rows; ++g)
        out << trunreciprocalLattice_(g,0) << " " << trunreciprocalLattice_(g,1) << " " << trunreciprocalLattice_(g,2) << "\n";
    for (arma::uword iq=0; iq<atomicResults_.size(); ++iq) {
        out << "q " << iq << " " << qpoints_list_(iq,0) << " " << qpoints_list_(iq,1) << " " << qpoints_list_(iq,2) << "\n";
        const auto& a=atomicResults_[iq];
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
    std::complex<double> imag(0, 1);
    arma::cx_vec c1 = coefs1;
    arma::cx_vec c2 = coefs2;

    if (applyGaugeConversion && this->gauge == "atomic") {
        c1 = this->system_->latticeToAtomicGauge(coefs1, k_coefs1);
        c2 = this->system_->latticeToAtomicGauge(coefs2, k_coefs2);
    }

    arma::cx_vec density(atomicPlaneZ_.n_elem, arma::fill::zeros);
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
        density(atomPlaneIndex_(a)) += orbital_sum * phase;

        index_min = index_max + 1;
    }

    return density;
}

arma::cx_mat ExcitonTB::computeAtomicPolarizability(const arma::rowvec& q) {
    const arma::mat& reciprocalVectors = trunreciprocalLattice_;
    const int nGs = reciprocalVectors.n_rows;
    const int Nz = atomicPlaneZ_.n_elem;
    const int Ntot = nGs * Nz;
    const uint nk = this->nk_aux;

    if (this->eigveckqStack_.is_empty() || this->eigvalkqStack_.is_empty()) {
        throw std::runtime_error("H(k+q) must be diagonalized before computing atomic polarizability.");
    }

    const int nvbands = system->fermiLevel + 1;
    const int nTransC = this->nconductionbands_;
    const int nTransV = this->nvalencebands_;
    const int nk_int = static_cast<int>(nk);
    const int nTasks = nTransC * nTransV * nk_int;
    const int max_threads = omp_get_max_threads();

    std::vector<arma::cx_mat> P_local;
    P_local.reserve(max_threads);
    for (int t = 0; t < max_threads; ++t) {
        P_local.emplace_back(Ntot, Ntot, arma::fill::zeros);
    }

    #pragma omp parallel
    {
        arma::cx_mat& Pi_private = P_local[omp_get_thread_num()];

        #pragma omp for schedule(dynamic)
        for (int task = 0; task < nTasks; ++task) {
            const int ik = task % nk_int;
            const int tmp = task / nk_int;
            const int iv = nvbands - 1 - (tmp % nTransV);
            const int ic = nvbands + (tmp / nTransV);
            const arma::rowvec k = this->kpoints_aux.row(ik);
            const arma::rowvec kq = k + q;
            arma::cx_vec D_cv(Ntot, arma::fill::zeros);
            arma::cx_vec D_vc(Ntot, arma::fill::zeros);

            for (int iG = 0; iG < nGs; ++iG) {
                const arma::rowvec G = reciprocalVectors.row(iG);
                const arma::cx_vec Dz_cv = blochAtomicDensityFactor(
                    eigveckStack_.slice(ik).col(ic), k,
                    eigveckqStack_.slice(ik).col(iv), kq,
                    kq, k, G);
                const arma::cx_vec Dz_vc = blochAtomicDensityFactor(
                    eigveckStack_.slice(ik).col(iv), k,
                    eigveckqStack_.slice(ik).col(ic), kq,
                    kq, k, G);

                for (int iz = 0; iz < Nz; ++iz) {
                    D_cv((iG * Nz + iz)) = Dz_cv(iz);
                    D_vc((iG * Nz + iz)) = Dz_vc(iz);
                }
            }

            const std::complex<double> denom_A = eigvalkqStack_.col(ik)(iv) - eigvalkStack_.col(ik)(ic);
            const std::complex<double> denom_B = eigvalkStack_.col(ik)(iv) - eigvalkqStack_.col(ik)(ic);
            Pi_private += (D_cv * D_cv.t()) / denom_A;
            Pi_private += (D_vc * D_vc.t()) / denom_B;
        }
    }

    arma::cx_mat P(Ntot, Ntot, arma::fill::zeros);
    for (const arma::cx_mat& Pi_private : P_local) {
        P += Pi_private;
    }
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
                                                            arma::cx_mat* siteResolved) {
    if (nGs > static_cast<int>(this->trunreciprocalLattice_.n_rows)) {
        throw std::runtime_error("q2d_atomic BSE: requested nGs exceeds available reciprocal vectors.");
    }

    if (!this->atomicWStackReady_) {
        throw std::runtime_error("q2d_atomic BSE internal state error: W stack was not prepared before the parallel BSE loop.");
    }
    arma::mat reciprocalVectors = this->trunreciprocalLattice_;
    arma::rowvec null_vector(3, arma::fill::zeros);

    arma::rowvec k_dif = k - k2;
    int k_eff_index = system_->findEquivalentPointBZ(k_dif, ncell);
    if (k_eff_index < 0 || static_cast<size_t>(k_eff_index) >= atomicWStack_.size() ||
        static_cast<arma::uword>(k_eff_index) >= system_->kpoints.n_rows) {
        throw std::runtime_error("q2d_atomic BSE: invalid screening q index.");
    }
    arma::rowvec k_eff = system_->kpoints.row(k_eff_index);
    arma::rowvec g = k_dif - k_eff;

    if (this->Gc_exciton_ < 1E-6) {
        g = null_vector;
    }

    const int Nz = atomicPlaneZ_.n_elem;
    const int nGs_exciton = nGs;
    const int nGs_screening = this->trunreciprocalLattice_.n_rows;
    const int Ntot = nGs_screening * Nz;
    const arma::cx_mat& W = atomicWStack_[k_eff_index];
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

    std::complex<double> term = arma::cdot(rho_c, W * rho_v);
    if (arma::norm(k_eff) < 1E-7) {
        std::complex<double> rho_c_head = 0.0;
        std::complex<double> rho_v_head = 0.0;
        for (int iz = 0; iz < Nz; ++iz) {
            rho_c_head += rho_c(iz);
            rho_v_head += rho_v(iz);
        }
        term += std::conj(rho_c_head) * this->W00_at_0_ * rho_v_head;
    }

    if (!std::isfinite(std::real(term)) || !std::isfinite(std::imag(term))) {
        throw std::runtime_error("q2d_atomic BSE: non-finite screened interaction term.");
    }

    // Optional diagnostic. Same rho_c, rho_v, W, G ordering, site ordering and q=0 head as
    // above; only the summation is regrouped so that each ordered z-site pair keeps its own
    // entry while the full G,G' local-field sum stays inside it.
    if (siteResolved != nullptr) {
        siteResolved->zeros(Nz, Nz);
        for (int a = 0; a < Nz; ++a) {
            for (int ig = 0; ig < nGs_screening; ++ig) {
                const std::complex<double> ca = std::conj(rho_c(ig * Nz + a));
                if (ca == 0.0) continue;
                for (int b = 0; b < Nz; ++b) {
                    std::complex<double> acc = 0.0;
                    for (int jg = 0; jg < nGs_screening; ++jg) {
                        acc += W(ig * Nz + a, jg * Nz + b) * rho_v(jg * Nz + b);
                    }
                    (*siteResolved)(a, b) += ca * acc;
                }
            }
        }
        // The scalar q=0 head enters only through the G=0 block, so it decomposes site by site.
        if (arma::norm(k_eff) < 1E-7) {
            for (int a = 0; a < Nz; ++a) {
                for (int b = 0; b < Nz; ++b) {
                    (*siteResolved)(a, b) += std::conj(rho_c(a)) * this->W00_at_0_ * rho_v(b);
                }
            }
        }
        *siteResolved /= static_cast<std::complex<double>>(totalCells);
        if (!siteResolved->is_finite()) {
            throw std::runtime_error("q2d_atomic BSE: non-finite z-site-resolved interaction term.");
        }
    }

    return term / static_cast<std::complex<double>>(totalCells);
};

/**
 * Request the optional z-site-pair decomposition of the BSE direct term.
 * @details Purely additive diagnostic: it changes no screening, Hamiltonian or eigenpair.
 * @param nLowestStates Decompose the lowest N exciton states. Zero selects none.
 * @param stateList Additional explicit exciton indices, 1-based as printed by xatu.
 */
void ExcitonTB::setAtomicZDecomposition(int nLowestStates, const arma::ivec& stateList) {
    if (nLowestStates < 0) throw std::invalid_argument("Number of z-decomposed states must not be negative.");
    arma::uvec explicitStates(stateList.n_elem);
    for (arma::uword i = 0; i < stateList.n_elem; ++i) {
        if (stateList(i) < 1) throw std::invalid_argument("z-decomposition state indices are 1-based.");
        explicitStates(i) = static_cast<arma::uword>(stateList(i) - 1);
    }
    zDecompositionLowest_ = nLowestStates;
    zDecompositionList_ = explicitStates;
    zDecomposition_ = AtomicZDecomposition();
}

/**
 * Evaluate E_ab^(lambda) = <A^lambda|K^d_ab|A^lambda> for the requested exciton states.
 * @details K^d is the direct-interaction part of the BSE Hamiltonian exactly as assembled by
 * BShamiltonian: the same pair loop, coefficients, gauge, q folding, G ordering, site ordering,
 * screened interaction stack, q=0 head and 1/totalCells normalization, and the same Hermitization
 * (K^d_{ij} = -D_{ij} above the diagonal, its conjugate below, -Re(D_{ii}) on it). Splitting the
 * z-site pair sum inside D therefore reproduces the production kernel term by term. The sign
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
        throw std::runtime_error("z-site decomposition was not requested.");
    if (screeningMode_ != "q2d_atomic" || potential_ != "rpa" || mode_ != "reciprocalspace")
        throw std::invalid_argument("z-site decomposition requires q2d_atomic with potential = rpa in reciprocalspace.");
    ensureAtomicPlanes();
    if (!atomicWStackReady_)
        throw std::runtime_error("z-site decomposition needs the atomic W stack; run BShamiltonian first.");
    if (assembledBasis_.is_empty() || HBS_.is_empty())
        throw std::runtime_error("z-site decomposition needs an assembled BSE; run BShamiltonian first.");
    const arma::imat& basis = assembledBasis_;
    const arma::uword basisDimBSE = basis.n_rows;
    if (HBS_.n_rows != basisDimBSE)
        throw std::runtime_error("z-site decomposition: HBS does not match the assembled basis.");
    if (eigvec.n_rows != basisDimBSE || eigvec.n_cols == 0 || eigval.n_elem < eigvec.n_cols)
        throw std::invalid_argument("z-site decomposition: eigenvectors do not match the assembled BSE basis.");

    // Requested states, deduplicated and sorted: the lowest N plus any explicit indices.
    if (zDecompositionLowest_ > static_cast<int>(eigvec.n_cols))
        std::cout << "z-site decomposition: only " << eigvec.n_cols << " exciton states were stored." << std::endl;
    const arma::uword nLowest = std::min<arma::uword>(std::max(zDecompositionLowest_, 0), eigvec.n_cols);
    arma::uvec requested = arma::join_cols(
        nLowest > 0 ? arma::regspace<arma::uvec>(0, nLowest - 1) : arma::uvec(),
        zDecompositionList_);
    if (requested.is_empty()) throw std::invalid_argument("z-site decomposition: no states selected.");
    const arma::uvec states = arma::unique(requested);
    if (states.max() >= eigvec.n_cols)
        throw std::invalid_argument("z-site decomposition: requested exciton index beyond the stored states.");

    const arma::uword Nz = atomicPlaneZ_.n_elem;
    const arma::uword nStates = states.n_elem;
    const int maxThreads = omp_get_max_threads();
    std::vector<arma::cx_cube> siteLocal(maxThreads, arma::cx_cube(Nz, Nz, nStates, arma::fill::zeros));
    std::vector<arma::cx_vec> scalarLocal(maxThreads, arma::cx_vec(nStates, arma::fill::zeros));

    // Same triangular enumeration of BSE basis pairs as BShamiltonian.
    const uint64_t loopLength = basisDimBSE * (basisDimBSE + 1) / 2;
    std::cout << "z-site decomposition of the BSE direct term for " << nStates
              << " exciton state(s) over " << Nz << " atomic z-sites... " << std::flush;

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
        arma::cx_mat Dab;
        const std::complex<double> D = atomicRPAInteractionTerm(coefsK, coefsK2, coefsKQ, coefsK2Q,
                                                               k, k2, k + Q, k2 + Q,
                                                               this->nReciprocalVectors, &Dab);

        arma::cx_cube& site = siteLocal[omp_get_thread_num()];
        arma::cx_vec& scalar = scalarLocal[omp_get_thread_num()];
        for (arma::uword s = 0; s < nStates; ++s) {
            const std::complex<double> ai = eigvec(i, states(s));
            const std::complex<double> aj = eigvec(j, states(s));
            if (i == j) {
                // The diagonal of HBS carries -Re(D) after the Hermitizing HBS + HBS.t().
                const double weight = -std::norm(ai);
                site.slice(s) += weight * arma::conv_to<arma::cx_mat>::from(arma::real(Dab));
                scalar(s) += weight * std::real(D);
            }
            else {
                // The pair (i,j) and (j,i) together give -2 Re(conj(A_i) D A_j).
                const std::complex<double> weight = std::conj(ai) * aj;
                site.slice(s) -= 2.0 * arma::conv_to<arma::cx_mat>::from(arma::real(weight * Dab));
                scalar(s) -= 2.0 * std::real(weight * D);
            }
        }
    }

    AtomicZDecomposition out;
    out.states = states;
    out.planeZ = atomicPlaneZ_;
    out.energies.set_size(nStates);
    out.Eab.assign(nStates, arma::cx_mat(Nz, Nz, arma::fill::zeros));
    out.Edirect.zeros(nStates);
    out.Esum.zeros(nStates);
    out.residual.set_size(nStates);
    out.relativeResidual.set_size(nStates);
    out.hamiltonianResidual.set_size(nStates);

    for (int t = 0; t < maxThreads; ++t) {
        for (arma::uword s = 0; s < nStates; ++s) out.Eab[s] += siteLocal[t].slice(s);
        out.Edirect += scalarLocal[t];
    }

    // Kinetic (H0) expectation value, from the same stacks, scissor and basis rows BShamiltonian used.
    arma::vec h0(basisDimBSE);
    for (arma::uword b = 0; b < basisDimBSE; ++b) {
        const uint32_t k_index = basis(b, 2);
        h0(b) = this->scissor + eigvalKQStack.col(k_index)(bandToIndex[basis(b, 1)])
                              - eigvalKStack.col(k_index)(bandToIndex[basis(b, 0)]);
    }

    for (arma::uword s = 0; s < nStates; ++s) {
        const arma::cx_vec a = eigvec.col(states(s));
        const arma::cx_vec Ha = HBS_ * a;
        const double norm = std::real(arma::cdot(a, a));
        const double scale = std::max(1.0, std::abs(eigval(states(s))));
        if (!(norm > 0.5))
            throw std::runtime_error("z-site decomposition: exciton eigenvector is not normalized.");
        // The eigenpairs must belong to the HBS currently assembled, not to an earlier one.
        if (arma::norm(Ha - eigval(states(s)) * a) > 1e-6 * scale)
            throw std::runtime_error("z-site decomposition: eigenpairs do not solve the current BSE Hamiltonian; "
                                     "re-diagonalize after the last BShamiltonian call.");
        out.energies(s) = eigval(states(s));
        out.Esum(s) = arma::accu(out.Eab[s]);
        out.residual(s) = std::abs(out.Esum(s) - out.Edirect(s));
        out.relativeResidual(s) = out.residual(s) / std::max(std::abs(out.Edirect(s)), 1e-300);
        const double kinetic = arma::dot(h0, arma::square(arma::abs(a)));
        if (this->exchange) {
            // With exchange active the BSE kernel is D - X and the two cannot be separated here.
            out.hamiltonianResidual(s) = arma::datum::nan;
        }
        else {
            out.hamiltonianResidual(s) = std::abs(out.Edirect(s) - (eigval(states(s)) - kinetic));
            // Exact for any vector when the kernel is the direct term alone, so it does not
            // depend on how well the eigenvector converged. This is the check that fails when
            // a row-dependent quantity is indexed by the wrong basis map.
            const double identity = std::abs(out.Edirect(s) - (std::real(arma::cdot(a, Ha)) - kinetic));
            if (identity > 1e-8 * scale)
                throw std::runtime_error("z-site decomposition: <A|K^d|A> disagrees with <A|HBS|A> - <A|H0|A>; "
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
                  << " eV (rel. " << zDecomposition_.relativeResidual(s) << ")";
        if (std::isfinite(zDecomposition_.hamiltonianResidual(s)))
            std::cout << ", |E_direct - (E_lambda - <H0>)| = " << zDecomposition_.hamiltonianResidual(s) << " eV";
        std::cout << std::endl;
    }
}

/**
 * Write the z-site-pair decomposition of the BSE direct term.
 * @details One compact block per exciton, with the site heights and the reconstruction residual,
 * for an external postprocessor to group into layers.
 */
void ExcitonTB::writeAtomicZDecomposition(const std::string& filename) const {
    const AtomicZDecomposition& d = zDecomposition_;
    if (d.states.is_empty()) throw std::runtime_error("No z-site decomposition to write.");
    std::ofstream out(filename);
    if (!out) throw std::runtime_error("Cannot open z-site decomposition output.");
    out << std::setprecision(17)
        << "# xatu_q2d_atomic_zdecomposition_v2\n"
        << "# E_ab(lambda) = <A^lambda|K^d_ab|A^lambda> in eV; sum_ab E_ab = E_direct\n"
        << "# K^d is the direct-interaction part of the XATU BSE Hamiltonian (K^d = -D, Hermitized\n"
        << "#   exactly as HBS), so a bound exciton has E_direct < 0\n"
        << "# K^d_ab keeps only the z-site pair (a,b) of W_{G a,G' b}(q); the full G,G' sum stays inside\n"
        << "# site a groups the atoms with exactly equal z, the same grouping as the q2d_atomic screening\n"
        << "# the q=0 scalar head correction is included in the site-pair sum\n"
        << "# z in Angstrom; state indices are 1-based, matching the printed exciton spectrum\n"
        << "# v2 adds the 'states' count so a reader can detect a truncated or missing final block\n"
        << "# block: state <lambda> energy <eV> E_direct_re <> E_direct_im <> E_sum_re <> E_sum_im <>\n"
        << "#        residual_abs <> residual_rel <> hamiltonian_residual <>\n"
        << "#        hamiltonian_residual is nan when exchange is active, where D and X cannot be separated\n"
        << "# then Nsites*Nsites rows: a b z_a z_b Re(E_ab) Im(E_ab), one per ordered pair\n"
        << "sites " << d.planeZ.n_elem << "\n"
        << "states " << d.states.n_elem << "\n";
    for (arma::uword a = 0; a < d.planeZ.n_elem; ++a) out << "z " << a << " " << d.planeZ(a) << "\n";
    for (arma::uword s = 0; s < d.states.n_elem; ++s) {
        out << "state " << d.states(s) + 1
            << " energy " << d.energies(s)
            << " E_direct_re " << std::real(d.Edirect(s)) << " E_direct_im " << std::imag(d.Edirect(s))
            << " E_sum_re " << std::real(d.Esum(s)) << " E_sum_im " << std::imag(d.Esum(s))
            << " residual_abs " << d.residual(s) << " residual_rel " << d.relativeResidual(s)
            << " hamiltonian_residual " << d.hamiltonianResidual(s) << "\n";
        for (arma::uword a = 0; a < d.planeZ.n_elem; ++a)
            for (arma::uword b = 0; b < d.planeZ.n_elem; ++b)
                out << a << " " << b << " " << d.planeZ(a) << " " << d.planeZ(b) << " "
                    << std::real(d.Eab[s](a, b)) << " " << std::imag(d.Eab[s](a, b)) << "\n";
    }
    if (!out) throw std::runtime_error("Failed writing z-site decomposition output.");
}

}
