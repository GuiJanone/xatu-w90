// Bounded tests of the layer features on a toy bilayer: ResultTB::layerCharacter and the
// q2d_atomic options decouple.hoppings and decouple.localfields. Run from the repository root.
#include "xatu.hpp"
#include <memory>
#include <stdexcept>

static void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

static const int ncell = 6;

// Two hBN layers at z = -1.65 and +1.65, stacked AA, coupled by a hopping tPerp between the
// atoms on top of each other. bias shifts the on-site energies of the top layer; with bias = 0
// the model is symmetric under the mirror z -> -z, which swaps the layers.
static std::unique_ptr<xatu::SystemConfiguration> bilayer(double tPerp, double bias) {
    std::unique_ptr<xatu::SystemConfiguration> model(new xatu::SystemConfiguration("examples/material_models/hBN.model"));
    auto& info = model->systemInfo;
    arma::mat bottom = info.motif, top = info.motif;
    bottom.col(2).fill(-1.65);
    top.col(2).fill(1.65);
    info.motif = arma::join_cols(bottom, top);

    const arma::cx_cube monolayer = info.hamiltonian;
    info.hamiltonian.zeros(4, 4, monolayer.n_slices);
    for (arma::uword i = 0; i < monolayer.n_slices; i++) {
        info.hamiltonian.slice(i) = arma::kron(arma::eye<arma::cx_mat>(2, 2), monolayer.slice(i));
    }
    const arma::mat interlayer = {{0, tPerp}, {tPerp, bias}};
    info.hamiltonian.slice(0) += arma::kron(arma::conv_to<arma::cx_mat>::from(interlayer), arma::eye<arma::cx_mat>(2, 2));
    info.filling *= 2;
    return model;
}

static std::unique_ptr<xatu::ExcitonConfiguration> excitonConfig(const arma::rowvec& Q, const arma::uvec& splits) {
    std::unique_ptr<xatu::ExcitonConfiguration> e(new xatu::ExcitonConfiguration("examples/excitonconfig/hBN_spinless.txt"));
    e->excitonInfo.ncell = ncell;
    e->excitonInfo.nbands = 2;
    e->excitonInfo.Q = Q;
    e->excitonInfo.layerSplits = splits;
    return e;
}

static std::unique_ptr<xatu::ResultTB> solve(xatu::ExcitonTB& x, const arma::imat* basis = nullptr) {
    x.brillouinZoneMesh(ncell);
    x.initializeHamiltonian();
    if (basis) x.BShamiltonian(*basis);
    else x.BShamiltonian();
    return x.diagonalize("diag", x.excitonbasisdim);
}

// Sum over k of |Psi_k(alpha, beta)|^2, Psi_k(alpha, beta) = sum_{v,c} A_vck c_alpha(k+Q) conj(v_beta(k)),
// accumulated by the layers of alpha (electron) and beta (hole). Built straight from the basis
// rows and the definition, with no reshaping and no transposed hole matrix.
static arma::mat bruteForce(const xatu::ExcitonTB& x, const arma::imat& basis, const arma::cx_vec& A) {
    const arma::uvec layer = x.orbitalLayers();
    const arma::uword nlayers = x.layerSplits().n_elem + 1;
    arma::mat P(nlayers, nlayers, arma::fill::zeros);
    for (arma::uword k = 0; k < x.system->nk; k++) {
        arma::cx_mat psi(x.system->basisdim, x.system->basisdim, arma::fill::zeros);
        for (arma::uword row = 0; row < basis.n_rows; row++) {
            if ((arma::uword)basis(row, 2) != k) continue;
            const arma::cx_vec c = x.eigvecKQStack.slice(k).col(x.bandToIndex.at(basis(row, 1)));
            const arma::cx_vec v = x.eigvecKStack.slice(k).col(x.bandToIndex.at(basis(row, 0)));
            psi += A(row) * c * v.t();
        }
        for (arma::uword alpha = 0; alpha < psi.n_rows; alpha++) {
            for (arma::uword beta = 0; beta < psi.n_cols; beta++) {
                P(layer(alpha), layer(beta)) += std::norm(psi(alpha, beta));
            }
        }
    }
    return P;
}

// One-body layer populations of the electron and the hole, as spinX builds the spin: dense
// operators on the default basis with the layer mask in place of the spin vector.
static arma::mat marginals(const xatu::ExcitonTB& x, const arma::cx_vec& A) {
    const arma::uvec layer = x.orbitalLayers();
    const arma::uword nlayers = x.layerSplits().n_elem + 1;
    const arma::uword nv = x.valenceBands.n_elem, nc = x.conductionBands.n_elem, npairs = nv*nc;
    arma::mat result(2, nlayers);
    for (arma::uword L = 0; L < nlayers; L++) {
        const arma::cx_vec mask = arma::conv_to<arma::cx_vec>::from(arma::conv_to<arma::vec>::from(layer == L));
        arma::cx_mat electron(A.n_elem, A.n_elem, arma::fill::zeros), hole(A.n_elem, A.n_elem, arma::fill::zeros);
        for (arma::uword k = 0; k < x.system->nk; k++) {
            arma::cx_mat electronReduced(nc, nc), holeReduced(nv, nv);
            for (arma::uword i = 0; i < nc; i++) {
                for (arma::uword j = 0; j < nc; j++) {
                    const arma::cx_vec ci = x.eigvecKQStack.slice(k).col(x.bandToIndex.at(x.conductionBands(i)));
                    const arma::cx_vec cj = x.eigvecKQStack.slice(k).col(x.bandToIndex.at(x.conductionBands(j)));
                    electronReduced(i, j) = arma::cdot(ci, mask % cj);
                }
            }
            for (arma::uword i = 0; i < nv; i++) {
                for (arma::uword j = 0; j < nv; j++) {
                    const arma::cx_vec vi = x.eigvecKStack.slice(k).col(x.bandToIndex.at(x.valenceBands(i)));
                    const arma::cx_vec vj = x.eigvecKStack.slice(k).col(x.bandToIndex.at(x.valenceBands(j)));
                    holeReduced(i, j) = arma::cdot(vj, mask % vi);
                }
            }
            const arma::span block(k*npairs, (k + 1)*npairs - 1);
            electron(block, block) = arma::kron(electronReduced, arma::eye<arma::cx_mat>(nv, nv));
            hole(block, block) = arma::kron(arma::eye<arma::cx_mat>(nc, nc), holeReduced);
        }
        result(0, L) = std::real(arma::cdot(A, electron*A));
        result(1, L) = std::real(arma::cdot(A, hole*A));
    }
    return result;
}

// The existing -r route: |Psi|^2 from realSpaceWavefunction, summed over every electron cell of
// the k-mesh supercell and over all electron and hole atoms, then normalized.
static arma::mat realSpace(xatu::ResultTB& result, const xatu::ExcitonTB& x, int state) {
    const arma::uvec atomLayer = xatu::layerIndices(x.system->motif.col(2), x.layerSplits());
    const arma::uword nlayers = x.layerSplits().n_elem + 1;
    const arma::rowvec origin(3, arma::fill::zeros);
    const arma::cx_vec A = result.eigvec.col(state);
    arma::mat P(nlayers, nlayers, arma::fill::zeros);
    for (int n1 = 0; n1 < ncell; n1++) {
        for (int n2 = 0; n2 < ncell; n2++) {
            const arma::rowvec cell = n1*x.system->bravaisLattice.row(0) + n2*x.system->bravaisLattice.row(1);
            for (int e = 0; e < x.system->natoms; e++) {
                for (int h = 0; h < x.system->natoms; h++) {
                    P(atomLayer(e), atomLayer(h)) += result.realSpaceWavefunction(A, e, h, cell, origin);
                }
            }
        }
    }
    return P/arma::accu(P);
}

// Groups of states whose energies agree within tolerance, as index ranges [first, last].
static std::vector<std::pair<arma::uword, arma::uword>> multiplets(const arma::vec& energies) {
    std::vector<std::pair<arma::uword, arma::uword>> groups;
    arma::uword first = 0;
    for (arma::uword n = 1; n <= energies.n_elem; n++) {
        if (n == energies.n_elem || energies(n) - energies(n - 1) > 1e-8) {
            groups.push_back({first, n - 1});
            first = n;
        }
    }
    return groups;
}

static void asymmetric(const arma::rowvec& Q) {
    const auto model = bilayer(0.4, 0.3);
    xatu::ExcitonTB x(*model, *excitonConfig(Q, {1}));
    auto result = solve(x);
    const int nstates = x.excitonbasisdim;
    const arma::cube P = result->layerCharacter(nstates);

    double bruteError = 0, marginalError = 0, normError = 0;
    for (int n = 0; n < nstates; n++) {
        const arma::cx_vec A = result->eigvec.col(n);
        bruteError = std::max(bruteError, arma::abs(bruteForce(x, x.basisStates, A) - P.slice(n)).max());
        const arma::mat m = marginals(x, A);
        marginalError = std::max(marginalError, arma::abs(m.row(0) - arma::sum(P.slice(n), 1).t()).max());
        marginalError = std::max(marginalError, arma::abs(m.row(1) - arma::sum(P.slice(n), 0)).max());
        normError = std::max(normError, std::abs(arma::accu(P.slice(n)) - 1));
    }
    double realSpaceError = 0;
    for (int n = 0; n < 3; n++) {
        realSpaceError = std::max(realSpaceError, arma::abs(realSpace(*result, x, n) - P.slice(n)).max());
    }
    std::cout << "asymmetric bilayer, Q = (" << Q(0) << ", " << Q(1) << "), " << nstates << " states:"
              << " |sum P - 1| " << normError << ", brute force " << bruteError
              << ", marginals " << marginalError << ", real space (3 states) " << realSpaceError << std::endl;
    for (int n = 0; n < 3; n++) {
        std::cout << "  state " << n + 1 << " E = " << result->eigval(n) << "  P = [" << P(0, 0, n) << ", "
                  << P(0, 1, n) << "; " << P(1, 0, n) << ", " << P(1, 1, n) << "]" << std::endl;
    }
    require(normError < 1e-12 && bruteError < 1e-12 && marginalError < 1e-12 && realSpaceError < 1e-10,
            "layer character disagrees with an independent route");
    // Electron and hole sit mostly in different layers here, so the interlayer entries matter
    require(arma::abs(P.slice(0) - P.slice(0).t()).max() > 1e-3, "test model is too symmetric to probe index placement");
}

// A permuted assembly basis must be followed: compare with the brute force on the same rows.
static void reorderedBasis() {
    const auto model = bilayer(0.4, 0.3);
    xatu::ExcitonTB x(*model, *excitonConfig({0.05, 0.02, 0}, {1}));
    x.brillouinZoneMesh(ncell);
    x.initializeHamiltonian();
    arma::imat permuted = x.basisStates;
    permuted.swap_rows(0, 5);
    permuted.swap_rows(1, permuted.n_rows - 1);
    permuted.swap_rows(2, permuted.n_rows/2);
    x.BShamiltonian(permuted);
    auto result = x.diagonalize("diag", x.excitonbasisdim);
    const int nstates = 10;
    const arma::cube P = result->layerCharacter(nstates);
    double error = 0;
    for (int n = 0; n < nstates; n++) {
        error = std::max(error, arma::abs(bruteForce(x, permuted, result->eigvec.col(n)) - P.slice(n)).max());
    }
    std::cout << "reordered basis: brute force on the permuted rows " << error << std::endl;
    require(error < 1e-12, "layer character does not follow the assembled basis");
}

// Mirror z -> -z swaps the layers: P(1,1) = P(2,2) and P(1,2) = P(2,1) per degenerate multiplet.
static void mirror(const arma::rowvec& Q) {
    const auto model = bilayer(0.4, 0.0);
    xatu::ExcitonTB x(*model, *excitonConfig(Q, {1}));
    auto result = solve(x);
    const int nstates = x.excitonbasisdim;
    const arma::cube P = result->layerCharacter(nstates);
    double intraError = 0, interError = 0, interlayer = 0;
    for (const auto& group : multiplets(result->eigval)) {
        const arma::mat sum = arma::sum(P.slices(group.first, group.second), 2);
        intraError = std::max(intraError, std::abs(sum(0, 0) - sum(1, 1)));
        interError = std::max(interError, std::abs(sum(0, 1) - sum(1, 0)));
        interlayer = std::max(interlayer, sum(0, 1));
    }
    std::cout << "mirror-symmetric bilayer, Q = (" << Q(0) << ", " << Q(1) << "): |P11 - P22| " << intraError
              << ", |P12 - P21| " << interError << " (largest P12 " << interlayer << ")" << std::endl;
    require(intraError < 1e-10 && interError < 1e-10, "mirror symmetry not reproduced");
}

// Same toy in the reciprocal-space q2d_atomic BSE, with seven G vectors so that local fields exist.
static std::unique_ptr<xatu::ExcitonTB> atomicBSE(const xatu::SystemConfiguration& model, bool hoppings,
                                                  bool localFields, int valence = 2) {
    auto e = excitonConfig({0, 0, 0}, {1});
    e->excitonInfo.ncell = 3;
    e->excitonInfo.mode = "reciprocalspace";
    e->excitonInfo.potential = "rpa";
    e->excitonInfo.Gcutoff_found = true;
    e->excitonInfo.Gc_ReciprocalVectors = 3.0;
    xatu::ScreeningConfiguration s("examples/screeningconfig/hBN_q2d_atomic_screening.txt");
    s.screeningInfo.function = "exciton";
    s.screeningInfo.ncell_aux = 3;
    s.screeningInfo.nvbands = valence;
    s.screeningInfo.ncbands = 2;
    s.screeningInfo.Gcutoff = 3.0;
    s.screeningInfo.decoupleHoppings = hoppings;
    s.screeningInfo.decoupleLocalFields = localFields;
    std::unique_ptr<xatu::ExcitonTB> x(new xatu::ExcitonTB(model, *e, s));
    x->brillouinZoneMesh(3);
    x->initializeHamiltonian();
    return x;
}

static arma::cx_mat polarizability(xatu::ExcitonTB& x) {
    x.computeAtomicScreening(arma::mat{{0.2, 0.1, 0}});
    return x.atomicScreeningResults()[0].P;
}

// Entries of P between different layers, and those of them with G != G'
static arma::umat interlayer(const xatu::ExcitonTB& x, bool differentG) {
    const arma::uvec planeLayer = xatu::layerIndices(x.atomicPlanePositions(), x.layerSplits());
    const arma::uword n = planeLayer.n_elem, dim = n*x.atomicScreeningResults()[0].P.n_rows/n;
    arma::umat mask(dim, dim, arma::fill::zeros);
    for (arma::uword i = 0; i < dim; i++) {
        for (arma::uword j = 0; j < dim; j++) {
            mask(i, j) = planeLayer(i % n) != planeLayer(j % n) && (!differentG || i/n != j/n);
        }
    }
    return mask;
}

static double largest(const arma::cx_mat& m, const arma::umat& mask) {
    return mask.is_empty() || !arma::any(arma::vectorise(mask)) ? 0 : arma::abs(m.elem(arma::find(mask))).max();
}

static void decoupling() {
    const auto coupled = bilayer(0.4, 0.3), uncoupled = bilayer(0.0, 0.3);

    // Off by default; on a model without interlayer hopping, decoupling changes nothing.
    auto plain = atomicBSE(*uncoupled, false, false);
    auto masked = atomicBSE(*uncoupled, true, false);
    plain->BShamiltonian();
    masked->BShamiltonian();
    // Relative, since the OpenMP summation order of the polarizability varies at ~1e-17
    const double unchanged = arma::abs(plain->HBS - masked->HBS).max()/arma::abs(plain->HBS).max();

    // Coupled model: decoupled bands leave no interlayer response at all; the BSE bands are untouched.
    auto reference = atomicBSE(*coupled, false, false);
    auto hoppings = atomicBSE(*coupled, true, false);
    auto fields = atomicBSE(*coupled, false, true);
    const arma::cx_mat P0 = polarizability(*reference), Pa = polarizability(*hoppings);
    const arma::umat between = interlayer(*reference, false);
    const double scale = arma::abs(P0).max();
    const double hoppingResidual = largest(Pa, between)/scale;
    const double bandsChange = arma::abs(hoppings->eigvalKStack - reference->eigvalKStack).max();
    require(hoppingResidual < 1e-12, "decouple.hoppings left an interlayer polarizability");
    require(bandsChange == 0, "decouple.hoppings changed the BSE bands");
    require(largest(P0, between)/scale > 1e-6, "test model has no interlayer response to remove");

    // Local fields: P untouched; R from the Dyson equation with the interlayer G != 0 Coulomb
    // blocks removed, rebuilt here independently; W with the full bare kernel.
    polarizability(*fields);
    const xatu::AtomicScreeningResult full = reference->atomicScreeningResults()[0];
    const xatu::AtomicScreeningResult cut = fields->atomicScreeningResults()[0];
    const arma::uword n = reference->atomicPlanePositions().n_elem;
    arma::cx_mat screeningB = full.B;
    for (arma::uword i = n; i < screeningB.n_rows; i++) {
        for (arma::uword j = n; j < screeningB.n_cols; j++) {
            if (between(i, j)) screeningB(i, j) = 0;
        }
    }
    const arma::cx_mat identity = arma::eye<arma::cx_mat>(arma::size(full.P));
    const arma::cx_mat R = arma::solve(identity - cut.P*screeningB, cut.P);
    const double pChange = arma::abs(cut.P - full.P).max()/scale;
    const double rError = arma::abs(cut.R - R).max()/arma::abs(R).max();
    const double wError = arma::abs(cut.W - (full.B + full.B*R*full.B)).max()/arma::abs(cut.W).max();
    const double bChange = arma::abs(cut.B - full.B).max();
    const double largestResponse = arma::eig_sym(0.5*(cut.R + cut.R.t())).max()/arma::abs(R).max();
    const double wChange = arma::abs(cut.W - full.W).max()/arma::abs(full.W).max();
    std::cout << "decoupling: plain vs decoupled on an uncoupled model " << unchanged
              << "; decouple.hoppings interlayer P " << hoppingResidual << " (BSE bands change " << bandsChange << ")"
              << "; decouple.localfields: P change " << pChange << ", R error " << rError << ", W error " << wError
              << ", stored B change " << bChange << ", largest eigenvalue of R " << largestResponse
              << ", W changes by " << wChange << std::endl;
    require(unchanged < 1e-13, "decouple.hoppings changed the BSE of a model without interlayer hopping");
    require(pChange < 1e-13 && bChange == 0, "decouple.localfields must change neither P nor the bare kernel");
    require(rError < 1e-10 && wError < 1e-10, "decouple.localfields response differs from the independent solve");
    require(largestResponse < 1e-12, "decouple.localfields response is not negative semidefinite");
    require(wChange > 1e-8, "decouple.localfields changed nothing; test model has no interlayer local fields");

    // Lowest exciton energies with each approximation, at fixed numerics
    auto lowest = [](xatu::ExcitonTB& x) {
        x.BShamiltonian();
        arma::vec energies;
        require(arma::eig_sym(energies, x.HBS), "BSE diagonalization failed");
        return arma::vec(energies.head(3));
    };
    auto both = atomicBSE(*coupled, true, true);
    const arma::vec E0 = lowest(*reference), Ea = lowest(*hoppings), Eb = lowest(*fields), Eab = lowest(*both);
    std::cout << "toy shifts of the three lowest states (meV), at fixed numerics: hoppings " << 1e3*(Ea - E0).t()
              << "  localfields " << 1e3*(Eb - E0).t() << "  both " << 1e3*(Eab - E0).t();

    // Identical decoupled layers: every band is doubly degenerate, so a window edge inside a pair must fail.
    const auto mirror = bilayer(0.4, 0.0);
    bool split = false;
    try { auto x = atomicBSE(*mirror, true, false, 1); polarizability(*x); }
    catch (const std::invalid_argument&) { split = true; }
    require(split, "a screening window splitting a degenerate pair must be rejected");

    // Configuration errors
    auto rejected = [&](const std::string& mode, const arma::uvec& splits) {
        auto e = excitonConfig({0, 0, 0}, splits);
        xatu::ScreeningConfiguration s("examples/screeningconfig/hBN_q2d_atomic_screening.txt");
        s.screeningInfo.screeningMode = mode;
        s.screeningInfo.decoupleHoppings = true;
        try { xatu::ExcitonTB x(*coupled, *e, s); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    require(rejected("q2d_atomic", arma::uvec()), "decoupling without layer.split must be rejected");
    std::cout << "PASS decoupling" << std::endl;
}

static void invalidSplits() {
    const auto model = bilayer(0.4, 0.3);
    auto rejects = [&](const arma::uvec& splits) {
        xatu::ExcitonTB x(*model, *excitonConfig({0, 0, 0}, splits));
        try { x.orbitalLayers(); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    // Two planes, so the only valid split is after plane 1
    require(rejects(arma::uvec()), "missing layer.split must be rejected");
    require(rejects(arma::uvec{0}), "plane index 0 must be rejected");
    require(rejects(arma::uvec{2}), "a split after the top plane must be rejected");
    require(rejects(arma::uvec{1, 1}), "repeated splits must be rejected");
    std::cout << "invalid splits rejected" << std::endl;

    // Heights convert to the same plane indices; ambiguous heights are rejected
    auto fromHeights = [&](const arma::vec& zcuts) {
        auto e = excitonConfig({0, 0, 0}, {});
        e->excitonInfo.layerZcuts = zcuts;
        xatu::ExcitonTB x(*model, *e);
        return x.layerSplits();
    };
    auto heightRejected = [&](const arma::vec& zcuts) {
        try { fromHeights(zcuts); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    require(fromHeights({0.3}).n_elem == 1 && fromHeights({0.3})(0) == 1, "a height in the gap must give split 1");
    require(heightRejected({1.65}), "a height on a plane must be rejected");
    require(heightRejected({2.0}) && heightRejected({-2.0}), "a height outside the planes must be rejected");
    require(heightRejected({-0.5, 0.5}), "two heights in the same gap must be rejected");
    std::cout << "layer.zcuts converted and invalid heights rejected" << std::endl;
}

int main() {
    try {
        asymmetric({0, 0, 0});
        asymmetric({0.05, 0.02, 0});
        reorderedBasis();
        mirror({0, 0, 0});
        mirror({0.05, 0.02, 0});
        invalidSplits();
        std::cout << "PASS layer character" << std::endl;
        decoupling();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
}
