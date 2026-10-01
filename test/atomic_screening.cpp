// Bounded tests; run from repository root. No production exciton calculation.
#include "xatu.hpp"
#include "xatu/AtomicScreening.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

static void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
static double rel(const arma::cx_mat& a,const arma::cx_mat& b) {
    return arma::norm(a-b,"fro")/std::max(1.0,arma::norm(b,"fro"));
}
static void algebra() {
    arma::arma_rng::set_seed(194);
    const arma::vec z={-1.2,0.1,1.7}, k={0.2,1.3}, c={5.,0.8};
    const auto B=xatu::atomicCoulombKernel(k,c,z,z);
    const arma::cx_mat T=arma::randn<arma::cx_mat>(6,4);
    const arma::cx_mat P=-0.03*T*T.t();
    const auto a=xatu::solveAtomicScreening(P,B);
    const arma::cx_mat eye=arma::eye<arma::cx_mat>(6,6);
    require(rel(a.W,arma::solve(eye-B*P,B))<1e-12,"W disagrees with independent potential-space inversion");
    require(rel(a.W,a.W.t())<1e-12,"W lost Hermiticity");
    require(rel((eye+B*a.R)*(eye-B*P),eye)<1e-12,"inverse potential operator identity");
    require(rel(xatu::solveAtomicScreening(0*P,B).W,B)<1e-14,"vacuum limit");
    const arma::uvec permutation={2,0,1,5,3,4};
    require(rel(xatu::solveAtomicScreening(P.submat(permutation,permutation),B.submat(permutation,permutation)).W,
                a.W.submat(permutation,permutation))<1e-12,"permutation covariance");
    require(rel(xatu::atomicCoulombKernel(k,c,z+2.3,z+2.3),B)<1e-14,"translation invariance");
    arma::vec masked=c; masked(0)=0;
    const auto gamma=xatu::solveAtomicScreening(P,xatu::atomicCoulombKernel(k,masked,z,z));
    require(arma::norm(gamma.W.rows(0,2),"fro")==0 && arma::norm(gamma.W.cols(0,2),"fro")==0,"omitted singular head/wings");
    // Independent midpoint integration, including the bare-kernel cusp.
    const double lo=-2,hi=2,step=(hi-lo)/2000;
    arma::vec sample=arma::linspace(lo+step/2,hi-step/2,2000);
    const auto A=xatu::atomicCoulombKernel(k,c,sample,z);
    const arma::cx_rowvec av=arma::mean(A.rows(0,1999),0);
    double bare=0;
    for (double zi:sample) for (double zj:sample) bare+=c(0)*std::exp(-k(0)*std::abs(zi-zj))/4000000;
    const std::complex<double> numerical=bare+arma::as_scalar(av*a.R*av.st());
    require(std::abs(xatu::averageAtomicHead(a,z,k(0),c(0),lo,hi)-numerical)<2e-6,"analytic thickness average");
    const auto vacuum=xatu::solveAtomicScreening(0*P,B);
    const auto projected=xatu::averageAtomicInverseDielectric(a,z,k,c,lo,hi);
    arma::cx_mat J(2,6,arma::fill::zeros), extend(6,2,arma::fill::zeros);
    for (arma::uword g=0;g<2;++g) {
        J.row(g)=arma::mean(A.rows(g*sample.n_elem,(g+1)*sample.n_elem-1),0);
        extend.submat(g*3,g,g*3+2,g).ones();
    }
    // Independently solve for the potential at planes, then integrate the field.
    const arma::cx_mat planeField=arma::solve(eye-B*P,extend);
    const arma::cx_mat reducedEye=arma::eye<arma::cx_mat>(2,2);
    require(rel(projected,reducedEye+J*P*planeField)<2e-6,"inverse-first average differs from integrated total field");
    require(rel(projected,arma::solve(reducedEye-J*P*extend,reducedEye))>1e-4,"averaging test must distinguish operation orders");
    require(rel(xatu::averageAtomicInverseDielectric(vacuum,z,k,c,lo,hi),reducedEye)<1e-14,"projected vacuum identity");
    const auto maskedAverage=xatu::averageAtomicInverseDielectric(gamma,z,k,masked,lo,hi);
    require(arma::norm(maskedAverage.row(0)-reducedEye.row(0))<1e-14,"projected omitted head convention");
    require(rel(xatu::averageAtomicInverseDielectric(a,z+3,k,c,lo+3,hi+3),projected)<1e-14,"projection translation invariance");
    // Averaged screened interaction: every G,G' element against midpoint integration of
    // the full W(z,z') = B(z,z') + B(z,planes) R B(planes,z') over both coordinates.
    const auto Wbar=xatu::averageAtomicScreenedInteraction(a,z,k,c,lo,hi);
    arma::cx_mat bareAverage(2,2,arma::fill::zeros);
    for (arma::uword g=0;g<2;++g) {
        double sum=0;
        for (double zi:sample) for (double zj:sample) sum+=c(g)*std::exp(-k(g)*std::abs(zi-zj));
        bareAverage(g,g)=sum/(sample.n_elem*sample.n_elem);
    }
    const arma::cx_mat integratedW=bareAverage+J*a.R*J.st();
    std::cout << "  Wbar vs integrated W relative error " << rel(Wbar,integratedW) << std::endl;
    require(rel(Wbar,integratedW)<2e-6,"averaged W differs from integrated full screened interaction");
    require(rel(Wbar,Wbar.t())<1e-12,"averaged W is not Hermitian");
    require(std::abs(Wbar(0,0)-xatu::averageAtomicHead(a,z,k(0),c(0),lo,hi))<1e-12*std::abs(Wbar(0,0)),
            "averaged W head differs from the regularization head average");
    const auto vacuumW=xatu::averageAtomicScreenedInteraction(vacuum,z,k,c,lo,hi);
    require(rel(vacuumW,bareAverage)<2e-6 && vacuumW(0,1)==0. && vacuumW(1,0)==0.,"averaged W vacuum limit is not Vbar");
    require(rel(xatu::averageAtomicScreenedInteraction(a,z+3,k,c,lo+3,hi+3),Wbar)<1e-14,"averaged W translation invariance");
    const auto maskedW=xatu::averageAtomicScreenedInteraction(gamma,z,k,masked,lo,hi);
    require(arma::norm(maskedW.row(0))==0 && arma::norm(maskedW.col(0))==0,"averaged W omitted head/wings");
    // The former BSE input, sqrt(v) M sqrt(v), is not this interaction.
    arma::cx_mat former=projected;
    for (arma::uword g=0;g<2;++g) for (arma::uword g2=0;g2<2;++g2) former(g,g2)*=std::sqrt(c(g)*c(g2));
    require(rel(former,integratedW)>1e-3,"averaged W test must distinguish the former sqrt(v) M sqrt(v) input");
    bool badInterval=false;
    try { xatu::averageAtomicInverseDielectric(a,z,k,c,0,1); }
    catch(const std::invalid_argument&) { badInterval=true; }
    require(badInterval,"projection must reject an interval excluding planes");
    require(std::abs(xatu::averageAtomicHead(vacuum,z,1e-12,5,lo,hi)-5.0)<1e-10,"small-q averaging cancellation");
    bool rejected=false;
    try { xatu::solveAtomicScreening(eye,eye); } catch(const std::runtime_error&) { rejected=true; }
    require(rejected,"singular solve must not silently use a pseudoinverse");
    std::cout << "PASS algebra, complex local fields, vacuum, permutation, translation, Gamma, averaging, singular rejection\n";
}

// The point of extracting the grid: it can now be built and checked from a bare vector of
// heights, with no ExcitonTB, no configuration and no system.
static std::unique_ptr<xatu::ExcitonConfiguration> excitonConfig() {
    std::unique_ptr<xatu::ExcitonConfiguration> e(new xatu::ExcitonConfiguration("examples/excitonconfig/hBN_spinless.txt"));
    e->excitonInfo.ncell=3;
    e->excitonInfo.mode="reciprocalspace";
    e->excitonInfo.potential="rpa";
    e->excitonInfo.Gcutoff_found=true;
    e->excitonInfo.Gc_ReciprocalVectors=0;
    e->excitonInfo.percentage=0.5;
    return e;
}
static std::unique_ptr<xatu::ScreeningConfiguration> screeningConfig(const std::string& mode) {
    std::unique_ptr<xatu::ScreeningConfiguration> s(new xatu::ScreeningConfiguration("examples/screeningconfig/hBN_DFT_screening.txt"));
    s->screeningInfo.function="exciton";
    s->screeningInfo.screeningMode=mode;
    s->screeningInfo.ncell_aux=3;
    s->screeningInfo.nvbands=1;
    s->screeningInfo.ncbands=1;
    s->screeningInfo.Gcutoff=0;
    s->screeningInfo.spin=false;
    s->screeningInfo.zaverage_zmin=-2;
    s->screeningInfo.zaverage_zmax=2;
    return s;
}
// A nonnegative margin replaces the explicit [-2,2] averaging window by the planes plus margin.
static arma::cx_mat smallBSE(const xatu::SystemConfiguration& model,const std::string& mode,
                            double percentage,arma::rowvec Q={0,0,0},double cutoff=0,double margin=-1,
                            bool isotropic=true) {
    auto e=excitonConfig(); e->excitonInfo.percentage=percentage; e->excitonInfo.Q=Q;
    auto s=screeningConfig(mode);
    s->screeningInfo.isotropic=isotropic;
    if (margin>=0) {
        s->screeningInfo.zaverage_zmin=std::numeric_limits<double>::quiet_NaN();
        s->screeningInfo.zaverage_zmax=std::numeric_limits<double>::quiet_NaN();
        s->screeningInfo.zaverage_margin=margin;
    }
    e->excitonInfo.Gc_ReciprocalVectors=cutoff; s->screeningInfo.Gcutoff=cutoff;
    xatu::ExcitonTB x(model,*e,*s);
    x.brillouinZoneMesh(3);
    x.initializeHamiltonian();
    // The z-resolved backends build their own W inside BShamiltonian. Every other mode
    // needs the inverse dielectric matrix up front, or BShamiltonian prints a message and
    // calls exit(0). Same sequence main/xatu.cpp runs for function = exciton.
    if (mode=="q2d_averaged") {
        x.computeAveragedDielectricMatrix(x.system->kpoints);
        x.invertDielectricMatrix();
    }
    else if (mode!="q2d_atomic") {
        x.compute_2D_DielectricMatrix();
        x.invertDielectricMatrix();
    }
    x.BShamiltonian();
    require(x.HBS.is_finite() && rel(x.HBS,x.HBS.t())<1e-13,"small BSE not finite/Hermitian");
    arma::vec energies; require(arma::eig_sym(energies,x.HBS),"BSE diagonalization failed");
    std::cout << "BSE " << mode << " percentage=" << percentage << " lowest=" << energies(0) << std::endl;
    return x.HBS;
}
static arma::cx_mat averagedToy(const xatu::SystemConfiguration& model) {
    auto e=excitonConfig();
    xatu::ScreeningConfiguration s("examples/screeningconfig/hBN_q2d_averaged_screening.txt");
    xatu::ExcitonTB x(model,*e,s);x.brillouinZoneMesh(3);x.initializeHamiltonian();
    const arma::mat qs={{0.2,0,0},{0,0.2,0},{0,0,0}};
    x.computeAveragedDielectricMatrix(qs);
    x.writeInverseDielectricMatrix("atomic_averaged_inverse.dat");
    arma::mat raw;require(raw.load("atomic_averaged_inverse.dat",arma::raw_ascii),"projected inverse output missing");
    const arma::uvec re=arma::regspace<arma::uvec>(0,2,raw.n_cols-2),im=re+1;
    const arma::cx_mat inverse(raw.cols(re),raw.cols(im));
    x.writeDielectricMatrix("atomic_averaged_epsilon.dat");
    require(raw.load("atomic_averaged_epsilon.dat",arma::raw_ascii),"effective epsilon output missing");
    const arma::cx_mat effective(raw.cols(re),raw.cols(im));
    const arma::uword ng=inverse.n_cols;
    require(ng==7 && inverse.n_rows==3*ng,"averaged multi-q G-space output dimensions");
    for (arma::uword i=0;i<3;++i)
        require(rel(effective.rows(i*ng,(i+1)*ng-1)*inverse.rows(i*ng,(i+1)*ng-1),arma::eye<arma::cx_mat>(ng,ng))<1e-12,"effective epsilon output is not inverse of projected response");
    require(std::abs(inverse(2*ng,0)-1.)<1e-14,"q=0 averaged head convention");
    x.invertDielectricMatrix();x.writeInverseDielectricMatrix("atomic_averaged_inverse.dat");
    require(raw.load("atomic_averaged_inverse.dat",arma::raw_ascii),"roundtrip inverse output missing");
    require(rel(arma::cx_mat(raw.cols(re),raw.cols(im)),inverse)<1e-12,"public invert API changed projected inverse");
    return inverse;
}

static void headRegularization() {
    // The head is the disk average of W over |q| < q0. For W = V/(1 + r0 q) with V = V0 q0/q it is
    // (2 V0/q0) int_0^q0 dq/(1 + r0 q) = 2 V0 int_0^1 dt/(1 + x t), here by the midpoint rule.
    const double V0=7.0;
    for (double x:{0.0,0.2,1.0,3.0}) {
        const int n=200000;
        double sum=0;
        for (int i=0;i<n;++i) sum+=1.0/(1+x*(i+0.5)/n);
        const double numerical=2*V0*sum/n;
        require(std::abs(xatu::regularizedHead(V0,1+x)-numerical)<1e-9*numerical,"head is not the disk average of a Keldysh W");
    }
    require(xatu::regularizedHead(V0,1.0)==2*V0,"unscreened head must be the bare disk average 2 V0");
    // First order in x it must be Eq. C.21 of Pedro's thesis, (2 - x) V0.
    const double x=1e-3;
    require(std::abs(xatu::regularizedHead(V0,1+x)-(2-x)*V0)<V0*x*x,"head does not reduce to Eq. C.21");

    // One atomic plane: 2d and q2d_atomic describe the same response, so with one head rule
    // their BSE Hamiltonians must agree, head included.
    xatu::SystemConfiguration flat("examples/material_models/hBN.model");
    const double singlePlane=rel(smallBSE(flat,"q2d_atomic",0.5),smallBSE(flat,"2d",0.5));
    std::cout << "single plane: q2d_atomic vs 2d BSE relative difference " << singlePlane << std::endl;
    require(singlePlane<1e-6,"single-plane q2d_atomic and 2d heads disagree");

    // Anisotropic screening: hBN stretched along y loses its threefold axis, so the screening
    // differs between directions already at linear order in q. With isotropic false the head
    // averages q0 and its perpendicular in every mode, so 2d and q2d_atomic must still agree.
    xatu::SystemConfiguration stretched("examples/material_models/hBN.model");
    stretched.systemInfo.bravaisLattice.col(1)*=1.4;
    stretched.systemInfo.bravaisVectors.col(1)*=1.4;
    stretched.systemInfo.motif.col(1)*=1.4;
    const arma::cx_mat stretched2d=smallBSE(stretched,"2d",0.5,{0,0,0},0,-1,false);
    const double anisotropy=rel(stretched2d,smallBSE(stretched,"2d",0.5,{0,0,0},0,-1,true));
    const double anisotropicPlane=rel(smallBSE(stretched,"q2d_atomic",0.5,{0,0,0},0,-1,false),stretched2d);
    std::cout << "stretched single plane: 2d head along q0 alone vs both directions " << anisotropy
              << "; q2d_atomic vs 2d BSE relative difference " << anisotropicPlane << std::endl;
    require(anisotropy>1e-6,"stretched toy model is not anisotropic enough to test the head");
    require(anisotropicPlane<1e-6,"anisotropic single-plane q2d_atomic and 2d heads disagree");

    // The q2d_atomic head uses no averaging window, so neither the window nor a margin moves it.
    xatu::SystemConfiguration buckled("examples/material_models/hBN.model");
    buckled.systemInfo.motif(0,2)=-0.7; buckled.systemInfo.motif(1,2)=0.7;
    const arma::cx_mat windowed=smallBSE(buckled,"q2d_atomic",0.5);
    require(rel(smallBSE(buckled,"q2d_atomic",0.5,{0,0,0},0,0.0),windowed)<1e-14 &&
            rel(smallBSE(buckled,"q2d_atomic",0.5,{0,0,0},0,1.5),windowed)<1e-14,
            "q2d_atomic head depends on the averaging window");
    std::cout << "PASS head regularization: Keldysh disk average, Eq. C.21 limit, single-plane 2d = q2d_atomic (isotropic and anisotropic), window independence\n";
}

static void small() {
    xatu::SystemConfiguration model("examples/material_models/hBN.model");
    // Buckled two-plane toy model: deliberately exercises interplane W and phases.
    model.systemInfo.motif(0,2)=-0.7; model.systemInfo.motif(1,2)=0.7;
    averagedToy(model);
    std::cout << "PASS inverse-first averaged API, parser, multi-q exports and Gamma\n";
    // Averaged-mode BSE runs through the main/xatu.cpp sequence, including the
    // invertDielectricMatrix call that clears the screening cache.
    smallBSE(model,"q2d_averaged",0.5);
    smallBSE(model,"q2d_averaged",0.5,{0.1,0.02,0},3.0);
    smallBSE(model,"q2d_atomic",0);
    smallBSE(model,"q2d_atomic",0.5,{0.1,0.02,0});
    // The atomic BSE was validated against an independent z-continuous solver (the Chebyshev
    // backend, tag chebyshev-final): Gamma to 1.4e-4, seven-G finite Q to 6.2e-5. These stored
    // Hamiltonians are from that validated build, so the check survives the solver's removal.
    // They carry the q=0 head of that build, 2 W(q0); the head enters the BSE as a constant times
    // the identity, so everything else must still match exactly once that constant is removed.
    const std::vector<std::pair<std::string,arma::cx_mat>> references={
        {"test/data/atomic_bse_reference_gamma.bin",smallBSE(model,"q2d_atomic",0.5)},
        {"test/data/atomic_bse_reference_finiteQ_G7.bin",smallBSE(model,"q2d_atomic",0.5,{0.1,0.02,0},3.0)}};
    for (const auto& [path,hamiltonian]:references) {
        arma::cx_mat reference;
        require(reference.load(path,arma::arma_binary),"missing atomic BSE reference "+path);
        const arma::cx_mat difference=hamiltonian-reference;
        const std::complex<double> headShift=arma::mean(difference.diag());
        const arma::cx_mat residual=difference-headShift*arma::eye<arma::cx_mat>(difference.n_rows,difference.n_cols);
        const double error=arma::norm(residual,"fro")/arma::norm(reference,"fro");
        std::cout << "atomic BSE vs validated reference " << path << ": " << error
                  << " after removing the head shift " << std::real(headShift) << " eV" << std::endl;
        require(error<1e-10,"atomic BSE moved away from the validated reference "+path);
    }
    auto e=excitonConfig(); auto s=screeningConfig("q2d_atomic");
    xatu::ExcitonTB x(model,*e,*s); x.brillouinZoneMesh(3); x.initializeHamiltonian();
    x.computeAtomicScreening(arma::mat{{0.2,0,0},{0,0,0}});
    require(x.atomicPlanePositions().n_elem==2,"plane grouping");
    x.writeAtomicScreening("atomic_toy.dat");
    x.setPercentage(0.25);
    require(x.atomicScreeningResults().empty(),"parameter change retained stale atomic output");
    x.BShamiltonian();
    const arma::cx_mat first=x.HBS;
    x.initializeHamiltonian(); x.BShamiltonian();
    require(rel(x.HBS,first)<1e-13,"BSE reinitialization/cache lifecycle changed the result");
    x.setGauge("atomic");
    bool rejected=false;
    try { x.computeAtomicScreening(arma::mat{{0.2,0,0}}); }
    catch(const std::invalid_argument&) { rejected=true; }
    require(rejected,"unsupported gauge must fail explicitly");
    std::cout << "PASS small BSE, Gamma regularization, finite-Q, validated references\n";
}
static void zdecompositionCase(const xatu::SystemConfiguration& model,double cutoff,arma::rowvec Q,
                               double percentage,arma::uword expectedSites) {
    auto e=excitonConfig(); e->excitonInfo.percentage=percentage; e->excitonInfo.Q=Q;
    e->excitonInfo.Gc_ReciprocalVectors=cutoff;
    auto s=screeningConfig("q2d_atomic"); s->screeningInfo.Gcutoff=cutoff;
    // Reference: identical inputs with the diagnostic switched off.
    xatu::ExcitonTB ref(model,*e,*s);
    ref.brillouinZoneMesh(3); ref.initializeHamiltonian(); ref.BShamiltonian();
    require(!ref.atomicZDecompositionRequested(),"the z-plane diagnostic must default to disabled");
    arma::vec refVal;
    require(arma::eig_sym(refVal,ref.HBS),"reference BSE diagonalization failed");

    // One key, explicit 1-based indices.
    s->screeningInfo.zdecomposition_states=arma::ivec{1,2,3,5};
    xatu::ExcitonTB x(model,*e,*s);
    x.brillouinZoneMesh(3); x.initializeHamiltonian();
    bool tooEarly=false;
    try { arma::vec v; arma::cx_mat m; x.computeAtomicZDecomposition(v,m); }
    catch(const std::exception&) { tooEarly=true; }
    require(tooEarly,"decomposition before the BSE must fail explicitly");
    x.BShamiltonian();
    require(x.atomicZDecompositionRequested(),"configuration did not enable the z-plane diagnostic");
    // Two separate BSE builds agree only up to the pre-existing nondeterministic OpenMP
    // summation order of the polarizability (~1e-17 relative), so compare at that level.
    require(rel(x.HBS,ref.HBS)<1e-13,"enabling the diagnostic changed the BSE Hamiltonian");
    arma::vec val; arma::cx_mat vec;
    require(arma::eig_sym(val,vec,x.HBS),"BSE diagonalization failed");
    require(arma::abs(val-refVal).max()<1e-12*std::max(1.,arma::abs(refVal).max()),
            "enabling the diagnostic changed the exciton eigenvalues");

    // Read-only: running the diagnostic must not disturb the object it reads from.
    const arma::cx_mat hamiltonianBefore=x.HBS;
    x.computeAtomicZDecomposition(val,vec);
    require(arma::approx_equal(x.HBS,hamiltonianBefore,"absdiff",0.),"the diagnostic mutated the BSE Hamiltonian");
    arma::vec val2; arma::cx_mat vec2;
    require(arma::eig_sym(val2,vec2,x.HBS),"post-diagnostic diagonalization failed");
    require(arma::approx_equal(val2,val,"absdiff",0.) && arma::approx_equal(vec2,vec,"absdiff",0.),
            "the diagnostic mutated the exciton eigenpairs");
    x.BShamiltonian();
    require(rel(x.HBS,hamiltonianBefore)<1e-13,"the diagnostic disturbed the screening or W cache");
    const auto& d=x.atomicZDecomposition();
    require(d.states.n_elem==4 && d.states(0)==0 && d.states(1)==1 && d.states(2)==2 && d.states(3)==4,
            "explicit 1-based state selection");
    require(d.planeZ.n_elem==expectedSites && arma::approx_equal(d.planeZ,x.atomicPlanePositions(),"absdiff",0.),
            "plane heights must be the screening plane heights");
    for (arma::uword i=0;i<d.states.n_elem;++i) {
        const double scale=std::max(std::abs(d.Edirect(i)),1e-12);
        require(d.Eab[i].n_rows==expectedSites && d.Eab[i].n_cols==expectedSites,"E_ab dimensions");
        require(std::abs(arma::accu(d.Eab[i])-d.Esum(i))<1e-13*scale,"stored E_ab do not sum to the reported total");
        require(d.residual(i)<1e-12*scale,"sum_ab E_ab does not reproduce the production direct term");
        require(std::abs(std::imag(d.Esum(i)))<1e-12*scale,"summed direct expectation value is not real");
        require(std::abs(std::imag(d.Edirect(i)))<1e-12*scale,"production direct expectation value is not real");
        require(std::abs(d.energies(i)-val(d.states(i)))<1e-15,"reported exciton energy");
        // Bare-kernel diagnostic: same shape, its own independent scalar/matrix agreement.
        const double bareScale=std::max(std::abs(d.Edirect_V(i)),1e-12);
        require(d.Eab_V[i].n_rows==expectedSites && d.Eab_V[i].n_cols==expectedSites,"E_ab[V] dimensions");
        require(std::abs(arma::accu(d.Eab_V[i])-d.Esum_V(i))<1e-13*bareScale,
                "stored E_ab[V] do not sum to the reported bare total");
        require(std::abs(d.Esum_V(i)-d.Edirect_V(i))<1e-11*bareScale,
                "sum_ab E_ab[V] does not reproduce the scalar bare contraction");
        require(std::abs(std::imag(d.Esum_V(i)))<1e-12*bareScale,"summed bare expectation value is not real");
        // sum_ab (E_ab[W]-E_ab[V]) must equal the difference of the two totals.
        require(std::abs(arma::accu(d.Eab[i]-d.Eab_V[i])-(d.Esum(i)-d.Esum_V(i)))
                <1e-12*std::max(scale,bareScale),
                "plane-resolved screening difference does not match the total difference");
    }
    std::cout << "zdecomposition Gc=" << cutoff << " Q=" << arma::norm(Q) << " percentage=" << percentage
              << " planes=" << d.planeZ.n_elem
              << " E1=" << d.energies(0) << " E_direct1=" << std::real(d.Edirect(0))
              << " residual=" << d.residual(0) << " (rel " << d.relativeResidual(0) << ")"
              << " E_sum_V1=" << std::real(d.Esum_V(0))
              << " delta1=" << std::real(d.Esum(0)-d.Esum_V(0)) << std::endl;
    x.writeAtomicZDecomposition("atomic_zdecomposition_toy.dat");
}

// BShamiltonian(customBasis) assembles from a caller-supplied row order of the same
// dimension. A permutation is a similarity transform of HBS, so the spectrum and every
// E_ab are invariant; only the row-to-(v,c,k) map changes. Indexing the decomposition by
// the default basisStates instead reports a wrong E_direct whose sum_ab E_ab residual is
// still exactly zero, so this compares against the unpermuted run and the Hamiltonian.
static void zdecompositionReorderedBasis(const xatu::SystemConfiguration& model) {
    auto e=excitonConfig(); auto s=screeningConfig("q2d_atomic");
    s->screeningInfo.zdecomposition_states=arma::ivec{1};
    auto build=[&]{
        std::unique_ptr<xatu::ExcitonTB> x(new xatu::ExcitonTB(model,*e,*s));
        x->brillouinZoneMesh(3); x->initializeHamiltonian();
        return x;
    };
    auto decompose=[&](xatu::ExcitonTB& x){
        arma::vec val; arma::cx_mat vec;
        require(arma::eig_sym(val,vec,x.HBS),"BSE diagonalization failed");
        x.computeAtomicZDecomposition(val,vec);
        return x.atomicZDecomposition();
    };

    auto plain=build(); plain->BShamiltonian();
    require(arma::approx_equal(plain->assembledBasis(),plain->basisStates,"absdiff",0),
            "the default assembly must record the default basis");
    const auto reference=decompose(*plain);

    auto shuffled=build();
    arma::imat permuted=shuffled->basisStates;
    require(permuted.n_rows>2,"need at least three basis states to permute");
    permuted.swap_rows(0,1);
    permuted.swap_rows(1,permuted.n_rows-1);
    shuffled->BShamiltonian(permuted);
    require(arma::approx_equal(shuffled->assembledBasis(),permuted,"absdiff",0),
            "a custom basis was not recorded for later use");
    require(!arma::approx_equal(shuffled->assembledBasis(),shuffled->basisStates,"absdiff",0),
            "the permutation must actually differ from the default basis");
    require(shuffled->assembledBasis().n_rows==plain->assembledBasis().n_rows,
            "the permuted basis must have the same dimension, so dimension cannot be the check");
    const auto permutedResult=decompose(*shuffled);

    const double scale=std::max(std::abs(reference.Edirect(0)),1.);
    require(std::abs(permutedResult.energies(0)-reference.energies(0))<1e-12*scale,
            "permuting the basis changed the exciton spectrum");
    require(std::abs(permutedResult.Edirect(0)-reference.Edirect(0))<1e-10*scale,
            "E_direct is not invariant under a basis permutation");
    require(rel(permutedResult.Eab[0],reference.Eab[0])<1e-10,
            "E_ab is not invariant under a basis permutation");
    // The <A|HBS|A> identity guard inside the decomposition aborts on a basis mismatch, so
    // reaching this point at all is the independent check that the basis map was right.
    std::cout << "reordered basis: E_direct " << std::real(reference.Edirect(0)) << " -> "
              << std::real(permutedResult.Edirect(0)) << ", E_ab relative difference "
              << rel(permutedResult.Eab[0],reference.Eab[0]) << std::endl;

    // Eigenpairs of a superseded Hamiltonian must be refused rather than silently used.
    arma::vec val; arma::cx_mat vec;
    require(arma::eig_sym(val,vec,shuffled->HBS),"BSE diagonalization failed");
    shuffled->BShamiltonian();
    bool stale=false;
    try { shuffled->computeAtomicZDecomposition(val,vec); }
    catch(const std::runtime_error&) { stale=true; }
    require(stale,"eigenpairs of a superseded Hamiltonian must be rejected");
}

static void zdecomposition() {
    xatu::SystemConfiguration model("examples/material_models/hBN.model");
    model.systemInfo.motif(0,2)=-0.7; model.systemInfo.motif(1,2)=0.7;
    // One G, zero momentum, active q=0 head; then seven G and finite Q, which exercises the
    // folded-q reciprocal shift; then the head switched off.
    zdecompositionCase(model,0,{0,0,0},0.5,2);
    zdecompositionCase(model,3.0,{0.1,0.02,0},0.5,2);
    zdecompositionCase(model,3.0,{0.1,0.02,0},0,2);
    zdecompositionReorderedBasis(model);
    // The written file must round-trip.
    std::ifstream file("atomic_zdecomposition_toy.dat");
    require(file.is_open(),"z-plane decomposition output missing");
    std::string token; arma::uword sites=0, declared=0; int blocks=0, rows=0;
    while (file >> token) {
        if (token=="planes") { file >> sites; }
        else if (token=="states") { file >> declared; }
        else if (token=="z") { double idx,z; file >> idx >> z; }
        else if (token=="state") { std::string line; std::getline(file,line); ++blocks; }
        else if (token[0]=='#') { std::string line; std::getline(file,line); }
        else { double b,za,zb,rw,iw,rv,iv; file >> b >> za >> zb >> rw >> iw >> rv >> iv; ++rows; }
    }
    require(sites==2 && declared==4 && blocks==4 && rows==static_cast<int>(4*sites*sites),
            "z-plane decomposition output block structure");
    std::cout << "PASS z-plane decomposition: reconstruction, Hamiltonian identity, custom basis, read-only, output format\n";
}

// Refactor anchor. Saves the BSE Hamiltonian of every screening backend in binary so a
// later refactor can be compared byte for byte. Pure code motion must not move a single
// bit; a difference here means the two paths were never equivalent, not that a tolerance
// needs widening. Build the library with TEST=1 so both sides carry the same FP flags.
static void bench(const std::string& directory) {
    // Pin to one thread. computeAtomicPolarizability accumulates into per-thread matrices
    // under schedule(dynamic), so with several threads the summation order varies between
    // runs and the Hamiltonian moves in its last bits: six of these seven files differ
    // between two runs of the SAME binary at four threads. That is pre-existing and is not
    // addressed here, but it makes a byte-for-byte anchor impossible unless the comparison
    // is single-threaded. Setting it here rather than in the caller keeps the anchor
    // self-contained. Verified: two single-threaded runs agree in all seven files.
    omp_set_num_threads(1);

    // Not named ec: the headers define a macro ec for the elementary charge.
    std::error_code mkdirStatus;
    std::filesystem::create_directories(directory, mkdirStatus);
    require(std::filesystem::is_directory(directory), "bench: cannot use directory "+directory);

    // The same buckled two-plane toy model the BSE checks use: it exercises interplane W
    // and the in-plane phases rather than collapsing to a single plane.
    xatu::SystemConfiguration model("examples/material_models/hBN.model");
    model.systemInfo.motif(0,2)=-0.7; model.systemInfo.motif(1,2)=0.7;

    auto save=[&](const std::string& name,const arma::cx_mat& m) {
        const std::string path=directory+"/"+name+".bin";
        require(m.save(path,arma::arma_binary),"bench: cannot write "+path);
        std::cout << "  wrote " << name << " (" << m.n_rows << "x" << m.n_cols << ")" << std::endl;
    };

    save("atomic_pct05",          smallBSE(model,"q2d_atomic",0.5));
    save("atomic_pct00",          smallBSE(model,"q2d_atomic",0.0));
    save("atomic_pct05_Q_G7",     smallBSE(model,"q2d_atomic",0.5,{0.1,0.02,0},3.0));
    save("shared2d_pct05",        smallBSE(model,"2d",0.5));
    // Not a BSE: the projected inverse response, which is the q2d_averaged output.
    save("averaged_inverse",      averagedToy(model));
    std::cout << "bench written to " << directory << std::endl;
}

int main(int argc,char** argv) {
    try {
        const std::string task=argc>1?argv[1]:"unit";
        if(task=="unit") { algebra(); headRegularization(); small(); zdecomposition(); }
        else if(task=="bench" && argc==3) { bench(argv[2]); }
        else if(task=="mos2" && argc==5) {
            xatu::Wannier90Configuration model(argv[2],std::stoi(argv[3]));
            auto e=excitonConfig();
            xatu::ScreeningConfiguration s(argv[4]);
            s.screeningInfo.screeningMode="q2d_atomic"; s.screeningInfo.function="dielectric";
            xatu::ExcitonTB x(model,*e,s); x.brillouinZoneMesh(3); x.initializeHamiltonian();
            x.computeAtomicScreening(arma::mat{{0.001,0,0},{0.2,0,0},{1,0,0}});
            x.writeAtomicScreening("atomic_mos2.dat");
            require(x.atomicPlanePositions().n_elem==6,"MoS2 should have six exactly equal-height groups");
            std::cout << "PASS native MoS2 screening export\n";
        }
        else throw std::invalid_argument("Usage: atomic_screening [unit | bench outdir | mos2 model electrons screening.config]");
        return 0;
    } catch(const std::exception& e) { std::cerr << "FAIL: " << e.what() << std::endl; return 1; }
}
