// Bounded tests; run from repository root. No production exciton calculation.
#include "xatu.hpp"
#include "xatu/AtomicScreening.hpp"
#include <cmath>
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
static std::unique_ptr<xatu::ScreeningConfiguration> screeningConfig(const std::string& mode,int order=0) {
    std::unique_ptr<xatu::ScreeningConfiguration> s(new xatu::ScreeningConfiguration("examples/screeningconfig/hBN_DFT_screening.txt"));
    s->screeningInfo.function="exciton";
    s->screeningInfo.screeningMode=mode;
    s->screeningInfo.ncell_aux=3;
    s->screeningInfo.nvbands=1;
    s->screeningInfo.ncbands=1;
    s->screeningInfo.Gcutoff=0;
    s->screeningInfo.spin=false;
    s->screeningInfo.cheb_order=order;
    s->screeningInfo.cheb_zmin=-2;
    s->screeningInfo.cheb_zmax=2;
    return s;
}
static arma::cx_mat smallBSE(const xatu::SystemConfiguration& model,const std::string& mode,int order,
                            double percentage,arma::rowvec Q={0,0,0},double cutoff=0) {
    auto e=excitonConfig(); e->excitonInfo.percentage=percentage; e->excitonInfo.Q=Q;
    auto s=screeningConfig(mode,order);
    e->excitonInfo.Gc_ReciprocalVectors=cutoff; s->screeningInfo.Gcutoff=cutoff;
    xatu::ExcitonTB x(model,*e,*s);
    x.brillouinZoneMesh(3);
    x.initializeHamiltonian();
    x.BShamiltonian();
    require(x.HBS.is_finite() && rel(x.HBS,x.HBS.t())<1e-13,"small BSE not finite/Hermitian");
    arma::vec energies; require(arma::eig_sym(energies,x.HBS),"BSE diagonalization failed");
    std::cout << "BSE " << mode << " N=" << order << " percentage=" << percentage << " lowest=" << energies(0) << std::endl;
    return x.HBS;
}
static arma::cx_mat averagedToy(const xatu::SystemConfiguration& model,int order,bool alias=false) {
    auto e=excitonConfig();
    xatu::ScreeningConfiguration s("examples/screeningconfig/hBN_q2d_averaged_screening.txt");
    s.screeningInfo.cheb_order=order;
    xatu::ExcitonTB x(model,*e,s);x.brillouinZoneMesh(3);x.initializeHamiltonian();
    const arma::mat qs={{0.2,0,0},{0,0.2,0},{0,0,0}};
    if (alias) x.compute_chebyshev_AveragedDielectricMatrix(qs);
    else x.computeAveragedDielectricMatrix(qs);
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

static void small() {
    xatu::SystemConfiguration model("examples/material_models/hBN.model");
    // Buckled two-plane toy model: deliberately exercises interplane W and phases.
    model.systemInfo.motif(0,2)=-0.7; model.systemInfo.motif(1,2)=0.7;
    const auto averaged=averagedToy(model,0);
    require(rel(averagedToy(model,96,true),averaged)<1e-13,"q2d_averaged depends on Chebyshev order or legacy API name");
    std::cout << "PASS inverse-first averaged API, parser, order independence, multi-q exports and Gamma\n";
    const auto exact=smallBSE(model,"q2d_atomic",0,0.5);
    require(rel(smallBSE(model,"q2d_atomic",96,0.5),exact)<1e-13,"atomic BSE depends on unused Chebyshev order");
    double coarse=0;
    for(int n:{16,48,96}) {
        const double error=rel(smallBSE(model,"q2d_chebyshev",n,0.5),exact);
        std::cout << "Chebyshev-to-atomic BSE relative error N=" << n << ": " << error << std::endl;
        // Polynomial representation of delta sheets need not converge monotonically.
        if (n==16) coarse=error;
        else require(error<coarse/10 && error<5e-4,"high-order BSE did not approach atomic result");
    }
    smallBSE(model,"q2d_atomic",0,0);
    const arma::rowvec Q={0.1,0.02,0};
    const auto finiteQ=smallBSE(model,"q2d_atomic",0,0.5,Q);
    require(rel(smallBSE(model,"q2d_chebyshev",96,0.5,Q),finiteQ)<5e-4,"finite-Q BSE mismatch");
    const auto localFields=smallBSE(model,"q2d_atomic",0,0.5,Q,3.0);
    const double lfError=rel(smallBSE(model,"q2d_chebyshev",96,0.5,Q,3.0),localFields);
    std::cout << "Seven-G finite-Q BSE relative error: " << lfError << std::endl;
    require(lfError<1e-3,"multi-G BSE/folded-q contraction mismatch");
    auto e=excitonConfig(); auto s=screeningConfig("q2d_atomic");
    xatu::ExcitonTB x(model,*e,*s); x.brillouinZoneMesh(3); x.initializeHamiltonian();
    x.computeAtomicScreening(arma::mat{{0.2,0,0},{0,0,0}});
    require(x.atomicPlanePositions().n_elem==2,"plane grouping");
    require(rel(x.sampleAtomicScreenedInteraction(0,x.atomicPlanePositions(),x.atomicPlanePositions()),x.atomicScreeningResults()[0].W)<1e-14,"W sampling at planes");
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
    std::cout << "PASS small BSE, Gamma regularization, finite-Q, order independence, continuum sampling\n";
}
int main(int argc,char** argv) {
    try {
        const std::string task=argc>1?argv[1]:"unit";
        if(task=="unit") { algebra(); small(); }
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
        else throw std::invalid_argument("Usage: atomic_screening [unit | mos2 model electrons screening.config]");
        return 0;
    } catch(const std::exception& e) { std::cerr << "FAIL: " << e.what() << std::endl; return 1; }
}
