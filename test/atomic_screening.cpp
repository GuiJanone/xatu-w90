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
static void small() {
    xatu::SystemConfiguration model("examples/material_models/hBN.model");
    // Buckled two-plane toy model: deliberately exercises interplane W and phases.
    model.systemInfo.motif(0,2)=-0.7; model.systemInfo.motif(1,2)=0.7;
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
