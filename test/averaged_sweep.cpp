// Native q2d_averaged integration driver; run from the repository root.
#include "xatu.hpp"
#include <iostream>
int main(int argc,char**argv) {
    try {
        if(argc!=5 && argc!=6) throw std::invalid_argument("averaged_sweep model screening qpoints output_prefix [atomic_export]");
        xatu::Wannier90Configuration model(argv[1],46);
        xatu::ExcitonConfiguration e("examples/excitonconfig/hBN_q2d_atomic.txt");
        xatu::ScreeningConfiguration s(argv[2]);
        if(s.screeningInfo.screeningMode!="q2d_averaged") throw std::invalid_argument("expected averaged configuration");
        xatu::ExcitonTB x(model,e,s);x.brillouinZoneMesh(3);x.initializeHamiltonian();
        x.computeAveragedDielectricMatrix(std::string(argv[3]));
        if(argc==6) x.writeAtomicScreening(argv[5]);
        x.writeDielectricMatrix(std::string(argv[4])+"_epsilon.dat");
        x.writeInverseDielectricMatrix(std::string(argv[4])+"_direct_inverse.dat");
        x.invertDielectricMatrix();
        x.writeInverseDielectricMatrix(std::string(argv[4])+"_invepsilon.dat");
        return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
