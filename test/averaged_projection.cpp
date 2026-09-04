// Evaluate the native averaging helper on independently stored R matrices.
#include "xatu/AtomicScreening.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
int main(int argc,char**argv) {
    try {
        if(argc!=3) throw std::invalid_argument("averaged_projection input output");
        std::ifstream in(argv[1]);std::ofstream out(argv[2]);
        if(!in || !out) throw std::runtime_error("projection test file open failed");
        out<<std::setprecision(17);
        unsigned count;in>>count;
        for(unsigned iq=0;iq<count;++iq) {
            unsigned n,ng;double lo,hi;in>>n>>ng>>lo>>hi;
            arma::vec z(n),k(ng),c(ng);
            for(auto& v:z) in>>v;
            for(auto& v:k) in>>v;
            for(auto& v:c) in>>v;
            xatu::AtomicScreeningResult a;a.R.set_size(n*ng,n*ng);
            for(unsigned i=0;i<n*ng;++i) for(unsigned j=0;j<n*ng;++j) {
                double re,im;in>>re>>im;a.R(i,j)={re,im};
            }
            if(!in) throw std::runtime_error("incomplete projection test data");
            const auto m=xatu::averageAtomicInverseDielectric(a,z,k,c,lo,hi);
            for(unsigned i=0;i<ng;++i) {
                for(unsigned j=0;j<ng;++j) out<<m(i,j).real()<<' '<<m(i,j).imag()<<' ';
                out<<'\n';
            }
        }
        return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
