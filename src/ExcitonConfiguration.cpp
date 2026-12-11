#include <fstream>
#include <iostream>
#include <sstream>
#include "xatu/ExcitonConfiguration.hpp"

namespace xatu {

/**
 * Default constructor.
 * @details Throws an error if called. Class must be constructed providing a filename with the configuration. 
 */
ExcitonConfiguration::ExcitonConfiguration(){
    throw std::invalid_argument("Error: ExcitonConfiguration must be invoked with one argument (filename)");
};

/**
 * File constructor. 
 * @details ExcitonConfiguration must be initialized always with this constructor.
 * Upon call, the exciton configuration file is fully parsed and the information extracted.
 * @param filename Name of file with the exciton configuration.
 */
ExcitonConfiguration::ExcitonConfiguration(std::string filename) : ConfigurationBase(filename){
    this->expectedArguments = {"ncells", "dielectric"};
    parseContent();
    checkArguments();
    checkContentCoherence();
}

/**
 * Method to parse the exciton configuration from its file.
 * @details This method extracts all information from the configuration file and
 * stores it with the adequate format in the information struct. 
 */
void ExcitonConfiguration::parseContent(){
    extractArguments();
    extractRawContent();

    if (contents.empty()){
        throw std::logic_error("File contents must be extracted first");
    }
    for(const auto& arg : foundArguments){
        auto content = contents[arg];

        if (content.size() == 0){
            continue;
        }
        else if(content.size() != 1){
            throw std::logic_error("Expected only one line per field");
        }

        if(arg == "label"){
            excitonInfo.label = standarizeLine(content[0]);
        }
        else if(arg == "ncells"){
            excitonInfo.ncell = parseScalar<int>(content[0]);
        }
        else if(arg == "submesh"){
            excitonInfo.submeshFactor = parseScalar<int>(content[0]);
        }
        else if(arg == "shift"){
            std::vector<double> shift = parseLine<double>(content[0]);
            excitonInfo.shift = arma::rowvec(shift);
        }
        else if(arg == "bands"){
            excitonInfo.nbands = parseScalar<int>(content[0]);
        }
        else if(arg == "bandlist"){
            // uint does not work with arma::urowvec, so we use typedef arma::uword
            std::vector<arma::s64> bands = parseLine<arma::s64>(content[0]);
            excitonInfo.bands = arma::ivec(bands);
        }
        else if(arg == "totalmomentum"){
            std::vector<double> Q = parseLine<double>(content[0]);
            excitonInfo.Q = arma::rowvec(Q);
        }
        else if(arg == "cutoff"){
            excitonInfo.cutoff = parseScalar<double>(content[0]);
        }
        else if(arg == "dielectric"){
            std::vector<double> eps = parseLine<double>(content[0]);
            if ( eps.size() == 3){
                excitonInfo.eps = arma::join_cols( arma::vec(eps), arma::vec({eps[2],eps[2]}) ) ;
            }
            if ( eps.size() == 4){
                excitonInfo.eps = arma::join_cols( arma::vec(eps), arma::vec( {0.5 * ( eps[2] + eps[3] )} )  );
            }
            if ( eps.size() == 5){
                excitonInfo.eps = arma::vec(eps);
            }
        }
        else if(arg == "coulomb.epsilon"){
            std::vector<double> eps = parseLine<double>(content[0]);
            if (eps.size() != 2 || eps[0] <= 0 || eps[1] <= 0){
                throw std::invalid_argument("'coulomb.epsilon' takes two positive values: eps_parallel eps_perpendicular.");
            }
            excitonInfo.epsPar  = eps[0];
            excitonInfo.epsPerp = eps[1];
        }
        else if(arg == "formfactor.file"){
            std::istringstream line(content[0]);
            line >> excitonInfo.formfactorFile;
        }
        else if(arg == "spin"){
            std::string str = parseWord(content[0]);
            if ((str != "true") && (str != "false")){
                throw std::invalid_argument("'spin' must be set to 'true' (spinful model) or 'false'.");
            }
            excitonInfo.spin = str == "true";
        }
        else if(arg == "gcutoff"){
            excitonInfo.mode = "reciprocalspace";
            excitonInfo.Gc_ReciprocalVectors = parseScalar<double>(content[0]);
            excitonInfo.Gcutoff_found = true;
        }
        else if(arg == "exchange"){
            std::string str = parseWord(content[0]);
            if ((str != "true") && (str != "false")){
                throw std::invalid_argument("Exchange option must be set to 'true' or 'false'.");
            }
            if (str == "true"){
                excitonInfo.exchange = true;
            }
        }
        else if(arg == "exchange.potential"){
            std::string str = parseWord(content[0]);
            //std::cout << arg << " " << str << std::endl;
            excitonInfo.exchangePotential = str;
        }
        else if(arg == "selfenergy"){
            std::string str = parseWord(content[0]);
            if ((str != "true") && (str != "false")){
                throw std::invalid_argument("Self-Energy option must be set to 'true' or 'false'.");
            }
            if (str == "true"){
                excitonInfo.selfenergy = true;
            }
        }
        else if(arg == "selfenergy.potential"){
            std::string str = parseWord(content[0]);
            //std::cout << arg << " " << str << std::endl;
            excitonInfo.selfenergyPotential = str;
        }
        else if(arg == "potential"){
            std::string str = parseWord(content[0]);
            excitonInfo.potential = str;
        }
        else if(arg == "hubbardu"){
            std::vector<double> hubbardU = parseLine<double>(content[0]);
            excitonInfo.hubbardU = arma::vec(hubbardU);
        }
        else if(arg == "scissor"){
            excitonInfo.scissor = parseScalar<double>(content[0]);
        }
        else if(arg == "regularization"){
            excitonInfo.regularization = parseScalar<double>(content[0]);
        }
        else if(arg == "percentage"){
            excitonInfo.percentage = parseScalar<double>(content[0]);
        }
        else if(arg == "layer.split"){
            std::vector<arma::s64> splits = parseLine<arma::s64>(content[0]);
            for (arma::s64 plane : splits){
                if (plane < 1){
                    throw std::invalid_argument("'layer.split' takes plane indices counted from 1.");
                }
            }
            excitonInfo.layerSplits = arma::conv_to<arma::uvec>::from(arma::ivec(splits));
        }
        else if(arg == "layer.zcuts"){
            std::vector<double> zcuts = parseLine<double>(content[0]);
            excitonInfo.layerZcuts = arma::vec(zcuts);
        }
        else if(arg == "screening.file"){
            std::istringstream line(content[0]);
            line >> excitonInfo.screeningFile;
        }
        else if(arg == "pl.direction"){
            excitonInfo.plDirection = arma::rowvec(parseLine<double>(content[0]));
        }
        else if(arg == "pl.temperature"){
            excitonInfo.plTemperature = parseScalar<double>(content[0]);
        }
        else if(arg == "pl.broadening"){
            excitonInfo.plBroadening = parseScalar<double>(content[0]);
        }
        else if(arg == "pl.na"){
            excitonInfo.plNA = parseScalar<double>(content[0]);
        }
        else if(arg == "pl.energy"){
            excitonInfo.plEnergy = arma::vec(parseLine<double>(content[0]));
        }
        else if(arg == "tammdancoff"){
            std::string str = parseWord(content[0]);
            if ((str != "true") && (str != "false")){
                throw std::invalid_argument("Tamm-Dancoff approximation option must be set to 'true' or 'false'.");
            }
            if (str == "false"){
                excitonInfo.tammdancoff = false;
            }
        }
        else if(arg == "bandtracking"){
            std::string str = parseWord(content[0]);
            if ((str != "true") && (str != "false")){
                throw std::invalid_argument("Band tracking option must be set to 'true' or 'false'.");
            }
            if (str == "true"){
                excitonInfo.bandTracking = true;
            }
        }
        else if(arg == "bandtrackingthreshold"){
            excitonInfo.bandTrackingThreshold = parseScalar<double>(content[0]);
        }
        else{    
            std::cout << "Unexpected argument: " << arg << ", skipping block..." << std::endl;
        }
    }
};

/**
 * Method to check whether the information extracted from the configuration file is
 * consistent and well-defined. 
 */
void ExcitonConfiguration::checkContentCoherence(){
    if(excitonInfo.Q.n_elem != 3){
        throw std::logic_error("'Q' must be a 3d vector");
    };
    if(excitonInfo.ncell <= 0){
        throw std::logic_error("'ncell' must be a positive number");
    };
    if(excitonInfo.bands.empty() && excitonInfo.nbands == 0){
        throw std::logic_error("'bands' must be specified");
    };
    // The dielectric environment is needed by every potential except the on-site/nearest-neighbour Hubbard model
    if(excitonInfo.eps.empty() && excitonInfo.potential != "hubbard"){
        throw std::logic_error("'dielectric' must be specified");
    };
    if(excitonInfo.cutoff < 0){
        throw std::invalid_argument("'cutoff' must be positive (units of |a1|).");
    };
    if(excitonInfo.layerSplits.n_elem > 1 &&
       arma::any(excitonInfo.layerSplits.tail(excitonInfo.layerSplits.n_elem - 1) <= excitonInfo.layerSplits.head(excitonInfo.layerSplits.n_elem - 1))){
        throw std::invalid_argument("'layer.split' plane indices must be strictly increasing.");
    };
    if(!excitonInfo.layerSplits.is_empty() && !excitonInfo.layerZcuts.is_empty()){
        throw std::invalid_argument("Give either 'layer.split' or 'layer.zcuts', not both.");
    };
    if(!excitonInfo.layerZcuts.is_finite() ||
       (excitonInfo.layerZcuts.n_elem > 1 && arma::any(arma::diff(excitonInfo.layerZcuts) <= 0))){
        throw std::invalid_argument("'layer.zcuts' must be finite heights in strictly increasing order.");
    };
    if(excitonInfo.nbands == 0 && excitonInfo.bands.empty()){
        throw std::invalid_argument("Must specify 'nbands' or 'bandlist' parameters");
    };

    bool potentialFound = false;
    bool selfenergyPotentialFound = false;
    for (auto potential : supportedPotentials){
        if(excitonInfo.potential == potential){
            potentialFound = true;
        }
        if(excitonInfo.selfenergy && excitonInfo.selfenergyPotential == potential){
            selfenergyPotentialFound = true;
        }
    }
    if (!potentialFound){
        throw std::invalid_argument("Specified 'potential' not supported. Use 'keldysh', 'coulomb', 'rpa' or 'hubbard'");
    }
    if ((excitonInfo.epsPar != 1 || excitonInfo.epsPerp != 1) && excitonInfo.potential != "coulomb"){
        throw std::invalid_argument("'coulomb.epsilon' screens the direct term of 'potential coulomb' only.");
    }
    if (excitonInfo.eps.n_elem >= 6){
        throw std::logic_error("Dielectric environment has too many elements");
    }
    if (excitonInfo.potential == "hubbard" && excitonInfo.hubbardU.empty()){
        throw std::invalid_argument("Specified 'hubbard' potential needs a non-zero Hubbard U defined");
    }
    if (excitonInfo.potential == "hubbard" && excitonInfo.mode != "realspace"){
        throw std::invalid_argument("Specified 'hubbard' potential only implemented for interactions in real space");
    }
    if (excitonInfo.hubbardU.n_elem >= 4){
        throw std::logic_error("Hubbard interaction strength U has too many elements");
    }
    // The RPA W would include the BSE transitions themselves, so there is no 'rpa' exchange; 'crpa'
    // screens the bare interaction only with the transitions outside the BSE window (q2d_atomic).
    if (excitonInfo.exchange && excitonInfo.exchangePotential != "keldysh" && excitonInfo.exchangePotential != "coulomb"
        && excitonInfo.exchangePotential != "ccoulomb" && excitonInfo.exchangePotential != "crpa"
        && excitonInfo.exchangePotential != "hubbard"){
        throw std::invalid_argument("Specified 'exchange.potential' not supported. Use 'keldysh', 'coulomb' (bare), "
                                    "'ccoulomb' (Coulomb screened by the bands outside the BSE window), "
                                    "'crpa' (q2d_atomic, RPA screening by the bands outside the BSE window) or 'hubbard'.");
    }
    if (excitonInfo.exchange && excitonInfo.exchangePotential == "hubbard" && excitonInfo.mode != "realspace"){
        throw std::invalid_argument("'exchange.potential hubbard' is only implemented for interactions in real space");
    }
    if (excitonInfo.selfenergy && !selfenergyPotentialFound){
        throw std::invalid_argument("Specified 'selfenergy.potential' not supported. Use 'keldysh', 'coulomb' or 'hubbard'");
    }
    if (excitonInfo.selfenergy && excitonInfo.potential == "rpa"){
        throw std::invalid_argument("'selfenergy' is not implemented with 'potential rpa' (the self-energy uses the direct potential).");
    }
    if (excitonInfo.selfenergy && excitonInfo.selfenergyPotential == "rpa"){
        throw std::invalid_argument("'selfenergy.potential rpa' is not implemented.");
    }
    if (!excitonInfo.formfactorFile.empty() && excitonInfo.mode != "reciprocalspace"){
        throw std::invalid_argument("'formfactor.file' in the exciton file sets the on-site value of the reciprocal-space Coulomb kernel: set 'gcutoff'.");
    }
    if (excitonInfo.exchange && excitonInfo.exchangePotential == "ccoulomb" && excitonInfo.mode != "reciprocalspace"){
        throw std::invalid_argument("'exchange.potential ccoulomb' is computed in reciprocal space: set 'gcutoff'.");
    }
    if (excitonInfo.mode != "realspace" && excitonInfo.mode != "reciprocalspace"){
        throw std::invalid_argument("Invalid mode. Use 'realspace' or 'reciprocalspace'");
    }
    if (excitonInfo.Gc_ReciprocalVectors < 0){
        throw std::invalid_argument("Gcutoff must be a positive number");
    }
    if (excitonInfo.plDirection.n_elem != 3 || arma::norm(excitonInfo.plDirection) < 1E-10){
        throw std::invalid_argument("'pl.direction' must be a nonzero 3d vector.");
    }
    if (excitonInfo.plTemperature <= 0 || excitonInfo.plBroadening <= 0){
        throw std::invalid_argument("'pl.temperature' and 'pl.broadening' must be positive.");
    }
    if (excitonInfo.plNA < 0 || excitonInfo.plNA >= 1){
        throw std::invalid_argument("'pl.na' must be in [0, 1): the numerical aperture of an objective in vacuum.");
    }
    if (!excitonInfo.plEnergy.is_empty() &&
        (excitonInfo.plEnergy.n_elem != 3 || excitonInfo.plEnergy(0) >= excitonInfo.plEnergy(1) || excitonInfo.plEnergy(2) < 2)){
        throw std::invalid_argument("'pl.energy' must be 'emin emax npoints', with emin < emax and at least 2 points.");
    }
};

}