#include <fstream>
#include <iostream>
#include <sstream>
#include "xatu/ScreeningConfiguration.hpp"

namespace xatu {

/**
 * Default constructor.
 * @details Throws an error if called. Class must be constructed providing a filename with the configuration. 
 */
ScreeningConfiguration::ScreeningConfiguration(){
    throw std::invalid_argument("Error: ScreeningConfiguration must be invoked with one argument (filename)");
};

/**
 * File constructor. 
 * @details ScreeningConfiguration must be initialized always with this constructor.
 * Upon call, the exciton configuration file is fully parsed and the information extracted.
 * @param filename Name of file with the exciton configuration.
 */
ScreeningConfiguration::ScreeningConfiguration(std::string filename) : ConfigurationBase(filename){
    this->expectedArguments = {"function","valence.bands","conduction.bands","ncell_aux","spin","gcutoff"};
    parseContent();
    checkArguments();
    checkContentCoherence();
}

/**
 * Method to parse the exciton configuration from its file.
 * @details This method extracts all information from the configuration file and
 * stores it with the adequate format in the information struct. 
 */
void ScreeningConfiguration::parseContent(){
    extractArguments();
    extractRawContent();

    if (contents.empty()){
        throw std::logic_error("File contents must be extracted first");
    }
    auto parseSwitch = [this](const std::string& arg, std::string line){
        const std::string word = parseWord(line);
        if (word != "true" && word != "false"){
            throw std::invalid_argument("'" + arg + "' must be 'true' or 'false'.");
        }
        return word == "true";
    };
    for(const auto& arg : foundArguments){
        auto content = contents[arg];

        if (content.size() == 0){
            continue;
        }
        else if(content.size() != 1){
            throw std::logic_error("Expected only one line per field");
        }
        else if(arg == "valence.bands"){
            screeningInfo.nvbands = parseScalar<int>(content[0]);
        }
        else if(arg == "conduction.bands"){
            screeningInfo.ncbands = parseScalar<int>(content[0]);
        }
        else if(arg == "vectors"){
            std::vector<int> gs = parseLine<int>(content[0]);
            screeningInfo.Gs(0) = gs[0];
            screeningInfo.Gs(1) = gs[1];
        }
        else if(arg == "momentum"){
            std::vector<double> momentum = parseLine<double>(content[0]);
            screeningInfo.q = arma::rowvec(momentum);
        }
        else if(arg == "function"){
            screeningInfo.function = parseWord(content[0]);
        }
        else if(arg == "screening.mode"){
            screeningInfo.screeningMode = parseWord(content[0]);
        }
        else if(arg == "zaverage.zmin"){
            screeningInfo.zaverage_zmin = parseScalar<double>(content[0]);
        }
        else if(arg == "zaverage.zmax"){
            screeningInfo.zaverage_zmax = parseScalar<double>(content[0]);
        }
        else if(arg == "zaverage.margin"){
            screeningInfo.zaverage_margin = parseScalar<double>(content[0]);
        }
        // Removed with the Chebyshev backend. Rejected rather than skipped, because a skipped
        // 'cheb.zmin', 'cheb.zmax' or 'cheb.margin' would silently change the averaging interval.
        else if(arg.rfind("cheb.", 0) == 0){
            throw std::invalid_argument("'" + arg + "' is no longer supported: q2d_chebyshev was removed. "
                "Set the averaging interval with 'zaverage.margin', 'zaverage.zmin' or 'zaverage.zmax', "
                "and delete any 'cheb.order'.");
        }
        else if(arg == "gcutoff"){
            screeningInfo.Gcutoff = parseScalar<double>(content[0]);
        }
        else if(arg == "decouple.hoppings"){
            screeningInfo.decoupleHoppings = parseSwitch(arg, content[0]);
        }
        else if(arg == "decouple.localfields"){
            screeningInfo.decoupleLocalFields = parseSwitch(arg, content[0]);
        }
        else if(arg == "formfactor.file"){
            // A path: read as written, not lowercased (as the exciton key screening.file)
            std::istringstream line(content[0]);
            line >> screeningInfo.formfactor_file;
        }
        else if(arg == "formfactor.ztol"){
            screeningInfo.formfactor_ztol = parseScalar<double>(content[0]);
        }
        else if(arg == "zdecomposition.states"){
            std::vector<arma::s64> states = parseLine<arma::s64>(content[0]);
            screeningInfo.zdecomposition_states = arma::ivec(states);
        }
        else if(arg == "spin"){
            std::string spin_string = parseWord(content[0]);
            if (spin_string == "false") {
                screeningInfo.spin = false;
            } else if (spin_string == "true") {
                screeningInfo.spin = true;
            } else {
                std::cout << "Option for spin not recognized, skipping block..." << std::endl;
            }
        } else if(arg == "ncell_aux"){
            screeningInfo.ncell_aux = parseScalar<int>(content[0]);        
        } else if(arg == "thickness"){
            screeningInfo.d = parseScalar<double>(content[0]);        
        } else if(arg == "isotropic"){
            std::string isotropic_string = parseWord(content[0]);
            
            if (isotropic_string == "false") {
                screeningInfo.isotropic = false;
            } else if (isotropic_string == "true") {
                screeningInfo.isotropic = true;
            } else {
                std::cout << "Option for isotropic not recognized, skipping block..." << std::endl;
            }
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
void ScreeningConfiguration::checkContentCoherence(){
    if(screeningInfo.nvbands <= 0){
        throw std::logic_error("'nvbands' must be a positive number");
    };
    if(screeningInfo.ncbands <= 0){
        throw std::logic_error("'ncbands' must be a positive number");
    }
    if(screeningInfo.function != "dielectric" && screeningInfo.function != "polarizability" && screeningInfo.function != "inversedielectric" && screeningInfo.function != "exciton"){
        throw std::logic_error("'function' must be 'dielectric', 'polarizability', 'inversedielectric' or 'exciton'");
    }
    if(screeningInfo.Gs(0) < 0 || screeningInfo.Gs(1) < 0){
        throw std::invalid_argument("The indeces of the vectors must be zero or a positive integer.");
    }
    if(screeningInfo.ncell_aux < 1){
        throw std::invalid_argument("The number of points in the coarser BZ mesh in each direction, ncell_aux, has to be positive.");
    }
    if(screeningInfo.d < 0){
        throw std::invalid_argument("The thickness of the material must not be negative.");
    }
    if(screeningInfo.screeningMode != "2d" && screeningInfo.screeningMode != "q2d_legacy" && screeningInfo.screeningMode != "q2d_averaged" && screeningInfo.screeningMode != "q2d_atomic"){
        throw std::logic_error("'screening.mode' must be '2d', 'q2d_legacy', 'q2d_averaged' or 'q2d_atomic'");
    }
    if(screeningInfo.screeningMode == "q2d_legacy" && screeningInfo.d <= 0){
        throw std::invalid_argument("'thickness' must be positive when screening.mode = q2d_legacy.");
    }
    if(!std::isfinite(screeningInfo.zaverage_margin) || screeningInfo.zaverage_margin < 0){
        throw std::invalid_argument("'zaverage.margin' must be zero or positive.");
    }
    for(arma::uword i = 0; i < screeningInfo.zdecomposition_states.n_elem; ++i){
        if(screeningInfo.zdecomposition_states(i) < 1){
            throw std::invalid_argument("'zdecomposition.states' entries are 1-based exciton indices.");
        }
    }
    const bool zdecomposition = !screeningInfo.zdecomposition_states.is_empty();
    if(zdecomposition && screeningInfo.screeningMode != "q2d_atomic"){
        throw std::invalid_argument("'zdecomposition.states' is a q2d_atomic diagnostic; set screening.mode = q2d_atomic.");
    }
    if(zdecomposition && screeningInfo.function != "exciton"){
        throw std::invalid_argument("'zdecomposition.states' requires function = exciton.");
    }
    if((screeningInfo.decoupleHoppings || screeningInfo.decoupleLocalFields) && screeningInfo.screeningMode != "q2d_atomic"){
        throw std::invalid_argument("'decouple.hoppings' and 'decouple.localfields' require screening.mode = q2d_atomic.");
    }
    const bool formfactor = !screeningInfo.formfactor_file.empty();
    if(!formfactor && !std::isnan(screeningInfo.formfactor_ztol)){
        throw std::invalid_argument("'formfactor.ztol' needs 'formfactor.file'.");
    }
    if(formfactor){
        if(screeningInfo.screeningMode != "q2d_atomic" && screeningInfo.screeningMode != "q2d_averaged"){
            throw std::invalid_argument("'formfactor.file' requires screening.mode = q2d_atomic or q2d_averaged, not '" +
                                        screeningInfo.screeningMode + "'.");
        }
        if(std::isnan(screeningInfo.formfactor_ztol)){
            screeningInfo.formfactor_ztol = 0.01;
        }
        if(!std::isfinite(screeningInfo.formfactor_ztol) || screeningInfo.formfactor_ztol <= 0){
            throw std::invalid_argument("'formfactor.ztol' must be positive (Angstrom).");
        }
        // The q2d_averaged BSE contracts Wbar with plain 2D pair densities, which carry no
        // orbital form factor; mixing the two is not defined, so it is refused.
        if(screeningInfo.screeningMode == "q2d_averaged" && screeningInfo.function == "exciton"){
            throw std::invalid_argument("'formfactor.file' with q2d_averaged supports the dielectric functions only, "
                                        "not function = exciton; use q2d_atomic for the BSE.");
        }
        if(zdecomposition){
            throw std::invalid_argument("'zdecomposition.states' is not available with 'formfactor.file': "
                                        "it decomposes by atomic plane, the form factor works in channels.");
        }
    }
};

}
