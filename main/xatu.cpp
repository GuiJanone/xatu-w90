#include <math.h>
#include <chrono>
#include <iomanip>
#include <tclap/CmdLine.h>
#include "xatu.hpp"


#ifndef constants
#define PI 3.141592653589793
#define ec 1.6021766E-19
#define eps0 8.8541878E-12
#endif

using namespace arma;
using namespace std::chrono;

int main(int argc, char* argv[]){

    auto start = high_resolution_clock::now();

    // Parse CLI arguments
    TCLAP::CmdLine cmd("Command line interface options of the Xatu binary. For a more detailed description, refer to the user guide or the API documentation.", ' ', "1.0");

    TCLAP::ValueArg<int>    statesArg("n", "states", "Specify number of exciton states to show.", false, 8, "No. states", cmd);
    TCLAP::ValueArg<double> energycutoff("t", "ecut", "Specify up to high energy to print excitons (eV).", false, 0.0, "En cutoff", cmd);
    TCLAP::ValueArg<int>    precisionArg("p", "precision", "Desired energy precision. Used to compute degeneracies.", false, 6, "No. decimals", cmd);
    TCLAP::SwitchArg        spinArg("s", "spin", "Compute exciton spin and write it to file.", cmd, false);
    TCLAP::SwitchArg        layersArg("l", "layers", "Compute the joint electron-hole layer probabilities and write them to file. Needs layer.split or layer.zcuts in the exciton file.", cmd, false);
    TCLAP::ValueArg<int>    dftArg("d", "dft", "Indicates that the system file is a .outp CRYSTAL file.", false, -1, "No. Fock matrices", cmd);
    TCLAP::ValueArg<int>    w90Arg("w", "w90", "Indicates that the system file is a tb.dat Wannier90 file.", false, -1, "No. electrons  ", cmd);
    TCLAP::SwitchArg        absorptionArg("a", "absorption", "Computes the absorption spectrum.", cmd, false);
    TCLAP::SwitchArg        plArg("x", "pl", "Compute the photoluminescence of the Q = 0 excitons of a 2D crystal: spectrum in <label>.pl, radiative rates in <label>.pl_states (or in <label>.h5 with -H). Settings in the pl.* keys of the exciton file.", cmd, false);
    TCLAP::ValueArg<std::string> formatArg("f", "format", "Format of the input system file.", false, "model", "model or hdf5", cmd);
    TCLAP::SwitchArg        selfenergyprint("i", "printSelfEnergy", "Prints the contribution of self energy to the single-particle bands.", cmd, false);

    TCLAP::AnyOf         outputOptions;
    TCLAP::SwitchArg     energyArg("e", "energy", "Write energies.", false);
    TCLAP::SwitchArg     eigenstatesArg("c", "eigenstates", "Write eigenstates.", false);
    TCLAP::SwitchArg     reciprocalArg("k", "kwf", "Write reciprocal wavefunction.", false);
    TCLAP::MultiArg<int> realspaceArg("r", "rswf", "Write real-space wavefunction.", false, "Atom index, [no. unit cells]");
    TCLAP::SwitchArg     hdf5Arg("H", "hdf5", "Write the outputs to the compressed HDF5 archive <label>.h5 instead of text files. Energies are always stored; -c, -k, -r and -s add the states, k w.f., real-space w.f. and spin.", false);
    outputOptions.add(energyArg).add(eigenstatesArg).add(reciprocalArg).add(realspaceArg).add(hdf5Arg);
    cmd.add(outputOptions);
    TCLAP::ValueArg<int> compressionArg("", "compression", "gzip level (0-9) of the HDF5 archive (-H).", false, 4, "level", cmd);
    TCLAP::SwitchArg outputArg("o", "output", "Write to file information about the excitons.", cmd, false);

    std::vector<std::string> methods = {"diag", "davidson", "sparse", "zheevr", "zheevr_lapack"};
    TCLAP::ValuesConstraint<std::string> allowedMethods(methods);
    TCLAP::ValueArg<std::string> methodArg("m", "method", "Method to solve the Bethe-Salpeter equation.", false, "diag", &allowedMethods, cmd);
    TCLAP::ValueArg<std::string> bandsArg("b", "bands", "Computes the bands of the system on the specified kpoints.", false, "kpoints.txt", "Filename", cmd);
    TCLAP::ValueArg<std::string> screeningArg("z", "screening", "Provides input parameters for computing the screening.", false, "model.screening", "Filename", cmd);
    TCLAP::SwitchArg bandTrackingArg("", "bandtrack", "Enable band tracking by spin continuity when computing bands.", cmd, false);
    TCLAP::ValueArg<double> bandTrackingThresholdArg("", "bandtrackthreshold", "Overlap ambiguity threshold for band tracking (default: 0.1).", false, 0.1, "threshold", cmd);
    
    TCLAP::UnlabeledValueArg<std::string> systemArg("systemfile", "System file", true, "system.txt", "filename", cmd);
    TCLAP::UnlabeledValueArg<std::string> excitonArg("excitonfile", "Exciton file", false, "exciton.txt", "filename", cmd);
    cmd.parse(argc, argv);

    // Extract information from parsed CLI options
    int nstatest        = statesArg.getValue();
    if(nstatest < 0){
        throw std::invalid_argument("-n cannot be a negative ammount");
    }
    uint64_t nstates = static_cast<uint64_t>(nstatest);
    double encut       = energycutoff.getValue();
    int ncells         = dftArg.getValue();
    int electronNum    = w90Arg.getValue();
    int decimals       = precisionArg.getValue();
    std::string method = methodArg.getValue();
    std::vector<int> rsInfo = realspaceArg.getValue();
    std::string format = formatArg.getValue();
    if(hdf5Arg.isSet()){
        #ifndef ARMA_USE_HDF5
        throw std::invalid_argument("-H requires Xatu built with HDF5 support ('make build HDF5=1', 'make xatu HDF5=1')");
        #endif
        if(compressionArg.getValue() < 0 || compressionArg.getValue() > 9){
            throw std::invalid_argument("--compression must be between 0 and 9");
        }
    }
    int holeIndex = 0, ncellsRSWF = 8;
    if (rsInfo.size() == 1){
        holeIndex = rsInfo[0];
    }
    else if(rsInfo.size() == 2){
        holeIndex  = rsInfo[0];
        ncellsRSWF = rsInfo[1];
    }
    else if(rsInfo.size() > 2){
        throw std::invalid_argument("-r takes at most two values, holeIndex and ncells");
    }

    if(hdf5Arg.isSet()){
        #ifndef ARMA_USE_HDF5
        throw std::invalid_argument("-H requires Xatu built with HDF5 support ('make build HDF5=1', 'make xatu HDF5=1')");
        #endif
        if(compressionArg.getValue() < 0 || compressionArg.getValue() > 9){
            throw std::invalid_argument("--compression must be between 0 and 9");
        }
    }

    std::string systemfile  = systemArg.getValue();
    std::string excitonfile = excitonArg.getValue();
    std::string kpointsfile = bandsArg.getValue();
    std::string screeningfile = screeningArg.getValue();
    // Init. configurations
    std::unique_ptr<xatu::SystemConfiguration> systemConfig;
    std::unique_ptr<xatu::ExcitonConfiguration> excitonConfig;
    std::unique_ptr<xatu::ScreeningConfiguration> screeningConfig;

    if (dftArg.isSet()){
        systemConfig.reset(new xatu::CRYSTALConfiguration(systemfile, ncells));
    } else if (w90Arg.isSet()){
        cout << "Parsing w90 file..." << std::endl;
        systemConfig.reset(new xatu::Wannier90Configuration(systemfile, electronNum));
        cout << "Parsed Wannier90 _tb.out" << std::endl;
    }
    else{
        if (format == "hdf5"){
            systemConfig.reset(new xatu::HDF5Configuration(systemfile));
        }
        else if (format == "model"){
            systemConfig.reset(new xatu::SystemConfiguration(systemfile));
        }
        else{
            throw std::invalid_argument("Format not recognized. Use 'model' or 'hdf5'.");
        }
    }

    // If bands flag is present, compute bands and exit.
    // Otherwise, init. exciton configuration.
    if (bandsArg.isSet()) {
        xatu::SystemTB system = xatu::SystemTB(*systemConfig);
        system.setAU(dftArg.isSet());
        
        bool bandTracking = excitonConfig ? excitonConfig->excitonInfo.bandTracking : bandTrackingArg.isSet();
        double spinTol = excitonConfig ? excitonConfig->excitonInfo.bandTrackingThreshold : bandTrackingThresholdArg.getValue();
        
        system.solveBands(kpointsfile, bandTracking, spinTol);
        return 0;
    } else if (screeningArg.isSet() && !excitonArg.isSet()){
        throw std::invalid_argument("For screening, both screening and exciton files must be provided.");
    } else if (!screeningArg.isSet() && excitonArg.isSet()) {
        if (!excitonArg.isSet()){
            throw std::invalid_argument("Must provide exciton file.");
        }

        excitonConfig.reset(new xatu::ExcitonConfiguration(excitonfile));

    } else {
        screeningConfig.reset(new xatu::ScreeningConfiguration(screeningfile));
        excitonConfig.reset(new xatu::ExcitonConfiguration(excitonfile));
    }

    // screening.file: screening read from a previous run if the file exists, written after BShamiltonian if not
    const std::string screeningFile = excitonConfig->excitonInfo.screeningFile;
    bool screeningLoaded = false;
    if (!screeningFile.empty() && (!screeningArg.isSet() || screeningConfig->screeningInfo.function != "exciton" ||
                                   excitonConfig->excitonInfo.potential != "rpa" || excitonConfig->excitonInfo.mode != "reciprocalspace")) {
        throw std::invalid_argument("screening.file needs the rpa potential in reciprocal space and -z with function exciton.");
    }

    // -------------------------- Main body ---------------------------

    xatu::printHeader();

    cout << "+---------------------------------------------------------------------------+" << endl;
    cout << "|                                  Parameters                               |" << endl;
    cout << "+---------------------------------------------------------------------------+" << endl;

    xatu::ExcitonTB bulkExciton = xatu::ExcitonTB(*systemConfig, *excitonConfig);
    bulkExciton.setMode(excitonConfig->excitonInfo.mode);
    bulkExciton.system->setAU(dftArg.isSet());

    if (screeningArg.isSet()){
        bulkExciton.initializeScreeningAttributes(*screeningConfig,excitonConfig->excitonInfo.mode);
    }

    bulkExciton.verifypotential();

    // Show and check the layer assignment now rather than after the BSE is solved
    if (layersArg.isSet() || !bulkExciton.layerSplits().is_empty()){
        bulkExciton.printLayers();
    }

    cout << std::left << std::setw(30) << "System configuration file: " << std::setw(10) << systemfile << endl;
    cout << std::left << std::setw(30) << "Exciton configuration file: " << std::setw(10) << excitonfile << endl;
    if (screeningArg.isSet()){
        cout << std::left << std::setw(30) << "Screening configuration file: " << std::setw(10) << screeningfile << "\n" << endl;
    } else {
        cout << std::left << std::setw(30) << "Screening configuration file: " << std::setw(10) << "Not provided.\n" << endl;
    }

    bulkExciton.printInformation();
    
    cout << "+---------------------------------------------------------------------------+" << endl;
    cout << "|                                Initialization                             |" << endl;
    cout << "+---------------------------------------------------------------------------+" << endl;

    if(excitonConfig->excitonInfo.submeshFactor != 1){
        bulkExciton.system->reducedBrillouinZoneMesh(excitonConfig->excitonInfo.ncell, excitonConfig->excitonInfo.submeshFactor);   
    }
    else{
        bulkExciton.brillouinZoneMesh(excitonConfig->excitonInfo.ncell);
    }

    if(!excitonConfig->excitonInfo.shift.is_empty()){
        bulkExciton.system->shiftBZ(excitonConfig->excitonInfo.shift);
    }


    bulkExciton.initializeHamiltonian();

    if (screeningArg.isSet()) {
        bulkExciton.printScreeningSummary();
    }

    // If screening flag is present, computes the static dielectric function first
    if(screeningArg.isSet()){

        const std::string screeningMode = screeningConfig->screeningInfo.screeningMode;
        const std::string screeningFunction = screeningConfig->screeningInfo.function;
        std::string output = excitonConfig->excitonInfo.label;
        arma::mat q_points(1, 3, arma::fill::zeros);
        q_points.row(0) = screeningConfig->screeningInfo.q;
        const bool legacyQ2D = screeningMode == "q2d_legacy";

        if (screeningMode == "2d" || legacyQ2D) {
            if (screeningFunction == "polarizability" && !legacyQ2D) {
                if (bulkExciton.mode == "reciprocalspace")
                {
                    bulkExciton.writeBZtofile();
                }

                bulkExciton.PolarizabilityMesh();

                return 0;
            }
            else if (screeningFunction == "dielectric") {
                bulkExciton.compute_2D_DielectricMatrix(q_points);
                bulkExciton.writeDielectricMatrix(output + "_epsilon.dat");
                bulkExciton.printLoadedScreeningSummary();

                return 0;
            }
            else if (screeningFunction == "inversedielectric") {
                std::cout << "Proceeding with computation of the inverse of a dielectric matrix...\n" << std::endl;

                bulkExciton.compute_2D_DielectricMatrix(q_points);
                bulkExciton.invertDielectricMatrix();
                bulkExciton.writeInverseDielectricMatrix(output + "_invepsilon.dat");
                bulkExciton.printLoadedScreeningSummary();

                return 0;
            }
            else if (screeningFunction == "polarizability") {
                bulkExciton.compute_2D_DielectricMatrix(q_points);
                bulkExciton.writePolarizabilityMatrix(output + "_polarizability.dat");
                bulkExciton.printLoadedScreeningSummary();

                return 0;
            }
        }
        else if (screeningMode == "q2d_averaged") {
            if (screeningFunction == "dielectric") {
                bulkExciton.computeAveragedDielectricMatrix(q_points);
                bulkExciton.writeDielectricMatrix(output + "_epsilon.dat");
                bulkExciton.printLoadedScreeningSummary();

                return 0;
            }
            else if (screeningFunction == "inversedielectric") {
                std::cout << "Proceeding with computation of the inverse of a dielectric matrix...\n" << std::endl;

                bulkExciton.computeAveragedDielectricMatrix(q_points);
                bulkExciton.invertDielectricMatrix();
                bulkExciton.writeInverseDielectricMatrix(output + "_invepsilon.dat");
                bulkExciton.printLoadedScreeningSummary();

                return 0;
            }
            else if (screeningFunction == "polarizability") {
                throw std::invalid_argument("function = polarizability is not supported for screening.mode = q2d_averaged.");
            }
        }
        else if (screeningMode == "q2d_atomic") {
            if (screeningFunction != "exciton") {
                bulkExciton.computeAtomicScreening(q_points);
                bulkExciton.writeAtomicScreening(output + "_q2d_atomic.dat");
                bulkExciton.printLoadedScreeningSummary();
                return 0;
            }
        }
        else {
            throw std::invalid_argument("screening.mode not recognized.");
        }

        if (screeningFunction == "exciton"){
            if (bulkExciton.mode == "reciprocalspace")
            {
                bulkExciton.writeBZtofile();
            }

            if (!screeningFile.empty()) {
                screeningLoaded = bulkExciton.loadScreening(screeningFile);
                if (screeningLoaded && screeningMode != "q2d_atomic") {
                    bulkExciton.printLoadedScreeningSummary();
                }
            }

            if (screeningMode != "q2d_atomic" && !screeningLoaded) {
                std::cout << "Proceeding with computation of the permittivity matrix..." << std::endl;
                if (screeningMode == "q2d_averaged") {
                    bulkExciton.computeAveragedDielectricMatrix(bulkExciton.system->meshBZ);
                }
                else {
                    bulkExciton.compute_2D_DielectricMatrix();
                }
                bulkExciton.invertDielectricMatrix();
                std::string filename_dielectric = excitonConfig->excitonInfo.label;
                bulkExciton.writeInverseDielectricMatrix(filename_dielectric + "_invepsilon.dat");
                bulkExciton.printLoadedScreeningSummary();
            }

        } else {
            std::cout << "\nThe value '" + screeningFunction + "' assigned to 'function' not recognized. Terminating program.\n" << std::endl;
            return 0;
        }
    }

    bulkExciton.BShamiltonian();
    // -n 0, or more states than the BSE has, means every state (TDA; the full BSE handles -n 0 itself)
    if (bulkExciton.TDA && (nstates == 0 || (arma::uword)nstates > bulkExciton.HBS.n_rows)) {
        if (method == "davidson" || method == "sparse") {
            throw std::invalid_argument("All states (-n 0 or -n above the BSE dimension) need -m diag or -m zheevr.");
        }
        nstates = bulkExciton.HBS.n_rows;
    }
    if (!screeningFile.empty() && !screeningLoaded) {
        bulkExciton.saveScreening(screeningFile);
    }
    // Before diagonalization, if encut is set and method is not "diag":
    // Warn the user and treat nstates as an upper bound
    int nstates_print = nstates;
    if(encut != 0.0 && method != "diag"){
        std::cout << "Note: with method='" << method << "', -t sets an energy "
        << "filter on the already-computed " << nstates 
        << " states. To guarantee all states below " << encut 
        << " eV are captured, ensure -n is set large enough." << std::endl;
    }
    auto results = bulkExciton.diagonalize(method, nstates);
    
    // After diagonalization:
    if(encut != 0.0){
        int offset = results->resonantOffset();
        // For TDA: offset=0, navail=eigval.n_elem (all states are resonant)
        // For full BSE: offset=nstates or excitonbasisdim, navail=remaining positive states
        int navail = (int)results->eigval.n_elem - offset;
        
        if(navail <= 0){
            std::cerr << "Warning: no resonant states available." << std::endl;
        }
        else{
            arma::vec resonant_eigval = results->eigval.subvec(
                offset, results->eigval.n_elem - 1);
            
            arma::uvec below = arma::find(resonant_eigval <= encut);
            
            if(below.n_elem == 0){
                std::cerr << "Warning: no states found below encut=" << encut
                << " eV. Printing all " << navail
                << " available states." << std::endl;
                nstates_print = navail;
            }
            else{
                nstates_print = (int)below.n_elem;
                std::cout << "encut=" << encut << " eV: printing "
                << nstates_print << " states." << std::endl;
                
                if(resonant_eigval(navail - 1) <= encut){
                    std::cerr << "Warning: all " << navail
                    << " computed states are below encut=" << encut
                    << " eV. Increase -n to capture more states."
                    << std::endl;
                }
            }
        }
    }
    if(nstates == 0 && encut == 0.0){
        nstates_print = (int)results->eigval.n_elem - results->resonantOffset();
    }
    
    cout << "+---------------------------------------------------------------------------+" << endl;
    cout << "|                                    Results                                |" << endl;
    cout << "+---------------------------------------------------------------------------+" << endl;
    xatu::printEnergies(results, nstates_print, decimals);

    cout << "+---------------------------------------------------------------------------+" << endl;
    cout << "|                                    Output                                 |" << endl;
    cout << "+---------------------------------------------------------------------------+" << endl;

    std::string output = excitonConfig->excitonInfo.label;

    // Optional q2d_atomic diagnostic: z-plane-pair decomposition of the BSE direct term.
    // Read-only; the exciton spectrum and every other output above are untouched.
    if (bulkExciton.atomicZDecompositionRequested()){
        bulkExciton.computeAtomicZDecomposition(results->eigval, results->eigvec);
        std::string filename_zdec = output + "_zdecomposition.dat";
        std::cout << "Writing z-plane decomposition to file: " << filename_zdec << std::endl;
        bulkExciton.writeAtomicZDecomposition(filename_zdec);
    }

    // --------------------------- Output ---------------------------
    bool writeHDF5 = hdf5Arg.isSet();

    std::unique_ptr<xatu::PLResult> pl;
    if (plArg.isSet() && !bulkExciton.TDA){
        std::cout << "Warning: -x is implemented in the Tamm-Dancoff approximation only. Skipping the photoluminescence." << std::endl;
    }
    else if (plArg.isSet()){
        if (bulkExciton.system->ndim != 2 || arma::norm(bulkExciton.Q) > 1E-10){
            std::cout << "Warning: -x needs a 2D crystal and Q = 0 excitons (a 3D crystal forms polaritons instead of "
                         "decaying radiatively). Skipping the photoluminescence." << std::endl;
        }
        else {
            const auto& info = excitonConfig->excitonInfo;
            pl = std::make_unique<xatu::PLResult>(results->photoluminescence(
                     {info.plDirection, info.plTemperature, info.plBroadening, info.plNA, info.plEnergy}));
            if (results->eigval.n_elem < bulkExciton.excitonbasisdim){
                std::printf("Photoluminescence from the lowest %d of %d BSE states: valid below %.4f eV.\n",
                            (int)results->eigval.n_elem, (int)bulkExciton.excitonbasisdim, results->eigval.max());
            }
        }
    }

    if(writeHDF5){
        xatu::HDF5ExportOptions h5options;
        h5options.filename    = output + ".h5";
        h5options.nstates     = nstates_print;
        h5options.writeStates = eigenstatesArg.isSet();
        h5options.writeKWF    = reciprocalArg.isSet();
        h5options.writeRSWF   = realspaceArg.isSet();
        h5options.writeSpin   = spinArg.isSet();
        h5options.holeIndex   = holeIndex;
        h5options.ncellsRSWF  = ncellsRSWF;
        h5options.compression = compressionArg.getValue();
        h5options.precision   = decimals;
        h5options.photoluminescence = pl.get();
        h5options.method      = method;
        h5options.energyCutoff = encut;
        h5options.systemFile  = systemArg.getValue();
        h5options.excitonFile = excitonArg.getValue();
        for(int i = 0; i < argc; i++){
            h5options.commandLine += (i ? " " : "") + std::string(argv[i]);
        }

        std::cout << "Writing HDF5 archive: " << h5options.filename << std::endl;
        xatu::writeExcitonHDF5(bulkExciton, *results, *excitonConfig, h5options);
    }

    bool writeEigvals = energyArg.isSet() && !writeHDF5;
    if(writeEigvals){
        std::string filename_en = output + ".eigval";
        FILE* textfile_en = fopen(filename_en.c_str(), "w");

        std::cout << "Writing eigvals to file: " << filename_en << std::endl;
        fprintf(textfile_en, "%d\n", excitonConfig->excitonInfo.ncell);
        results->writeEigenvalues(textfile_en, nstates_print);

        fclose(textfile_en);
    }
    
    bool writeSelfEnergy = selfenergyprint.isSet();
    if (writeSelfEnergy){
        std::string filename_selfen = output + ".selfenergy";
        FILE* textfile_selfen = fopen(filename_selfen.c_str(), "w");
        
        std::cout << "Writing self energy to file: " << filename_selfen << std::endl;
        
        bulkExciton.writeBandSelfEnergy(textfile_selfen);
        
        fclose(textfile_selfen);
    }
    
    bool writeStates = eigenstatesArg.isSet() && !writeHDF5;
    if(writeStates){
        std::string filename_st = output + ".states";
        FILE* textfile_st = fopen(filename_st.c_str(), "w");

        std::cout << "Writing states to file: " << filename_st << std::endl;
        results->writeStates(textfile_st, nstates_print);

        fclose(textfile_st);
    }
    
    bool writeWF = reciprocalArg.isSet() && !writeHDF5;
    if(writeWF){
        std::string filename_kwf = output + ".kwf";
        FILE* textfile_kwf = fopen(filename_kwf.c_str(), "w");
        std::cout << "Writing k w.f. to file: " << filename_kwf << std::endl;
        for(uint64_t stateindex = 0; stateindex < nstates_print; stateindex++){
            if(excitonConfig->excitonInfo.submeshFactor != 1)
                results->writeReciprocalAmplitude(stateindex, textfile_kwf);
            else
                results->writeExtendedReciprocalAmplitude(stateindex, textfile_kwf);
        }
        fclose(textfile_kwf);
    }
    
    bool writeRSWF = realspaceArg.isSet() && !writeHDF5;
    if(writeRSWF){
        std::string filename_rswf = output + ".rswf";
        FILE* textfile_rswf = fopen(filename_rswf.c_str(), "w");
        std::cout << "Writing real space w.f. to file: " << filename_rswf << std::endl;
        arma::rowvec holeCell = {0., 0., 0.};
        
        for(uint64_t stateindex = 0; stateindex < (uint64_t)nstates_print; stateindex++){
            std::cout << "Writing state " << stateindex + 1 
            << " out of " << nstates_print << std::endl;
            results->writeRealspaceAmplitude(stateindex, holeIndex, holeCell, 
                                             textfile_rswf, ncellsRSWF);
        }
        fclose(textfile_rswf);
    }

    bool writeAbs = absorptionArg.isSet();
    if(writeAbs){
        std::cout << "Writing absorption spectrum to file... " << std::endl;
        results->writeAbsorptionSpectrum();
    }

    if (pl && !writeHDF5){
        std::string filename_pl = output + ".pl", filename_states = output + ".pl_states";
        FILE* textfile_pl = fopen(filename_pl.c_str(), "w");
        FILE* textfile_states = fopen(filename_states.c_str(), "w");

        std::cout << "Writing photoluminescence to files: " << filename_pl << ", " << filename_states << std::endl;
        results->writePhotoluminescence(*pl, textfile_pl, textfile_states);

        fclose(textfile_pl);
        fclose(textfile_states);
    }

    bool writeSpin = spinArg.isSet() && !writeHDF5;
    if(writeSpin){
        std::string filename_spin = output + ".spin";
        FILE* textfile_spin = fopen(filename_spin.c_str(), "w");

        std::cout << "Writing excitons spin fo file: " << filename_spin << std::endl;
        results->writeSpin(nstates_print, textfile_spin);
    }

    bool writeLayers = layersArg.isSet();
    if(writeLayers && !bulkExciton.TDA){
        std::cout << "Warning: the layer character is implemented in the Tamm-Dancoff approximation only. Skipping it." << std::endl;
    }
    else if(writeLayers){
        std::string filename_layers = output + ".layers";
        FILE* textfile_layers = fopen(filename_layers.c_str(), "w");

        std::cout << "Writing layer character to file: " << filename_layers << std::endl;
        results->writeLayerCharacter(nstates_print, textfile_layers);

        fclose(textfile_layers);
    }

    auto stop = high_resolution_clock::now();
    auto duration = duration_cast<milliseconds>(stop - start);
    std::cout << "Elapsed time: " << duration.count()/1000.0 << " s" << std::endl;

    return 0;
};
