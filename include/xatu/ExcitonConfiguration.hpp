#pragma once
#define ARMA_MAX_ELEM 0x200000000ULL
#define ARMA_64BIT_WORD
#include <armadillo>
#include "xatu/ConfigurationBase.hpp"


namespace xatu {

/**
 * ExcitonConfiguration is a specialization of ConfigurationBase to parse
 * exciton configuration files. 
 */
class ExcitonConfiguration : public ConfigurationBase{

    struct configuration {
        // Simulation label
        std::string label;
        // Number of unit cells in the calculation
        int ncell;
        // Number of valence/conduction bands that are used in the exciton calculation.
        int nbands = 0;
        // Reduction factor of the BZ mesh. Defaults to 1.
        int submeshFactor = 1;
        // Specific bands that are used to compute the exciton spectrum.
        arma::ivec bands = {};
        // Center-of-mass momentum of the exciton.
        arma::rowvec Q = {0., 0., 0.};
        // Displacement vector of the center of the BZ mesh.
        arma::rowvec shift;
        // Cutoff to be used 
        // Real-space interaction cutoff, in units of |a1|; 0 means the default ncells/2.5.
        double cutoff = 0;
        // Bool true/false if Gcutoff was/was not found
        bool Gcutoff_found = false;
        // Dielectric constants
        arma::vec eps = {};
        // Constant dielectric tensor diag(eps_par, eps_par, eps_perp) of the direct-term Coulomb potential
        double epsPar = 1, epsPerp = 1;
        // Spinful model; sets the spin degeneracy of the ccoulomb screening when there is no screening file
        bool spin = true;
        // crystal2wannier --spread sidecar (as formfactor.file of the screening file): on-site Coulomb value
        std::string formfactorFile = "";
        // Screening length
        double r0;
        // Screening length
        double ry;
        // Screening length
        double rz;
        // Hubbard U
        arma::vec hubbardU = {};
        // Thickness of the 2D system
        double d;
        // Calculation mode (either 'realspace' or 'reciprocalspace')
        std::string mode = "realspace";
        // Flag to compute the exciton spectrum with exchange
        bool exchange = false;
        // Scissor cut to correct the bandgap
        double scissor = 0.0;
        // G cutoff for reciprocal vectors to use in reciprocal space calculation
        double Gc_ReciprocalVectors = 0.0;
        // Potential to use in direct term
        std::string potential = "keldysh";
        // Potential to use in exchange if active
        std::string exchangePotential = "keldysh";
        // Regularization distance
        double regularization = 0.0;
        // Percentage of norm of k0, where k0 is the k point in the BZ mesh closer to the origin, for regularization
        double percentage = 0.5;
        // Layer boundaries for layer projections: 1-based indices of the atomic planes, counted
        // from the lowest z, after which a new layer starts. Empty means no layer assignment.
        arma::uvec layerSplits = {};
        // Alternative to layerSplits: heights between atomic planes where a new layer starts.
        arma::vec layerZcuts = {};
        // File with the screening of a previous run (rpa only): read if it exists, else written.
        std::string screeningFile;
        // Photoluminescence (-x): detection axis, temperature (K), Lorentzian half width (eV),
        // numerical aperture, and energy window (emin emax npoints; empty: around the lowest exciton).
        arma::rowvec plDirection = {0., 0., 1.};
        double plTemperature = 4.0;
        double plBroadening = 0.005;
        double plNA = 0.0;
        arma::vec plEnergy = {};
        // Flag to compute exciton energy while taking into account the Self-Energy contribution
        bool selfenergy = false;
        // Potential to use in selfenergy term
        std::string selfenergyPotential = "keldysh";
        // Flag to set whether or not to use the Tamm-Dancoff approximation
        bool tammdancoff = true;
        // Flag to enable band tracking by spin continuity across k-points
        bool bandTracking = false;
        // Threshold for band tracking overlap ambiguity
        double bandTrackingThreshold = 0.1;
    };

    public:
        configuration excitonInfo;
        std::vector<std::string> supportedPotentials = {"keldysh", "coulomb", "rpa", "hubbard"};
    
    public:
        ExcitonConfiguration();
        ExcitonConfiguration(std::string);
    
    private:
        virtual void parseContent();
        void checkContentCoherence();
};

}