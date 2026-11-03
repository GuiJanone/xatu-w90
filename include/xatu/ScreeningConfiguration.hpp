#pragma once
#include <armadillo>
#include <limits>
#include "xatu/ConfigurationBase.hpp"

namespace xatu {

/**
 * ScreeningConfiguration is a specialization of ConfigurationBase to parse
 * dielectric function configuration files. 
 */
class ScreeningConfiguration : public ConfigurationBase{

    struct configuration {
        // Simulation label
        std::string label;
        // Number of unit cells in the calculation
        int ncell;
        // Number of valence bands included calculation.
        int nvbands = 0;
        // Number of conduction bands included calculation.
        int ncbands = 0;
        // Momentum to compute the dielectric function.
        arma::rowvec q = {0.2, 0., 0.};
        // Reduction factor of the BZ mesh. Defaults to 1.
        int submeshFactor = 1;
        // Pair of reciprocal vectors (G,G') to compute the reciprocal space dielectric function at
        arma::ivec Gs = {0, 0};
        // Pair of motif vectors (i,j) to compute the real space dielectric function at
        arma::ivec ts = {0, 0};
        // Number of Bravais lattice vectors to use in real space calculation
        int nLatticeVectors = 0;
        // Gc cutoff for the reciprocal lattice vectors
        double Gcutoff = 10.0;
        // Regularization distance
        double regularization = 0.0;
        // Compute dielectric function or polarizability or none
        std::string function = "dielectric";
        // Bool that is true/false when the dielectric function is/is not used
        bool isscreeningset = "false";
        // Bool that is true/false if the model is spinful/spinless
        bool spin = "true";
        // Number of k points in each direction for the auxiliary coarser BZ mesh
        int ncell_aux = 17;
        // Thickness of the 2D system
        double d = 0.0;
        // Is system isotropic
        bool isotropic = false;
        // Screening model: 2d, q2d_legacy, q2d_atomic or q2d_averaged
        std::string screeningMode = "2d";
        // Uniform-z averaging interval of q2d_atomic and q2d_averaged. By default it spans the
        // extreme atomic planes, widened on each side by 'zaverage.margin' (default 0);
        // 'zaverage.zmin' and 'zaverage.zmax' replace the bound on their side.
        double zaverage_zmin = std::numeric_limits<double>::quiet_NaN();
        double zaverage_zmax = std::numeric_limits<double>::quiet_NaN();
        double zaverage_margin = 0.0;
        // Optional q2d_atomic diagnostic: number of lowest exciton states whose BSE direct
        // term is decomposed into z-plane pairs. Explicit 1-based exciton indices;
        // empty means the diagnostic is disabled and nothing extra is computed.
        arma::ivec zdecomposition_states = {};
        // Optional q2d_atomic approximations, to compare with screening built from isolated
        // layers. Both need 'layer.split' or 'layer.zcuts' in the exciton file and leave the BSE bands untouched.
        // decouple.hoppings: polarizability from bands with every interlayer element of H(k)
        // and S(k) set to zero.
        bool decoupleHoppings = false;
        // decouple.localfields: the screening response is solved with the G != 0 Coulomb
        // coupling between planes of different layers removed; P and the bare
        // electron-hole interaction are unchanged.
        bool decoupleLocalFields = false;
        // Optional orbital form factor of q2d_atomic and q2d_averaged: the crystal2wannier --spread
        // sidecar with the second moments of every orbital density. Empty means point orbitals.
        std::string formfactor_file = "";
        // Orbitals of one plane whose rms z widths differ by less than this (Angstrom) share a
        // channel. NaN until read; 0.01 when formfactor.file is set without it.
        double formfactor_ztol = std::numeric_limits<double>::quiet_NaN();
    };

    public:
        configuration screeningInfo;
    
    public:
        ScreeningConfiguration();
        ScreeningConfiguration(std::string);
    
    private:
        virtual void parseContent();
        void checkContentCoherence();
};

}
