//! \file ndpp.h
//! \brief Tallying with pre-integrated scattering and fission data from NDPP

#ifndef OPENMC_NDPP_H
#define OPENMC_NDPP_H

#include <cstdint>
#include <string>

#include "hdf5.h"

#include "openmc/memory.h"
#include "openmc/particle.h"
#include "openmc/vector.h"

namespace openmc {

class Tally;

//==============================================================================
// Constants
//==============================================================================

//! Major and minor version of the NDPP library format this code reads
constexpr int NDPP_VERSION_MAJOR {1};

//! Relative tolerance used when comparing group and cosine bin edges given on
//! tally filters to the edges the NDPP library was processed with
constexpr double NDPP_EDGE_RTOL {1.0e-6};

//==============================================================================
//! Angular representation of the pre-integrated scattering data
//==============================================================================

enum class NdppScatterFormat {
  LEGENDRE, //!< Legendre moments of the scattering cosine
  HISTOGRAM //!< Probabilities in equal-width bins of the scattering cosine
};

//==============================================================================
//! Pre-integrated outgoing group data for one reaction channel as a function of
//! incoming energy.
//!
//! At each incoming energy E[i] of the grid, only the outgoing groups from
//! g_min[i] to g_max[i] (inclusive) are stored, each with n_angle values
//! (Legendre moments or cosine bin probabilities). Values between incoming
//! energies are found by linear interpolation. Groups here are 0-based and
//! group 0 is the lowest energy group, the same order as the bins of an
//! EnergyoutFilter. A row with nothing stored has g_max < g_min.
//==============================================================================

class NdppMatrix {
public:
  //----------------------------------------------------------------------------
  // Constructors

  NdppMatrix() = default;

  //! Read a matrix from an NDPP library
  //
  //! \param[in] group HDF5 group holding the datasets
  //! \param[in] energy_name Name of the incoming energy dataset
  //! \param[in] name Name of the matrix; its bounds are read from the datasets
  //!   name + "_g_min" and name + "_g_max"
  //! \param[in] n_angle Number of angular values per outgoing group in the
  //!   library
  //! \param[in] n_keep Number of angular values per outgoing group to keep
  //!   (the lowest Legendre orders); all of them if not positive
  NdppMatrix(hid_t group, const std::string& energy_name,
    const std::string& name, int n_angle, int n_keep = 0);

  //----------------------------------------------------------------------------
  // Methods

  //! Add the data at an incoming energy into a group-by-angle buffer.
  //
  //! The data is interpolated linearly between the two grid points bracketing
  //! E and added, times weight, into buffer[g * n_out + a] for each stored
  //! outgoing group g and each angle a < n_out. Energies above the grid use
  //! the last row. Energies below the grid use the first row, unless
  //! threshold is true, in which case nothing is added (the data starts at a
  //! reaction threshold). This method does no allocation and no virtual
  //! dispatch, so it can run on a device as is.
  //
  //! \param[in] E Incoming energy in [eV]
  //! \param[in] weight Factor applied to every value added
  //! \param[in] threshold Whether energies below the grid get no data
  //! \param[in] n_out Number of angular values per group in the buffer
  //! \param[in] sum_angles If true, all n_angle values of a group are summed
  //!   into the single value buffer[g] (n_out must then be 1)
  //! \param[inout] buffer Group-by-angle buffer of size n_groups * n_out
  //! \param[inout] g_lo Lowest group touched in the buffer so far
  //! \param[inout] g_hi Highest group touched in the buffer so far
  void accumulate(double E, double weight, bool threshold, int n_out,
    bool sum_angles, double* buffer, int& g_lo, int& g_hi) const;

  //! Whether the matrix holds any data
  bool empty() const { return energy_.empty(); }

  //----------------------------------------------------------------------------
  // Data members

  vector<double> energy_;  //!< Incoming energies in [eV]
  vector<int> g_min_;      //!< Lowest stored outgoing group at each energy
  vector<int> g_max_;      //!< Highest stored outgoing group at each energy
  vector<int64_t> offset_; //!< Start of each energy's row in data_
  vector<double> data_;    //!< Stored values, flattened
  int n_angle_ {1};        //!< Number of angular values per outgoing group
};

//==============================================================================
//! NDPP data for one nuclide or thermal scattering table at the temperatures
//! loaded for the simulation
//==============================================================================

class NdppTable {
public:
  //----------------------------------------------------------------------------
  // Constructors

  //! Read the data of one library from an NDPP file
  //
  //! \param[in] group HDF5 group of the library
  //! \param[in] kTs Temperatures in [eV] that OpenMC loaded for the nuclide
  //!   or thermal scattering table
  //! \param[in] n_angle Number of angular values per outgoing group in the
  //!   library's scattering matrices
  //! \param[in] n_keep Number of angular values per outgoing group to keep
  //!   (the lowest Legendre orders); all of them if not positive
  NdppTable(
    hid_t group, const vector<double>& kTs, int n_angle, int n_keep = 0);

  //----------------------------------------------------------------------------
  // Methods

  //! Find the index into the temperature-dependent data for an event
  //
  //! \param[in] i_temp Temperature index OpenMC chose for the event's cross
  //!   sections, or a negative value if it chose none (windowed multipole)
  //! \param[in] kT Temperature of the event in [eV]
  //! \return Index into kTs_, elastic_ and the fission spectra
  int temperature_index(int i_temp, double kT) const;

  //----------------------------------------------------------------------------
  // Data members

  std::string name_; //!< Name of the library, e.g. "U235"

  //! Temperatures in [eV] of the data that was loaded
  vector<double> kTs_;

  //! For each temperature index OpenMC uses for the nuclide or thermal
  //! scattering table, the matching index into kTs_
  vector<int> temperature_map_;

  //! Normalized elastic scattering (the whole S(a,b) scattering for thermal
  //! scattering tables) at each temperature
  vector<NdppMatrix> elastic_;

  //! Inelastic scattering weighted by cross section only
  NdppMatrix inelastic_;

  //! Inelastic scattering weighted by cross section times neutron yield
  NdppMatrix nu_inelastic_;

  //! Total fission spectrum at each temperature (fissionable libraries only)
  vector<NdppMatrix> total_chi_;

  //! Prompt fission spectrum at each temperature (fissionable libraries only)
  vector<NdppMatrix> prompt_chi_;
};

//==============================================================================
// Global variables
//==============================================================================

namespace settings {

//! Path to the NDPP library given in tallies.xml; empty if none was given
extern std::string path_ndpp_library;

} // namespace settings

namespace data {

//! Outgoing group edges of the NDPP library in [eV], in increasing order
extern vector<double> ndpp_group_edges;

//! Angular representation of the NDPP scattering data
extern NdppScatterFormat ndpp_scatter_format;

//! Legendre order, or number of cosine bins, of the NDPP scattering data
extern int ndpp_order;

//! Number of angular values per outgoing group kept in memory: every cosine
//! bin, or the Legendre moments up to the highest order a tally uses; 0 if no
//! data has been read
extern int ndpp_n_angle;

//! NDPP data for each nuclide, indexed like data::nuclides
extern vector<unique_ptr<NdppTable>> ndpp_nuclides;

//! NDPP data for each thermal scattering table, indexed like
//! data::thermal_scatt
extern vector<unique_ptr<NdppTable>> ndpp_thermal;

} // namespace data

//==============================================================================
// Non-member functions
//==============================================================================

//! Whether a score is one of the scores computed from NDPP data
//
//! \param[in] score Score bin, e.g. SCORE_NDPP_SCATTER
//! \return Whether the score uses NDPP data
bool is_ndpp_score(int score);

//! Load the NDPP library and check every tally that uses it.
//
//! Does nothing if no tally has an NDPP score. Called at simulation
//! initialization, after the tallies' filters and scores are final.
void initialize_ndpp();

//! Score an NDPP score with a track-length or collision estimator
//
//! Adds the pre-integrated data of the nuclide (or of every nuclide in the
//! particle's material, if i_nuclide is -1) to every outgoing group and
//! angular bin of the tally at once.
//
//! \param[in] p Particle being tracked
//! \param[in] tally Tally to score to
//! \param[in] score_bin Score type, e.g. SCORE_NDPP_SCATTER
//! \param[in] score_index Score index in the tally results
//! \param[in] filter_index Filter combination index, with the outgoing energy
//!   and angular filter bins at 0
//! \param[in] filter_weight Product of the weights of the filter bins
//! \param[in] i_nuclide Nuclide to score, or -1 for the whole material
//! \param[in] atom_density Atom density of the nuclide in [atom/b-cm]
//! \param[in] flux Estimate of the flux
void score_ndpp_nonanalog(Particle& p, Tally& tally, int score_bin,
  int score_index, int64_t filter_index, double filter_weight, int i_nuclide,
  double atom_density, double flux);

//! Score an NDPP scattering score with an analog estimator
//
//! At a scattering event, adds the pre-integrated scattering data of the
//! nuclide that was hit, divided by its scattering cross section, so that each
//! scattering event contributes its expected outgoing distribution.
//
//! \param[in] p Particle being tracked
//! \param[in] tally Tally to score to
//! \param[in] score_bin Score type, e.g. SCORE_NDPP_SCATTER
//! \param[in] score_index Score index in the tally results
//! \param[in] filter_index Filter combination index, with the outgoing energy
//!   and angular filter bins at 0
//! \param[in] filter_weight Product of the weights of the filter bins
//! \param[in] weight Weight of the particle that scattered
void score_ndpp_analog(Particle& p, Tally& tally, int score_bin,
  int score_index, int64_t filter_index, double filter_weight, double weight);

//! Free the memory held by the NDPP data
void free_memory_ndpp();

} // namespace openmc

#endif // OPENMC_NDPP_H
