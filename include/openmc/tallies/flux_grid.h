#ifndef OPENMC_TALLIES_FLUX_GRID_H
#define OPENMC_TALLIES_FLUX_GRID_H

#include <cstdint>

#include "openmc/vector.h"

namespace openmc {

class Particle;
class Tally;

//==============================================================================
//! How reaction rates on a tally are scored
//==============================================================================

enum class FluxGridType {
  NONE,   //!< Score reaction rates directly at each event
  NUCLIDE //!< Accumulate a flux on the energy grid of each nuclide
};

//==============================================================================
//! Accumulates a "hat-function" flux on nuclide energy grids and contracts it
//! with cross sections into the results of a tally.
//!
//! Pointwise cross sections are linearly interpolated between the points of a
//! nuclide's energy grid. An event at energy E that falls between grid points
//! i and i+1 with interpolation factor f therefore contributes
//! w*phi*[(1-f)*sigma_i + f*sigma_{i+1}] to a reaction rate. Rather than
//! evaluating every reaction of every nuclide at each event, this class adds
//! w*phi*(1-f) to grid point i and w*phi*f to grid point i+1 of a flux array.
//! At the end of each batch, any reaction rate of the nuclide is recovered as
//! sum_i sigma_i * Phi_i, which equals what a direct tally would have scored
//! during that batch (up to round-off). The contracted rates are added to the
//! tally's VALUE results and the flux array is cleared, so batch statistics,
//! and therefore uncertainties, are the same as for a direct tally. Because
//! the contraction happens on each process before tally results are reduced,
//! only the (small) reaction rates are communicated, never the flux array.
//!
//! The result is exact as long as the cross section is a linear interpolation
//! on the nuclide's grid, which excludes windowed multipole data (rejected),
//! S(a,b) data and URR probability tables (for which the smooth cross sections
//! are used instead). Only neutrons contribute.
//!
//! The flux of each nuclide is held on that nuclide's own grid at each of its
//! loaded temperatures, and one flux array is kept for each combination of the
//! tally's filter bins. The layout is
//!
//!   values_[filter_index * n_bins_ + offset_[nuclide_block_[n] + t] + i]
//!
//! for tally nuclide n, temperature index t and grid point i.
//==============================================================================

class FluxGrid {
public:
  //----------------------------------------------------------------------------
  // Constructors

  //! Check that a tally can use a flux grid and allocate the flux array.
  //! Nuclear data must already be loaded and the tally's filters, nuclides,
  //! scores and estimator must be set.
  //
  //! \param[in] tally Tally that owns this flux grid
  explicit FluxGrid(const Tally& tally);

  //----------------------------------------------------------------------------
  // Methods

  //! Add the contribution of an event to the flux array. Thread safe.
  //
  //! \param[in] p Particle (its pre-collision energy and temperature are used)
  //! \param[in] filter_index Index of the tally filter bin combination
  //! \param[in] weight Flux estimate times filter weight
  void score(const Particle& p, int64_t filter_index, double weight);

  //! Contract the flux of the current batch with cross sections, add the
  //! results to the VALUE entries of the tally, and clear the flux array
  //
  //! \param[in,out] tally Tally that owns this flux grid
  void contract(Tally& tally);

  //! Clear the flux array
  void reset();

  //----------------------------------------------------------------------------
  // Accessors

  //! Number of grid points per filter bin combination
  int64_t n_bins() const { return n_bins_; }

private:
  //----------------------------------------------------------------------------
  // Types

  //! How a tally score is computed from the cross sections of a nuclide
  struct ScoreXS {
    enum class Kind {
      COLUMN,  //!< A column of Nuclide::xs_ (total, absorption, ...)
      SCATTER, //!< Total minus absorption, as for a direct 'scatter' score
      REACTION //!< The cross section of one reaction (MT number)
    } kind;
    int value; //!< Column of Nuclide::xs_ (COLUMN) or MT number (REACTION)
  };

  //----------------------------------------------------------------------------
  // Private methods

  //! Sum over a nuclide's grid of a score's cross section times the flux
  //
  //! \param[in] i_nuclide Index in data::nuclides
  //! \param[in] i_temp Temperature index of the nuclide
  //! \param[in] score Score to compute
  //! \param[in] phi Flux at each grid point of the nuclide at i_temp
  //! \return Unnormalized reaction rate
  double dot(
    int i_nuclide, int i_temp, const ScoreXS& score, const double* phi) const;

  //----------------------------------------------------------------------------
  // Data members

  int id_;                    //!< ID of the owning tally (for messages)
  vector<int> i_nuclides_;    //!< Indices in data::nuclides of tally nuclides
  vector<ScoreXS> scores_;    //!< One entry per tally score
  vector<int> nuclide_block_; //!< Index in offset_ of each nuclide's first temp
  vector<int64_t> offset_;    //!< First point of each (nuclide, temperature)
  int64_t n_bins_ {0};        //!< Grid points per filter bin combination
  int64_t n_filter_bins_ {0}; //!< Number of filter bin combinations
  vector<double> values_;     //!< Flux for each filter bin and grid point
  //! Whether each filter bin combination was scored to during this batch, so
  //! that contraction and clearing can skip the others
  vector<unsigned char> touched_;
};

} // namespace openmc
#endif // OPENMC_TALLIES_FLUX_GRID_H
