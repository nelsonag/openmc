#ifndef OPENMC_TALLIES_FILTER_NUCLIDE_GRID_H
#define OPENMC_TALLIES_FILTER_NUCLIDE_GRID_H

#include <string>

#include "openmc/tallies/filter.h"
#include "openmc/vector.h"

namespace openmc {

//==============================================================================
//! Accumulates a "hat-function" flux on the native energy grid of one or more
//! nuclides.
//!
//! Pointwise cross sections are linearly interpolated between the points of a
//! nuclide's energy grid. An event at energy E that falls between grid points
//! i and i+1 with interpolation factor f therefore contributes
//! w*phi*[(1-f)*sigma_i + f*sigma_{i+1}] to a reaction rate. This filter
//! scores w*phi*(1-f) to bin i and w*phi*f to bin i+1, so that any reaction
//! rate of that nuclide can be recovered after the simulation as
//! sum_i sigma_i * Phi_i. The result is identical to a direct tally of the
//! same reaction rate (up to round-off) as long as the cross section is a
//! linear interpolation on the grid, which excludes windowed multipole data,
//! S(a,b) data and URR probability tables.
//!
//! Bins are laid out as one block per (nuclide, temperature) pair, ordered by
//! nuclide and then by temperature index. Within a block, bins correspond to
//! the points of the nuclide's energy grid at that temperature, augmented with
//! any user-supplied group edges. Every group edge appears as two bins at the
//! same energy: the first receives contributions only from below the edge and
//! the second only from above, so that group-wise reaction rates can also be
//! recovered exactly.
//==============================================================================

class NuclideGridFilter : public Filter {
public:
  //----------------------------------------------------------------------------
  // Types

  //! Bins associated with one nuclide at one temperature
  struct Block {
    int i_nuclide;  //!< Index in data::nuclides
    int i_temp;     //!< Temperature index of the nuclide
    int64_t offset; //!< Index of the first bin of this block
    //! Energies of the (augmented) grid points, in eV
    vector<double> energy;
    //! Index of the nuclide grid point at or below each augmented point
    vector<int> parent;
    //! Position of each nuclide grid point within the augmented grid, as seen
    //! from the interval below it (left) and above it (right). The two differ
    //! when the point is a group edge and has been split in two so that bins
    //! never straddle a group edge. Empty when no group edges were given
    //! (identity mapping).
    vector<int> position_left;
    vector<int> position_right;
  };

  //----------------------------------------------------------------------------
  // Constructors, destructors

  ~NuclideGridFilter() = default;

  //----------------------------------------------------------------------------
  // Methods

  std::string type_str() const override { return "nuclidegrid"; }
  FilterType type() const override { return FilterType::NUCLIDE_GRID; }

  void from_xml(pugi::xml_node node) override;

  void get_all_bins(const Particle& p, TallyEstimator estimator,
    FilterMatch& match) const override;

  void to_statepoint(hid_t filter_group) const override;

  std::string text_label(int bin) const override;

  //----------------------------------------------------------------------------
  // Accessors

  const vector<std::string>& nuclides() const { return nuclides_; }
  const vector<double>& group_edges() const { return group_edges_; }

  //! Set the nuclides and group edges and build the bin structure. Nuclear
  //! data must already be loaded.
  void set_grid(
    const vector<std::string>& nuclides, const vector<double>& group_edges);

private:
  //----------------------------------------------------------------------------
  // Private methods

  //! Add the two hat-function bins for an event between nuclide grid points
  //! i_grid and i_grid+1 of a block
  void add_hat(const Block& block, int i_grid, double f, double E,
    double weight, FilterMatch& match) const;

  //----------------------------------------------------------------------------
  // Data members

  vector<std::string> nuclides_; //!< Names of nuclides
  vector<double> group_edges_;   //!< Extra energies inserted in the grids
  vector<Block> blocks_;         //!< One block per (nuclide, temperature)
  //! Index of the first block of each nuclide in blocks_
  vector<int> nuclide_block_;
};

} // namespace openmc
#endif // OPENMC_TALLIES_FILTER_NUCLIDE_GRID_H
