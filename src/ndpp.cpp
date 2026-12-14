#include "openmc/ndpp.h"

#include <algorithm> // for max, min
#include <atomic>
#include <cmath> // for abs
#include <cstdint>
#include <cstring> // for memcpy
#include <mutex>

#include <fmt/core.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "openmc/array.h"
#include "openmc/constants.h"
#include "openmc/error.h"
#include "openmc/hdf5_interface.h"
#include "openmc/material.h"
#include "openmc/nuclide.h"
#include "openmc/particle_data.h"
#include "openmc/reaction_product.h"
#include "openmc/search.h"
#include "openmc/settings.h"
#include "openmc/tallies/filter.h"
#include "openmc/tallies/filter_energy.h"
#include "openmc/tallies/filter_legendre.h"
#include "openmc/tallies/filter_mu.h"
#include "openmc/tallies/tally.h"
#include "openmc/thermal.h"

namespace openmc {

//==============================================================================
// Global variables
//==============================================================================

namespace settings {
std::string path_ndpp_library;
double ndpp_deferred_memory {4000.0};
} // namespace settings

namespace data {
vector<double> ndpp_group_edges;
NdppScatterFormat ndpp_scatter_format {NdppScatterFormat::LEGENDRE};
int ndpp_order {0};
int ndpp_n_angle {0};
vector<unique_ptr<NdppTable>> ndpp_nuclides;
vector<unique_ptr<NdppTable>> ndpp_thermal;
vector<NdppMatrix*> ndpp_matrices;
} // namespace data

//==============================================================================
// NdppMatrix implementation
//==============================================================================

NdppMatrix::NdppMatrix(hid_t group, const std::string& energy_name,
  const std::string& name, int n_angle, int n_keep)
  : n_angle_ {n_keep > 0 ? std::min(n_keep, n_angle) : n_angle}
{
  read_dataset(group, energy_name.c_str(), energy_);
  read_dataset(group, (name + "_g_min").c_str(), g_min_);
  read_dataset(group, (name + "_g_max").c_str(), g_max_);
  read_dataset(group, name.c_str(), data_);

  auto n = energy_.size();
  if (g_min_.size() != n || g_max_.size() != n) {
    fatal_error(fmt::format("The bounds of NDPP dataset '{}' do not match the "
                            "length of its incoming energy grid '{}'.",
      name, energy_name));
  }

  // The library stores 1-based groups with both bounds 0 at energies that
  // store nothing. Convert to 0-based groups, with g_max < g_min marking an
  // empty row, and find where each row starts in the flattened data.
  offset_.resize(n);
  int64_t offset = 0;
  for (std::size_t i = 0; i < n; ++i) {
    offset_[i] = offset;
    if (g_min_[i] == 0 && g_max_[i] == 0) {
      g_min_[i] = 0;
      g_max_[i] = -1;
    } else {
      --g_min_[i];
      --g_max_[i];
      offset += static_cast<int64_t>(g_max_[i] - g_min_[i] + 1) * n_angle_;
    }
  }
  if (offset * n_angle != static_cast<int64_t>(data_.size()) * n_angle_) {
    fatal_error(fmt::format("NDPP dataset '{}' has {} values, but its bounds "
                            "describe {} values.",
      name, data_.size(), offset / n_angle_ * n_angle));
  }

  // Keep only the first n_angle_ values of each group (the Legendre orders
  // that tallies use), packing them in place
  if (n_angle_ < n_angle) {
    int64_t n_values = offset / n_angle_;
    for (int64_t k = 0; k < n_values; ++k) {
      for (int a = 0; a < n_angle_; ++a)
        data_[k * n_angle_ + a] = data_[k * n_angle + a];
    }
    data_.resize(offset);
    data_.shrink_to_fit();
  }
}

bool NdppMatrix::locate(double E, bool threshold, std::size_t& i, double& f,
  int i_temp, int i_grid) const
{
  auto n = energy_.size();
  if (n == 0)
    return false;
  if (E <= energy_.front()) {
    // Below a threshold, the reaction does not occur (its data at the first
    // grid point is zero by construction anyway)
    if (threshold)
      return false;
    i = 0;
    f = 0.0;
    return true;
  } else if (E >= energy_.back()) {
    i = n - 1;
    f = 0.0;
    return true;
  }

  // The interval is the last grid point below E, as lower_bound_index gives
  auto first = energy_.begin();
  auto last = energy_.end();
  if (i_temp >= 0 && i_temp < grid_map_.size() && i_grid >= 0) {
    // E lies in the nuclide's grid interval i_grid, so the matrix interval
    // lies between the matrix points at or below the interval's two ends.
    // Check that E is within the points found before narrowing the search,
    // since the nuclide's grid index may not be for this energy.
    const auto& map = grid_map_[i_temp];
    if (i_grid + 1 < map.size()) {
      std::size_t lo = map[i_grid];
      std::size_t hi = std::min<std::size_t>(map[i_grid + 1] + 1, n - 1);
      if (energy_[lo] < E && E <= energy_[hi]) {
        first = energy_.begin() + lo;
        last = energy_.begin() + hi + 1;
      }
    }
  }
  i = std::lower_bound(first, last, E) - energy_.begin() - 1;
  f = (E - energy_[i]) / (energy_[i + 1] - energy_[i]);
  return true;
}

void NdppMatrix::map_grid(int i_temp, const vector<double>& grid)
{
  if (empty())
    return;
  if (grid_map_.size() <= i_temp)
    grid_map_.resize(i_temp + 1);
  auto& map = grid_map_[i_temp];
  map.resize(grid.size());

  // Both grids are sorted, so walk them together
  int n = energy_.size();
  int k = 0;
  for (std::size_t j = 0; j < grid.size(); ++j) {
    while (k + 1 < n && energy_[k + 1] <= grid[j])
      ++k;
    map[j] = k;
  }
}

//==============================================================================
// NdppTable implementation
//==============================================================================

NdppTable::NdppTable(
  hid_t group, const vector<double>& kTs, int n_angle, int n_keep)
{
  name_ = object_name(group).substr(1);

  // Read the temperatures available in the library
  hid_t kT_group = open_group(group, "kTs");
  vector<std::string> names = dataset_names(kT_group);
  vector<double> available(names.size());
  for (std::size_t i = 0; i < names.size(); ++i) {
    read_dataset(kT_group, names[i].c_str(), available[i]);
  }
  close_group(kT_group);
  if (available.empty()) {
    fatal_error(
      fmt::format("NDPP library '{}' does not hold any temperatures.", name_));
  }

  // Match each temperature that OpenMC loaded with the nearest one in the
  // library, which must lie within the temperature tolerance
  vector<int> loaded; // indices into available of the temperatures to read
  for (double kT : kTs) {
    int i_best = 0;
    for (int i = 1; i < available.size(); ++i) {
      if (std::abs(available[i] - kT) < std::abs(available[i_best] - kT))
        i_best = i;
    }
    double diff = std::abs(available[i_best] - kT) / K_BOLTZMANN;
    if (diff > settings::temperature_tolerance) {
      fatal_error(fmt::format(
        "NDPP library '{}' has no data within {} K of {:.1f} K, a temperature "
        "loaded for the simulation. The nearest is {:.1f} K.",
        name_, settings::temperature_tolerance, kT / K_BOLTZMANN,
        available[i_best] / K_BOLTZMANN));
    }

    auto it = std::find(loaded.begin(), loaded.end(), i_best);
    temperature_map_.push_back(it - loaded.begin());
    if (it == loaded.end())
      loaded.push_back(i_best);
  }

  // Read the data at each matched temperature
  for (int i : loaded) {
    kTs_.push_back(available[i]);
    hid_t T_group = open_group(group, names[i]);
    elastic_.emplace_back(
      T_group, "elastic_energy", "elastic", n_angle, n_keep);
    if (object_exists(T_group, "chi_energy")) {
      total_chi_.emplace_back(T_group, "chi_energy", "total_chi", 1);
      prompt_chi_.emplace_back(T_group, "chi_energy", "prompt_chi", 1);
    }
    close_group(T_group);
  }

  // Read the temperature-independent inelastic data, if present
  if (object_exists(group, "inelastic_energy")) {
    inelastic_ =
      NdppMatrix(group, "inelastic_energy", "inelastic", n_angle, n_keep);
    nu_inelastic_ =
      NdppMatrix(group, "inelastic_energy", "nu_inelastic", n_angle, n_keep);
  }
}

int NdppTable::temperature_index(int i_temp, double kT) const
{
  if (i_temp >= 0 && i_temp < temperature_map_.size())
    return temperature_map_[i_temp];

  // No temperature was chosen for the cross sections (windowed multipole), so
  // use the nearest one
  int i_best = 0;
  for (int i = 1; i < kTs_.size(); ++i) {
    if (std::abs(kTs_[i] - kT) < std::abs(kTs_[i_best] - kT))
      i_best = i;
  }
  return i_best;
}

//==============================================================================
// Helper functions
//==============================================================================

namespace {

//! Whether a score uses the NDPP fission spectra rather than scattering data
bool is_ndpp_chi_score(int score)
{
  return score == SCORE_NDPP_NU_FISSION ||
         score == SCORE_NDPP_PROMPT_NU_FISSION;
}

//! Whether two sets of bin edges agree to within NDPP_EDGE_RTOL
bool edges_match(const vector<double>& a, const vector<double>& b)
{
  if (a.size() != b.size())
    return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::abs(a[i] - b[i]) > NDPP_EDGE_RTOL * std::abs(b[i]) &&
        std::abs(a[i] - b[i]) > NDPP_EDGE_RTOL)
      return false;
  }
  return true;
}

//! Check that a tally with NDPP scores can be scored from the loaded library
//! and store what scoring needs to know about its filters
void check_ndpp_tally(Tally& tally)
{
  // Outgoing energy filter matching the library's group structure
  if (tally.energyout_filter_ == C_NONE) {
    fatal_error(fmt::format("Tally {} has NDPP scores but no outgoing energy "
                            "filter.",
      tally.id_));
  }
  const auto* eout = dynamic_cast<const EnergyoutFilter*>(
    model::tally_filters[tally.filters(tally.energyout_filter_)].get());
  if (!edges_match(eout->bins(), data::ndpp_group_edges)) {
    fatal_error(fmt::format(
      "The outgoing energy filter of tally {} does not have the group "
      "structure of the NDPP library ({} groups from {} eV to {} eV).",
      tally.id_, data::ndpp_group_edges.size() - 1,
      data::ndpp_group_edges.front(), data::ndpp_group_edges.back()));
  }

  bool has_chi = false;
  for (int score : tally.scores_) {
    if (is_ndpp_chi_score(score))
      has_chi = true;
  }

  // Find the angular filter, if any, and check other filters
  tally.ndpp_angle_filter_ = C_NONE;
  for (int i = 0; i < tally.filters().size(); ++i) {
    const auto& filt = *model::tally_filters[tally.filters(i)];
    switch (filt.type()) {
    case FilterType::LEGENDRE:
    case FilterType::MU:
      if (tally.ndpp_angle_filter_ != C_NONE) {
        fatal_error(fmt::format(
          "Tally {} has more than one angular filter with NDPP scores.",
          tally.id_));
      }
      tally.ndpp_angle_filter_ = i;
      break;
    case FilterType::SPHERICAL_HARMONICS:
    case FilterType::DELAYED_GROUP:
    case FilterType::PARTICLE_PRODUCTION:
      fatal_error(fmt::format("A {} filter cannot be used with NDPP scores "
                              "(tally {}).",
        filt.type_str(), tally.id_));
    default:
      break;
    }
  }

  // Angular representation
  tally.ndpp_n_angle_ = 1;
  tally.ndpp_sum_angles_ =
    data::ndpp_scatter_format == NdppScatterFormat::HISTOGRAM;
  if (tally.ndpp_angle_filter_ != C_NONE) {
    if (has_chi) {
      fatal_error(fmt::format("Tally {} has an NDPP fission spectrum score "
                              "and an angular filter, which do not apply to "
                              "fission spectra.",
        tally.id_));
    }
    const auto* filt =
      model::tally_filters[tally.filters(tally.ndpp_angle_filter_)].get();
    if (const auto* leg = dynamic_cast<const LegendreFilter*>(filt)) {
      if (data::ndpp_scatter_format != NdppScatterFormat::LEGENDRE) {
        fatal_error(fmt::format("Tally {} has a Legendre filter, but the NDPP "
                                "library holds histogram data.",
          tally.id_));
      }
      if (leg->order() > data::ndpp_order) {
        fatal_error(fmt::format("The Legendre filter of tally {} has order "
                                "{}, more than the NDPP library's {}.",
          tally.id_, leg->order(), data::ndpp_order));
      }
    } else {
      const auto* mu = dynamic_cast<const MuFilter*>(filt);
      if (data::ndpp_scatter_format != NdppScatterFormat::HISTOGRAM) {
        fatal_error(fmt::format("Tally {} has a mu filter, but the NDPP "
                                "library holds Legendre data.",
          tally.id_));
      }
      vector<double> bins(data::ndpp_order + 1);
      for (int i = 0; i <= data::ndpp_order; ++i)
        bins[i] = -1.0 + 2.0 * i / data::ndpp_order;
      if (!edges_match(mu->bins(), bins)) {
        fatal_error(fmt::format("The mu filter of tally {} must have the {} "
                                "equal-width bins of the NDPP library.",
          tally.id_, data::ndpp_order));
      }
    }
    tally.ndpp_n_angle_ = filt->n_bins();
    tally.ndpp_sum_angles_ = false;
  }

  if (has_chi) {
    tally.ndpp_sum_angles_ = false;
    if (tally.estimator_ == TallyEstimator::ANALOG) {
      fatal_error(fmt::format("NDPP fission spectrum scores cannot use an "
                              "analog estimator (tally {}).",
        tally.id_));
    }
  }

  if (tally.deriv_ != C_NONE) {
    fatal_error(fmt::format(
      "Tally {} has NDPP scores and a derivative, which is not supported.",
      tally.id_));
  }
}

//! Where the cross section lookup of a nuclide found an energy on the
//! nuclide's grid, to start the search of an NDPP matrix's grid from
struct GridHint {
  int i_temp {-1}; //!< Temperature index of the cross sections, or -1
  int i_grid {-1}; //!< Grid interval at that temperature, or -1
};

//! The grid position of a nuclide's cached cross sections, if they were
//! evaluated at energy E
GridHint grid_hint(const NuclideMicroXS& micro, double E)
{
  if (micro.last_E != E)
    return {};
  return {micro.index_temp, micro.index_grid};
}

//! Add the scattering data of one nuclide at the particle's pre-collision
//! energy to a sink, called as sink(matrix, E, weight, threshold, hint) for
//! each matrix that contributes
template<typename Sink>
void add_nuclide_scatter(
  Particle& p, int i_nuclide, double weight, bool nu, Sink& sink)
{
  double E = p.E_last();
  double kT = p.sqrtkT() * p.sqrtkT();
  auto& micro = p.neutron_xs(i_nuclide);
  const auto& table = *data::ndpp_nuclides[i_nuclide];

  if (micro.elastic == CACHE_INVALID)
    data::nuclides[i_nuclide]->calculate_elastic_xs(p);

  // With thermal scattering data, the bound part of the elastic cross section
  // is the S(a,b) cross section, which uses the S(a,b) table's distribution
  double free_elastic = micro.elastic;
  if (micro.index_sab != C_NONE && micro.thermal > 0.0) {
    const auto& sab = *data::ndpp_thermal[micro.index_sab];
    int t = sab.temperature_index(micro.index_temp_sab, kT);
    sink(sab.elastic_[t], E, weight * micro.thermal, false, GridHint {});
    free_elastic -= micro.thermal;
  }

  GridHint hint = grid_hint(micro, E);
  if (free_elastic > 0.0) {
    int t = table.temperature_index(micro.index_temp, kT);
    sink(table.elastic_[t], E, weight * free_elastic, false, hint);
  }

  // The inelastic data already includes the cross sections
  const auto& inelastic = nu ? table.nu_inelastic_ : table.inelastic_;
  if (!inelastic.empty())
    sink(inelastic, E, weight, true, hint);
}

//! Add the fission neutron production of one nuclide, distributed over the
//! outgoing groups by its fission spectrum, to a sink (see
//! add_nuclide_scatter)
template<typename Sink>
void add_nuclide_chi(
  Particle& p, int i_nuclide, double weight, int score_bin, Sink& sink)
{
  const auto& nuc = *data::nuclides[i_nuclide];
  const auto& table = *data::ndpp_nuclides[i_nuclide];
  if (!nuc.fissionable_ || table.total_chi_.empty())
    return;

  double E = p.E_last();
  const auto& micro = p.neutron_xs(i_nuclide);
  int t = table.temperature_index(micro.index_temp, p.sqrtkT() * p.sqrtkT());
  GridHint hint = grid_hint(micro, E);
  if (score_bin == SCORE_NDPP_NU_FISSION) {
    sink(table.total_chi_[t], E, weight * micro.nu_fission, false, hint);
  } else {
    double nu_prompt = nuc.nu(E, ReactionProduct::EmissionMode::prompt);
    sink(
      table.prompt_chi_[t], E, weight * micro.fission * nu_prompt, false, hint);
  }
}

//==============================================================================
// Deferred scoring
//
// Scoring an NDPP matrix at every event means adding a whole row (every
// outgoing group and angular bin) to the tally. Instead, each event adds only
// its weight to the two incoming energy grid points of each matrix that
// bracket its energy, the same linear interpolation weights the row would
// have been built with. At the end of each batch, the rows are added to the
// tally once per grid point, weighted by these sums. The result is the same
// sum of rows in a different order, and since it is added to the tally once
// per batch, the batch statistics are unchanged.
//
// The weights are kept per tally, per combination of the bins of its filters
// other than the outgoing energy, angular and incoming energy filters (the
// "key"), per score bin and per matrix. An incoming energy filter is handled
// apart: each of its bins only reaches the grid intervals that overlap it,
// so a matrix stores weights for each energy bin over those intervals only.
// One weight is kept per grid point. The storage for a (key, score, matrix)
// is allocated in pages of grid points when they are first scored, so it
// grows with what the simulation actually scores. All deferred weights
// together may take at most settings::ndpp_deferred_memory: once that is
// reached, an event whose weights have no storage yet adds its rows to the
// tally directly, as it would without deferring. Deferring pays off where a
// domain gets many events per batch (a few domains of whole assemblies, say);
// with thousands of small domains, each with few events per batch, the
// storage would grow with the number of domains times the grids of their
// nuclides, while adding rows directly costs little.
//==============================================================================

//! Number of grid points in a page of deferred weights
constexpr int64_t WEIGHT_PAGE_SIZE {64};

//! Memory, in [bytes], taken by all deferred weights
std::atomic<int64_t> deferred_bytes {0};

//! Take n bytes of the memory allowed for deferred weights, if available
bool reserve_deferred_bytes(int64_t n)
{
  int64_t limit = static_cast<int64_t>(settings::ndpp_deferred_memory * 1.0e6);
  int64_t used = deferred_bytes.load(std::memory_order_relaxed);
  do {
    if (used + n > limit)
      return false;
  } while (!deferred_bytes.compare_exchange_weak(used, used + n));
  return true;
}

//! Where the weights of each incoming energy bin start in a matrix's storage
struct DeferredLayout {
  vector<int> i_lo;       //!< First grid point each energy bin reaches
  vector<int64_t> offset; //!< Start of each energy bin's points; the last
                          //!< entry is the number of points stored
};

//! Deferred weights of one tally
struct DeferredTally {
  int energy_filter {C_NONE}; //!< Position of the incoming energy filter
  int n_ebins {1};            //!< Number of incoming energy bins (1 if none)
  vector<int> key_filters;    //!< Positions of the filters forming the key
  vector<int> key_n_bins;     //!< Number of bins of each key filter
  int64_t n_keys {1};         //!< Number of key combinations
  int n_scores {0};           //!< Number of score bins (scores x nuclides)
  int n_matrices {0};         //!< Number of matrices in the library
  vector<DeferredLayout> layouts; //!< Layout of each matrix's weights

  //! Score bins that add the same weights share them: ndpp-scatter and
  //! ndpp-nu-scatter of a nuclide weight the same matrices (or, for the
  //! inelastic data, matrices on the same grid) by the same amounts, and only
  //! differ in the rows applied at the end of a batch. Each score bin belongs
  //! to a slot, and only the first score bin of a slot adds weights.
  int n_slots {0};
  vector<int> slot;                //!< Slot of each score bin
  vector<bool> adds;               //!< Whether each score bin adds weights
  vector<vector<int>> slot_scores; //!< Score bins of each slot

  //! Storage of each (key, slot, matrix), null until first scored: one
  //! weight per stored grid point. Matrices that share weights (see
  //! NdppMatrix::weight_id_) use the storage of one. The points are stored in
  //! pages of WEIGHT_PAGE_SIZE, each allocated when one of its points is
  //! first scored, since a domain usually reaches only part of a grid: a
  //! block is an array of page pointers.
  unique_ptr<std::atomic<std::atomic<double*>*>[]> blocks;
  int64_t n_blocks {0};

  //! Whether anything was scored since the weights were last applied
  std::atomic<bool> dirty {false};

  //! Number of pages of the weights of a matrix
  int64_t n_pages(int m) const
  {
    return (layouts[m].offset.back() + WEIGHT_PAGE_SIZE - 1) / WEIGHT_PAGE_SIZE;
  }

  ~DeferredTally()
  {
    for (int64_t k = 0; k < n_blocks; ++k) {
      auto* pages = blocks[k].load();
      if (!pages)
        continue;
      int64_t n = n_pages(k % n_matrices);
      for (int64_t p = 0; p < n; ++p)
        delete[] pages[p].load();
      delete[] pages;
    }
  }
};

//! Deferred weights of each tally with NDPP scores, indexed by
//! Tally::ndpp_deferred_
vector<unique_ptr<DeferredTally>> deferred;

//! Grid interval in which an energy falls (the index locate gives), for any
//! energy
int interval_index(const NdppMatrix& m, double E)
{
  std::size_t i;
  double f;
  if (!m.locate(E, false, i, f))
    return 0;
  return static_cast<int>(i);
}

//! Set up the deferred weights of a tally
unique_ptr<DeferredTally> make_deferred(const Tally& tally)
{
  auto d = make_unique<DeferredTally>();

  // Incoming energy filter, if any (an outgoing energy filter is a subclass
  // of EnergyFilter, so check the type)
  const EnergyFilter* efilt = nullptr;
  for (int i = 0; i < tally.filters().size(); ++i) {
    if (i == tally.energyout_filter_ || i == tally.ndpp_angle_filter_)
      continue;
    const auto& filt = *model::tally_filters[tally.filters(i)];
    if (filt.type() == FilterType::ENERGY && !efilt) {
      efilt = dynamic_cast<const EnergyFilter*>(&filt);
      d->energy_filter = i;
      d->n_ebins = filt.n_bins();
    } else {
      d->key_filters.push_back(i);
      d->key_n_bins.push_back(filt.n_bins());
      d->n_keys *= filt.n_bins();
    }
  }
  d->n_scores = tally.scores_.size() * tally.nuclides_.size();

  // Slots: per nuclide bin, one shared by the scattering scores, and one for
  // each fission spectrum score
  int n_tally_scores = tally.scores_.size();
  d->slot.resize(d->n_scores);
  d->adds.resize(d->n_scores);
  for (int nb = 0; nb < tally.nuclides_.size(); ++nb) {
    int scatter_slot = -1;
    for (int j = 0; j < n_tally_scores; ++j) {
      int score_index = nb * n_tally_scores + j;
      bool shared = !is_ndpp_chi_score(tally.scores_[j]);
      if (shared && scatter_slot >= 0) {
        d->slot[score_index] = scatter_slot;
        d->adds[score_index] = false;
      } else {
        d->slot[score_index] = d->n_slots++;
        d->adds[score_index] = true;
        d->slot_scores.emplace_back();
        if (shared)
          scatter_slot = d->slot[score_index];
      }
      d->slot_scores[d->slot[score_index]].push_back(score_index);
    }
  }

  // Layout of each matrix: the grid intervals each energy bin reaches
  d->n_matrices = data::ndpp_matrices.size();
  d->layouts.resize(d->n_matrices);
  for (int m = 0; m < d->n_matrices; ++m) {
    const auto& matrix = *data::ndpp_matrices[m];
    auto& lay = d->layouts[m];
    lay.offset.push_back(0);
    for (int b = 0; b < d->n_ebins; ++b) {
      int lo = 0;
      int hi = static_cast<int>(matrix.energy_.size()) - 1;
      if (efilt) {
        lo = interval_index(matrix, efilt->bins()[b]);
        hi = interval_index(matrix, efilt->bins()[b + 1]);
      }
      // The bin's intervals lo to hi reach the grid points lo to hi + 1
      int last = std::min(hi + 1, static_cast<int>(matrix.energy_.size()) - 1);
      lay.i_lo.push_back(lo);
      lay.offset.push_back(lay.offset.back() + std::max(last - lo + 1, 0));
    }
  }

  d->n_blocks = d->n_keys * d->n_slots * d->n_matrices;
  d->blocks = make_unique<std::atomic<std::atomic<double*>*>[]>(d->n_blocks);
  for (int64_t k = 0; k < d->n_blocks; ++k)
    d->blocks[k].store(nullptr);
  return d;
}

//! Adds an event's weights to a tally's deferred storage
//! A matrix grid position found by NdppMatrix::locate
struct CachedLocation {
  double E {-1.0};     //!< Energy located, or negative if none
  int generation {-1}; //!< Library load the entry belongs to
  bool found {false};  //!< Whether the matrix has data at E
  std::size_t i {0};   //!< Grid interval
  double f {0.0};      //!< Interpolation factor
};

//! Number of times the NDPP library was loaded, so that cached locations from
//! an earlier load are never used
int library_generation {0};

//! Locate an energy in a matrix (see NdppMatrix::locate), reusing the last
//! location found in that matrix if it was at the same energy. The cache
//! holds the last location found in each matrix, by matrix id, for one
//! thread: a particle's energy only changes at collisions, so the tallies
//! and materials scored between two collisions locate the same energy.
bool locate_cached(vector<CachedLocation>& cache, const NdppMatrix& matrix,
  double E, bool threshold, GridHint hint, std::size_t& i, double& f)
{
  if (cache.size() != data::ndpp_matrices.size())
    cache.assign(data::ndpp_matrices.size(), CachedLocation {});
  auto& c = cache[matrix.id_];
  if (c.E != E || c.generation != library_generation) {
    c.E = E;
    c.generation = library_generation;
    c.found = matrix.locate(E, threshold, c.i, c.f, hint.i_temp, hint.i_grid);
  }
  i = c.i;
  f = c.f;
  return c.found;
}

template<typename Add>
void add_row(const NdppMatrix& matrix, std::size_t j, double weight, int n_out,
  bool sum_angles, const Tally& tally, int64_t filter_index, int score_index,
  Add& add);

//! The rows a score bin of a tally applies for weights stored with matrix m,
//! and how: the weights of the inelastic data with yields are stored with
//! those of the plain inelastic data
const NdppMatrix& score_matrix(
  const Tally& tally, int score_index, int m, int& n_out, bool& sum_angles)
{
  const auto& stored = *data::ndpp_matrices[m];
  int score_bin = tally.scores_[score_index % tally.scores_.size()];
  bool chi = is_ndpp_chi_score(score_bin);
  n_out = chi ? 1 : tally.ndpp_n_angle_;
  sum_angles = chi ? false : tally.ndpp_sum_angles_;
  if (score_bin == SCORE_NDPP_NU_SCATTER && stored.nu_partner_)
    return *stored.nu_partner_;
  return stored;
}

struct DeferredSink {
  DeferredTally& d;
  Tally* tally;         //!< Tally scored
  int64_t filter_index; //!< Filter bin of the event (outgoing group and
                        //!< angular bins at 0)
  int slot;             //!< Slot of the score bin
  int64_t block_base;   //!< Index of the (key, slot) blocks
  int ebin;             //!< Incoming energy bin of the event
  //! The thread's location cache (see locate_cached), set before use as a
  //! sink
  vector<CachedLocation>* locations {nullptr};

  void operator()(const NdppMatrix& matrix, double E, double weight,
    bool threshold, GridHint hint)
  {
    std::size_t i;
    double f;
    if (weight == 0.0 ||
        !locate_cached(*locations, matrix, E, threshold, hint, i, f))
      return;
    add(matrix, i, f, weight);
  }

  //! Add a weight at a located grid position of a matrix
  void add(const NdppMatrix& matrix, std::size_t i, double f, double weight)
  {
    int m = matrix.weight_id_;
    const auto& lay = d.layouts[m];
    int64_t idx = lay.offset[ebin] + (static_cast<int64_t>(i) - lay.i_lo[ebin]);
    if (idx < lay.offset[ebin] || idx >= lay.offset[ebin + 1])
      return; // cannot happen: the bin's points were found from its edges

    add_point(m, i, idx, weight * (1.0 - f));
    if (f > 0.0 && idx + 1 < lay.offset[ebin + 1])
      add_point(m, i + 1, idx + 1, weight * f);
  }

  //! Add a weight at stored point idx (grid point i) of matrix m, or add its
  //! rows to the tally directly if the point has no storage and the memory
  //! for deferred weights is used up
  void add_point(int m, std::size_t i, int64_t idx, double weight)
  {
    double* page = find_page(m, idx);
    if (page) {
#pragma omp atomic
      page[idx % WEIGHT_PAGE_SIZE] += weight;
      return;
    }

    auto add_value = [this](int64_t index, int score_index, double value) {
#pragma omp atomic
      tally->results_(index, score_index, TallyResult::VALUE) += value;
    };
    for (int score_index : d.slot_scores[slot]) {
      int n_out;
      bool sum_angles;
      const auto& rows =
        score_matrix(*tally, score_index, m, n_out, sum_angles);
      add_row(rows, i, weight, n_out, sum_angles, *tally, filter_index,
        score_index, add_value);
    }
  }

  //! The page holding stored point idx of matrix m, allocated on first use
  //! if memory allows, or null
  double* find_page(int m, int64_t idx)
  {
    auto& slot_pages = d.blocks[block_base + m];
    auto* pages = slot_pages.load(std::memory_order_acquire);
    if (!pages) {
      int64_t n = d.n_pages(m);
      int64_t bytes = n * sizeof(std::atomic<double*>);
      if (!reserve_deferred_bytes(bytes))
        return nullptr;
      auto* fresh = new std::atomic<double*>[n];
      for (int64_t p = 0; p < n; ++p)
        fresh[p].store(nullptr, std::memory_order_relaxed);
      if (slot_pages.compare_exchange_strong(pages, fresh)) {
        pages = fresh;
      } else {
        delete[] fresh;
        deferred_bytes -= bytes;
      }
    }
    auto& page_slot = pages[idx / WEIGHT_PAGE_SIZE];
    double* page = page_slot.load(std::memory_order_acquire);
    if (!page) {
      int64_t bytes = WEIGHT_PAGE_SIZE * sizeof(double);
      if (!reserve_deferred_bytes(bytes))
        return nullptr;
      double* fresh = new double[WEIGHT_PAGE_SIZE]();
      if (page_slot.compare_exchange_strong(page, fresh)) {
        page = fresh;
      } else {
        delete[] fresh;
        deferred_bytes -= bytes;
      }
    }
    return page;
  }
};

//! Make the sink for an event of a tally
DeferredSink deferred_sink(Tally& tally, int score_index, int64_t filter_index)
{
  auto& d = *deferred[tally.ndpp_deferred_];
  int64_t key = 0;
  for (int k = 0; k < d.key_filters.size(); ++k) {
    int64_t bin =
      (filter_index / tally.strides(d.key_filters[k])) % d.key_n_bins[k];
    key = key * d.key_n_bins[k] + bin;
  }
  int ebin = 0;
  if (d.energy_filter != C_NONE) {
    ebin = (filter_index / tally.strides(d.energy_filter)) % d.n_ebins;
  }
  if (!d.dirty.load(std::memory_order_relaxed))
    d.dirty.store(true, std::memory_order_relaxed);
  int slot = d.slot[score_index];
  return {d, &tally, filter_index, slot,
    (key * d.n_slots + slot) * d.n_matrices, ebin};
}

//==============================================================================
// Track-length buffering
//
// A particle's energy only changes at collisions, so between two collisions
// everything an event adds to the deferred weights is fixed except a scalar:
// the grid positions, cross sections and atom densities depend only on the
// energy, the tally bin, the material and its temperature (except for
// cross sections that are sampled, see NuclideState), while the flux
// (track length times weight) varies. Each thread therefore keeps, for the
// energy it is currently scoring, a short list of the distinct (tally, score,
// filter bin, nuclide, material, temperature, density) combinations it has
// seen (and, for nuclides whose cross sections are sampled, the cross
// sections used). The first event of a combination does the work of finding
// what each matrix gets per unit flux; later events only add their flux to it.
// The list is flushed into the deferred weights when the energy changes and
// before the weights are applied at the end of a batch.
//==============================================================================

//! What one matrix gets per unit flux for an entry of a flight buffer
struct FlightTerm {
  const NdppMatrix* matrix;
  double factor; //!< Weight per unit flux
  std::size_t i; //!< Grid interval
  double f;      //!< Interpolation factor
};

//! One distinct combination of a flight buffer
struct FlightEntry {
  const Tally* tally;
  int score_index;
  int64_t filter_index;
  int i_nuclide;
  int material;
  double sqrtkT;
  double density_mult;
  DeferredSink sink;
  double flux;     //!< Sum of flux times filter weight over its events
  int first_term;  //!< Start of its terms in FlightBuffer::terms
  int n_terms;     //!< Number of terms
  int first_state; //!< Start of its nuclides' states in FlightBuffer::states
  int n_states;    //!< Number of nuclide states
};

//! The cross sections an event used for a nuclide whose cross sections at a
//! given energy are sampled: from probability tables in the unresolved
//! resonance range, or at a sampled temperature when temperatures are
//! interpolated. Such a nuclide's cross sections can differ between two
//! events at the same energy (they are sampled again when a particle comes
//! back to a material without a collision), so events only share an entry
//! if they used the same ones.
struct NuclideState {
  int nuclide;
  int index_temp;
  double elastic;
  double thermal;
  double fission;
  double nu_fission;

  bool matches(const NuclideMicroXS& micro) const
  {
    return micro.index_temp == index_temp && micro.elastic == elastic &&
           micro.thermal == thermal && micro.fission == fission &&
           micro.nu_fission == nu_fission;
  }
};

struct FlightBuffer;

//! Every thread's flight buffer, so that all can be flushed at batch end
vector<FlightBuffer*> flight_buffers;
std::mutex flight_buffers_mutex;

//! The events a thread scored at one energy, not yet added to the deferred
//! weights
struct FlightBuffer {
  double E {-1.0};
  int generation {-1};
  vector<FlightEntry> entries;
  vector<FlightTerm> terms;
  vector<NuclideState> states;
  //! Hash table of the entries: the index of an entry or -1 in each slot,
  //! found by linear probing from the hash of its key (a power of two long)
  vector<int> table = vector<int>(64, -1);
  //! Location cache (see locate_cached), kept here so that a thread reaches
  //! its thread-local data once per event
  vector<CachedLocation> locations;

  FlightBuffer()
  {
    std::lock_guard<std::mutex> lock(flight_buffers_mutex);
    flight_buffers.push_back(this);
  }

  ~FlightBuffer()
  {
    std::lock_guard<std::mutex> lock(flight_buffers_mutex);
    flight_buffers.erase(
      std::find(flight_buffers.begin(), flight_buffers.end(), this));
  }

  //! Add the buffered events to the deferred weights and empty the buffer
  void flush()
  {
    if (generation == library_generation) {
      for (auto& e : entries) {
        if (e.flux == 0.0)
          continue;
        for (int k = e.first_term; k < e.first_term + e.n_terms; ++k) {
          const auto& t = terms[k];
          e.sink.add(*t.matrix, t.i, t.f, t.factor * e.flux);
        }
      }
    }
    if (!entries.empty())
      std::fill(table.begin(), table.end(), -1);
    entries.clear();
    terms.clear();
    states.clear();
  }

  //! Hash of an entry's key
  static uint64_t hash(const Tally* tally, int score_index,
    int64_t filter_index, int i_nuclide, int material, double sqrtkT,
    double density_mult)
  {
    auto mix = [](uint64_t h, uint64_t v) {
      // From splitmix64
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
      h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
      return h ^ (h >> 31);
    };
    uint64_t kT_bits, density_bits;
    std::memcpy(&kT_bits, &sqrtkT, sizeof(double));
    std::memcpy(&density_bits, &density_mult, sizeof(double));
    uint64_t h = reinterpret_cast<uintptr_t>(tally);
    h = mix(h, static_cast<uint64_t>(score_index));
    h = mix(h, static_cast<uint64_t>(filter_index));
    h = mix(h, static_cast<uint64_t>(i_nuclide));
    h = mix(h, static_cast<uint64_t>(material));
    h = mix(h, kT_bits);
    return mix(h, density_bits);
  }

  //! Put entry n in the table, starting from slot hash
  void insert(uint64_t hash, int n)
  {
    std::size_t mask = table.size() - 1;
    for (std::size_t k = hash & mask;; k = (k + 1) & mask) {
      if (table[k] < 0) {
        table[k] = n;
        return;
      }
    }
  }

  //! Double the table if it is more than half full
  void grow()
  {
    if (2 * entries.size() <= table.size())
      return;
    table.assign(2 * table.size(), -1);
    for (int n = 0; n < entries.size(); ++n) {
      const auto& e = entries[n];
      insert(hash(e.tally, e.score_index, e.filter_index, e.i_nuclide,
               e.material, e.sqrtkT, e.density_mult),
        n);
    }
  }
};

thread_local FlightBuffer flight_buffer;

//! Records what each matrix gets per unit flux, in place of adding it
struct RecordingSink {
  FlightBuffer& buf;

  void operator()(const NdppMatrix& matrix, double E, double weight,
    bool threshold, GridHint hint)
  {
    std::size_t i;
    double f;
    if (weight == 0.0 ||
        !locate_cached(buf.locations, matrix, E, threshold, hint, i, f))
      return;
    buf.terms.push_back({&matrix, weight, i, f});
  }
};

//! Add a row of a matrix, times a weight, to every outgoing group and angular
//! bin of a tally's results, through add(filter index, score index, value)
template<typename Add>
void add_row(const NdppMatrix& matrix, std::size_t j, double weight, int n_out,
  bool sum_angles, const Tally& tally, int64_t filter_index, int score_index,
  Add& add)
{
  if (matrix.g_max_[j] < matrix.g_min_[j])
    return;
  int64_t stride_g = tally.strides(tally.energyout_filter_);
  int64_t stride_a = (tally.ndpp_angle_filter_ != C_NONE)
                       ? tally.strides(tally.ndpp_angle_filter_)
                       : 0;
  const double* row = matrix.data_.data() + matrix.offset_[j];
  int n_angle = matrix.n_angle_;
  for (int g = matrix.g_min_[j]; g <= matrix.g_max_[j]; ++g) {
    const double* values = row + (g - matrix.g_min_[j]) * n_angle;
    int64_t index = filter_index + g * stride_g;
    if (sum_angles) {
      double sum = 0.0;
      for (int a = 0; a < n_angle; ++a)
        sum += values[a];
      add(index, score_index, weight * sum);
    } else {
      for (int a = 0; a < n_out; ++a)
        add(index + a * stride_a, score_index, weight * values[a]);
    }
  }
}

//! Apply the deferred weights of one (key, score) pair and one matrix through
//! add (see add_row) and clear them
template<typename Add>
void apply_block(
  const Tally& tally, DeferredTally& d, int64_t ks, int m, Add& add)
{
  auto* pages = d.blocks[ks * d.n_matrices + m].load();
  if (!pages)
    return;

  int64_t key = ks / d.n_slots;
  const auto& scores = d.slot_scores[ks % d.n_slots];

  // Filter index of the key's bins (the last key filter varies fastest)
  int64_t base = 0;
  int64_t rest = key;
  for (int k = d.key_filters.size() - 1; k >= 0; --k) {
    base += (rest % d.key_n_bins[k]) * tally.strides(d.key_filters[k]);
    rest /= d.key_n_bins[k];
  }

  const auto& lay = d.layouts[m];
  for (int score_index : scores) {
    int n_out;
    bool sum_angles;
    const auto& matrix = score_matrix(tally, score_index, m, n_out, sum_angles);
    for (int b = 0; b < d.n_ebins; ++b) {
      int64_t filter_index = base;
      if (d.energy_filter != C_NONE)
        filter_index += b * tally.strides(d.energy_filter);
      for (int64_t idx = lay.offset[b]; idx < lay.offset[b + 1]; ++idx) {
        const double* page = pages[idx / WEIGHT_PAGE_SIZE].load();
        if (!page) {
          // Skip to the last point of the page
          idx = (idx / WEIGHT_PAGE_SIZE + 1) * WEIGHT_PAGE_SIZE - 1;
          continue;
        }
        double w = page[idx % WEIGHT_PAGE_SIZE];
        if (w == 0.0)
          continue;
        std::size_t i = lay.i_lo[b] + (idx - lay.offset[b]);
        add_row(matrix, i, w, n_out, sum_angles, tally, filter_index,
          score_index, add);
      }
    }
  }

  // Clear the weights for the next batch
  int64_t n = d.n_pages(m);
  for (int64_t p = 0; p < n; ++p) {
    double* page = pages[p].load();
    if (page)
      std::fill(page, page + WEIGHT_PAGE_SIZE, 0.0);
  }
}

//! Most memory, in [bytes], that per-thread copies of a tally's results may
//! take when applying deferred weights
constexpr int64_t MAX_PRIVATE_SUM_BYTES {256 * 1024 * 1024};

//! Apply one tally's deferred weights to its results and clear them
void apply_deferred(Tally& tally, DeferredTally& d)
{
  int64_t n_pairs = d.n_keys * d.n_slots;
  int64_t n_work = n_pairs * d.n_matrices;
  int n_threads = 1;
#ifdef _OPENMP
  n_threads = omp_get_max_threads();
#endif

  // Each (key, score) pair writes to its own tally results, so with enough
  // pairs to keep every thread busy, the pairs are applied in parallel
  // straight into the results, without atomics
  int64_t n_scores = tally.results_.shape(1);
  int64_t n_values = tally.n_filter_bins() * n_scores;
  bool enough_pairs = n_pairs >= 2 * n_threads;
  if (n_threads == 1 || enough_pairs ||
      n_values * n_threads * sizeof(double) > MAX_PRIVATE_SUM_BYTES) {
    auto add = [&](int64_t index, int score_index, double value) {
      tally.results_(index, score_index, TallyResult::VALUE) += value;
    };
#pragma omp parallel for schedule(dynamic)
    for (int64_t ks = 0; ks < n_pairs; ++ks) {
      for (int m = 0; m < d.n_matrices; ++m)
        apply_block(tally, d, ks, m, add);
    }
    return;
  }

  // With few pairs (a tally over a few domains of whole materials, say),
  // split the work over the matrices too. Several matrices write to the same
  // results, so each thread sums into its own copy, and the copies are added
  // to the results at the end.
  vector<vector<double>> sums(n_threads);
#pragma omp parallel
  {
    int t = 0;
#ifdef _OPENMP
    t = omp_get_thread_num();
#endif
    auto& mine = sums[t];
    mine.assign(n_values, 0.0);
    auto add = [&](int64_t index, int score_index, double value) {
      mine[index * n_scores + score_index] += value;
    };
#pragma omp for schedule(dynamic)
    for (int64_t w = 0; w < n_work; ++w)
      apply_block(tally, d, w / d.n_matrices, w % d.n_matrices, add);

#pragma omp for
    for (int64_t v = 0; v < n_values; ++v) {
      double total = 0.0;
      for (const auto& s : sums) {
        if (!s.empty())
          total += s[v];
      }
      if (total != 0.0)
        tally.results_(v / n_scores, v % n_scores, TallyResult::VALUE) += total;
    }
  }
}

//! Read the format, order and group structure of the NDPP library
void read_ndpp_header()
{
  hid_t file_id = file_open(settings::path_ndpp_library, 'r');

  // Check the file type and version
  std::string filetype;
  read_attribute(file_id, "filetype", filetype);
  if (filetype.find("ndpp") != 0) {
    fatal_error(
      fmt::format("{} is not an NDPP library.", settings::path_ndpp_library));
  }
  array<int, 2> version;
  read_attribute(file_id, "version", version);
  if (version[0] != NDPP_VERSION_MAJOR) {
    fatal_error(fmt::format("NDPP library {} has format version {}.{}, but "
                            "OpenMC reads version {}.x.",
      settings::path_ndpp_library, version[0], version[1], NDPP_VERSION_MAJOR));
  }

  // Read the angular representation and group structure
  std::string format;
  read_attribute(file_id, "scatter_format", format);
  read_attribute(file_id, "order", data::ndpp_order);
  if (format.find("legendre") == 0) {
    data::ndpp_scatter_format = NdppScatterFormat::LEGENDRE;
  } else if (format.find("histogram") == 0) {
    data::ndpp_scatter_format = NdppScatterFormat::HISTOGRAM;
  } else {
    fatal_error(fmt::format("Unknown NDPP scatter format '{}' in {}.", format,
      settings::path_ndpp_library));
  }
  read_dataset(file_id, "group structure", data::ndpp_group_edges);
  file_close(file_id);
}

//! Number of angular values per outgoing group that the tallies need: every
//! histogram bin, or the Legendre moments up to the highest order of any
//! tally's Legendre filter (P0 alone if no tally has one)
int needed_angles()
{
  int n_library = data::ndpp_scatter_format == NdppScatterFormat::LEGENDRE
                    ? data::ndpp_order + 1
                    : data::ndpp_order;
  if (data::ndpp_scatter_format == NdppScatterFormat::HISTOGRAM)
    return n_library;

  int n = 1;
  for (const auto& t : model::tallies) {
    if (!t->ndpp_)
      continue;
    for (auto i_filt : t->filters()) {
      const auto* leg =
        dynamic_cast<const LegendreFilter*>(model::tally_filters[i_filt].get());
      if (leg)
        n = std::max(n, leg->order() + 1);
    }
  }
  // A higher order than the library's is an error reported by
  // check_ndpp_tally
  return std::min(n, n_library);
}

//! Read the data of every nuclide and thermal scattering table in use,
//! keeping n_keep angular values per outgoing group
void read_ndpp_data(int n_keep)
{
  int n_angle = data::ndpp_scatter_format == NdppScatterFormat::LEGENDRE
                  ? data::ndpp_order + 1
                  : data::ndpp_order;
  data::ndpp_nuclides.clear();
  data::ndpp_thermal.clear();

  hid_t file_id = file_open(settings::path_ndpp_library, 'r');
  for (const auto& nuc : data::nuclides) {
    if (!object_exists(file_id, nuc->name_.c_str())) {
      fatal_error(fmt::format("Nuclide {} is not in the NDPP library {}.",
        nuc->name_, settings::path_ndpp_library));
    }
    hid_t group = open_group(file_id, nuc->name_.c_str());
    data::ndpp_nuclides.push_back(
      make_unique<NdppTable>(group, nuc->kTs_, n_angle, n_keep));
    close_group(group);
  }
  for (const auto& sab : data::thermal_scatt) {
    if (!object_exists(file_id, sab->name_.c_str())) {
      fatal_error(fmt::format("Thermal scattering table {} is not in the "
                              "NDPP library {}.",
        sab->name_, settings::path_ndpp_library));
    }
    hid_t group = open_group(file_id, sab->name_.c_str());
    data::ndpp_thermal.push_back(
      make_unique<NdppTable>(group, sab->kTs_, n_angle, n_keep));
    close_group(group);
  }
  file_close(file_id);
  data::ndpp_n_angle = n_keep;

  // Map each nuclide's energy grid at each temperature onto the grids of the
  // matrices used at that temperature, so scoring can start its search from
  // the grid index the cross section lookup found. Thermal scattering tables
  // have no grid of their own and are searched in full.
  for (int i = 0; i < data::nuclides.size(); ++i) {
    const auto& nuc = *data::nuclides[i];
    auto& table = *data::ndpp_nuclides[i];
    for (int i_temp = 0; i_temp < nuc.grid_.size(); ++i_temp) {
      const auto& grid = nuc.grid_[i_temp].energy;
      int t = table.temperature_index(i_temp, nuc.kTs_[i_temp]);
      table.elastic_[t].map_grid(i_temp, grid);
      table.inelastic_.map_grid(i_temp, grid);
      table.nu_inelastic_.map_grid(i_temp, grid);
      if (t < table.total_chi_.size())
        table.total_chi_[t].map_grid(i_temp, grid);
      if (t < table.prompt_chi_.size())
        table.prompt_chi_[t].map_grid(i_temp, grid);
    }
  }

  // Number every matrix, for the deferred weights and the location cache
  ++library_generation;
  data::ndpp_matrices.clear();
  auto add = [](NdppMatrix& m) {
    if (m.empty())
      return;
    m.id_ = data::ndpp_matrices.size();
    m.weight_id_ = m.id_;
    m.nu_partner_ = nullptr;
    data::ndpp_matrices.push_back(&m);
  };
  for (auto* tables : {&data::ndpp_nuclides, &data::ndpp_thermal}) {
    for (auto& table : *tables) {
      for (auto& m : table->elastic_)
        add(m);
      add(table->inelastic_);
      add(table->nu_inelastic_);
      // The inelastic data with and without yields are on the same grid and
      // weighted alike, so they share deferred weights
      if (!table->inelastic_.empty() && !table->nu_inelastic_.empty()) {
        table->nu_inelastic_.weight_id_ = table->inelastic_.id_;
        table->inelastic_.nu_partner_ = &table->nu_inelastic_;
      }
      for (auto& m : table->total_chi_)
        add(m);
      for (auto& m : table->prompt_chi_)
        add(m);
    }
  }
}

} // namespace

//==============================================================================
// Non-member functions
//==============================================================================

bool is_ndpp_score(int score)
{
  switch (score) {
  case SCORE_NDPP_SCATTER:
  case SCORE_NDPP_NU_SCATTER:
  case SCORE_NDPP_NU_FISSION:
  case SCORE_NDPP_PROMPT_NU_FISSION:
    return true;
  default:
    return false;
  }
}

void initialize_ndpp()
{
  // Only load the library if a tally needs it
  bool needed = false;
  for (const auto& t : model::tallies) {
    if (t->ndpp_)
      needed = true;
  }
  if (!needed)
    return;

  if (!settings::run_CE) {
    fatal_error("NDPP scores can only be used in continuous-energy mode.");
  }
  if (settings::path_ndpp_library.empty()) {
    fatal_error("Tallies have NDPP scores, but no NDPP library was given "
                "(the <ndpp_library> element of tallies.xml).");
  }

  // Read the library's header unless it was already read for an earlier
  // simulation
  if (data::ndpp_group_edges.empty())
    read_ndpp_header();

  // Read the data, keeping only the Legendre orders that the tallies use,
  // unless an earlier simulation already read at least those
  int n_keep = needed_angles();
  if (data::ndpp_n_angle < n_keep) {
    write_message(
      5, "Reading NDPP library from {}", settings::path_ndpp_library);
    read_ndpp_data(n_keep);
  }

  // Check every tally that uses the library and set up its deferred weights.
  // Anything buffered or cached for an earlier setup is discarded.
  ++library_generation;
  deferred.clear();
  deferred_bytes = 0;
  for (auto& t : model::tallies) {
    if (t->ndpp_) {
      check_ndpp_tally(*t);
      t->ndpp_deferred_ = deferred.size();
      deferred.push_back(make_deferred(*t));
    }
  }
}

void score_ndpp_nonanalog(Particle& p, Tally& tally, int score_bin,
  int score_index, int64_t filter_index, double filter_weight, int i_nuclide,
  double atom_density, double flux)
{
  if (!p.type().is_neutron())
    return;

  // Score bins that share another one's weights add nothing themselves
  if (!deferred[tally.ndpp_deferred_]->adds[score_index])
    return;

  bool chi = is_ndpp_chi_score(score_bin);
  if (chi && p.macro_xs().fission == 0.0)
    return;
  int material = p.material();
  if (i_nuclide < 0 && material == MATERIAL_VOID)
    return;

  // A new energy: add what was buffered at the last one
  auto& buf = flight_buffer;
  double E = p.E_last();
  if (E != buf.E || buf.generation != library_generation) {
    buf.flush();
    buf.E = E;
    buf.generation = library_generation;
  }

  // The nuclides whose data the event uses
  const Material* mat =
    material != MATERIAL_VOID ? model::materials[material].get() : nullptr;
  bool sampled_temps =
    settings::temperature_method == TemperatureMethod::INTERPOLATION;
  auto nuclide = [&](int k) {
    return i_nuclide >= 0 ? i_nuclide : mat->nuclide_[k];
  };
  int n_nuclides = i_nuclide >= 0 ? 1 : mat->nuclide_.size();

  // Look for an entry the event can join
  double sqrtkT = p.sqrtkT();
  double density_mult = p.density_mult();
  uint64_t hash = FlightBuffer::hash(&tally, score_index, filter_index,
    i_nuclide, material, sqrtkT, density_mult);
  std::size_t mask = buf.table.size() - 1;
  for (std::size_t k = hash & mask; buf.table[k] >= 0; k = (k + 1) & mask) {
    auto& e = buf.entries[buf.table[k]];
    if (e.tally != &tally || e.score_index != score_index ||
        e.filter_index != filter_index || e.i_nuclide != i_nuclide ||
        e.material != material || e.sqrtkT != sqrtkT ||
        e.density_mult != density_mult)
      continue;
    bool same = true;
    for (int k = e.first_state; k < e.first_state + e.n_states && same; ++k) {
      const auto& state = buf.states[k];
      same = state.matches(p.neutron_xs(state.nuclide));
    }
    if (!same)
      continue;
    e.flux += flux * filter_weight;
    return;
  }

  // A new entry: record what each matrix gets per unit flux
  FlightEntry e {&tally, score_index, filter_index, i_nuclide, material, sqrtkT,
    density_mult, deferred_sink(tally, score_index, filter_index),
    flux * filter_weight, static_cast<int>(buf.terms.size()), 0,
    static_cast<int>(buf.states.size()), 0};
  bool nu = score_bin == SCORE_NDPP_NU_SCATTER;
  RecordingSink sink {buf};
  for (int k = 0; k < n_nuclides; ++k) {
    int j_nuclide = nuclide(k);
    double density =
      i_nuclide >= 0 ? atom_density : mat->atom_density(k, density_mult);
    if (chi) {
      add_nuclide_chi(p, j_nuclide, density, score_bin, sink);
    } else {
      add_nuclide_scatter(p, j_nuclide, density, nu, sink);
    }
    const auto& micro = p.neutron_xs(j_nuclide);
    if (sampled_temps || micro.use_ptable) {
      buf.states.push_back({j_nuclide, micro.index_temp, micro.elastic,
        micro.thermal, micro.fission, micro.nu_fission});
    }
  }
  e.n_terms = buf.terms.size() - e.first_term;
  e.n_states = buf.states.size() - e.first_state;
  buf.entries.push_back(e);
  if (2 * buf.entries.size() > buf.table.size()) {
    buf.grow();
  } else {
    buf.insert(hash, buf.entries.size() - 1);
  }
}

void score_ndpp_analog(Particle& p, Tally& tally, int score_bin,
  int score_index, int64_t filter_index, double filter_weight, double weight)
{
  if (!p.type().is_neutron() || p.event() != TallyEvent::SCATTER)
    return;

  // Each scattering event contributes the outgoing distribution expected for
  // a scatter off the nuclide that was hit: its scattering matrix divided by
  // its scattering cross section
  if (!deferred[tally.ndpp_deferred_]->adds[score_index])
    return;

  int i_nuclide = p.event_nuclide();
  const auto& micro = p.neutron_xs(i_nuclide);
  double sigma_s = micro.total - micro.absorption;
  if (sigma_s <= 0.0)
    return;

  bool nu = score_bin == SCORE_NDPP_NU_SCATTER;
  DeferredSink sink = deferred_sink(tally, score_index, filter_index);
  sink.locations = &flight_buffer.locations;
  add_nuclide_scatter(p, i_nuclide, weight * filter_weight / sigma_s, nu, sink);
}

void apply_ndpp_deferred()
{
  // Add every thread's buffered events (the threads are idle here)
  for (auto* buf : flight_buffers)
    buf->flush();

  for (auto& t : model::tallies) {
    if (!t->ndpp_ || t->ndpp_deferred_ == C_NONE)
      continue;
    auto& d = *deferred[t->ndpp_deferred_];
    if (!d.dirty.load())
      continue;
    apply_deferred(*t, d);
    d.dirty.store(false);
  }
}

void free_memory_ndpp()
{
  settings::path_ndpp_library.clear();
  settings::ndpp_deferred_memory = 4000.0;
  data::ndpp_group_edges.clear();
  deferred.clear();
  deferred_bytes = 0;
  data::ndpp_matrices.clear();
  data::ndpp_nuclides.clear();
  data::ndpp_thermal.clear();
  data::ndpp_n_angle = 0;
}

} // namespace openmc
