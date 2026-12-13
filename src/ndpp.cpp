#include "openmc/ndpp.h"

#include <algorithm> // for max, min
#include <cmath>     // for abs

#include <fmt/core.h>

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
} // namespace settings

namespace data {
vector<double> ndpp_group_edges;
NdppScatterFormat ndpp_scatter_format {NdppScatterFormat::LEGENDRE};
int ndpp_order {0};
int ndpp_n_angle {0};
vector<unique_ptr<NdppTable>> ndpp_nuclides;
vector<unique_ptr<NdppTable>> ndpp_thermal;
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

void NdppMatrix::accumulate(double E, double weight, bool threshold, int n_out,
  bool sum_angles, double* buffer, int& g_lo, int& g_hi) const
{
  auto n = energy_.size();
  if (n == 0)
    return;

  // Find the grid interval bracketing E and the interpolation factor
  std::size_t i;
  double f;
  if (E <= energy_.front()) {
    // Below a threshold, the reaction does not occur (its data at the first
    // grid point is zero by construction anyway)
    if (threshold)
      return;
    i = 0;
    f = 0.0;
  } else if (E >= energy_.back()) {
    i = n - 1;
    f = 0.0;
  } else {
    i = lower_bound_index(energy_.begin(), energy_.end(), E);
    f = (E - energy_[i]) / (energy_[i + 1] - energy_[i]);
  }

  // Add the two bracketing rows with their interpolation weights
  for (int k = 0; k < 2; ++k) {
    std::size_t j = i + k;
    double w = (k == 0) ? weight * (1.0 - f) : weight * f;
    if (w == 0.0 || j >= n || g_max_[j] < g_min_[j])
      continue;

    const double* row = data_.data() + offset_[j];
    for (int g = g_min_[j]; g <= g_max_[j]; ++g) {
      const double* values = row + (g - g_min_[j]) * n_angle_;
      if (sum_angles) {
        double sum = 0.0;
        for (int a = 0; a < n_angle_; ++a)
          sum += values[a];
        buffer[g] += w * sum;
      } else {
        double* out = buffer + static_cast<int64_t>(g) * n_out;
        for (int a = 0; a < n_out; ++a)
          out[a] += w * values[a];
      }
    }
    g_lo = std::min(g_lo, g_min_[j]);
    g_hi = std::max(g_hi, g_max_[j]);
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

//! Add the scattering data of one nuclide at the particle's pre-collision
//! energy into the buffer
void add_nuclide_scatter(Particle& p, int i_nuclide, double weight, bool nu,
  int n_out, bool sum_angles, double* buffer, int& g_lo, int& g_hi)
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
    sab.elastic_[t].accumulate(
      E, weight * micro.thermal, false, n_out, sum_angles, buffer, g_lo, g_hi);
    free_elastic -= micro.thermal;
  }

  if (free_elastic > 0.0) {
    int t = table.temperature_index(micro.index_temp, kT);
    table.elastic_[t].accumulate(
      E, weight * free_elastic, false, n_out, sum_angles, buffer, g_lo, g_hi);
  }

  // The inelastic data already includes the cross sections
  const auto& inelastic = nu ? table.nu_inelastic_ : table.inelastic_;
  inelastic.accumulate(E, weight, true, n_out, sum_angles, buffer, g_lo, g_hi);
}

//! Add the fission neutron production of one nuclide, distributed over the
//! outgoing groups by its fission spectrum, into the buffer
void add_nuclide_chi(Particle& p, int i_nuclide, double weight, int score_bin,
  double* buffer, int& g_lo, int& g_hi)
{
  const auto& nuc = *data::nuclides[i_nuclide];
  const auto& table = *data::ndpp_nuclides[i_nuclide];
  if (!nuc.fissionable_ || table.total_chi_.empty())
    return;

  double E = p.E_last();
  const auto& micro = p.neutron_xs(i_nuclide);
  int t = table.temperature_index(micro.index_temp, p.sqrtkT() * p.sqrtkT());
  if (score_bin == SCORE_NDPP_NU_FISSION) {
    table.total_chi_[t].accumulate(
      E, weight * micro.nu_fission, false, 1, false, buffer, g_lo, g_hi);
  } else {
    double nu_prompt = nuc.nu(E, ReactionProduct::EmissionMode::prompt);
    table.prompt_chi_[t].accumulate(E, weight * micro.fission * nu_prompt,
      false, 1, false, buffer, g_lo, g_hi);
  }
}

//! Scratch space for one NDPP score: one value per outgoing group and angular
//! bin, kept zeroed between scores. Each thread has its own, allocated on its
//! first NDPP score, so scoring itself never allocates.
double* scratch_buffer()
{
  thread_local vector<double> buffer;
  auto size = static_cast<std::size_t>(data::ndpp_group_edges.size() - 1) *
              std::max(data::ndpp_n_angle, 1);
  if (buffer.size() < size)
    buffer.resize(size, 0.0);
  return buffer.data();
}

//! Move the buffer's contents into the tally results and clear the buffer
void flush_buffer(Tally& tally, int score_index, int64_t filter_index,
  int n_out, double* buffer, int g_lo, int g_hi)
{
  int64_t stride_g = tally.strides(tally.energyout_filter_);
  int64_t stride_a = (tally.ndpp_angle_filter_ != C_NONE)
                       ? tally.strides(tally.ndpp_angle_filter_)
                       : 0;
  for (int g = g_lo; g <= g_hi; ++g) {
    for (int a = 0; a < n_out; ++a) {
      double& value = buffer[static_cast<int64_t>(g) * n_out + a];
      if (value == 0.0)
        continue;
      int64_t index = filter_index + g * stride_g + a * stride_a;
#pragma omp atomic
      tally.results_(index, score_index, TallyResult::VALUE) += value;
      value = 0.0;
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

  // Check every tally that uses the library
  for (auto& t : model::tallies) {
    if (t->ndpp_)
      check_ndpp_tally(*t);
  }
}

void score_ndpp_nonanalog(Particle& p, Tally& tally, int score_bin,
  int score_index, int64_t filter_index, double filter_weight, int i_nuclide,
  double atom_density, double flux)
{
  if (!p.type().is_neutron())
    return;

  bool chi = is_ndpp_chi_score(score_bin);
  if (chi && p.macro_xs().fission == 0.0)
    return;

  bool nu = score_bin == SCORE_NDPP_NU_SCATTER;
  int n_out = chi ? 1 : tally.ndpp_n_angle_;
  bool sum_angles = chi ? false : tally.ndpp_sum_angles_;
  double* buffer = scratch_buffer();
  int g_lo = data::ndpp_group_edges.size();
  int g_hi = -1;

  if (i_nuclide >= 0) {
    double weight = atom_density * flux * filter_weight;
    if (chi) {
      add_nuclide_chi(p, i_nuclide, weight, score_bin, buffer, g_lo, g_hi);
    } else {
      add_nuclide_scatter(
        p, i_nuclide, weight, nu, n_out, sum_angles, buffer, g_lo, g_hi);
    }
  } else {
    if (p.material() == MATERIAL_VOID)
      return;
    const Material& material {*model::materials[p.material()]};
    for (int i = 0; i < material.nuclide_.size(); ++i) {
      int j_nuclide = material.nuclide_[i];
      double weight =
        material.atom_density(i, p.density_mult()) * flux * filter_weight;
      if (chi) {
        add_nuclide_chi(p, j_nuclide, weight, score_bin, buffer, g_lo, g_hi);
      } else {
        add_nuclide_scatter(
          p, j_nuclide, weight, nu, n_out, sum_angles, buffer, g_lo, g_hi);
      }
    }
  }

  flush_buffer(tally, score_index, filter_index, n_out, buffer, g_lo, g_hi);
}

void score_ndpp_analog(Particle& p, Tally& tally, int score_bin,
  int score_index, int64_t filter_index, double filter_weight, double weight)
{
  if (!p.type().is_neutron() || p.event() != TallyEvent::SCATTER)
    return;

  // Each scattering event contributes the outgoing distribution expected for
  // a scatter off the nuclide that was hit: its scattering matrix divided by
  // its scattering cross section
  int i_nuclide = p.event_nuclide();
  const auto& micro = p.neutron_xs(i_nuclide);
  double sigma_s = micro.total - micro.absorption;
  if (sigma_s <= 0.0)
    return;

  bool nu = score_bin == SCORE_NDPP_NU_SCATTER;
  int n_out = tally.ndpp_n_angle_;
  double* buffer = scratch_buffer();
  int g_lo = data::ndpp_group_edges.size();
  int g_hi = -1;
  add_nuclide_scatter(p, i_nuclide, weight * filter_weight / sigma_s, nu, n_out,
    tally.ndpp_sum_angles_, buffer, g_lo, g_hi);
  flush_buffer(tally, score_index, filter_index, n_out, buffer, g_lo, g_hi);
}

void free_memory_ndpp()
{
  settings::path_ndpp_library.clear();
  data::ndpp_group_edges.clear();
  data::ndpp_nuclides.clear();
  data::ndpp_thermal.clear();
  data::ndpp_n_angle = 0;
}

} // namespace openmc
