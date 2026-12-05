#include "openmc/tallies/filter_nuclide_grid.h"

#include <algorithm> // for lower_bound, upper_bound, sort, unique
#include <cmath>     // for abs
#include <limits>

#include <fmt/core.h>

#include "openmc/constants.h"
#include "openmc/error.h"
#include "openmc/nuclide.h"
#include "openmc/search.h"
#include "openmc/settings.h"
#include "openmc/xml_interface.h"

namespace openmc {

//==============================================================================
// NuclideGridFilter implementation
//==============================================================================

void NuclideGridFilter::from_xml(pugi::xml_node node)
{
  if (!settings::run_CE) {
    fatal_error(fmt::format("Nuclide grid filter {} can only be used in "
                            "continuous-energy mode.",
      id()));
  }

  auto nuclides = get_node_array<std::string>(node, "nuclides");

  // 'all' expands to every nuclide that has been loaded
  if (nuclides.size() == 1 && nuclides[0] == "all") {
    nuclides.clear();
    for (const auto& nuc : data::nuclides) {
      nuclides.push_back(nuc->name_);
    }
  }

  vector<double> group_edges;
  if (check_for_node(node, "group_edges")) {
    group_edges = get_node_array<double>(node, "group_edges");
  }

  this->set_grid(nuclides, group_edges);
}

void NuclideGridFilter::set_grid(
  const vector<std::string>& nuclides, const vector<double>& group_edges)
{
  if (nuclides.empty()) {
    fatal_error(
      fmt::format("No nuclides were given for nuclide grid filter {}.", id()));
  }

  // Sort and remove duplicate group edges
  group_edges_ = group_edges;
  std::sort(group_edges_.begin(), group_edges_.end());
  group_edges_.erase(
    std::unique(group_edges_.begin(), group_edges_.end()), group_edges_.end());
  for (double e : group_edges_) {
    if (e < 0.0) {
      fatal_error(fmt::format(
        "Group edges on nuclide grid filter {} must be non-negative.", id()));
    }
  }

  nuclides_.clear();
  blocks_.clear();
  nuclide_block_.clear();

  int64_t offset = 0;
  for (const auto& name : nuclides) {
    auto it = data::nuclide_map.find(name);
    if (it == data::nuclide_map.end()) {
      fatal_error(fmt::format("Nuclide '{}' on nuclide grid filter {} is not "
                              "present in any material.",
        name, id()));
    }
    int i_nuclide = it->second;
    const auto& nuc = *data::nuclides[i_nuclide];

    // Windowed multipole data is not interpolated on the pointwise grid, so
    // the hat-function flux cannot reproduce it
    if (settings::temperature_multipole && nuc.multipole_) {
      fatal_error(fmt::format("Nuclide '{}' on nuclide grid filter {} uses "
                              "windowed multipole data, which is not "
                              "supported by this filter.",
        name, id()));
    }

    nuclides_.push_back(name);
    nuclide_block_.push_back(blocks_.size());

    for (int t = 0; t < nuc.kTs_.size(); ++t) {
      const auto& energy = nuc.grid_[t].energy;
      int n = energy.size();

      Block block;
      block.i_nuclide = i_nuclide;
      block.i_temp = t;
      block.offset = offset;

      if (group_edges_.empty()) {
        block.energy = energy;
        block.parent.resize(n);
        for (int i = 0; i < n; ++i)
          block.parent[i] = i;
      } else {
        block.position_left.resize(n);
        block.position_right.resize(n);
        for (int i = 0; i < n; ++i) {
          // A grid point that is also a group edge is split in two, unless the
          // grid already has a discontinuity (repeated energy) there
          bool split = std::binary_search(
                         group_edges_.begin(), group_edges_.end(), energy[i]) &&
                       !(i > 0 && energy[i - 1] == energy[i]) &&
                       !(i < n - 1 && energy[i + 1] == energy[i]);

          block.position_left[i] = block.energy.size();
          block.energy.push_back(energy[i]);
          block.parent.push_back(i);
          if (split) {
            block.energy.push_back(energy[i]);
            block.parent.push_back(i);
          }
          block.position_right[i] = block.energy.size() - 1;
          if (i == n - 1)
            break;

          // Insert group edges that fall strictly inside (E_i, E_{i+1}), each
          // as a pair of points
          auto first = std::upper_bound(
            group_edges_.begin(), group_edges_.end(), energy[i]);
          for (auto e = first; e != group_edges_.end() && *e < energy[i + 1];
            ++e) {
            for (int copy = 0; copy < 2; ++copy) {
              block.energy.push_back(*e);
              block.parent.push_back(i);
            }
          }
        }
      }

      offset += block.energy.size();
      blocks_.push_back(std::move(block));
    }
  }

  if (offset > std::numeric_limits<int>::max()) {
    fatal_error(fmt::format(
      "Nuclide grid filter {} has too many bins ({}).", id(), offset));
  }
  n_bins_ = offset;
}

void NuclideGridFilter::add_hat(const Block& block, int i_grid, double f,
  double E, double weight, FilterMatch& match) const
{
  int k = i_grid;
  double g = f;

  if (!block.position_left.empty()) {
    int a = block.position_right[i_grid];
    int b = block.position_left[i_grid + 1];
    k = a;
    if (b - a > 1) {
      // One or more group edges were inserted in this interval. Find the
      // sub-interval containing E and recompute the interpolation factor,
      // which is still linear in energy. Taking the last point at or below E
      // always selects the upper copy of a split edge, so the sub-interval
      // has non-zero width.
      const double* e = block.energy.data();
      k = a + static_cast<int>(upper_bound_index(e + a, e + b + 1, E));
      k = std::max(a, std::min(k, b - 1));
      g = (E - e[k]) / (e[k + 1] - e[k]);
    }
  }

  double w0 = weight * (1.0 - g);
  double w1 = weight * g;
  if (w0 != 0.0) {
    match.bins_.push_back(block.offset + k);
    match.weights_.push_back(w0);
  }
  if (w1 != 0.0) {
    match.bins_.push_back(block.offset + k + 1);
    match.weights_.push_back(w1);
  }
}

void NuclideGridFilter::get_all_bins(
  const Particle& p, TallyEstimator estimator, FilterMatch& match) const
{
  if (!p.type().is_neutron())
    return;

  // Pre-collision energy (equal to the current energy for track-length
  // estimators)
  double E = p.E_last();
  double sqrtkT = p.sqrtkT();

  for (int n = 0; n < nuclides_.size(); ++n) {
    const Block& first = blocks_[nuclide_block_[n]];
    const auto& micro = p.neutron_xs(first.i_nuclide);

    // If the particle's micro xs cache was evaluated at this energy and
    // temperature (always the case for nuclides in the current material),
    // reuse the grid index, temperature index and interpolation factor so
    // that the result matches a direct tally exactly.
    if (micro.last_E == E && micro.last_sqrtkT == sqrtkT &&
        micro.index_grid >= 0) {
      add_hat(blocks_[nuclide_block_[n] + micro.index_temp], micro.index_grid,
        micro.interp_factor, E, 1.0, match);
      continue;
    }

    // Otherwise look up the grid index without modifying the particle. With
    // temperature interpolation, rather than sampling a temperature, the
    // weight is split between the two bounding temperatures, which is exact
    // in expectation.
    const auto& nuc = *data::nuclides[first.i_nuclide];
    const auto& kTs = nuc.kTs_;
    double kT = sqrtkT * sqrtkT;
    int temps[2] {0, 0};
    double wgts[2] {1.0, 0.0};
    int n_temps = 1;

    switch (settings::temperature_method) {
    case TemperatureMethod::NEAREST: {
      double max_diff = INFTY;
      for (int t = 0; t < kTs.size(); ++t) {
        double diff = std::abs(kTs[t] - kT);
        if (diff < max_diff) {
          temps[0] = t;
          max_diff = diff;
        }
      }
    } break;

    case TemperatureMethod::INTERPOLATION:
      if (kT < kTs.front()) {
        temps[0] = 0;
      } else if (kT >= kTs.back()) {
        temps[0] = kTs.size() - 1;
      } else {
        int t = 0;
        for (; t < kTs.size() - 1; ++t) {
          if (kTs[t] <= kT && kT < kTs[t + 1])
            break;
        }
        double ft = (kT - kTs[t]) / (kTs[t + 1] - kTs[t]);
        temps[0] = t;
        temps[1] = t + 1;
        wgts[0] = 1.0 - ft;
        wgts[1] = ft;
        n_temps = 2;
      }
      break;
    }

    for (int j = 0; j < n_temps; ++j) {
      int t = temps[j];
      const auto& energy = nuc.grid_[t].energy;

      // Same grid search as Nuclide::calculate_xs
      int i_grid;
      if (E < energy.front()) {
        i_grid = 0;
      } else if (E > energy.back()) {
        i_grid = energy.size() - 2;
      } else {
        i_grid = lower_bound_index(energy.begin(), energy.end(), E);
      }
      if (energy[i_grid] == energy[i_grid + 1])
        ++i_grid;
      double f = (E - energy[i_grid]) / (energy[i_grid + 1] - energy[i_grid]);

      add_hat(blocks_[nuclide_block_[n] + t], i_grid, f, E, wgts[j], match);
    }
  }
}

void NuclideGridFilter::to_statepoint(hid_t filter_group) const
{
  Filter::to_statepoint(filter_group);
  write_dataset(filter_group, "nuclides", nuclides_);
  if (!group_edges_.empty()) {
    write_dataset(filter_group, "group_edges", group_edges_);
  }

  // Describe each (nuclide, temperature) block
  vector<int> block_nuclide;
  vector<double> block_kT;
  vector<int> block_offset;
  vector<double> energy;
  vector<int> parent;
  int i_block = 0;
  for (int n = 0; n < nuclides_.size(); ++n) {
    int end =
      (n + 1 < nuclide_block_.size()) ? nuclide_block_[n + 1] : blocks_.size();
    for (; i_block < end; ++i_block) {
      const auto& block = blocks_[i_block];
      const auto& nuc = *data::nuclides[block.i_nuclide];
      block_nuclide.push_back(n);
      block_kT.push_back(nuc.kTs_[block.i_temp]);
      block_offset.push_back(block.offset);
      energy.insert(energy.end(), block.energy.begin(), block.energy.end());
      parent.insert(parent.end(), block.parent.begin(), block.parent.end());
    }
  }
  write_dataset(filter_group, "block_nuclide", block_nuclide);
  write_dataset(filter_group, "block_kT", block_kT);
  write_dataset(filter_group, "block_offset", block_offset);
  write_dataset(filter_group, "energy", energy);
  write_dataset(filter_group, "parent", parent);
}

std::string NuclideGridFilter::text_label(int bin) const
{
  // Find the block containing this bin
  auto it = std::upper_bound(blocks_.begin(), blocks_.end(), bin,
    [](int b, const Block& block) { return b < block.offset; });
  const auto& block = *(it - 1);
  const auto& nuc = *data::nuclides[block.i_nuclide];
  int k = bin - block.offset;
  return fmt::format("Nuclide Grid {} T = {:.1f} K, E = {:.6e} eV", nuc.name_,
    nuc.kTs_[block.i_temp] / K_BOLTZMANN, block.energy[k]);
}

} // namespace openmc
