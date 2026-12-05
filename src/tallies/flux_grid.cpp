#include "openmc/tallies/flux_grid.h"

#include <algorithm> // for fill
#include <cmath>     // for abs

#include <fmt/core.h>

#include "openmc/constants.h"
#include "openmc/error.h"
#include "openmc/nuclide.h"
#include "openmc/particle.h"
#include "openmc/reaction.h"
#include "openmc/search.h"
#include "openmc/settings.h"
#include "openmc/tallies/filter.h"
#include "openmc/tallies/tally.h"

namespace openmc {

namespace {

//! Determine the temperature indices (and weights) of a nuclide for an event
//! whose cross sections were not evaluated during transport, i.e., a nuclide
//! that is not in the current material. This follows the temperature
//! selection in Nuclide::calculate_xs, except that with temperature
//! interpolation the weight is split between the two bounding temperatures
//! instead of sampling one of them. Both give the same expected rate, but the
//! split avoids consuming random numbers, which would change the particle's
//! random number stream and therefore the rest of the simulation.
//
//! \param[in] kTs Temperatures of the nuclide in eV
//! \param[in] kT Temperature of the event in eV
//! \param[out] temps Temperature indices to score to
//! \param[out] wgts Fraction of the event's weight for each temperature
//! \return Number of temperatures to score to (1 or 2)
int select_temperatures(
  const vector<double>& kTs, double kT, int temps[2], double wgts[2])
{
  temps[0] = 0;
  wgts[0] = 1.0;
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
    return 1;
  }

  case TemperatureMethod::INTERPOLATION:
    if (kT < kTs.front()) {
      temps[0] = 0;
      return 1;
    } else if (kT >= kTs.back()) {
      temps[0] = kTs.size() - 1;
      return 1;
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
      return 2;
    }
  }
  return 1;
}

//! Add the two hat-function contributions of an event to a flux array. With
//! the event between grid points k and k+1 at interpolation factor f, point k
//! receives (1-f) of the weight and point k+1 receives f. The flux array is
//! shared by all threads, hence the atomic updates.
inline void add_hat(double* v, int64_t k, double f, double weight)
{
  double w0 = weight * (1.0 - f);
  double w1 = weight * f;
  if (w0 != 0.0) {
#pragma omp atomic
    v[k] += w0;
  }
  if (w1 != 0.0) {
#pragma omp atomic
    v[k + 1] += w1;
  }
}

//! A hat-function contribution waiting to be added to a flux array
struct QueuedHat {
  double* v;
  int64_t k;
  double f;
  double weight;
};

//! Contributions of the current event, per thread
thread_local vector<QueuedHat> hat_queue;

//! Queue a hat-function contribution and prefetch the memory it will update
inline void queue_hat(double* v, int64_t k, double f, double weight)
{
  __builtin_prefetch(v + k, 1);
  __builtin_prefetch(v + k + 1, 1);
  hat_queue.push_back({v, k, f, weight});
}

} // namespace

//==============================================================================
// FluxGrid implementation
//==============================================================================

FluxGrid::FluxGrid(Tally& tally) : id_ {tally.id_}, results_ {&tally.results_}
{
  if (!settings::run_CE) {
    fatal_error(fmt::format(
      "Tally {} has a flux grid, which requires continuous-energy mode.", id_));
  }
  if (tally.estimator_ == TallyEstimator::ANALOG) {
    fatal_error(fmt::format("Tally {} has a flux grid, which requires a "
                            "track-length or collision estimator.",
      id_));
  }
  if (tally.multiply_density()) {
    fatal_error(fmt::format(
      "Tally {} has a flux grid, which requires multiply_density to be False.",
      id_));
  }
  if (tally.deriv_ != C_NONE) {
    fatal_error(fmt::format(
      "Tally {} has a flux grid and cannot have a derivative.", id_));
  }
  for (auto ftype : tally.filter_types()) {
    if (ftype == FilterType::ENERGY_OUT || ftype == FilterType::MU ||
        ftype == FilterType::MUSURFACE || ftype == FilterType::REACTION ||
        ftype == FilterType::PARTICLE_PRODUCTION ||
        ftype == FilterType::DELAYED_GROUP || ftype == FilterType::LEGENDRE) {
      fatal_error(fmt::format("Tally {} has a flux grid, which cannot be "
                              "combined with post-collision or "
                              "reaction-dependent filters.",
        id_));
    }
  }

  // Nuclides
  for (int i_nuclide : tally.nuclides_) {
    if (i_nuclide < 0) {
      fatal_error(fmt::format("Tally {} has a flux grid and cannot use the "
                              "'total' nuclide.",
        id_));
    }
    const auto& nuc = *data::nuclides[i_nuclide];

    // Windowed multipole data is not interpolated on the pointwise grid, so
    // the hat-function flux cannot reproduce it
    if (settings::temperature_multipole && nuc.multipole_) {
      fatal_error(fmt::format("Nuclide {} on tally {} uses windowed multipole "
                              "data, which a flux grid does not support.",
        nuc.name_, id_));
    }
    i_nuclides_.push_back(i_nuclide);
  }

  // Scores
  for (int score : tally.scores_) {
    using Kind = ScoreXS::Kind;
    switch (score) {
    case SCORE_TOTAL:
      scores_.push_back({Kind::COLUMN, Nuclide::XS_TOTAL});
      break;
    case SCORE_ABSORPTION:
      scores_.push_back({Kind::COLUMN, Nuclide::XS_ABSORPTION});
      break;
    case SCORE_FISSION:
      scores_.push_back({Kind::COLUMN, Nuclide::XS_FISSION});
      break;
    case SCORE_NU_FISSION:
      scores_.push_back({Kind::COLUMN, Nuclide::XS_NU_FISSION});
      break;
    case SCORE_SCATTER:
      scores_.push_back({Kind::SCATTER, 0});
      break;
    case HEATING:
    case HEATING_LOCAL:
    case COHERENT:
    case INCOHERENT:
    case PHOTOELECTRIC:
    case PAIR_PROD:
      fatal_error(
        fmt::format("Score '{}' on tally {} is not supported with a flux grid.",
          reaction_name(score), id_));
      break;
    default:
      if (score < ELASTIC ||
          score >=
            static_cast<int>(data::nuclides[0]->reaction_index_.size())) {
        fatal_error(fmt::format(
          "Score '{}' on tally {} is not supported with a flux grid.",
          reaction_name(score), id_));
      }
      scores_.push_back({Kind::REACTION, score});

      // Reaction cross sections are zero below their threshold. If one does
      // not start from zero at its threshold, it is not linear in the
      // interval just below and the contracted rate is slightly different
      // from what a direct tally gives.
      for (int i_nuclide : i_nuclides_) {
        const auto& nuc = *data::nuclides[i_nuclide];
        auto index = nuc.reaction_index_[score];
        if (index >= nuc.reactions_.size())
          continue;
        for (const auto& x : nuc.reactions_[index]->xs_) {
          if (x.threshold > 0 && !x.value.empty() && x.value[0] != 0.0) {
            warning(fmt::format("Reaction '{}' of {} does not start from "
                                "zero at its threshold, so its rate on "
                                "tally {} will differ slightly from a direct "
                                "tally.",
              reaction_name(score), nuc.name_, id_));
            break;
          }
        }
      }
    }
  }

  // Lay out the grid points of each nuclide at each of its temperatures one
  // after the other
  n_bins_ = 0;
  for (int i_nuclide : i_nuclides_) {
    const auto& nuc = *data::nuclides[i_nuclide];
    nuclide_block_.push_back(offset_.size());
    for (int t = 0; t < nuc.kTs_.size(); ++t) {
      offset_.push_back(n_bins_);
      n_bins_ += nuc.grid_[t].energy.size();
    }
  }

  // One flux array per filter bin combination
  n_filter_bins_ = tally.n_filter_bins();
  values_.assign(n_filter_bins_ * n_bins_, 0.0);
  touched_.assign(n_filter_bins_, 0);
}

void FluxGrid::score(const Particle& p, int64_t filter_index, double weight)
{
  if (!p.type().is_neutron() || weight == 0.0)
    return;

  double* v = values_.data() + filter_index * n_bins_;
  if (!touched_[filter_index]) {
#pragma omp atomic write
    touched_[filter_index] = 1;
  }

  // Energy and temperature at which the event's cross sections are evaluated:
  // the pre-collision energy, which is also what direct tallies use (for
  // track-length estimators it equals the current energy)
  double E = p.E_last();
  double sqrtkT = p.sqrtkT();

  for (int n = 0; n < i_nuclides_.size(); ++n) {
    int i_nuclide = i_nuclides_[n];
    const auto& micro = p.neutron_xs(i_nuclide);

    // If the particle's micro xs cache was evaluated at this energy and
    // temperature (always the case for nuclides in the current material),
    // reuse the grid index, temperature index and interpolation factor so
    // that the result matches a direct tally exactly.
    if (micro.last_E == E && micro.last_sqrtkT == sqrtkT &&
        micro.index_grid >= 0 && micro.index_temp >= 0) {
      int64_t offset = offset_[nuclide_block_[n] + micro.index_temp];
      queue_hat(v, offset + micro.index_grid, micro.interp_factor, weight);

      // In the unresolved resonance range (probability tables) and the
      // thermal range (S(a,b) data), transport used cross sections that are
      // not the smooth ones on the grid. The contraction will use the smooth
      // ones for this event, so add the difference directly to the results.
      if (micro.use_ptable || micro.index_sab != C_NONE)
        this->score_xs_correction(micro, i_nuclide, n, filter_index, weight);
      continue;
    }

    // Otherwise (a nuclide that is not in the current material), look up the
    // grid index without modifying the particle's cross section cache
    const auto& nuc = *data::nuclides[i_nuclide];
    int temps[2];
    double wgts[2];
    int n_temps = select_temperatures(nuc.kTs_, sqrtkT * sqrtkT, temps, wgts);

    for (int j = 0; j < n_temps; ++j) {
      int t = temps[j];
      const auto& energy = nuc.grid_[t].energy;

      // Same grid search as Nuclide::calculate_xs. Below or above the grid,
      // f falls outside [0, 1], which linearly extrapolates the cross section
      // in the same way the direct calculation does. At a discontinuity
      // (repeated energy), the upper copy is used so that the interval has
      // non-zero width.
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

      queue_hat(
        v, offset_[nuclide_block_[n] + t] + i_grid, f, weight * wgts[j]);
    }
  }

  // Apply the queued contributions. Their cache lines were prefetched when
  // queued, so the atomic updates (which cannot overlap their memory accesses
  // with each other) mostly hit the cache instead of waiting on main memory
  // one at a time.
  for (const auto& h : hat_queue) {
    add_hat(h.v, h.k, h.f, h.weight);
  }
  hat_queue.clear();
}

void FluxGrid::score_xs_correction(const NuclideMicroXS& micro, int i_nuclide,
  int n, int64_t filter_index, double weight)
{
  const auto& nuc = *data::nuclides[i_nuclide];
  const auto& xs = nuc.xs_[micro.index_temp];
  int i = micro.index_grid;
  double f = micro.interp_factor;

  // Smooth cross section of a column of Nuclide::xs_ at this event, which is
  // what the contraction of the hat-function flux gives
  auto smooth = [&](int column) {
    return (1.0 - f) * xs(i, column) + f * xs(i + 1, column);
  };

  int n_scores = scores_.size();
  for (int s = 0; s < n_scores; ++s) {
    const auto& score = scores_[s];

    // Cross section a direct tally uses (see score_general_ce_nonanalog and
    // get_nuclide_xs) minus the smooth one. Nuclide::calculate_urr_xs
    // replaces the elastic, capture and fission cross sections (and therefore
    // the total, absorption and nu-fission), and Nuclide::calculate_sab_xs
    // replaces the elastic and total ones. Other reactions are unchanged.
    double delta = 0.0;
    switch (score.kind) {
    case ScoreXS::Kind::COLUMN:
      if (score.value == Nuclide::XS_TOTAL) {
        delta = micro.total - smooth(Nuclide::XS_TOTAL);
      } else if (score.value == Nuclide::XS_ABSORPTION) {
        delta = micro.absorption - smooth(Nuclide::XS_ABSORPTION);
      } else if (score.value == Nuclide::XS_FISSION) {
        delta = micro.fission - smooth(Nuclide::XS_FISSION);
      } else if (score.value == Nuclide::XS_NU_FISSION) {
        delta = micro.nu_fission - smooth(Nuclide::XS_NU_FISSION);
      }
      break;
    case ScoreXS::Kind::SCATTER:
      delta = (micro.total - micro.absorption) -
              (smooth(Nuclide::XS_TOTAL) - smooth(Nuclide::XS_ABSORPTION));
      break;
    case ScoreXS::Kind::REACTION:
      if ((score.value == N_GAMMA && micro.use_ptable) ||
          score.value == ELASTIC) {
        auto index = nuc.reaction_index_[score.value];
        double rx_smooth = 0.0;
        if (index < nuc.reactions_.size()) {
          rx_smooth = nuc.reactions_[index]->xs(micro);
        }
        double rx_urr = (score.value == N_GAMMA)
                          ? micro.absorption - micro.fission
                          : micro.elastic;
        delta = rx_urr - rx_smooth;
      }
      break;
    }

    if (delta != 0.0) {
#pragma omp atomic
      results_->operator()(
        filter_index, n * n_scores + s, TallyResult::VALUE) += weight * delta;
    }
  }
}

double FluxGrid::dot(
  int i_nuclide, int i_temp, const ScoreXS& score, const double* phi) const
{
  const auto& nuc = *data::nuclides[i_nuclide];
  int n = nuc.grid_[i_temp].energy.size();
  double sum = 0.0;

  // Each loop is the discrete form of integral(sigma(E) * phi(E) dE) for a
  // cross section that is linear between grid points
  switch (score.kind) {
  case ScoreXS::Kind::COLUMN: {
    // Fission columns of non-fissionable nuclides are zero, so skip them
    if (!nuc.fissionable_ && (score.value == Nuclide::XS_FISSION ||
                               score.value == Nuclide::XS_NU_FISSION))
      return 0.0;
    const auto& xs = nuc.xs_[i_temp];
    for (int i = 0; i < n; ++i)
      sum += xs(i, score.value) * phi[i];
    break;
  }

  case ScoreXS::Kind::SCATTER: {
    const auto& xs = nuc.xs_[i_temp];
    for (int i = 0; i < n; ++i)
      sum +=
        (xs(i, Nuclide::XS_TOTAL) - xs(i, Nuclide::XS_ABSORPTION)) * phi[i];
    break;
  }

  case ScoreXS::Kind::REACTION: {
    // A nuclide without this reaction contributes nothing, as in a direct
    // tally. Reaction cross sections are stored from their threshold index
    // onwards and are zero below it.
    auto index = nuc.reaction_index_[score.value];
    if (index >= nuc.reactions_.size())
      return 0.0;
    const auto& rx = nuc.reactions_[index]->xs_[i_temp];
    const double* p = phi + rx.threshold;
    for (int i = 0; i < rx.value.size(); ++i)
      sum += rx.value[i] * p[i];
    break;
  }
  }
  return sum;
}

void FluxGrid::contract(Tally& tally)
{
  // Filter bin combinations that were scored to during this batch
  vector<int64_t> combos;
  for (int64_t c = 0; c < n_filter_bins_; ++c) {
    if (touched_[c])
      combos.push_back(c);
  }
  if (combos.empty())
    return;

  int n_nuc = i_nuclides_.size();
  int n_scores = scores_.size();
  int64_t n_jobs = combos.size() * n_nuc;

  // Enumerate (filter bin, nuclide) pairs so that work is spread over threads
  // even with a single filter bin. Each pair writes to distinct results, in
  // the same layout as direct scoring: the score index of nuclide n and score
  // s is n * n_scores + s. The rates are added to VALUE unnormalized, just as
  // direct scoring leaves them, so Tally::accumulate treats them identically.
#pragma omp parallel
  {
#pragma omp for schedule(dynamic)
    for (int64_t job = 0; job < n_jobs; ++job) {
      int64_t c = combos[job / n_nuc];
      int n = job % n_nuc;
      const double* v = values_.data() + c * n_bins_;
      int i_nuclide = i_nuclides_[n];
      const auto& nuc = *data::nuclides[i_nuclide];

      for (int t = 0; t < nuc.kTs_.size(); ++t) {
        // Flux on the nuclide's grid points at this temperature. Rates at
        // different temperatures add up, since each event scored to the
        // temperature(s) used for its cross sections.
        const double* flux = v + offset_[nuclide_block_[n] + t];

        for (int s = 0; s < n_scores; ++s) {
          tally.results_(c, n * n_scores + s, TallyResult::VALUE) +=
            this->dot(i_nuclide, t, scores_[s], flux);
        }
      }
    }

    // Clear the flux so that the next batch is an independent realization
#pragma omp for
    for (int64_t j = 0; j < combos.size(); ++j) {
      int64_t c = combos[j];
      std::fill(values_.begin() + c * n_bins_,
        values_.begin() + (c + 1) * n_bins_, 0.0);
      touched_[c] = 0;
    }
  }
}

void FluxGrid::reset()
{
  std::fill(values_.begin(), values_.end(), 0.0);
  std::fill(touched_.begin(), touched_.end(), 0);
}

} // namespace openmc
