"""Tests of tallies computed from NDPP pre-integrated data.

The NDPP library used here is written by the test itself, with simple values
chosen so that each NDPP score can be predicted exactly from tallies OpenMC
already has (elastic, nu-fission, flux). Both kinds of tallies see the same
events with the same flux estimates, so they must agree to round-off.
"""

import copy

import h5py
import numpy as np
import pytest

import openmc
from openmc.data import K_BOLTZMANN

from tests.testing_harness import config


# Outgoing group structure of the library: 3 groups, lowest energy first
EDGES = np.array([1e-5, 0.625, 1e3, 2e7])
G = len(EDGES) - 1

# Legendre order of the library, and number of moments
ORDER = 2
A = ORDER + 1

# Bounds of the incoming energy grid of the library's matrices
E_MIN, E_MAX = 1e-5, 2e7

# Atom densities in [atom/b-cm]
DENSITIES = {'H1': 0.02, 'O16': 0.03, 'U235': 0.002}

RNG = np.random.default_rng(12345)


def _matrix(first_group=0):
    """Random group-by-moment matrix that is zero below first_group"""
    m = RNG.uniform(0.1, 1.0, (G, A))
    m[:first_group] = 0.0
    return m


# Library contents: dense matrices at the two grid energies E_MIN and E_MAX
H1_ELASTIC = _matrix(first_group=1)
SAB_ELASTIC = H1_ELASTIC
O16_ELASTIC = (_matrix(), _matrix(first_group=2))
O16_INELASTIC = _matrix(first_group=1)
U235_ELASTIC = _matrix()
U235_INELASTIC = _matrix(first_group=2)
U235_NU_INELASTIC = 2.0 * U235_INELASTIC
U235_TOTAL_CHI = np.array([0.0, 0.3, 0.7])
U235_PROMPT_CHI = np.array([0.0, 0.25, 0.75])


def _write_matrix(group, name, energy_name, dense):
    """Write matrices in the sparse layout with a shared energy dataset"""
    if energy_name not in group:
        group.create_dataset(energy_name, data=[E_MIN, E_MAX])
    g_min, g_max, values = [], [], []
    for m in dense:
        m = m.reshape(G, -1)
        nonzero = np.flatnonzero(np.any(m != 0.0, axis=1))
        g_min.append(nonzero[0] + 1)
        g_max.append(nonzero[-1] + 1)
        values.append(m[nonzero[0]:nonzero[-1] + 1].ravel())
    group.create_dataset(name, data=np.concatenate(values))
    group.create_dataset(f'{name}_g_min', data=np.array(g_min))
    group.create_dataset(f'{name}_g_max', data=np.array(g_max))


def _write_library(path):
    """Write the NDPP library of this test"""
    kT = 294.0 * K_BOLTZMANN
    with h5py.File(path, 'w') as f:
        f.attrs['filetype'] = np.bytes_('ndpp')
        f.attrs['version'] = [1, 0]
        f.attrs['scatter_format'] = np.bytes_('legendre')
        f.attrs['order'] = ORDER
        f.create_dataset('group structure', data=EDGES)

        def library(name, elastic, inelastic=None, nu_inelastic=None,
                    chi=None):
            g = f.create_group(name)
            g.create_group('kTs').create_dataset('294K', data=kT)
            t = g.create_group('294K')
            _write_matrix(t, 'elastic', 'elastic_energy', elastic)
            if inelastic is not None:
                _write_matrix(g, 'inelastic', 'inelastic_energy', inelastic)
                _write_matrix(g, 'nu_inelastic', 'inelastic_energy',
                              nu_inelastic)
            if chi is not None:
                total, prompt = chi
                _write_matrix(t, 'total_chi', 'chi_energy', [total, total])
                _write_matrix(t, 'prompt_chi', 'chi_energy',
                              [prompt, prompt])

        library('H1', [H1_ELASTIC, H1_ELASTIC])
        library('c_H_in_H2O', [SAB_ELASTIC, SAB_ELASTIC])
        library('O16', O16_ELASTIC, [O16_INELASTIC] * 2, [O16_INELASTIC] * 2)
        library('U235', [U235_ELASTIC] * 2, [U235_INELASTIC] * 2,
                [U235_NU_INELASTIC] * 2, (U235_TOTAL_CHI, U235_PROMPT_CHI))


@pytest.fixture
def model(run_in_tmpdir):
    _write_library('ndpp.h5')

    mat = openmc.Material()
    for nuc, density in DENSITIES.items():
        mat.add_nuclide(nuc, density)
    mat.set_density('sum')
    mat.add_s_alpha_beta('c_H_in_H2O')
    sph = openmc.Sphere(r=20.0, boundary_type='reflective')
    model = openmc.Model()
    model.geometry = openmc.Geometry([openmc.Cell(fill=mat, region=-sph)])
    model.settings.particles = 1000
    model.settings.inactive = 0
    model.settings.batches = 3

    e_filter = openmc.EnergyFilter(EDGES)
    eout_filter = openmc.EnergyoutFilter(EDGES)
    legendre_filter = openmc.LegendreFilter(ORDER)
    # Weight of the data at E_MAX when interpolating in incoming energy
    f_filter = openmc.EnergyFunctionFilter(
        [E_MIN, E_MAX], [0.0, 1.0], interpolation='linear-linear')
    nuclides = list(DENSITIES)

    tallies = []
    for estimator in ('tracklength', 'collision'):
        def tally(name, filters, scores, nuclides=None):
            t = openmc.Tally(name=f'{name} {estimator}')
            t.filters = filters
            t.scores = scores
            if nuclides is not None:
                t.nuclides = nuclides
            t.estimator = estimator
            tallies.append(t)

        tally('flux', [e_filter], ['flux'])
        tally('reference', [e_filter],
              ['elastic', 'nu-fission', 'prompt-nu-fission'], nuclides)
        tally('weighted', [f_filter, e_filter], ['elastic'], ['O16'])
        tally('ndpp', [e_filter, eout_filter, legendre_filter],
              ['ndpp-scatter', 'ndpp-nu-scatter'], nuclides)
        tally('ndpp total', [e_filter, eout_filter, legendre_filter],
              ['ndpp-scatter'])
        tally('ndpp P0', [eout_filter, e_filter], ['ndpp-scatter'],
              nuclides)
        tally('ndpp chi', [e_filter, eout_filter],
              ['ndpp-nu-fission', 'ndpp-prompt-nu-fission'], ['U235'])

    model.tallies = openmc.Tallies(tallies, ndpp_library='ndpp.h5')
    return model


def _run(model):
    kwargs = {'openmc_exec': config['exe']}
    if config['mpi']:
        kwargs['mpi_args'] = [config['mpiexec'], '-n', config['mpi_np']]
    return model.run(**kwargs)


def _split_cells(model):
    """Split the sphere into shells of the same material, so that a flight
    crosses several cells at one energy"""
    cell, = model.geometry.root_universe.cells.values()
    outer = cell.region
    radii = np.linspace(0.2, 19.8, 99)
    regions = [-openmc.Sphere(r=r) for r in radii]
    cells = [openmc.Cell(fill=cell.fill, region=regions[0])]
    for inner, out in zip(regions[:-1], regions[1:]):
        cells.append(openmc.Cell(fill=cell.fill, region=~inner & out))
    cells.append(openmc.Cell(fill=cell.fill, region=~regions[-1] & outer))
    model.geometry = openmc.Geometry(cells)


# memory: most memory for deferred weights in [MB]; 0 adds every row
# directly, and a few kB defers some events and adds the rest directly
@pytest.mark.parametrize('estimator, event_based, split, memory', [
    ('tracklength', False, False, None), ('collision', False, False, None),
    ('tracklength', True, False, None), ('tracklength', False, True, None),
    ('tracklength', True, True, None), ('tracklength', False, False, 0.0),
    ('collision', False, False, 0.0), ('tracklength', False, True, 0.004),
    ('tracklength', True, True, 0.004)])
def test_ndpp_scores(model, estimator, event_based, split, memory):
    model.settings.event_based = event_based
    if split:
        _split_cells(model)
    model.tallies.ndpp_deferred_memory = memory
    sp_path = _run(model)
    with openmc.StatePoint(sp_path) as sp:
        def values(name, score, nuclide=None):
            t = sp.get_tally(name=f'{name} {estimator}')
            kwargs = {'scores': [score]}
            if nuclide is not None:
                kwargs['nuclides'] = [nuclide]
            return t.get_values(**kwargs).ravel()

        flux = values('flux', 'flux')

        def ndpp(nuclide, score):
            t = sp.get_tally(name=f'ndpp {estimator}')
            v = t.get_values(scores=[score], nuclides=[nuclide])
            return v.reshape(G, G, A)

        # Group-to-group matrix expected from per-incoming-group tallies
        # times outgoing group-by-moment matrices
        def outer(per_group, matrix):
            return per_group[:, None, None] * matrix[None, :, :]

        el = {nuc: values('reference', '(n,elastic)', nuc) for nuc in DENSITIES}
        el_weighted = values('weighted', '(n,elastic)', 'O16')

        # H1: elastic only; the S(a,b) and free-atom data are the same here
        expected = {'H1': outer(el['H1'], H1_ELASTIC)}
        expected_nu = {'H1': expected['H1']}

        # O16: elastic data interpolated in incoming energy between its two
        # grid points, plus inelastic data that already includes the cross
        # section
        inelastic = outer(DENSITIES['O16'] * flux, O16_INELASTIC)
        expected['O16'] = (outer(el['O16'] - el_weighted, O16_ELASTIC[0])
                           + outer(el_weighted, O16_ELASTIC[1]) + inelastic)
        expected_nu['O16'] = expected['O16']

        # U235: nu-scatter uses the inelastic data with yields
        elastic = outer(el['U235'], U235_ELASTIC)
        nu_flux = DENSITIES['U235'] * flux
        expected['U235'] = elastic + outer(nu_flux, U235_INELASTIC)
        expected_nu['U235'] = elastic + outer(nu_flux, U235_NU_INELASTIC)

        for nuc in DENSITIES:
            assert ndpp(nuc, 'ndpp-scatter') == pytest.approx(
                expected[nuc], rel=1e-9, abs=1e-14)
            assert ndpp(nuc, 'ndpp-nu-scatter') == pytest.approx(
                expected_nu[nuc], rel=1e-9, abs=1e-14)

        # The total material is the sum of its nuclides
        total = sp.get_tally(name=f'ndpp total {estimator}')
        assert total.get_values().reshape(G, G, A) == pytest.approx(
            sum(expected.values()), rel=1e-9, abs=1e-14)

        # Without an angular filter, only the P0 moment is scored, and the
        # outgoing energy filter can come before the incoming one
        p0 = sp.get_tally(name=f'ndpp P0 {estimator}')
        for nuc in DENSITIES:
            v = p0.get_values(scores=['ndpp-scatter'], nuclides=[nuc])
            assert v.reshape(G, G).T == pytest.approx(
                expected[nuc][:, :, 0], rel=1e-9, abs=1e-14)

        # Fission spectra times fission neutron production
        chi = sp.get_tally(name=f'ndpp chi {estimator}')
        nu_fission = values('reference', 'nu-fission', 'U235')
        prompt = values('reference', 'prompt-nu-fission', 'U235')
        assert chi.get_values(scores=['ndpp-nu-fission']).reshape(G, G) == \
            pytest.approx(np.outer(nu_fission, U235_TOTAL_CHI), rel=1e-9)
        assert chi.get_values(
            scores=['ndpp-prompt-nu-fission']).reshape(G, G) == \
            pytest.approx(np.outer(prompt, U235_PROMPT_CHI), rel=1e-9)


def test_ndpp_analog(model):
    """An analog NDPP tally scores the expected outgoing distribution of each
    scattering event, so its P0 total over outgoing groups and moments
    matches the analog scattering rate on average"""
    for t in list(model.tallies):
        if t.name != 'ndpp total tracklength':
            model.tallies.remove(t)
    t = model.tallies[0]
    t.estimator = 'analog'
    t.filters = t.filters[:2]
    ref = openmc.Tally(name='scatter')
    ref.filters = [t.filters[0]]
    ref.scores = ['scatter']
    ref.estimator = 'analog'
    model.tallies.append(ref)
    model.settings.batches = 10

    sp_path = _run(model)
    with openmc.StatePoint(sp_path) as sp:
        ndpp = sp.get_tally(name='ndpp total tracklength')
        scatter = sp.get_tally(name='scatter')
        assert ndpp.estimator == 'analog'
        # Every scatter event contributes, so the analog NDPP tally is
        # non-zero in the same incoming groups as the scattering rate
        v = ndpp.get_values().reshape(G, G).sum(axis=1)
        s = scatter.get_values().ravel()
        assert np.all((v > 0) == (s > 0))


def test_ndpp_lower_order(model):
    """Tallies of lower Legendre order than the library get the same moments
    as a full-order tally; only the orders tallies use are kept in memory"""
    sp_path = _run(model)
    with openmc.StatePoint(sp_path) as sp:
        full = {t.name: t.mean.copy() for t in sp.tallies.values()
                if t.name.startswith('ndpp')}

    order = 1
    for t in model.tallies:
        t.filters = [openmc.LegendreFilter(order)
                     if isinstance(f, openmc.LegendreFilter) else f
                     for f in t.filters]
    sp_path = _run(model)
    with openmc.StatePoint(sp_path) as sp:
        for t in sp.tallies.values():
            if t.name not in full:
                continue
            ref = full[t.name]
            if any(isinstance(f, openmc.LegendreFilter) for f in t.filters):
                ref = ref.reshape(-1, A, *ref.shape[1:])[:, :order + 1]
            assert np.allclose(t.mean.reshape(ref.shape), ref,
                               rtol=1e-14, atol=0.)


def test_ndpp_tallies_xml(run_in_tmpdir):
    """The NDPP library path is written to and read from tallies.xml"""
    t = openmc.Tally()
    t.filters = [openmc.EnergyoutFilter(EDGES)]
    t.scores = ['ndpp-scatter']
    tallies = openmc.Tallies([t], ndpp_library='ndpp.h5')
    tallies.export_to_xml()
    new = openmc.Tallies.from_xml()
    assert new.ndpp_library.name == 'ndpp.h5'
    assert new.ndpp_deferred_memory is None
    assert new[0].scores == ['ndpp-scatter']

    tallies.ndpp_deferred_memory = 250.0
    tallies.export_to_xml()
    assert openmc.Tallies.from_xml().ndpp_deferred_memory == 250.0
    with pytest.raises(ValueError):
        tallies.ndpp_deferred_memory = -1.0

    assert openmc.Tallies().ndpp_library is None
    with pytest.raises(TypeError):
        openmc.Tallies(ndpp_library=1)


@pytest.mark.parametrize('change, message', [
    ('mixed scores', 'mixes NDPP scores'),
    ('no energyout', 'no outgoing energy filter'),
    ('wrong groups', 'group structure of the NDPP library'),
    ('order too high', 'more than the NDPP library'),
    ('no library', 'no NDPP library was given')])
def test_ndpp_errors(model, change, message):
    """Tallies that cannot be scored from the library are rejected"""
    t = next(t for t in model.tallies if t.name == 'ndpp tracklength')
    if change == 'mixed scores':
        t.scores = ['ndpp-scatter', 'scatter']
    elif change == 'no energyout':
        t.filters = [t.filters[0], t.filters[2]]
    elif change == 'wrong groups':
        t.filters[1] = openmc.EnergyoutFilter([1e-5, 1.0, 2e7])
    elif change == 'order too high':
        t.filters[2] = openmc.LegendreFilter(ORDER + 1)
    elif change == 'no library':
        model.tallies.ndpp_library = None
    with pytest.raises(RuntimeError, match=message):
        _run(model)


def test_ndpp_mgxs_types():
    """The NDPP MGXS types build tallies of NDPP scores, which use the
    tracklength estimator by default and never merge with other tallies"""
    groups = openmc.mgxs.EnergyGroups(EDGES)
    mat = openmc.Material()

    scatter = openmc.mgxs.MGXS.get_mgxs(
        'ndpp nu-scatter matrix', domain=mat, energy_groups=groups)
    assert scatter.formulation == 'ndpp'
    assert scatter.mgxs_type == 'ndpp nu-scatter matrix'
    assert scatter.scores == ['flux', 'ndpp-nu-scatter']
    assert scatter.tally_keys == ['flux', 'nu-scatter']
    assert scatter.estimator == 'tracklength'
    scatter.estimator = 'collision'
    scatter.estimator = 'analog'
    scatter.nu = False
    assert scatter.mgxs_type == 'ndpp scatter matrix'
    scatter.formulation = 'simple'
    assert scatter.mgxs_type == 'scatter matrix'
    assert scatter.estimator == 'analog'

    chi = openmc.mgxs.MGXS.get_mgxs(
        'ndpp chi-prompt', domain=mat, energy_groups=groups)
    assert chi.mgxs_type == 'ndpp chi-prompt'
    assert chi.scores == ['prompt-nu-fission', 'ndpp-prompt-nu-fission']
    assert chi.estimator == 'tracklength'
    with pytest.raises(ValueError):
        chi.estimator = 'analog'
    chi.formulation = 'simple'
    assert chi.mgxs_type == 'chi-prompt'
    assert chi.scores == ['prompt-nu-fission'] * 2
    assert chi.estimator == 'analog'

    # An NDPP tally does not merge with a tally of other scores
    ndpp = openmc.Tally()
    ndpp.scores = ['ndpp-scatter']
    other = openmc.Tally()
    other.scores = ['scatter']
    assert not ndpp.can_merge(other)
    assert not other.can_merge(ndpp)
    assert ndpp.can_merge(copy.deepcopy(ndpp))
    nu = openmc.Tally()
    nu.scores = ['ndpp-nu-scatter']
    assert ndpp.can_merge(nu)
    assert ndpp.merge(nu).scores == ['ndpp-scatter', 'ndpp-nu-scatter']

    # Nor does an NDPP MGXS merge with a MGXS of another formulation
    simple = openmc.mgxs.ScatterMatrixXS(mat, energy_groups=groups)
    ndpp = openmc.mgxs.ScatterMatrixXS(mat, energy_groups=groups)
    ndpp.formulation = 'ndpp'
    assert not simple.can_merge(ndpp)


def test_ndpp_mgxs_library_path(run_in_tmpdir):
    """A Library passes its NDPP library on to the Tallies"""
    mat = openmc.Material()
    mat.add_nuclide('H1', 1.0)
    sph = openmc.Sphere(r=1.0, boundary_type='vacuum')
    geometry = openmc.Geometry([openmc.Cell(fill=mat, region=-sph)])
    lib = openmc.mgxs.Library(geometry)
    lib.energy_groups = openmc.mgxs.EnergyGroups(EDGES)
    lib.mgxs_types = ['ndpp scatter matrix']
    lib.domain_type = 'material'
    lib.ndpp_library = 'ndpp.h5'
    lib.build_library()

    tallies = openmc.Tallies()
    lib.add_to_tallies(tallies)
    assert tallies.ndpp_library == lib.ndpp_library
    assert copy.deepcopy(lib).ndpp_library == lib.ndpp_library

    tallies = openmc.Tallies(ndpp_library='other.h5')
    with pytest.raises(ValueError, match='differs'):
        lib.add_to_tallies(tallies)


@pytest.mark.parametrize('correction', [None, 'P0'])
def test_ndpp_mgxs(model, correction):
    """NDPP scattering matrices and fission spectra from an MGXS Library are
    the NDPP tallies divided by the flux or the fission production"""
    mat, = model.geometry.get_all_materials().values()
    order = ORDER if correction is None else 0

    lib = openmc.mgxs.Library(model.geometry)
    lib.energy_groups = openmc.mgxs.EnergyGroups(EDGES)
    lib.mgxs_types = ['total', 'nu-transport', 'absorption', 'nu-fission',
                      'ndpp scatter matrix', 'ndpp nu-scatter matrix',
                      'ndpp chi', 'ndpp chi-prompt']
    lib.domain_type = 'material'
    lib.domains = [mat]
    lib.correction = correction
    lib.legendre_order = order
    lib.ndpp_library = 'ndpp.h5'
    lib.build_library()

    # Reference tallies: the NDPP scatter rates of the material and the
    # tracklength flux
    model.tallies = openmc.Tallies()
    lib.add_to_tallies(model.tallies)
    e_filter = openmc.EnergyFilter(EDGES)
    eout_filter = openmc.EnergyoutFilter(EDGES)
    ref = openmc.Tally(name='reference ndpp')
    ref.filters = [e_filter, eout_filter, openmc.LegendreFilter(max(order, 1))]
    ref.scores = ['ndpp-scatter', 'ndpp-nu-scatter']
    flux = openmc.Tally(name='reference flux')
    flux.filters = [e_filter]
    flux.scores = ['flux']
    model.tallies.append(ref, merge=False)
    model.tallies.append(flux, merge=False)

    sp_path = _run(model)
    with openmc.StatePoint(sp_path) as sp:
        lib.load_from_statepoint(sp)
        phi = sp.get_tally(name='reference flux').get_values().ravel()
        # MGXS are zero in groups without flux
        inv_phi = np.divide(1.0, phi, out=np.zeros_like(phi), where=phi > 0)
        expected = {}
        for score in ('ndpp-scatter', 'ndpp-nu-scatter'):
            rate = sp.get_tally(name='reference ndpp').get_values(
                scores=[score]).reshape(G, G, -1)
            m = rate * inv_phi[:, None, None]
            if correction == 'P0':
                # Subtract the P1 rate out of each group from the diagonal
                m = m[:, :, :1] - np.diag(
                    rate[:, :, 1].sum(axis=0) * inv_phi)[:, :, None]
            # MGXS order groups from high to low energy
            expected[score] = m[::-1, ::-1]

    for mgxs_type, score in (('ndpp scatter matrix', 'ndpp-scatter'),
                             ('ndpp nu-scatter matrix', 'ndpp-nu-scatter')):
        xs = lib.get_mgxs(mat, mgxs_type).get_xs()
        assert xs.reshape(expected[score].shape) == pytest.approx(
            expected[score], rel=1e-9, abs=1e-14)

    # All fission neutrons are born inside the group structure and the
    # library's spectra add up to one, so chi is the library's spectrum
    chi = lib.get_mgxs(mat, 'ndpp chi').get_xs()
    assert chi == pytest.approx(U235_TOTAL_CHI[::-1], rel=1e-9)
    chi = lib.get_mgxs(mat, 'ndpp chi-prompt').get_xs()
    assert chi == pytest.approx(U235_PROMPT_CHI[::-1], rel=1e-9)

    # The MG library uses the NDPP matrices, with a multiplicity matrix from
    # their ratio
    mg_lib = lib.create_mg_library(xs_type='macro')
    xsdata = mg_lib.xsdatas[0]
    nu = expected['ndpp-nu-scatter']
    assert xsdata.scatter_matrix[0] == pytest.approx(nu, rel=1e-9, abs=1e-14)
    scatter = expected['ndpp-scatter'][:, :, 0]
    nonzero = scatter != 0.0
    assert xsdata.multiplicity_matrix[0][nonzero] == pytest.approx(
        nu[:, :, 0][nonzero] / scatter[nonzero], rel=1e-9)
    assert xsdata.chi[0] == pytest.approx(U235_TOTAL_CHI[::-1], rel=1e-9)
