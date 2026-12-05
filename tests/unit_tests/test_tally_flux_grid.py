import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

import openmc


NUCLIDES = ['U235', 'U238', 'O16', 'H1']
SCORES = ['total', 'scatter', 'absorption', 'fission', 'nu-fission',
          '(n,elastic)', '(n,gamma)', '(n,2n)']
GROUP_EDGES = [0.0, 0.625, 5.53e3, 8.21e5, 2.0e7]
PRESENT = [{'U235', 'U238', 'O16'}, {'H1', 'O16'}]


@pytest.fixture
def model():
    fuel = openmc.Material(name='fuel')
    fuel.add_nuclide('U235', 0.05)
    fuel.add_nuclide('U238', 0.95)
    fuel.add_nuclide('O16', 2.0)
    fuel.set_density('g/cm3', 10.4)

    # No S(a,b) so that every reaction is a linear interpolation on the grid
    water = openmc.Material(name='water')
    water.add_nuclide('H1', 2.0)
    water.add_nuclide('O16', 1.0)
    water.set_density('g/cm3', 1.0)

    cyl = openmc.ZCylinder(r=0.4)
    box = openmc.model.RectangularPrism(1.26, 1.26, boundary_type='reflective')
    geometry = openmc.Geometry([
        openmc.Cell(fill=fuel, region=-cyl),
        openmc.Cell(fill=water, region=+cyl & -box),
    ])

    settings = openmc.Settings()
    settings.batches = 5
    settings.inactive = 0
    settings.particles = 1000
    # Probability tables make the URR cross sections differ from the grid
    settings.ptables = False
    settings.output = {'tallies': False}

    return openmc.Model(geometry=geometry, materials=[fuel, water],
                        settings=settings)


def _tally(name, filters, estimator, flux_grid=None):
    tally = openmc.Tally(name=name)
    tally.filters = filters
    tally.nuclides = NUCLIDES
    tally.scores = SCORES
    tally.multiply_density = False
    tally.estimator = estimator
    tally.flux_grid = flux_grid
    return tally


def _compared_bins(nuc, score, estimator, present_only=False):
    """Material bins in which a direct tally gives the true reaction rate"""
    # Direct fission tallies skip materials that are not fissionable, even
    # for nuclides that are not in the material with multiply_density=False
    mats = [0] if score in ('fission', 'nu-fission') else [0, 1]
    # Direct collision-estimator tallies evaluate cross sections of nuclides
    # that are not in the material at the post-collision energy
    # With probability tables, a direct tally samples new URR cross sections
    # for nuclides that are not in the material, which the grid flux does not
    if estimator == 'collision' or present_only:
        mats = [m for m in mats if nuc in PRESENT[m]]
    return mats


@pytest.mark.parametrize('physics', ['smooth', 'ptables_sab'])
@pytest.mark.parametrize('estimator', ['tracklength', 'collision'])
def test_matches_direct(run_in_tmpdir, model, estimator, physics):
    flux_grid = 'nuclide'
    present_only = physics == 'ptables_sab'
    if present_only:
        # Cross sections from URR probability tables and S(a,b) data are not
        # linear on the grid; the flux grid corrects for them at each event
        model.settings.ptables = True
        model.materials[1].add_s_alpha_beta('c_H_in_H2O')
    mat_filter = openmc.MaterialFilter(model.materials)
    energy_filter = openmc.EnergyFilter(GROUP_EDGES)
    model.tallies = [
        _tally('grid', [mat_filter], estimator, flux_grid),
        _tally('direct', [mat_filter], estimator),
        _tally('grid groups', [mat_filter, energy_filter], estimator,
               flux_grid),
        _tally('direct groups', [mat_filter, energy_filter], estimator),
    ]
    sp_path = model.run()

    with openmc.StatePoint(sp_path) as sp:
        for suffix in ('', ' groups'):
            grid = sp.get_tally(name='grid' + suffix)
            direct = sp.get_tally(name='direct' + suffix)
            assert grid.flux_grid == flux_grid
            assert direct.flux_grid is None
            assert grid.mean.shape == direct.mean.shape

            for nuc in NUCLIDES:
                for score in SCORES:
                    mats = _compared_bins(nuc, score, estimator,
                                          present_only)
                    for value, rtol in (('mean', 1e-10), ('std_dev', 1e-6)):
                        kwargs = dict(nuclides=[nuc], scores=[score],
                                      value=value)
                        x = grid.get_values(**kwargs).reshape(2, -1)
                        ref = direct.get_values(**kwargs).reshape(2, -1)
                        np.testing.assert_allclose(
                            x[mats], ref[mats], rtol=rtol, atol=0.0,
                            err_msg=f'{nuc} {score} {value}{suffix}')

            # Every compared rate was actually scored
            assert np.all(grid.get_values(scores=['total']) > 0.0)


def test_xml_roundtrip():
    tally = openmc.Tally()
    tally.nuclides = ['U235']
    tally.scores = ['fission']
    assert tally.flux_grid is None
    assert tally.to_xml_element().find('flux_grid') is None

    tally.flux_grid = 'nuclide'
    elem = tally.to_xml_element()
    assert elem.find('flux_grid').text == 'nuclide'
    new = openmc.Tally.from_xml_element(elem)
    assert new.flux_grid == 'nuclide'

    with pytest.raises(ValueError):
        tally.flux_grid = 'union'

    # Tallies that score reaction rates differently cannot be merged
    other = openmc.Tally()
    other.nuclides = ['U238']
    other.scores = ['fission']
    assert not tally.can_merge(other)
    other.flux_grid = 'nuclide'
    assert tally.can_merge(other)


@pytest.mark.parametrize('case', [
    'total nuclide', 'multiply density', 'analog', 'energyout', 'score'])
def test_invalid_tallies(run_in_tmpdir, model, case):
    tally = openmc.Tally()
    tally.nuclides = ['U235']
    tally.scores = ['fission']
    tally.multiply_density = False
    tally.flux_grid = 'nuclide'
    if case == 'total nuclide':
        tally.nuclides = ['U235', 'total']
    elif case == 'multiply density':
        tally.multiply_density = True
    elif case == 'analog':
        tally.estimator = 'analog'
    elif case == 'energyout':
        tally.filters = [openmc.EnergyoutFilter([0.0, 2.0e7])]
        tally.scores = ['scatter']
    elif case == 'score':
        tally.scores = ['fission', 'kappa-fission']
    model.tallies = [tally]
    with pytest.raises(RuntimeError, match='flux grid'):
        model.run()


def _two_temperature_library(directory):
    """Write H1 and O16 data with a fake 600 K temperature whose cross
    sections are 1.5 times those at 294 K, plus a cross_sections.xml."""
    library = openmc.data.DataLibrary.from_xml()
    new_library = openmc.data.DataLibrary()
    for name in ('H1', 'O16'):
        src = library.get_by_material(name)['path']
        dst = directory / f'{name}.h5'
        shutil.copy(src, dst)
        with h5py.File(dst, 'r+') as f:
            group = f[name]
            group['kTs/600K'] = 600.0 * openmc.data.K_BOLTZMANN
            group['energy/600K'] = group['energy/294K'][()]
            for rx in group['reactions'].values():
                rx.copy('294K', '600K')
                rx['600K/xs'][...] *= 1.5
        new_library.register_file(dst)
    path = directory / 'cross_sections.xml'
    new_library.export_to_xml(path)
    return path


def _two_temperature_model(xs_path, method):
    water = openmc.Material()
    water.add_nuclide('H1', 2.0)
    water.add_nuclide('O16', 1.0)
    water.set_density('g/cm3', 1.0)
    hydrogen = openmc.Material()
    hydrogen.add_nuclide('H1', 1.0)
    hydrogen.set_density('g/cm3', 0.1)

    inner = openmc.Sphere(r=5.0)
    outer = openmc.Sphere(r=20.0, boundary_type='vacuum')
    cold = openmc.Cell(fill=water, region=-inner)
    hot = openmc.Cell(fill=hydrogen, region=+inner & -outer)
    # Exactly at the temperature of the data so that no weight is split
    with h5py.File(xs_path.parent / 'H1.h5', 'r') as f:
        kT = f['H1/kTs/294K'][()]
    cold.temperature = kT / openmc.data.K_BOLTZMANN
    # Exactly at 600 K for nearest; between 294 K and 600 K for interpolation
    # so that the temperature is sampled
    hot.temperature = 600.0 if method == 'nearest' else 450.0

    model = openmc.Model()
    model.geometry = openmc.Geometry([cold, hot])
    model.settings.run_mode = 'fixed source'
    model.settings.batches = 3
    model.settings.particles = 1000
    model.settings.source = openmc.IndependentSource(
        energy=openmc.stats.Discrete([2.0e6], [1.0]))
    model.settings.temperature = {'method': method, 'tolerance': 1000.0}
    model.settings.output = {'tallies': False}
    return model


@pytest.mark.parametrize('method', ['nearest', 'interpolation'])
def test_multiple_temperatures(run_in_tmpdir, method):
    xs_path = _two_temperature_library(Path.cwd())
    model = _two_temperature_model(xs_path, method)

    cells = list(model.geometry.get_all_cells().values())
    cell_filter = openmc.CellFilter(cells)
    tallies = []
    for name, grid in (('grid', 'nuclide'), ('direct', None)):
        tally = openmc.Tally(name=name)
        tally.filters = [cell_filter]
        tally.nuclides = ['H1', 'O16']
        tally.scores = ['total', '(n,gamma)']
        tally.multiply_density = False
        tally.flux_grid = grid
        tallies.append(tally)
    model.tallies = tallies

    with openmc.config.patch('cross_sections', xs_path):
        sp_path = model.run()

    with openmc.StatePoint(sp_path) as sp:
        grid = sp.get_tally(name='grid')
        direct = sp.get_tally(name='direct')

        # Nuclides present in each cell match direct tallies exactly. For O16
        # in the hot cell, the grid flux splits the weight between
        # temperatures rather than sampling one, which is only equal in
        # expectation.
        present = [{'H1', 'O16'}, {'H1'}]
        for nuc in ('H1', 'O16'):
            for score in ('total', '(n,gamma)'):
                for value in ('mean', 'std_dev'):
                    kwargs = dict(nuclides=[nuc], scores=[score], value=value)
                    x = grid.get_values(**kwargs).ravel()
                    ref = direct.get_values(**kwargs).ravel()
                    for c in range(2):
                        if nuc in present[c]:
                            assert x[c] == pytest.approx(ref[c], rel=1e-6)
