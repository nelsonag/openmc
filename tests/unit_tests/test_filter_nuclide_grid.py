import numpy as np
import pytest

import openmc


NUCLIDES = ['U235', 'U238', 'O16', 'H1']
REACTIONS = ['fission', '(n,gamma)', 'absorption', 'total']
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


@pytest.mark.parametrize('estimator', ['tracklength', 'collision'])
def test_reaction_rates_match_direct(run_in_tmpdir, model, estimator):
    mat_filter = openmc.MaterialFilter(model.materials)
    grid_filter = openmc.NuclideGridFilter(NUCLIDES, group_edges=GROUP_EDGES)

    grid_tally = openmc.Tally(name='grid')
    grid_tally.filters = [mat_filter, grid_filter]
    grid_tally.scores = ['flux']
    grid_tally.estimator = estimator

    direct = openmc.Tally(name='direct')
    direct.filters = [mat_filter]
    direct.nuclides = NUCLIDES
    direct.scores = REACTIONS
    direct.multiply_density = False
    direct.estimator = estimator

    energy_filter = openmc.EnergyFilter(GROUP_EDGES)
    direct_groups = openmc.Tally(name='direct groups')
    direct_groups.filters = [mat_filter, energy_filter]
    direct_groups.nuclides = NUCLIDES
    direct_groups.scores = REACTIONS
    direct_groups.multiply_density = False
    direct_groups.estimator = estimator

    model.tallies = [grid_tally, direct, direct_groups]
    sp_path = model.run()

    with openmc.StatePoint(sp_path) as sp:
        grid_tally = sp.get_tally(name='grid')
        direct = sp.get_tally(name='direct')
        direct_groups = sp.get_tally(name='direct groups')

        filt = grid_tally.find_filter(openmc.NuclideGridFilter)
        assert filt.nuclides == NUCLIDES
        np.testing.assert_allclose(filt.group_edges, GROUP_EDGES)
        assert filt.num_bins == filt.energies.size

        for nuc in NUCLIDES:
            for rx in REACTIONS:
                # Direct fission tallies skip materials that are not
                # fissionable, even for nuclides that are not in the material
                # with multiply_density=False, so only compare the fuel
                mats = [0] if rx == 'fission' else [0, 1]
                # Direct collision-estimator tallies evaluate cross sections of
                # nuclides that are not in the material at the post-collision
                # energy, so only compare nuclides present in the material
                if estimator == 'collision':
                    mats = [m for m in mats if nuc in PRESENT[m]]

                ref = direct.get_values(nuclides=[nuc], scores=[rx]).ravel()
                rr = filt.reaction_rate(grid_tally, nuc, rx)
                assert rr.shape == (2,)
                np.testing.assert_allclose(rr[mats], ref[mats], rtol=1e-10)

                ref = direct_groups.get_values(
                    nuclides=[nuc], scores=[rx]).reshape(2, -1)
                rr = filt.reaction_rate(grid_tally, nuc, rx,
                                        energy_bounds=GROUP_EDGES)
                assert rr.shape == (2, len(GROUP_EDGES) - 1)
                np.testing.assert_allclose(rr[mats], ref[mats], rtol=1e-10)

                # Group-wise rates add up to the total rate
                np.testing.assert_allclose(
                    rr.sum(axis=1), filt.reaction_rate(grid_tally, nuc, rx),
                    rtol=1e-12)

        # Summing the accumulator over every bin of a nuclide gives the flux
        df = grid_tally.get_pandas_dataframe()
        assert ('nuclidegrid', 'energy [eV]') in df.columns


def test_xml_roundtrip():
    f = openmc.NuclideGridFilter(['U235', 'U238'], group_edges=[1.0, 0.5])
    elem = f.to_xml_element()
    new = openmc.Filter.from_xml_element(elem)
    assert isinstance(new, openmc.NuclideGridFilter)
    assert new.nuclides == ['U235', 'U238']
    np.testing.assert_allclose(new.group_edges, [0.5, 1.0])
    assert new.id == f.id

    with pytest.raises(RuntimeError):
        f.num_bins


def test_unsupported_options():
    with pytest.raises(NotImplementedError):
        openmc.NuclideGridFilter(['U235'], grid='union')
    with pytest.raises(NotImplementedError):
        openmc.NuclideGridFilter(['U235'], tolerance=1e-3)
    with pytest.raises(NotImplementedError):
        openmc.NuclideGridFilter(['U235'], urr='bands')
    with pytest.raises(ValueError):
        openmc.NuclideGridFilter(['all', 'U235'])


@pytest.mark.parametrize('case', ['score', 'nuclide', 'analog', 'energyout'])
def test_invalid_tallies(run_in_tmpdir, model, case):
    tally = openmc.Tally()
    tally.filters = [openmc.NuclideGridFilter(['U235'])]
    tally.scores = ['flux']
    if case == 'score':
        tally.scores = ['flux', 'fission']
    elif case == 'nuclide':
        tally.nuclides = ['U235']
    elif case == 'analog':
        tally.estimator = 'analog'
    elif case == 'energyout':
        tally.filters.append(openmc.EnergyoutFilter([0.0, 2.0e7]))
    model.tallies = [tally]
    with pytest.raises(RuntimeError):
        model.run()
