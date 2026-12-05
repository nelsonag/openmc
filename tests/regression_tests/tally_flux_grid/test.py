import numpy as np
import openmc
import pytest

from tests.testing_harness import PyAPITestHarness


NUCLIDES = ['U235', 'U238', 'O16', 'H1']
SCORES = ['total', 'absorption', 'fission', 'nu-fission', '(n,gamma)',
          '(n,2n)']


def _tally(name, filters, flux_grid=None):
    tally = openmc.Tally(name=name)
    tally.filters = filters
    tally.nuclides = NUCLIDES
    tally.scores = SCORES
    tally.multiply_density = False
    tally.flux_grid = flux_grid
    return tally


@pytest.fixture
def model():
    model = openmc.Model()

    fuel = openmc.Material(name='fuel')
    fuel.add_nuclide('U235', 0.05)
    fuel.add_nuclide('U238', 0.95)
    fuel.add_nuclide('O16', 2.0)
    fuel.set_density('g/cm3', 10.4)

    # No S(a,b) so that every cross section is interpolated on the nuclide
    # energy grids
    water = openmc.Material(name='water')
    water.add_nuclide('H1', 2.0)
    water.add_nuclide('O16', 1.0)
    water.set_density('g/cm3', 1.0)
    model.materials = [fuel, water]

    cyl = openmc.ZCylinder(r=0.4)
    box = openmc.model.RectangularPrism(1.26, 1.26, boundary_type='reflective')
    model.geometry = openmc.Geometry([
        openmc.Cell(fill=fuel, region=-cyl),
        openmc.Cell(fill=water, region=+cyl & -box),
    ])

    model.settings.batches = 5
    model.settings.inactive = 0
    model.settings.particles = 1000
    # Probability tables make URR cross sections differ from the grid
    model.settings.ptables = False

    mat_filter = openmc.MaterialFilter([fuel, water])
    energy_filter = openmc.EnergyFilter([0.0, 0.625, 5.53e3, 8.21e5, 2.0e7])
    model.tallies = [
        _tally('nuclide grid', [mat_filter], 'nuclide'),
        _tally('nuclide grid groups', [mat_filter, energy_filter], 'nuclide'),
        _tally('direct', [mat_filter]),
        _tally('direct groups', [mat_filter, energy_filter]),
    ]
    return model


class FluxGridHarness(PyAPITestHarness):
    def _compare_results(self):
        super()._compare_results()

        # Contracting the flux on nuclide grids every batch gives the same
        # means and uncertainties as scoring each reaction rate directly
        with openmc.StatePoint(self._sp_name) as sp:
            pairs = [('nuclide grid', 'direct'),
                     ('nuclide grid groups', 'direct groups')]
            for grid_name, direct_name in pairs:
                grid = sp.get_tally(name=grid_name)
                direct = sp.get_tally(name=direct_name)
                assert grid.flux_grid == 'nuclide'
                assert direct.flux_grid is None
                for score in SCORES:
                    for value, rtol in (('mean', 1e-10), ('std_dev', 1e-6)):
                        kwargs = dict(scores=[score], value=value)
                        x = grid.get_values(**kwargs).reshape(2, -1)
                        ref = direct.get_values(**kwargs).reshape(2, -1)
                        # Direct fission tallies skip non-fissionable
                        # materials, so compare those in the fuel only
                        if 'fission' in score:
                            x, ref = x[:1], ref[:1]
                        np.testing.assert_allclose(x, ref, rtol=rtol)


def test_tally_flux_grid(model):
    harness = FluxGridHarness('statepoint.5.h5', model)
    harness.main()
