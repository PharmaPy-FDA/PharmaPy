"""``TabletPress`` on a constant feed.

The expected values are hand values of the tablets at fixed settings and
closed forms of a well-mixed hopper that is drawn at a constant rate: an
exponential washout at a constant content, and a power of the content while
the hopper fills or drains. ``TabletCompaction`` and ``FillingEfficacy``
are checked on their own in ``test_tablet_compaction_law.py`` and
``test_tablet_filling_efficacy.py``. Species A and B of the shipped
database (tests/Flowsheet/data) stand in for the API and the excipient,
with the true densities of PharmaPy 2.0 written to a copy. Runs on SciPy,
without Assimulo, in about a second.
"""

import copy
import json
import re
import shutil

import numpy as np
import pytest

from PharmaPy.Blenders import _species_flow_profile
from PharmaPy.Errors import (PharmaPyNonImplementedError,
                             PharmaPySpecificationError, PharmaPyTypeError,
                             PharmaPyValueError)
from PharmaPy.Phases import SolidPhase
from PharmaPy.Streams import LiquidStream, SolidStream
from PharmaPy.TabletPresses import (DieTooling, FillingEfficacy,
                                    TabletCompaction, TabletPress)

from test_tablet_compaction_law import (CUP_DEPTH, DIE_DIAMETER, PARAMETERS,
                                        STIFF)
from test_tablet_filling_efficacy import SILICA_THESIS

pytestmark = pytest.mark.unit

METRE_PER_MILLIMETRE = 1.0e-3  # [m/mm], exact
SECONDS_PER_MINUTE = 60.0  # [s/min], exact
SECONDS_PER_HOUR = 3600.0  # [s/h], exact

# Natoli NP-400: Table E.8 of Shahab et al. (2026, Comput. Chem. Eng.
# 209:109593).
NUM_STATIONS = 22  # [-]
HOPPER_AREA = 31.67e-4  # [m**2], 31.67 cm**2

# Dosing position and thickness of Table 1 of Shahab et al. (2026). The
# turret runs in the middle of the 25 to 35 rev/min of the filling
# regression, with the feed frame 15 rev/min above it as on that press.
DOSING_POSITION = 8.0 * METRE_PER_MILLIMETRE  # [m]
THICKNESS = 3.0 * METRE_PER_MILLIMETRE  # [m]
TURRET_SPEED = 30.0 / SECONDS_PER_MINUTE  # [rev/s]
FEED_FRAME_SPEED = 45.0 / SECONDS_PER_MINUTE  # [rev/s]
# Blend of 10 % API in the excipient, Table 1 of Shahab et al. (2026): true
# densities of 1.46 and 1.28 g/cm**3, and the mass-weighted mean of the
# bulk densities, 0.1 * 280 + 0.9 * 360 kg/m**3.
TRUE_DENSITY_A = 1460.0  # [kg/m**3]
TRUE_DENSITY_B = 1280.0  # [kg/m**3]
BULK_DENSITY = 352.0  # [kg/m**3]
FEED_API_FRACTION = 0.10  # [-]
# Line rate of Table 1 of Shahab et al. (2026), which is more than the
# press makes at these settings.
LINE_FLOW = 10.0 / SECONDS_PER_HOUR  # [kg/s], 10 kg/h

# Hand values at these settings, on a bore of 50.26548 mm**2 with punch
# cups of 8.317682 mm**3:
#   efficacy    0.1289 * 45 / 30 + 1.9683 - 1.0759 = 1.08575
#   open die    50.26548 * 8 + 8.317682 = 410.4415 mm**3
#   tablet      1.08575 * 352 kg/m**3 * 410.4415 mm**3 = 156.8642 mg
#   production  156.8642 mg * 22 * 0.5 rev/s = 1.725506 g/s, 6.2118 kg/h
TABLET_MASS = 156.8642e-6  # [kg]
PRODUCTION = 1.725506e-3  # [kg/s]
# A tablet of the 10 % blend closed to 3 mm, with additive solid volumes:
#   true density  1 / (0.1 / 1460 + 0.9 / 1280) = 1295.978 kg/m**3
#   solid         156.8642 mg / 1295.978 kg/m**3 = 121.0393 mm**3
#   closed die    50.26548 * 3 + 2 * 8.317682 = 167.4318 mm**3
#   pressure      (0.7229167 - 0.198)
#                 / (97.48e-9 * (0.198 - 0.1755 * 0.7229167)) = 75.70657 MPa
#   recovery      0.0804 * (0.7229167 - 0.5662) / 0.4338 = 0.0290457
#   strength      11.6709 MPa
#                 * (1 - 0.2980809 / 0.4338 * exp(0.1357191)) = 2.48565 MPa
IN_DIE_DENSITY = 0.7229167  # [-]
COMPRESSION_FORCE = 3805.427  # [N]
TABLET_DENSITY = 0.7019191  # [-]
TENSILE_STRENGTH = 2.485650e6  # [Pa]
# 0.5 kg at 352 kg/m**3 on 31.67 cm**2.
CHARGE_MASS = 0.5  # [kg]
CHARGE_LEVEL = 0.4485174  # [m]

# A few double roundings in products and sums.
ALGEBRAIC_RTOL = 1e-12  # [-]
# Hand values are carried with seven significant digits.
HAND_RTOL = 1e-6  # [-]
# The press solves at a relative tolerance of 1e-10. The worst miss against
# the closed forms below was 1.4e-8 (23 Dec 2026).
SOLVE_RTOL = 1e-6  # [-]


def _press_database(data_path, tmp_path):
    """Write the shipped database with the true densities of PharmaPy 2.0.

    Parameters
    ----------
    data_path : dict
        Test data directories, from ``conftest.py``.
    tmp_path : pathlib.Path
        Directory of the test, from pytest.

    Returns
    -------
    str
        Path of a copy of ``tests/Flowsheet/data/compound_database.json``
        in which A and B have solid densities of 1460 and 1280 kg/m**3.
        With the shipped densities, 1230 and 864.7 kg/m**3, a tablet at
        the settings above would be denser than its solid.
    """
    with open(data_path['flowsheet'] / 'compound_database.json') as database:
        compounds = json.load(database)

    compounds['A']['rho_solid'] = TRUE_DENSITY_A
    compounds['B']['rho_solid'] = TRUE_DENSITY_B
    press_path = str(tmp_path / 'compound_database.json')
    with open(press_path, 'w') as database:
        json.dump(compounds, database)

    return press_path


@pytest.fixture
def path(data_path, tmp_path):
    """Return the property database of the press tests.

    Parameters
    ----------
    data_path : dict
        Test data directories, from ``conftest.py``.
    tmp_path : pathlib.Path
        Directory of the test, from pytest.

    Returns
    -------
    str
        Path of the database that ``_press_database`` writes.
    """
    return _press_database(data_path, tmp_path)


def _powder_fractions(api_fraction):
    """Write the mass fractions of a blend of A in B on the database.

    Parameters
    ----------
    api_fraction : float
        Mass fraction of species A [-].

    Returns
    -------
    list of float
        Mass fractions of A, B, C, D and the solvent [-].
    """
    return [api_fraction, 1.0 - api_fraction, 0.0, 0.0, 0.0]


def _feed(path, mass_flow, api_fraction=FEED_API_FRACTION, **options):
    """Build a feed of A in B.

    Parameters
    ----------
    path : str
        Property database.
    mass_flow : float
        Mass flow [kg/s].
    api_fraction : float, optional
        Mass fraction of species A [-].
    **options
        Other arguments of ``SolidStream``.

    Returns
    -------
    SolidStream
        The feed.
    """
    return SolidStream(path, mass_flow=mass_flow,
                       mass_frac=_powder_fractions(api_fraction), **options)


def _charge(path, api_fraction=FEED_API_FRACTION, mass=CHARGE_MASS,
            **options):
    """Build a hopper charge of A in B.

    Parameters
    ----------
    path : str
        Property database.
    api_fraction : float, optional
        Mass fraction of species A [-].
    mass : float, optional
        Mass of the charge [kg].
    **options
        Other arguments of ``SolidPhase``.

    Returns
    -------
    SolidPhase
        The charge.
    """
    return SolidPhase(path, mass=mass,
                      mass_frac=_powder_fractions(api_fraction), **options)


def _press(**changes):
    """Build the press at the settings above.

    Parameters
    ----------
    **changes
        Constructor arguments that replace those settings.

    Returns
    -------
    TabletPress
        Unsolved press without an inlet or a charge, with the tooling and
        compaction law of Table E.8 of Shahab et al. (2026) and the filling
        regression of Bachawala (2024, PhD thesis, Purdue University).
    """
    arguments = dict(
        tooling=DieTooling(DIE_DIAMETER, CUP_DEPTH),
        filling=FillingEfficacy(**SILICA_THESIS),
        compaction=TabletCompaction(**PARAMETERS),
        num_stations=NUM_STATIONS, hopper_area=HOPPER_AREA,
        dosing_position=DOSING_POSITION,
        main_compression_thickness=THICKNESS, turret_speed=TURRET_SPEED,
        feed_frame_speed=FEED_FRAME_SPEED, bulk_density=BULK_DENSITY)
    arguments.update(changes)

    return TabletPress(**arguments)


def _balanced_press(path, charge_api_fraction=FEED_API_FRACTION, **changes):
    """Build a charged press that is fed what it makes.

    Parameters
    ----------
    path : str
        Property database.
    charge_api_fraction : float, optional
        Mass fraction of A in the 0.5 kg of the hopper charge [-].
    **changes
        Constructor arguments that replace the settings above.

    Returns
    -------
    TabletPress
        Unsolved press with a feed of 10 % A at its production rate.
    """
    press = _press(**changes)
    press.Phases = _charge(path, charge_api_fraction)
    press.Inlet = _feed(path, press.production_rate)

    return press


def _true_density(api_fraction):
    """Solid density of a blend of A in B with additive volumes.

    Parameters
    ----------
    api_fraction : float or numpy.ndarray
        Mass fraction of species A [-].

    Returns
    -------
    float or numpy.ndarray
        Mass over the sum of the solid volumes of A and B [kg/m**3].
    """
    return 1.0 / (api_fraction / TRUE_DENSITY_A
                  + (1.0 - api_fraction) / TRUE_DENSITY_B)


def _in_die_density(press, api_fraction):
    """Relative density to which a press closes a blend of A in B.

    Parameters
    ----------
    press : TabletPress
        The press, for its tablet mass and its closed die, which
        ``test_tablet_mass_and_production_follow_from_the_settings`` and
        ``test_tablet_compaction_law.py`` check.
    api_fraction : float or numpy.ndarray
        Mass fraction of species A in the tablet [-].

    Returns
    -------
    float or numpy.ndarray
        Solid volume of a tablet over the volume of the closed die [-].
    """
    return press.tablet_mass / (
        _true_density(api_fraction)
        * press.tooling.compact_volume(press.main_compression_thickness))


@pytest.mark.parametrize('changes, tablet_mass, production', [
    (dict(), TABLET_MASS, PRODUCTION),
    # Efficacy 0.1289 * 48 / 30 + 1.9683 - 1.0759 = 1.09864.
    (dict(feed_frame_speed=48.0 / SECONDS_PER_MINUTE), 158.7265e-6,
     1.745991e-3),
    # Ten stations make ten tablets per revolution.
    (dict(num_stations=10), TABLET_MASS, 0.784321e-3),
    # Efficacy 0.1289 * 42 / 28 + 1.9683 * 1.125 - 1.0759 * 1.265625
    # = 1.0460016, an open die of 50.26548 * 9 + 8.317682 = 460.7070 mm**3
    # at 400 kg/m**3, and 22 * 28 / 60 tablets per second.
    (dict(dosing_position=9.0 * METRE_PER_MILLIMETRE,
          turret_speed=28.0 / SECONDS_PER_MINUTE,
          feed_frame_speed=42.0 / SECONDS_PER_MINUTE, bulk_density=400.0),
     192.7601e-6, 1.979004e-3),
])
def test_tablet_mass_and_production_follow_from_the_settings(
        changes, tablet_mass, production):
    press = _press(**changes)

    assert press.tablet_mass == pytest.approx(tablet_mass, rel=HAND_RTOL)
    assert press.production_rate == pytest.approx(production, rel=HAND_RTOL)


def test_balanced_press_on_its_own_blend_is_steady(path):
    press = _balanced_press(path)
    times = np.array([0.0, 100.0, 600.0])  # [s]

    time, states = press.solve_unit(time_grid=times)

    result = press.result
    np.testing.assert_array_equal(time, times)
    np.testing.assert_array_equal(result.time, times)
    np.testing.assert_allclose(
        states, np.tile([0.05, 0.45, 0.0, 0.0, 0.0], (3, 1)),
        rtol=SOLVE_RTOL, atol=0.0)
    np.testing.assert_array_equal(result.hopper_mass, states)
    np.testing.assert_allclose(result.hopper_level, CHARGE_LEVEL,
                               rtol=HAND_RTOL)
    np.testing.assert_allclose(result.mass_flow, PRODUCTION, rtol=HAND_RTOL)
    np.testing.assert_allclose(result.tablet_mass, TABLET_MASS,
                               rtol=HAND_RTOL)
    np.testing.assert_allclose(
        result.mass_frac, np.tile(_powder_fractions(0.10), (3, 1)),
        rtol=SOLVE_RTOL, atol=0.0)
    np.testing.assert_allclose(result.in_die_density, IN_DIE_DENSITY,
                               rtol=HAND_RTOL)
    np.testing.assert_allclose(result.compression_force, COMPRESSION_FORCE,
                               rtol=HAND_RTOL)
    np.testing.assert_allclose(result.tablet_density, TABLET_DENSITY,
                               rtol=HAND_RTOL)
    np.testing.assert_allclose(result.tensile_strength, TENSILE_STRENGTH,
                               rtol=HAND_RTOL)
    for name in ('hopper_level', 'mass_flow', 'tablet_mass',
                 'in_die_density', 'compression_force', 'tablet_density',
                 'tensile_strength'):
        assert getattr(result, name).shape == (3,)


def test_hopper_charge_washes_out_exponentially(path):
    """A charge of 30 % A under a balanced feed of 10 % A.

    The content ``M`` stays at the charge, so each species relaxes to its
    fraction in the feed at the rate ``production / M``.
    """
    press = _balanced_press(path, charge_api_fraction=0.30)
    production = press.production_rate  # [kg/s]
    # Five time constants of 290 s.
    times = np.linspace(0.0, 1500.0, 16)  # [s]

    _, states = press.solve_unit(time_grid=times)

    api_fraction = 0.10 + (0.30 - 0.10) * np.exp(
        -production * times / CHARGE_MASS)  # [-]
    np.testing.assert_allclose(states[:, 0], CHARGE_MASS * api_fraction,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(states[:, 1],
                               CHARGE_MASS * (1.0 - api_fraction),
                               rtol=SOLVE_RTOL)
    np.testing.assert_array_equal(states[:, 2:], 0.0)
    result = press.result
    np.testing.assert_allclose(result.mass_frac[:, 0], api_fraction,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(result.mass_frac[:, 1], 1.0 - api_fraction,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(result.hopper_level, CHARGE_LEVEL,
                               rtol=HAND_RTOL)

    # The first tablets are the charge, with a true density of
    # 1 / (0.3 / 1460 + 0.7 / 1280) = 1329.161 kg/m**3: 118.0175 mm**3 of
    # solid in the 167.4318 mm**3 of the closed die.
    assert result.in_die_density[0] == pytest.approx(0.7048689,
                                                     rel=HAND_RTOL)
    assert result.compression_force[0] == pytest.approx(3517.931,
                                                        rel=HAND_RTOL)
    assert result.tablet_density[0] == pytest.approx(0.6867532,
                                                     rel=HAND_RTOL)
    assert result.tensile_strength[0] == pytest.approx(2.163604e6,
                                                       rel=HAND_RTOL)
    # The later ones follow the composition of the hopper through the law.
    law = press.compaction
    in_die = _in_die_density(press, api_fraction)  # [-]
    np.testing.assert_allclose(result.in_die_density, in_die,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(
        result.compression_force,
        law.pressure(in_die) * press.tooling.punch_area, rtol=SOLVE_RTOL)
    np.testing.assert_allclose(result.tablet_density,
                               law.tablet_density(in_die), rtol=SOLVE_RTOL)
    np.testing.assert_allclose(
        result.tensile_strength,
        law.tensile_strength(law.tablet_density(in_die)), rtol=SOLVE_RTOL)
    # The excipient is the lighter solid: the same mass fills more of the
    # die as the API washes out, up to the force of the feed blend.
    assert np.all(np.diff(result.compression_force) > 0)
    assert 3800.0 < result.compression_force[-1] < COMPRESSION_FORCE


def test_empty_hopper_fills_with_the_feed_that_the_press_does_not_draw(
        path):
    press = _press()
    production = press.production_rate  # [kg/s]
    press.Inlet = _feed(path, LINE_FLOW)
    times = np.array([0.0, 1.0, 60.0, 600.0])  # [s]

    _, states = press.solve_unit(time_grid=times)

    content = (LINE_FLOW - production) * times  # [kg]
    np.testing.assert_allclose(states[:, 0], 0.10 * content,
                               rtol=SOLVE_RTOL, atol=0.0)
    np.testing.assert_allclose(states[:, 1], 0.90 * content,
                               rtol=SOLVE_RTOL, atol=0.0)
    np.testing.assert_array_equal(states[:, 2:], 0.0)
    result = press.result
    np.testing.assert_allclose(
        result.hopper_level, content / (BULK_DENSITY * HOPPER_AREA),
        rtol=SOLVE_RTOL, atol=0.0)
    # 0.631 kg after 600 s.
    assert 0.56 < result.hopper_level[-1] < 0.57
    # The press makes what its settings fix, not what it is fed.
    np.testing.assert_allclose(result.mass_flow, PRODUCTION, rtol=HAND_RTOL)
    assert press.Outlet.mass_flow == pytest.approx(PRODUCTION,
                                                   rel=HAND_RTOL)
    # The tablets have the composition of the feed from the start, when
    # the hopper holds nothing.
    np.testing.assert_allclose(
        result.mass_frac, np.tile(_powder_fractions(0.10), (4, 1)),
        rtol=SOLVE_RTOL, atol=0.0)
    np.testing.assert_allclose(result.compression_force, COMPRESSION_FORCE,
                               rtol=HAND_RTOL)


@pytest.mark.parametrize('feed_factor, end_time', [(0.5, 500.0),
                                                   (1.6, 900.0)])
def test_charge_approaches_the_feed_as_a_power_of_the_content(
        path, feed_factor, end_time):
    """A charge of 30 % A under a feed of 10 % A that is not balanced.

    With ``F`` the feed and ``P`` the production the content is
    ``M = M0 + (F - P) * t``, and the fraction ``c`` of a species obeys
    ``dc/dt = F * (c_feed - c) / M``, so that
    ``c - c_feed = (c0 - c_feed) * (M0 / M) ** (F / (F - P))``. At half the
    production the hopper drains in 580 s and the exponent is -1; at 1.6
    times the production the exponent is 8 / 3.
    """
    press = _press()
    production = press.production_rate  # [kg/s]
    feed_flow = feed_factor * production  # [kg/s]
    press.Phases = _charge(path, 0.30)
    press.Inlet = _feed(path, feed_flow)
    times = np.linspace(0.0, end_time, 11)  # [s]

    _, states = press.solve_unit(time_grid=times)

    content = CHARGE_MASS + (feed_flow - production) * times  # [kg]
    api_fraction = 0.10 + (0.30 - 0.10) * (
        CHARGE_MASS / content) ** (feed_factor / (feed_factor - 1.0))  # [-]
    np.testing.assert_allclose(states.sum(axis=1), content,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(states[:, 0], api_fraction * content,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(press.result.mass_frac[:, 0], api_fraction,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(
        press.result.hopper_level, content / (BULK_DENSITY * HOPPER_AREA),
        rtol=SOLVE_RTOL)
    # The content has changed by more than half, and the composition is
    # well on its way to the feed.
    assert abs(content[-1] - CHARGE_MASS) > 0.25
    assert 0.10 < api_fraction[-1] < 0.14


def test_outlet_stream_is_the_final_tablets_with_their_profiles(path):
    # Conditions away from the defaults of a stream, so that an outlet at
    # the defaults shows.
    conditions = dict(temp=305.0, pres=1.2e5)  # [K], [Pa]
    press = _press()
    press.Phases = _charge(path, 0.30, **conditions)
    press.Inlet = _feed(path, press.production_rate, **conditions)
    times = np.array([0.0, 50.0, 200.0, 900.0])  # [s]

    _, states = press.solve_unit(time_grid=times)

    outlet = press.Outlet
    result = press.result
    assert isinstance(outlet, SolidStream)
    assert outlet.mass_flow == pytest.approx(PRODUCTION, rel=HAND_RTOL)
    np.testing.assert_allclose(outlet.mass_frac[:2], result.mass_frac[-1, :2],
                               rtol=ALGEBRAIC_RTOL)
    assert (outlet.temp, outlet.pres) == (305.0, 1.2e5)
    assert outlet.path_data == press.Inlet.path_data
    assert outlet.tablet_mass == pytest.approx(TABLET_MASS, rel=HAND_RTOL)
    assert outlet.tablet_density == result.tablet_density[-1]
    assert outlet.tensile_strength == result.tensile_strength[-1]
    # Pore-free solid volume of the final tablets.
    assert outlet.vol_flow == pytest.approx(
        result.mass_flow[-1] / _true_density(result.mass_frac[-1, 0]),
        rel=SOLVE_RTOL)
    # The hopper content of the press is not the returned array.
    held = press.hopper_mass.copy()  # [kg]
    states[:] = -1.0
    np.testing.assert_array_equal(press.hopper_mass, held)
    assert held.sum() == pytest.approx(CHARGE_MASS, rel=SOLVE_RTOL)

    names = ['compression_force', 'in_die_density', 'mass_flow', 'mass_frac',
             'tablet_density', 'tablet_mass', 'tensile_strength']
    np.testing.assert_array_equal(outlet.time_upstream, times)
    assert outlet.y_upstream is outlet.y_inlet
    assert sorted(outlet.y_inlet) == names
    for name in names:
        np.testing.assert_array_equal(outlet.y_inlet[name],
                                      getattr(result, name))
    assert result.mass_frac.shape == (4, 5)
    # The API washes out and the tablets take more force for it, so the
    # rows cannot be mixed up.
    assert np.all(np.diff(result.mass_frac[:, 0]) < 0)
    assert np.all(np.diff(result.compression_force) > 0)
    assert np.all(np.diff(result.tensile_strength) > 0)
    assert result.mass_frac[0, 0] == pytest.approx(0.30, rel=ALGEBRAIC_RTOL)
    # The profiles are copies: the result cannot be changed through them.
    for name in names:
        outlet.y_inlet[name][:] = -1.0
    for name in names:
        assert np.all(getattr(result, name) >= 0)

    by_species = result.retrieve_state('hopper_mass')
    assert list(by_species) == ['A', 'B', 'C', 'D', 'solvent']
    np.testing.assert_array_equal(by_species['B'], result.hopper_mass[:, 1])


def test_consecutive_solves_continue_the_first_one(path):
    def started():
        """Build a press whose hopper fills while its charge washes out.

        Returns
        -------
        TabletPress
            Press with a charge of 30 % A, fed 10 % A at 1.3 times its
            production.
        """
        press = _press()
        press.Phases = _charge(path, 0.30)
        press.Inlet = _feed(path, 1.3 * press.production_rate)
        return press

    whole, split = started(), started()

    whole.solve_unit(runtime=400.0)
    split.solve_unit(runtime=150.0)
    time, _ = split.solve_unit(runtime=250.0)

    assert time[0] == 150.0
    assert split.result.time[0] == 150.0
    assert split.elapsed_time == whole.elapsed_time == 400.0
    np.testing.assert_allclose(split.hopper_mass[:2], whole.hopper_mass[:2],
                               rtol=SOLVE_RTOL)
    # Both are far from where they started: 0.5 kg of 30 % A.
    assert whole.hopper_mass.sum() > 0.7
    assert whole.result.mass_frac[-1, 0] < 0.17


def test_zero_runtime_reports_the_current_state_at_a_new_thickness(path):
    press = _balanced_press(path)
    press.solve_unit(runtime=100.0)
    held = press.hopper_mass.copy()  # [kg]

    press.main_compression_thickness = 2.5 * METRE_PER_MILLIMETRE
    time, states = press.solve_unit(runtime=0.0)

    np.testing.assert_array_equal(time, [100.0])
    np.testing.assert_array_equal(states[0], held)
    assert press.elapsed_time == 100.0
    # The same tablet in 50.26548 * 2.5 + 2 * 8.317682 = 142.2991 mm**3.
    result = press.result
    assert result.tablet_mass[0] == pytest.approx(TABLET_MASS, rel=HAND_RTOL)
    assert result.in_die_density[0] == pytest.approx(0.8505977,
                                                     rel=HAND_RTOL)
    assert result.compression_force[0] == pytest.approx(6907.034,
                                                        rel=HAND_RTOL)
    assert result.tablet_density[0] == pytest.approx(0.8057627,
                                                     rel=HAND_RTOL)
    assert result.tensile_strength[0] == pytest.approx(5.030593e6,
                                                       rel=HAND_RTOL)
    assert press.Outlet.tensile_strength == result.tensile_strength[0]
    assert press.Outlet.tablet_density == result.tablet_density[0]


def test_deeper_fill_makes_heavier_tablets_and_draws_the_hopper_down(path):
    press = _balanced_press(path)
    feed_flow = press.production_rate  # [kg/s]
    press.solve_unit(runtime=100.0)

    press.dosing_position = 10.0 * METRE_PER_MILLIMETRE
    press.main_compression_thickness = 3.5 * METRE_PER_MILLIMETRE
    press.solve_unit(runtime=200.0)

    # Efficacy 0.19335 + 1.9683 * 1.25 - 1.0759 * 1.5625 = 0.9726313 on an
    # open die of 50.26548 * 10 + 8.317682 = 510.9725 mm**3: 174.9397 mg,
    # closed to 50.26548 * 3.5 + 2 * 8.317682 = 192.5646 mm**3.
    result = press.result
    np.testing.assert_allclose(result.tablet_mass, 174.9397e-6,
                               rtol=HAND_RTOL)
    np.testing.assert_allclose(result.mass_flow, 1.924337e-3,
                               rtol=HAND_RTOL)
    np.testing.assert_allclose(result.in_die_density, 0.7009943,
                               rtol=HAND_RTOL)
    np.testing.assert_allclose(result.compression_force, 3459.379,
                               rtol=HAND_RTOL)
    assert press.Outlet.tablet_mass == pytest.approx(174.9397e-6,
                                                     rel=HAND_RTOL)
    # The feed has not changed: the hopper gives the difference, 40 g.
    drawn = (press.production_rate - feed_flow) * 200.0  # [kg]
    assert 0.039 < drawn < 0.041
    assert press.hopper_mass.sum() == pytest.approx(CHARGE_MASS - drawn,
                                                    rel=SOLVE_RTOL)


def test_bulk_density_sets_the_tablet_mass_and_the_level(path):
    # A denser powder in the same die and hopper: 400 instead of 352
    # kg/m**3.
    press = _balanced_press(path, bulk_density=400.0)

    press.solve_unit(runtime=30.0)

    result = press.result
    # 156.8642 mg * 400 / 352, and 0.5 kg / (400 kg/m**3 * 31.67 cm**2).
    np.testing.assert_allclose(result.tablet_mass, 178.2548e-6,
                               rtol=HAND_RTOL)
    np.testing.assert_allclose(result.hopper_level, 0.3946953,
                               rtol=HAND_RTOL)
    # 0.7229167 * 400 / 352.
    np.testing.assert_allclose(result.in_die_density, 0.8214962,
                               rtol=HAND_RTOL)


def test_runtime_reports_the_start_and_the_end(path):
    press = _press()
    press.Inlet = _feed(path, LINE_FLOW)

    time, states = press.solve_unit(runtime=30.0)

    assert time[0] == 0.0 and time[-1] == 30.0
    assert np.all(np.diff(time) > 0)
    assert states.shape == (time.size, 5)


def test_hopper_that_runs_empty_is_refused_and_leaves_the_press_as_it_was(
        path):
    press = _press()
    production = press.production_rate  # [kg/s]
    press.Phases = _charge(path, 0.30)
    press.Inlet = _feed(path, 0.5 * production)
    empty_time = CHARGE_MASS / (0.5 * production)  # [s]
    assert 570.0 < empty_time < 590.0
    held = press.hopper_mass.copy()  # [kg]

    with pytest.raises(PharmaPyValueError, match='runs empty') as error:
        press.solve_unit(runtime=3600.0)

    reported = float(re.search(r'runs empty at ([0-9.e+-]+) s',
                               str(error.value)).group(1))  # [s]
    # The message carries six significant figures.
    assert reported == pytest.approx(empty_time, rel=1e-5)
    assert press.elapsed_time == 0.0
    np.testing.assert_array_equal(press.hopper_mass, held)
    assert not hasattr(press, 'result')
    assert not hasattr(press, 'Outlet')

    # A solve that ends before that time passes.
    press.solve_unit(runtime=0.5 * empty_time)
    assert press.hopper_mass.sum() == pytest.approx(0.5 * CHARGE_MASS,
                                                    rel=SOLVE_RTOL)


def test_hopper_that_fills_above_its_height_is_refused(path):
    # 352 kg/m**3 * 31.67 cm**2 * 0.5 m.
    capacity = 0.557392  # [kg]
    press = _press(hopper_height=0.5)
    press.Inlet = _feed(path, LINE_FLOW)
    full_time = capacity / (LINE_FLOW - press.production_rate)  # [s]
    assert 520.0 < full_time < 540.0

    with pytest.raises(PharmaPyValueError,
                       match='fills above its height of 0.5 m') as error:
        press.solve_unit(runtime=3600.0)

    reported = float(re.search(r'at ([0-9.e+-]+) s, before',
                               str(error.value)).group(1))  # [s]
    # The message carries six significant figures.
    assert reported == pytest.approx(full_time, rel=1e-5)
    assert press.elapsed_time == 0.0
    np.testing.assert_array_equal(press.hopper_mass, 0.0)
    assert not hasattr(press, 'result')

    # A solve that ends before that time passes, nine tenths full.
    press.solve_unit(runtime=0.9 * full_time)
    assert press.result.hopper_level[-1] == pytest.approx(0.45,
                                                          rel=SOLVE_RTOL)

    # A hopper without a height takes the same feed.
    unlimited = _press()
    unlimited.Inlet = _feed(path, LINE_FLOW)
    unlimited.solve_unit(runtime=3600.0)
    assert unlimited.result.hopper_level[-1] > 3.0


def test_hopper_height_is_a_limit_that_a_full_hopper_meets(path):
    capacity = 0.557392  # [kg], as above
    overfull = _balanced_press(path, hopper_height=0.5)
    overfull.Phases = _charge(path, mass=0.6)
    with pytest.raises(PharmaPyValueError,
                       match='holds 0.6 kg at 0 s, more than the 0.557392 '
                             'kg'):
        overfull.solve_unit(runtime=10.0)
    assert overfull.elapsed_time == 0.0

    # A full hopper under a balanced feed stays full: the rounding of the
    # powder fed less the tablets made is not an overflow.
    full = _balanced_press(path, hopper_height=0.5)
    full.Phases = _charge(path, mass=capacity)
    times = np.linspace(0.0, 400.0, 41)  # [s]
    full.solve_unit(time_grid=times)
    np.testing.assert_allclose(full.result.hopper_level, 0.5,
                               rtol=SOLVE_RTOL)


def test_empty_hopper_needs_a_feed_of_at_least_the_production(path):
    slow = _press()
    slow.Inlet = _feed(path, 0.5 * slow.production_rate)
    with pytest.raises(PharmaPyValueError, match='hopper is empty'):
        slow.solve_unit(runtime=10.0)
    assert slow.elapsed_time == 0.0

    unfed = _press()
    unfed.Inlet = _feed(path, 0.0)
    with pytest.raises(PharmaPySpecificationError,
                       match='nothing to press'):
        unfed.solve_unit(runtime=10.0)

    # A charged hopper is drawn down without a feed.
    unfed.Phases = _charge(path, 0.25)
    unfed.solve_unit(runtime=60.0)
    drawn = unfed.production_rate * 60.0  # [kg]
    assert unfed.hopper_mass.sum() == pytest.approx(CHARGE_MASS - drawn,
                                                    rel=SOLVE_RTOL)
    assert unfed.result.mass_frac[-1, 0] == pytest.approx(0.25,
                                                          rel=SOLVE_RTOL)


@pytest.mark.parametrize('api_fraction, in_die_density, force', [
    # True densities of 1460, 1 / (0.5 / 1460 + 0.5 / 1280) = 1364.088 and
    # 1295.978 kg/m**3.
    (1.0, 0.6417014, 2679.673),
    (0.5, 0.6868210, 3253.946),
    (FEED_API_FRACTION, IN_DIE_DENSITY, COMPRESSION_FORCE),
])
def test_press_that_draws_exactly_the_feed_passes_it_through(
        path, api_fraction, in_die_density, force):
    """An empty hopper stays empty and is not reported as run empty.

    The feed arrives at the production rate, so the hopper holds only the
    rounding of the mass fed less the tablets made, of either sign and
    different in each species. That counts as empty: the tablets take the
    composition of the feed, not the ratio of those roundings.
    """
    fractions = _powder_fractions(api_fraction)  # [-]
    press = _press()
    production = press.production_rate  # [kg/s]
    press.Inlet = _feed(path, production, api_fraction=api_fraction)
    # Enough reports to meet roundings of both signs.
    times = np.linspace(0.0, 400.0, 41)  # [s]

    press.solve_unit(time_grid=times)

    result = press.result
    np.testing.assert_allclose(result.hopper_mass, 0.0, rtol=0.0,
                               atol=ALGEBRAIC_RTOL * production * 400.0)
    np.testing.assert_allclose(result.mass_frac, np.tile(fractions, (41, 1)),
                               rtol=ALGEBRAIC_RTOL, atol=0.0)
    np.testing.assert_allclose(result.in_die_density, in_die_density,
                               rtol=HAND_RTOL)
    np.testing.assert_allclose(result.compression_force, force,
                               rtol=HAND_RTOL)
    # A stream stores an absent species at a sentinel fraction of 2e-16.
    np.testing.assert_allclose(press.Outlet.mass_frac[:2], fractions[:2],
                               rtol=ALGEBRAIC_RTOL, atol=ALGEBRAIC_RTOL)

    # The rounding left in the hopper is not powder: without a feed there
    # is nothing to press.
    press.Inlet = _feed(path, 0.0, api_fraction=api_fraction)
    with pytest.raises(PharmaPySpecificationError,
                       match='nothing to press'):
        press.solve_unit(runtime=10.0)
    assert press.elapsed_time == 400.0


def test_charge_within_the_absolute_tolerance_counts_as_empty(path):
    """A picogram of A in the hopper, fed B at the production rate.

    The solve cannot tell such a content from zero, so it does not set the
    composition of the tablets: they are the feed. Taken as the hopper
    content, the denser A would lower the relative density in the die from
    0.7319 to 0.6417.
    """
    trace_mass = 1.0e-12  # [kg], a hundredth of the absolute tolerance
    press = _press()
    production = press.production_rate  # [kg/s]
    press.Phases = _charge(path, 1.0, mass=trace_mass)
    press.Inlet = _feed(path, production, api_fraction=0.0)
    times = np.linspace(0.0, 100.0, 11)  # [s]

    press.solve_unit(time_grid=times)

    result = press.result
    np.testing.assert_allclose(result.mass_frac,
                               np.tile(_powder_fractions(0.0), (11, 1)),
                               rtol=ALGEBRAIC_RTOL, atol=0.0)
    # 156.8642 mg / (1280 kg/m**3 * 167.4318 mm**3).
    np.testing.assert_allclose(result.in_die_density, 0.7319406,
                               rtol=HAND_RTOL)
    # The trace stays where it is.
    np.testing.assert_allclose(result.hopper_mass[:, 0], trace_mass,
                               rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(
        result.hopper_mass[:, 1], 0.0, rtol=0.0,
        atol=ALGEBRAIC_RTOL * production * 100.0)

    # Without a feed such a trace is not powder to press either.
    unfed = _press()
    unfed.Phases = _charge(path, 1.0, mass=trace_mass)
    unfed.Inlet = _feed(path, 0.0)
    with pytest.raises(PharmaPySpecificationError,
                       match='nothing to press'):
        unfed.solve_unit(runtime=10.0)


def test_thickness_that_presses_the_tablet_denser_than_its_solid_is_refused(
        path):
    """The punches close further than the solid of a tablet allows.

    The 121.0393 mm**3 of solid fill the closed die at a thickness of
    (121.0393 - 2 * 8.317682) / 50.26548 = 2.07705 mm.
    """
    press = _balanced_press(path)
    press.solve_unit(runtime=5.0)
    held = press.hopper_mass.copy()  # [kg]

    press.main_compression_thickness = 2.0 * METRE_PER_MILLIMETRE
    with pytest.raises(PharmaPyValueError, match='at most 1') as error:
        press.solve_unit(runtime=20.0)

    # 121.0393 / (50.26548 * 2 + 16.63536) = 1.033.
    message = str(error.value)
    assert 'main compression thickness of 0.002 m' in message
    assert 'got 1.033' in message
    # A solve without a duration is refused in the same terms.
    with pytest.raises(PharmaPyValueError,
                       match='thickness of 0.002 m at 5 s: .* at most 1'):
        press.solve_unit(runtime=0.0)
    assert press.elapsed_time == 5.0
    np.testing.assert_array_equal(press.hopper_mass, held)
    assert press.result.time[-1] == 5.0

    press.main_compression_thickness = 2.1 * METRE_PER_MILLIMETRE
    press.solve_unit(runtime=20.0)
    # 121.0393 / (50.26548 * 2.1 + 16.63536).
    assert press.result.in_die_density[-1] == pytest.approx(0.9905590,
                                                            rel=HAND_RTOL)
    assert press.elapsed_time == 25.0


def test_thickness_beyond_the_densest_state_of_the_powder_is_refused(path):
    # A powder whose Kawakita equation ends at a relative density of 0.75,
    # which the tablet reaches at a thickness of
    # (121.0393 / 0.75 - 16.63536) / 50.26548 = 2.87972 mm.
    press = _balanced_press(path, compaction=TabletCompaction(**STIFF))
    press.solve_unit(runtime=5.0)
    assert press.result.in_die_density[-1] == pytest.approx(IN_DIE_DENSITY,
                                                            rel=HAND_RTOL)

    press.main_compression_thickness = 2.8 * METRE_PER_MILLIMETRE
    with pytest.raises(PharmaPyValueError, match='densest state') as error:
        press.solve_unit(runtime=20.0)

    # 121.0393 / (50.26548 * 2.8 + 16.63536) = 0.7691.
    assert 'relative density of 0.7691 is not below 0.75' in str(error.value)
    assert 'Raise the thickness or lower the dosing position' in str(
        error.value)
    assert press.elapsed_time == 5.0


@pytest.mark.parametrize('changes, name', [
    # Speeds of Table 1 of Shahab et al. (2026): a ratio of 1.75, above
    # the 1.6 of the regression.
    (dict(turret_speed=20.0 / SECONDS_PER_MINUTE,
          feed_frame_speed=35.0 / SECONDS_PER_MINUTE), 'speed_ratio'),
    # 12 and 6 mm in a die of 8 mm: ratios of 1.5 and 0.75, outside 0.875
    # to 1.375.
    (dict(dosing_position=12.0 * METRE_PER_MILLIMETRE), 'fill_ratio'),
    (dict(dosing_position=6.0 * METRE_PER_MILLIMETRE), 'fill_ratio'),
])
def test_settings_outside_the_ranges_of_the_filling_law_are_refused(
        path, changes, name):
    press = _press(**changes)
    press.Phases = _charge(path)
    press.Inlet = _feed(path, PRODUCTION)

    with pytest.raises(PharmaPyValueError,
                       match='cannot fill its die') as error:
        press.tablet_mass
    assert name in str(error.value)
    with pytest.raises(PharmaPyValueError, match='cannot fill its die'):
        press.production_rate
    with pytest.raises(PharmaPyValueError, match='cannot fill its die'):
        press.solve_unit(runtime=10.0)
    assert press.elapsed_time == 0.0
    assert not hasattr(press, 'result')

    # Back inside the ranges the press runs.
    press.dosing_position = DOSING_POSITION
    press.turret_speed = TURRET_SPEED
    press.feed_frame_speed = FEED_FRAME_SPEED
    press.solve_unit(runtime=10.0)
    assert press.elapsed_time == 10.0


def test_comparison_with_the_tablets_that_pharmapy_2_reports(path):
    """Table 1 and section 4.1 of Shahab et al. (2026).

    The turret speed of 20 rev/min is below the 25 rev/min of the filling
    regression, so the law is given a speed range that takes it. The paper
    reports tablets of 161 mg, a force of around 8 kN and a strength of
    5 MPa. Only the weight is reproduced at the settings of its Table 1. At
    the 3 mm of that table the force and the strength are little more than
    half of the reported ones, which the model approaches at 2.5 mm, a
    thickness that the paper does not state. The difference is open in issue
    #53 of PharmaPy-FDA/PharmaPy.
    """
    extrapolated = FillingEfficacy(
        **dict(SILICA_THESIS, speed_ratio_range=(1.4, 1.8)))
    press = _balanced_press(
        path, filling=extrapolated,
        turret_speed=20.0 / SECONDS_PER_MINUTE,
        feed_frame_speed=35.0 / SECONDS_PER_MINUTE)

    # Efficacy 0.1289 * 35 / 20 + 1.9683 - 1.0759 = 1.117975 on the open
    # die of 410.4415 mm**3, and 22 * 20 / 60 tablets per second.
    assert press.tablet_mass == pytest.approx(161.5199e-6, rel=HAND_RTOL)
    assert press.production_rate == pytest.approx(1.184479e-3,
                                                  rel=HAND_RTOL)
    # One unit of the last digit that the paper prints, here and below.
    assert press.tablet_mass == pytest.approx(161.0e-6, abs=1.0e-6)

    press.solve_unit(runtime=10.0)
    result = press.result
    assert result.in_die_density[-1] == pytest.approx(0.7443729,
                                                      rel=HAND_RTOL)
    assert result.compression_force[-1] == pytest.approx(4182.393,
                                                         rel=HAND_RTOL)
    assert result.tensile_strength[-1] == pytest.approx(2.880683e6,
                                                        rel=HAND_RTOL)
    # The reported 8 kN and 5 MPa do not follow at the stated thickness.
    assert result.compression_force[-1] < 0.55 * 8.0e3
    assert result.tensile_strength[-1] < 0.60 * 5.0e6

    press.main_compression_thickness = 2.5 * METRE_PER_MILLIMETRE
    press.solve_unit(runtime=10.0)
    result = press.result
    assert result.in_die_density[-1] == pytest.approx(0.8758434,
                                                      rel=HAND_RTOL)
    assert result.compression_force[-1] == pytest.approx(7891.926,
                                                         rel=HAND_RTOL)
    assert result.tensile_strength[-1] == pytest.approx(5.588722e6,
                                                        rel=HAND_RTOL)
    assert result.compression_force[-1] == pytest.approx(8.0e3, abs=1.0e3)
    assert result.tensile_strength[-1] == pytest.approx(5.0e6, abs=1.0e6)


def _published(press):
    """Copy what a solve publishes.

    Parameters
    ----------
    press : TabletPress
        Solved press.

    Returns
    -------
    tuple
        The result and outlet objects, then copies of the hopper masses
        [kg], the elapsed time [s] and the reported profiles.
    """
    return (press.result, press.Outlet, press.hopper_mass.copy(),
            press.elapsed_time, copy.deepcopy(press.outputs))


def _assert_unchanged(press, before):
    """Check that a failed solve left the previous one in place.

    Parameters
    ----------
    press : TabletPress
        Press after the failed solve.
    before : tuple
        What ``_published`` returned before it.
    """
    after = _published(press)
    assert after[0] is before[0] and after[1] is before[1]
    np.testing.assert_array_equal(after[2], before[2])
    assert after[3] == before[3]
    assert list(after[4]) == list(before[4])
    for name, profile in before[4].items():
        np.testing.assert_array_equal(after[4][name], profile)
        np.testing.assert_array_equal(getattr(press.result, name), profile)


@pytest.mark.parametrize('name, value, message', [
    ('mass_flow', -1.0e-3, 'mass_flow'),  # [kg/s]
    ('mass_flow', np.nan, 'mass_flow'),
    # One entry would feed the whole flow of every species.
    ('mass_frac', np.array([1.0]), 'shape'),  # [-]
    ('mass_frac', np.array([0.1, 0.8, 0.0, 0.0, 0.0]), 'sum to one'),
    ('mass_frac', np.array([1.1, -0.1, 0.0, 0.0, 0.0]), 'nonnegative'),
])
def test_inlet_changed_to_an_invalid_feed_is_refused_at_the_next_solve(
        path, name, value, message):
    press = _balanced_press(path, charge_api_fraction=0.30)
    press.solve_unit(runtime=10.0)
    before = _published(press)

    setattr(press.Inlet, name, value)
    with pytest.raises(PharmaPyValueError, match=message):
        press.solve_unit(runtime=10.0)
    _assert_unchanged(press, before)

    # The assignment itself refuses the same stream.
    invalid = press.Inlet
    press.Inlet = _feed(path, press.production_rate)
    valid = press.Inlet
    with pytest.raises(PharmaPyValueError, match=message):
        press.Inlet = invalid
    assert press.Inlet is valid

    press.solve_unit(runtime=10.0)
    assert press.elapsed_time == 20.0


def test_outlet_that_cannot_be_built_leaves_the_previous_solve(path,
                                                               tmp_path):
    """The property database disappears between two solves.

    The outlet stream reads it again, after the integration has succeeded.
    """
    database = tmp_path / 'compounds.json'
    shutil.copyfile(path, database)
    press = _balanced_press(str(database), charge_api_fraction=0.30)
    reference = _balanced_press(path, charge_api_fraction=0.30)
    for unit in (press, reference):
        unit.solve_unit(runtime=2.0)
    before = _published(press)

    database.unlink()
    with pytest.raises(FileNotFoundError):
        press.solve_unit(runtime=3.0)
    _assert_unchanged(press, before)

    # A retry continues from 2 s, not from the failed solve.
    shutil.copyfile(path, database)
    for unit in (press, reference):
        unit.solve_unit(runtime=3.0)
    assert press.elapsed_time == 5.0
    np.testing.assert_array_equal(press.hopper_mass, reference.hopper_mass)


def test_solver_failure_leaves_the_previous_solve(path):
    """A press that is speeded up 1e12 s into a run.

    Consecutive times are 1.2e-4 s apart there, more than the first step
    that the tolerance asks for, so the solver gives up. Until then the
    turret stands almost still and nothing is fed.
    """
    idle_speed = 1.0e-13  # [rev/s]
    press = _press(turret_speed=idle_speed,
                   feed_frame_speed=1.5 * idle_speed)
    press.Phases = _charge(path)
    press.Inlet = _feed(path, 0.0)
    press.solve_unit(runtime=1e12)
    before = _published(press)

    press.turret_speed = TURRET_SPEED
    press.feed_frame_speed = FEED_FRAME_SPEED
    press.Inlet = _feed(path, press.production_rate, 0.50)
    with pytest.raises(RuntimeError, match='tablet press integration failed'):
        press.solve_unit(runtime=10.0)
    _assert_unchanged(press, before)


def _washed_out(path, charge_mass, **tolerances):
    """Displace a charge of 10 % A by B over 60 turnovers of the hopper.

    Parameters
    ----------
    path : str
        Property database.
    charge_mass : float
        Mass of the charge [kg].
    **tolerances
        ``rtol`` [-] and ``atol`` [kg] of the solve.

    Returns
    -------
    press : TabletPress
        The solved press, with a report at every turnover.
    states : numpy.ndarray
        Hopper masses that the solve returned [kg], shape (61, 5).
    """
    press = _press()
    production = press.production_rate  # [kg/s]
    press.Phases = _charge(path, 0.10, mass=charge_mass)
    press.Inlet = _feed(path, production, api_fraction=0.0)
    _, states = press.solve_unit(
        time_grid=charge_mass / production * np.arange(61), **tolerances)

    return press, states


def test_species_that_washes_out_ends_at_zero(path):
    """After 60 turnovers 1e-26 of A is left, far below the tolerance.

    The solver ends within its tolerance of zero on either side. A negative
    mass would leave a negative mass fraction in the outlet, which the next
    unit refuses.
    """
    charge_mass = 0.010  # [kg]

    press, states = _washed_out(path, charge_mass)

    result = press.result
    expected = 0.10 * charge_mass * np.exp(-np.arange(61.0))  # [kg]
    np.testing.assert_allclose(result.hopper_mass[:, 0], expected, rtol=0.0,
                               atol=SOLVE_RTOL * expected[0])
    assert np.all(result.hopper_mass >= 0)
    assert np.all(result.mass_frac >= 0)
    np.testing.assert_array_equal(states, result.hopper_mass)
    np.testing.assert_array_equal(press.hopper_mass, states[-1])
    times, species_flow = _species_flow_profile(press.Outlet, 5)
    np.testing.assert_array_equal(times, result.time)
    np.testing.assert_allclose(species_flow[:, 1],
                               PRODUCTION * result.mass_frac[:, 1],
                               rtol=HAND_RTOL)


def test_negative_mass_beyond_the_tolerance_is_refused(path):
    # At a relative tolerance of 1e-2 the washout of 0.1 kg ends at
    # -2.3e-10 kg of A, beyond the absolute tolerance of 1e-10 kg, with the
    # solver of SciPy (29 Dec 2026).
    with pytest.raises(RuntimeError, match="negative hopper mass.*'rtol'"):
        _washed_out(path, 0.1, rtol=1e-2)


def test_precompression_force_follows_from_the_same_law(path):
    press = _balanced_press(
        path, precompression_thickness=4.0 * METRE_PER_MILLIMETRE)

    press.solve_unit(time_grid=[0.0, 30.0])

    # The 121.0393 mm**3 of solid in 50.26548 * 4 + 16.63536 = 217.6973
    # mm**3: a relative density of 0.555998, and a pressure of
    # (0.555998 - 0.198) / (97.48e-9 * (0.198 - 0.1755 * 0.555998))
    # = 36.5708 MPa.
    result = press.result
    np.testing.assert_allclose(result.precompression_force, 1838.250,
                               rtol=HAND_RTOL)
    np.testing.assert_allclose(result.compression_force, COMPRESSION_FORCE,
                               rtol=HAND_RTOL)
    assert press.fstates_di['precompression_force']['units'] == 'N'
    np.testing.assert_array_equal(
        press.Outlet.y_inlet['precompression_force'],
        result.precompression_force)

    # At the thickness of the main compression it is the same force.
    press.precompression_thickness = THICKNESS
    press.solve_unit(runtime=0.0)
    np.testing.assert_allclose(press.result.precompression_force,
                               COMPRESSION_FORCE, rtol=HAND_RTOL)

    # Punches that close further before the main compression than in it
    # are refused, at the solve and when the press is built.
    press.precompression_thickness = 2.9 * METRE_PER_MILLIMETRE
    with pytest.raises(PharmaPyValueError,
                       match='precompression_thickness'):
        press.solve_unit(runtime=10.0)
    assert press.elapsed_time == 30.0
    with pytest.raises(PharmaPyValueError,
                       match='precompression_thickness'):
        _press(precompression_thickness=2.9 * METRE_PER_MILLIMETRE)

    # Without that stage no force is reported for it.
    press.precompression_thickness = None
    press.solve_unit(runtime=10.0)
    assert not hasattr(press.result, 'precompression_force')
    assert 'precompression_force' not in press.fstates_di
    assert 'precompression_force' not in press.Outlet.y_inlet
    assert press.elapsed_time == 40.0


def test_solve_needs_an_inlet_and_valid_time_arguments(path):
    unfed = _press()
    with pytest.raises(PharmaPySpecificationError, match='Inlet'):
        unfed.solve_unit(runtime=10.0)

    press = _balanced_press(path)
    with pytest.raises(PharmaPyValueError, match='exactly one'):
        press.solve_unit()
    with pytest.raises(PharmaPyValueError, match='exactly one'):
        press.solve_unit(runtime=5.0, time_grid=[0.0, 5.0])
    with pytest.raises(PharmaPyValueError, match='runtime'):
        press.solve_unit(runtime=-1.0)
    with pytest.raises(PharmaPyValueError, match='rtol'):
        press.solve_unit(runtime=5.0, rtol=0.0)
    with pytest.raises(PharmaPyValueError, match='atol'):
        press.solve_unit(runtime=5.0, atol=-1e-10)
    press.solve_unit(runtime=5.0)
    with pytest.raises(PharmaPyValueError, match='tablet press'):
        press.solve_unit(time_grid=[0.0, 10.0])
    assert press.elapsed_time == 5.0


@pytest.mark.parametrize('changes, error, name', [
    (dict(tooling='D-type'), PharmaPyTypeError, 'tooling'),
    (dict(filling=None), PharmaPyTypeError, 'filling'),
    (dict(compaction=dict(PARAMETERS)), PharmaPyTypeError, 'compaction'),
    (dict(num_stations=0), PharmaPyValueError, 'num_stations'),
    (dict(num_stations=22.5), PharmaPyValueError, 'num_stations'),
    (dict(num_stations=np.nan), PharmaPyValueError, 'num_stations'),
    (dict(hopper_area=0.0), PharmaPyValueError, 'hopper_area'),
    (dict(hopper_height=-1.0), PharmaPyValueError, 'hopper_height'),
    (dict(dosing_position=0.0), PharmaPyValueError, 'dosing_position'),
    (dict(main_compression_thickness=np.nan), PharmaPyValueError,
     'main_compression_thickness'),
    (dict(turret_speed=-0.5), PharmaPyValueError, 'turret_speed'),
    (dict(feed_frame_speed=np.inf), PharmaPyValueError, 'feed_frame_speed'),
    (dict(bulk_density=0.0), PharmaPyValueError, 'bulk_density'),
    (dict(precompression_thickness=0.0), PharmaPyValueError,
     'precompression_thickness'),
])
def test_invalid_parameters_are_refused(changes, error, name):
    with pytest.raises(error, match=name):
        _press(**changes)


def test_whole_number_of_stations_is_stored_as_an_integer():
    press = _press(num_stations=22.0)

    assert press.num_stations == 22
    assert type(press.num_stations) is int


def test_settings_are_checked_when_reassigned():
    precompression = 4.0 * METRE_PER_MILLIMETRE  # [m]
    press = _press(precompression_thickness=precompression)
    settings = dict(dosing_position=DOSING_POSITION,
                    main_compression_thickness=THICKNESS,
                    turret_speed=TURRET_SPEED,
                    feed_frame_speed=FEED_FRAME_SPEED,
                    bulk_density=BULK_DENSITY,
                    precompression_thickness=precompression)

    refused = (-8.0e-3, 0.0, np.nan, 'fast', np.inf, -1.0)
    for name, value in zip(settings, refused):
        with pytest.raises(PharmaPyValueError, match=name):
            setattr(press, name, value)
    # Only the pre-compression stage can be left out.
    with pytest.raises(PharmaPyValueError, match='turret_speed'):
        press.turret_speed = None

    for name, value in settings.items():
        assert getattr(press, name) == value
    press.precompression_thickness = None
    assert press.precompression_thickness is None
    # A setting is stored as a float.
    press.bulk_density = 400
    assert type(press.bulk_density) is float
    assert press.tablet_mass == pytest.approx(TABLET_MASS * 400.0 / 352.0,
                                              rel=HAND_RTOL)


def test_inlet_must_be_one_solid_stream(path):
    press = _press()
    liquid = LiquidStream(path, mass_flow=1e-3,
                          mass_frac=[0.0, 0.0, 0.0, 0.0, 1.0])
    sizes = np.linspace(10.0, 200.0, 20)  # [um]
    sized = SolidStream(
        path, mass_frac=_powder_fractions(1.0),
        distrib=np.exp(-(sizes - 100.0) ** 2 / 800.0),  # [#/um/s]
        x_distrib=sizes, kv=0.5)
    # A stream with sample times and no profiles to read at them.
    sampled = _feed(path, PRODUCTION)
    sampled.time_upstream = np.array([0.0, 10.0])  # [s]

    with pytest.raises(PharmaPyTypeError, match='SolidPhase'):
        press.Inlet = _charge(path)
    with pytest.raises(PharmaPyTypeError, match='LiquidStream'):
        press.Inlet = liquid
    with pytest.raises(PharmaPyTypeError, match='list'):
        press.Inlet = [_feed(path, PRODUCTION)]
    with pytest.raises(PharmaPyNonImplementedError,
                       match='size distribution'):
        press.Inlet = sized
    with pytest.raises(PharmaPyValueError, match='y_inlet'):
        press.Inlet = sampled
    negative = _feed(path, PRODUCTION)
    negative.mass_flow = -1e-3
    with pytest.raises(PharmaPyValueError, match='mass_flow'):
        press.Inlet = negative
    # Valid profiles do not make up for it.
    negative.time_upstream = np.array([0.0])  # [s]
    negative.y_inlet = {
        'mass_flow': np.array([PRODUCTION]),
        'mass_frac': np.array([_powder_fractions(0.1)])}  # [kg/s], [-]
    with pytest.raises(PharmaPyValueError, match="'mass_flow of an inlet'"):
        press.Inlet = negative
    assert press.Inlet is None
    assert press.hopper_mass is None


def test_inlet_and_charge_must_agree(path, data_path):
    # A database with the four species A, B, C and solv.
    other_path = str(data_path['integration'] / 'pfr_test_pure_comp.json')
    other_feed = SolidStream(other_path, mass_flow=PRODUCTION,
                             mass_frac=[0.1, 0.9, 0.0, 0.0])
    other_charge = SolidPhase(other_path, mass=0.5,
                              mass_frac=[0.1, 0.9, 0.0, 0.0])
    warm_feed = _feed(path, PRODUCTION, temp=310.0)
    pressurized_feed = _feed(path, PRODUCTION, pres=2.0e5)

    fed_first = _press()
    feed = _feed(path, PRODUCTION)
    fed_first.Inlet = feed
    with pytest.raises(PharmaPyValueError, match='keep the species'):
        fed_first.Phases = other_charge
    with pytest.raises(PharmaPyValueError, match='keep the species'):
        fed_first.Inlet = other_feed
    assert fed_first.Phases is None and fed_first.Inlet is feed
    np.testing.assert_array_equal(fed_first.hopper_mass, 0.0)

    charged_first = _press()
    charged_first.Phases = _charge(path, 0.30)
    with pytest.raises(PharmaPyValueError, match='keep the species'):
        charged_first.Inlet = other_feed
    with pytest.raises(PharmaPyNonImplementedError, match='energy balance'):
        charged_first.Inlet = warm_feed
    with pytest.raises(PharmaPyNonImplementedError, match='energy balance'):
        charged_first.Inlet = pressurized_feed
    assert charged_first.Inlet is None
    # 0.5 kg of 30 % A.
    np.testing.assert_allclose(charged_first.hopper_mass,
                               [0.15, 0.35, 0.0, 0.0, 0.0],
                               rtol=ALGEBRAIC_RTOL)

    warm = _press()
    warm.Inlet = warm_feed
    with pytest.raises(PharmaPyNonImplementedError, match='energy balance'):
        warm.Phases = _charge(path, 0.30)
    assert warm.Phases is None
    np.testing.assert_array_equal(warm.hopper_mass, 0.0)


def test_charge_must_be_one_solid_phase_before_the_first_solve(path):
    press = _press()
    press.Inlet = _feed(path, press.production_rate)
    charge = _charge(path, 0.30)
    sizes = np.linspace(10.0, 200.0, 20)  # [um]
    sized = SolidPhase(
        path, mass_frac=_powder_fractions(1.0),
        distrib=np.exp(-(sizes - 100.0) ** 2 / 800.0),  # [#/um]
        x_distrib=sizes, kv=0.5)

    with pytest.raises(PharmaPyTypeError, match='SolidStream'):
        press.Phases = _feed(path, PRODUCTION)
    with pytest.raises(PharmaPyTypeError, match='SolidPhase, SolidPhase'):
        press.Phases = [charge, charge]
    with pytest.raises(PharmaPyTypeError, match='empty list'):
        press.Phases = []
    with pytest.raises(PharmaPyNonImplementedError,
                       match='size distribution'):
        press.Phases = sized
    with pytest.raises(PharmaPyValueError, match='mass of the hopper'):
        press.Phases = _charge(path, 0.30, mass=0.0)
    assert press.Phases is None

    # A one-entry list is accepted, and the phase object is not changed.
    press.Phases = [charge]
    assert press.Phases == [charge]
    press.solve_unit(runtime=5.0)
    assert charge.mass == 0.5
    with pytest.raises(PharmaPySpecificationError, match='has been solved'):
        press.Phases = charge


def test_feed_can_change_between_solves(path):
    press = _balanced_press(path)
    production = press.production_rate  # [kg/s]
    press.solve_unit(runtime=100.0)

    # A feed of the same blend at half the production draws the hopper
    # down.
    press.Inlet = _feed(path, 0.5 * production)
    press.solve_unit(runtime=40.0)

    assert press.hopper_mass.sum() == pytest.approx(
        CHARGE_MASS - 0.5 * production * 40.0, rel=SOLVE_RTOL)
    assert press.elapsed_time == 140.0
