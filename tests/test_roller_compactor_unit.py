"""``RollerCompactor`` on a constant feed.

The expected values are closed forms: a hopper that fills at the feed less
the throughput, first-order lags of the roll pressure and the roll speed,
and the washout of a hopper charge, which is exponential in solid volume
when the rolls draw the solid volume that is fed. The throughput and the
solid fractions come from ``JohansonCompaction``, which
``test_roller_compaction_law.py`` checks on its own; the solid densities
are worked out here from the database values. Species A and B of the
shipped database (tests/Flowsheet/data) stand in for the API and the
excipient. Runs on SciPy, without Assimulo, in about a second.
"""

import copy
import re
import shutil

import numpy as np
import pytest

from PharmaPy.Blenders import _species_flow_profile
from PharmaPy.Errors import (PharmaPyNonImplementedError,
                             PharmaPySpecificationError, PharmaPyTypeError,
                             PharmaPyValueError)
from PharmaPy.Phases import SolidPhase
from PharmaPy.RollerCompactors import JohansonCompaction, RollerCompactor
from PharmaPy.Streams import LiquidStream, SolidStream

pytestmark = pytest.mark.unit

PASCAL_PER_BAR = 1.0e5  # [Pa/bar], exact
SECONDS_PER_MINUTE = 60.0  # [s/min], exact
SECONDS_PER_HOUR = 3600.0  # [s/h], exact

# Alexanderwerk WP120 and the compensated parameter set: Tables 2 and 4 of
# Huang et al. (2024, Comput. Chem. Eng. 183:108586).
ROLL_DIAMETER = 0.120  # [m]
ROLL_WIDTH = 0.040  # [m]
ROLL_FORCE_COEFFICIENT = 0.369e3 / PASCAL_PER_BAR  # [N/Pa], 0.369 kN/bar
EFFECTIVE_FRICTION_ANGLE = np.radians(44.5)  # [rad]
WALL_FRICTION_ANGLE = np.radians(35.1)  # [rad]
COMPRESSIBILITY = 4.828  # [-]
PRECONSOLIDATION_SOLID_FRACTION = 0.291  # [-]
RELAXATION_FACTOR = 1.051  # [-]
GAP_COMPENSATION = 0.318e-3  # [m]

# Nominal operation of Table 3 of Shahab et al. (2026, Comput. Chem. Eng.
# 209:109593) and the feed of that paper.
ROLL_GAP = 1.4e-3  # [m]
ROLL_PRESSURE = 30.0 * PASCAL_PER_BAR  # [Pa]
ROLL_SPEED = 4.5 / SECONDS_PER_MINUTE  # [rev/s], 4.5 rpm
FEED_FLOW = 10.0 / SECONDS_PER_HOUR  # [kg/s], 10 kg/h
FEED_API_FRACTION = 0.10  # [-]
# Shahab et al. use 3 s for both time constants (Table C.7). The roll speed
# takes an assumed 5 s here, so that swapping the two shows.
PRESSURE_TIME_CONSTANT = 3.0  # [s]
SPEED_TIME_CONSTANT = 5.0  # [s]

# Database values of the two powders.
SOLID_DENSITY_A = 1230.0  # [kg/m**3]
SOLID_DENSITY_B = 864.7  # [kg/m**3]

# A few double roundings in products and sums.
ALGEBRAIC_RTOL = 1e-12  # [-]
# The compactor solves at a relative tolerance of 1e-10. The worst miss
# against the closed forms below was between 1e-8 and 3e-8 (15 Dec 2026).
SOLVE_RTOL = 1e-6  # [-]
# For states that decay to zero: a hundred times the absolute tolerance of
# the solve, 1e-10, in the unit of the state.
SOLVE_ATOL = 1e-8  # [Pa], [rev/s], [kg/s]


@pytest.fixture
def path(data_path):
    """Return the shipped five-species property database.

    Parameters
    ----------
    data_path : dict
        Test data directories, from ``conftest.py``.

    Returns
    -------
    str
        Path of ``tests/Flowsheet/data/compound_database.json``.
    """
    return str(data_path['flowsheet'] / 'compound_database.json')


def _law():
    """Build the compaction law of the WP120 with the compensated set.

    Returns
    -------
    JohansonCompaction
        The law.
    """
    return JohansonCompaction(
        roll_diameter=ROLL_DIAMETER, roll_width=ROLL_WIDTH,
        roll_force_coefficient=ROLL_FORCE_COEFFICIENT,
        effective_friction_angle=EFFECTIVE_FRICTION_ANGLE,
        wall_friction_angle=WALL_FRICTION_ANGLE,
        compressibility=COMPRESSIBILITY,
        preconsolidation_solid_fraction=PRECONSOLIDATION_SOLID_FRACTION,
        relaxation_factor=RELAXATION_FACTOR,
        gap_compensation=GAP_COMPENSATION)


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


def _feed(path, mass_flow=FEED_FLOW, api_fraction=FEED_API_FRACTION,
          **options):
    """Build a feed of A in B.

    Parameters
    ----------
    path : str
        Property database.
    mass_flow : float, optional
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


def _compactor(path=None, **changes):
    """Build the compactor at its nominal operation.

    Parameters
    ----------
    path : str, optional
        Property database. With it the compactor is fed 10 kg/h of 10 % A
        in B; without it no inlet is assigned.
    **changes
        Constructor arguments that replace the nominal ones.

    Returns
    -------
    RollerCompactor
        Unsolved compactor with an empty hopper.
    """
    arguments = dict(compaction=_law(), roll_gap=ROLL_GAP,
                     roll_pressure_setpoint=ROLL_PRESSURE,
                     roll_speed_setpoint=ROLL_SPEED,
                     pressure_time_constant=PRESSURE_TIME_CONSTANT,
                     speed_time_constant=SPEED_TIME_CONSTANT)
    arguments.update(changes)
    compactor = RollerCompactor(**arguments)
    if path is not None:
        compactor.Inlet = _feed(path)

    return compactor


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
    return 1.0 / (api_fraction / SOLID_DENSITY_A
                  + (1.0 - api_fraction) / SOLID_DENSITY_B)


def _solid_volume_flow(roll_pressure=ROLL_PRESSURE, roll_gap=ROLL_GAP,
                       roll_speed=ROLL_SPEED):
    """Volume of pore-free solid that the rolls carry through the gap.

    Parameters
    ----------
    roll_pressure : float, optional
        Hydraulic pressure on the rolls [Pa].
    roll_gap : float, optional
        Roll gap [m].
    roll_speed : float, optional
        Roll speed [rev/s].

    Returns
    -------
    float
        Solid volume flow [m**3/s]: the mass throughput of a powder of
        1000 kg/m**3 over that density.
    """
    return _law().mass_throughput(roll_pressure, roll_gap, roll_speed,
                                  1000.0) / 1000.0


def test_hopper_takes_the_feed_that_the_rolls_do_not_draw(path):
    compactor = _compactor(path)
    density = _true_density(FEED_API_FRACTION)  # [kg/m**3]
    ribbon_flow = _solid_volume_flow() * density  # [kg/s]
    times = np.array([0.0, 100.0, 400.0, 1000.0])  # [s]

    time, states = compactor.solve_unit(time_grid=times)

    result = compactor.result
    # The nominal rolls draw less than the 10 kg/h of the feeders.
    assert 0.3 * FEED_FLOW < ribbon_flow < 0.6 * FEED_FLOW
    np.testing.assert_array_equal(time, times)
    assert states.shape == (4, 7)
    np.testing.assert_allclose(result.mass_flow, ribbon_flow,
                               rtol=SOLVE_RTOL)
    held = (FEED_FLOW - ribbon_flow) * times  # [kg]
    np.testing.assert_allclose(result.hopper_mass[:, 0],
                               FEED_API_FRACTION * held, rtol=SOLVE_RTOL)
    np.testing.assert_allclose(result.hopper_mass[:, 1],
                               (1 - FEED_API_FRACTION) * held,
                               rtol=SOLVE_RTOL)
    # A species that is not fed stays out of the hopper.
    np.testing.assert_array_equal(result.hopper_mass[:, 2:], 0.0)
    np.testing.assert_array_equal(states[:, :5], result.hopper_mass)
    # The ribbon of the empty hopper at the start has the feed composition.
    np.testing.assert_allclose(
        result.mass_frac, np.tile(_powder_fractions(FEED_API_FRACTION),
                                  (4, 1)), rtol=SOLVE_RTOL)

    solid_fraction = _law().ribbon_solid_fraction(ROLL_PRESSURE, ROLL_GAP)
    np.testing.assert_allclose(result.solid_fraction, solid_fraction,
                               rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(result.ribbon_density,
                               solid_fraction * density, rtol=SOLVE_RTOL)
    np.testing.assert_allclose(states[:, 5], ROLL_PRESSURE,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(states[:, 6], ROLL_SPEED, rtol=SOLVE_RTOL)


def test_reassigned_setpoints_are_approached_through_their_lags(path):
    compactor = _compactor(path)
    compactor.solve_unit(runtime=50.0)
    new_pressure = 60.0 * PASCAL_PER_BAR  # [Pa]
    new_speed = 6.0 / SECONDS_PER_MINUTE  # [rev/s]
    elapsed = np.array([0.0, 1.0, 3.0, 5.0, 10.0, 30.0])  # [s]

    compactor.roll_pressure_setpoint = new_pressure
    compactor.roll_speed_setpoint = new_speed
    time, _ = compactor.solve_unit(time_grid=50.0 + elapsed)

    # First-order lags of 3 s and 5 s from 30 bar and 4.5 rpm.
    pressure = new_pressure + (ROLL_PRESSURE - new_pressure) * np.exp(
        -elapsed / PRESSURE_TIME_CONSTANT)  # [Pa]
    speed = new_speed + (ROLL_SPEED - new_speed) * np.exp(
        -elapsed / SPEED_TIME_CONSTANT)  # [rev/s]
    result = compactor.result
    np.testing.assert_array_equal(time, 50.0 + elapsed)
    np.testing.assert_allclose(result.roll_pressure, pressure,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(result.roll_speed, speed, rtol=SOLVE_RTOL)
    # After one time constant each lag has covered 1 - 1 / e of its step.
    assert result.roll_pressure[2] == pytest.approx(
        new_pressure - 30.0 * PASCAL_PER_BAR / np.e, rel=SOLVE_RTOL)
    assert result.roll_speed[3] == pytest.approx(
        new_speed - 1.5 / SECONDS_PER_MINUTE / np.e, rel=SOLVE_RTOL)

    law = _law()
    density = _true_density(FEED_API_FRACTION)  # [kg/m**3]
    np.testing.assert_allclose(
        result.solid_fraction, law.ribbon_solid_fraction(pressure, ROLL_GAP),
        rtol=SOLVE_RTOL)
    np.testing.assert_allclose(
        result.mass_flow,
        law.mass_throughput(pressure, ROLL_GAP, speed, density),
        rtol=SOLVE_RTOL)
    assert np.all(np.diff(result.solid_fraction) > 0)
    assert compactor.roll_pressure == result.roll_pressure[-1]
    assert compactor.roll_speed == result.roll_speed[-1]


def test_hopper_charge_washes_out_exponentially_in_solid_volume(path):
    """A charge of 30 % A is displaced by a feed of 10 % A.

    The rolls draw a fixed volume of solid per unit time. Fed that same
    solid volume, the hopper keeps its solid volume ``V`` while the volume
    of each species relaxes to that of the feed with the time constant
    ``V / Q``. The hopper mass changes, because A is denser than B.
    """
    charge_mass = 0.5  # [kg]
    charge_api = 0.30  # [-]
    solid_flow = _solid_volume_flow()  # [m**3/s]
    feed_flow = solid_flow * _true_density(FEED_API_FRACTION)  # [kg/s]

    compactor = _compactor()
    compactor.Phases = SolidPhase(path, mass=charge_mass,
                                  mass_frac=_powder_fractions(charge_api))
    compactor.Inlet = _feed(path, mass_flow=feed_flow)

    solid_volume = charge_mass / _true_density(charge_api)  # [m**3]
    washout_time = solid_volume / solid_flow  # [s], about 390 s
    times = washout_time * np.array([0.0, 0.25, 1.0, 3.0, 6.0])  # [s]
    compactor.solve_unit(time_grid=times)

    # Solid volume of A in the charge and in the same volume of feed.
    start_volume = charge_mass * charge_api / SOLID_DENSITY_A  # [m**3]
    end_volume = (solid_volume * _true_density(FEED_API_FRACTION)
                  * FEED_API_FRACTION / SOLID_DENSITY_A)  # [m**3]
    api_volume = end_volume + (start_volume - end_volume) * np.exp(
        -times / washout_time)  # [m**3]
    api_mass = SOLID_DENSITY_A * api_volume  # [kg]
    excipient_mass = SOLID_DENSITY_B * (solid_volume - api_volume)  # [kg]

    result = compactor.result
    np.testing.assert_allclose(result.hopper_mass[:, 0], api_mass,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(result.hopper_mass[:, 1], excipient_mass,
                               rtol=SOLVE_RTOL)
    np.testing.assert_array_equal(result.hopper_mass[:, 2:], 0.0)
    api_fraction = api_mass / (api_mass + excipient_mass)  # [-]
    np.testing.assert_allclose(result.mass_frac[:, 0], api_fraction,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(
        result.mass_flow, solid_flow * _true_density(api_fraction),
        rtol=SOLVE_RTOL)
    np.testing.assert_allclose(
        result.ribbon_density,
        _law().ribbon_solid_fraction(ROLL_PRESSURE, ROLL_GAP)
        * _true_density(api_fraction), rtol=SOLVE_RTOL)
    # The ribbon starts at the composition of the charge and the hopper
    # loses mass as the lighter blend replaces it.
    assert result.mass_frac[0, 0] == pytest.approx(charge_api,
                                                   rel=ALGEBRAIC_RTOL)
    assert result.hopper_mass[-1].sum() < 0.95 * charge_mass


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
    compactor : RollerCompactor
        The solved compactor, with a report at every turnover.
    states : numpy.ndarray
        States that the solve returned, shape (61, 7).
    """
    solid_flow = _solid_volume_flow()  # [m**3/s]
    compactor = _compactor()
    compactor.Phases = SolidPhase(path, mass=charge_mass,
                                  mass_frac=_powder_fractions(0.10))
    compactor.Inlet = _feed(path, mass_flow=solid_flow * SOLID_DENSITY_B,
                            api_fraction=0.0)
    turnover = charge_mass / _true_density(0.10) / solid_flow  # [s]
    _, states = compactor.solve_unit(time_grid=turnover * np.arange(61),
                                     **tolerances)

    return compactor, states


def test_species_that_washes_out_ends_at_zero(path):
    """After 60 turnovers 1e-26 of A is left, far below the tolerance.

    The solver ends within its tolerance of zero on either side. A negative
    mass would leave a negative mass fraction in the outlet, which the next
    unit refuses.
    """
    charge_mass = 0.010  # [kg]

    compactor, states = _washed_out(path, charge_mass)

    result = compactor.result
    expected = 0.10 * charge_mass * np.exp(-np.arange(61.0))  # [kg]
    np.testing.assert_allclose(result.hopper_mass[:, 0], expected, rtol=0.0,
                               atol=SOLVE_RTOL * expected[0])
    assert np.all(result.hopper_mass >= 0)
    assert np.all(result.mass_frac >= 0)
    np.testing.assert_array_equal(states[:, :5], result.hopper_mass)
    np.testing.assert_array_equal(compactor.hopper_mass, states[-1, :5])
    times, species_flow = _species_flow_profile(compactor.Outlet, 5)
    np.testing.assert_array_equal(times, result.time)
    np.testing.assert_allclose(species_flow[:, 1],
                               result.mass_flow * result.mass_frac[:, 1],
                               rtol=ALGEBRAIC_RTOL)


def test_negative_mass_beyond_the_tolerance_is_refused(path):
    # At a relative tolerance of 1e-3 the washout of 0.5 kg ends at
    # -1.9e-10 kg of A, twice the absolute tolerance, with SciPy 1.11 and
    # 1.17 (28 Dec 2026).
    with pytest.raises(RuntimeError, match="negative hopper mass.*'rtol'"):
        _washed_out(path, 0.5, rtol=1e-3)


def test_stopped_rolls_fill_the_hopper_and_start_through_their_lag(path):
    compactor = _compactor(path, roll_speed_setpoint=0.0)

    compactor.solve_unit(time_grid=[0.0, 40.0, 90.0])

    filled = compactor.result
    np.testing.assert_array_equal(filled.mass_flow, 0.0)
    np.testing.assert_allclose(filled.hopper_mass.sum(axis=1),
                               FEED_FLOW * np.array([0.0, 40.0, 90.0]),
                               rtol=SOLVE_RTOL)
    # The rolls are pressed together although they do not turn.
    np.testing.assert_allclose(
        filled.solid_fraction,
        _law().ribbon_solid_fraction(ROLL_PRESSURE, ROLL_GAP),
        rtol=ALGEBRAIC_RTOL)
    assert compactor.Outlet.mass_flow == 0.0

    compactor.roll_speed_setpoint = ROLL_SPEED
    elapsed = np.array([0.0, 5.0, 20.0])  # [s]
    compactor.solve_unit(time_grid=90.0 + elapsed)

    speed = ROLL_SPEED * (1 - np.exp(-elapsed / SPEED_TIME_CONSTANT))
    started = compactor.result
    np.testing.assert_allclose(started.roll_speed, speed, rtol=SOLVE_RTOL,
                               atol=SOLVE_ATOL)
    np.testing.assert_allclose(
        started.mass_flow,
        _solid_volume_flow(roll_speed=speed)
        * _true_density(FEED_API_FRACTION), rtol=SOLVE_RTOL,
        atol=SOLVE_ATOL)
    assert started.mass_flow[0] == 0.0 < started.mass_flow[1]


def test_rolls_are_released_and_stopped_through_their_lags(path):
    compactor = _compactor(path)
    compactor.solve_unit(runtime=20.0)
    elapsed = np.array([0.0, 2.0, 6.0, 15.0, 60.0, 200.0])  # [s]

    compactor.roll_pressure_setpoint = 0.0
    compactor.roll_speed_setpoint = 0.0
    compactor.solve_unit(time_grid=20.0 + elapsed)

    result = compactor.result
    # At 200 s the two are 1e-29 and 4e-18 of their start values, below
    # the absolute tolerance of the solve.
    np.testing.assert_allclose(
        result.roll_pressure,
        ROLL_PRESSURE * np.exp(-elapsed / PRESSURE_TIME_CONSTANT),
        rtol=SOLVE_RTOL, atol=SOLVE_ATOL)
    np.testing.assert_allclose(
        result.roll_speed,
        ROLL_SPEED * np.exp(-elapsed / SPEED_TIME_CONSTANT),
        rtol=SOLVE_RTOL, atol=SOLVE_ATOL)
    assert np.all(result.roll_pressure >= 0)
    assert np.all(result.roll_speed >= 0)
    assert np.all(np.diff(result.mass_flow) < 0)
    assert result.mass_flow[-1] < SOLVE_ATOL


def test_outlet_stream_is_the_final_ribbon_with_its_profiles(path):
    # Conditions away from the defaults of a stream, so that an outlet at
    # the defaults shows.
    conditions = dict(temp=305.0, pres=1.2e5)  # [K], [Pa]
    compactor = _compactor()
    compactor.Inlet = _feed(path, **conditions)
    compactor.Phases = SolidPhase(path, mass=0.2,
                                  mass_frac=_powder_fractions(0.40),
                                  **conditions)
    compactor.roll_pressure_setpoint = 60.0 * PASCAL_PER_BAR
    times = np.array([0.0, 2.0, 8.0, 300.0])  # [s]

    _, states = compactor.solve_unit(time_grid=times)

    outlet = compactor.Outlet
    result = compactor.result
    feed = compactor.Inlet
    assert isinstance(outlet, SolidStream)
    assert outlet.mass_flow == pytest.approx(result.mass_flow[-1],
                                             rel=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(outlet.mass_frac[:2], result.mass_frac[-1, :2],
                               rtol=ALGEBRAIC_RTOL)
    assert outlet.solid_fraction == result.solid_fraction[-1]
    assert (outlet.temp, outlet.pres) == (305.0, 1.2e5)
    assert outlet.path_data == feed.path_data
    # Pore-free solid volume of the final ribbon.
    assert outlet.vol_flow == pytest.approx(
        result.mass_flow[-1] / _true_density(result.mass_frac[-1, 0]),
        rel=SOLVE_RTOL)
    # The hopper content of the compactor is not the returned array.
    held = compactor.hopper_mass.copy()  # [kg]
    states[:] = -1.0
    np.testing.assert_array_equal(compactor.hopper_mass, held)
    assert held.sum() > 0.2

    np.testing.assert_array_equal(outlet.time_upstream, times)
    assert outlet.y_upstream is outlet.y_inlet
    assert sorted(outlet.y_inlet) == ['mass_flow', 'mass_frac',
                                      'solid_fraction']
    np.testing.assert_array_equal(outlet.y_inlet['mass_flow'],
                                  result.mass_flow)
    np.testing.assert_array_equal(outlet.y_inlet['mass_frac'],
                                  result.mass_frac)
    np.testing.assert_array_equal(outlet.y_inlet['solid_fraction'],
                                  result.solid_fraction)
    assert result.mass_frac.shape == (4, 5)
    # The ribbon densifies as the pressure rises and loses A as the charge
    # washes out, so the rows cannot be mixed up.
    assert np.all(np.diff(result.solid_fraction) > 0)
    assert np.all(np.diff(result.mass_frac[:, 0]) < 0)
    assert result.mass_frac[0, 0] == pytest.approx(0.40, rel=ALGEBRAIC_RTOL)
    # The profiles are copies: the result cannot be changed through them.
    for name in ('mass_flow', 'mass_frac', 'solid_fraction'):
        outlet.y_inlet[name][:] = -1.0
    assert np.all(result.mass_flow > 0)
    assert np.all(result.mass_frac >= 0)
    assert np.all(result.solid_fraction > 0)

    by_species = result.retrieve_state('hopper_mass')
    assert list(by_species) == ['A', 'B', 'C', 'D', 'solvent']
    np.testing.assert_array_equal(by_species['B'], result.hopper_mass[:, 1])


def test_consecutive_solves_continue_the_first_one(path):
    def started():
        """Build a compactor that is moving to new setpoints.

        Returns
        -------
        RollerCompactor
            Compactor with a charge of 40 % A, at 30 bar and 4.5 rpm on its
            way to 55 bar and 6 rpm.
        """
        compactor = _compactor(path)
        compactor.Phases = SolidPhase(path, mass=0.2,
                                      mass_frac=_powder_fractions(0.40))
        compactor.roll_pressure_setpoint = 55.0 * PASCAL_PER_BAR
        compactor.roll_speed_setpoint = 6.0 / SECONDS_PER_MINUTE
        return compactor

    whole, split = started(), started()

    whole.solve_unit(runtime=20.0)
    split.solve_unit(runtime=7.0)
    time, _ = split.solve_unit(runtime=13.0)

    assert time[0] == 7.0
    assert split.elapsed_time == whole.elapsed_time == 20.0
    np.testing.assert_allclose(split.hopper_mass[:2], whole.hopper_mass[:2],
                               rtol=SOLVE_RTOL)
    assert split.roll_pressure == pytest.approx(whole.roll_pressure,
                                                rel=SOLVE_RTOL)
    assert split.roll_speed == pytest.approx(whole.roll_speed,
                                             rel=SOLVE_RTOL)
    # Both are far from where they started.
    assert whole.roll_pressure > 54.9 * PASCAL_PER_BAR
    assert whole.hopper_mass.sum() > 0.21


def test_zero_runtime_reports_the_current_state_at_a_new_gap(path):
    compactor = _compactor(path)
    compactor.solve_unit(runtime=12.0)
    held = compactor.hopper_mass.copy()  # [kg]
    wide_gap = 2.0e-3  # [m]

    compactor.roll_gap = wide_gap
    time, states = compactor.solve_unit(runtime=0.0)

    np.testing.assert_array_equal(time, [12.0])
    np.testing.assert_array_equal(states[0, :5], held)
    assert compactor.elapsed_time == 12.0
    # The wider gap carries more powder at a lower solid fraction.
    density = _true_density(FEED_API_FRACTION)  # [kg/m**3]
    assert compactor.result.mass_flow[0] == pytest.approx(
        _solid_volume_flow(roll_gap=wide_gap) * density, rel=SOLVE_RTOL)
    assert compactor.Outlet.mass_flow > 1.2 * _solid_volume_flow() * density
    assert compactor.Outlet.solid_fraction == pytest.approx(
        _law().ribbon_solid_fraction(ROLL_PRESSURE, wide_gap),
        rel=SOLVE_RTOL)


def test_runtime_reports_the_start_and_the_end(path):
    compactor = _compactor(path)

    time, states = compactor.solve_unit(runtime=30.0)

    assert time[0] == 0.0 and time[-1] == 30.0
    assert np.all(np.diff(time) > 0)
    assert states.shape == (time.size, 7)


def test_hopper_that_runs_empty_is_refused_and_leaves_the_unit_as_it_was(
        path):
    # 20 g of the feed blend, fed 2 kg/h: the rolls draw more than twice
    # that, at a constant flow because the composition does not change.
    charge_mass = 0.02  # [kg]
    feed_flow = 2.0 / SECONDS_PER_HOUR  # [kg/s]
    compactor = _compactor()
    compactor.Phases = SolidPhase(
        path, mass=charge_mass,
        mass_frac=_powder_fractions(FEED_API_FRACTION))
    compactor.Inlet = _feed(path, mass_flow=feed_flow)
    ribbon_flow = (_solid_volume_flow()
                   * _true_density(FEED_API_FRACTION))  # [kg/s]
    empty_time = charge_mass / (ribbon_flow - feed_flow)  # [s]
    assert 10.0 < empty_time < 100.0
    held = compactor.hopper_mass.copy()  # [kg]

    with pytest.raises(PharmaPyValueError, match='runs empty') as error:
        compactor.solve_unit(runtime=200.0)

    reported = float(re.search(r'runs empty at ([0-9.e+-]+) s',
                               str(error.value)).group(1))  # [s]
    # The message carries six significant figures.
    assert reported == pytest.approx(empty_time, rel=1e-5)
    assert compactor.elapsed_time == 0.0
    np.testing.assert_array_equal(compactor.hopper_mass, held)
    assert not hasattr(compactor, 'result')
    assert not hasattr(compactor, 'Outlet')

    # A solve that ends before that time passes.
    compactor.solve_unit(runtime=0.5 * empty_time)
    assert compactor.hopper_mass.sum() == pytest.approx(0.5 * charge_mass,
                                                        rel=SOLVE_RTOL)


def test_hopper_that_dips_below_empty_between_two_reports_is_refused(path):
    """Rolls that slow down draw more than the feed only at first.

    The feed is one species at ``F``. The rolls slow from a throughput of
    ``2 F`` to ``F / 2`` through their lag ``tau``, so the ribbon flow is
    ``F / 2 + 3 F / 2 * exp(-t / tau)``. It crosses the feed at
    ``tau * ln(3)``, by when the hopper has lost
    ``F * tau * (1 - ln(3) / 2)``, and the hopper gains mass afterwards.
    """
    ribbon_flow = _solid_volume_flow() * SOLID_DENSITY_A  # [kg/s]
    feed_flow = 0.5 * ribbon_flow  # [kg/s]
    lost = feed_flow * SPEED_TIME_CONSTANT * (
        1.0 - 0.5 * np.log(3.0))  # [kg]
    end_time = 60.0  # [s]

    def slowing(charge_mass):
        """Build the compactor with its rolls set to a quarter speed.

        Parameters
        ----------
        charge_mass : float
            Mass of the charge of A [kg].

        Returns
        -------
        RollerCompactor
            Compactor at the nominal roll speed with the new setpoint.
        """
        compactor = _compactor()
        compactor.Phases = SolidPhase(path, mass=charge_mass,
                                      mass_frac=_powder_fractions(1.0))
        compactor.Inlet = _feed(path, mass_flow=feed_flow, api_fraction=1.0)
        compactor.roll_speed_setpoint = 0.25 * ROLL_SPEED

        return compactor

    short = slowing(0.9 * lost)
    with pytest.raises(PharmaPyValueError, match='runs empty') as error:
        short.solve_unit(time_grid=[0.0, end_time])
    reported = float(re.search(r'runs empty at ([0-9.e+-]+) s',
                               str(error.value)).group(1))  # [s]
    assert 0.0 < reported < SPEED_TIME_CONSTANT * np.log(3.0)
    assert short.elapsed_time == 0.0

    # A charge that covers the loss passes, and ends above where it began.
    bridging = slowing(1.1 * lost)
    bridging.solve_unit(time_grid=[0.0, end_time])
    drawn = (0.25 * ribbon_flow * end_time
             + 0.75 * ribbon_flow * SPEED_TIME_CONSTANT
             * (1.0 - np.exp(-end_time / SPEED_TIME_CONSTANT)))  # [kg]
    expected = 1.1 * lost + feed_flow * end_time - drawn  # [kg]
    assert expected > 1.1 * lost
    assert bridging.hopper_mass[0] == pytest.approx(expected,
                                                    rel=SOLVE_RTOL)


def _published(compactor):
    """Copy what a solve publishes.

    Parameters
    ----------
    compactor : RollerCompactor
        Solved compactor.

    Returns
    -------
    tuple
        The result and outlet objects, then copies of the hopper masses
        [kg], roll pressure [Pa], roll speed [rev/s], elapsed time [s] and
        profile of the hopper masses [kg].
    """
    return (compactor.result, compactor.Outlet,
            compactor.hopper_mass.copy(), compactor.roll_pressure,
            compactor.roll_speed, compactor.elapsed_time,
            compactor.result.hopper_mass.copy())


def _assert_unchanged(compactor, before):
    """Check that a failed solve left the previous one in place.

    Parameters
    ----------
    compactor : RollerCompactor
        Compactor after the failed solve.
    before : tuple
        What ``_published`` returned before it.
    """
    after = _published(compactor)
    assert after[0] is before[0] and after[1] is before[1]
    np.testing.assert_array_equal(after[2], before[2])
    assert after[3:6] == before[3:6]
    np.testing.assert_array_equal(after[6], before[6])


def test_inlet_changed_to_an_invalid_feed_is_refused_at_the_next_solve(path):
    compactor = _compactor(path)
    compactor.Phases = SolidPhase(path, mass=0.5,
                                  mass_frac=_powder_fractions(0.30))
    compactor.solve_unit(runtime=10.0)
    before = _published(compactor)

    # A negative feed would drain the charge through the inlet.
    compactor.Inlet.updatePhase(mass_flow=-1e-3)
    with pytest.raises(PharmaPyValueError, match='mass_flow'):
        compactor.solve_unit(runtime=10.0)
    _assert_unchanged(compactor, before)

    # One entry would feed the whole flow of every species.
    compactor.Inlet = _feed(path)
    compactor.Inlet.mass_frac = np.array([1.0])
    with pytest.raises(PharmaPyValueError, match='shape'):
        compactor.solve_unit(runtime=10.0)
    _assert_unchanged(compactor, before)

    # The assignment itself refuses the same stream.
    with pytest.raises(PharmaPyValueError, match='shape'):
        compactor.Inlet = compactor.Inlet

    compactor.Inlet = _feed(path)
    compactor.solve_unit(runtime=10.0)
    assert compactor.elapsed_time == 20.0


def test_outlet_that_cannot_be_built_leaves_the_previous_solve(path,
                                                               tmp_path):
    """The property database disappears between two solves.

    The outlet stream reads it again, after the integration has succeeded.
    """
    database = tmp_path / 'compounds.json'
    shutil.copyfile(path, database)
    compactor = _compactor(str(database))
    reference = _compactor(path)
    for unit in (compactor, reference):
        unit.solve_unit(runtime=1.0)
    before = _published(compactor)
    outputs = copy.deepcopy(compactor.outputs)

    database.unlink()
    with pytest.raises(FileNotFoundError):
        compactor.solve_unit(runtime=10.0)
    _assert_unchanged(compactor, before)
    for name, profile in outputs.items():
        np.testing.assert_array_equal(compactor.outputs[name], profile)

    # A retry continues from 1 s, not from the failed solve.
    shutil.copyfile(path, database)
    for unit in (compactor, reference):
        unit.solve_unit(runtime=10.0)
    assert compactor.elapsed_time == 11.0
    np.testing.assert_array_equal(compactor.hopper_mass,
                                  reference.hopper_mass)


def test_solver_failure_leaves_the_previous_solve(path):
    """Rolls that start 1e12 s into a run.

    Consecutive times are 1.2e-4 s apart there, more than the first step
    that the tolerance asks for, so the solver gives up.
    """
    compactor = _compactor(roll_speed_setpoint=0.0)
    compactor.Phases = SolidPhase(
        path, mass=0.1, mass_frac=_powder_fractions(FEED_API_FRACTION))
    compactor.Inlet = _feed(path, mass_flow=0.0)
    compactor.solve_unit(runtime=1e12)
    before = _published(compactor)

    compactor.roll_speed_setpoint = ROLL_SPEED
    with pytest.raises(RuntimeError,
                       match='roller compactor integration failed'):
        compactor.solve_unit(runtime=10.0)
    _assert_unchanged(compactor, before)


def test_empty_hopper_needs_a_feed_of_at_least_the_throughput(path):
    slow = _compactor()
    slow.Inlet = _feed(path, mass_flow=2.0 / SECONDS_PER_HOUR)
    with pytest.raises(PharmaPyValueError, match='hopper is empty'):
        slow.solve_unit(runtime=10.0)
    assert slow.elapsed_time == 0.0

    unfed = _compactor()
    unfed.Inlet = _feed(path, mass_flow=0.0)
    with pytest.raises(PharmaPySpecificationError,
                       match='nothing to compact'):
        unfed.solve_unit(runtime=10.0)

    # A charged hopper is drawn down without a feed.
    unfed.Phases = SolidPhase(path, mass=0.5,
                              mass_frac=_powder_fractions(0.25))
    unfed.solve_unit(runtime=60.0)
    drawn = _solid_volume_flow() * _true_density(0.25) * 60.0  # [kg]
    assert unfed.hopper_mass.sum() == pytest.approx(0.5 - drawn,
                                                    rel=SOLVE_RTOL)
    assert unfed.result.mass_frac[-1, 0] == pytest.approx(
        0.25, rel=SOLVE_RTOL)


@pytest.mark.parametrize('api_fraction', [1.0, 0.5, FEED_API_FRACTION])
def test_rolls_that_draw_exactly_the_feed_pass_it_through(path,
                                                          api_fraction):
    """An empty hopper stays empty and is not reported as run empty.

    The feed arrives at the throughput that the law gives for it, so the
    hopper holds only the rounding of the mass fed less the ribbon drawn,
    of either sign and different in each species. That counts as empty: the
    ribbon takes the composition of the feed, not the ratio of those
    roundings.
    """
    fractions = _powder_fractions(api_fraction)  # [-]
    feed = SolidStream(path, mass_frac=fractions)
    density = feed.getDensity(mass_frac=np.array(fractions))  # [kg/m**3]
    assert density == pytest.approx(_true_density(api_fraction),
                                    rel=ALGEBRAIC_RTOL)
    throughput = _law().mass_throughput(ROLL_PRESSURE, ROLL_GAP, ROLL_SPEED,
                                        density)  # [kg/s]
    compactor = _compactor()
    compactor.Inlet = _feed(path, mass_flow=throughput,
                            api_fraction=api_fraction)
    # Enough reports to meet roundings of both signs.
    times = np.linspace(0.0, 400.0, 41)  # [s]

    compactor.solve_unit(time_grid=times)

    result = compactor.result
    fed_mass = throughput * times[-1]  # [kg]
    np.testing.assert_allclose(result.hopper_mass, 0.0, rtol=0.0,
                               atol=ALGEBRAIC_RTOL * fed_mass)
    np.testing.assert_allclose(result.mass_flow, throughput,
                               rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(result.mass_frac, np.tile(fractions, (41, 1)),
                               rtol=ALGEBRAIC_RTOL, atol=0.0)
    assert compactor.Outlet.mass_flow == pytest.approx(
        throughput, rel=ALGEBRAIC_RTOL)
    assert throughput > 0

    # The rounding left in the hopper is not powder: without a feed there
    # is nothing to compact.
    compactor.Inlet = _feed(path, mass_flow=0.0, api_fraction=api_fraction)
    with pytest.raises(PharmaPySpecificationError,
                       match='nothing to compact'):
        compactor.solve_unit(runtime=10.0)
    assert compactor.elapsed_time == times[-1]


def test_charge_within_the_absolute_tolerance_counts_as_empty(path):
    """A picogram of A in the hopper, fed B at the throughput of B.

    The solve cannot tell such a content from zero, so it does not set the
    composition of the ribbon: the rolls draw the feed, at the throughput
    of the feed. Taken as the hopper content, the denser A would raise the
    throughput above the feed.
    """
    trace_mass = 1.0e-12  # [kg], a hundredth of the absolute tolerance
    throughput = _solid_volume_flow() * SOLID_DENSITY_B  # [kg/s]
    compactor = _compactor()
    compactor.Phases = SolidPhase(path, mass=trace_mass,
                                  mass_frac=_powder_fractions(1.0))
    compactor.Inlet = _feed(path, mass_flow=throughput, api_fraction=0.0)
    times = np.linspace(0.0, 100.0, 11)  # [s]

    compactor.solve_unit(time_grid=times)

    result = compactor.result
    np.testing.assert_allclose(result.mass_frac,
                               np.tile(_powder_fractions(0.0), (11, 1)),
                               rtol=ALGEBRAIC_RTOL, atol=0.0)
    np.testing.assert_allclose(result.mass_flow, throughput,
                               rtol=ALGEBRAIC_RTOL)
    # The trace stays where it is.
    np.testing.assert_allclose(result.hopper_mass[:, 0], trace_mass,
                               rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(
        result.hopper_mass[:, 1], 0.0, rtol=0.0,
        atol=ALGEBRAIC_RTOL * throughput * times[-1])


def test_roll_pressure_beyond_the_compaction_range_is_refused(path):
    compactor = _compactor(path)
    compactor.solve_unit(runtime=5.0)
    held = compactor.hopper_mass.copy()  # [kg]
    law = _law()
    # Roll pressure at which the solid fraction at the gap reaches one:
    # the peak pressure is proportional to the roll pressure.
    limit = (ROLL_PRESSURE * 1.0e6
             * PRECONSOLIDATION_SOLID_FRACTION ** -COMPRESSIBILITY
             / law.peak_pressure(ROLL_PRESSURE, ROLL_GAP))  # [Pa]
    assert 100.0 * PASCAL_PER_BAR < limit < 200.0 * PASCAL_PER_BAR

    compactor.roll_pressure_setpoint = 1.01 * limit
    with pytest.raises(PharmaPyValueError, match='above 1') as error:
        compactor.solve_unit(runtime=20.0)
    # The setpoint is refused before the rolls are moved towards it.
    assert f'roll pressure of {1.01 * limit:g} Pa' in str(error.value)
    assert compactor.elapsed_time == 5.0
    np.testing.assert_array_equal(compactor.hopper_mass, held)

    compactor.roll_pressure_setpoint = 0.99 * limit
    compactor.solve_unit(runtime=60.0)
    assert compactor.result.solid_fraction[-1] == pytest.approx(
        0.99 ** (1 / COMPRESSIBILITY) / RELAXATION_FACTOR, rel=SOLVE_RTOL)


def test_solve_needs_an_inlet_and_valid_time_arguments(path):
    unfed = _compactor()
    with pytest.raises(PharmaPySpecificationError, match='Inlet'):
        unfed.solve_unit(runtime=10.0)

    compactor = _compactor(path)
    with pytest.raises(PharmaPyValueError, match='exactly one'):
        compactor.solve_unit()
    with pytest.raises(PharmaPyValueError, match='exactly one'):
        compactor.solve_unit(runtime=5.0, time_grid=[0.0, 5.0])
    with pytest.raises(PharmaPyValueError, match='runtime'):
        compactor.solve_unit(runtime=-1.0)
    with pytest.raises(PharmaPyValueError, match='rtol'):
        compactor.solve_unit(runtime=5.0, rtol=0.0)
    with pytest.raises(PharmaPyValueError, match='atol'):
        compactor.solve_unit(runtime=5.0, atol=-1e-10)
    compactor.solve_unit(runtime=5.0)
    with pytest.raises(PharmaPyValueError, match='roller compactor'):
        compactor.solve_unit(time_grid=[0.0, 10.0])
    assert compactor.elapsed_time == 5.0


@pytest.mark.parametrize('changes, error, name', [
    (dict(compaction='johanson'), PharmaPyTypeError, 'compaction'),
    (dict(roll_gap=0.0), PharmaPyValueError, 'roll_gap'),
    (dict(roll_gap=np.nan), PharmaPyValueError, 'roll_gap'),
    (dict(roll_pressure_setpoint=-1.0), PharmaPyValueError,
     'roll_pressure_setpoint'),
    (dict(roll_speed_setpoint=np.inf), PharmaPyValueError,
     'roll_speed_setpoint'),
    (dict(pressure_time_constant=0.0), PharmaPyValueError,
     'pressure_time_constant'),
    (dict(speed_time_constant=-3.0), PharmaPyValueError,
     'speed_time_constant'),
])
def test_invalid_parameters_are_refused(changes, error, name):
    with pytest.raises(error, match=name):
        _compactor(**changes)


def test_setpoints_and_gap_are_checked_when_reassigned(path):
    compactor = _compactor(path)

    with pytest.raises(PharmaPyValueError, match='roll_gap'):
        compactor.roll_gap = -1.4e-3
    with pytest.raises(PharmaPyValueError, match='roll_pressure_setpoint'):
        compactor.roll_pressure_setpoint = -30.0e5
    with pytest.raises(PharmaPyValueError, match='roll_speed_setpoint'):
        compactor.roll_speed_setpoint = 'fast'

    assert compactor.roll_gap == ROLL_GAP
    assert compactor.roll_pressure_setpoint == ROLL_PRESSURE
    assert compactor.roll_speed_setpoint == ROLL_SPEED
    # Zero is a valid setpoint for both.
    compactor.roll_pressure_setpoint = 0.0
    compactor.roll_speed_setpoint = 0.0
    assert compactor.roll_pressure == ROLL_PRESSURE


def test_inlet_must_be_one_solid_stream(path):
    compactor = _compactor()
    powder = SolidPhase(path, mass=1.0, mass_frac=_powder_fractions(0.1))
    liquid = LiquidStream(path, mass_flow=1e-3,
                          mass_frac=[0.0, 0.0, 0.0, 0.0, 1.0])
    sizes = np.linspace(10.0, 200.0, 20)  # [um]
    sized = SolidStream(
        path, mass_frac=_powder_fractions(1.0),
        distrib=np.exp(-(sizes - 100.0) ** 2 / 800.0),  # [#/um/s]
        x_distrib=sizes, kv=0.5)
    # A stream with sample times and no profiles to read at them.
    sampled = _feed(path)
    sampled.time_upstream = np.array([0.0, 10.0])  # [s]

    with pytest.raises(PharmaPyTypeError, match='SolidPhase'):
        compactor.Inlet = powder
    with pytest.raises(PharmaPyTypeError, match='LiquidStream'):
        compactor.Inlet = liquid
    with pytest.raises(PharmaPyTypeError, match='list'):
        compactor.Inlet = [_feed(path)]
    with pytest.raises(PharmaPyNonImplementedError,
                       match='size distribution'):
        compactor.Inlet = sized
    with pytest.raises(PharmaPyValueError, match='y_inlet'):
        compactor.Inlet = sampled
    negative = _feed(path)
    negative.mass_flow = -1e-3
    with pytest.raises(PharmaPyValueError, match='mass_flow'):
        compactor.Inlet = negative
    assert compactor.Inlet is None
    assert compactor.hopper_mass is None


def test_inlet_and_charge_must_agree(path, data_path):
    # A database with the four species A, B, C and solv.
    other_path = str(data_path['integration'] / 'pfr_test_pure_comp.json')
    other_feed = SolidStream(other_path, mass_flow=FEED_FLOW,
                             mass_frac=[0.1, 0.9, 0.0, 0.0])
    other_charge = SolidPhase(other_path, mass=0.5,
                              mass_frac=[0.1, 0.9, 0.0, 0.0])
    warm_feed = _feed(path, temp=310.0)
    pressurized_feed = _feed(path, pres=2.0e5)
    charge = SolidPhase(path, mass=0.5, mass_frac=_powder_fractions(0.3))

    fed_first = _compactor(path)
    feed = fed_first.Inlet
    with pytest.raises(PharmaPyValueError, match='keep the species'):
        fed_first.Phases = other_charge
    with pytest.raises(PharmaPyValueError, match='keep the species'):
        fed_first.Inlet = other_feed
    assert fed_first.Phases is None and fed_first.Inlet is feed
    np.testing.assert_array_equal(fed_first.hopper_mass, 0.0)

    charged_first = _compactor()
    charged_first.Phases = charge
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

    warm = _compactor()
    warm.Inlet = warm_feed
    with pytest.raises(PharmaPyNonImplementedError, match='energy balance'):
        warm.Phases = charge
    assert warm.Phases is None
    np.testing.assert_array_equal(warm.hopper_mass, 0.0)


def test_charge_must_be_one_solid_phase_before_the_first_solve(path):
    compactor = _compactor(path)
    charge = SolidPhase(path, mass=0.5, mass_frac=_powder_fractions(0.3))
    sizes = np.linspace(10.0, 200.0, 20)  # [um]
    sized = SolidPhase(
        path, mass_frac=_powder_fractions(1.0),
        distrib=np.exp(-(sizes - 100.0) ** 2 / 800.0),  # [#/um]
        x_distrib=sizes, kv=0.5)

    with pytest.raises(PharmaPyTypeError, match='SolidStream'):
        compactor.Phases = _feed(path)
    with pytest.raises(PharmaPyTypeError, match='SolidPhase, SolidPhase'):
        compactor.Phases = [charge, charge]
    with pytest.raises(PharmaPyTypeError, match='empty list'):
        compactor.Phases = []
    with pytest.raises(PharmaPyNonImplementedError,
                       match='size distribution'):
        compactor.Phases = sized
    massless = SolidPhase(path, mass=0.0, mass_frac=_powder_fractions(0.3))
    with pytest.raises(PharmaPyValueError, match='mass of the hopper'):
        compactor.Phases = massless
    assert compactor.Phases is None

    # A one-entry list is accepted, and the phase object is not changed.
    compactor.Phases = [charge]
    assert compactor.Phases == [charge]
    compactor.solve_unit(runtime=5.0)
    assert charge.mass == 0.5
    with pytest.raises(PharmaPySpecificationError, match='has been solved'):
        compactor.Phases = charge


def test_feed_can_change_between_solves(path):
    compactor = _compactor(path)
    compactor.solve_unit(runtime=100.0)
    held = compactor.hopper_mass.sum()  # [kg]
    ribbon_flow = (_solid_volume_flow()
                   * _true_density(FEED_API_FRACTION))  # [kg/s]

    # A feed of the same blend at half the throughput draws the hopper
    # down.
    compactor.Inlet = _feed(path, mass_flow=0.5 * ribbon_flow)
    compactor.solve_unit(runtime=40.0)

    assert compactor.hopper_mass.sum() == pytest.approx(
        held - 0.5 * ribbon_flow * 40.0, rel=SOLVE_RTOL)
    assert compactor.elapsed_time == 140.0
