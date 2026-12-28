"""Discharge of ``PharmaPy.Feeders.LossInWeightFeeder``.

At a constant feed factor the feeder has a closed-form solution, written
out in ``_constant_case``, which checks every published profile. The
excipient feeder of Shahab et al. (2026) checks the varying feed factor
against the screw speed of that paper's Fig. 4 and against two balances
that hold for any feed factor law. The powder is a two-species charge on
the shipped five-species database (tests/Flowsheet/data); only its
composition, temperature and solid density enter. Runs on SciPy, without
Assimulo, in well under a second per test.
"""

import json
import re

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.optimize import brentq

from PharmaPy.Errors import (PharmaPySpecificationError, PharmaPyTypeError,
                             PharmaPyValueError)
from PharmaPy.Feeders import FeedFactor, LossInWeightFeeder
from PharmaPy.Phases import LiquidPhase, SolidPhase
from PharmaPy.Streams import SolidStream
from PharmaPy.ThermoModule import MissingPropertyError

pytestmark = pytest.mark.unit

STANDARD_GRAVITY = 9.80665  # [m/s**2], a defined value
SECONDS_PER_HOUR = 3600.0  # [s/h], exact
SECONDS_PER_MINUTE = 60.0  # [s/min], exact

# The solver runs at a relative tolerance of 1e-8 per step; against the
# closed form its error over a 2000 s solve was measured at 2e-8.
SOLVER_RTOL = 1e-6  # [-]
# A few double roundings in products and sums.
ALGEBRAIC_RTOL = 1e-12  # [-]

# Powder charge: unequal fractions of the first two species, so a swapped
# or dropped composition is caught, at conditions away from the defaults.
CHARGE_FRACTIONS = [0.1, 0.9, 0.0, 0.0, 0.0]  # [-], mass fractions
CHARGE_MASS = 5.0  # [kg]
CHARGE_TEMP = 310.0  # [K]
CHARGE_PRES = 9.0e4  # [Pa]
# A coarse size distribution: two bins of unequal weight.
BIN_SIZES = [40.0, 80.0]  # [um]
BIN_WEIGHTS = [0.1, 0.9]  # [-]

# Constant-feed-factor case: a law with zero decay delivers its minimum at
# every hopper mass. Unequal gains, so swapping them is caught.
CONSTANT_FEED_FACTOR = 4.4e-4  # [kg/rev]
SETPOINT = 2.0e-3  # [kg/s]
PROPORTIONAL_GAIN = 150.0  # [rev/kg]
INTEGRAL_GAIN = 250.0  # [rev/(kg s)]

# Excipient feeder of Shahab et al. (2026): Table A.5 in SI, with the two
# densities in the order of the authors' implementation, and the gains of
# that implementation's controller (3.0 rpm per kg/h and 5.0 rpm per kg/h
# per second) converted to SI.
SCREW_PITCH_VOLUME = 1.5e-6  # [m**3/rev]
DENSITY_UNSTRESSED = 330.0  # [kg/m**3]
DENSITY_SATURATED = 400.0  # [kg/m**3]
DENSITY_CONSTANT = 200.0  # [Pa]
HOPPER_AREA = 0.07  # [m**2]
PAPER_SETPOINT = 9.0 / SECONDS_PER_HOUR  # [kg/s], 9 kg/h
PAPER_PROPORTIONAL_GAIN = 180.0  # [rev/kg]
PAPER_INTEGRAL_GAIN = 300.0  # [rev/(kg s)]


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


def _charge(path, mass=CHARGE_MASS, **kwargs):
    """Build the powder charged to the hopper.

    Parameters
    ----------
    path : str
        Property database.
    mass : float, optional
        Powder mass [kg].
    **kwargs
        Further ``SolidPhase`` arguments, in their units.

    Returns
    -------
    SolidPhase
        Powder with the module's composition [-], temperature [K] and
        pressure [Pa].
    """
    return SolidPhase(path, temp=CHARGE_TEMP, pres=CHARGE_PRES, mass=mass,
                      mass_frac=CHARGE_FRACTIONS, **kwargs)


def _constant_feeder(path, mass=CHARGE_MASS,
                     proportional_gain=PROPORTIONAL_GAIN):
    """Build a charged feeder whose feed factor does not vary.

    Parameters
    ----------
    path : str
        Property database.
    mass : float, optional
        Powder mass charged to the hopper [kg].
    proportional_gain : float, optional
        Proportional gain of the controller [rev/kg].

    Returns
    -------
    LossInWeightFeeder
        Feeder with the module's setpoint [kg/s] and integral gain
        [rev/(kg s)].
    """
    law = FeedFactor(saturated=CONSTANT_FEED_FACTOR,
                     minimum=CONSTANT_FEED_FACTOR, decay=0.0)
    feeder = LossInWeightFeeder(law, SETPOINT, proportional_gain,
                                INTEGRAL_GAIN)
    feeder.Phases = _charge(path, mass=mass)

    return feeder


def _constant_case(time, setpoint=SETPOINT,
                   proportional_gain=PROPORTIONAL_GAIN, integral_start=0.0,
                   mass_start=CHARGE_MASS):
    """Solve the feeder by hand at a constant feed factor.

    Parameters
    ----------
    time : float or numpy.ndarray
        Time since the start of the segment [s].
    setpoint : float, optional
        Mass-flow setpoint [kg/s].
    proportional_gain : float, optional
        Proportional gain [rev/kg].
    integral_start : float, optional
        Integral term at the start of the segment [rev/s].
    mass_start : float, optional
        Hopper mass at the start of the segment [kg].

    Returns
    -------
    dict
        ``mass`` [kg], ``integral_term`` [rev/s], ``screw_speed`` [rev/s]
        and ``mass_flow`` [kg/s] with the shape of ``time``, and the
        ``time_constant`` [s].

    Notes
    -----
    The control law ``u = Kp (F_set - ff u) + I`` gives the screw speed
    ``u = (Kp F_set + I) / (1 + Kp ff)``, so the flow ``F = ff u`` has
    ``dF/dt = ff / (1 + Kp ff) dI/dt = (F_set - F) / tau`` with
    ``tau = (1 + Kp ff) / (Ki ff)``: a first-order approach from ``F(0)``
    to ``F_set``. The discharged mass is its integral, and the integral
    term is ``Ki`` times the integral of ``F_set - F``.
    """
    loop = 1.0 + proportional_gain * CONSTANT_FEED_FACTOR  # [-]
    time_constant = loop / (INTEGRAL_GAIN * CONSTANT_FEED_FACTOR)  # [s]
    flow_start = CONSTANT_FEED_FACTOR * (
        proportional_gain * setpoint + integral_start) / loop  # [kg/s]

    decay = np.exp(-np.asarray(time) / time_constant)  # [-]
    mass_flow = setpoint - (setpoint - flow_start) * decay  # [kg/s]
    # Integral of (F_set - F) since the start of the segment.
    shortfall = (setpoint - flow_start) * time_constant * (1 - decay)  # [kg]

    return {'mass': mass_start - setpoint * np.asarray(time) + shortfall,
            'integral_term': integral_start + INTEGRAL_GAIN * shortfall,
            'screw_speed': mass_flow / CONSTANT_FEED_FACTOR,
            'mass_flow': mass_flow, 'time_constant': time_constant}


def _paper_feeder(path, **charge):
    """Build the charged excipient feeder of Shahab et al. (2026).

    Parameters
    ----------
    path : str
        Property database.
    **charge
        Arguments of ``_charge``, in their units.

    Returns
    -------
    LossInWeightFeeder
        Feeder with the vertical-stress feed factor of Table A.5.
    """
    law = FeedFactor.from_vertical_stress(
        screw_pitch_volume=SCREW_PITCH_VOLUME,
        density_unstressed=DENSITY_UNSTRESSED,
        density_saturated=DENSITY_SATURATED,
        density_constant=DENSITY_CONSTANT, hopper_area=HOPPER_AREA)
    feeder = LossInWeightFeeder(law, PAPER_SETPOINT, PAPER_PROPORTIONAL_GAIN,
                                PAPER_INTEGRAL_GAIN)
    feeder.Phases = _charge(path, **charge)

    return feeder


def _paper_feed_factor(mass):
    """Evaluate the paper's feed factor from the stress equations.

    Parameters
    ----------
    mass : float
        Hopper mass [kg].

    Returns
    -------
    float
        Feed factor [kg/rev]: the effective density of Tian et al. (2019),
        Eqs. 3 and 4 without the impeller term, times the screw pitch
        volume.
    """
    stress = mass * STANDARD_GRAVITY / HOPPER_AREA  # [Pa]
    density = DENSITY_SATURATED + np.exp(-stress / DENSITY_CONSTANT) * (
        DENSITY_UNSTRESSED - DENSITY_SATURATED)  # [kg/m**3]

    return density * SCREW_PITCH_VOLUME


def test_constant_feed_factor_follows_first_order_response(path):
    feeder = _constant_feeder(path)
    # Uneven times [s]: the start, within and beyond the 9.7 s time constant.
    time_grid = np.array([0.0, 3.0, 9.5, 20.0, 60.0])

    time, states = feeder.solve_unit(time_grid=time_grid)

    expected = _constant_case(time_grid)
    assert expected['time_constant'] == pytest.approx(9.690909, rel=1e-6)
    np.testing.assert_array_equal(time, time_grid)
    assert states.shape == (5, 3)
    # Nothing is refilled without refill settings.
    np.testing.assert_array_equal(states[:, 2], np.zeros(5))
    np.testing.assert_array_equal(feeder.result.refilled_mass, np.zeros(5))
    np.testing.assert_allclose(states[:, 0], expected['mass'],
                               rtol=SOLVER_RTOL)
    np.testing.assert_allclose(states[:, 1], expected['integral_term'],
                               rtol=SOLVER_RTOL, atol=1e-12)
    for name in ('mass', 'screw_speed', 'mass_flow'):
        np.testing.assert_allclose(getattr(feeder.result, name),
                                   expected[name], rtol=SOLVER_RTOL)
    np.testing.assert_allclose(feeder.result.feed_factor,
                               CONSTANT_FEED_FACTOR, rtol=ALGEBRAIC_RTOL)
    np.testing.assert_array_equal(feeder.outputs['mass_flow'],
                                  feeder.result.mass_flow)


def test_pure_integral_control_starts_from_rest(path):
    feeder = _constant_feeder(path, proportional_gain=0.0)
    time_grid = np.array([0.0, 4.0, 9.0, 30.0])  # [s]

    feeder.solve_unit(time_grid=time_grid)

    expected = _constant_case(time_grid, proportional_gain=0.0)
    # tau = 1 / (Ki ff) without proportional action.
    assert expected['time_constant'] == pytest.approx(
        1.0 / (INTEGRAL_GAIN * CONSTANT_FEED_FACTOR), rel=ALGEBRAIC_RTOL)
    assert feeder.result.mass_flow[0] == 0.0
    np.testing.assert_allclose(feeder.result.mass_flow[1:],
                               expected['mass_flow'][1:], rtol=SOLVER_RTOL)


def test_paper_excipient_discharge_reaches_refill_point(path):
    """Fig. 4 of Shahab et al. (2026): 5 kg discharged at 9 kg/h for 1000 s.

    The hopper reaches the 2.5 kg refill point, less the start-up
    shortfall, and the screw has sped up to about 258 rpm.
    """
    feeder = _paper_feeder(path)

    feeder.solve_unit(runtime=1000.0)

    result = feeder.result
    final_mass = result.mass[-1]  # [kg]
    # 2.5 kg at the setpoint, less under 20 g not delivered during start-up.
    assert 2.5 < final_mass < 2.52
    assert result.feed_factor[-1] == pytest.approx(
        _paper_feed_factor(final_mass), rel=ALGEBRAIC_RTOL)
    # The feed factor falls by 2.5 % over the run, 3e-5 of its value per
    # 6 s time constant, so the flow stays within 0.1 % of the setpoint.
    assert result.mass_flow[-1] == pytest.approx(PAPER_SETPOINT, rel=1e-3)
    screw_rpm = result.screw_speed[-1] * SECONDS_PER_MINUTE  # [rev/min]
    # Read from the figure to about 1 rpm.
    assert screw_rpm == pytest.approx(258.0, abs=1.0)
    # The screw speeds up as the hopper empties.
    assert np.all(np.diff(result.screw_speed) > 0)


def test_balances_hold_for_a_varying_feed_factor(path):
    """Hopper mass and integral term both follow from the delivered flow.

    The discharged mass is the time integral of the mass flow, and the
    integral term is ``Ki`` times the integral of ``F_set - F``, whatever
    the feed factor law.
    """
    feeder = _paper_feeder(path)
    runtime = 60.0  # [s], ten time constants
    step = 0.05  # [s]
    time_grid = np.linspace(0.0, runtime, round(runtime / step) + 1)

    feeder.solve_unit(time_grid=time_grid)

    result = feeder.result
    discharged = CHARGE_MASS - result.mass[-1]  # [kg]
    # Trapezoid error <= step**2 / 12 * integral |F''| ~ step**2 / 12 *
    # (F_set - F(0)) / tau = 8e-8 kg, 6e-7 of the 0.14 kg discharged.
    assert trapezoid(result.mass_flow, time_grid) == pytest.approx(
        discharged, rel=1e-5)
    assert result.integral_term[-1] == pytest.approx(
        PAPER_INTEGRAL_GAIN * (PAPER_SETPOINT * runtime - discharged),
        rel=SOLVER_RTOL)


def test_two_solves_continue_as_one(path):
    split = _paper_feeder(path)
    whole = _paper_feeder(path)

    split.solve_unit(runtime=25.0)
    first_end = split.result.mass[-1]  # [kg]
    time, _ = split.solve_unit(runtime=35.0)
    whole.solve_unit(runtime=60.0)

    assert time[0] == 25.0
    assert time[-1] == 60.0
    assert split.elapsed_time == 60.0
    assert split.result.mass[0] == first_end
    for name in ('mass', 'integral_term', 'screw_speed', 'mass_flow'):
        assert getattr(split.result, name)[-1] == pytest.approx(
            getattr(whole.result, name)[-1], rel=SOLVER_RTOL)
    assert split.Solid_1.mass == split.result.mass[-1]


def test_setpoint_change_between_solves(path):
    feeder = _constant_feeder(path)
    first_runtime = 12.0  # [s]
    new_setpoint = 0.8e-3  # [kg/s], a step down
    time_grid = first_runtime + np.array([0.0, 2.0, 11.0, 40.0])  # [s]

    feeder.solve_unit(runtime=first_runtime)
    feeder.mass_flow_setpoint = new_setpoint
    feeder.solve_unit(time_grid=time_grid)

    before = _constant_case(first_runtime)
    expected = _constant_case(
        time_grid - first_runtime, setpoint=new_setpoint,
        integral_start=before['integral_term'], mass_start=before['mass'])
    for name in ('mass', 'integral_term', 'mass_flow'):
        np.testing.assert_allclose(getattr(feeder.result, name),
                                   expected[name], rtol=SOLVER_RTOL)
    # The proportional term steps the flow down at the change.
    assert feeder.result.mass_flow[0] < before['mass_flow']


def test_stopped_feeder_takes_no_powder_back(path):
    """The screw never turns backwards, in the balance or the report.

    After a cut to zero from steady flow the commanded speed decays to zero,
    where the solver may step to either side of it.
    """
    feeder = _constant_feeder(path)
    feeder.solve_unit(runtime=60.0)
    feeder.mass_flow_setpoint = 0.0
    feeder.solve_unit(runtime=100.0)
    feeder.solve_unit(runtime=300.0)

    assert np.all(feeder.result.screw_speed >= 0)
    assert np.all(feeder.result.mass_flow >= 0)
    assert feeder.Outlet.mass_flow >= 0

    # Kp * F_set + I = -0.7 rev/s: the hopper keeps its mass, and the
    # integral term recovers at Ki * F_set.
    feeder.mass_flow_setpoint = SETPOINT
    rates = feeder.unit_model(0.0, np.array([CHARGE_MASS, -1.0, 0.0]))
    np.testing.assert_allclose(rates, [0.0, INTEGRAL_GAIN * SETPOINT, 0.0],
                               rtol=ALGEBRAIC_RTOL, atol=0.0)


def test_empty_hopper_is_refused_and_leaves_feeder_unchanged(path):
    small_charge = 0.05  # [kg], lasts about half a minute
    empty_time = brentq(
        lambda time: _constant_case(time, mass_start=small_charge)['mass'],
        1.0, 100.0)  # [s]
    feeder = _constant_feeder(path, mass=small_charge)

    with pytest.raises(PharmaPyValueError,
                       match=r'The hopper runs empty at ([0-9.]+) s'
                       ) as error:
        feeder.solve_unit(runtime=1.02 * empty_time)

    reported = float(re.search(r'empty at ([0-9.]+) s',
                               str(error.value)).group(1))  # [s]
    # The message prints six significant digits.
    assert reported == pytest.approx(empty_time, rel=1e-5)
    assert feeder.elapsed_time == 0.0
    assert feeder.integral_term == 0.0
    assert feeder.Solid_1.mass == small_charge
    assert not hasattr(feeder, 'result')
    assert not hasattr(feeder, 'Outlet')

    # Just short of empty, the same run is solved.
    feeder.solve_unit(runtime=0.98 * empty_time)
    remaining = _constant_case(0.98 * empty_time,
                               mass_start=small_charge)['mass']  # [kg]
    assert 0.0 < remaining < 0.05 * small_charge
    # The solver error scales with the charge, not with what remains.
    assert feeder.Solid_1.mass == pytest.approx(
        remaining, abs=SOLVER_RTOL * small_charge)


def test_outlet_is_a_solid_stream_of_the_charge(path):
    feeder = _constant_feeder(path)

    feeder.solve_unit(runtime=30.0)

    outlet = feeder.Outlet
    assert isinstance(outlet, SolidStream)
    assert outlet.mass_flow == feeder.result.mass_flow[-1]
    np.testing.assert_allclose(outlet.mass_frac[:2], [0.1, 0.9],
                               rtol=ALGEBRAIC_RTOL)
    assert outlet.temp == CHARGE_TEMP
    assert outlet.pres == CHARGE_PRES
    assert not hasattr(outlet, 'distrib')
    assert feeder.Solid_1.mass == pytest.approx(
        _constant_case(30.0)['mass'], rel=SOLVER_RTOL)
    assert feeder.Phases[0] is feeder.Solid_1


def test_outlet_carries_the_profiles_of_the_solve(path):
    """Check both time bases against the analytical startup curve."""
    feeder = _constant_feeder(path)
    time_grid = np.array([0.0, 3.0, 10.0, 25.0])  # [s]

    feeder.solve_unit(time_grid=time_grid)

    outlet = feeder.Outlet
    np.testing.assert_array_equal(feeder.result.time, time_grid)
    np.testing.assert_allclose(feeder.result.mass_flow,
                               _constant_case(time_grid)['mass_flow'],
                               rtol=SOLVER_RTOL)
    samples = outlet.time_upstream  # [s], solver steps
    assert samples.size > time_grid.size
    assert samples[0] == time_grid[0] and samples[-1] == time_grid[-1]
    assert np.all(np.diff(samples) > 0)
    mass_flow = outlet.y_inlet['mass_flow']  # [kg/s]
    np.testing.assert_allclose(
        mass_flow, _constant_case(samples)['mass_flow'], rtol=SOLVER_RTOL)
    # The flow rises during start-up, so the rows cannot be mixed up.
    assert np.all(np.diff(mass_flow) > 0)
    assert mass_flow[-1] == outlet.mass_flow
    mass_frac = outlet.y_inlet['mass_frac']  # [-]
    assert mass_frac.shape == (samples.size, 5)
    # A stream replaces a zero fraction by the machine epsilon.
    np.testing.assert_allclose(
        mass_frac, np.tile(CHARGE_FRACTIONS, (samples.size, 1)),
        rtol=0.0, atol=1e-15)
    assert outlet.y_upstream is outlet.y_inlet
    # The profiles are copies: the result cannot be changed through them.
    mass_flow[0] = -1.0
    outlet.time_upstream[0] = -1.0
    assert feeder.result.mass_flow[0] > 0
    assert feeder.result.time[0] == 0.0

    # The outlet of the next solve carries the profiles of that solve.
    feeder.solve_unit(runtime=5.0)
    assert feeder.Outlet.time_upstream[0] == 25.0
    assert feeder.Outlet.time_upstream[-1] == 30.0
    assert feeder.Outlet.y_inlet['mass_flow'].shape \
        == feeder.Outlet.time_upstream.shape


def test_size_distribution_follows_hopper_and_outlet(path):
    """A size distribution stays consistent with the mass it describes.

    The charge's number density scales with the mass left in the hopper,
    and the outlet carries it as a number rate whose mass flow is the
    delivered one, over two solves.
    """
    sizes = np.linspace(10.0, 300.0, 30)  # [um]
    # Skewed weights [-], so a reversed size axis is caught.
    weights = sizes * np.exp(-sizes / 60.0)
    feeder = _paper_feeder(path, distrib=weights, x_distrib=sizes)
    charge_density = feeder.Solid_1.distrib.copy()  # [#/um]

    for runtime in (20.0, 40.0):  # [s]
        feeder.solve_unit(runtime=runtime)

        powder = feeder.Solid_1
        outlet = feeder.Outlet
        final_mass = feeder.result.mass[-1]  # [kg]
        final_flow = feeder.result.mass_flow[-1]  # [kg/s]
        assert powder.mass == final_mass
        np.testing.assert_allclose(
            powder.distrib, charge_density * final_mass / CHARGE_MASS,
            rtol=ALGEBRAIC_RTOL)
        # Mass of the distribution: density times kv times third moment.
        assert (powder.getDensity() * powder.kv * powder.moments[3]
                == pytest.approx(final_mass, rel=ALGEBRAIC_RTOL))
        assert outlet.mass_flow == pytest.approx(final_flow,
                                                 rel=ALGEBRAIC_RTOL)
        np.testing.assert_allclose(
            outlet.distrib, charge_density * final_flow / CHARGE_MASS,
            rtol=ALGEBRAIC_RTOL)
        np.testing.assert_array_equal(outlet.x_distrib, sizes)


def _bin_population(path, mass=CHARGE_MASS):
    """Build a charge of two size bins of unequal weight.

    Parameters
    ----------
    path : str
        Property database.
    mass : float, optional
        Powder mass [kg].

    Returns
    -------
    SolidPhase
        Powder whose distribution [#/um] and moments [m**n] agree with its
        mass.
    """
    return _charge(path, mass=mass, distrib=BIN_WEIGHTS,
                   x_distrib=BIN_SIZES)


def test_moments_follow_hopper_and_outlet(path):
    """A charge known by its moments alone scales like a distribution."""
    moments = _bin_population(path).moments  # [m**n]
    feeder = _constant_feeder(path)
    feeder.Phases = _charge(path, moments=moments)

    for runtime in (10.0, 25.0):  # [s]
        feeder.solve_unit(runtime=runtime)

        powder, outlet = feeder.Solid_1, feeder.Outlet
        final_mass = feeder.result.mass[-1]  # [kg]
        final_flow = feeder.result.mass_flow[-1]  # [kg/s]
        assert powder.mass == final_mass
        np.testing.assert_allclose(powder.moments,
                                   moments * final_mass / CHARGE_MASS,
                                   rtol=ALGEBRAIC_RTOL)
        assert outlet.mass_flow == final_flow
        np.testing.assert_allclose(outlet.moments,
                                   moments * final_flow / CHARGE_MASS,
                                   rtol=ALGEBRAIC_RTOL)
        # Mass flow of the moment rates: density times kv times the third.
        assert (outlet.getDensity() * outlet.kv * outlet.moments[3]
                == pytest.approx(final_flow, rel=ALGEBRAIC_RTOL))
        assert outlet.distrib is None


def _moments_with_bin_weights(path):
    """Return a charge [kg] that keeps bin weights [-] unconverted."""
    return _charge(path, moments=_bin_population(path).moments,
                   distrib=BIN_WEIGHTS, x_distrib=BIN_SIZES)


def _distribution_without_grid(path):
    """Return a charge [kg] whose distribution [#/um] has no sizes."""
    powder = _bin_population(path)
    return _charge(path, moments=powder.moments, distrib=powder.distrib)


def _mass_of_another_population(path):
    """Return a charge [kg] with the moments [m**n] of half its mass."""
    return _charge(
        path, moments=_bin_population(path, 0.5 * CHARGE_MASS).moments)


def _mass_changed_after_the_distribution(path):
    """Return a charge [kg] with the distribution [#/um] of half of it."""
    powder = _bin_population(path, 0.5 * CHARGE_MASS)
    powder.updatePhase(mass=CHARGE_MASS)
    return powder


def _moments_up_to_the_second(path):
    """Return a charge [kg] without the moment that gives its volume."""
    return _charge(path, moments=_bin_population(path).moments[:3])


@pytest.mark.parametrize('build, message', [
    (_moments_with_bin_weights,
     "'moments' and 'distrib' of the hopper charge describe different"),
    (_distribution_without_grid, "needs a size grid 'x_distrib'"),
    (_mass_of_another_population,
     r'describe 2\.5 kg of powder, but its mass is 5 kg'),
    (_mass_changed_after_the_distribution,
     r'describe 2\.5 kg of powder, but its mass is 5 kg'),
    (_moments_up_to_the_second, 'at least order three'),
])
def test_population_that_does_not_fit_the_mass_is_refused(path, build,
                                                          message):
    feeder = _constant_feeder(path)
    feeder.solve_unit(runtime=12.0)
    charged, snapshot = feeder.Solid_1, feeder.__original_phase__
    outlet, mass = feeder.Outlet, charged.mass  # [kg]

    with pytest.raises(PharmaPyValueError, match=message):
        feeder.Phases = build(path)

    assert feeder.Phases == [charged]
    assert feeder.Solid_1 is charged
    assert feeder.__original_phase__ is snapshot
    assert feeder.Outlet is outlet
    assert charged.mass == mass


def test_moments_and_number_density_of_one_population_are_accepted(path):
    powder = _bin_population(path)
    feeder = _constant_feeder(path)
    feeder.Phases = _charge(path, moments=powder.moments,
                            distrib=powder.distrib, x_distrib=BIN_SIZES)

    feeder.solve_unit(runtime=10.0)

    assert feeder.Outlet.mass_flow == pytest.approx(
        feeder.result.mass_flow[-1], rel=ALGEBRAIC_RTOL)


def test_charge_without_a_solid_density_leaves_the_feeder_unchanged(
        path, tmp_path):
    with open(path, encoding='utf-8') as database:
        properties = json.load(database)
    del properties['B']['rho_solid']
    incomplete = tmp_path / 'no_solid_density.json'
    incomplete.write_text(json.dumps(properties), encoding='utf-8')
    feeder = _constant_feeder(path)
    charged, snapshot = feeder.Solid_1, feeder.__original_phase__

    with pytest.raises(MissingPropertyError, match='rho_solid'):
        feeder.Phases = _charge(str(incomplete))

    assert feeder.Phases == [charged]
    assert feeder.Solid_1 is charged
    assert feeder.__original_phase__ is snapshot


def test_solver_failure_leaves_the_feeder_unchanged(path):
    """A step below the spacing of floating-point times fails in BDF.

    Doubles near 1e12 s are 1.2e-4 s apart. The feeder at rest reaches that
    time in a few steps, and the start-up of the flow then needs shorter
    ones. The time has no physical meaning.
    """
    distant_time = 1e12  # [s]
    feeder = _constant_feeder(path)
    feeder.mass_flow_setpoint = 0.0
    feeder.solve_unit(runtime=distant_time)
    feeder.mass_flow_setpoint = SETPOINT
    powder, result = feeder.Solid_1, feeder.result
    outputs, outlet = feeder.outputs, feeder.Outlet

    with pytest.raises(RuntimeError,
                       match='The feeder integration failed: '):
        feeder.solve_unit(runtime=2.0)

    assert feeder.elapsed_time == distant_time
    assert feeder.integral_term == 0.0
    assert feeder.Solid_1 is powder
    assert powder.mass == CHARGE_MASS
    assert feeder.result is result
    assert feeder.outputs is outputs
    assert result.time[-1] == distant_time
    assert result.mass_flow[-1] == 0.0
    assert feeder.Outlet is outlet
    assert outlet.mass_flow == 0.0


def test_zero_runtime_reports_current_state(path):
    feeder = _constant_feeder(path)
    feeder.solve_unit(runtime=12.0)
    # Hopper mass [kg], integral term [rev/s] and refilled mass [kg].
    state = (feeder.Solid_1.mass, feeder.integral_term, 0.0)

    time, states = feeder.solve_unit(runtime=0.0)

    np.testing.assert_array_equal(time, [12.0])
    np.testing.assert_array_equal(states, [state])
    assert feeder.elapsed_time == 12.0
    assert feeder.Outlet.mass_flow == pytest.approx(
        _constant_case(12.0)['mass_flow'], rel=SOLVER_RTOL)


@pytest.mark.parametrize('name, value, bound', [
    ('mass_flow_setpoint', -1e-3, 'at least 0'),
    ('mass_flow_setpoint', float('nan'), 'at least 0'),
    ('proportional_gain', -150.0, 'at least 0'),
    ('proportional_gain', 'fast', 'at least 0'),
    ('integral_gain', 0.0, 'greater than 0'),
    ('integral_gain', float('inf'), 'greater than 0'),
])
def test_invalid_controller_settings_are_rejected(name, value, bound):
    settings = dict(mass_flow_setpoint=SETPOINT,
                    proportional_gain=PROPORTIONAL_GAIN,
                    integral_gain=INTEGRAL_GAIN)
    settings[name] = value
    law = FeedFactor(saturated=6.0e-4, minimum=4.4e-4, decay=0.8)

    with pytest.raises(PharmaPyValueError,
                       match=f"'{name}' must be a finite number {bound}"):
        LossInWeightFeeder(law, **settings)


def test_feed_factor_must_be_a_feed_factor_law():
    with pytest.raises(PharmaPyTypeError,
                       match="'feed_factor' must be a FeedFactor; got float"):
        LossInWeightFeeder(CONSTANT_FEED_FACTOR, SETPOINT, PROPORTIONAL_GAIN,
                           INTEGRAL_GAIN)


def test_negative_setpoint_is_rejected_between_solves(path):
    feeder = _constant_feeder(path)

    with pytest.raises(PharmaPyValueError, match="'mass_flow_setpoint'"):
        feeder.mass_flow_setpoint = -SETPOINT

    assert feeder.mass_flow_setpoint == SETPOINT


def test_charge_must_be_one_solid_phase(path):
    feeder = _constant_feeder(path)
    charged = feeder.Solid_1
    liquid = LiquidPhase(path, CHARGE_TEMP, mass=CHARGE_MASS,
                         mass_frac=CHARGE_FRACTIONS)
    stream = SolidStream(path, mass_flow=SETPOINT,
                         mass_frac=CHARGE_FRACTIONS)
    message = 'LossInWeightFeeder.Phases takes one SolidPhase, the powder ' \
        'charged to the hopper; got {}.'

    for rejected, received in [
            (liquid, 'LiquidPhase'), (stream, 'SolidStream'),
            ([_charge(path), _charge(path)], 'SolidPhase, SolidPhase'),
            ([], 'an empty list'), ('powder', 'str')]:
        with pytest.raises(PharmaPyTypeError,
                           match=re.escape(message.format(received))):
            feeder.Phases = rejected

    assert feeder.Phases == [charged]


def test_charge_needs_a_positive_mass(path):
    feeder = _constant_feeder(path)

    with pytest.raises(PharmaPyValueError,
                       match="'mass of the hopper charge' must be a finite "
                             'number greater than 0'):
        feeder.Phases = _charge(path, mass=0.0)


def test_solve_needs_a_charge():
    law = FeedFactor(saturated=6.0e-4, minimum=4.4e-4, decay=0.8)
    feeder = LossInWeightFeeder(law, SETPOINT, PROPORTIONAL_GAIN,
                                INTEGRAL_GAIN)

    with pytest.raises(PharmaPySpecificationError,
                       match='LossInWeightFeeder has no powder'):
        feeder.solve_unit(runtime=10.0)


@pytest.mark.parametrize('arguments, message', [
    ({}, "Give exactly one of 'runtime' and 'time_grid'"),
    ({'runtime': 10.0, 'time_grid': [12.0, 20.0]},
     "Give exactly one of 'runtime' and 'time_grid'"),
    ({'runtime': -1.0}, "'runtime' must be a finite number at least 0"),
    ({'runtime': float('inf')}, "'runtime' must be a finite number"),
    ({'time_grid': [12.0, 30.0, 20.0]}, "'time_grid' must be"),
    ({'time_grid': [12.0, 20.0, 20.0]}, "'time_grid' must be"),
    ({'time_grid': [11.0, 20.0]}, r"elapsed time of the feeder \(12 s\)"),
    ({'time_grid': [[12.0, 20.0]]}, "'time_grid' must be"),
    ({'time_grid': []}, "'time_grid' must be"),
    ({'time_grid': [12.0, float('nan')]}, "'time_grid' must be"),
    ({'time_grid': ['later']}, "'time_grid' must be"),
    ({'runtime': 10.0, 'rtol': 0.0}, "'rtol' must be a finite number"),
    ({'runtime': 10.0, 'atol': -1e-10}, "'atol' must be a finite number"),
])
def test_invalid_solve_arguments_are_rejected(path, arguments, message):
    feeder = _constant_feeder(path)
    feeder.solve_unit(runtime=12.0)
    mass = feeder.Solid_1.mass  # [kg]

    with pytest.raises(PharmaPyValueError, match=message):
        feeder.solve_unit(**arguments)

    assert feeder.elapsed_time == 12.0
    assert feeder.Solid_1.mass == mass
