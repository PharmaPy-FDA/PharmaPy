"""``RollerCompactor`` on feeds that change in time.

An inlet that carries profiles feeds at species flows that are linear
between its samples. The expected values are closed forms: the mass fed is
a sum of trapezoids, rolls that start from rest draw a flow that follows
their first-order lag, and a hopper fed the solid volume that the rolls
draw relaxes exponentially to a composition that changes linearly in time.
The profiles are written by hand, or come from solved feeders and a solved
blender, built by ``test_blender_feeds.py``. The compactor is the one of
``test_roller_compactor_unit.py``. Runs on SciPy, without Assimulo; the
module takes about 4 s, most of it in the blender.
"""

import json
import re
import warnings

import numpy as np
import pytest
from scipy.integrate import trapezoid

from PharmaPy.Blenders import _species_flow_profile
from PharmaPy.Errors import PharmaPySpecificationError, PharmaPyValueError
from PharmaPy.Phases import SolidPhase
from PharmaPy.Streams import SolidStream
from PharmaPy.ThermoModule import MissingPropertyError

from test_blender_feeds import (API_CHARGE, API_FLOW, EXCIPIENT_CHARGE,
                                EXCIPIENT_FLOW, FEEDER_RUNTIME,
                                REFILL_FLOW, REFILL_START_MASS,
                                REFILL_STOP_MASS, _blender, _feeder)
from test_roller_compactor_unit import (ALGEBRAIC_RTOL, ROLL_SPEED,
                                        SOLID_DENSITY_A, SOLID_DENSITY_B,
                                        SPEED_TIME_CONSTANT, _compactor,
                                        _powder_fractions,
                                        _solid_volume_flow, _true_density)

pytestmark = pytest.mark.unit

BLEND_FLOW = API_FLOW + EXCIPIENT_FLOW  # [kg/s], 10 kg/h

# Hand-written profile: the flow rises from zero in 20 s, bumps by 50 % for
# 20 s and ends 20 % low. The API fraction changes with it. The intervals
# and the two species are unequal, so that a swap of either shows. A stream
# without flow has no composition: the fraction at 0 s is arbitrary.
FEED_TIMES = np.array([0.0, 20.0, 100.0, 105.0, 115.0, 120.0, 300.0])  # [s]
FEED_FLOW = BLEND_FLOW * np.array(
    [0.0, 1.0, 1.0, 1.5, 1.5, 1.0, 0.8])  # [kg/s]
FEED_API_FRACTION = np.array(
    [0.50, 0.10, 0.10, 0.20, 0.15, 0.10, 0.10])  # [-]

# The compactor solves at a relative tolerance of 1e-10, which applies to
# the ribbon drawn since the start of the solve. The worst miss against the
# closed forms below was between 3e-8 and 1e-7 (15 Dec 2026), also in the
# composition bump, where the hopper holds a twentieth of the ribbon drawn.
SOLVE_RTOL = 1e-6  # [-]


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


def _species_flow(mass_flow, api_fraction):
    """Write the species flows of a blend of A in B on the database.

    Parameters
    ----------
    mass_flow : array-like
        Mass flow at the samples [kg/s], shape (num_samples,).
    api_fraction : array-like
        Mass fraction of A at the samples [-], shape (num_samples,).

    Returns
    -------
    numpy.ndarray
        Mass flow of A, B, C, D and the solvent [kg/s], shape
        (num_samples, 5).
    """
    mass_flow = np.asarray(mass_flow, dtype=float)  # [kg/s]
    api_fraction = np.asarray(api_fraction, dtype=float)  # [-]
    species_flow = np.zeros((mass_flow.size, 5))  # [kg/s]
    species_flow[:, 0] = mass_flow * api_fraction
    species_flow[:, 1] = mass_flow * (1.0 - api_fraction)

    return species_flow


def _sampled_stream(path, times, mass_flow, api_fraction):
    """Build an inlet of species A and B that carries profiles.

    Parameters
    ----------
    path : str
        Property database.
    times : array-like
        Sample times [s], shape (num_samples,).
    mass_flow : array-like
        Mass flow at the samples [kg/s], shape (num_samples,).
    api_fraction : array-like
        Mass fraction of A at the samples [-], shape (num_samples,); the
        rest is B.

    Returns
    -------
    SolidStream
        Stream with the final sample as its own flow and composition and
        with ``time_upstream`` and ``y_inlet`` as a solved unit attaches
        them.
    """
    api_fraction = np.asarray(api_fraction, dtype=float)  # [-]
    mass_frac = np.zeros((api_fraction.size, 5))  # [-]
    mass_frac[:, 0] = api_fraction
    mass_frac[:, 1] = 1.0 - api_fraction
    stream = SolidStream(path, mass_flow=float(np.asarray(mass_flow)[-1]),
                         mass_frac=list(mass_frac[-1]))
    stream.time_upstream = np.asarray(times, dtype=float)  # [s]
    stream.y_inlet = {'mass_flow': np.asarray(mass_flow, dtype=float),
                      'mass_frac': mass_frac}  # [kg/s], [-]

    return stream


def _fed_mass(sample_times, species_flow, start, end):
    """Integrate species flows that are linear between their samples.

    Parameters
    ----------
    sample_times : numpy.ndarray
        Sample times [s], shape (num_samples,).
    species_flow : numpy.ndarray
        Species flows at the samples [kg/s], shape
        (num_samples, num_species).
    start, end : float
        Limits of the integral [s]. After the last sample the flows stay
        at that sample.

    Returns
    -------
    numpy.ndarray
        Mass of each species fed between the limits [kg], shape
        (num_species,): trapezoids over the limits and the samples between
        them, which are exact for flows that are linear in between.
    """
    inside = sample_times[(sample_times > start) & (sample_times < end)]
    grid = np.concatenate([[start], inside, [end]])  # [s]
    flows = np.column_stack([np.interp(grid, sample_times, column)
                             for column in species_flow.T])  # [kg/s]

    return trapezoid(flows, grid, axis=0)


def _relaxed_volume(times, sample_times, volume_flow, rate, start_volume):
    """Solve ``dv/dt = q(t) - rate * v`` for a flow linear between samples.

    Parameters
    ----------
    times : numpy.ndarray
        Times at which the volume is wanted [s], increasing, from the first
        sample on.
    sample_times : numpy.ndarray
        Sample times of the flow [s], shape (num_samples,).
    volume_flow : numpy.ndarray
        Flow ``q`` at the samples [m**3/s], shape (num_samples,).
    rate : float
        First-order rate [1/s].
    start_volume : float
        Volume at the first sample [m**3].

    Returns
    -------
    numpy.ndarray
        Volume ``v`` at ``times`` [m**3]. With ``q = a + b * s`` over an
        interval that starts at volume ``w``, and ``E = exp(-rate * s)``::

            v(s) = w * E + a / rate * (1 - E)
                   + b / rate * (s - (1 - E) / rate)
    """
    stops = np.union1d(sample_times, times)  # [s]
    flows = np.interp(stops, sample_times, volume_flow)  # [m**3/s]
    volumes = [start_volume]  # [m**3]
    for index in range(stops.size - 1):
        span = stops[index + 1] - stops[index]  # [s]
        slope = (flows[index + 1] - flows[index]) / span  # [m**3/s**2]
        decay = np.exp(-rate * span)  # [-]
        volumes.append(
            volumes[-1] * decay + flows[index] / rate * (1.0 - decay)
            + slope / rate * (span - (1.0 - decay) / rate))

    return np.asarray(volumes)[np.searchsorted(stops, times)]


def test_stopped_rolls_collect_the_sampled_feed(path):
    species_flow = _species_flow(FEED_FLOW, FEED_API_FRACTION)  # [kg/s]
    compactor = _compactor(roll_speed_setpoint=0.0)
    compactor.Inlet = _sampled_stream(path, FEED_TIMES, FEED_FLOW,
                                      FEED_API_FRACTION)
    # On and between the samples, and after the last one.
    times = np.array([0.0, 10.0, 20.0, 102.5, 110.0, 117.0, 300.0,
                      450.0])  # [s]

    time, states = compactor.solve_unit(time_grid=times)

    np.testing.assert_array_equal(time, times)
    expected = np.array([_fed_mass(FEED_TIMES, species_flow, 0.0, end)
                         for end in times])  # [kg]
    # By hand at 20 s: both species flows rise linearly from zero, to 10 %
    # and 90 % of the blend flow.
    np.testing.assert_allclose(
        expected[2], 0.5 * 20.0 * BLEND_FLOW * np.array(
            [0.1, 0.9, 0.0, 0.0, 0.0]), rtol=ALGEBRAIC_RTOL)
    # After the last sample the feed stays at 80 % of the blend flow.
    np.testing.assert_allclose(
        expected[7] - expected[6], 150.0 * 0.8 * BLEND_FLOW * np.array(
            [0.1, 0.9, 0.0, 0.0, 0.0]), rtol=ALGEBRAIC_RTOL, atol=0.0)

    result = compactor.result
    np.testing.assert_allclose(result.hopper_mass, expected,
                               rtol=ALGEBRAIC_RTOL, atol=0.0)
    np.testing.assert_array_equal(states[:, :5], result.hopper_mass)
    np.testing.assert_array_equal(result.mass_flow, 0.0)
    np.testing.assert_allclose(
        result.mass_frac[1:], expected[1:] / expected[1:].sum(
            axis=1, keepdims=True), rtol=ALGEBRAIC_RTOL, atol=0.0)
    # At 0 s the hopper is empty and nothing is fed yet: the ribbon is
    # given the composition of the powder fed during the solve.
    np.testing.assert_allclose(result.mass_frac[0],
                               expected[-1] / expected[-1].sum(),
                               rtol=ALGEBRAIC_RTOL, atol=0.0)


def test_rolls_start_on_a_hopper_filled_by_a_sampled_feed(path):
    """The start-up of a compactor behind a unit that starts empty.

    The feed is one species, so the ribbon flow depends on the rolls
    alone: it follows the roll speed through its lag to ``M``, and the
    ribbon drawn by then is ``M * (s - tau * (1 - exp(-s / tau)))``.
    """
    species_flow = _species_flow(FEED_FLOW, np.ones(7))  # [kg/s]
    ribbon_flow = _solid_volume_flow() * SOLID_DENSITY_A  # [kg/s]

    running = _compactor()
    running.Inlet = _sampled_stream(path, FEED_TIMES, FEED_FLOW, np.ones(7))
    # The feed is still zero at 0 s, so running rolls would empty a hopper
    # that is empty already.
    with pytest.raises(PharmaPyValueError, match='hopper is empty') as error:
        running.solve_unit(runtime=150.0)
    assert 'more than the feed of 0 kg/s at 0 s' in str(error.value)
    assert running.elapsed_time == 0.0

    compactor = _compactor(roll_speed_setpoint=0.0)
    compactor.Inlet = _sampled_stream(path, FEED_TIMES, FEED_FLOW,
                                      np.ones(7))
    compactor.solve_unit(runtime=150.0)
    filled = _fed_mass(FEED_TIMES, species_flow, 0.0, 150.0)  # [kg]
    np.testing.assert_allclose(compactor.hopper_mass, filled,
                               rtol=ALGEBRAIC_RTOL, atol=0.0)

    compactor.roll_speed_setpoint = ROLL_SPEED
    times = np.array([150.0, 152.0, 160.0, 200.0, 300.0, 450.0])  # [s]
    compactor.solve_unit(time_grid=times)

    since = times - 150.0  # [s]
    started = 1.0 - np.exp(-since / SPEED_TIME_CONSTANT)  # [-]
    drawn = ribbon_flow * (since - SPEED_TIME_CONSTANT * started)  # [kg]
    fed = np.array([_fed_mass(FEED_TIMES, species_flow, 0.0, end)[0]
                    for end in times])  # [kg]
    result = compactor.result
    np.testing.assert_allclose(result.hopper_mass[:, 0], fed - drawn,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(result.mass_flow, ribbon_flow * started,
                               rtol=SOLVE_RTOL, atol=0.0)
    np.testing.assert_array_equal(result.hopper_mass[:, 1:], 0.0)
    # The rolls draw less than is fed, so the hopper keeps filling.
    assert 0.0 < ribbon_flow < 0.8 * BLEND_FLOW
    assert result.hopper_mass[-1, 0] > result.hopper_mass[0, 0]


def test_composition_bump_between_two_reports_reaches_the_ribbon(path):
    """A 20 s bump of the API after 1000 s of steady operation.

    The rolls draw a fixed volume of solid per unit time and are fed that
    same volume, so the hopper keeps its solid volume ``V`` and the volume
    of API in it follows ``dv/dt = Q * phi(t) - Q / V * v``, with ``phi``
    the volume fraction of API in the feed. The solver is free to take
    steps far longer than the bump; the powder it brings stays in the
    hopper and shows in the ribbon afterwards.
    """
    solid_flow = _solid_volume_flow()  # [m**3/s]
    sample_times = np.array(
        [0.0, 1000.0, 1005.0, 1015.0, 1020.0, 1500.0])  # [s]
    api_volume_fraction = np.array(
        [0.10, 0.10, 0.40, 0.40, 0.10, 0.10])  # [-]
    api_flow = SOLID_DENSITY_A * api_volume_fraction * solid_flow  # [kg/s]
    excipient_flow = (SOLID_DENSITY_B * (1.0 - api_volume_fraction)
                      * solid_flow)  # [kg/s]
    mass_flow = api_flow + excipient_flow  # [kg/s]

    # A charge of 1e-4 m**3 of solid at the composition of the steady feed:
    # the hopper turns over in about 75 s.
    solid_volume = 1.0e-4  # [m**3]
    charge_api = SOLID_DENSITY_A * 0.10 * solid_volume  # [kg]
    charge_excipient = SOLID_DENSITY_B * 0.90 * solid_volume  # [kg]
    charge_mass = charge_api + charge_excipient  # [kg]
    compactor = _compactor()
    compactor.Phases = SolidPhase(
        path, mass=charge_mass,
        mass_frac=_powder_fractions(charge_api / charge_mass))
    compactor.Inlet = _sampled_stream(path, sample_times, mass_flow,
                                      api_flow / mass_flow)
    times = np.array([0.0, 500.0, 1002.0, 1005.0, 1010.0, 1017.5, 1030.0,
                      1200.0, 1500.0])  # [s]

    compactor.solve_unit(time_grid=times)

    api_volume = _relaxed_volume(
        times, sample_times, api_volume_fraction * solid_flow,
        solid_flow / solid_volume, 0.10 * solid_volume)  # [m**3]
    api_mass = SOLID_DENSITY_A * api_volume  # [kg]
    excipient_mass = SOLID_DENSITY_B * (solid_volume - api_volume)  # [kg]
    result = compactor.result
    np.testing.assert_allclose(result.hopper_mass[:, 0], api_mass,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(result.hopper_mass[:, 1], excipient_mass,
                               rtol=SOLVE_RTOL)
    api_fraction = api_mass / (api_mass + excipient_mass)  # [-]
    np.testing.assert_allclose(result.mass_frac[:, 0], api_fraction,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(
        result.mass_flow, solid_flow * _true_density(api_fraction),
        rtol=SOLVE_RTOL)

    # Nothing moves before the bump. It brings 4.5 s of the solid flow as
    # extra API, 60 % of the API in the hopper, most of which is still
    # there 10 s after its end and little of it 480 s after.
    np.testing.assert_allclose(api_volume[:2], 0.10 * solid_volume,
                               rtol=ALGEBRAIC_RTOL)
    extra = 0.30 * 15.0 * solid_flow  # [m**3]
    assert 0.55 < extra / (0.10 * solid_volume) < 0.65
    gained = result.hopper_mass[:, 0] / charge_api - 1.0  # [-]
    assert 0.45 < gained[6] < 0.60
    assert 0.0 < gained[8] < 0.01


@pytest.mark.parametrize('api_change', [
    # An excess and the same deficit: the mass fed is that of a steady feed.
    pytest.param([0.0, 0.1, 0.0, -0.1, 0.0], id='excess-then-deficit'),
    # The mean of the excess in the hopper cancels over the 20 s as well.
    pytest.param([0.0, 0.05, -0.1, 0.05, 0.0], id='excess-around-deficit'),
])
def test_composition_change_without_net_excess_reaches_the_ribbon(
        path, api_change):
    """The feed gains and loses the same API within 20 s of a long run.

    The solid volume balance is that of the composition bump above. The
    feed is back where it was at 1020 s and has brought no extra API, but
    the rolls have drawn a ribbon of another composition in between. A
    solver step across the 20 s shows none of it at its end.
    """
    solid_flow = _solid_volume_flow()  # [m**3/s]
    sample_times = np.array(
        [0.0, 1000.0, 1005.0, 1010.0, 1015.0, 1020.0, 1500.0])  # [s]
    api_volume_fraction = 0.10 + np.array([0.0] + api_change + [0.0])  # [-]
    api_flow = SOLID_DENSITY_A * api_volume_fraction * solid_flow  # [kg/s]
    excipient_flow = (SOLID_DENSITY_B * (1.0 - api_volume_fraction)
                      * solid_flow)  # [kg/s]
    mass_flow = api_flow + excipient_flow  # [kg/s]
    solid_volume = 1.0e-4  # [m**3]
    charge_api = SOLID_DENSITY_A * 0.10 * solid_volume  # [kg]
    charge_mass = charge_api + SOLID_DENSITY_B * 0.90 * solid_volume  # [kg]
    compactor = _compactor()
    compactor.Phases = SolidPhase(
        path, mass=charge_mass,
        mass_frac=_powder_fractions(charge_api / charge_mass))
    compactor.Inlet = _sampled_stream(path, sample_times, mass_flow,
                                      api_flow / mass_flow)

    compactor.solve_unit(time_grid=sample_times)

    api_volume = _relaxed_volume(
        sample_times, sample_times, api_volume_fraction * solid_flow,
        solid_flow / solid_volume, 0.10 * solid_volume)  # [m**3]
    api_mass = SOLID_DENSITY_A * api_volume  # [kg]
    excipient_mass = SOLID_DENSITY_B * (solid_volume - api_volume)  # [kg]
    result = compactor.result
    np.testing.assert_allclose(result.hopper_mass[:, 0], api_mass,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(result.hopper_mass[:, 1], excipient_mass,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(result.mass_frac[:, 0],
                               api_mass / (api_mass + excipient_mass),
                               rtol=SOLVE_RTOL)
    # What the change leaves in the hopper is far above the tolerance.
    assert abs(api_mass[5] / charge_api - 1.0) > 100 * SOLVE_RTOL


@pytest.mark.parametrize('time_grid', [
    [0.0, 1500.0], [0.0, 1037.5, 1500.0]])
def test_hopper_that_is_empty_only_between_two_samples_is_refused(
        path, time_grid):
    """The pause of the next test, short of powder for 4 s only.

    The feed is one species, 1 % above the ribbon draw until 1000 s, so
    the hopper gains 10 s of draw by then and loses 2.475 s on the ramp
    down and 30 s in the pause: a charge of 22.975 s leaves 0.5 s of draw
    at 1035 s, and as much at 1040 s. The feed returns at 0.4 of the draw
    per second, so in between the content over the draw is
    ``0.5 - s + 0.2 * s**2``: zero at ``s = 2.5 - sqrt(3.75)`` s and
    -0.75 s at 1037.5 s. The hopper gains mass at both ends of the run.
    """
    ribbon_flow = _solid_volume_flow() * SOLID_DENSITY_A  # [kg/s]
    sample_times = np.array(
        [0.0, 1000.0, 1005.0, 1035.0, 1040.0, 1500.0])  # [s]
    mass_flow = ribbon_flow * np.array(
        [1.01, 1.01, 0.0, 0.0, 2.0, 2.0])  # [kg/s]
    compactor = _compactor()
    compactor.Phases = SolidPhase(path, mass=22.975 * ribbon_flow,
                                  mass_frac=_powder_fractions(1.0))
    compactor.Inlet = _sampled_stream(path, sample_times, mass_flow,
                                      np.ones(6))
    held = compactor.hopper_mass.copy()  # [kg]

    with pytest.raises(PharmaPyValueError, match='runs empty') as error:
        compactor.solve_unit(time_grid=time_grid)

    reported = float(re.search(r'runs empty at ([0-9.e+-]+) s',
                               str(error.value)).group(1))  # [s]
    # The message carries six significant figures.
    assert reported == pytest.approx(1035.0 + 2.5 - np.sqrt(3.75), abs=0.006)
    assert compactor.elapsed_time == 0.0
    np.testing.assert_array_equal(compactor.hopper_mass, held)
    assert not hasattr(compactor, 'result')
    assert not hasattr(compactor, 'Outlet')


def test_species_drained_after_a_long_run_ends_at_zero(path):
    """Ten hours on 90 % A, then two hours on B alone.

    The solver holds the mass of A to its tolerance on the 52 kg of A that
    the rolls have drawn, not on the 45 g in the hopper, so A ends below
    zero by more than the absolute tolerance. That is still rounding.
    """
    switch = 36000.0  # [s]
    api_fraction = np.array([0.9, 0.9, 0.0, 0.0])  # [-]
    sample_times = switch + np.array([-switch, 0.0, 1.0, 7200.0])  # [s]
    mass_flow = _solid_volume_flow() * _true_density(api_fraction)  # [kg/s]
    compactor = _compactor()
    compactor.Phases = SolidPhase(path, mass=0.05,
                                  mass_frac=_powder_fractions(0.9))
    compactor.Inlet = _sampled_stream(path, sample_times, mass_flow,
                                      api_fraction)

    _, states = compactor.solve_unit(
        time_grid=np.linspace(switch, switch + 7200.0, 400))

    hopper = compactor.result.hopper_mass  # [kg]
    assert hopper[0, 0] == pytest.approx(0.045, rel=SOLVE_RTOL)
    # The hopper turns over in 31 s, so A is gone well before the end.
    assert np.all(hopper >= 0)
    np.testing.assert_allclose(hopper[200:, 0], 0.0, rtol=0.0, atol=1e-8)
    np.testing.assert_array_equal(states[:, :5], hopper)
    _species_flow_profile(compactor.Outlet, 5)


def test_feed_pause_that_empties_the_hopper_between_two_steps_is_refused(
        path):
    """The feed stops for 30 s in a long run and returns at twice the flow.

    The feed is one species, so the rolls draw a constant flow ``M`` and
    the solver has nothing to resolve: it would cross the pause in one
    step and find a hopper that is full again. With ``m`` the charge over
    ``M`` [s], the content over ``M`` falls to ``m - 2.5`` during the 5 s
    ramp down and then by 1 per second, so it is zero at
    ``1005 + m - 2.5`` s. Its lowest value is ``m - 33.75``, 2.5 s into
    the ramp up.
    """
    ribbon_flow = _solid_volume_flow() * SOLID_DENSITY_A  # [kg/s]
    sample_times = np.array(
        [0.0, 1000.0, 1005.0, 1035.0, 1040.0, 1500.0])  # [s]
    mass_flow = ribbon_flow * np.array(
        [1.0, 1.0, 0.0, 0.0, 2.0, 2.0])  # [kg/s]

    short = _compactor()
    short.Phases = SolidPhase(path, mass=12.5 * ribbon_flow,
                              mass_frac=_powder_fractions(1.0))
    short.Inlet = _sampled_stream(path, sample_times, mass_flow, np.ones(6))

    # A solve that ends before the pause is not judged by what follows it.
    short.solve_unit(runtime=900.0)
    held = short.hopper_mass.copy()  # [kg]
    assert held[0] == pytest.approx(12.5 * ribbon_flow, rel=SOLVE_RTOL)

    with pytest.raises(PharmaPyValueError, match='runs empty') as error:
        short.solve_unit(runtime=600.0)

    reported = float(re.search(r'runs empty at ([0-9.e+-]+) s',
                               str(error.value)).group(1))  # [s]
    # The message carries six significant figures.
    assert reported == pytest.approx(1015.0, rel=1e-5)
    assert short.elapsed_time == 900.0
    np.testing.assert_array_equal(short.hopper_mass, held)
    assert short.result.time[-1] == 900.0

    # A charge that bridges the pause passes: 40 - 32.5 + 460 at the end.
    bridging = _compactor()
    bridging.Phases = SolidPhase(path, mass=40.0 * ribbon_flow,
                                 mass_frac=_powder_fractions(1.0))
    bridging.Inlet = _sampled_stream(path, sample_times, mass_flow,
                                     np.ones(6))
    bridging.solve_unit(runtime=1500.0)
    assert bridging.hopper_mass[0] == pytest.approx(467.5 * ribbon_flow,
                                                    rel=SOLVE_RTOL)


def test_profile_is_read_on_the_time_axis_of_the_compactor(path):
    species_flow = _species_flow(FEED_FLOW, FEED_API_FRACTION)  # [kg/s]
    compactor = _compactor(roll_speed_setpoint=0.0)
    compactor.Inlet = _sampled_stream(path, FEED_TIMES, FEED_FLOW,
                                      FEED_API_FRACTION)

    # The second solve starts between two samples and counts what is fed
    # from there on.
    compactor.solve_unit(runtime=110.0)
    compactor.solve_unit(time_grid=[200.0, 450.0])

    assert compactor.elapsed_time == 450.0
    np.testing.assert_allclose(
        compactor.result.hopper_mass,
        [_fed_mass(FEED_TIMES, species_flow, 0.0, end)
         for end in (200.0, 450.0)], rtol=ALGEBRAIC_RTOL, atol=0.0)

    # Profiles that begin after the time of the compactor leave its feed
    # until then unknown.
    late = _compactor(roll_speed_setpoint=0.0)
    late.Inlet = _sampled_stream(path, FEED_TIMES + 50.0, FEED_FLOW,
                                 FEED_API_FRACTION)
    with pytest.raises(PharmaPySpecificationError,
                       match='start at 50 s, after the elapsed time'):
        late.solve_unit(runtime=100.0)
    assert late.elapsed_time == 0.0
    assert not hasattr(late, 'result')


def test_solve_between_two_samples_starts_from_the_feed_of_that_time(path):
    """An empty hopper meets a rising feed halfway between two samples.

    The feed is one species, so the rolls draw a constant flow ``M``. A
    constant feed at ``M`` keeps the hopper empty for 110 s. The profiles
    then rise from ``M / 2`` at 100 s to ``5 M / 2`` at 120 s and stay
    there: at 110 s the feed is ``3 M / 2``, enough for the rolls, although
    its last sample was not. The hopper gains ``M / 2`` per second at
    first and ``M / 10`` per second more each second.
    """
    ribbon_flow = _solid_volume_flow() * SOLID_DENSITY_A  # [kg/s]
    rounding = ALGEBRAIC_RTOL * 110.0 * ribbon_flow  # [kg]
    compactor = _compactor()
    compactor.Inlet = SolidStream(path, mass_flow=ribbon_flow,
                                  mass_frac=_powder_fractions(1.0))
    compactor.solve_unit(runtime=110.0)
    assert abs(compactor.hopper_mass[0]) <= rounding

    compactor.Inlet = _sampled_stream(
        path, [100.0, 120.0], ribbon_flow * np.array([0.5, 2.5]),
        np.ones(2))
    times = np.array([110.0, 115.0, 120.0, 130.0])  # [s]
    compactor.solve_unit(time_grid=times)

    result = compactor.result
    gained = ribbon_flow * np.array(
        [0.0, 0.5 * 5.0 + 0.05 * 25.0, 0.5 * 10.0 + 0.05 * 100.0,
         10.0 + 1.5 * 10.0])  # [kg]
    np.testing.assert_allclose(result.hopper_mass[:, 0], gained,
                               rtol=SOLVE_RTOL, atol=rounding)
    np.testing.assert_allclose(result.mass_flow, ribbon_flow,
                               rtol=ALGEBRAIC_RTOL)


def test_species_balance_closes_on_a_charge_of_another_powder(path):
    """A feed of A onto a hopper charged with B, under running rolls.

    Each species is either held at the start or fed, and the feed starts
    at zero. The ribbon carries both away: what the hopper has lost of
    each is the ribbon drawn of it.
    """
    charge_mass = 0.3  # [kg]
    species_flow = _species_flow(FEED_FLOW, np.ones(7))  # [kg/s]
    compactor = _compactor()
    compactor.Phases = SolidPhase(path, mass=charge_mass,
                                  mass_frac=_powder_fractions(0.0))
    compactor.Inlet = _sampled_stream(path, FEED_TIMES, FEED_FLOW,
                                      np.ones(7))
    times = np.linspace(0.0, 300.0, 1201)  # [s]

    compactor.solve_unit(time_grid=times)

    result = compactor.result
    fed = _fed_mass(FEED_TIMES, species_flow, 0.0, 300.0)  # [kg]
    drawn = trapezoid(result.mass_flow[:, np.newaxis] * result.mass_frac,
                      times, axis=0)  # [kg]
    # Trapezoids over 0.25 s on the ribbon flow miss 1e-8 of the mass.
    np.testing.assert_allclose(result.hopper_mass[-1, 0] + drawn[0], fed[0],
                               rtol=1e-6)
    np.testing.assert_allclose(result.hopper_mass[-1, 1] + drawn[1],
                               charge_mass, rtol=1e-6)
    # Most of the charge has left, and a good part of what was fed.
    assert drawn[1] > 0.5 * charge_mass
    assert drawn[0] > 0.1 * fed[0]


def test_empty_hopper_passes_on_the_feed_of_that_time(path):
    # The feed starts at the throughput of its composition then, 30 % A,
    # and doubles in 10 s while it falls to 10 % A.
    start_flow = _solid_volume_flow() * _true_density(0.30)  # [kg/s]
    compactor = _compactor()
    compactor.Inlet = _sampled_stream(
        path, [0.0, 10.0], [start_flow, 2.0 * start_flow], [0.30, 0.10])

    # Without a duration there is no powder fed during the solve to refer
    # to, and the feed at that time is all there is: nothing is divided by
    # a mass of zero.
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        compactor.solve_unit(runtime=0.0)

    result = compactor.result
    np.testing.assert_array_equal(result.hopper_mass, 0.0)
    np.testing.assert_allclose(result.mass_frac[0], _powder_fractions(0.30),
                               rtol=ALGEBRAIC_RTOL, atol=0.0)
    assert result.mass_flow[0] == pytest.approx(start_flow,
                                                rel=ALGEBRAIC_RTOL)

    # Over 10 s the powder fed holds one part of A in six; the ribbon at
    # 0 s is still the feed of that time.
    compactor.solve_unit(time_grid=[0.0, 5.0, 10.0])

    result = compactor.result
    np.testing.assert_allclose(result.mass_frac[0], _powder_fractions(0.30),
                               rtol=ALGEBRAIC_RTOL, atol=0.0)
    assert result.mass_flow[0] == pytest.approx(start_flow,
                                                rel=ALGEBRAIC_RTOL)
    # The hopper then fills with what the rolls do not draw.
    assert np.all(result.hopper_mass[1:, :2] > 0)
    assert 0.10 < result.mass_frac[-1, 0] < 0.30


def test_profile_without_flow_leaves_an_empty_hopper_nothing_to_compact(
        path):
    compactor = _compactor()
    compactor.Inlet = _sampled_stream(path, [0.0, 50.0], [0.0, 0.0],
                                      [0.1, 0.1])

    with pytest.raises(PharmaPySpecificationError,
                       match='nothing to compact'):
        compactor.solve_unit(runtime=20.0)
    assert compactor.elapsed_time == 0.0


@pytest.mark.parametrize('profiles', [
    None,
    {'mass_flow': np.array([1e-3, 1e-3])},
    # Four species instead of the five of the stream.
    {'mass_flow': np.array([1e-3, 1e-3]),
     'mass_frac': np.array([[0.1, 0.9, 0.0, 0.0], [0.1, 0.9, 0.0, 0.0]])},
    {'mass_flow': np.array([1e-3, -1e-3]),
     'mass_frac': np.array([[0.1, 0.9, 0.0, 0.0, 0.0]] * 2)},
])
def test_malformed_profiles_are_refused_when_assigned(path, profiles):
    stream = SolidStream(path, mass_flow=1e-3,
                         mass_frac=_powder_fractions(0.1))
    stream.time_upstream = np.array([0.0, 10.0])  # [s]
    if profiles is not None:
        stream.y_inlet = profiles
    compactor = _compactor()

    with pytest.raises(PharmaPyValueError, match='y_inlet'):
        compactor.Inlet = stream
    assert compactor.Inlet is None
    assert compactor.hopper_mass is None


def test_solved_feeders_and_blender_feed_the_compactor(path):
    api_feeder = _feeder(path, API_FLOW, API_CHARGE,
                         [1.0, 0.0, 0.0, 0.0, 0.0])
    excipient_feeder = _feeder(
        path, EXCIPIENT_FLOW, EXCIPIENT_CHARGE, [0.0, 1.0, 0.0, 0.0, 0.0],
        refill_start_mass=REFILL_START_MASS,
        refill_stop_mass=REFILL_STOP_MASS, refill_mass_flow=REFILL_FLOW)
    api_feeder.solve_unit(runtime=FEEDER_RUNTIME)
    excipient_feeder.solve_unit(runtime=FEEDER_RUNTIME)
    blender = _blender()
    blender.Inlets = [api_feeder.Outlet, excipient_feeder.Outlet]
    blender.solve_unit(runtime=FEEDER_RUNTIME)
    blend = blender.Outlet
    blend_frac = blend.y_inlet['mass_frac']  # [-]
    blend_flow = blend.y_inlet['mass_flow'][:, np.newaxis] * blend_frac
    # The blender reports every step of its solver: thousands of samples.
    assert blend.time_upstream.size > 2000
    fed = trapezoid(blend_flow, blend.time_upstream, axis=0)  # [kg]

    # Stopped rolls collect what the blender delivered: what the feeders
    # delivered less what the blender holds. The blender reaches that
    # balance within 7e-6.
    stopped = _compactor(roll_speed_setpoint=0.0)
    stopped.Inlet = blend
    stopped.solve_unit(runtime=FEEDER_RUNTIME)
    np.testing.assert_allclose(stopped.hopper_mass[:2], fed[:2],
                               rtol=ALGEBRAIC_RTOL, atol=0.0)
    delivered = np.array([
        feeder.__original_phase__.mass + feeder.refilled_mass
        - feeder.Solid_1.mass
        for feeder in (api_feeder, excipient_feeder)])  # [kg]
    np.testing.assert_allclose(
        stopped.hopper_mass[:2] + blender.result.holdup[-1, :2], delivered,
        rtol=1e-4)

    # Running rolls on a charged hopper, which holds 0.5 kg at the start
    # and about 0.74 kg at the end.
    charge = 0.5 * np.array(_powder_fractions(0.1))  # [kg]
    compactor = _compactor()
    compactor.Phases = SolidPhase(path, mass=0.5,
                                  mass_frac=_powder_fractions(0.1))
    compactor.Inlet = blend
    times = np.linspace(0.0, FEEDER_RUNTIME, 401)  # [s]
    compactor.solve_unit(time_grid=times)

    result = compactor.result
    api_fraction = result.mass_frac[:, 0]  # [-]
    np.testing.assert_allclose(
        result.mass_flow, _solid_volume_flow() * _true_density(api_fraction),
        rtol=ALGEBRAIC_RTOL)
    # Mass balance of each species. Trapezoids over 0.5 s on the ribbon
    # flow miss 1e-7 of the mass.
    drawn = trapezoid(result.mass_flow[:, np.newaxis] * result.mass_frac,
                      times, axis=0)  # [kg]
    np.testing.assert_allclose(result.hopper_mass[-1, :2] + drawn[:2],
                               charge[:2] + fed[:2], rtol=1e-5)
    assert 0.22 < drawn.sum() < 0.26

    # The hopper smooths the blend. The first powder out of the blender is
    # mostly API; in the ribbon it shows as 10.7 % at most, about 50 s into
    # the run, and washes out from there.
    flowing = blend.y_inlet['mass_flow'] > 0.01 * BLEND_FLOW
    assert blend_frac[flowing, 0].max() > 0.8
    assert 0.106 < api_fraction.max() < 0.108
    assert 40.0 < times[api_fraction.argmax()] < 60.0
    assert 0.100 < api_fraction[-1] < 0.104


def test_species_without_a_solid_density_stays_absent(path, tmp_path):
    """A solvent of the database that the powders do not hold.

    A phase stores an absent species at a sentinel fraction instead of
    zero. Read as it is, it would ask for a solid density of the solvent.
    """
    with open(path) as database:
        compounds = json.load(database)
    del compounds['solvent']['rho_solid']
    dry_path = str(tmp_path / 'compounds_without_solvent_density.json')
    with open(dry_path, 'w') as database:
        json.dump(compounds, database)

    constant = SolidStream(dry_path, mass_flow=BLEND_FLOW,
                           mass_frac=_powder_fractions(0.1))
    sentinel = constant.mass_frac[4]  # [-]
    assert 0.0 < sentinel < 1e-12
    # Profiles as a feeder attaches them: the fractions that its phase
    # stores, at every sample.
    sampled = SolidStream(dry_path, mass_flow=BLEND_FLOW,
                          mass_frac=_powder_fractions(0.1))
    sampled.time_upstream = np.array([0.0, 30.0, 60.0])  # [s]
    sampled.y_inlet = {
        'mass_flow': BLEND_FLOW * np.array([1.0, 1.2, 1.0]),
        'mass_frac': np.tile(sampled.mass_frac, (3, 1))}  # [kg/s], [-]

    for inlet in (constant, sampled):
        compactor = _compactor()
        compactor.Inlet = inlet
        compactor.solve_unit(runtime=60.0)
        np.testing.assert_array_equal(compactor.result.hopper_mass[:, 2:],
                                      0.0)
        assert compactor.result.mass_frac[-1, 0] == pytest.approx(
            0.1, rel=SOLVE_RTOL)
        assert compactor.Outlet.mass_flow > 0

    # The database does lack that density: a feed that holds the solvent
    # is stopped by the property package.
    wet = SolidStream(dry_path, mass_flow=BLEND_FLOW,
                      mass_frac=_powder_fractions(0.1))
    wet.time_upstream = np.array([0.0, 60.0])  # [s]
    wet.y_inlet = {
        'mass_flow': np.full(2, BLEND_FLOW),
        'mass_frac': np.array([[0.1, 0.899, 0.0, 0.0, 0.001]] * 2)}
    compactor = _compactor()
    compactor.Inlet = wet
    with pytest.raises(MissingPropertyError, match='rho_solid'):
        compactor.solve_unit(runtime=60.0)
