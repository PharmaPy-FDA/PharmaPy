"""``TabletPress`` on feeds that change in time.

An inlet that carries profiles feeds at species flows that are linear
between its samples, while the press draws at the constant rate of its
settings. The expected values are closed forms: the hopper content is the
charge plus the trapezoids of the feed less the tablets made, and a hopper
fed what the press draws relaxes exponentially to a composition that
changes linearly in time. The profiles are written by hand, or come from
solved feeders and a solved blender, built by ``test_blender_feeds.py``.
The press is the one of ``test_tablet_press_unit.py``. Runs on SciPy,
without Assimulo; the module takes about 4 s, most of it in the blender.
"""

import json
import re
import warnings

import numpy as np
import pytest
from scipy.integrate import trapezoid

from PharmaPy.Errors import PharmaPySpecificationError, PharmaPyValueError
from PharmaPy.ThermoModule import MissingPropertyError

from test_blender_feeds import (API_CHARGE, API_FLOW, EXCIPIENT_CHARGE,
                                EXCIPIENT_FLOW, FEEDER_RUNTIME,
                                REFILL_FLOW, REFILL_START_MASS,
                                REFILL_STOP_MASS, _blender, _feeder)
from test_roller_compactor_feeds import (_fed_mass, _relaxed_volume,
                                         _sampled_stream, _species_flow)
from test_tablet_press_unit import (ALGEBRAIC_RTOL, BULK_DENSITY,
                                    CHARGE_MASS, HAND_RTOL, HOPPER_AREA,
                                    PRODUCTION, _charge, _feed,
                                    _in_die_density, _powder_fractions,
                                    _press, _press_database)

pytestmark = pytest.mark.unit

# Hand-written profile, as multiples of the production of the press: the
# feed rises from zero in 20 s, bumps by 50 % for 20 s and ends 20 % low.
# The API fraction changes with it. The intervals and the two species are
# unequal, so that a swap of either shows. A stream without flow has no
# composition: the fraction at 0 s is arbitrary.
FEED_TIMES = np.array([0.0, 20.0, 100.0, 105.0, 115.0, 120.0, 300.0])  # [s]
FEED_FACTOR = np.array([0.0, 1.0, 1.0, 1.5, 1.5, 1.0, 0.8])  # [-]
FEED_API_FRACTION = np.array(
    [0.50, 0.10, 0.10, 0.20, 0.15, 0.10, 0.10])  # [-]

# The press solves at a relative tolerance of 1e-10, which applies to the
# larger of the hopper content and the tablets made since the start of the
# solve. The worst miss against the closed forms below was 8e-8 (23 Dec
# 2026), in the composition bump.
SOLVE_RTOL = 1e-6  # [-]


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
        Path of the database that
        ``test_tablet_press_unit._press_database`` writes.
    """
    return _press_database(data_path, tmp_path)


def test_hopper_takes_the_sampled_feed_less_the_tablets(path):
    press = _press()
    production = press.production_rate  # [kg/s]
    feed_flow = production * FEED_FACTOR  # [kg/s]
    species_flow = _species_flow(feed_flow, np.full(7, 0.10))  # [kg/s]
    press.Phases = _charge(path)
    press.Inlet = _sampled_stream(path, FEED_TIMES, feed_flow,
                                  np.full(7, 0.10))
    # On and between the samples, and after the last one.
    times = np.array([0.0, 10.0, 20.0, 102.5, 110.0, 117.0, 300.0,
                      450.0])  # [s]

    time, states = press.solve_unit(time_grid=times)

    np.testing.assert_array_equal(time, times)
    fed = np.array([_fed_mass(FEED_TIMES, species_flow, 0.0, end).sum()
                    for end in times])  # [kg]
    # By hand at 20 s the feed has risen linearly from zero, and after the
    # last sample it stays at 80 % of the production.
    assert fed[2] == pytest.approx(0.5 * 20.0 * production,
                                   rel=ALGEBRAIC_RTOL)
    assert fed[7] - fed[6] == pytest.approx(150.0 * 0.8 * production,
                                            rel=ALGEBRAIC_RTOL)

    content = CHARGE_MASS + fed - production * times  # [kg]
    # The charge and the feed are the same blend, so each species is its
    # share of the content.
    np.testing.assert_allclose(states[:, 0], 0.10 * content,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(states[:, 1], 0.90 * content,
                               rtol=SOLVE_RTOL)
    np.testing.assert_array_equal(states[:, 2:], 0.0)
    result = press.result
    np.testing.assert_allclose(
        result.hopper_level, content / (BULK_DENSITY * HOPPER_AREA),
        rtol=SOLVE_RTOL)
    np.testing.assert_allclose(result.mass_flow, PRODUCTION, rtol=HAND_RTOL)
    # The content loses 10 s of production while the feed starts, regains
    # most of it with the bump and falls again at the end.
    assert content[2] == pytest.approx(CHARGE_MASS - 10.0 * production,
                                       rel=ALGEBRAIC_RTOL)
    assert content[2] < content[5] < CHARGE_MASS
    assert content[7] < content[6]


def test_species_balance_closes_on_a_charge_of_another_powder(path):
    """A feed of A onto a hopper charged with B.

    Each species is either held at the start or fed, and the feed starts
    at zero. The tablets carry both away: what the hopper has lost of each
    is what the tablets hold of it.
    """
    press = _press()
    production = press.production_rate  # [kg/s]
    feed_flow = production * FEED_FACTOR  # [kg/s]
    species_flow = _species_flow(feed_flow, np.ones(7))  # [kg/s]
    press.Phases = _charge(path, 0.0)
    press.Inlet = _sampled_stream(path, FEED_TIMES, feed_flow, np.ones(7))
    times = np.linspace(0.0, 300.0, 1201)  # [s]

    press.solve_unit(time_grid=times)

    result = press.result
    fed = _fed_mass(FEED_TIMES, species_flow, 0.0, 300.0)  # [kg]
    pressed = trapezoid(result.mass_flow[:, np.newaxis] * result.mass_frac,
                        times, axis=0)  # [kg]
    # Trapezoids over 0.25 s on the tablet flow miss 2e-8 of the mass.
    np.testing.assert_allclose(result.hopper_mass[-1, 0] + pressed[0],
                               fed[0], rtol=1e-6)
    np.testing.assert_allclose(result.hopper_mass[-1, 1] + pressed[1],
                               CHARGE_MASS, rtol=1e-6)
    # The tablets made hold both powders, and all that was made.
    assert pressed.sum() == pytest.approx(production * 300.0,
                                          rel=ALGEBRAIC_RTOL)
    assert pressed[1] > 0.5 * CHARGE_MASS
    assert pressed[0] > 0.2 * fed[0]


def test_composition_bump_between_two_reports_reaches_the_tablets(path):
    """A 20 s bump of the API after 1000 s of steady operation.

    The press is fed what it draws, ``P``, so the hopper keeps its content
    ``M`` and the mass of API in it follows
    ``dm/dt = P * c_feed(t) - P / M * m``. The solver is free to take steps
    far longer than the bump; the powder it brings stays in the hopper and
    shows in the tablets afterwards.
    """
    # 100 g of the steady feed: the hopper turns over in about 58 s.
    charge_mass = 0.1  # [kg]
    sample_times = np.array(
        [0.0, 1000.0, 1005.0, 1015.0, 1020.0, 1500.0])  # [s]
    feed_api_fraction = np.array(
        [0.10, 0.10, 0.40, 0.40, 0.10, 0.10])  # [-]
    press = _press()
    production = press.production_rate  # [kg/s]
    press.Phases = _charge(path, 0.10, mass=charge_mass)
    press.Inlet = _sampled_stream(path, sample_times, np.full(6, production),
                                  feed_api_fraction)
    times = np.array([0.0, 500.0, 1002.0, 1005.0, 1010.0, 1017.5, 1030.0,
                      1200.0, 1500.0])  # [s]

    press.solve_unit(time_grid=times)

    # The relaxation that ``test_roller_compactor_feeds.py`` writes for a
    # volume holds for a mass.
    api_mass = _relaxed_volume(
        times, sample_times, production * feed_api_fraction,
        production / charge_mass, 0.10 * charge_mass)  # [kg]
    result = press.result
    np.testing.assert_allclose(result.hopper_mass[:, 0], api_mass,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(result.hopper_mass[:, 1],
                               charge_mass - api_mass, rtol=SOLVE_RTOL)
    api_fraction = api_mass / charge_mass  # [-]
    np.testing.assert_allclose(result.mass_frac[:, 0], api_fraction,
                               rtol=SOLVE_RTOL)
    # The tablets follow the hopper through the compaction law.
    in_die = _in_die_density(press, api_fraction)  # [-]
    np.testing.assert_allclose(result.in_die_density, in_die,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(
        result.compression_force,
        press.compaction.pressure(in_die) * press.tooling.punch_area,
        rtol=SOLVE_RTOL)

    # Nothing moves before the bump. It brings 4.5 s of the production as
    # extra API, 78 % of the API in the hopper, most of which is still
    # there 10 s after its end and little of it 480 s after.
    np.testing.assert_allclose(api_mass[:2], 0.10 * charge_mass,
                               rtol=ALGEBRAIC_RTOL)
    extra = 0.30 * 15.0 * production  # [kg]
    assert 0.75 < extra / (0.10 * charge_mass) < 0.80
    gained = result.hopper_mass[:, 0] / (0.10 * charge_mass) - 1.0  # [-]
    assert 0.45 < gained[6] < 0.65
    assert 0.0 < gained[8] < 0.01
    # The denser API lowers the relative density in the die, and the force
    # with it by 2 %.
    assert result.compression_force[6] < 0.99 * result.compression_force[0]


def test_feed_pause_that_empties_the_hopper_between_two_steps_is_refused(
        path):
    """The feed stops for 30 s in a long run and returns at twice the flow.

    The press draws a constant flow ``P`` and the solver has little to
    resolve: it would cross the pause in one step and find a hopper that
    is full again. With ``m`` the charge over ``P`` [s], the content over
    ``P`` falls to ``m - 2.5`` during the 5 s ramp down and then by 1 per
    second, so it is zero at ``1005 + m - 2.5`` s. Its lowest value is
    ``m - 33.75``, 2.5 s into the ramp up.
    """
    sample_times = np.array(
        [0.0, 1000.0, 1005.0, 1035.0, 1040.0, 1500.0])  # [s]
    feed_factor = np.array([1.0, 1.0, 0.0, 0.0, 2.0, 2.0])  # [-]

    short = _press()
    production = short.production_rate  # [kg/s]
    short.Phases = _charge(path, mass=12.5 * production)
    short.Inlet = _sampled_stream(path, sample_times,
                                  production * feed_factor, np.full(6, 0.10))

    # A solve that ends before the pause is not judged by what follows it.
    short.solve_unit(runtime=900.0)
    held = short.hopper_mass.copy()  # [kg]
    assert held.sum() == pytest.approx(12.5 * production, rel=SOLVE_RTOL)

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
    bridging = _press()
    bridging.Phases = _charge(path, mass=40.0 * production)
    bridging.Inlet = _sampled_stream(
        path, sample_times, production * feed_factor, np.full(6, 0.10))
    bridging.solve_unit(runtime=1500.0)
    assert bridging.hopper_mass.sum() == pytest.approx(467.5 * production,
                                                       rel=SOLVE_RTOL)


def test_feed_surge_that_overfills_the_hopper_between_two_reports_is_refused(
        path):
    """The feed triples for 30 s, stops for 70 s and returns.

    With the content over the production ``P`` in seconds, a charge of 20
    gains 5 during the 5 s ramp up and 2 per second from 1005 s on, so it
    passes 60 at 1022.5 s. It peaks at 88.33 where the falling feed meets
    the production, 3.33 s into the ramp down, and ends at 15, below where
    it started: only the content between the two reports is too much.
    """
    sample_times = np.array([0.0, 1000.0, 1005.0, 1035.0, 1040.0, 1110.0,
                             1115.0, 1500.0])  # [s]
    feed_factor = np.array(
        [1.0, 1.0, 3.0, 3.0, 0.0, 0.0, 1.0, 1.0])  # [-]

    def surged(capacity_time):
        """Build a press whose hopper holds a given time of production.

        Parameters
        ----------
        capacity_time : float
            Mass that fills the hopper over the production [s].

        Returns
        -------
        TabletPress
            Press with a charge of 20 s of its production, on the feed
            above.
        """
        production = _press().production_rate  # [kg/s]
        press = _press(hopper_height=capacity_time * production
                       / (BULK_DENSITY * HOPPER_AREA))
        press.Phases = _charge(path, mass=20.0 * production)
        press.Inlet = _sampled_stream(
            path, sample_times, production * feed_factor, np.full(8, 0.10))
        return press

    low = surged(60.0)
    production = low.production_rate  # [kg/s]
    with pytest.raises(PharmaPyValueError,
                       match='fills above its height') as error:
        low.solve_unit(time_grid=[0.0, 1500.0])

    reported = float(re.search(r'at ([0-9.e+-]+) s, before',
                               str(error.value)).group(1))  # [s]
    # The message carries six significant figures.
    assert reported == pytest.approx(1022.5, rel=1e-5)
    assert low.elapsed_time == 0.0
    assert not hasattr(low, 'result')

    # A hopper that holds the peak passes, and one just short of it does
    # not.
    high = surged(88.4)
    high.solve_unit(time_grid=[0.0, 1500.0])
    assert high.hopper_mass.sum() == pytest.approx(15.0 * production,
                                                   rel=SOLVE_RTOL)
    with pytest.raises(PharmaPyValueError, match='fills above its height'):
        surged(88.3).solve_unit(time_grid=[0.0, 1500.0])


def test_profile_is_read_on_the_time_axis_of_the_press(path):
    press = _press()
    production = press.production_rate  # [kg/s]
    feed_flow = production * FEED_FACTOR  # [kg/s]
    species_flow = _species_flow(feed_flow, FEED_API_FRACTION)  # [kg/s]
    press.Phases = _charge(path)
    press.Inlet = _sampled_stream(path, FEED_TIMES, feed_flow,
                                  FEED_API_FRACTION)

    # The second solve starts between two samples and counts what is fed
    # from there on.
    press.solve_unit(runtime=110.0)
    press.solve_unit(time_grid=[200.0, 450.0])

    assert press.elapsed_time == 450.0
    fed = np.array([_fed_mass(FEED_TIMES, species_flow, 0.0, end).sum()
                    for end in (200.0, 450.0)])  # [kg]
    np.testing.assert_allclose(
        press.result.hopper_mass.sum(axis=1),
        CHARGE_MASS + fed - production * np.array([200.0, 450.0]),
        rtol=SOLVE_RTOL)

    # Profiles that begin after the time of the press leave its feed until
    # then unknown.
    late = _press()
    late.Phases = _charge(path)
    late.Inlet = _sampled_stream(path, FEED_TIMES + 50.0, feed_flow,
                                 FEED_API_FRACTION)
    with pytest.raises(PharmaPySpecificationError,
                       match='start at 50 s, after the elapsed time'):
        late.solve_unit(runtime=100.0)
    assert late.elapsed_time == 0.0
    assert not hasattr(late, 'result')


def test_solve_between_two_samples_starts_from_the_feed_of_that_time(path):
    """An empty hopper meets a rising feed halfway between two samples.

    A constant feed at the production ``P`` keeps the hopper empty for
    110 s. The profiles then rise from ``P / 2`` at 100 s to ``5 P / 2`` at
    120 s and stay there: at 110 s the feed is ``3 P / 2``, enough for the
    press, although its last sample was not. The hopper gains ``P / 2`` per
    second at first and ``P / 10`` per second more each second.
    """
    press = _press()
    production = press.production_rate  # [kg/s]
    rounding = ALGEBRAIC_RTOL * 110.0 * production  # [kg]
    press.Inlet = _feed(path, production)
    press.solve_unit(runtime=110.0)
    assert abs(press.hopper_mass.sum()) <= rounding

    press.Inlet = _sampled_stream(
        path, [100.0, 120.0], production * np.array([0.5, 2.5]),
        np.full(2, 0.10))
    times = np.array([110.0, 115.0, 120.0, 130.0])  # [s]
    press.solve_unit(time_grid=times)

    gained = production * np.array(
        [0.0, 0.5 * 5.0 + 0.05 * 25.0, 0.5 * 10.0 + 0.05 * 100.0,
         10.0 + 1.5 * 10.0])  # [kg]
    np.testing.assert_allclose(press.result.hopper_mass.sum(axis=1), gained,
                               rtol=SOLVE_RTOL, atol=rounding)
    np.testing.assert_allclose(press.result.hopper_mass[:, 0], 0.10 * gained,
                               rtol=SOLVE_RTOL, atol=rounding)

    # Read at its last sample instead, the feed would not keep an empty
    # hopper going: a profile that is at half the production at the start
    # of the solve is refused.
    starved = _press()
    starved.Inlet = _sampled_stream(
        path, [0.0, 20.0], production * np.array([0.5, 2.5]),
        np.full(2, 0.10))
    with pytest.raises(PharmaPyValueError, match='hopper is empty'):
        starved.solve_unit(runtime=30.0)


def test_hopper_within_tolerance_of_empty_starts_the_next_solve_empty(path):
    """A feed that dips by a billionth leaves the hopper short of nothing.

    The feed is the production ``P`` at 0 and 100 s and 1.3e-9 of it less
    at 50 s, so the powder fed in 100 s is short of the tablets made by
    6.5e-8 s of production, 1.1e-10 kg. The tolerances of the solve,
    1e-10 kg plus 1e-10 of the tablets made, cannot tell that from zero.
    The next solve starts from an empty hopper, not from a debt that a
    balanced feed never repays.
    """
    dip = 1.3e-9  # [-]
    press = _press()
    production = press.production_rate  # [kg/s]
    press.Inlet = _sampled_stream(
        path, [0.0, 50.0, 100.0],
        production * np.array([1.0, 1.0 - dip, 1.0]), np.full(3, 0.10))

    press.solve_unit(runtime=100.0)

    short = -0.5 * 100.0 * dip * production  # [kg]
    assert -1.2e-10 < short < -1.0e-10
    # The shortfall is 6.5e-10 of the 0.17 kg fed, of which doubles keep
    # six digits.
    assert press.hopper_mass.sum() == pytest.approx(short, rel=1e-4)

    press.Inlet = _feed(path, production)
    press.solve_unit(time_grid=[100.0, 150.0, 200.0])

    assert press.elapsed_time == 200.0
    np.testing.assert_allclose(press.result.hopper_mass.sum(axis=1), short,
                               rtol=1e-4)
    np.testing.assert_allclose(
        press.result.mass_frac, np.tile(_powder_fractions(0.10), (3, 1)),
        rtol=ALGEBRAIC_RTOL, atol=0.0)


def test_empty_hopper_passes_on_the_feed_of_that_time(path):
    # The feed starts at the production with 30 % A and doubles in 10 s
    # while it falls to 10 % A.
    press = _press()
    production = press.production_rate  # [kg/s]
    press.Inlet = _sampled_stream(
        path, [0.0, 10.0], [production, 2.0 * production], [0.30, 0.10])

    # Without a duration there is no powder fed during the solve to refer
    # to, and the feed at that time is all there is: nothing is divided by
    # a mass of zero.
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        press.solve_unit(runtime=0.0)

    result = press.result
    np.testing.assert_array_equal(result.hopper_mass, 0.0)
    np.testing.assert_allclose(result.mass_frac[0], _powder_fractions(0.30),
                               rtol=ALGEBRAIC_RTOL, atol=0.0)
    # The relative density of the 30 % blend, by hand in
    # ``test_tablet_press_unit.py``.
    assert result.in_die_density[0] == pytest.approx(0.7048689,
                                                     rel=HAND_RTOL)

    # Over 10 s the powder fed holds one part of A in six; the tablets at
    # 0 s are still the feed of that time.
    press.solve_unit(time_grid=[0.0, 5.0, 10.0])

    result = press.result
    np.testing.assert_allclose(result.mass_frac[0], _powder_fractions(0.30),
                               rtol=ALGEBRAIC_RTOL, atol=0.0)
    assert result.in_die_density[0] == pytest.approx(0.7048689,
                                                     rel=HAND_RTOL)
    # The hopper then fills with what the press does not draw: half the
    # production over 10 s on average.
    assert np.all(result.hopper_mass[1:, :2] > 0)
    assert result.hopper_mass[-1].sum() == pytest.approx(
        5.0 * production, rel=SOLVE_RTOL)
    assert 0.10 < result.mass_frac[-1, 0] < 0.30


def test_profile_without_flow_leaves_an_empty_hopper_nothing_to_press(path):
    press = _press()
    press.Inlet = _sampled_stream(path, [0.0, 50.0], [0.0, 0.0], [0.1, 0.1])

    with pytest.raises(PharmaPySpecificationError,
                       match='nothing to press'):
        press.solve_unit(runtime=20.0)
    assert press.elapsed_time == 0.0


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
    stream = _feed(path, 1e-3)
    stream.time_upstream = np.array([0.0, 10.0])  # [s]
    if profiles is not None:
        stream.y_inlet = profiles
    press = _press()

    with pytest.raises(PharmaPyValueError, match='y_inlet'):
        press.Inlet = stream
    assert press.Inlet is None
    assert press.hopper_mass is None


def test_solved_feeders_and_blender_feed_the_press(path):
    """The direct-compression line of Shahab et al. (2026) up to the press.

    The feeders deliver 10 kg/h, which is more than the press makes at its
    settings, so the hopper takes the rest.
    """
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

    # The blender starts empty and delivers nothing at first, so a press
    # with an empty hopper has nothing to draw.
    empty = _press()
    empty.Inlet = blend
    with pytest.raises(PharmaPyValueError, match='hopper is empty'):
        empty.solve_unit(runtime=FEEDER_RUNTIME)

    press = _press()
    production = press.production_rate  # [kg/s]
    press.Phases = _charge(path)
    press.Inlet = blend
    times = np.linspace(0.0, FEEDER_RUNTIME, 401)  # [s]
    press.solve_unit(time_grid=times)

    result = press.result
    charge = CHARGE_MASS * np.array(_powder_fractions(0.10))  # [kg]
    fed = np.array([_fed_mass(blend.time_upstream, blend_flow, 0.0, end)
                    for end in times[[100, 200, 400]]])  # [kg]
    # Total content at 50, 100 and 200 s: the charge plus what the blender
    # delivered less the tablets made.
    np.testing.assert_allclose(
        result.hopper_mass[[100, 200, 400]].sum(axis=1),
        CHARGE_MASS + fed.sum(axis=1)
        - production * times[[100, 200, 400]], rtol=SOLVE_RTOL)
    # Mass balance of each species. Trapezoids over 0.5 s on the tablet
    # flow miss 1e-8 of the mass.
    pressed = trapezoid(result.mass_flow[:, np.newaxis] * result.mass_frac,
                        times, axis=0)  # [kg]
    np.testing.assert_allclose(result.hopper_mass[-1, :2] + pressed[:2],
                               charge[:2] + fed[-1, :2], rtol=1e-6)
    assert pressed.sum() == pytest.approx(production * FEEDER_RUNTIME,
                                          rel=ALGEBRAIC_RTOL)
    # The hopper ends above its charge: the blender delivered 0.48 kg and
    # the press made 0.35 kg of tablets.
    assert 0.62 < result.hopper_mass[-1].sum() < 0.66

    # The hopper smooths the blend. The first powder out of the blender is
    # mostly API; in the tablets it shows as 10.7 % at most, about 50 s
    # into the run, and washes out from there.
    api_fraction = result.mass_frac[:, 0]  # [-]
    flowing = blend.y_inlet['mass_flow'] > 0.01 * (API_FLOW + EXCIPIENT_FLOW)
    assert blend_frac[flowing, 0].max() > 0.8
    assert 0.106 < api_fraction.max() < 0.108
    assert 40.0 < times[api_fraction.argmax()] < 60.0
    assert 0.100 < api_fraction[-1] < 0.104
    # The tablets follow it through the compaction law.
    in_die = _in_die_density(press, api_fraction)  # [-]
    np.testing.assert_allclose(result.in_die_density, in_die,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(
        result.tensile_strength,
        press.compaction.tensile_strength(
            press.compaction.tablet_density(in_die)), rtol=SOLVE_RTOL)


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

    constant = _feed(dry_path, PRODUCTION)
    sentinel = constant.mass_frac[4]  # [-]
    assert 0.0 < sentinel < 1e-12
    # Profiles as a feeder attaches them: the fractions that its phase
    # stores, at every sample.
    sampled = _feed(dry_path, PRODUCTION)
    sampled.time_upstream = np.array([0.0, 30.0, 60.0])  # [s]
    sampled.y_inlet = {
        'mass_flow': PRODUCTION * np.array([1.0, 1.2, 1.0]),
        'mass_frac': np.tile(sampled.mass_frac, (3, 1))}  # [kg/s], [-]

    for inlet in (constant, sampled):
        press = _press()
        press.Phases = _charge(dry_path)
        press.Inlet = inlet
        press.solve_unit(runtime=60.0)
        np.testing.assert_array_equal(press.result.hopper_mass[:, 2:], 0.0)
        np.testing.assert_array_equal(press.result.mass_frac[:, 2:], 0.0)
        assert press.result.mass_frac[-1, 0] == pytest.approx(
            0.1, rel=SOLVE_RTOL)
        assert press.Outlet.mass_flow > 0

    # The database does lack that density: a feed that holds the solvent
    # is stopped by the property package.
    wet = _feed(dry_path, PRODUCTION)
    wet.time_upstream = np.array([0.0, 60.0])  # [s]
    wet.y_inlet = {
        'mass_flow': np.full(2, PRODUCTION),
        'mass_frac': np.array([[0.1, 0.899, 0.0, 0.0, 0.001]] * 2)}
    press = _press()
    press.Phases = _charge(dry_path)
    press.Inlet = wet
    with pytest.raises(MissingPropertyError, match='rho_solid'):
        press.solve_unit(runtime=60.0)
