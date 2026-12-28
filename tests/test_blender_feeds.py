"""``ContinuousBlender`` on feeds that change in time.

An inlet that carries profiles feeds at species flows that are linear
between its samples. The compartment balances are linear too, so the
expected masses are exact: ``_exact_chain`` advances each species from
sample to sample with the matrix exponential of the balances extended by
the feed and its slope. The profiles are written by hand, or come from
solved feeders (the excipient feeder of Shahab et al. 2026 with a refill)
and from a solved blender. Species A and B of the shipped database stand in
for the API and the excipient. Runs on SciPy, without Assimulo; the module
takes about 3 s.
"""

import json

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.linalg import expm

from PharmaPy.Blenders import AxialRate, ContinuousBlender
from PharmaPy.Errors import PharmaPySpecificationError, PharmaPyValueError
from PharmaPy.Feeders import FeedFactor, LossInWeightFeeder
from PharmaPy.Phases import SolidPhase
from PharmaPy.Streams import SolidStream
from PharmaPy.ThermoModule import MissingPropertyError

pytestmark = pytest.mark.unit

SECONDS_PER_HOUR = 3600.0  # [s/h], exact

# Rates of Su et al. (2017, Table 3) and Shahab et al. (2026, Table B.6)
# at 250 rpm, by hand: forward a * 250 + b, backward c * 250.
API_FORWARD = 1.35  # [1/s], 5e-3 * 250 + 0.1
API_BACKWARD = 0.15  # [1/s], 6e-4 * 250
EXCIPIENT_FORWARD = 0.723  # [1/s], 2.5e-3 * 250 + 0.098
EXCIPIENT_BACKWARD = 0.325  # [1/s], 1.3e-3 * 250
# Assumed rates of the three species that are not fed.
OTHER_FORWARD = [0.9, 1.0, 1.1]  # [1/s]
OTHER_BACKWARD = [0.1, 0.2, 0.3]  # [1/s]
NUM_COMPARTMENTS = 10  # [-], axial compartments of both tables

API_FLOW = 1.0 / SECONDS_PER_HOUR  # [kg/s], 1 kg/h
EXCIPIENT_FLOW = 9.0 / SECONDS_PER_HOUR  # [kg/s], 9 kg/h

# Hand-written profile of one inlet: steady for long enough that a solver
# left to itself takes steps of hundreds of seconds, then a 2 % bump of
# the flow that lasts 20 s, during which the API fraction rises.
BUMP_TIMES = np.array([0.0, 1000.0, 1005.0, 1015.0, 1020.0, 1500.0])  # [s]
BUMP_FLOW = (API_FLOW + EXCIPIENT_FLOW) * np.array(
    [1.0, 1.0, 1.02, 1.02, 1.0, 1.0])  # [kg/s]
BUMP_API_FRACTION = np.array([0.10, 0.10, 0.12, 0.11, 0.10, 0.10])  # [-]

# Excipient feeder of Shahab et al. (2026): Table A.5 in SI with the
# densities in the order of the authors' implementation and that
# implementation's controller gains in SI.
SCREW_PITCH_VOLUME = 1.5e-6  # [m**3/rev]
DENSITY_UNSTRESSED = 330.0  # [kg/m**3]
DENSITY_SATURATED = 400.0  # [kg/m**3]
DENSITY_CONSTANT = 200.0  # [Pa]
HOPPER_AREA = 0.07  # [m**2]
PROPORTIONAL_GAIN = 180.0  # [rev/kg]
INTEGRAL_GAIN = 300.0  # [rev/(kg s)]
REFILL_START_MASS = 2.5  # [kg]
REFILL_STOP_MASS = 4.5  # [kg]
# Assumed: a refill that takes about 10 s; the paper refills at once.
REFILL_FLOW = 0.2  # [kg/s]
# A charge 0.25 kg above the refill point, so that the refill starts at
# about 100 s, when the blender has settled, and a run that ends after it.
EXCIPIENT_CHARGE = 2.75  # [kg]
API_CHARGE = 5.0  # [kg]
FEEDER_RUNTIME = 200.0  # [s]

# The solver runs at a relative tolerance of 1e-8 per step. Against the
# exact solution the worst miss in this module is 6e-7 of the largest
# mass, with the feeders, whose profiles hold some 270 samples.
SOLVE_RTOL = 5e-6  # [-]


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


def _blender(**options):
    """Build a blender with the rates of the papers at 250 rpm.

    Parameters
    ----------
    **options
        Other arguments of ``ContinuousBlender``.

    Returns
    -------
    ContinuousBlender
        Blender of ten compartments whose rates do not depend on its
        speed, without inlets.
    """
    forward = AxialRate(
        0.0, [API_FORWARD, EXCIPIENT_FORWARD, *OTHER_FORWARD])
    backward = AxialRate(
        0.0, [API_BACKWARD, EXCIPIENT_BACKWARD, *OTHER_BACKWARD])

    return ContinuousBlender(NUM_COMPARTMENTS, forward, backward,
                             blender_speed=0.0, **options)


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
                         mass_frac=mass_frac[-1])
    stream.time_upstream = np.asarray(times, dtype=float)
    stream.y_inlet = {'mass_flow': np.asarray(mass_flow, dtype=float),
                      'mass_frac': mass_frac}

    return stream


def _bump_stream(path):
    """Build the inlet with the hand-written bump.

    Parameters
    ----------
    path : str
        Property database.

    Returns
    -------
    SolidStream
        Inlet that carries ``BUMP_TIMES``, ``BUMP_FLOW`` and
        ``BUMP_API_FRACTION``.
    """
    return _sampled_stream(path, BUMP_TIMES, BUMP_FLOW, BUMP_API_FRACTION)


def _exact_chain(forward, backward, sample_times, species_flow,
                 report_times):
    """Solve one species exactly for a feed that is linear between samples.

    Parameters
    ----------
    forward : float
        Rate towards the outlet [1/s].
    backward : float
        Rate towards the inlet [1/s].
    sample_times : numpy.ndarray
        Times of the feed samples [s], shape (num_samples,). The blender is
        empty at the first one.
    species_flow : numpy.ndarray
        Feed of the species at the samples [kg/s], shape (num_samples,),
        held after the last one.
    report_times : array-like
        Times to report [s], increasing, after the first sample.

    Returns
    -------
    numpy.ndarray
        Mass in each compartment [kg], shape
        (num_times, NUM_COMPARTMENTS).

    Notes
    -----
    With ``q`` the feed and ``s`` its slope, constant between two samples,
    the vector ``(m_1 .. m_N, q, s)`` obeys a linear system with constant
    coefficients, the compartment balances with ``dq/dt = s`` and
    ``ds/dt = 0``, whose matrix exponential advances it exactly.
    """
    size = NUM_COMPARTMENTS
    matrix = np.zeros((size + 2, size + 2))  # [1/s]
    for index in range(size):
        matrix[index, index] = -forward
        if index > 0:
            matrix[index, index] -= backward
            matrix[index, index - 1] = forward
        if index < size - 1:
            matrix[index, index + 1] = backward
    matrix[0, size] = 1.0  # the feed enters the first compartment
    matrix[size, size + 1] = 1.0  # the feed changes at its slope

    report_times = np.asarray(report_times, dtype=float)  # [s]
    instants = np.unique(np.concatenate((sample_times, report_times)))
    instants = instants[instants <= report_times[-1]]  # [s]
    feed = np.interp(instants, sample_times, species_flow)  # [kg/s]
    state = np.zeros(size + 2)  # [kg], [kg/s], [kg/s**2]
    masses = {instants[0]: state[:size].copy()}
    for index in range(instants.size - 1):
        duration = instants[index + 1] - instants[index]  # [s]
        state[size] = feed[index]
        state[size + 1] = (feed[index + 1] - feed[index]) / duration
        state = expm(matrix * duration) @ state
        masses[instants[index + 1]] = state[:size].copy()

    return np.array([masses[instant] for instant in report_times])


def _exact_bump(report_times):
    """Solve the blender exactly for the hand-written bump.

    Parameters
    ----------
    report_times : array-like
        Times to report [s], increasing.

    Returns
    -------
    numpy.ndarray
        Mass of A and of B in each compartment [kg], shape
        (num_times, NUM_COMPARTMENTS, 2).
    """
    api = _exact_chain(API_FORWARD, API_BACKWARD, BUMP_TIMES,
                       BUMP_FLOW * BUMP_API_FRACTION, report_times)
    excipient = _exact_chain(
        EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD, BUMP_TIMES,
        BUMP_FLOW * (1.0 - BUMP_API_FRACTION), report_times)

    return np.stack((api, excipient), axis=-1)


def _assert_masses(states, expected):
    """Compare compartment masses of A and B with the exact solution.

    Parameters
    ----------
    states : numpy.ndarray
        Solved masses [kg], shape (num_times, NUM_COMPARTMENTS, 5).
    expected : numpy.ndarray
        Exact masses of A and B [kg], shape
        (num_times, NUM_COMPARTMENTS, 2).
    """
    assert states.shape == expected.shape[:2] + (5,)
    for species in range(2):
        np.testing.assert_allclose(
            states[:, :, species], expected[:, :, species], rtol=0.0,
            atol=SOLVE_RTOL * expected[:, :, species].max())
    # A stream replaces a zero fraction by the machine epsilon, so the
    # species that are not fed hold no more than 1e-15 kg.
    assert np.all(np.abs(states[:, :, 2:]) < 1e-12)


def _feeder(path, setpoint, charge_mass, mass_frac, **refill):
    """Build a charged feeder of Shahab et al. (2026).

    Parameters
    ----------
    path : str
        Property database.
    setpoint : float
        Mass-flow setpoint [kg/s].
    charge_mass : float
        Mass of the charge [kg].
    mass_frac : list of float
        Mass fractions of the charge [-].
    **refill
        Refill settings of ``LossInWeightFeeder``.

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
    feeder = LossInWeightFeeder(law, setpoint, PROPORTIONAL_GAIN,
                                INTEGRAL_GAIN, **refill)
    feeder.Phases = SolidPhase(path, mass=charge_mass, mass_frac=mass_frac)

    return feeder


def test_sampled_feed_follows_the_exact_solution(path):
    blender = _blender()
    blender.Inlets = _bump_stream(path)
    # Before, on and between the samples of the bump, and after it.
    times = np.array([0.0, 40.0, 990.0, 1002.0, 1005.0, 1010.0, 1017.5,
                      1030.0, 1500.0])  # [s]

    time, states = blender.solve_unit(time_grid=times)

    np.testing.assert_array_equal(time, times)
    expected = _exact_bump(times)  # [kg]
    _assert_masses(states, expected)
    outlet_flow = (API_FORWARD * expected[:, -1, 0]
                   + EXCIPIENT_FORWARD * expected[:, -1, 1])  # [kg/s]
    np.testing.assert_allclose(blender.result.mass_flow, outlet_flow,
                               rtol=SOLVE_RTOL, atol=0.0)
    # Most of the 2 % bump of the feed has reached the outlet 12.5 s after
    # it began. An integration that is not restarted at the samples steps
    # over the bump and shows none.
    assert 0.01 < blender.result.mass_flow[6] / outlet_flow[2] - 1.0 < 0.02
    # The API fraction of the outlet rises with that of the feed.
    api_fraction = blender.result.mass_frac[:, 0]  # [-]
    np.testing.assert_allclose(
        api_fraction[1:], API_FORWARD * expected[1:, -1, 0] / outlet_flow[1:],
        rtol=SOLVE_RTOL, atol=0.0)
    assert api_fraction[2] == pytest.approx(0.10, rel=SOLVE_RTOL)
    assert api_fraction[5] > 0.105


def test_empty_blender_reports_the_composition_of_what_it_is_fed(path):
    blender = _blender()
    blender.Inlets = _bump_stream(path)

    blender.solve_unit(time_grid=[0.0, 1500.0])

    # No flow at the start: the profile reports the powder fed during the
    # solve, by trapezoids over the samples, which are exact here.
    assert blender.result.mass_flow[0] == 0.0
    durations = np.diff(BUMP_TIMES)  # [s]
    api_flow = BUMP_FLOW * BUMP_API_FRACTION  # [kg/s]
    fed_api = np.sum(0.5 * (api_flow[1:] + api_flow[:-1]) * durations)
    fed = np.sum(0.5 * (BUMP_FLOW[1:] + BUMP_FLOW[:-1]) * durations)  # [kg]
    assert fed_api / fed > 0.1000005
    assert blender.result.mass_frac[0, 0] == pytest.approx(fed_api / fed,
                                                           rel=1e-12)
    assert blender.result.mass_frac[0, 1] == pytest.approx(
        1.0 - fed_api / fed, rel=1e-12)


def test_solver_chosen_times_include_the_samples(path):
    blender = _blender()
    blender.Inlets = _bump_stream(path)

    time, states = blender.solve_unit(runtime=1200.0)

    assert time[0] == 0.0
    assert time[-1] == 1200.0
    assert np.all(np.diff(time) > 0)
    assert np.all(np.isin(BUMP_TIMES[:5], time))
    _assert_masses(states, _exact_bump(time))


def test_sparse_reports_skip_whole_segments(path):
    blender = _blender()
    blender.Inlets = _bump_stream(path)
    # No reporting time between 1000 s and 1020 s, where four samples lie.
    times = np.array([500.0, 1100.0])  # [s]

    time, states = blender.solve_unit(time_grid=times)

    np.testing.assert_array_equal(time, times)
    _assert_masses(states, _exact_bump(times))
    assert blender.elapsed_time == 1100.0


def test_two_solves_over_a_sampled_feed_continue_as_one(path):
    whole = _blender()
    whole.Inlets = _bump_stream(path)
    split = _blender()
    split.Inlets = _bump_stream(path)

    whole.solve_unit(time_grid=[0.0, 1030.0])
    # The first solve ends between two samples of the bump.
    split.solve_unit(runtime=1008.0)
    split.solve_unit(time_grid=[1030.0])

    np.testing.assert_allclose(
        split.compartment_mass, whole.compartment_mass, rtol=0.0,
        atol=SOLVE_RTOL * whole.compartment_mass.max())
    expected = _exact_bump([1030.0])[0]  # [kg]
    np.testing.assert_allclose(split.compartment_mass[:, :2], expected,
                               rtol=0.0, atol=SOLVE_RTOL * expected.max())


def test_feed_keeps_its_last_sample_after_the_profile(path):
    blender = _blender()
    # A ramp that ends at 20 s; the blender runs on to settle.
    stream = _sampled_stream(path, [0.0, 20.0],
                             [0.0, API_FLOW + EXCIPIENT_FLOW], [0.3, 0.1])
    blender.Inlets = stream
    times = np.array([0.0, 10.0, 20.0, 60.0, 400.0])  # [s]

    time, states = blender.solve_unit(time_grid=times)

    sample_times = np.array([0.0, 20.0])  # [s]
    api = _exact_chain(API_FORWARD, API_BACKWARD, sample_times,
                       np.array([0.0, API_FLOW]), times)
    excipient = _exact_chain(EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD,
                             sample_times, np.array([0.0, EXCIPIENT_FLOW]),
                             times)
    _assert_masses(states, np.stack((api, excipient), axis=-1))
    # Settled on the last sample: 10 kg/h with 10 % of API.
    assert blender.Outlet.mass_flow == pytest.approx(
        API_FLOW + EXCIPIENT_FLOW, rel=SOLVE_RTOL)
    assert blender.Outlet.mass_frac[0] == pytest.approx(0.1, rel=SOLVE_RTOL)


def test_steady_start_takes_the_feed_at_the_start_of_the_solve(path):
    blender = _blender(initial_holdup='steady_state')
    # The feed doubles over the first 20 s.
    start_flow = 0.5 * (API_FLOW + EXCIPIENT_FLOW)  # [kg/s]
    blender.Inlets = _sampled_stream(path, [0.0, 20.0],
                                     [start_flow, 2.0 * start_flow],
                                     [0.1, 0.1])

    blender.solve_unit(time_grid=[0.0, 300.0])

    # At a steady state each species leaves as fast as it is fed, and its
    # holdup is its feed times its mean residence time, 8.23 s and
    # 23.07 s by the geometric series of ``test_blender_unit.py``.
    result = blender.result
    assert result.mass_flow[0] == pytest.approx(start_flow, rel=1e-10)
    assert result.holdup[0, 0] / (0.1 * start_flow) == pytest.approx(
        8.23, abs=0.005)
    assert result.holdup[0, 1] / (0.9 * start_flow) == pytest.approx(
        23.07, abs=0.005)
    # The blender then follows the feed to twice that flow.
    assert result.mass_flow[1] == pytest.approx(2.0 * start_flow,
                                                rel=SOLVE_RTOL)


def test_sampled_and_constant_inlets_add_up(path):
    blender = _blender()
    excipient = _sampled_stream(path, [0.0, 30.0, 50.0],
                                EXCIPIENT_FLOW * np.array([1.0, 1.0, 1.5]),
                                [0.0, 0.0, 0.0])
    api = SolidStream(path, mass_flow=API_FLOW,
                      mass_frac=[1.0, 0.0, 0.0, 0.0, 0.0])
    blender.Inlets = [api, excipient]
    times = np.array([0.0, 25.0, 40.0, 50.0, 90.0])  # [s]

    time, states = blender.solve_unit(time_grid=times)

    expected_api = _exact_chain(
        API_FORWARD, API_BACKWARD, np.array([0.0]), np.array([API_FLOW]),
        times)
    expected_excipient = _exact_chain(
        EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD, np.array([0.0, 30.0, 50.0]),
        EXCIPIENT_FLOW * np.array([1.0, 1.0, 1.5]), times)
    _assert_masses(states,
                   np.stack((expected_api, expected_excipient), axis=-1))


@pytest.mark.parametrize('hold', [None, False, True])
def test_sparse_reports_preserve_feeder_discharge(path, hold):
    """Balance the guide charge through startup and either refill mode."""
    charge = 5.0  # [kg], guide excipient charge
    powder = [0.0, 1.0, 0.0, 0.0, 0.0]  # [-], pure excipient
    refill = {}
    # Stop just before the guide refill, or after it has finished.
    reports = [0.0, 1000.0]  # [s]
    if hold is not None:
        refill = dict(refill_start_mass=REFILL_START_MASS,
                      refill_stop_mass=REFILL_STOP_MASS,
                      refill_mass_flow=REFILL_FLOW,
                      hold_screw_speed_during_refill=hold)
        reports = [1010.0, 1100.0]  # [s], inside and after refill
    feeder = _feeder(path, EXCIPIENT_FLOW, charge, powder, **refill)
    time, states = feeder.solve_unit(time_grid=reports)
    np.testing.assert_array_equal(time, reports)
    np.testing.assert_array_equal(feeder.result.time, reports)
    if hold is not None:
        assert 0 < states[0, 2] < states[-1, 2]

    blender = _blender()
    blender.Inlets = feeder.Outlet
    # Integrate the outlet every 0.5 s as in the guide. Allow the same
    # relative quadrature error as in the guide's mass balance.
    step = 0.5  # [s]
    grid = np.linspace(0.0, reports[-1], round(reports[-1] / step) + 1)  # [s]
    blender.solve_unit(time_grid=grid)
    discharge = charge + feeder.refilled_mass - feeder.Solid_1.mass  # [kg]
    delivered = trapezoid(blender.result.mass_flow, grid)  # [kg]
    assert delivered + blender.result.holdup[-1, 1] == pytest.approx(
        discharge, rel=1e-4)

    # Reporting must leave the entire transfer profile unchanged.
    reference = _feeder(path, EXCIPIENT_FLOW, charge, powder, **refill)
    reference.solve_unit(runtime=reports[-1])
    np.testing.assert_array_equal(feeder.Outlet.time_upstream,
                                  reference.result.time)
    np.testing.assert_allclose(feeder.Outlet.y_inlet['mass_flow'],
                               reference.result.mass_flow, rtol=SOLVE_RTOL)
    np.testing.assert_allclose(states[-1], [
        reference.Solid_1.mass, reference.integral_term,
        reference.refilled_mass], rtol=SOLVE_RTOL)


def test_feeders_with_a_refill_feed_the_blender(path):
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
    times = np.linspace(0.0, FEEDER_RUNTIME, 401)  # [s]

    time, states = blender.solve_unit(time_grid=times)

    feeder_flow = excipient_feeder.result.mass_flow  # [kg/s]
    refill_starts = excipient_feeder.result.time[
        np.argmax(excipient_feeder.result.refilled_mass > 0)]  # [s]
    # 100 s at the setpoint, and later by the start-up of the flow.
    assert 100.0 < refill_starts < 110.0
    expected = np.stack((
        _exact_chain(API_FORWARD, API_BACKWARD, api_feeder.result.time,
                     api_feeder.result.mass_flow, times),
        _exact_chain(EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD,
                     excipient_feeder.result.time, feeder_flow, times)),
        axis=-1)  # [kg]
    _assert_masses(states, expected)

    # The refill bumps the excipient flow by about 1 %, 0.9 % of the two
    # feeds; the blender spreads the bump, so that a smaller one shows in
    # the blend. The API flow stays at its setpoint, so the API fraction
    # dips by the same factor, within the 4e-4 that the start-up still
    # adds to it.
    total = API_FLOW + EXCIPIENT_FLOW  # [kg/s]
    feeder_bump = (feeder_flow.max() - EXCIPIENT_FLOW) / total  # [-]
    late = times > refill_starts
    blend_bump = blender.result.mass_flow[late].max() / total - 1.0  # [-]
    assert 0.007 < feeder_bump < 0.011
    assert 0.2 * feeder_bump < blend_bump < 0.8 * feeder_bump
    assert blender.result.mass_frac[late, 0].min() == pytest.approx(
        0.1 / (1.0 + blend_bump), rel=1e-3)

    # Mass balance: what the feeders delivered is held or was delivered.
    delivered = sum(
        feeder.__original_phase__.mass + feeder.refilled_mass
        - feeder.Solid_1.mass
        for feeder in (api_feeder, excipient_feeder))  # [kg]
    outlet_flow = (API_FORWARD * expected[:, -1, 0]
                   + EXCIPIENT_FORWARD * expected[:, -1, 1])  # [kg/s]
    np.testing.assert_allclose(blender.result.mass_flow, outlet_flow,
                               rtol=0.0, atol=SOLVE_RTOL * total)
    blended = np.sum(0.5 * (outlet_flow[1:] + outlet_flow[:-1])
                     * np.diff(times))  # [kg]
    # Trapezoids over 0.5 s on the outlet flow miss 7e-6 of the mass.
    assert blender.result.holdup[-1].sum() + blended == pytest.approx(
        delivered, rel=1e-4)


def test_blender_outlet_feeds_a_second_blender(path):
    first = _blender()
    first.Inlets = [
        SolidStream(path, mass_flow=API_FLOW,
                    mass_frac=[1.0, 0.0, 0.0, 0.0, 0.0]),
        SolidStream(path, mass_flow=EXCIPIENT_FLOW,
                    mass_frac=[0.0, 1.0, 0.0, 0.0, 0.0])]
    first.solve_unit(runtime=300.0)
    second = _blender()
    second.Inlets = first.Outlet
    times = np.array([0.0, 15.0, 60.0, 900.0])  # [s]

    time, states = second.solve_unit(time_grid=times)

    # The first blender starts without outlet flow, so the second one has
    # no feed at first.
    assert first.result.mass_flow[0] == 0.0
    assert np.all(np.isfinite(second.result.mass_frac))
    species_flow = first.result.mass_flow[:, np.newaxis] \
        * first.result.mass_frac  # [kg/s]
    expected = np.stack((
        _exact_chain(API_FORWARD, API_BACKWARD, first.result.time,
                     species_flow[:, 0], times),
        _exact_chain(EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD,
                     first.result.time, species_flow[:, 1], times)),
        axis=-1)  # [kg]
    _assert_masses(states, expected)
    # After the profile ends at 300 s the settled feed is kept.
    assert second.Outlet.mass_flow == pytest.approx(
        API_FLOW + EXCIPIENT_FLOW, rel=SOLVE_RTOL)
    assert second.Outlet.mass_frac[0] == pytest.approx(0.1, rel=SOLVE_RTOL)


def test_profile_that_starts_late_is_refused(path):
    blender = _blender()
    blender.Inlets = _sampled_stream(path, [50.0, 80.0],
                                     [EXCIPIENT_FLOW, EXCIPIENT_FLOW],
                                     [0.1, 0.1])

    with pytest.raises(PharmaPySpecificationError,
                       match=r'start at 50 s, after the elapsed time of '
                             r'the blender \(0 s\)'):
        blender.solve_unit(runtime=100.0)

    assert blender.elapsed_time == 0.0
    assert not hasattr(blender, 'result')


def test_profile_may_start_before_the_blender_time(path):
    blender = _blender()
    blender.Inlets = SolidStream(path, mass_flow=EXCIPIENT_FLOW,
                                 mass_frac=[0.0, 1.0, 0.0, 0.0, 0.0])
    blender.solve_unit(runtime=1002.0)
    blender.Inlets = _bump_stream(path)

    blender.solve_unit(time_grid=[1010.0])

    # From 1002 s the bump is read at the times of the blender. Exact:
    # the constant feed until then, as one sample held, then the bump.
    excipient = EXCIPIENT_FLOW  # [kg/s]
    flow_at_switch = np.interp(1002.0, BUMP_TIMES, BUMP_FLOW
                               * (1.0 - BUMP_API_FRACTION))  # [kg/s]
    sample_times = np.array([0.0, 1002.0, np.nextafter(1002.0, 2000.0),
                             1005.0, 1015.0])  # [s]
    flows = np.array([excipient, excipient, flow_at_switch,
                      *(BUMP_FLOW * (1.0 - BUMP_API_FRACTION))[2:4]])
    expected = _exact_chain(EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD,
                            sample_times, flows, [1010.0])[0]  # [kg]
    np.testing.assert_allclose(blender.compartment_mass[:, 1], expected,
                               rtol=0.0, atol=SOLVE_RTOL * expected.max())
    # The API of the bump has entered an API-free blender.
    assert blender.compartment_mass[0, 0] > 0


@pytest.mark.parametrize('times, mass_flow, mass_frac', [
    ([], [], np.empty((0, 5))),
    ([0.0, 10.0], [1e-3], [[0.1, 0.9, 0, 0, 0]] * 2),
    ([0.0, 10.0], [1e-3, 1e-3], [[0.1, 0.9, 0, 0, 0]]),
    ([0.0, 10.0], [1e-3, 1e-3], [[0.1, 0.9, 0, 0]] * 2),
    ([10.0, 0.0], [1e-3, 1e-3], [[0.1, 0.9, 0, 0, 0]] * 2),
    ([0.0, 0.0], [1e-3, 1e-3], [[0.1, 0.9, 0, 0, 0]] * 2),
    ([0.0, float('nan')], [1e-3, 1e-3], [[0.1, 0.9, 0, 0, 0]] * 2),
    ([0.0, float('inf')], [1e-3, 1e-3], [[0.1, 0.9, 0, 0, 0]] * 2),
    ([0.0, 10.0], [1e-3, -1e-3], [[0.1, 0.9, 0, 0, 0]] * 2),
    ([0.0, 10.0], [1e-3, float('inf')], [[0.1, 0.9, 0, 0, 0]] * 2),
    ([0.0, 10.0], [1e-3, 1e-3], [[0.1, 0.9, 0, 0, 0],
                                 [1.1, -0.1, 0, 0, 0]]),
    ([0.0, 10.0], [1e-3, 1e-3], [[0.1, 0.9, 0, 0, 0],
                                 [float('nan'), 0.9, 0, 0, 0]]),
    ([0.0, 10.0], [1e-3, 1e-3], [[0.1, 0.9, 0, 0, 0],
                                 [float('inf'), 0.9, 0, 0, 0]]),
    ([0.0, 10.0], 'fast', [[0.1, 0.9, 0, 0, 0]] * 2),
])
def test_malformed_profiles_are_refused(path, times, mass_flow, mass_frac):
    blender = _blender()
    constant = SolidStream(path, mass_flow=EXCIPIENT_FLOW,
                           mass_frac=[0.0, 1.0, 0.0, 0.0, 0.0])
    blender.Inlets = constant
    stream = SolidStream(path, mass_flow=1e-3,
                         mass_frac=[0.1, 0.9, 0.0, 0.0, 0.0])
    stream.time_upstream = times
    stream.y_inlet = {'mass_flow': mass_flow, 'mass_frac': mass_frac}

    with pytest.raises(PharmaPyValueError, match="must carry in 'y_inlet'"):
        blender.Inlets = stream

    assert blender.Inlets == [constant]


@pytest.mark.parametrize('profiles', [None, {'mass_flow': [1e-3, 1e-3]},
                                      {'mass_frac': [[0.1, 0.9, 0, 0, 0]]}])
def test_profile_needs_flow_and_composition(path, profiles):
    blender = _blender()
    stream = SolidStream(path, mass_flow=1e-3,
                         mass_frac=[0.1, 0.9, 0.0, 0.0, 0.0])
    stream.time_upstream = [0.0, 10.0]
    stream.y_inlet = profiles

    with pytest.raises(PharmaPyValueError, match="must carry in 'y_inlet'"):
        blender.Inlets = stream

    assert blender.Inlets is None


@pytest.mark.parametrize('sampled', [False, True])
@pytest.mark.parametrize('fractions', [
    [0.8, 0.8], [0.2, 0.3], [1.0, -0.1], [np.nan, 1.0], [1.0, np.inf]])
def test_invalid_composition_cannot_change_total_flow(path, sampled,
                                                       fractions):
    """Recheck mutable streams, including a bad interior sample."""
    blender = _blender(initial_holdup='steady_state')
    flow = 0.001  # [kg/s], 1 g/s of a binary blend
    stream = SolidStream(path, mass_flow=flow,
                         mass_frac=[0.8, 0.2, 0.0, 0.0, 0.0])
    if sampled:
        stream = _sampled_stream(path, [0.0, 1.0, 2.0], [flow] * 3, [0.8] * 3)
    blender.Inlets = stream
    blender.solve_unit(runtime=0.0)
    assert blender.Outlet.mass_flow == pytest.approx(flow, rel=SOLVE_RTOL)
    row = stream.y_inlet['mass_frac'][1] if sampled else stream.mass_frac  # [-]
    row[:2] = fractions
    with pytest.raises(PharmaPyValueError, match='mass_frac'):
        blender.solve_unit(runtime=0.0)
    with pytest.raises(PharmaPyValueError, match='mass_frac'):
        blender.Inlets = stream


def test_profile_of_one_sample_is_a_constant_feed(path):
    blender = _blender()
    blender.Inlets = _sampled_stream(
        path, [0.0], [API_FLOW + EXCIPIENT_FLOW], [0.1])
    times = np.array([0.0, 5.0, 30.0])  # [s]

    time, states = blender.solve_unit(time_grid=times)

    sample_time = np.array([0.0])  # [s]
    api = _exact_chain(API_FORWARD, API_BACKWARD, sample_time,
                       np.array([API_FLOW]), times)
    excipient = _exact_chain(EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD,
                             sample_time, np.array([EXCIPIENT_FLOW]), times)
    _assert_masses(states, np.stack((api, excipient), axis=-1))


def test_empty_blender_with_a_profile_without_flow_has_nothing_to_blend(
        path):
    blender = _blender()
    # The flow starts at 60 s; a solve that ends before is fed nothing.
    blender.Inlets = _sampled_stream(
        path, [0.0, 60.0, 70.0], [0.0, 0.0, EXCIPIENT_FLOW], [0.1, 0.1, 0.1])

    with pytest.raises(PharmaPySpecificationError,
                       match='nothing to blend'):
        blender.solve_unit(runtime=50.0)

    time, states = blender.solve_unit(time_grid=[0.0, 65.0])
    assert blender.result.mass_flow[0] == 0.0
    sample_times = np.array([0.0, 60.0, 70.0])  # [s]
    flow = np.array([0.0, 0.0, EXCIPIENT_FLOW])  # [kg/s]
    expected = np.stack((
        _exact_chain(API_FORWARD, API_BACKWARD, sample_times, 0.1 * flow,
                     [0.0, 65.0]),
        _exact_chain(EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD, sample_times,
                     0.9 * flow, [0.0, 65.0])), axis=-1)  # [kg]
    _assert_masses(states, expected)
    assert blender.result.holdup[-1].sum() > 0


def test_species_without_a_solid_density_stays_absent(path, tmp_path):
    """A solvent of the database that the powders do not hold.

    A phase stores an absent species at a sentinel fraction instead of
    zero. Fed at that fraction, the solvent would be carried as a trace,
    and the outlet stream would ask for its solid density.
    """
    with open(path) as database:
        compounds = json.load(database)
    del compounds['solvent']['rho_solid']
    dry_path = str(tmp_path / 'compounds_without_solvent_density.json')
    with open(dry_path, 'w') as database:
        json.dump(compounds, database)
    # At 5 s the outlet is far from the composition of the feed, so that a
    # trace of the solvent would not stay at the sentinel.
    early_time = 5.0  # [s]

    api_feeder = _feeder(dry_path, API_FLOW, API_CHARGE,
                         [1.0, 0.0, 0.0, 0.0, 0.0])
    excipient_feeder = _feeder(dry_path, EXCIPIENT_FLOW, API_CHARGE,
                               [0.0, 1.0, 0.0, 0.0, 0.0])
    for feeder in (api_feeder, excipient_feeder):
        feeder.solve_unit(runtime=early_time)
    sentinel = api_feeder.Outlet.y_inlet['mass_frac'][0, 4]  # [-]
    assert 0.0 < sentinel < 1e-12
    constant = [
        SolidStream(dry_path, mass_flow=API_FLOW,
                    mass_frac=[1.0, 0.0, 0.0, 0.0, 0.0]),
        SolidStream(dry_path, mass_flow=EXCIPIENT_FLOW,
                    mass_frac=[0.0, 1.0, 0.0, 0.0, 0.0])]

    for inlets in (constant, [api_feeder.Outlet, excipient_feeder.Outlet]):
        blender = _blender()
        blender.Inlets = inlets
        blender.solve_unit(runtime=early_time)
        np.testing.assert_array_equal(
            blender.result.compartment_mass[:, :, 2:], 0.0)
        np.testing.assert_array_equal(blender.result.mass_frac[:, 2:], 0.0)
        assert blender.result.mass_frac[-1, 0] > 0.85
        assert blender.Outlet.mass_flow > 0
        np.testing.assert_array_equal(blender.Outlet.mass_frac[2:],
                                      sentinel)

    # The database does lack that density: a feed that holds the solvent
    # is stopped by the property package.
    blender = _blender()
    blender.Inlets = [
        constant[0],
        SolidStream(dry_path, mass_flow=EXCIPIENT_FLOW,
                    mass_frac=[0.0, 0.999, 0.0, 0.0, 0.001])]
    with pytest.raises(MissingPropertyError, match='rho_solid'):
        blender.solve_unit(runtime=early_time)
    assert blender.elapsed_time == 0.0
    assert not blender._solved
    np.testing.assert_array_equal(blender.compartment_mass, 0.0)
    assert not hasattr(blender, 'result')
    assert not hasattr(blender, 'outputs')
    assert not hasattr(blender, 'Outlet')

    blender.Inlets = constant
    blender.solve_unit(runtime=early_time)
    assert blender.elapsed_time == early_time
    assert blender.Outlet.mass_flow > 0
    np.testing.assert_array_equal(blender.result.holdup[:, 4], 0.0)
