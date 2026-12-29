"""``AxialRate`` and ``ContinuousBlender`` on constant feeds.

The compartment balances are linear, so the expected values are exact: a
geometric series at steady state and a matrix exponential in transients,
built here from the governing equations. Species A and B of the shipped
database (tests/Flowsheet/data) stand in for the API and the excipient.
Runs on SciPy, without Assimulo, in under a second per test.
"""

import numpy as np
import pytest
from scipy.linalg import expm

from PharmaPy.Blenders import SOLVER_ATOL, AxialRate, ContinuousBlender
from PharmaPy.Errors import (PharmaPyNonImplementedError,
                             PharmaPySpecificationError, PharmaPyTypeError,
                             PharmaPyValueError)
from PharmaPy.Phases import SolidPhase, eps as ZERO_SENTINEL
from PharmaPy.Streams import LiquidStream, SolidStream

pytestmark = pytest.mark.unit

SECONDS_PER_HOUR = 3600.0  # [s/h], exact
SECONDS_PER_MINUTE = 60.0  # [s/min], exact

# Blender of Su et al. (2017, J. Pharm. Innov. 12:327-346, Table 3), as in
# Table B.6 of Shahab et al. (2026): forward rate a * speed + b and backward
# rate c * speed, with the speed in rpm, for the API and the excipient.
API_FORWARD_PER_RPM = 5.0e-3  # [1/(s rpm)]
API_FORWARD_CONSTANT = 1.0e-1  # [1/s]
API_BACKWARD_PER_RPM = 6.0e-4  # [1/(s rpm)]
EXCIPIENT_FORWARD_PER_RPM = 2.5e-3  # [1/(s rpm)]
EXCIPIENT_FORWARD_CONSTANT = 9.8e-2  # [1/s]
EXCIPIENT_BACKWARD_PER_RPM = 1.3e-3  # [1/(s rpm)]
NUM_COMPARTMENTS = 10  # [-], axial compartments of both tables
RADIAL_COMPARTMENTS = 7  # [-], radial compartments of both tables
# Radial rates e * speed of both tables, for the two-dimensional reference.
API_RADIAL_PER_RPM = 1.1e-2  # [1/(s rpm)]
EXCIPIENT_RADIAL_PER_RPM = 6.4e-3  # [1/(s rpm)]
# Nominal blender speed of Shahab et al. (2026), and that of Su et al.
SPEED_RPM = 250.0  # [rpm]
SLOW_SPEED_RPM = 200.0  # [rpm]
# Feeds of both papers.
API_FLOW = 1.0 / SECONDS_PER_HOUR  # [kg/s], 1 kg/h
EXCIPIENT_FLOW = 9.0 / SECONDS_PER_HOUR  # [kg/s], 9 kg/h

# Rates by hand at 250 rpm.
API_FORWARD = 1.35  # [1/s], 5e-3 * 250 + 0.1
API_BACKWARD = 0.15  # [1/s], 6e-4 * 250
EXCIPIENT_FORWARD = 0.723  # [1/s], 2.5e-3 * 250 + 0.098
EXCIPIENT_BACKWARD = 0.325  # [1/s], 1.3e-3 * 250

# Species C, D and solvent are not blended in the papers. Their rate
# parameters are assumed, and differ from each other and from the powders so
# that a mistake in the species order shows.
OTHER_FORWARD_COEFFICIENT = [0.20, 0.25, 0.35]  # [1/rev]
OTHER_FORWARD_CONSTANT = [0.05, 0.06, 0.07]  # [1/s]
OTHER_BACKWARD_COEFFICIENT = [0.01, 0.02, 0.03]  # [1/rev]
# Rates of species C by hand at 250 rpm, 25/6 rev/s.
C_FORWARD = 0.20 * 25.0 / 6.0 + 0.05  # [1/s]
C_BACKWARD = 0.01 * 25.0 / 6.0  # [1/s]

# Database values of the two powders.
SOLID_DENSITY_A = 1230.0  # [kg/m**3]
SOLID_DENSITY_B = 864.7  # [kg/m**3]

# A few double roundings in products and sums.
ALGEBRAIC_RTOL = 1e-12  # [-]
# The blender solves at a relative tolerance of 1e-8. The worst miss against
# the exact solutions below was 1.6e-7 of the largest compartment mass
# (12 Dec 2026); a margin of about six.
SOLVE_RTOL = 1e-6  # [-]
# The slowest mode of the excipient chain decays at 0.108 1/s, so after
# 600 s the start-up transient has decayed by exp(-64).
SETTLED = 600.0  # [s]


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


def _rates():
    """Build the rate laws of the papers in SI.

    Returns
    -------
    forward : AxialRate
        Forward rate law, one value per species of the database.
    backward : AxialRate
        Backward rate law, one value per species of the database.
    """
    forward = AxialRate(
        [API_FORWARD_PER_RPM * SECONDS_PER_MINUTE,
         EXCIPIENT_FORWARD_PER_RPM * SECONDS_PER_MINUTE,
         *OTHER_FORWARD_COEFFICIENT],
        [API_FORWARD_CONSTANT, EXCIPIENT_FORWARD_CONSTANT,
         *OTHER_FORWARD_CONSTANT])
    backward = AxialRate(
        [API_BACKWARD_PER_RPM * SECONDS_PER_MINUTE,
         EXCIPIENT_BACKWARD_PER_RPM * SECONDS_PER_MINUTE,
         *OTHER_BACKWARD_COEFFICIENT])

    return forward, backward


def _streams(path, api_flow=API_FLOW, excipient_flow=EXCIPIENT_FLOW):
    """Build the API and excipient feeds.

    Parameters
    ----------
    path : str
        Property database.
    api_flow : float, optional
        Mass flow of pure species A [kg/s].
    excipient_flow : float, optional
        Mass flow of pure species B [kg/s].

    Returns
    -------
    list of SolidStream
        The API stream and the excipient stream.
    """
    return [SolidStream(path, mass_flow=api_flow,
                        mass_frac=[1.0, 0.0, 0.0, 0.0, 0.0]),
            SolidStream(path, mass_flow=excipient_flow,
                        mass_frac=[0.0, 1.0, 0.0, 0.0, 0.0])]


def _blender(path, num_compartments=NUM_COMPARTMENTS, speed_rpm=SPEED_RPM,
             **options):
    """Build the blender of the papers with its two feeds.

    Parameters
    ----------
    path : str
        Property database.
    num_compartments : int, optional
        Number of axial compartments [-].
    speed_rpm : float, optional
        Blender speed [rpm].
    **options
        Other arguments of ``ContinuousBlender``.

    Returns
    -------
    ContinuousBlender
        Unsolved blender fed with 1 kg/h of A and 9 kg/h of B.
    """
    blender = ContinuousBlender(num_compartments, *_rates(),
                                blender_speed=speed_rpm / SECONDS_PER_MINUTE,
                                **options)
    blender.Inlets = _streams(path)

    return blender


def _chain_matrix(forward, backward, num_compartments):
    """Write the balances of one species as ``dm/dt = matrix @ m + feed``.

    Parameters
    ----------
    forward : float
        Rate towards the outlet [1/s].
    backward : float
        Rate towards the inlet [1/s].
    num_compartments : int
        Number of compartments [-].

    Returns
    -------
    numpy.ndarray
        Matrix [1/s], shape (num_compartments, num_compartments): every
        compartment loses forwards, every one but the first loses
        backwards, and each gains what its neighbours lose towards it.
    """
    matrix = np.zeros((num_compartments, num_compartments))  # [1/s]
    for index in range(num_compartments):
        matrix[index, index] = -forward
        if index > 0:
            matrix[index, index] -= backward
            matrix[index, index - 1] = forward
        if index < num_compartments - 1:
            matrix[index, index + 1] = backward

    return matrix


def _filled_from_empty(matrix, feed, time):
    """Solve ``dm/dt = matrix @ m + feed`` exactly from an empty blender.

    Parameters
    ----------
    matrix : numpy.ndarray
        Balance matrix [1/s], square.
    feed : numpy.ndarray
        Constant feed of each compartment [kg/s].
    time : float
        Time since the empty start [s].

    Returns
    -------
    numpy.ndarray
        Compartment masses [kg]: ``inv(matrix) @ (expm(matrix * time) - I)
        @ feed``.
    """
    identity = np.eye(matrix.shape[0])

    return np.linalg.solve(matrix, (expm(matrix * time) - identity) @ feed)


def _steady_chain(forward, backward, feed, num_compartments):
    """Evaluate the steady compartment masses of one species by hand.

    Parameters
    ----------
    forward : float
        Rate towards the outlet [1/s].
    backward : float
        Rate towards the inlet [1/s].
    feed : float
        Feed of the species [kg/s].
    num_compartments : int
        Number of compartments [-].

    Returns
    -------
    numpy.ndarray
        Masses from the inlet end to the outlet end [kg]. The net flow
        through every section equals the feed, so the last compartment
        holds ``feed / forward`` and each one before it holds
        ``(feed + backward * next) / forward``: a geometric series in
        ``backward / forward``.
    """
    ratio = backward / forward  # [-]
    from_outlet = [feed / forward * sum(ratio ** power
                                        for power in range(count + 1))
                   for count in range(num_compartments)]  # [kg]

    return np.array(from_outlet[::-1])


def test_axial_rate_is_linear_in_the_blender_speed():
    forward, backward = _rates()
    speed = SPEED_RPM / SECONDS_PER_MINUTE  # [rev/s]

    assert forward(speed)[:3] == pytest.approx(
        [API_FORWARD, EXCIPIENT_FORWARD, C_FORWARD], rel=ALGEBRAIC_RTOL)
    assert backward(speed)[:3] == pytest.approx(
        [API_BACKWARD, EXCIPIENT_BACKWARD, C_BACKWARD], rel=ALGEBRAIC_RTOL)
    # At rest only the constant is left.
    assert forward(0.0)[:2] == pytest.approx(
        [API_FORWARD_CONSTANT, EXCIPIENT_FORWARD_CONSTANT],
        rel=ALGEBRAIC_RTOL)
    assert np.all(backward(0.0) == 0.0)


def test_axial_rate_of_one_value_is_a_scalar():
    rate = AxialRate(0.3, 0.1)

    assert np.ndim(rate(2.0)) == 0
    assert rate(2.0) == pytest.approx(0.7, rel=ALGEBRAIC_RTOL)
    # One coefficient for all species with one constant per species.
    assert AxialRate(0.3, [0.1, 0.2])(2.0) == pytest.approx(
        [0.7, 0.8], rel=ALGEBRAIC_RTOL)


@pytest.mark.parametrize('arguments, message', [
    ((float('nan'),), 'speed_coefficient'),
    ((float('inf'), 0.1), 'speed_coefficient'),
    (('fast',), 'speed_coefficient'),
    ((0.3, float('nan')), 'constant'),
    ((0.3, None), 'constant'),
    (([[0.3, 0.2]],), 'speed_coefficient'),
    (([],), 'speed_coefficient'),
    (([0.3, 0.2], [0.1, 0.1, 0.1]), 'have 2 and 3 entries'),
])
def test_axial_rate_refuses_invalid_parameters(arguments, message):
    with pytest.raises(PharmaPyValueError, match=message):
        AxialRate(*arguments)


def test_steady_state_follows_the_geometric_series(path):
    blender = _blender(path)

    blender.solve_unit(runtime=SETTLED)

    api = _steady_chain(API_FORWARD, API_BACKWARD, API_FLOW,
                        NUM_COMPARTMENTS)  # [kg]
    excipient = _steady_chain(EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD,
                              EXCIPIENT_FLOW, NUM_COMPARTMENTS)  # [kg]
    # The series give mean residence times of 8.23 s and 23.07 s.
    assert api.sum() / API_FLOW == pytest.approx(8.23, abs=0.005)
    assert excipient.sum() / EXCIPIENT_FLOW == pytest.approx(23.07,
                                                             abs=0.005)
    np.testing.assert_allclose(blender.compartment_mass[:, 0], api,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(blender.compartment_mass[:, 1], excipient,
                               rtol=SOLVE_RTOL)
    holdup = blender.result.holdup[-1]  # [kg]
    assert holdup[:2] == pytest.approx([api.sum(), excipient.sum()],
                                       rel=SOLVE_RTOL)
    # The holdup is leaner in the faster powder than the flow.
    assert holdup[0] / holdup[:2].sum() < 0.04


def test_steady_outlet_is_the_combined_feed(path):
    blender = _blender(path)

    blender.solve_unit(runtime=SETTLED)

    total = API_FLOW + EXCIPIENT_FLOW  # [kg/s]
    result = blender.result
    assert result.mass_flow[-1] == pytest.approx(total, rel=SOLVE_RTOL)
    assert result.mass_frac[-1, :2] == pytest.approx([0.1, 0.9],
                                                     rel=SOLVE_RTOL)
    outlet = blender.Outlet
    assert isinstance(outlet, SolidStream)
    assert outlet.mass_flow == result.mass_flow[-1]
    np.testing.assert_allclose(outlet.mass_frac[:2], [0.1, 0.9],
                               rtol=SOLVE_RTOL)
    assert outlet.temp == 298.15 and outlet.pres == 101325
    # Ideal mixing of the solid volumes of the two powders.
    density = 1.0 / (0.1 / SOLID_DENSITY_A
                     + 0.9 / SOLID_DENSITY_B)  # [kg/m**3]
    assert outlet.vol_flow == pytest.approx(total / density,
                                            rel=SOLVE_RTOL)


def test_transient_follows_the_matrix_exponential(path):
    blender = _blender(path)
    times = np.array([0.0, 0.5, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0])  # [s]

    time, states = blender.solve_unit(time_grid=times)

    np.testing.assert_array_equal(time, times)
    assert states.shape == (times.size, NUM_COMPARTMENTS, 5)
    cases = ((0, API_FORWARD, API_BACKWARD, API_FLOW),
             (1, EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD, EXCIPIENT_FLOW))
    for species, forward, backward, flow in cases:
        matrix = _chain_matrix(forward, backward, NUM_COMPARTMENTS)
        feed = np.zeros(NUM_COMPARTMENTS)  # [kg/s]
        feed[0] = flow
        for row, instant in enumerate(times[1:], start=1):
            expected = _filled_from_empty(matrix, feed, instant)  # [kg]
            np.testing.assert_allclose(
                states[row, :, species], expected, rtol=0.0,
                atol=SOLVE_RTOL * expected.max())
            assert blender.result.mass_flow[row] > 0
    # The outlet flow is the forward rate times the last compartment.
    last = states[-1, -1, :2]  # [kg]
    assert blender.result.mass_flow[-1] == pytest.approx(
        API_FORWARD * last[0] + EXCIPIENT_FORWARD * last[1],
        rel=SOLVE_RTOL)


def test_one_compartment_fills_exponentially(path):
    blender = _blender(path, num_compartments=1)
    times = np.array([0.0, 0.2, 1.0, 4.0])  # [s]

    blender.solve_unit(time_grid=times)

    # dm/dt = F_in - F_f m from m = 0.
    for species, forward, flow in ((0, API_FORWARD, API_FLOW),
                                   (1, EXCIPIENT_FORWARD, EXCIPIENT_FLOW)):
        expected = flow / forward * (1.0 - np.exp(-forward * times))  # [kg]
        np.testing.assert_allclose(blender.result.holdup[:, species],
                                   expected, rtol=0.0,
                                   atol=SOLVE_RTOL * expected.max())


def _two_dimensional_matrix(forward, backward, radial, num_axial,
                            num_radial):
    """Write the two-dimensional balances of the sources for one species.

    Parameters
    ----------
    forward : float
        Rate towards the outlet [1/s].
    backward : float
        Rate towards the inlet [1/s].
    radial : float
        Exchange rate between radial neighbours [1/s].
    num_axial : int
        Number of axial compartments [-].
    num_radial : int
        Number of radial compartments [-], which form a ring.

    Returns
    -------
    numpy.ndarray
        Matrix [1/s] of Eq. A18 of Su et al. (2017) on compartments
        ordered axial position by axial position, with the axial boundary
        terms of ``_chain_matrix``.
    """
    size = num_axial * num_radial
    matrix = np.zeros((size, size))  # [1/s]
    for axial in range(num_axial):
        for around in range(num_radial):
            row = axial * num_radial + around
            matrix[row, row] -= forward
            if axial > 0:
                matrix[row, row] -= backward
                matrix[row, row - num_radial] += forward
            if axial < num_axial - 1:
                matrix[row, row + num_radial] += backward
            for neighbour in ((around - 1) % num_radial,
                              (around + 1) % num_radial):
                matrix[row, row] -= radial
                matrix[row, axial * num_radial + neighbour] += radial

    return matrix


def test_chain_equals_the_two_dimensional_model_of_the_sources(path):
    blender = _blender(path)
    times = np.array([0.0, 3.0, 12.0, 30.0, 70.0])  # [s]

    _, states = blender.solve_unit(time_grid=times)

    cases = ((0, API_FORWARD, API_BACKWARD, API_RADIAL_PER_RPM, API_FLOW),
             (1, EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD,
              EXCIPIENT_RADIAL_PER_RPM, EXCIPIENT_FLOW))
    for species, forward, backward, radial_per_rpm, flow in cases:
        matrix = _two_dimensional_matrix(
            forward, backward, radial_per_rpm * SPEED_RPM, NUM_COMPARTMENTS,
            RADIAL_COMPARTMENTS)
        # The feed is spread evenly over the first axial position.
        feed = np.zeros(matrix.shape[0])  # [kg/s]
        feed[:RADIAL_COMPARTMENTS] = flow / RADIAL_COMPARTMENTS
        for row, instant in enumerate(times[1:], start=1):
            grid = _filled_from_empty(matrix, feed, instant).reshape(
                NUM_COMPARTMENTS, RADIAL_COMPARTMENTS)  # [kg]
            # The radial compartments of an axial position stay equal.
            assert np.ptp(grid, axis=1).max() <= ALGEBRAIC_RTOL * grid.max()
            np.testing.assert_allclose(
                states[row, :, species], grid.sum(axis=1), rtol=0.0,
                atol=SOLVE_RTOL * grid.sum(axis=1).max())


def test_mass_fed_is_held_or_delivered(path):
    blender = _blender(path)
    times = np.linspace(0.0, 60.0, 1201)  # [s], every 0.05 s

    blender.solve_unit(time_grid=times)

    result = blender.result
    delivered = np.sum(0.5 * (result.mass_flow[1:] + result.mass_flow[:-1])
                       * np.diff(times))  # [kg], trapezoid rule
    fed = (API_FLOW + EXCIPIENT_FLOW) * times[-1]  # [kg]
    # Start-up: a good part of what was fed is still in the blender.
    assert result.holdup[-1].sum() > 0.3 * fed
    assert result.holdup[-1].sum() + delivered == pytest.approx(
        fed, rel=SOLVE_RTOL)


def test_empty_blender_discharges_the_faster_powder_first(path):
    blender = _blender(path)

    blender.solve_unit(time_grid=np.array([0.0, 1.0, 200.0]))

    result = blender.result
    # No flow yet: the profile reports the composition of the feed.
    assert result.mass_flow[0] == 0.0
    np.testing.assert_allclose(result.mass_frac[0, :2], [0.1, 0.9],
                               rtol=ALGEBRAIC_RTOL)
    # The API moves faster, so the first powder out is mostly API, by the
    # exact solution of the two chains.
    flows = []
    for forward, backward, flow in (
            (API_FORWARD, API_BACKWARD, API_FLOW),
            (EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD, EXCIPIENT_FLOW)):
        feed = np.zeros(NUM_COMPARTMENTS)  # [kg/s]
        feed[0] = flow
        matrix = _chain_matrix(forward, backward, NUM_COMPARTMENTS)
        flows.append(forward * _filled_from_empty(matrix, feed, 1.0)[-1])
    early = flows[0] / (flows[0] + flows[1])  # [-]
    assert early > 0.95
    assert result.mass_frac[1, 0] == pytest.approx(early, rel=1e-4)
    assert result.mass_frac[2, 0] == pytest.approx(0.1, rel=SOLVE_RTOL)


def test_outlet_stream_carries_the_final_flow_and_composition(path):
    blender = _blender(path)
    # At 5 s the outlet carries 1.3 % of the feed flow and is 88 % API.
    early_time = 5.0  # [s]

    blender.solve_unit(time_grid=np.array([0.0, early_time]))

    flows = []  # [kg/s], exact outlet flow of A and of B
    for forward, backward, flow in (
            (API_FORWARD, API_BACKWARD, API_FLOW),
            (EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD, EXCIPIENT_FLOW)):
        feed = np.zeros(NUM_COMPARTMENTS)  # [kg/s]
        feed[0] = flow
        matrix = _chain_matrix(forward, backward, NUM_COMPARTMENTS)
        flows.append(
            forward * _filled_from_empty(matrix, feed, early_time)[-1])
    outlet = blender.Outlet
    np.testing.assert_allclose(outlet.mass_flow, sum(flows),
                               rtol=SOLVE_RTOL, atol=0.0)
    np.testing.assert_allclose(outlet.mass_frac[0], flows[0] / sum(flows),
                               rtol=SOLVE_RTOL, atol=0.0)
    # Far from the composition of the feed that the first report carries.
    assert outlet.mass_frac[0] > 0.85
    np.testing.assert_array_equal(outlet.mass_frac[:2],
                                  blender.result.mass_frac[-1, :2])
    # The species that are not fed stay out of the blender, and the stream
    # stores them at the zero sentinel of a phase.
    np.testing.assert_array_equal(blender.result.mass_frac[-1, 2:], 0.0)
    np.testing.assert_array_equal(outlet.mass_frac[2:], ZERO_SENTINEL)


def test_jacobian_is_the_derivative_of_the_balances(path):
    blender = _blender(path, num_compartments=3)
    forward, backward = blender._rates()  # [1/s]
    feed = blender._feeds()[0]  # [kg/s]
    size = 3 * feed.size  # [-], number of states

    jacobian = blender._jacobian(forward, backward)  # [1/s]

    # The balances are linear in the masses, so the response to 1 kg in
    # one state, less the response of the empty blender, is one column.
    empty = blender.unit_model(0.0, np.zeros(size), forward, backward, feed)
    expected = np.empty((size, size))  # [1/s]
    for state in range(size):
        unit_mass = np.zeros(size)  # [kg]
        unit_mass[state] = 1.0
        expected[:, state] = blender.unit_model(
            0.0, unit_mass, forward, backward, feed) - empty
    assert np.count_nonzero(expected) > size
    np.testing.assert_allclose(jacobian, expected, rtol=ALGEBRAIC_RTOL,
                               atol=0.0)


def test_common_rates_keep_the_feed_composition(path):
    # Powders that move at the same rates leave in the ratio they enter.
    blender = ContinuousBlender(4, AxialRate(0.2, 0.1), AxialRate(0.05),
                                blender_speed=SPEED_RPM / SECONDS_PER_MINUTE)
    blender.Inlets = _streams(path)

    blender.solve_unit(time_grid=np.array([0.0, 0.3, 1.0, 3.0, 10.0]))

    result = blender.result
    assert np.all(result.mass_flow[1:] > 0)
    np.testing.assert_allclose(
        result.mass_frac[:, :2], np.tile([0.1, 0.9], (5, 1)),
        rtol=ALGEBRAIC_RTOL)


def test_blender_speed_changes_the_holdup_not_the_steady_outlet(path):
    slow = _blender(path, speed_rpm=SLOW_SPEED_RPM)

    slow.solve_unit(runtime=SETTLED)

    # Rates by hand at 200 rpm: 5e-3 * 200 + 0.1 and 6e-4 * 200 for the API,
    # 2.5e-3 * 200 + 0.098 and 1.3e-3 * 200 for the excipient.
    api = _steady_chain(1.1, 0.12, API_FLOW, NUM_COMPARTMENTS)  # [kg]
    excipient = _steady_chain(0.598, 0.26, EXCIPIENT_FLOW,
                              NUM_COMPARTMENTS)  # [kg]
    assert slow.result.holdup[-1, :2] == pytest.approx(
        [api.sum(), excipient.sum()], rel=SOLVE_RTOL)
    fast = _steady_chain(API_FORWARD, API_BACKWARD, API_FLOW,
                         NUM_COMPARTMENTS)  # [kg]
    assert api.sum() > 1.2 * fast.sum()
    assert slow.result.mass_flow[-1] == pytest.approx(
        API_FLOW + EXCIPIENT_FLOW, rel=SOLVE_RTOL)
    assert slow.result.mass_frac[-1, :2] == pytest.approx([0.1, 0.9],
                                                          rel=SOLVE_RTOL)


def test_solve_continues_from_the_previous_holdup(path):
    split = _blender(path)
    split.solve_unit(runtime=20.0)
    time, _ = split.solve_unit(runtime=30.0)
    whole = _blender(path)
    whole.solve_unit(runtime=50.0)

    assert time[0] == 20.0 and time[-1] == 50.0
    assert split.elapsed_time == 50.0
    np.testing.assert_allclose(
        split.compartment_mass[:, :2], whole.compartment_mass[:, :2],
        rtol=0.0, atol=SOLVE_RTOL * whole.compartment_mass.max())
    # A time grid may not start before the elapsed time.
    with pytest.raises(PharmaPyValueError, match='elapsed time of the '
                       'blender'):
        split.solve_unit(time_grid=[10.0, 60.0])


def test_feeds_and_speed_can_change_between_solves(path):
    blender = _blender(path)
    blender.solve_unit(runtime=SETTLED)
    held = blender.compartment_mass.copy()  # [kg]

    blender.Inlets = _streams(path, excipient_flow=0.5 * EXCIPIENT_FLOW)
    blender.blender_speed = SLOW_SPEED_RPM / SECONDS_PER_MINUTE

    # New feeds keep the holdup; the blender then settles to the new state.
    np.testing.assert_array_equal(blender.compartment_mass, held)
    blender.solve_unit(runtime=SETTLED)
    api = _steady_chain(1.1, 0.12, API_FLOW, NUM_COMPARTMENTS)  # [kg]
    excipient = _steady_chain(0.598, 0.26, 0.5 * EXCIPIENT_FLOW,
                              NUM_COMPARTMENTS)  # [kg]
    np.testing.assert_allclose(blender.compartment_mass[:, 0], api,
                               rtol=SOLVE_RTOL)
    np.testing.assert_allclose(blender.compartment_mass[:, 1], excipient,
                               rtol=SOLVE_RTOL)
    # 1 kg/h of API in 5.5 kg/h.
    assert blender.result.mass_frac[-1, 0] == pytest.approx(
        1.0 / 5.5, rel=SOLVE_RTOL)


def test_steady_start_holds_the_geometric_series(path):
    blender = _blender(path, initial_holdup='steady_state')
    times = np.array([0.0, 30.0, 200.0])  # [s]

    time, states = blender.solve_unit(time_grid=times)

    api = _steady_chain(API_FORWARD, API_BACKWARD, API_FLOW,
                        NUM_COMPARTMENTS)  # [kg]
    excipient = _steady_chain(EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD,
                              EXCIPIENT_FLOW, NUM_COMPARTMENTS)  # [kg]
    # The start is a linear solve, exact but for its rounding.
    np.testing.assert_allclose(states[0, :, 0], api, rtol=1e-10)
    np.testing.assert_allclose(states[0, :, 1], excipient, rtol=1e-10)
    # A stream replaces a zero fraction by the machine epsilon, so the
    # species that are not fed hold some 1e-18 kg.
    assert np.all(np.abs(states[0, :, 2:]) < 1e-15)
    # Nothing changes afterwards, and the outlet is the combined feed from
    # the first report on.
    for row in (1, 2):
        np.testing.assert_allclose(states[row, :, 0], api, rtol=SOLVE_RTOL)
        np.testing.assert_allclose(states[row, :, 1], excipient,
                                   rtol=SOLVE_RTOL)
    np.testing.assert_allclose(blender.result.mass_flow,
                               API_FLOW + EXCIPIENT_FLOW, rtol=SOLVE_RTOL)
    np.testing.assert_allclose(blender.result.mass_frac[:, :2],
                               np.tile([0.1, 0.9], (3, 1)), rtol=SOLVE_RTOL)


def test_steady_start_applies_to_the_first_solve_only(path):
    blender = _blender(path, initial_holdup='steady_state')
    # Invalid arguments do not use up the steady start.
    with pytest.raises(PharmaPyValueError):
        blender.solve_unit(runtime=-1.0)
    np.testing.assert_array_equal(blender.compartment_mass, 0.0)

    blender.solve_unit(runtime=0.0)
    steady = _steady_chain(EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD,
                           EXCIPIENT_FLOW, NUM_COMPARTMENTS)  # [kg]
    np.testing.assert_allclose(blender.compartment_mass[:, 1], steady,
                               rtol=1e-10)

    # With the excipient halved, the next solve starts from that holdup,
    # not from the steady state of the new feed. Exact: the holdup decays
    # by the matrix exponential while the new feed fills in.
    blender.Inlets = _streams(path, excipient_flow=0.5 * EXCIPIENT_FLOW)
    elapsed = 5.0  # [s]
    blender.solve_unit(runtime=elapsed)

    matrix = _chain_matrix(EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD,
                           NUM_COMPARTMENTS)
    feed = np.zeros(NUM_COMPARTMENTS)  # [kg/s]
    feed[0] = 0.5 * EXCIPIENT_FLOW
    expected = expm(matrix * elapsed) @ steady \
        + _filled_from_empty(matrix, feed, elapsed)  # [kg]
    np.testing.assert_allclose(blender.compartment_mass[:, 1], expected,
                               rtol=SOLVE_RTOL)
    # Far from the new steady state, which is half the old one.
    assert blender.compartment_mass[0, 1] < 0.75 * steady[0]
    assert blender.compartment_mass[-1, 1] > 0.9 * steady[-1]


def test_steady_start_follows_the_blender_speed_of_the_first_solve(path):
    blender = _blender(path, initial_holdup='steady_state')
    blender.blender_speed = SLOW_SPEED_RPM / SECONDS_PER_MINUTE

    blender.solve_unit(runtime=0.0)

    # Rates at 200 rpm, by hand.
    api = _steady_chain(1.1, 0.12, API_FLOW, NUM_COMPARTMENTS)  # [kg]
    excipient = _steady_chain(0.598, 0.26, EXCIPIENT_FLOW,
                              NUM_COMPARTMENTS)  # [kg]
    np.testing.assert_allclose(blender.compartment_mass[:, 0], api,
                               rtol=1e-10)
    np.testing.assert_allclose(blender.compartment_mass[:, 1], excipient,
                               rtol=1e-10)


@pytest.mark.parametrize('holdup', ['full', 'Empty', 'steady', None, 1])
def test_initial_holdup_must_be_a_known_choice(holdup):
    with pytest.raises(PharmaPyValueError,
                       match="'initial_holdup' must be one of"):
        ContinuousBlender(NUM_COMPARTMENTS, *_rates(), blender_speed=1.0,
                          initial_holdup=holdup)


@pytest.mark.parametrize('failure', ['negative_flow', 'integration'])
def test_failed_continuation_preserves_the_last_solve(path, failure):
    """Force BDF below the time spacing after a step in the feed."""
    flow = 0.001  # [kg/s], 1 g/s with a one-second residence time
    blender = ContinuousBlender(
        1, AxialRate(0.0, 1.0), AxialRate(0.0), blender_speed=0.0,
        initial_holdup='steady_state')
    stream = _streams(path, api_flow=flow)[0]
    blender.Inlets = stream
    # At this origin, a double's spacing exceeds the initial step BDF
    # needs to resolve a doubling of the feed at default tolerances.
    origin = 1e12 if failure == 'integration' else 1.0  # [s]
    blender.solve_unit(runtime=origin)
    result, outlet, outputs = blender.result, blender.Outlet, blender.outputs
    held = blender.compartment_mass.copy()  # [kg]
    if failure == 'integration':
        stream.updatePhase(mass_flow=2 * flow)
        with pytest.raises(RuntimeError, match='blender integration failed'):
            blender.solve_unit(runtime=2.0)
    else:
        stream.updatePhase(mass_flow=-flow)
        with pytest.raises(PharmaPyValueError, match='mass_flow of an inlet'):
            blender.solve_unit(runtime=1.0)
    assert blender.elapsed_time == origin
    assert blender.result is result and blender.outputs is outputs
    assert blender.Outlet is outlet
    np.testing.assert_array_equal(blender.compartment_mass, held)


def test_stopped_feeds_empty_the_blender(path):
    """Check the exponential washout and the downstream zero-flow rows."""
    blender = _blender(path)
    blender.solve_unit(runtime=SETTLED)
    held = blender.compartment_mass.copy()  # [kg]

    blender.Inlets = _streams(path, api_flow=0.0, excipient_flow=0.0)
    washout = 300.0  # [s], over 32 decay times of the slowest mode
    time, states = blender.solve_unit(
        time_grid=[SETTLED, SETTLED + 15.0, SETTLED + washout])

    # Without feed dm/dt = matrix @ m, so m = expm(matrix * time) @ m_0.
    for species, forward, backward in (
            (0, API_FORWARD, API_BACKWARD),
            (1, EXCIPIENT_FORWARD, EXCIPIENT_BACKWARD)):
        matrix = _chain_matrix(forward, backward, NUM_COMPARTMENTS)
        expected = expm(matrix * 15.0) @ held[:, species]  # [kg]
        np.testing.assert_allclose(states[1, :, species], expected,
                                   rtol=0.0, atol=SOLVE_RTOL * held.max())
    # The faster API has left; what still flows out is leaner in it.
    assert 0 < blender.result.mass_frac[1, 0] < 0.01
    assert np.all(states >= 0)
    assert np.all(blender.result.mass_flow >= 0)
    assert np.all(blender.compartment_mass >= 0)
    assert np.all(np.isfinite(blender.result.mass_frac))
    np.testing.assert_allclose(blender.result.mass_frac.sum(axis=1), 1.0,
                               rtol=ALGEBRAIC_RTOL)
    assert blender.Outlet.mass_flow == 0
    np.testing.assert_array_equal(states[-1], 0.0)
    np.testing.assert_allclose(blender.result.mass_frac[-1],
                               held.sum(axis=0) / held.sum(),
                               rtol=ALGEBRAIC_RTOL)
    second = _blender(path)
    second.solve_unit(runtime=SETTLED)
    second.Inlets = blender.Outlet
    second.solve_unit(runtime=washout)
    assert np.all(np.isfinite(second.result.mass_frac))
    assert second.result.holdup[-1].sum() < second.result.holdup[0].sum()


def test_large_negative_inventory_is_not_clipped(path):
    """A full second of missing feed exceeds the solver's mass resolution."""
    blender = _blender(path, num_compartments=1)
    forward, backward = blender._rates()  # [1/s]
    breaks = np.array([0.0, 1.0])  # [s], one second of washout
    feeds = np.zeros((2, len(forward)))  # [kg/s]
    initial = np.zeros_like(forward)  # [kg], deliberately invalid inventory
    initial[0] = -API_FLOW * breaks[-1]
    with pytest.raises(RuntimeError, match='negative compartment mass'):
        blender._integrate(breaks, feeds, initial, None, forward, backward,
                           SOLVE_RTOL, SOLVER_ATOL)


def test_species_feeds_add_up_over_the_inlets(path):
    # One inlet is a mixture of A and C, the other is pure B.
    mixture = SolidStream(path, mass_flow=2.0e-3,
                          mass_frac=[0.25, 0.0, 0.75, 0.0, 0.0])
    excipient = SolidStream(path, mass_flow=6.0e-3,
                            mass_frac=[0.0, 1.0, 0.0, 0.0, 0.0])
    blender = ContinuousBlender(3, *_rates(),
                                blender_speed=SPEED_RPM / SECONDS_PER_MINUTE)
    blender.Inlets = [mixture, excipient]

    blender.solve_unit(runtime=SETTLED)

    # 0.5 g/s of A, 6 g/s of B and 1.5 g/s of C in 8 g/s.
    assert blender.result.mass_frac[-1, :3] == pytest.approx(
        [0.0625, 0.75, 0.1875], rel=SOLVE_RTOL)
    carried = _steady_chain(C_FORWARD, C_BACKWARD, 1.5e-3, 3)  # [kg]
    np.testing.assert_allclose(blender.compartment_mass[:, 2], carried,
                               rtol=SOLVE_RTOL)


def test_result_reports_species_on_the_last_axis(path):
    blender = _blender(path)

    blender.solve_unit(time_grid=[0.0, 5.0, 30.0])

    result = blender.result
    assert result.compartment_mass.shape == (3, NUM_COMPARTMENTS, 5)
    assert result.holdup.shape == result.mass_frac.shape == (3, 5)
    assert result.mass_flow.shape == (3,)
    np.testing.assert_allclose(result.holdup,
                               result.compartment_mass.sum(axis=1),
                               rtol=ALGEBRAIC_RTOL)
    by_species = result.retrieve_state('holdup')
    assert list(by_species) == ['A', 'B', 'C', 'D', 'solvent']
    np.testing.assert_array_equal(by_species['B'], result.holdup[:, 1])
    assert 'compartment_mass' in repr(result)


def test_outlet_carries_the_profiles_of_the_solve(path):
    blender = _blender(path)
    times = np.array([0.0, 2.0, 5.0, 40.0])  # [s]

    blender.solve_unit(time_grid=times)

    outlet = blender.Outlet
    result = blender.result
    np.testing.assert_array_equal(outlet.time_upstream, times)
    mass_flow = outlet.y_inlet['mass_flow']  # [kg/s]
    mass_frac = outlet.y_inlet['mass_frac']  # [-]
    np.testing.assert_array_equal(mass_flow, result.mass_flow)
    np.testing.assert_array_equal(mass_frac, result.mass_frac)
    assert mass_flow.shape == (4,)
    assert mass_frac.shape == (4, 5)
    # The flow rises and the API fraction falls during start-up, so the
    # rows cannot be mixed up.
    assert np.all(np.diff(mass_flow) > 0)
    assert mass_frac[1, 0] > 0.9 > mass_frac[2, 0] > 0.5 > mass_frac[3, 0]
    assert outlet.y_upstream is outlet.y_inlet
    # The profiles are copies: the result cannot be changed through them.
    mass_flow[:] = -1.0
    mass_frac[:] = -1.0
    outlet.time_upstream[:] = -1.0
    assert np.all(result.mass_flow >= 0)
    assert np.all(result.mass_frac >= 0)
    assert result.time[-1] == 40.0


def test_zero_runtime_reports_the_current_state(path):
    blender = _blender(path)
    blender.solve_unit(runtime=12.0)
    held = blender.compartment_mass.copy()  # [kg]

    time, states = blender.solve_unit(runtime=0.0)

    np.testing.assert_array_equal(time, [12.0])
    np.testing.assert_array_equal(states[0], held)
    assert blender.elapsed_time == 12.0
    assert blender.Outlet.mass_flow == blender.result.mass_flow[0] > 0


@pytest.mark.parametrize('count', [0, -3, 2.5, '10', True, None])
def test_number_of_compartments_must_be_a_positive_integer(count):
    with pytest.raises(PharmaPyValueError, match='num_compartments'):
        ContinuousBlender(count, *_rates(), blender_speed=4.0)


def test_rates_must_be_axial_rates():
    forward, backward = _rates()

    with pytest.raises(PharmaPyTypeError, match='forward_rate'):
        ContinuousBlender(10, 1.35, backward, blender_speed=4.0)
    with pytest.raises(PharmaPyTypeError, match='backward_rate'):
        ContinuousBlender(10, forward, [0.15], blender_speed=4.0)


@pytest.mark.parametrize('speed', [-1.0, float('nan'), float('inf'), 'fast'])
def test_blender_speed_must_be_finite_and_not_negative(path, speed):
    with pytest.raises(PharmaPyValueError, match='blender_speed'):
        ContinuousBlender(10, *_rates(), blender_speed=speed)
    blender = _blender(path)
    with pytest.raises(PharmaPyValueError, match='blender_speed'):
        blender.blender_speed = speed
    assert blender.blender_speed == SPEED_RPM / SECONDS_PER_MINUTE


def test_inlets_must_be_solid_streams(path):
    blender = ContinuousBlender(10, *_rates(), blender_speed=4.0)
    powder = SolidPhase(path, mass=1.0, mass_frac=[1.0, 0.0, 0.0, 0.0, 0.0])
    liquid = LiquidStream(path, mass_flow=1e-3,
                          mass_frac=[0.0, 0.0, 0.0, 0.0, 1.0])

    with pytest.raises(PharmaPyTypeError, match='SolidPhase'):
        blender.Inlets = powder
    with pytest.raises(PharmaPyTypeError, match='LiquidStream'):
        blender.Inlets = [_streams(path)[0], liquid]
    with pytest.raises(PharmaPyValueError, match='at least one'):
        blender.Inlets = []
    assert blender.Inlets is None
    # One stream alone is accepted without a list.
    blender.Inlets = _streams(path)[0]
    assert len(blender.Inlets) == 1


@pytest.mark.parametrize('flow', [-1e-3, float('nan'), float('inf')])
def test_inlet_flows_must_be_finite_and_not_negative(path, flow):
    blender = ContinuousBlender(10, *_rates(), blender_speed=4.0)

    with pytest.raises(PharmaPyValueError, match='mass_flow of an inlet'):
        blender.Inlets = _streams(path, excipient_flow=flow)
    assert blender.Inlets is None


@pytest.mark.parametrize('conditions', [{'temp': 310.0}, {'pres': 2.0e5}])
def test_inlets_must_share_temperature_and_pressure(path, conditions):
    blender = ContinuousBlender(10, *_rates(), blender_speed=4.0)
    warm = SolidStream(path, mass_flow=EXCIPIENT_FLOW,
                       mass_frac=[0.0, 1.0, 0.0, 0.0, 0.0], **conditions)

    with pytest.raises(PharmaPyNonImplementedError, match='energy balance'):
        blender.Inlets = [_streams(path)[0], warm]
    assert blender.Inlets is None


def test_inlet_with_a_size_distribution_is_refused(path):
    blender = ContinuousBlender(10, *_rates(), blender_speed=4.0)
    sizes = np.linspace(10.0, 200.0, 20)  # [um]
    sized = SolidStream(
        path, mass_frac=[1.0, 0.0, 0.0, 0.0, 0.0],
        distrib=np.exp(-(sizes - 100.0) ** 2 / 800.0),  # [#/um/s]
        x_distrib=sizes, kv=0.5)

    with pytest.raises(PharmaPyNonImplementedError,
                       match='size distribution'):
        blender.Inlets = [sized, _streams(path)[1]]
    assert blender.Inlets is None


def test_inlets_must_share_their_species(path, data_path):
    # A database with the four species A, B, C and solv.
    other_path = str(data_path['integration'] / 'pfr_test_pure_comp.json')
    other = SolidStream(other_path, mass_flow=EXCIPIENT_FLOW,
                        mass_frac=[0.0, 1.0, 0.0, 0.0])
    blender = ContinuousBlender(10, AxialRate(0.3, 0.1), AxialRate(0.05),
                                blender_speed=4.0)

    with pytest.raises(PharmaPyValueError, match='share their species'):
        blender.Inlets = [_streams(path)[0], other]
    assert blender.Inlets is None

    blender.Inlets = _streams(path)
    feeds = blender.Inlets
    with pytest.raises(PharmaPyValueError, match='keep the species'):
        blender.Inlets = other
    assert blender.Inlets is feeds
    assert blender.name_species == ['A', 'B', 'C', 'D', 'solvent']


def test_rates_must_match_the_species_of_the_inlets(path):
    short = AxialRate([0.3, 0.15, 0.2], [0.1, 0.098, 0.05])
    blender = ContinuousBlender(10, short, AxialRate(0.05),
                                blender_speed=4.0)

    with pytest.raises(PharmaPyValueError,
                       match="'forward_rate' has 3 values"):
        blender.Inlets = _streams(path)
    # The refused inlets are not kept.
    assert blender.Inlets is None and blender.compartment_mass is None
    with pytest.raises(PharmaPySpecificationError, match='Inlets'):
        blender.solve_unit(runtime=1.0)


def test_refused_inlets_leave_the_previous_ones(path):
    blender = _blender(path)
    feeds = blender.Inlets
    blender.solve_unit(runtime=5.0)
    held = blender.compartment_mass.copy()  # [kg]

    with pytest.raises(PharmaPyValueError, match='mass_flow of an inlet'):
        blender.Inlets = _streams(path, api_flow=-1.0)

    assert blender.Inlets is feeds
    np.testing.assert_array_equal(blender.compartment_mass, held)


@pytest.mark.parametrize('forward, backward, speed, message', [
    # The forward rate vanishes at rest without a constant.
    (AxialRate(0.3), AxialRate(0.05), 0.0, "'forward_rate' must be positive"),
    (AxialRate(0.3, -2.0), AxialRate(0.05), 4.0,
     "'forward_rate' must be positive"),
    (AxialRate(0.3, 0.1), AxialRate(0.05, -1.0), 4.0,
     "'backward_rate' must be zero or positive"),
])
def test_rates_must_be_in_range_at_the_blender_speed(path, forward, backward,
                                                     speed, message):
    blender = ContinuousBlender(10, forward, backward, blender_speed=speed)

    with pytest.raises(PharmaPyValueError, match=message):
        blender.Inlets = _streams(path)


def test_rate_out_of_range_after_a_speed_change_stops_the_solve(path):
    blender = ContinuousBlender(10, AxialRate(0.3), AxialRate(0.05),
                                blender_speed=4.0)
    blender.Inlets = _streams(path)
    blender.solve_unit(runtime=5.0)
    held = blender.compartment_mass.copy()  # [kg]

    blender.blender_speed = 0.0

    with pytest.raises(PharmaPyValueError,
                       match="'forward_rate' must be positive"):
        blender.solve_unit(runtime=5.0)
    np.testing.assert_array_equal(blender.compartment_mass, held)
    assert blender.elapsed_time == 5.0


def test_backward_rate_may_be_zero(path):
    # Without back-mixing every compartment holds feed / forward at steady
    # state.
    blender = ContinuousBlender(3, AxialRate(0.0, 0.5), AxialRate(0.0),
                                blender_speed=4.0)
    blender.Inlets = _streams(path)

    blender.solve_unit(runtime=200.0)

    np.testing.assert_allclose(blender.compartment_mass[:, 1],
                               np.full(3, EXCIPIENT_FLOW / 0.5),
                               rtol=SOLVE_RTOL)


def test_empty_blender_without_feed_has_nothing_to_blend(path):
    blender = ContinuousBlender(10, *_rates(), blender_speed=4.0)
    blender.Inlets = _streams(path, api_flow=0.0, excipient_flow=0.0)

    with pytest.raises(PharmaPySpecificationError,
                       match='nothing to blend'):
        blender.solve_unit(runtime=10.0)


@pytest.mark.parametrize('arguments, message', [
    ({}, 'exactly one'),
    ({'runtime': 5.0, 'time_grid': [0.0, 5.0]}, 'exactly one'),
    ({'runtime': -1.0}, 'runtime'),
    ({'time_grid': [0.0, 5.0, 5.0]}, 'time_grid'),
    ({'runtime': 5.0, 'rtol': 0.0}, 'rtol'),
    ({'runtime': 5.0, 'atol': float('nan')}, 'atol'),
])
def test_invalid_solve_arguments_leave_the_blender_unsolved(path, arguments,
                                                            message):
    blender = _blender(path)

    with pytest.raises(PharmaPyValueError, match=message):
        blender.solve_unit(**arguments)

    assert blender.elapsed_time == 0.0
    assert not hasattr(blender, 'result')
    assert not np.any(blender.compartment_mass)
