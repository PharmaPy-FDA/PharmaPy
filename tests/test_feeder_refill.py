"""Refill cycle of ``PharmaPy.Feeders.LossInWeightFeeder``.

At a constant feed factor the delivered flow does not depend on the hopper
mass, so the whole cycle is solved by hand in ``_hand_cycle``: the
delivered mass in closed form and the times at which the refill switches
by root finding on it. The excipient feeder of Shahab et al. (2026), which
refills at 2.5 kg, checks the varying feed factor against that paper's
Fig. 4 and against its instant refill. Holding the screw speed during a
refill is solved by hand at a constant feed factor too, where it pauses
the start-up of the flow. The powder is the two-species charge of
``test_feeder_unit.py``. Runs on SciPy, without Assimulo, in well under a
second per test.
"""

import json

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.optimize import brentq

from PharmaPy.Errors import PharmaPyTypeError, PharmaPyValueError
from PharmaPy.Feeders import FeedFactor, LossInWeightFeeder
from PharmaPy.Phases import SolidPhase
from PharmaPy.SimExec import SimulationExec

pytestmark = pytest.mark.unit

STANDARD_GRAVITY = 9.80665  # [m/s**2], a defined value
SECONDS_PER_HOUR = 3600.0  # [s/h], exact

# The solver runs at a relative tolerance of 1e-8 per step; against the
# hand solution its error over these cycles stays two orders below this.
SOLVER_RTOL = 1e-6  # [-]
# A few double roundings in products and sums.
ALGEBRAIC_RTOL = 1e-12  # [-]

CHARGE_FRACTIONS = [0.1, 0.9, 0.0, 0.0, 0.0]  # [-], mass fractions

# Constant-feed-factor case: a small hopper, so that 260 s hold two refills,
# refilled ten times faster than the screw empties it.
CONSTANT_FEED_FACTOR = 4.4e-4  # [kg/rev]
SETPOINT = 2.0e-3  # [kg/s]
PROPORTIONAL_GAIN = 150.0  # [rev/kg]
INTEGRAL_GAIN = 250.0  # [rev/(kg s)]
CHARGE_MASS = 0.30  # [kg]
START_MASS = 0.10  # [kg]
STOP_MASS = 0.25  # [kg]
REFILL_FLOW = 0.02  # [kg/s]
END_TIME = 260.0  # [s]
# A charge just above the start mass, so that the refill starts during the
# start-up of the flow, where holding the screw speed shows.
EARLY_REFILL_CHARGE = 0.105  # [kg]

# Excipient feeder of Shahab et al. (2026): Table A.5 in SI with the
# densities in the order of the authors' implementation, that
# implementation's controller gains in SI, and the refill of the paper:
# 2.0 kg added when the 5 kg charge has fallen to 2.5 kg.
SCREW_PITCH_VOLUME = 1.5e-6  # [m**3/rev]
DENSITY_UNSTRESSED = 330.0  # [kg/m**3]
DENSITY_SATURATED = 400.0  # [kg/m**3]
DENSITY_CONSTANT = 200.0  # [Pa]
HOPPER_AREA = 0.07  # [m**2]
PAPER_SETPOINT = 9.0 / SECONDS_PER_HOUR  # [kg/s], 9 kg/h
PAPER_PROPORTIONAL_GAIN = 180.0  # [rev/kg]
PAPER_INTEGRAL_GAIN = 300.0  # [rev/(kg s)]
PAPER_CHARGE_MASS = 5.0  # [kg]
PAPER_START_MASS = 2.5  # [kg]
PAPER_STOP_MASS = 4.5  # [kg]
# The paper refills at once. Assumed flows: one that takes about 10 s, and
# one that takes 0.1 s to stand for the instant refill.
PAPER_REFILL_FLOW = 0.2  # [kg/s]
FAST_REFILL_FLOW = 20.0  # [kg/s]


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


def _constant_feeder(path, mass=CHARGE_MASS, refill_flow=REFILL_FLOW,
                     hold=False):
    """Build a charged, refilled feeder whose feed factor does not vary.

    Parameters
    ----------
    path : str
        Property database.
    mass : float, optional
        Powder mass charged to the hopper [kg].
    refill_flow : float, optional
        Mass flow of the refill [kg/s].
    hold : bool, optional
        Whether the screw speed is held during a refill.

    Returns
    -------
    LossInWeightFeeder
        Feeder with the module's controller and refill masses.
    """
    law = FeedFactor(saturated=CONSTANT_FEED_FACTOR,
                     minimum=CONSTANT_FEED_FACTOR, decay=0.0)
    feeder = LossInWeightFeeder(
        law, SETPOINT, PROPORTIONAL_GAIN, INTEGRAL_GAIN,
        refill_start_mass=START_MASS, refill_stop_mass=STOP_MASS,
        refill_mass_flow=refill_flow, hold_screw_speed_during_refill=hold)
    feeder.Phases = SolidPhase(path, mass=mass, mass_frac=CHARGE_FRACTIONS)

    return feeder


def _delivered(time, flow_start=None):
    """Return the mass the constant-feed-factor feeder has delivered.

    Parameters
    ----------
    time : float or numpy.ndarray
        Time since the start [s].
    flow_start : float, optional
        Mass flow at the start [kg/s]. Default: the flow of a feeder that
        starts with a zero integral term.

    Returns
    -------
    mass_flow : float or numpy.ndarray
        Delivered mass flow [kg/s], with the shape of ``time``.
    delivered : float or numpy.ndarray
        Its time integral [kg].

    Notes
    -----
    The flow approaches the setpoint as a first-order response with
    ``tau = (1 + Kp ff) / (Ki ff)`` from ``F(0) = ff Kp F_set / (1 + Kp
    ff)``; see ``_constant_case`` in ``test_feeder_unit.py``. The hopper
    mass does not enter, so a refill leaves it unchanged.
    """
    loop = 1.0 + PROPORTIONAL_GAIN * CONSTANT_FEED_FACTOR  # [-]
    time_constant = loop / (INTEGRAL_GAIN * CONSTANT_FEED_FACTOR)  # [s]
    if flow_start is None:
        flow_start = (CONSTANT_FEED_FACTOR * PROPORTIONAL_GAIN * SETPOINT
                      / loop)  # [kg/s]

    decay = np.exp(-np.asarray(time) / time_constant)  # [-]
    mass_flow = SETPOINT - (SETPOINT - flow_start) * decay  # [kg/s]
    delivered = SETPOINT * np.asarray(time) - (
        SETPOINT - flow_start) * time_constant * (1 - decay)  # [kg]

    return mass_flow, delivered


def _hand_cycle(time):
    """Solve the refill cycle of the constant-feed-factor feeder by hand.

    Parameters
    ----------
    time : numpy.ndarray
        Times since the start [s], up to ``END_TIME``.

    Returns
    -------
    mass : numpy.ndarray
        Hopper mass [kg], with the shape of ``time``.
    refilled : numpy.ndarray
        Mass added by refills [kg], with the shape of ``time``.
    switches : list of float
        Times at which a refill starts (even entries) or stops (odd
        entries) [s].

    Notes
    -----
    The hopper holds ``CHARGE_MASS + refilled - delivered``. A refill
    starts where that falls to ``START_MASS`` and stops where it rises to
    ``STOP_MASS``; each time is the root of the closed form between the
    previous switch and ``END_TIME``.
    """
    switches = []  # [s]
    refilled_at_switch = [0.0]  # [kg], at the start of each interval
    interval_start = 0.0  # [s]
    refilling = False
    while True:
        refilled_start = refilled_at_switch[-1]  # [kg]

        def distance(instant, refilling=refilling,
                     interval_start=interval_start,
                     refilled_start=refilled_start):
            """Return the hopper mass above the next switching mass [kg]."""
            refill = REFILL_FLOW * (instant - interval_start) * refilling
            mass = CHARGE_MASS + refilled_start + refill - _delivered(
                instant)[1]
            return mass - (STOP_MASS if refilling else START_MASS)

        if distance(interval_start) * distance(END_TIME) > 0:
            break
        switch = brentq(distance, interval_start, END_TIME,
                        xtol=1e-12)  # [s]
        refilled_at_switch.append(refilled_start + REFILL_FLOW * (
            switch - interval_start) * refilling)
        switches.append(switch)
        interval_start = switch
        refilling = not refilling

    time = np.asarray(time, dtype=float)
    interval = np.searchsorted(switches, time, side='right')  # [-]
    starts = np.array([0.0] + switches)[interval]  # [s]
    # Odd intervals, after a refill started, are the refills.
    refilled = np.array(refilled_at_switch)[interval] + REFILL_FLOW * (
        time - starts) * (interval % 2)  # [kg]
    mass = CHARGE_MASS + refilled - _delivered(time)[1]  # [kg]

    return mass, refilled, switches


def _paper_feeder(path, refill_flow=PAPER_REFILL_FLOW, hold=False):
    """Build the charged excipient feeder of Shahab et al. (2026).

    Parameters
    ----------
    path : str
        Property database.
    refill_flow : float, optional
        Mass flow of the refill [kg/s].
    hold : bool, optional
        Whether the screw speed is held during a refill.

    Returns
    -------
    LossInWeightFeeder
        Feeder with the vertical-stress feed factor of Table A.5, refilled
        between 2.5 and 4.5 kg.
    """
    law = FeedFactor.from_vertical_stress(
        screw_pitch_volume=SCREW_PITCH_VOLUME,
        density_unstressed=DENSITY_UNSTRESSED,
        density_saturated=DENSITY_SATURATED,
        density_constant=DENSITY_CONSTANT, hopper_area=HOPPER_AREA)
    feeder = LossInWeightFeeder(
        law, PAPER_SETPOINT, PAPER_PROPORTIONAL_GAIN, PAPER_INTEGRAL_GAIN,
        refill_start_mass=PAPER_START_MASS, refill_stop_mass=PAPER_STOP_MASS,
        refill_mass_flow=refill_flow, hold_screw_speed_during_refill=hold)
    feeder.Phases = SolidPhase(path, mass=PAPER_CHARGE_MASS,
                               mass_frac=CHARGE_FRACTIONS)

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


def _refill_start(result):
    """Return the time at which the first refill of a result starts.

    Parameters
    ----------
    result : DynamicResult
        Feeder result solved with ``runtime``, which reports the times at
        which a refill switches.

    Returns
    -------
    float
        Last reported time before the refilled mass rises [s].
    """
    return result.time[np.argmax(result.refilled_mass > 0) - 1]


def _refill_rows(result):
    """Return the rows at which the only refill of a result runs.

    Parameters
    ----------
    result : DynamicResult
        Feeder result with one completed refill, solved with ``runtime``.

    Returns
    -------
    slice
        Rows from the one at which the refill starts to the one at which
        it stops, both included.
    """
    start = np.argmax(result.refilled_mass > 0) - 1
    stop = np.argmax(result.refilled_mass == result.refilled_mass[-1])

    return slice(start, stop + 1)


def _held_start_up():
    """Solve by hand a refill that holds the screw during the start-up.

    Returns
    -------
    dict
        Times at which the refill starts and stops, ``start`` and ``stop``
        [s], the flow held between them, ``flow`` [kg/s], and
        ``profiles``, a function of the times [s] that returns the mass
        flow [kg/s], the hopper mass [kg] and the refilled mass [kg].

    Notes
    -----
    The ``EARLY_REFILL_CHARGE`` falls to ``START_MASS`` once the screw has
    delivered their difference, during the first-order start-up. The held
    screw then delivers the flow of that instant, so the hopper fills at
    the refill flow less that flow until ``STOP_MASS``. Control resumes
    with a continuous screw speed, so the flow takes up its first-order
    approach to the setpoint from the held value.
    """
    start = brentq(
        lambda instant: _delivered(instant)[1]
        - (EARLY_REFILL_CHARGE - START_MASS), 0.0, 60.0, xtol=1e-12)  # [s]
    flow = float(_delivered(start)[0])  # [kg/s]
    stop = start + (STOP_MASS - START_MASS) / (REFILL_FLOW - flow)  # [s]

    def profiles(time):
        """Return the mass flow [kg/s] and the two masses [kg] at times."""
        time = np.asarray(time, dtype=float)
        before = np.minimum(time, start)  # [s]
        during = np.clip(time - start, 0.0, stop - start)  # [s]
        after = np.maximum(time - stop, 0.0)  # [s]
        resumed_flow, resumed = _delivered(after, flow_start=flow)
        mass_flow = np.where(time <= start, _delivered(before)[0],
                             np.where(time <= stop, flow, resumed_flow))
        refilled = REFILL_FLOW * during  # [kg]
        mass = (EARLY_REFILL_CHARGE - _delivered(before)[1] + refilled
                - flow * during - resumed)  # [kg]
        return mass_flow, mass, refilled

    return {'start': start, 'stop': stop, 'flow': flow, 'profiles': profiles}


def test_refill_cycle_matches_hand_solution(path):
    feeder = _constant_feeder(path)
    # Uneven times [s] in both discharges, both refills and after them.
    time_grid = np.array([0.0, 50.0, 112.0, 150.0, 195.0, 230.0, END_TIME])

    time, states = feeder.solve_unit(time_grid=time_grid)

    mass, refilled, switches = _hand_cycle(time_grid)
    assert len(switches) == 4
    # The grid samples the two refills while they run.
    assert switches[0] < 112.0 < switches[1]
    assert switches[2] < 195.0 < switches[3]
    np.testing.assert_array_equal(time, time_grid)
    assert states.shape == (7, 3)
    result = feeder.result
    np.testing.assert_allclose(result.mass, mass, rtol=SOLVER_RTOL)
    # The absolute tolerance covers the zeros before the first refill.
    np.testing.assert_allclose(result.refilled_mass, refilled,
                               rtol=SOLVER_RTOL, atol=1e-12)
    np.testing.assert_array_equal(result.refilled_mass[:2], [0.0, 0.0])
    np.testing.assert_allclose(result.mass_flow, _delivered(time_grid)[0],
                               rtol=SOLVER_RTOL)
    assert feeder.refilled_mass == result.refilled_mass[-1]
    assert feeder.refilling is False


def test_switch_times_are_reported_once(path):
    feeder = _constant_feeder(path)

    time, states = feeder.solve_unit(runtime=END_TIME)

    switches = _hand_cycle(np.array([END_TIME]))[2]
    assert np.all(np.diff(time) > 0)
    for index, switch in enumerate(switches):
        row = np.argmin(np.abs(time - switch))
        assert time[row] == pytest.approx(switch, rel=SOLVER_RTOL)
        # A refill starts at even switches and stops at odd ones.
        assert states[row, 0] == pytest.approx(
            STOP_MASS if index % 2 else START_MASS, rel=SOLVER_RTOL)
    assert states[:, 0].min() == pytest.approx(START_MASS, rel=SOLVER_RTOL)
    after_first = time > switches[0]
    assert states[after_first, 0].max() == pytest.approx(STOP_MASS,
                                                         rel=SOLVER_RTOL)


def test_refill_between_two_reporting_times_is_solved(path):
    feeder = _constant_feeder(path)
    # Times [s] that skip both refills, which last about 8 s each.
    time_grid = np.array([0.0, 50.0, 150.0, END_TIME])

    time, states = feeder.solve_unit(time_grid=time_grid)

    mass, refilled, switches = _hand_cycle(time_grid)
    assert switches[0] > 50.0 and switches[1] < 150.0 < switches[2]
    np.testing.assert_array_equal(time, time_grid)
    assert states.shape == (4, 3)
    np.testing.assert_allclose(states[:, 0], mass, rtol=SOLVER_RTOL)
    np.testing.assert_allclose(states[:, 2], refilled, rtol=SOLVER_RTOL,
                               atol=1e-12)


def test_paper_refill_starts_and_slows_the_screw_as_in_fig_4(path):
    """Fig. 4 of Shahab et al. (2026): the first refill of the excipient.

    Discharging 2.5 kg at 9 kg/h takes 1000 s, and the start-up delivers
    5.6 s of flow less (one time constant of 6.2 s times the 90 % of the
    setpoint missing at the start), so the hopper reaches 2.5 kg just
    after 1005 s; the authors' implementation refills at about 1005 s.
    """
    feeder = _paper_feeder(path)

    feeder.solve_unit(runtime=1100.0)

    result = feeder.result
    refill_start = _refill_start(result)  # [s]
    # The slow fall of the feed factor adds under a second.
    assert 1005.5 < refill_start < 1006.5
    assert result.mass.min() == pytest.approx(PAPER_START_MASS,
                                              rel=SOLVER_RTOL)
    after = result.time > refill_start
    assert result.mass[after].max() == pytest.approx(PAPER_STOP_MASS,
                                                     rel=SOLVER_RTOL)
    # 85 s after the refill the screw tracks the fuller hopper, more
    # slowly than before the refill.
    final_mass = result.mass[-1]  # [kg]
    assert 4.25 < final_mass < 4.35
    assert result.mass_flow[-1] == pytest.approx(PAPER_SETPOINT, rel=1e-3)
    assert result.screw_speed[-1] == pytest.approx(
        PAPER_SETPOINT / _paper_feed_factor(final_mass), rel=1e-3)
    before = np.argmax(result.refilled_mass > 0) - 1
    assert result.screw_speed[-1] < 0.985 * result.screw_speed[before]


def test_fast_refill_approaches_the_instant_refill_of_the_paper(path):
    """A 0.1 s refill adds 2.0 kg and bumps the flow as a jump would.

    Raising the feed factor from ``ff1`` to ``ff2`` at once, with the
    integral term unchanged and the flow at the setpoint, changes the flow
    by the factor ``ff2 / ff1 * (1 + Kp ff1) / (1 + Kp ff2)``: 2.1 % above
    the setpoint here, where the authors' implementation shows 2.2 %.
    """
    feeder = _paper_feeder(path, refill_flow=FAST_REFILL_FLOW)

    feeder.solve_unit(runtime=1100.0)

    result = feeder.result
    # The screw delivers 0.25 g during the refill, 1.3e-4 of the 2.0 kg.
    assert result.refilled_mass[-1] == pytest.approx(
        PAPER_STOP_MASS - PAPER_START_MASS, rel=1e-3)
    before = _paper_feed_factor(PAPER_START_MASS)  # [kg/rev]
    after = _paper_feed_factor(PAPER_STOP_MASS)  # [kg/rev]
    jump = after / before * (1 + PAPER_PROPORTIONAL_GAIN * before) / (
        1 + PAPER_PROPORTIONAL_GAIN * after) - 1  # [-]
    assert jump == pytest.approx(0.021, abs=1e-3)
    excursion = result.mass_flow.max() / PAPER_SETPOINT - 1  # [-]
    # The integral term acts for 0.1 s of the 6 s time constant, and the
    # flow is 0.03 % under the setpoint when the refill starts.
    assert excursion == pytest.approx(jump, rel=0.05)

    # A refill of 10 s bumps the flow less.
    slow = _paper_feeder(path)
    slow.solve_unit(runtime=1100.0)
    slow_excursion = slow.result.mass_flow.max() / PAPER_SETPOINT - 1  # [-]
    assert 0.0 < slow_excursion < 0.6 * excursion


def test_balances_hold_through_a_refill(path):
    """Hopper mass and integral term follow from the flows in and out.

    The charge plus the refilled mass less the hopper mass is the time
    integral of the delivered flow, and the integral term is ``Ki`` times
    the integral of ``F_set - F``.
    """
    feeder = _paper_feeder(path)
    runtime = 1100.0  # [s], through the first refill
    step = 0.05  # [s]
    time_grid = np.linspace(0.0, runtime, round(runtime / step) + 1)

    feeder.solve_unit(time_grid=time_grid)

    result = feeder.result
    assert result.refilled_mass[-1] > PAPER_STOP_MASS - PAPER_START_MASS
    delivered = (PAPER_CHARGE_MASS + result.refilled_mass[-1]
                 - result.mass[-1])  # [kg]
    # Trapezoid error on the start-up and on the refill bump, each
    # step**2 / 12 times a flow change over a time constant: under 1e-7 kg
    # of the 2.7 kg delivered.
    assert trapezoid(result.mass_flow, time_grid) == pytest.approx(
        delivered, rel=1e-6)
    assert result.integral_term[-1] == pytest.approx(
        PAPER_INTEGRAL_GAIN * (PAPER_SETPOINT * runtime - delivered),
        rel=SOLVER_RTOL)


def test_solve_split_during_a_refill_continues_it(path):
    split = _paper_feeder(path)
    whole = _paper_feeder(path)

    split.solve_unit(runtime=1010.0)
    assert split.refilling is True
    assert PAPER_START_MASS < split.Solid_1.mass < PAPER_STOP_MASS
    assert split.refilled_mass > 0
    split.solve_unit(runtime=90.0)
    whole.solve_unit(runtime=1100.0)

    assert split.refilling is False
    for name in ('mass', 'integral_term', 'refilled_mass', 'mass_flow'):
        assert getattr(split.result, name)[-1] == pytest.approx(
            getattr(whole.result, name)[-1], rel=SOLVER_RTOL)


def test_charge_below_the_start_mass_is_refilled_at_once(path):
    low_charge = 0.06  # [kg], under the 0.10 kg at which a refill starts
    feeder = _constant_feeder(path, mass=low_charge)
    time_grid = np.array([0.0, 1.0, 2.5])  # [s], before the refill stops

    feeder.solve_unit(time_grid=time_grid)

    refilled = REFILL_FLOW * time_grid  # [kg]
    np.testing.assert_allclose(feeder.result.refilled_mass, refilled,
                               rtol=SOLVER_RTOL, atol=1e-12)
    np.testing.assert_allclose(
        feeder.result.mass,
        low_charge + refilled - _delivered(time_grid)[1], rtol=SOLVER_RTOL)
    assert feeder.refilling is True


def test_hopper_recharged_above_the_stop_mass_ends_the_refill(path):
    """A recharge ends the refill and leaves the powder it added as it was.

    The first refill adds 2.5 s of powder with 10 % of species A at 310 K.
    The recharge has 90 % of A at 300 K, and so does the powder of the
    refill that follows it.
    """
    sheet = SimulationExec(path, flowsheet={'F01': []})
    sheet.F01 = feeder = _constant_feeder(path, mass=0.06)
    feeder.Phases = SolidPhase(path, mass=0.06, mass_frac=CHARGE_FRACTIONS,
                               temp=310.0)
    sheet.SolveFlowsheet(kwargs_run={'F01': {'runtime': 2.5}}, verbose=False)
    refilled = feeder.refilled_mass  # [kg]
    assert refilled == pytest.approx(2.5 * REFILL_FLOW, rel=SOLVER_RTOL)
    assert feeder.refilling is True

    feeder.Phases = SolidPhase(path, mass=CHARGE_MASS, temp=300.0,
                               mass_frac=[0.9, 0.1, 0.0, 0.0, 0.0])
    feeder.solve_unit(runtime=10.0)

    assert feeder.refilling is False
    assert feeder.result.refilled_mass[-1] == refilled
    assert feeder.Solid_1.mass < CHARGE_MASS
    raw = sheet.GetRawMaterials()
    refill = raw.xs('Inlet_0', level=1).iloc[0]
    assert refill['mass'] == refilled
    assert refill['mass_A'] == pytest.approx(0.1 * refilled,
                                             rel=ALGEBRAIC_RTOL)
    assert refill['mass_B'] == pytest.approx(0.9 * refilled,
                                             rel=ALGEBRAIC_RTOL)
    assert feeder.Inlet.temp == 310.0
    charge = raw.xs('Initial_holdup', level=1).iloc[0]
    assert charge['mass_A'] == pytest.approx(0.9 * CHARGE_MASS,
                                             rel=ALGEBRAIC_RTOL)

    # The 0.3 kg fall to 0.1 kg in about 100 s, then the refill adds the
    # powder of the recharge.
    feeder.solve_unit(runtime=110.0)

    added = feeder.refilled_mass - refilled  # [kg]
    assert added > 0.1
    refill = sheet.GetRawMaterials().xs('Inlet_0', level=1).iloc[0]
    assert refill['mass'] == feeder.refilled_mass
    assert refill['mass_A'] == pytest.approx(0.1 * refilled + 0.9 * added,
                                             rel=ALGEBRAIC_RTOL)
    assert refill['mass_B'] == pytest.approx(0.9 * refilled + 0.1 * added,
                                             rel=ALGEBRAIC_RTOL)
    assert feeder.Inlet.temp == pytest.approx(
        (310.0 * refilled + 300.0 * added) / feeder.refilled_mass,
        rel=ALGEBRAIC_RTOL)


def test_recharge_with_other_species_is_refused_after_a_refill(path,
                                                               tmp_path):
    with open(path, encoding='utf-8') as database:
        properties = json.load(database)
    # The same species in another order, so only their names tell.
    other = tmp_path / 'other_species.json'
    other.write_text(json.dumps(dict(reversed(properties.items()))),
                     encoding='utf-8')
    recharge = SolidPhase(str(other), mass=CHARGE_MASS,
                          mass_frac=CHARGE_FRACTIONS)
    feeder = _constant_feeder(path, mass=0.06)
    feeder.solve_unit(runtime=2.5)
    charged, snapshot = feeder.Solid_1, feeder.__original_phase__

    with pytest.raises(PharmaPyValueError,
                       match='species of the hopper charge.* differ from'):
        feeder.Phases = recharge

    assert feeder.Phases == [charged]
    assert feeder.Solid_1 is charged
    assert feeder.__original_phase__ is snapshot


def test_refill_slower_than_the_screw_lets_the_hopper_empty(path):
    feeder = _constant_feeder(path, refill_flow=0.5 * SETPOINT)

    with pytest.raises(PharmaPyValueError,
                       match='The hopper runs empty at .* refill the hopper '
                             'faster'):
        feeder.solve_unit(runtime=1000.0)

    assert feeder.elapsed_time == 0.0
    assert feeder.refilled_mass == 0.0
    assert feeder.refilling is False
    assert feeder.Solid_1.mass == CHARGE_MASS


@pytest.mark.parametrize('settings, message', [
    ({'refill_start_mass': START_MASS},
     'together or none of them; got only refill_start_mass'),
    ({'refill_stop_mass': STOP_MASS, 'refill_mass_flow': REFILL_FLOW},
     'got only refill_stop_mass, refill_mass_flow'),
    ({'refill_start_mass': STOP_MASS, 'refill_stop_mass': START_MASS,
      'refill_mass_flow': REFILL_FLOW},
     r"'refill_stop_mass' \(0.1 kg\) must exceed 'refill_start_mass' "
     r'\(0.25 kg\)'),
    ({'refill_start_mass': STOP_MASS, 'refill_stop_mass': STOP_MASS,
      'refill_mass_flow': REFILL_FLOW}, "must exceed 'refill_start_mass'"),
    ({'refill_start_mass': 0.0, 'refill_stop_mass': STOP_MASS,
      'refill_mass_flow': REFILL_FLOW},
     "'refill_start_mass' must be a finite number greater than 0"),
    ({'refill_start_mass': START_MASS, 'refill_stop_mass': float('inf'),
      'refill_mass_flow': REFILL_FLOW},
     "'refill_stop_mass' must be a finite number greater than 0"),
    ({'refill_start_mass': START_MASS, 'refill_stop_mass': STOP_MASS,
      'refill_mass_flow': -REFILL_FLOW},
     "'refill_mass_flow' must be a finite number greater than 0"),
])
def test_invalid_refill_settings_are_rejected(settings, message):
    law = FeedFactor(saturated=6.0e-4, minimum=4.4e-4, decay=0.8)

    with pytest.raises(PharmaPyValueError, match=message):
        LossInWeightFeeder(law, SETPOINT, PROPORTIONAL_GAIN, INTEGRAL_GAIN,
                           **settings)


def test_held_screw_pauses_the_start_up_of_the_flow(path):
    feeder = _constant_feeder(path, mass=EARLY_REFILL_CHARGE, hold=True)
    hand = _held_start_up()
    # The refill starts within the start-up and lasts about 8 s.
    assert 2.0 < hand['start'] < 10.0
    assert 0.3 * SETPOINT < hand['flow'] < 0.7 * SETPOINT
    time_grid = np.array([
        0.0, 0.5 * hand['start'], hand['start'] + 2.0, hand['start'] + 5.0,
        hand['stop'] + 3.0, hand['stop'] + 20.0])  # [s]

    feeder.solve_unit(time_grid=time_grid)

    mass_flow, mass, refilled = hand['profiles'](time_grid)
    result = feeder.result
    np.testing.assert_allclose(result.mass_flow, mass_flow, rtol=SOLVER_RTOL)
    np.testing.assert_allclose(result.mass, mass, rtol=SOLVER_RTOL)
    np.testing.assert_allclose(result.refilled_mass, refilled,
                               rtol=SOLVER_RTOL, atol=1e-12)
    np.testing.assert_allclose(result.screw_speed,
                               mass_flow / CONSTANT_FEED_FACTOR,
                               rtol=SOLVER_RTOL)
    # The two samples in the refill have the held flow.
    assert result.mass_flow[2] == result.mass_flow[3]
    assert feeder.held_screw_speed is None


def test_held_screw_overfeeds_as_the_hopper_fills(path):
    """With the screw speed held, the flow rises with the feed factor.

    The feed factor of the paper's excipient is 2.4 % larger at 4.5 kg
    than at 2.5 kg, so a held screw delivers that much more at the end of
    the refill, whereas the controller keeps a 10 s refill within 1 %.
    """
    feeder = _paper_feeder(path, hold=True)
    controlled = _paper_feeder(path)

    feeder.solve_unit(runtime=1100.0)
    controlled.solve_unit(runtime=1100.0)

    result = feeder.result
    refill = _refill_rows(result)
    held_speed = result.screw_speed[refill.start]  # [rev/s]
    np.testing.assert_allclose(result.screw_speed[refill], held_speed,
                               rtol=ALGEBRAIC_RTOL)
    assert refill.stop - refill.start > 5
    rise = (_paper_feed_factor(PAPER_STOP_MASS)
            / _paper_feed_factor(PAPER_START_MASS))  # [-]
    assert rise == pytest.approx(1.024, abs=1e-3)
    assert result.mass_flow[refill.stop - 1] == pytest.approx(
        rise * result.mass_flow[refill.start], rel=SOLVER_RTOL)
    assert result.mass_flow.max() == result.mass_flow[refill.stop - 1]
    excursion = result.mass_flow.max() / PAPER_SETPOINT - 1  # [-]
    controlled_excursion = (controlled.result.mass_flow.max()
                            / PAPER_SETPOINT - 1)  # [-]
    assert excursion > 2 * controlled_excursion > 0
    # Control brings the flow back to the setpoint after the refill.
    assert result.mass_flow[-1] == pytest.approx(PAPER_SETPOINT, rel=1e-3)
    assert feeder.held_screw_speed is None

    # Control resumes from the held speed: 1 ms later the screw has moved
    # by 4e-6 of it, where a controller resuming from the integral term of
    # before the refill would step by 2e-3.
    refill_stop = result.time[refill.stop - 1]  # [s]
    resumed = _paper_feeder(path, hold=True)
    resumed.solve_unit(time_grid=[0.0, refill_stop + 1e-3])
    assert resumed.result.screw_speed[-1] == pytest.approx(held_speed,
                                                           rel=1e-4)
    assert resumed.result.screw_speed[-1] < held_speed


def test_mass_balance_holds_with_a_held_screw(path):
    feeder = _paper_feeder(path, hold=True)
    runtime = 1100.0  # [s], through the first refill
    step = 0.05  # [s]
    time_grid = np.linspace(0.0, runtime, round(runtime / step) + 1)

    feeder.solve_unit(time_grid=time_grid)

    result = feeder.result
    delivered = (PAPER_CHARGE_MASS + result.refilled_mass[-1]
                 - result.mass[-1])  # [kg]
    # Trapezoid error as in test_balances_hold_through_a_refill.
    assert trapezoid(result.mass_flow, time_grid) == pytest.approx(
        delivered, rel=1e-6)


def test_held_speed_outlasts_a_split_solve_and_a_setpoint_change(path):
    feeder = _constant_feeder(path, mass=EARLY_REFILL_CHARGE, hold=True)
    hand = _held_start_up()
    held_speed = hand['flow'] / CONSTANT_FEED_FACTOR  # [rev/s]
    split = hand['start'] + 2.0  # [s], in the refill
    time_grid = split + np.array([0.0, 1.0, 3.0])  # [s], still in it

    feeder.solve_unit(runtime=split)
    assert feeder.refilling is True
    assert feeder.held_screw_speed == pytest.approx(held_speed,
                                                    rel=SOLVER_RTOL)
    feeder.mass_flow_setpoint = 0.5 * SETPOINT
    # Reporting the current state already shows the held speed.
    feeder.solve_unit(runtime=0.0)
    assert feeder.result.screw_speed[0] == pytest.approx(held_speed,
                                                         rel=SOLVER_RTOL)
    feeder.solve_unit(time_grid=time_grid)

    assert time_grid[-1] < hand['stop']
    np.testing.assert_allclose(feeder.result.screw_speed, held_speed,
                               rtol=SOLVER_RTOL)
    # The hopper fills as if the setpoint had not changed.
    np.testing.assert_allclose(feeder.result.mass,
                               hand['profiles'](time_grid)[1],
                               rtol=SOLVER_RTOL)
    assert feeder.held_screw_speed == pytest.approx(held_speed,
                                                    rel=SOLVER_RTOL)


@pytest.mark.parametrize('new_setpoint', [0.0, 0.1 * SETPOINT])
def test_screw_stops_instead_of_turning_backwards(path, new_setpoint):
    """A setpoint cut after a held refill stops the screw.

    The refill holds the screw at rest while the setpoint rises, so control
    resumes with the integral term near ``-Kp * F_set``. When the setpoint
    is cut 0.5 s later, the control law asks for a negative screw speed.
    """
    feeder = _constant_feeder(path, mass=0.06, hold=True)
    feeder.mass_flow_setpoint = 0.0
    feeder.solve_unit(runtime=1.0)
    feeder.mass_flow_setpoint = SETPOINT
    feeder.solve_unit(runtime=9.0)
    assert feeder.refilling is False
    # The case needs a negative command: Kp * F_set + I < 0.
    assert PROPORTIONAL_GAIN * new_setpoint + feeder.integral_term < 0
    mass = feeder.Solid_1.mass  # [kg]

    feeder.mass_flow_setpoint = new_setpoint
    feeder.solve_unit(time_grid=[10.0, 12.0, 15.0])

    # From rest, F = F_set * (1 - exp(-t / tau)) without a delay.
    loop = 1.0 + PROPORTIONAL_GAIN * CONSTANT_FEED_FACTOR  # [-]
    time_constant = loop / (INTEGRAL_GAIN * CONSTANT_FEED_FACTOR)  # [s]
    elapsed = np.array([0.0, 2.0, 5.0])  # [s]
    decay = np.exp(-elapsed / time_constant)  # [-]
    mass_flow = new_setpoint * (1 - decay)  # [kg/s]
    delivered = new_setpoint * (elapsed
                                - time_constant * (1 - decay))  # [kg]
    result = feeder.result
    # The absolute tolerance covers round-off at zero speed, 1e-12 of the
    # setpoint of the module.
    np.testing.assert_allclose(result.mass_flow, mass_flow, rtol=SOLVER_RTOL,
                               atol=ALGEBRAIC_RTOL * SETPOINT)
    assert np.all(result.screw_speed >= 0)
    np.testing.assert_allclose(result.mass, mass - delivered,
                               rtol=SOLVER_RTOL)
    assert result.refilled_mass[-1] == result.refilled_mass[0]
    assert feeder.Outlet.mass_flow == result.mass_flow[-1]
    if new_setpoint == 0:
        assert feeder.Outlet.mass_flow == 0
        assert feeder.Solid_1.mass == mass

        # A later setpoint starts the feeder as from new.
        feeder.mass_flow_setpoint = SETPOINT
        feeder.solve_unit(runtime=5.0)
        assert feeder.Outlet.mass_flow == pytest.approx(_delivered(5.0)[0],
                                                        rel=SOLVER_RTOL)


def test_recharged_hopper_releases_the_held_screw(path):
    feeder = _constant_feeder(path, mass=EARLY_REFILL_CHARGE, hold=True)
    feeder.solve_unit(runtime=_held_start_up()['start'] + 2.0)
    assert feeder.held_screw_speed is not None

    feeder.Phases = SolidPhase(path, mass=CHARGE_MASS,
                               mass_frac=CHARGE_FRACTIONS)
    feeder.solve_unit(runtime=60.0)

    assert feeder.held_screw_speed is None
    # Six time constants later the controller has reached the setpoint.
    assert feeder.result.mass_flow[-1] == pytest.approx(SETPOINT, rel=1e-2)


def test_hold_needs_the_refill_settings():
    law = FeedFactor(saturated=6.0e-4, minimum=4.4e-4, decay=0.8)

    with pytest.raises(PharmaPyValueError,
                       match="'hold_screw_speed_during_refill' needs the "
                             'three refill settings'):
        LossInWeightFeeder(law, SETPOINT, PROPORTIONAL_GAIN, INTEGRAL_GAIN,
                           hold_screw_speed_during_refill=True)


@pytest.mark.parametrize('hold', ['yes', 1, None])
def test_hold_must_be_a_bool(hold):
    law = FeedFactor(saturated=6.0e-4, minimum=4.4e-4, decay=0.8)

    with pytest.raises(PharmaPyTypeError,
                       match="'hold_screw_speed_during_refill' must be True "
                             'or False'):
        LossInWeightFeeder(
            law, SETPOINT, PROPORTIONAL_GAIN, INTEGRAL_GAIN,
            refill_start_mass=START_MASS, refill_stop_mass=STOP_MASS,
            refill_mass_flow=REFILL_FLOW,
            hold_screw_speed_during_refill=hold)
