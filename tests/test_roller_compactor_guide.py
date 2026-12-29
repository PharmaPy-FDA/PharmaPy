"""Execute the roller compactor guide and check its numbers by hand.

Scope: ``doc/online_docs/examples/roller_compactor.rst``. Its ``testcode``
directives run in document order in one namespace, and each one's printed
output must equal the ``testoutput`` that follows it. Runs on SciPy, without
Assimulo, in about 4 s.
"""

from pathlib import Path
import re
import textwrap

import numpy as np
import pytest
from scipy.integrate import quad

from PharmaPy.Errors import PharmaPyValueError

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / 'doc/online_docs/examples/roller_compactor.rst'
INDEX = ROOT / 'doc/online_docs/examples/index.rst'
# Directives of the page: compaction law, filling hopper, balanced roll
# speed, roll pressure step, parameter set of the paper, fed by a blender.
NUM_BLOCKS = 6  # [-]

PASCAL_PER_BAR = 1.0e5  # [Pa/bar], exact
SECONDS_PER_MINUTE = 60.0  # [s/min], exact
SECONDS_PER_HOUR = 3600.0  # [s/h], exact

# Alexanderwerk WP120 and the two parameter sets of Huang et al. (2024,
# Comput. Chem. Eng. 183:108586), Tables 2 and 4; the set without the gap
# compensation is that of Shahab et al. (2026, Comput. Chem. Eng.
# 209:109593), Table C.7.
ROLL_DIAMETER = 0.120  # [m]
ROLL_WIDTH = 0.040  # [m]
COMPENSATED = dict(compressibility=4.828,
                   preconsolidation_solid_fraction=0.291,
                   relaxation_factor=1.051,
                   gap_compensation=0.318e-3)  # [-], [-], [-], [m]
PAPER_SET = dict(compressibility=4.189,
                 preconsolidation_solid_fraction=0.307,
                 relaxation_factor=1.244,
                 gap_compensation=0.0)  # [-], [-], [-], [m]
# Runs C4, C5 and C6 of Table 3 of Huang et al. (2024), at a roll gap of
# 1.40 mm and 4 rpm: roll pressure [bar], measured ribbon solid fraction
# [-] and measured throughput [kg/h].
MEASURED_RIBBONS = ((36.9, 0.696, 7.39), (58.9, 0.743, 7.57),
                    (74.1, 0.812, 7.97))
HUANG_TRUE_DENSITY = 1558.3  # [kg/m**3], Table 2 of Huang et al. (2024)
# The model reproduces these three runs within 4.5 % (15 Dec 2026); the
# root mean squared errors that Table 4 of Huang et al. (2024) reports for
# all 18 runs are 2.8 to 9.2 %.
MEASUREMENT_RTOL = 0.05  # [-]

# Operation of the page.
ROLL_GAP = 1.4e-3  # [m]
LOW_PRESSURE = 30.0 * PASCAL_PER_BAR  # [Pa]
HIGH_PRESSURE = 90.0 * PASCAL_PER_BAR  # [Pa]
NOMINAL_SPEED = 4.5 / SECONDS_PER_MINUTE  # [rev/s], 4.5 rpm
FEED_FLOW = 10.0 / SECONDS_PER_HOUR  # [kg/s], 10 kg/h
API_FRACTION = 0.1  # [-]
TIME_CONSTANT = 3.0  # [s], of the roll pressure and of the roll speed
HOPPER_CHARGE = 0.5  # [kg]
FILLING_TIME = 600.0  # [s], first solve of the filling hopper
STEP_TIME = 300.0  # [s], solve after the roll pressure step
COLLECTING_TIME = 300.0  # [s], rolls stopped behind the blender
DRAWING_TIME = 300.0  # [s], rolls running behind the blender

# Database values of the two powders.
SOLID_DENSITY_A = 1230.0  # [kg/m**3]
SOLID_DENSITY_B = 864.7  # [kg/m**3]

# A few double roundings in products and sums.
ALGEBRAIC_RTOL = 1e-12  # [-]
# The compactor solves at a relative tolerance of 1e-10; against closed
# forms its tests miss by less than 1e-7.
SOLVE_RTOL = 1e-6  # [-]
# The blender solves at 1e-8 and restarts at every feed sample; what the
# feeders delivered missed the blender holdup plus the hopper content by
# 7e-6 of the mass in the compactor tests.
BALANCE_RTOL = 1e-4  # [-]


def _blocks(directive):
    """Extract the page's directives of one kind.

    Parameters
    ----------
    directive : str
        ``'testcode'`` or ``'testoutput'``.

    Returns
    -------
    tuple of str
        Dedented contents in document order, without trailing whitespace.
    """
    text = PAGE.read_text(encoding='utf-8').expandtabs()
    blocks = []
    for match in re.finditer(rf'^( *)\.\. {directive}::.*\n', text,
                             re.MULTILINE):
        indentation = len(match.group(1))
        lines = []
        for line in text[match.end():].splitlines():
            if line.strip() and len(line) - len(line.lstrip()) <= indentation:
                break
            lines.append(line.rstrip())
        blocks.append(textwrap.dedent('\n'.join(lines)).strip('\n'))
    return tuple(blocks)


def _solid_volume(mass):
    """Add up the solid volume of species A and B.

    Parameters
    ----------
    mass : array-like
        Mass or mass flow per species [kg] or [kg/s], species on the last
        axis; only A and B may be present.

    Returns
    -------
    float or numpy.ndarray
        Solid volume [m**3] or solid volume flow [m**3/s].
    """
    mass = np.asarray(mass, dtype=float)

    return mass[..., 0] / SOLID_DENSITY_A + mass[..., 1] / SOLID_DENSITY_B


@pytest.fixture(scope='module')
def page_run():
    """Run the page once, keeping what each block printed.

    Returns
    -------
    tuple
        The namespace after the last block, and the printed text per block.
    """
    namespace = {'__name__': '__roller_compactor_guide_page__'}
    printed = []
    for source in _blocks('testcode'):
        lines = []
        namespace['print'] = lambda *values: lines.append(
            ' '.join(str(value) for value in values))
        exec(compile(source, f'{PAGE.name}:testcode', 'exec'), namespace)
        printed.append('\n'.join(lines))
    return namespace, printed


def test_page_has_matching_code_and_output_blocks():
    assert len(_blocks('testcode')) == len(_blocks('testoutput')) == NUM_BLOCKS


def test_every_block_prints_what_the_page_shows(page_run):
    _, printed = page_run
    assert list(printed) == list(_blocks('testoutput'))


@pytest.mark.parametrize('name, expected', [('compaction', COMPENSATED),
                                            ('paper_set', PAPER_SET)])
def test_parameter_sets_are_those_of_the_papers(page_run, name, expected):
    namespace, _ = page_run
    law = namespace[name]
    assert law.roll_diameter == ROLL_DIAMETER
    assert law.roll_width == ROLL_WIDTH
    # 0.369 kN/bar is 3.69e-3 N/Pa.
    assert law.roll_force_coefficient == pytest.approx(3.69e-3,
                                                       rel=ALGEBRAIC_RTOL)
    # 44.5 and 35.1 degrees.
    assert law.effective_friction_angle == pytest.approx(
        44.5 * np.pi / 180.0, rel=ALGEBRAIC_RTOL)
    assert law.wall_friction_angle == pytest.approx(
        35.1 * np.pi / 180.0, rel=ALGEBRAIC_RTOL)
    for parameter, value in expected.items():
        assert getattr(law, parameter) == value


def test_law_is_close_to_the_measured_ribbons(page_run):
    namespace, _ = page_run
    law = namespace['compaction']
    for pressure_bar, solid_fraction, throughput in MEASURED_RIBBONS:
        roll_pressure = pressure_bar * PASCAL_PER_BAR  # [Pa]
        assert law.ribbon_solid_fraction(
            roll_pressure, ROLL_GAP) == pytest.approx(
                solid_fraction, rel=MEASUREMENT_RTOL)
        flow = law.mass_throughput(roll_pressure, ROLL_GAP,
                                   4.0 / SECONDS_PER_MINUTE,
                                   HUANG_TRUE_DENSITY)  # [kg/s]
        assert SECONDS_PER_HOUR * flow == pytest.approx(
            throughput, rel=MEASUREMENT_RTOL)


def test_true_density_adds_the_solid_volumes_of_the_database(page_run):
    namespace, _ = page_run
    assert namespace['true_density'] == pytest.approx(
        1.0 / _solid_volume([API_FRACTION, 1.0 - API_FRACTION]),
        rel=ALGEBRAIC_RTOL)


def test_hopper_fills_at_the_feed_less_the_throughput(page_run):
    namespace, _ = page_run
    # The second solve of that compactor starts where the first ended.
    result = namespace['filling'].result
    assert result.time[0] == FILLING_TIME
    # Throughput of the rolls by hand, from the solid fraction of the
    # ribbon: the gap is denser by the relaxation factor.
    true_density = 1.0 / _solid_volume(
        [API_FRACTION, 1.0 - API_FRACTION])  # [kg/m**3]
    throughput = (np.pi * ROLL_DIAMETER * ROLL_WIDTH
                  * (ROLL_GAP + COMPENSATED['gap_compensation'])
                  * NOMINAL_SPEED * true_density * result.solid_fraction[0]
                  * COMPENSATED['relaxation_factor'])  # [kg/s]
    assert result.mass_flow[0] == pytest.approx(throughput,
                                                rel=ALGEBRAIC_RTOL)
    # Less than half of the feed.
    assert 0.4 * FEED_FLOW < throughput < 0.5 * FEED_FLOW
    assert result.hopper_mass[0].sum() == pytest.approx(
        (FEED_FLOW - throughput) * FILLING_TIME, rel=SOLVE_RTOL)
    np.testing.assert_allclose(
        result.hopper_mass[0, 0] / result.hopper_mass[0].sum(),
        API_FRACTION, rtol=SOLVE_RTOL)


def test_balanced_speed_passes_the_feed(page_run):
    namespace, _ = page_run
    result = namespace['filling'].result
    balanced = namespace['balanced_speed']  # [rev/s]
    # The feed over the throughput at the nominal speed is 2.3.
    assert 2.2 < balanced / NOMINAL_SPEED < 2.4
    since = result.time - FILLING_TIME  # [s]
    decay = np.exp(-since / TIME_CONSTANT)  # [-]
    np.testing.assert_allclose(
        result.roll_speed, balanced + (NOMINAL_SPEED - balanced) * decay,
        rtol=SOLVE_RTOL)
    np.testing.assert_allclose(
        result.mass_flow,
        FEED_FLOW * (1.0 + (NOMINAL_SPEED / balanced - 1.0) * decay),
        rtol=SOLVE_RTOL)
    # The hopper gains what the rolls leave while they speed up.
    gained = (FEED_FLOW * (1.0 - NOMINAL_SPEED / balanced) * TIME_CONSTANT
              * (1.0 - decay))  # [kg]
    np.testing.assert_allclose(
        result.hopper_mass.sum(axis=1) - result.hopper_mass[0].sum(),
        gained, rtol=0.0, atol=SOLVE_RTOL * result.hopper_mass[0].sum())


def test_pressure_step_follows_its_lag_and_the_power_law(page_run):
    namespace, _ = page_run
    result = namespace['step'].result
    exponent = 1.0 / COMPENSATED['compressibility']  # [-]

    def density_ratio(time):
        """Solid fraction over its value before the step [-] at a time."""
        pressure = HIGH_PRESSURE + (LOW_PRESSURE - HIGH_PRESSURE) * np.exp(
            -time / TIME_CONSTANT)  # [Pa]
        return (pressure / LOW_PRESSURE) ** exponent

    np.testing.assert_allclose(
        result.roll_pressure,
        HIGH_PRESSURE + (LOW_PRESSURE - HIGH_PRESSURE) * np.exp(
            -result.time / TIME_CONSTANT), rtol=SOLVE_RTOL)
    ratio = density_ratio(result.time)  # [-]
    np.testing.assert_allclose(result.solid_fraction,
                               result.solid_fraction[0] * ratio,
                               rtol=SOLVE_RTOL)
    # The rolls were balanced with the feed before the step.
    np.testing.assert_allclose(result.mass_flow, FEED_FLOW * ratio,
                               rtol=SOLVE_RTOL)
    # Three times the pressure is a quarter more ribbon.
    assert ratio[-1] == pytest.approx(3.0 ** exponent, rel=ALGEBRAIC_RTOL)
    assert 1.25 < ratio[-1] < 1.26

    excess, _ = quad(lambda time: density_ratio(time) - 1.0, 0.0, STEP_TIME,
                     epsabs=0.0, epsrel=1e-10)  # [s]
    assert result.hopper_mass[-1].sum() == pytest.approx(
        HOPPER_CHARGE - FEED_FLOW * excess, rel=SOLVE_RTOL)
    np.testing.assert_allclose(result.mass_frac[:, 0], API_FRACTION,
                               rtol=SOLVE_RTOL)


def test_refused_solve_leaves_the_compactor_where_it_was(page_run):
    namespace, printed = page_run
    step = namespace['step']
    assert step.elapsed_time == STEP_TIME
    assert step.result.time[-1] == STEP_TIME
    # The pressure has settled, so the hopper drains at a constant rate.
    drain = FEED_FLOW * (
        3.0 ** (1.0 / COMPENSATED['compressibility']) - 1.0)  # [kg/s]
    emptying_time = float(re.search(r'runs empty at ([\d.]+) s',
                                    printed[3]).group(1))  # [s]
    # The message prints six significant digits.
    assert emptying_time == pytest.approx(
        STEP_TIME + step.hopper_mass.sum() / drain, abs=1e-3)
    assert 'before the end of the solve at 900 s' in printed[3]


def test_paper_set_passes_a_solid_fraction_of_one_near_67_bar(page_run):
    namespace, _ = page_run
    law = namespace['paper_set']
    # The solid fraction at the gap is the relaxation factor times that of
    # the ribbon, and grows with the roll pressure to the power 1 / K.
    gap_fraction = (PAPER_SET['relaxation_factor']
                    * namespace['paper_fraction'])  # [-]
    limit = LOW_PRESSURE * gap_fraction ** (
        -PAPER_SET['compressibility'])  # [Pa]
    assert 66.5 < limit / PASCAL_PER_BAR < 67.5
    assert law.gap_solid_fraction(0.999 * limit, ROLL_GAP) == pytest.approx(
        0.999 ** (1.0 / PAPER_SET['compressibility']), rel=1e-9)
    with pytest.raises(PharmaPyValueError, match='above 1'):
        law.gap_solid_fraction(1.001 * limit, ROLL_GAP)


def test_stopped_rolls_collect_what_the_blender_delivered(page_run):
    namespace, _ = page_run
    collected = namespace['collected']  # [kg]
    outlet = namespace['blender'].Outlet
    species_flow = (outlet.y_inlet['mass_flow'][:, np.newaxis]
                    * outlet.y_inlet['mass_frac'])  # [kg/s]
    delivered = np.sum(
        0.5 * (species_flow[1:] + species_flow[:-1])
        * np.diff(outlet.time_upstream)[:, np.newaxis], axis=0)  # [kg]
    assert outlet.time_upstream[-1] == COLLECTING_TIME
    np.testing.assert_allclose(collected[:2], delivered[:2],
                               rtol=SOLVE_RTOL)
    np.testing.assert_array_equal(collected[2:], 0.0)
    # Guard against a vacuous pass: most of the 833 g fed in 300 s.
    assert collected.sum() > 0.7

    fed = sum(5.0 - unit.Solid_1.mass
              for unit in (namespace['api_feeder'],
                           namespace['excipient_feeder']))  # [kg]
    holdup = namespace['blender'].result.holdup[-1]  # [kg]
    assert collected.sum() + holdup.sum() == pytest.approx(
        fed, rel=BALANCE_RTOL)
    # The blender holds back the excipient, so the hopper is richer in API
    # than the feeds, by what the holdup lacks.
    assert holdup[0] / holdup.sum() < 0.05
    assert collected[0] / collected.sum() > 0.104


def test_started_rolls_draw_the_solid_volume_of_the_feed(page_run):
    namespace, _ = page_run
    line = namespace['line']
    result = line.result
    outlet = namespace['blender'].Outlet
    # After its last sample the blender feeds that sample.
    held_feed = (outlet.y_inlet['mass_flow'][-1]
                 * outlet.y_inlet['mass_frac'][-1])  # [kg/s]
    # At the balanced speed the rolls draw the solid volume of 10 kg/h of
    # the 10 % blend, whatever the hopper holds, once they are up to speed.
    full_draw = FEED_FLOW * _solid_volume(
        [API_FRACTION, 1.0 - API_FRACTION])  # [m**3/s]
    drawn = full_draw * (DRAWING_TIME - TIME_CONSTANT * (
        1.0 - np.exp(-DRAWING_TIME / TIME_CONSTANT)))  # [m**3]
    assert result.time[0] == COLLECTING_TIME
    assert result.time[-1] == COLLECTING_TIME + DRAWING_TIME
    assert _solid_volume(result.hopper_mass[-1]) == pytest.approx(
        _solid_volume(result.hopper_mass[0])
        + _solid_volume(held_feed) * DRAWING_TIME - drawn, rel=SOLVE_RTOL)
    np.testing.assert_array_equal(result.hopper_mass[0],
                                  namespace['collected'])

    # The ribbon is washed out towards the composition of the feeds.
    api_fraction = result.mass_frac[:, 0]  # [-]
    assert np.all(np.diff(api_fraction) < 0)
    assert API_FRACTION < api_fraction[-1] < api_fraction[0]
    assert line.Outlet.solid_fraction == pytest.approx(
        namespace['filling'].result.solid_fraction[0], rel=ALGEBRAIC_RTOL)


def test_page_states_that_its_values_are_not_fitted():
    text = re.sub(r'\s+', ' ', PAGE.read_text(encoding='utf-8'))
    assert '**not fitted**' in text


def test_page_is_listed_in_the_examples_index():
    assert 'roller_compactor' in INDEX.read_text(encoding='utf-8').split()
