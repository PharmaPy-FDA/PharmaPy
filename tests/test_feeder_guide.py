"""Execute the loss-in-weight feeder guide and check its numbers by hand.

Scope: ``doc/online_docs/examples/loss_in_weight_feeder.rst``. Its
``testcode`` directives run in document order in one namespace, and each
one's printed output must equal the ``testoutput`` that follows it. Runs on
SciPy, without Assimulo, in well under a second.
"""

from pathlib import Path
import re
import textwrap

import numpy as np
import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / 'doc/online_docs/examples/loss_in_weight_feeder.rst'
INDEX = ROOT / 'doc/online_docs/examples/index.rst'
# Directives of the page: feed factor, discharge, refill, flowsheet, screw
# speeds of Fig. 4.
NUM_BLOCKS = 5  # [-]

# Feed factor of the page, Shahab et al. (2026), Table A.5, with the
# densities in the order of the authors' implementation.
SCREW_PITCH_VOLUME = 1.5e-6  # [m**3/rev]
DENSITY_UNSTRESSED = 330.0  # [kg/m**3]
DENSITY_SATURATED = 400.0  # [kg/m**3]
DENSITY_CONSTANT = 200.0  # [Pa]
HOPPER_AREA = 0.07  # [m**2]
STANDARD_GRAVITY = 9.80665  # [m/s**2], exact (CGPM 1901)
# Integral gain of the page's controller.
INTEGRAL_GAIN = 300.0  # [rev/(kg s)]

# A few double roundings in products and sums.
ALGEBRAIC_RTOL = 1e-12  # [-]
# The page solves at the feeder's default rtol of 1e-8, and the trapezoid
# rule on points 0.1 s apart adds its own error to the delivered mass. The
# worst miss of a balance was 4.7e-8 kg, on the refill run (11 Dec 2026); a
# margin of about twenty.
BALANCE_ATOL = 1e-6  # [kg]
# The page reports every 0.1 s, so the hopper mass of a reported point is
# within 0.02 kg of a refill level at 0.2 kg/s; the feed factor changes by
# less than 0.6 % per kg there.
GRID_RTOL = 2e-4  # [-]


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


def _hand_feed_factor(mass):
    """Evaluate Eqs. 2 to 4 of Tian et al. (2019) without the impeller term.

    Parameters
    ----------
    mass : float or numpy.ndarray
        Powder mass in the hopper [kg].

    Returns
    -------
    float or numpy.ndarray
        Feed factor [kg/rev]: the screw pitch volume times the effective
        density under the vertical stress of the hopper content.
    """
    stress = mass * STANDARD_GRAVITY / HOPPER_AREA  # [Pa]
    density = DENSITY_SATURATED + (DENSITY_UNSTRESSED - DENSITY_SATURATED) \
        * np.exp(-stress / DENSITY_CONSTANT)  # [kg/m**3]

    return SCREW_PITCH_VOLUME * density


def _delivered(result):
    """Integrate the delivered mass flow of a run.

    Parameters
    ----------
    result : DynamicResult
        Feeder profiles on closely spaced points, with ``time`` [s] and
        ``mass_flow`` [kg/s].

    Returns
    -------
    float
        Delivered powder mass [kg], by the trapezoid rule.
    """
    return float(np.sum(0.5 * (result.mass_flow[1:] + result.mass_flow[:-1])
                        * np.diff(result.time)))


@pytest.fixture(scope='module')
def page_run():
    """Run the page once, keeping what each block printed.

    Returns
    -------
    tuple
        The namespace after the last block, and the printed text per block.
    """
    namespace = {'__name__': '__feeder_guide_page__'}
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


def test_feed_factor_is_the_screw_volume_times_the_effective_density(
        page_run):
    namespace, _ = page_run
    masses = np.array([0.5, 2.5, 5.0])  # [kg]
    np.testing.assert_allclose(namespace['feed_factor'](masses),
                               _hand_feed_factor(masses),
                               rtol=ALGEBRAIC_RTOL)


def test_discharge_delivers_what_the_hopper_loses(page_run):
    # dI/dt = Ki (F_set - F) from I = 0 gives the delivered mass as
    # F_set t - I / Ki, without a quadrature on the unevenly spaced points
    # of this run.
    namespace, _ = page_run
    result = namespace['discharge'].result
    delivered = namespace['SETPOINT'] * result.time[-1] \
        - result.integral_term[-1] / INTEGRAL_GAIN  # [kg]
    lost = namespace['CHARGE'] - result.mass[-1]  # [kg]
    # Guard against a vacuous pass: about 2.5 kg left the hopper.
    assert lost > 2.4
    assert delivered == pytest.approx(lost, abs=BALANCE_ATOL)


def test_gains_are_those_of_the_authors_in_si(page_run):
    # 3.0 rpm/(kg/h) and 5.0 rpm/(kg/h)/s: 3.0 rev in 60 s per 1 kg in
    # 3600 s is 180 rev/kg.
    namespace, _ = page_run
    unit = namespace['discharge']
    assert unit.proportional_gain == pytest.approx(180.0, rel=ALGEBRAIC_RTOL)
    assert unit.integral_gain == pytest.approx(INTEGRAL_GAIN,
                                               rel=ALGEBRAIC_RTOL)


def test_refill_closes_the_hopper_balance(page_run):
    # The last run of the refill block, with the screw speed held.
    namespace, _ = page_run
    result = namespace['result']
    refilled = result.refilled_mass[-1]  # [kg]
    assert refilled > namespace['REFILL']['refill_stop_mass'] \
        - namespace['REFILL']['refill_start_mass']
    assert result.mass[-1] == pytest.approx(
        namespace['CHARGE'] + refilled - _delivered(result),
        abs=BALANCE_ATOL)


def test_held_screw_overfeeds_by_the_rise_of_the_feed_factor(page_run):
    # At a constant screw speed the flow follows the feed factor, from the
    # level where the refill starts to the level where it stops.
    namespace, _ = page_run
    result = namespace['result']
    refill = namespace['REFILL']
    before = np.nonzero(np.diff(result.refilled_mass) > 0)[0][0]
    rise = _hand_feed_factor(refill['refill_stop_mass']) \
        / _hand_feed_factor(refill['refill_start_mass'])  # [-]
    assert rise > 1.02
    assert result.mass_flow.max() / result.mass_flow[before] \
        == pytest.approx(rise, rel=GRID_RTOL)


def test_raw_materials_are_the_charge_and_the_refills(page_run):
    namespace, _ = page_run
    feeder = namespace['sheet'].F01
    assert feeder.refilled_mass > 0
    assert namespace['raw_materials']['mass'].sum() == pytest.approx(
        namespace['CHARGE'] + feeder.refilled_mass, rel=ALGEBRAIC_RTOL)


def test_page_states_that_its_values_are_not_fitted():
    text = re.sub(r'\s+', ' ', PAGE.read_text(encoding='utf-8'))
    assert '**not fitted**' in text


def test_page_is_listed_in_the_examples_index():
    assert 'loss_in_weight_feeder' in INDEX.read_text(
        encoding='utf-8').split()
