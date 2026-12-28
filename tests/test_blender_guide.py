"""Execute the continuous blender guide and check its numbers by hand.

Scope: ``doc/online_docs/examples/continuous_blender.rst``. Its
``testcode`` directives run in document order in one namespace, and each
one's printed output must equal the ``testoutput`` that follows it. Runs on
SciPy, without Assimulo, in about 4 s.
"""

from pathlib import Path
import re
import textwrap

import numpy as np
import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / 'doc/online_docs/examples/continuous_blender.rst'
INDEX = ROOT / 'doc/online_docs/examples/index.rst'
# Directives of the page: rates, start-up, steady start, fed by feeders.
NUM_BLOCKS = 4  # [-]

# Rates of the page at 250 rpm by hand, from Su et al. (2017), Table 3:
# forward a * 250 + b, backward c * 250, for the API and the excipient.
FORWARD = (1.35, 0.723)  # [1/s], 5e-3 * 250 + 0.1 and 2.5e-3 * 250 + 0.098
BACKWARD = (0.15, 0.325)  # [1/s], 6e-4 * 250 and 1.3e-3 * 250
NUM_COMPARTMENTS = 10  # [-], compartments of the page's blender

# A few double roundings in products and sums.
ALGEBRAIC_RTOL = 1e-12  # [-]
# The page solves at the blender's default rtol of 1e-8; against exact
# solutions the blender tests miss by less than 1e-6.
SOLVE_RTOL = 5e-6  # [-]
# The trapezoid rule on outlet flows reported every 0.5 s adds its own
# error to the delivered mass; the balance of the page missed by 1.2e-6
# of the mass (12 Dec 2026).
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


def _residence_time(forward, backward):
    """Sum the steady chain of one species for a unit feed.

    Parameters
    ----------
    forward : float
        Rate towards the outlet [1/s].
    backward : float
        Rate towards the inlet [1/s].

    Returns
    -------
    float
        Mean residence time [s]: the steady holdup per unit feed. From the
        balances, the last compartment holds ``feed / forward`` and each
        one before it ``(feed + backward * next) / forward``, a geometric
        series in ``backward / forward``.
    """
    ratio = backward / forward  # [-]

    return sum(ratio ** power / forward
               for count in range(NUM_COMPARTMENTS)
               for power in range(count + 1))


@pytest.fixture(scope='module')
def page_run():
    """Run the page once, keeping what each block printed.

    Returns
    -------
    tuple
        The namespace after the last block, and the printed text per block.
    """
    namespace = {'__name__': '__blender_guide_page__'}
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


def test_rates_are_those_of_the_papers_at_250_rpm(page_run):
    namespace, _ = page_run
    speed = namespace['BLENDER_SPEED']  # [rev/s]
    assert speed == pytest.approx(250.0 / 60.0, rel=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(namespace['forward_rate'](speed)[:2],
                               FORWARD, rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(namespace['backward_rate'](speed)[:2],
                               BACKWARD, rtol=ALGEBRAIC_RTOL)


def test_settled_holdup_is_the_feed_times_the_residence_time(page_run):
    namespace, _ = page_run
    holdup = namespace['start_up'].result.holdup[-1]  # [kg]
    feeds = (namespace['API_FLOW'], namespace['EXCIPIENT_FLOW'])  # [kg/s]
    times = [_residence_time(forward, backward)
             for forward, backward in zip(FORWARD, BACKWARD)]  # [s]
    # The API stays a third as long as the excipient.
    assert times == pytest.approx([8.23, 23.07], abs=0.005)
    np.testing.assert_allclose(
        holdup[:2], [feed * time for feed, time in zip(feeds, times)],
        rtol=SOLVE_RTOL)


def test_steady_start_delivers_the_feeds_from_the_first_report(page_run):
    namespace, _ = page_run
    result = namespace['steady'].result
    total = namespace['API_FLOW'] + namespace['EXCIPIENT_FLOW']  # [kg/s]
    assert result.time[0] == 0.0
    np.testing.assert_allclose(result.mass_flow, total, rtol=SOLVE_RTOL)
    np.testing.assert_allclose(result.mass_frac[:, 0],
                               namespace['API_FLOW'] / total,
                               rtol=SOLVE_RTOL)


def test_line_holds_or_delivers_what_the_feeders_deliver(page_run):
    namespace, _ = page_run
    blend = namespace['blend']
    delivered = sum(
        5.0 + unit.refilled_mass - unit.Solid_1.mass
        for unit in (namespace['api_feeder'],
                     namespace['excipient_feeder']))  # [kg], 5 kg charges
    blended = float(np.sum(0.5 * (blend.mass_flow[1:] + blend.mass_flow[:-1])
                           * np.diff(blend.time)))  # [kg]
    # Guard against a vacuous pass: about 3 kg went through, and the
    # excipient hopper was refilled.
    assert delivered > 3.0
    assert namespace['excipient_feeder'].refilled_mass > 1.9
    assert blend.holdup[-1].sum() + blended == pytest.approx(
        delivered, rel=BALANCE_RTOL)


def test_blend_shows_a_smaller_bump_than_the_feed(page_run):
    namespace, _ = page_run
    total = namespace['total_flow']  # [kg/s]
    feed_bump = namespace['feed_bump'] / total  # [-]
    blend_bump = namespace['blend_bump'] / total  # [-]
    assert 0.2 * feed_bump < blend_bump < 0.5 * feed_bump
    # The API flow stays at its setpoint, so the API fraction dips by the
    # factor by which the flow rises. The two extremes do not fall on the
    # same report; the page missed this by 7e-6 (12 Dec 2026).
    settled = namespace['settled']
    api_fraction = namespace['blend'].mass_frac[settled, 0]  # [-]
    assert api_fraction.min() == pytest.approx(
        namespace['API_FLOW'] / total / (1.0 + blend_bump), rel=1e-4)


def test_page_states_that_its_values_are_not_fitted():
    text = re.sub(r'\s+', ' ', PAGE.read_text(encoding='utf-8'))
    assert '**not fitted**' in text


def test_page_is_listed_in_the_examples_index():
    assert 'continuous_blender' in INDEX.read_text(encoding='utf-8').split()
