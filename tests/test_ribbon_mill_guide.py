"""Execute the ribbon mill guide and check its numbers by hand.

Scope: ``doc/online_docs/examples/ribbon_mill.rst``. Its ``testcode``
directives run in document order in one namespace, and each one's printed
output must equal the ``testoutput`` that follows it. Runs on SciPy, without
Assimulo, in about 3 s.
"""

import math
from pathlib import Path
import re
import textwrap

import numpy as np
import pytest

from PharmaPy.Mills import PARAMETER_NAMES, BimodalWeibull

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / 'doc/online_docs/examples/ribbon_mill.rst'
COMPACTOR_PAGE = ROOT / 'doc/online_docs/examples/roller_compactor.rst'
INDEX = ROOT / 'doc/online_docs/examples/index.rst'
# Directives of the page: measured distribution, regression, mill after a
# compactor, ribbon outside the runs, given distribution.
NUM_BLOCKS = 5  # [-]

MICROMETRE_PER_METRE = 1.0e6  # [um/m], exact
SECONDS_PER_HOUR = 3600.0  # [s/h], exact

# Run M8 of Table 5 of Huang et al. (2024, Comput. Chem. Eng. 183:108586),
# converted by hand: fines fraction [-], fines and coarse size [m], fines
# and coarse shape [-].
RUN_M8 = (0.305, 468e-6, 978e-6, 2.66, 4.06)
# Mill settings of the runs M8 and M18 and of Table 3 of Shahab et al.
# (2026, Comput. Chem. Eng. 209:109593): screens of 2500 and 1250 um,
# 60 rev/min and a gap of 1 mm.
SETTINGS = dict(upper_screen=2.5e-3, lower_screen=1.25e-3,
                mill_speed=1.0, rotor_screen_gap=1.0e-3)  # [m], [rev/s]
# Smallest and largest value of each input in Table 5, converted by hand:
# screens [m], mill speed [rev/s], gap [m] and ribbon solid fraction [-].
PUBLISHED_RANGES = np.array([
    [2.0e-3, 0.8e-3, 25 / 60, 0.5e-3, 0.636],
    [3.15e-3, 1.6e-3, 100 / 60, 1.5e-3, 0.804]])
NUM_RUNS = 29  # [-], Table 5 of Huang et al. (2024)
NUM_TRAINING_RUNS = 23  # [-], section 5.2 of Huang et al. (2024)

# Operation of the page.
FEED_FLOW = 10.0 / SECONDS_PER_HOUR  # [kg/s], 10 kg/h
COMPACTOR_TIMES = (0.0, 3.0, 9.0, 30.0, 300.0)  # [s]

# A few double roundings in products and sums, and in the search for a
# percentile, which stops at four spacings of doubles.
ALGEBRAIC_RTOL = 1e-12  # [-]
# The compactor solves at a relative tolerance of 1e-10; against closed
# forms its tests miss by less than 1e-7.
SOLVE_RTOL = 1e-6  # [-]
# The regression of the page is fitted on inputs scaled to their ranges,
# the check below on the inputs as they are, where the design matrix has a
# condition number of 8e3: the two agreed to 5e-13 over the settings of
# the 29 runs (21 Dec 2026); two digits are kept in reserve.
REGRESSION_RTOL = 1e-10  # [-]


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


def _volume_below(size, parameters):
    """Evaluate Eq. 12 of Huang et al. (2024) with the standard library.

    Parameters
    ----------
    size : float
        Granule size [m].
    parameters : sequence of float
        Fines fraction [-], fines and coarse size [m], fines and coarse
        shape [-].

    Returns
    -------
    float
        Volume fraction of the granules below the size [-].
    """
    fines_fraction, fines_size, coarse_size, fines_shape, coarse_shape = (
        float(value) for value in parameters)
    fines = 1.0 - math.exp(-(size / fines_size) ** fines_shape)  # [-]
    coarse = 1.0 - math.exp(-(size / coarse_size) ** coarse_shape)  # [-]

    return fines_fraction * fines + (1.0 - fines_fraction) * coarse


def _regressed_parameters(runs, inputs):
    """Regress the Weibull parameters on the training runs as they are.

    Parameters
    ----------
    runs : MillingRuns
        The published runs.
    inputs : sequence of float
        Screens [m], mill speed [rev/s], gap [m] and ribbon solid fraction
        [-] at which to evaluate the regression.

    Returns
    -------
    numpy.ndarray
        Fines fraction [-], fines and coarse size [m], fines and coarse
        shape [-] of an ordinary least-squares fit with an intercept,
        shape (5,).
    """
    training = [role == 'training' for role in runs.roles]
    design = np.column_stack([np.ones(sum(training)),
                              runs.inputs[training]])
    coefficients, *_ = np.linalg.lstsq(design, runs.parameters[training],
                                       rcond=None)

    return np.concatenate([[1.0], inputs]) @ coefficients


@pytest.fixture(scope='module')
def page_run():
    """Run the page once, keeping what each block printed.

    Returns
    -------
    tuple
        The namespace after the last block, and the printed text per block.
    """
    namespace = {'__name__': '__ribbon_mill_guide_page__'}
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


def test_measured_granules_are_run_m8_of_the_paper(page_run):
    namespace, printed = page_run
    runs = namespace['runs']
    measured = namespace['measured']
    assert len(runs.names) == NUM_RUNS
    assert list(runs.roles).count('training') == NUM_TRAINING_RUNS
    for name, expected in zip(PARAMETER_NAMES, RUN_M8):
        assert getattr(measured, name) == pytest.approx(
            expected, rel=ALGEBRAIC_RTOL), name

    # The sizes that the page prints, to the micrometre, bracket their
    # volume fractions in the published equation.
    sizes = [float(size) for size in re.search(
        r'd10, d50, d90: (\d+), (\d+), (\d+) um', printed[0]).groups()]
    assert sizes[0] < sizes[1] < sizes[2]
    for size, fraction in zip(sizes, namespace['REPORTED_FRACTIONS']):
        lower = (size - 0.5) / MICROMETRE_PER_METRE  # [m]
        upper = (size + 0.5) / MICROMETRE_PER_METRE  # [m]
        assert (_volume_below(lower, RUN_M8) < fraction
                < _volume_below(upper, RUN_M8))
    below_screen = 100 * _volume_below(SETTINGS['lower_screen'], RUN_M8)
    assert f'{below_screen:.1f} % below the lower screen' in printed[0]


def test_regression_is_the_least_squares_fit_of_the_training_runs(page_run):
    namespace, _ = page_run
    runs = namespace['runs']
    model = namespace['size_model']
    assert namespace['SETTINGS'] == pytest.approx(SETTINGS,
                                                  rel=ALGEBRAIC_RTOL)
    # The ranges that the page states are those that the model enforces.
    np.testing.assert_allclose(model.input_ranges, PUBLISHED_RANGES,
                               rtol=ALGEBRAIC_RTOL)

    medians = []  # [m]
    for name in ('M8', 'M18'):
        inputs = runs.inputs[runs.names.index(name)]
        np.testing.assert_allclose(inputs[:4], list(SETTINGS.values()),
                                   rtol=ALGEBRAIC_RTOL)
        predicted = model.distribution(*inputs)
        expected = _regressed_parameters(runs, inputs)
        for column, parameter in enumerate(PARAMETER_NAMES):
            assert getattr(predicted, parameter) == pytest.approx(
                expected[column], rel=REGRESSION_RTOL), parameter
        medians.append(float(predicted.percentile(0.5)))
        assert _volume_below(medians[-1], expected) == pytest.approx(
            0.5, rel=REGRESSION_RTOL)
    # M18 is the denser ribbon, and its granules are larger.
    assert medians[0] < medians[1]


def test_mill_reads_the_ribbon_of_the_compactor(page_run):
    namespace, _ = page_run
    ribbon = namespace['compactor'].result
    granules = namespace['granules']
    np.testing.assert_array_equal(granules.time, COMPACTOR_TIMES)
    np.testing.assert_allclose(granules.mass_flow, ribbon.mass_flow,
                               rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(granules.mass_frac[:, :2],
                               ribbon.mass_frac[:, :2], rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(granules.ribbon_solid_fraction,
                               ribbon.solid_fraction, rtol=ALGEBRAIC_RTOL)
    # At the balanced roll speed the rolls pass the feed before the step.
    assert granules.mass_flow[0] == pytest.approx(FEED_FLOW, rel=SOLVE_RTOL)
    # The ribbon becomes denser through the step and stays inside the runs.
    assert np.all(np.diff(ribbon.solid_fraction[:4]) > 0)
    assert ribbon.solid_fraction[-1] - ribbon.solid_fraction[0] > 0.09
    assert ribbon.solid_fraction[-1] < PUBLISHED_RANGES[1, -1]

    runs = namespace['runs']
    for row, solid_fraction in enumerate(ribbon.solid_fraction):
        expected = _regressed_parameters(
            runs, [*SETTINGS.values(), solid_fraction])
        for column, parameter in enumerate(PARAMETER_NAMES):
            assert getattr(granules, parameter)[row] == pytest.approx(
                expected[column], rel=REGRESSION_RTOL), parameter
        for name, fraction in (('d10', 0.10), ('d50', 0.50), ('d90', 0.90)):
            assert _volume_below(getattr(granules, name)[row], expected) == (
                pytest.approx(fraction, rel=REGRESSION_RTOL)), name
    assert np.all(np.diff(granules.d50[:4]) > 0)
    assert np.all(np.diff(granules.fines_fraction[:4]) < 0)


def test_final_granules_are_those_of_the_last_time(page_run):
    namespace, printed = page_run
    final = namespace['final']
    granules = namespace['granules']
    assert isinstance(final, BimodalWeibull)
    parameters = [getattr(granules, name)[-1] for name in PARAMETER_NAMES]
    for name, expected in zip(PARAMETER_NAMES, parameters):
        assert getattr(final, name) == expected
    below = 100 * _volume_below(500.0e-6, parameters)  # [%]
    assert f'{below:.1f} % below 500 um' in printed[2]


def test_ribbon_denser_than_the_runs_is_refused(page_run):
    namespace, printed = page_run
    mill = namespace['mill']
    assert namespace['dense'].Outlet.solid_fraction > PUBLISHED_RANGES[1, -1]
    assert "'ribbon_solid_fraction'" in printed[3]
    # The refused solve left the mill at the end of its solve at 60 bar.
    assert mill.elapsed_time == COMPACTOR_TIMES[-1]
    assert mill.result is namespace['granules']
    assert mill.result.ribbon_solid_fraction[-1] < PUBLISHED_RANGES[1, -1]


def test_given_distribution_passes_the_feed_as_measured_granules(page_run):
    namespace, _ = page_run
    result = namespace['fixed'].result
    np.testing.assert_allclose(result.mass_flow, FEED_FLOW,
                               rtol=ALGEBRAIC_RTOL)
    for name, expected in zip(PARAMETER_NAMES, RUN_M8):
        np.testing.assert_allclose(getattr(result, name), expected,
                                   rtol=ALGEBRAIC_RTOL)
    assert _volume_below(result.d50[-1], RUN_M8) == pytest.approx(
        0.5, rel=ALGEBRAIC_RTOL)
    assert np.all(np.isnan(result.ribbon_solid_fraction))


def test_page_states_that_its_values_are_not_fitted():
    text = re.sub(r'\s+', ' ', PAGE.read_text(encoding='utf-8'))
    assert '**not fitted**' in text


def test_pages_are_linked():
    assert 'ribbon_mill' in INDEX.read_text(encoding='utf-8').split()
    assert ':doc:`ribbon_mill`' in COMPACTOR_PAGE.read_text(encoding='utf-8')
    assert ':doc:`roller_compactor`' in PAGE.read_text(encoding='utf-8')
