"""Two-mode Weibull distribution of ``PharmaPy.Mills.BimodalWeibull``.

The cumulative distribution, its density and its percentiles are checked
against the published equation written with the standard library, against
closed forms of one mode and of a mixture whose percentile solves a
quadratic, and against each other. The fixtures are five of the measured
granule size distributions of Huang et al. (2024, Comput. Chem. Eng.
183:108586). Sizes are in m unless a name says otherwise.
"""

import math
import warnings
from collections import namedtuple

import numpy as np
import pytest
from scipy.integrate import quad

from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.Mills import BimodalWeibull

pytestmark = pytest.mark.unit

METRE_PER_MICROMETRE = 1.0e-6  # [m/um], exact
# A few double roundings in products, powers and exponentials, and the
# three digits that 1 - exp(-t) loses at the smallest sizes tested.
ALGEBRAIC_RTOL = 1e-12  # [-]
# A rounding of 1e-16 in the volume fraction moves a percentile by that
# over the slope size * density, which is 0.09 or more at the volume
# fractions tested here.
PERCENTILE_RTOL = 1e-12  # [-]
# SciPy's quad integrates to a relative error of 1.5e-8 by default.
QUADRATURE_RTOL = 1e-7  # [-]
# [-], halvings of the reference bisection: more than the 52 bits of a
# double plus the 5 bits of its starting bracket.
REFERENCE_HALVINGS = 80
# [-], upper end of the reference bracket in units of the coarse size
# parameter: the coarse mode holds all but exp(-10 ** m) of its volume
# below it.
REFERENCE_BRACKET = 10.0
# [-], the percentiles D5, D10, ... D95 that Huang et al. (2024) compare.
PUBLISHED_FRACTIONS = tuple(step / 20 for step in range(1, 20))

# Table 5 of Huang et al. (2024): volume fraction of the fines mode [-],
# size parameters of the fines and the coarse mode [um] and their shape
# parameters [-], fitted to granules measured by image analysis.
Granules = namedtuple('Granules', 'name fines_fraction fines_size_um '
                      'coarse_size_um fines_shape coarse_shape')
MEASURED = (
    # Steepest coarse mode of the table, nearly one mode.
    Granules('M1', 0.892, 592.0, 714.0, 2.24, 11.95),
    # Equal size parameters and the flattest coarse mode.
    Granules('M3', 0.850, 604.0, 604.0, 2.85, 1.48),
    # Mill settings of Shahab et al. (2026) at the two ribbon densities.
    Granules('M8', 0.305, 468.0, 978.0, 2.66, 4.06),
    Granules('M18', 0.247, 417.0, 1126.0, 2.30, 4.38),
    # Smallest fines mode of the table.
    Granules('M29', 0.154, 497.0, 1382.0, 2.33, 4.45),
)
RUN_IDS = [run.name for run in MEASURED]

# A hand mixture whose percentiles solve a quadratic: equal shapes of two
# and a coarse size parameter of sqrt(2) times the fines one.
HAND_FINES_FRACTION = 0.4  # [-]
HAND_FINES_SIZE = 300.0e-6  # [m]
HAND_COARSE_SIZE = math.sqrt(2.0) * HAND_FINES_SIZE  # [m]
HAND_SHAPE = 2.0  # [-]


def _distribution(run):
    """Build the distribution of a measured run.

    Parameters
    ----------
    run : Granules
        A row of ``MEASURED``, with sizes in um.

    Returns
    -------
    BimodalWeibull
        The distribution with size parameters in m.
    """
    return BimodalWeibull(
        run.fines_fraction, run.fines_size_um * METRE_PER_MICROMETRE,
        run.coarse_size_um * METRE_PER_MICROMETRE, run.fines_shape,
        run.coarse_shape)


def _published_cumulative(size_um, run):
    """Evaluate Eq. 12 of Huang et al. (2024) with the standard library.

    Parameters
    ----------
    size_um : float
        Granule size [um].
    run : Granules
        A row of ``MEASURED``.

    Returns
    -------
    float
        Volume fraction below the size [-].
    """
    fines = 1 - math.exp(
        -(size_um / run.fines_size_um) ** run.fines_shape)  # [-]
    coarse = 1 - math.exp(
        -(size_um / run.coarse_size_um) ** run.coarse_shape)  # [-]

    return run.fines_fraction * fines + (1 - run.fines_fraction) * coarse


def _bisected_percentile_um(fraction, run):
    """Invert the published equation by bisection from zero size.

    Parameters
    ----------
    fraction : float
        Volume fraction [-], between 0 and 1.
    run : Granules
        A row of ``MEASURED``.

    Returns
    -------
    float
        Size below which the volume fraction lies [um].
    """
    lower = 0.0  # [um]
    upper = REFERENCE_BRACKET * run.coarse_size_um  # [um]
    for _ in range(REFERENCE_HALVINGS):
        middle = 0.5 * (lower + upper)  # [um]
        if _published_cumulative(middle, run) < fraction:
            lower = middle
        else:
            upper = middle

    return 0.5 * (lower + upper)


@pytest.mark.parametrize('run', MEASURED, ids=RUN_IDS)
def test_cumulative_is_the_published_equation(run):
    sizes_um = np.array([40.0, 250.0, 604.0, 1100.0, 2400.0])  # [um]
    expected = [_published_cumulative(size, run) for size in sizes_um]  # [-]

    computed = _distribution(run).cumulative(
        sizes_um * METRE_PER_MICROMETRE)  # [-]

    np.testing.assert_allclose(computed, expected, rtol=ALGEBRAIC_RTOL)


@pytest.mark.parametrize('run', MEASURED, ids=RUN_IDS)
def test_percentiles_invert_the_published_equation(run):
    expected_um = [_bisected_percentile_um(fraction, run)
                   for fraction in PUBLISHED_FRACTIONS]  # [um]

    computed = _distribution(run).percentile(PUBLISHED_FRACTIONS)  # [m]

    np.testing.assert_allclose(computed / METRE_PER_MICROMETRE, expected_um,
                               rtol=PERCENTILE_RTOL)
    assert np.all(np.diff(computed) > 0)


def test_percentile_of_a_hand_mixture_solves_a_quadratic():
    # With w = exp(-(x / p2) ** 2), the fines mode holds 1 - w ** 2 below x
    # and the mixture a1 * (1 - w ** 2) + (1 - a1) * (1 - w), so that
    # a1 * w ** 2 + (1 - a1) * w - (1 - fraction) = 0.
    fractions = np.array([0.1, 0.5, 0.9])  # [-]
    coarse_above = (
        -(1 - HAND_FINES_FRACTION)
        + np.sqrt((1 - HAND_FINES_FRACTION) ** 2
                  + 4 * HAND_FINES_FRACTION * (1 - fractions))
    ) / (2 * HAND_FINES_FRACTION)  # [-], w
    expected = HAND_COARSE_SIZE * np.sqrt(-np.log(coarse_above))  # [m]

    computed = BimodalWeibull(
        HAND_FINES_FRACTION, HAND_FINES_SIZE, HAND_COARSE_SIZE, HAND_SHAPE,
        HAND_SHAPE).percentile(fractions)  # [m]

    np.testing.assert_allclose(computed, expected, rtol=PERCENTILE_RTOL)


@pytest.mark.parametrize('fines_fraction, size, shape', [
    (1.0, HAND_FINES_SIZE, 2.5), (0.0, 3 * HAND_FINES_SIZE, 4.0)],
    ids=['fines_only', 'coarse_only'])
def test_one_mode_alone_has_the_weibull_closed_forms(fines_fraction, size,
                                                     shape):
    distribution = BimodalWeibull(
        fines_fraction, HAND_FINES_SIZE, 3 * HAND_FINES_SIZE, 2.5, 4.0)
    fractions = np.array([0.05, 0.5, 0.95])  # [-]

    # A Weibull mode holds 1 - 1 / e of its volume below its size
    # parameter, where its density is shape / size / e.
    assert distribution.cumulative(size) == pytest.approx(
        1 - math.exp(-1), rel=ALGEBRAIC_RTOL)
    assert distribution.density(size) == pytest.approx(
        shape / size * math.exp(-1), rel=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(
        distribution.percentile(fractions),
        size * (-np.log(1 - fractions)) ** (1 / shape),
        rtol=PERCENTILE_RTOL)


def test_density_at_a_shared_size_parameter_weighs_the_two_shapes():
    run = MEASURED[1]
    assert run.fines_size_um == run.coarse_size_um
    size = run.fines_size_um * METRE_PER_MICROMETRE  # [m]
    # Both modes are at their size parameter, where each has the density
    # shape / size / e.
    expected = (run.fines_fraction * run.fines_shape
                + (1 - run.fines_fraction) * run.coarse_shape
                ) / size * math.exp(-1)  # [1/m]

    assert _distribution(run).density(size) == pytest.approx(
        expected, rel=ALGEBRAIC_RTOL)


@pytest.mark.parametrize('run', MEASURED, ids=RUN_IDS)
def test_density_integrates_to_the_cumulative_distribution(run):
    distribution = _distribution(run)
    low, high = distribution.percentile([0.2, 0.7])  # [m]

    held, _ = quad(distribution.density, low, high,
                   epsrel=QUADRATURE_RTOL)  # [-]

    assert held == pytest.approx(
        distribution.cumulative(high) - distribution.cumulative(low),
        rel=QUADRATURE_RTOL)
    assert held == pytest.approx(0.5, rel=QUADRATURE_RTOL)


@pytest.mark.parametrize('run', MEASURED, ids=RUN_IDS)
def test_distribution_starts_empty_and_ends_full(run):
    distribution = _distribution(run)
    far = (REFERENCE_BRACKET * run.coarse_size_um
           * METRE_PER_MICROMETRE)  # [m]

    assert distribution.cumulative(0.0) == 0.0
    assert distribution.density(0.0) == 0.0
    # The flattest mode of the table still holds all but exp(-10 ** 1.48)
    # of its volume below ten size parameters.
    assert distribution.cumulative(far) == pytest.approx(
        1.0, abs=ALGEBRAIC_RTOL)


def test_density_stays_finite_far_above_a_narrow_fines_mode():
    """A fines mode at 10 um with a shape of 200, a hundred sizes below.

    The fines ratio of 100 to the power 199 is 1e398, beyond the largest
    double, times an exponential of zero. Only the coarse mode is left.
    """
    coarse_size = 1.0e-3  # [m]
    narrow = BimodalWeibull([0.5, 0.2], 1.0e-5, coarse_size, 200.0, 2.0)

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        density = narrow.density([1.0e-5, coarse_size])  # [1/m]
        below = narrow.cumulative(coarse_size)  # [-]

    # A mode at its size parameter has the density shape / size / e; the
    # coarse one is at a hundredth of its size in the first column.
    coarse_start = 2.0 / coarse_size * 0.01 * math.exp(-1.0e-4)  # [1/m]
    fines_peak = 200.0 / 1.0e-5 * math.exp(-1)  # [1/m]
    coarse_peak = 2.0 / coarse_size * math.exp(-1)  # [1/m]
    np.testing.assert_allclose(
        density, [[0.5 * fines_peak + 0.5 * coarse_start, 0.5 * coarse_peak],
                  [0.2 * fines_peak + 0.8 * coarse_start, 0.8 * coarse_peak]],
        rtol=ALGEBRAIC_RTOL)
    # All of the fines and 1 - 1 / e of the coarse mode.
    np.testing.assert_allclose(
        below, [1 - 0.5 * math.exp(-1), 1 - 0.8 * math.exp(-1)],
        rtol=ALGEBRAIC_RTOL)


def test_results_have_one_row_per_distribution_and_one_column_per_point():
    runs = MEASURED[2:]
    several = BimodalWeibull(
        [run.fines_fraction for run in runs],
        [run.fines_size_um * METRE_PER_MICROMETRE for run in runs],
        [run.coarse_size_um * METRE_PER_MICROMETRE for run in runs],
        [run.fines_shape for run in runs],
        [run.coarse_shape for run in runs])
    sizes = np.array([150.0, 500.0, 900.0, 1600.0]) \
        * METRE_PER_MICROMETRE  # [m]
    fractions = np.array([0.1, 0.9])  # [-]

    assert several.shape == (len(runs),)
    assert several.cumulative(sizes).shape == (len(runs), sizes.size)
    assert several.density(sizes).shape == (len(runs), sizes.size)
    assert several.percentile(fractions).shape == (len(runs),
                                                   fractions.size)
    for row, run in enumerate(runs):
        single = _distribution(run)
        np.testing.assert_array_equal(several.cumulative(sizes)[row],
                                      single.cumulative(sizes))
        np.testing.assert_array_equal(several.density(sizes)[row],
                                      single.density(sizes))
        np.testing.assert_allclose(several.percentile(fractions)[row],
                                   single.percentile(fractions),
                                   rtol=PERCENTILE_RTOL)

    grid = sizes.reshape(2, 2)  # [m]
    assert several.cumulative(grid).shape == (len(runs), 2, 2)
    np.testing.assert_array_equal(several.cumulative(grid)[1, 1],
                                  several.cumulative(sizes)[1, 2:])
    assert several.cumulative(sizes[0]).shape == (len(runs),)
    assert several.percentile(0.5).shape == (len(runs),)


def test_one_distribution_at_one_point_gives_a_number():
    distribution = _distribution(MEASURED[2])
    size = 700.0 * METRE_PER_MICROMETRE  # [m]

    assert distribution.shape == ()
    assert np.ndim(distribution.cumulative(size)) == 0
    assert np.ndim(distribution.density(size)) == 0
    assert np.ndim(distribution.percentile(0.5)) == 0
    assert distribution.cumulative(distribution.percentile(0.5)) \
        == pytest.approx(0.5, rel=PERCENTILE_RTOL)


def test_a_scalar_parameter_is_shared_by_all_distributions():
    fines_fractions = np.array([0.2, 0.5, 0.8])  # [-]
    shared = BimodalWeibull(fines_fractions, HAND_FINES_SIZE,
                            HAND_COARSE_SIZE, 2.5, 4.0)

    assert shared.shape == (3,)
    np.testing.assert_array_equal(shared.coarse_size,
                                  np.full(3, HAND_COARSE_SIZE))
    medians = shared.percentile(0.5)  # [m]
    for row, fines_fraction in enumerate(fines_fractions):
        single = BimodalWeibull(fines_fraction, HAND_FINES_SIZE,
                                HAND_COARSE_SIZE, 2.5, 4.0)
        assert medians[row] == pytest.approx(single.percentile(0.5),
                                             rel=PERCENTILE_RTOL)
    # More fines give a smaller median.
    assert np.all(np.diff(medians) < 0)


@pytest.mark.parametrize('changes, name', [
    (dict(fines_fraction=-0.1), 'fines_fraction'),
    (dict(fines_fraction=1.2), 'fines_fraction'),
    (dict(fines_fraction=float('nan')), 'fines_fraction'),
    (dict(fines_size=0.0), 'fines_size'),
    (dict(fines_size=float('inf')), 'fines_size'),
    (dict(coarse_size=-HAND_COARSE_SIZE), 'coarse_size'),
    (dict(coarse_size=0.5 * HAND_FINES_SIZE), 'coarse_size'),
    (dict(fines_shape=1.0), 'fines_shape'),
    (dict(fines_shape=0.0), 'fines_shape'),
    (dict(coarse_shape=1.0), 'coarse_shape'),
    (dict(coarse_shape='steep'), 'coarse_shape'),
])
def test_invalid_parameters_are_refused(changes, name):
    arguments = dict(fines_fraction=HAND_FINES_FRACTION,
                     fines_size=HAND_FINES_SIZE,
                     coarse_size=HAND_COARSE_SIZE, fines_shape=2.5,
                     coarse_shape=4.0)
    arguments.update(changes)

    with pytest.raises(PharmaPyValueError, match=f"'{name}'"):
        BimodalWeibull(**arguments)


def test_error_names_the_first_distribution_outside_the_range():
    with pytest.raises(PharmaPyValueError,
                       match=r"'coarse_shape' must exceed 1.*0\.9 at index "
                             r'\(2,\)'):
        BimodalWeibull(HAND_FINES_FRACTION, HAND_FINES_SIZE,
                       HAND_COARSE_SIZE, 2.5, [4.0, 3.0, 0.9, 0.8])


def test_parameters_of_different_lengths_are_refused():
    with pytest.raises(PharmaPyValueError, match=r'\(3,\).*\(2,\)'):
        BimodalWeibull([0.2, 0.5, 0.8], HAND_FINES_SIZE,
                       [HAND_COARSE_SIZE, 2 * HAND_COARSE_SIZE], 2.5, 4.0)


def test_parameters_on_the_edge_of_their_range_are_accepted():
    for fines_fraction in (0.0, 1.0):
        equal_sizes = BimodalWeibull(fines_fraction, HAND_FINES_SIZE,
                                     HAND_FINES_SIZE, 2.5, 4.0)
        assert equal_sizes.cumulative(HAND_FINES_SIZE) == pytest.approx(
            1 - math.exp(-1), rel=ALGEBRAIC_RTOL)


@pytest.mark.parametrize('method, argument, name', [
    ('cumulative', -1.0e-6, 'size'),
    ('cumulative', float('nan'), 'size'),
    ('density', -1.0e-6, 'size'),
    ('density', float('inf'), 'size'),
    ('percentile', 0.0, 'volume_fraction'),
    ('percentile', 1.0, 'volume_fraction'),
    ('percentile', [0.5, 1.5], 'volume_fraction'),
    ('percentile', float('nan'), 'volume_fraction'),
])
def test_invalid_points_are_refused(method, argument, name):
    distribution = _distribution(MEASURED[2])

    with pytest.raises(PharmaPyValueError, match=f"'{name}'"):
        getattr(distribution, method)(argument)
