"""Execute the content uniformity guide and check its numbers by hand.

Scope: ``doc/online_docs/examples/content_uniformity.rst``. Its
``testcode`` directives run in document order in one namespace, and each
one's printed output must equal the ``testoutput`` that follows it. The
page writes a copy of the shipped property database to a temporary folder
and removes it. Runs on SciPy, without Assimulo, in less than 1 s.
"""

import math
from pathlib import Path
import re
import textwrap

import numpy as np
import pytest

from test_content_uniformity_law import (ALGEBRAIC_RTOL, API_DENSITY,
                                         API_FRACTION, API_PARTICLE_MASS,
                                         CV_FINE_EXCIPIENT,
                                         CV_WITH_EXCIPIENT,
                                         EXCIPIENT_D63, EXCIPIENT_DENSITY,
                                         EXCIPIENT_PARTICLE_MASS, HAND_RTOL,
                                         HILDEN_DENSITY,
                                         KILOGRAM_PER_MICROGRAM,
                                         KILOGRAM_PER_MILLIGRAM,
                                         METRE_PER_MICROMETRE,
                                         SI_PER_GRAM_PER_CM3, TABLET_MASS,
                                         _pharmapy_2_cv_percent)
from test_tablet_press_unit import PRODUCTION, SOLVE_RTOL
from test_tablet_press_unit import TABLET_MASS as PRESS_TABLET_MASS

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / 'doc/online_docs/examples/content_uniformity.rst'
PRESS_PAGE = ROOT / 'doc/online_docs/examples/tablet_press.rst'
INDEX = ROOT / 'doc/online_docs/examples/index.rst'
DOCSTRINGS_INDEX = ROOT / 'doc/online_docs/docstrings/index.rst'
DOCSTRINGS_PAGE = ROOT / 'doc/online_docs/docstrings/tablet_quality.rst'
# Directives of the page: particles, variation of the dose, density and
# shape, tablets of a press, published values.
NUM_BLOCKS = 5  # [-]

SECONDS_PER_MINUTE = 60.0  # [s/min], exact

# Example crystals of the page: a number density that is lognormal with a
# median of 60 um and a geometric standard deviation of 1.5, on a grid of
# 1 to 500 um in steps of 1 um, as cubes (the default kv of a SolidPhase).
GRID_SIZES = tuple(range(1, 501))  # [um]
NUMBER_MEDIAN = 60.0  # [um]
CRYSTAL_WIDTH = 1.5  # [-]
CUBE_SHAPE_FACTOR = 1.0  # [-]
# The trapezoidal rule on that grid, sum(n * d**6) / sum(n * d**3) with
# half weights at both ends; see ``_grid_d63``.
PAGE_API_D63 = 125.6250  # [um]
# 1460 * 1 * (125.6250e-6) ** 3.
PAGE_API_PARTICLE_MASS = 2.894550e-9  # [kg]
# Drug loads of the page's tablets of 160 mg.
DRUG_LOADS = (0.01, 0.05, 0.10, 0.25)  # [-]
# Bulk density of the API: Table 1 of Shahab et al. (2026, Comput. Chem.
# Eng. 209:109593), the density that their code passes to Eq. 5.
API_BULK_DENSITY = 280.0  # [kg/m**3]

# Press of the page: the press of ``test_tablet_press_unit.py``, whose
# tablet mass and production are imported above, on a charge with 5 % API
# that is fed the blend with 10 % at the production.
CHARGE_MASS = 0.36  # [kg]
CHARGE_API_FRACTION = 0.05  # [-]
FEED_API_FRACTION = 0.10  # [-]
PRESS_TIMES = (0.0, 120.0, 300.0, 600.0, 1800.0)  # [s]

# Values that Hilden et al. (2012, J. Pharm. Sci. 101:2364) publish: the
# D[6,3] of a powder with 5 % of its volume at 100 um over fines of 0.1 um,
# that of a lognormal powder with a median of 50 um and a width of 1.44,
# and the variation of a dose of 0.5 mg with a D[6,3] of 66 um (Table 1).
HILDEN_BIDISPERSE_D63 = 36.8  # [um]
HILDEN_LOGNORMAL_D63 = 61.0  # [um]
HILDEN_VARIATION = 2.0  # [%]

# Sums of 500 terms of one sign in double precision.
QUADRATURE_RTOL = 1e-10  # [-]
# [-], share of D[6,3] that the page's grid may miss against the lognormal
# law without an upper size. The grid ends at 500 um, 2.8 geometric
# standard deviations above the median of the sixth moment, 60 um *
# exp(6 * log(1.5) ** 2) = 161 um, which cuts 0.26 % of that moment and a
# third of that share of D[6,3]. The measured miss is 0.085 %.
TRUNCATION_ALLOWANCE = 2e-3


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


def _grid_d63():
    """Evaluate the D[6,3] of the page's crystals with the standard library.

    Returns
    -------
    float
        ``(sum(n * d**6) / sum(n * d**3)) ** (1 / 3)`` [um] by the
        trapezoidal rule on ``GRID_SIZES``, with the number density
        ``n = exp(-log(d / median)**2 / (2 * log(width)**2)) / d`` [#/um]
        up to a factor that cancels. The volume of a particle goes with
        ``d**3``, so the fraction of the volume at a size goes with
        ``n * d**3``.
    """
    log_width = math.log(CRYSTAL_WIDTH)  # [-]
    numbers = [math.exp(-math.log(size / NUMBER_MEDIAN) ** 2
                        / (2.0 * log_width ** 2)) / size
               for size in GRID_SIZES]  # [#/um]
    weights = [0.5] + [1.0] * (len(GRID_SIZES) - 2) + [0.5]  # [um]
    sixth_moment = math.fsum(
        weight * number * size ** 6
        for weight, number, size in zip(weights, numbers, GRID_SIZES))
    third_moment = math.fsum(
        weight * number * size ** 3
        for weight, number, size in zip(weights, numbers, GRID_SIZES))

    return (sixth_moment / third_moment) ** (1.0 / 3.0)


def _variation(tablet_mass, api_fraction, api_particle_mass,
               excipient_particle_mass=0.0):
    """Evaluate the law of the page with the standard library.

    Parameters
    ----------
    tablet_mass : float
        Mass of a tablet [kg].
    api_fraction : float
        Mass fraction of API in the tablets [-], above zero.
    api_particle_mass : float
        Mean of the masses of the API particles weighted by mass [kg].
    excipient_particle_mass : float, optional
        The same mean of the excipient particles [kg].

    Returns
    -------
    float
        Standard deviation of the dose over its mean [-]: the square root
        of ``(1 - x)**2 * w_api / (x * W) + (1 - x) * w_exc / W``.
    """
    excipient_load = 1.0 - api_fraction  # [-]

    return math.sqrt(
        excipient_load ** 2 * api_particle_mass
        / (api_fraction * tablet_mass)
        + excipient_load * excipient_particle_mass / tablet_mass)


def _washed_out_fraction(time):
    """Evaluate the API fraction of the page's hopper at a time.

    Parameters
    ----------
    time : float
        Time since the start of the feed [s].

    Returns
    -------
    float
        Mass fraction of API in the hopper [-]. A well mixed hopper of
        constant mass ``M`` that is fed and emptied at the flow ``F``
        relaxes from the fraction of its charge to that of its feed as
        ``exp(-F * time / M)``.
    """
    residence_time = CHARGE_MASS / PRODUCTION  # [s]

    return FEED_API_FRACTION + (
        CHARGE_API_FRACTION - FEED_API_FRACTION) * math.exp(
            -time / residence_time)


@pytest.fixture(scope='module')
def page_run():
    """Run the page once, keeping what each block printed.

    Yields
    ------
    tuple
        The namespace after the last block, and the printed text per block.

    Notes
    -----
    A block of the page removes its copy of the database. The fixture
    removes it only after the tests of this module, so that they see what
    the page left, and also when a block fails.
    """
    namespace = {'__name__': '__content_uniformity_guide_page__'}
    printed = []
    try:
        for source in _blocks('testcode'):
            lines = []
            namespace['print'] = lambda *values: lines.append(
                ' '.join(str(value) for value in values))
            exec(compile(source, f'{PAGE.name}:testcode', 'exec'), namespace)
            printed.append('\n'.join(lines))
        yield namespace, printed
    finally:
        if 'database_folder' in namespace:
            namespace['database_folder'].cleanup()


def test_page_has_matching_code_and_output_blocks():
    assert len(_blocks('testcode')) == len(_blocks('testoutput')) == NUM_BLOCKS


def test_every_block_prints_what_the_page_shows(page_run):
    _, printed = page_run
    assert list(printed) == list(_blocks('testoutput'))


def test_hand_evaluation_agrees_with_the_hand_values():
    """Anchor the evaluation that the tests below compare the page with."""
    assert _grid_d63() == pytest.approx(PAGE_API_D63, rel=HAND_RTOL)
    assert (API_DENSITY * CUBE_SHAPE_FACTOR
            * (PAGE_API_D63 * METRE_PER_MICROMETRE) ** 3) == pytest.approx(
                PAGE_API_PARTICLE_MASS, rel=HAND_RTOL)
    # The constructed case of ``test_content_uniformity_law.py``.
    assert _variation(TABLET_MASS, API_FRACTION,
                      API_PARTICLE_MASS) == pytest.approx(CV_FINE_EXCIPIENT,
                                                          rel=HAND_RTOL)
    assert _variation(TABLET_MASS, API_FRACTION, API_PARTICLE_MASS,
                      EXCIPIENT_PARTICLE_MASS) == pytest.approx(
                          CV_WITH_EXCIPIENT, rel=HAND_RTOL)


def test_particles_are_read_from_the_crystals_and_the_lognormal(page_run):
    namespace, printed = page_run
    np.testing.assert_array_equal(namespace['size_grid'], GRID_SIZES)
    crystals = namespace['crystals']
    assert crystals.kv == CUBE_SHAPE_FACTOR
    api = namespace['api']
    assert api.d63 == pytest.approx(_grid_d63() * METRE_PER_MICROMETRE,
                                    rel=QUADRATURE_RTOL)
    assert api.particle_density == pytest.approx(API_DENSITY,
                                                 rel=ALGEBRAIC_RTOL)
    assert api.shape_factor == CUBE_SHAPE_FACTOR
    assert api.mean_particle_mass == pytest.approx(PAGE_API_PARTICLE_MASS,
                                                   rel=HAND_RTOL)
    # The grid holds the lognormal crystals but for their largest sizes.
    unbounded_d63 = NUMBER_MEDIAN * math.exp(
        4.5 * math.log(CRYSTAL_WIDTH) ** 2)  # [um]
    assert 0.0 < 1.0 - _grid_d63() / unbounded_d63 < TRUNCATION_ALLOWANCE

    excipient = namespace['excipient']
    assert excipient.d63 == pytest.approx(EXCIPIENT_D63, rel=HAND_RTOL)
    assert excipient.particle_density == pytest.approx(EXCIPIENT_DENSITY,
                                                       rel=ALGEBRAIC_RTOL)
    assert excipient.shape_factor == pytest.approx(math.pi / 6.0,
                                                   rel=ALGEBRAIC_RTOL)
    assert excipient.mean_particle_mass == pytest.approx(
        EXCIPIENT_PARTICLE_MASS, rel=HAND_RTOL)

    assert printed[0].splitlines() == [
        f'API: D[6,3] {PAGE_API_D63:.1f} um, density {API_DENSITY:.0f} '
        f'kg/m3, shape factor {CUBE_SHAPE_FACTOR:.3f}, particle mass '
        f'{PAGE_API_PARTICLE_MASS / KILOGRAM_PER_MICROGRAM:.2f} ug',
        f'excipient: D[6,3] {EXCIPIENT_D63 / METRE_PER_MICROMETRE:.1f} um, '
        f'density {EXCIPIENT_DENSITY:.0f} kg/m3, shape factor '
        f'{math.pi / 6.0:.3f}, particle mass '
        f'{EXCIPIENT_PARTICLE_MASS / KILOGRAM_PER_MICROGRAM:.2f} ug']


def test_variation_falls_with_the_dose_and_counts_the_excipient(page_run):
    namespace, printed = page_run
    assert namespace['uniformity'].api_particle_mass == pytest.approx(
        PAGE_API_PARTICLE_MASS, rel=HAND_RTOL)
    assert namespace['uniformity'].excipient_particle_mass == pytest.approx(
        EXCIPIENT_PARTICLE_MASS, rel=HAND_RTOL)
    assert namespace['fine_excipient'].excipient_particle_mass == 0.0
    assert namespace['TABLET_MASS'] == pytest.approx(TABLET_MASS,
                                                     rel=ALGEBRAIC_RTOL)

    lines = printed[1].splitlines()
    assert len(lines) == len(DRUG_LOADS)
    variations = []  # [-]
    excipient_effects = []  # [-]
    for line, api_fraction in zip(lines, DRUG_LOADS):
        dose = api_fraction * TABLET_MASS  # [kg]
        variation = _variation(TABLET_MASS, api_fraction,
                               PAGE_API_PARTICLE_MASS,
                               EXCIPIENT_PARTICLE_MASS)  # [-]
        api_only = _variation(TABLET_MASS, api_fraction,
                              PAGE_API_PARTICLE_MASS)  # [-]
        variations.append(variation)
        excipient_effects.append(variation / api_only)
        assert line == (
            f'{100 * api_fraction:.0f} % API, dose '
            f'{dose / KILOGRAM_PER_MILLIGRAM:.1f} mg: '
            f'{dose / PAGE_API_PARTICLE_MASS:.0f} particles, variation '
            f'{100 * variation:.2f} %, {100 * api_only:.2f} % with fine '
            'excipient')
    # What the page states below the block.
    assert np.all(np.diff(variations) < 0)
    assert np.all(np.diff(excipient_effects) > 0)


def test_bulk_density_and_spheres_lower_the_variation(page_run):
    namespace, printed = page_run
    assert namespace['API_BULK_DENSITY'] == API_BULK_DENSITY
    assert namespace['API_FRACTION'] == API_FRACTION
    d63 = PAGE_API_D63 * METRE_PER_MICROMETRE  # [m]
    sphere_volume = math.pi / 6.0 * d63 ** 3  # [m**3]
    cases = (('cubes, true density', PAGE_API_PARTICLE_MASS),
             ('spheres, true density', API_DENSITY * sphere_volume),
             ('spheres, bulk density', API_BULK_DENSITY * sphere_volume))
    variations = [_variation(TABLET_MASS, API_FRACTION, particle_mass)
                  for _, particle_mass in cases]  # [-]
    assert printed[2].splitlines() == [
        f'{name}: {100 * variation:.2f} %'
        for (name, _), variation in zip(cases, variations)]

    # The last case is Eq. 5 as the code of PharmaPy 2.0 evaluates it.
    as_pharmapy_2 = _pharmapy_2_cv_percent(
        API_FRACTION, TABLET_MASS / KILOGRAM_PER_MILLIGRAM, [PAGE_API_D63],
        [1.0], API_BULK_DENSITY / SI_PER_GRAM_PER_CM3)  # [%]
    assert 100 * variations[2] == pytest.approx(as_pharmapy_2,
                                                rel=ALGEBRAIC_RTOL)
    # The page gives the effect of the bulk density with two digits.
    density_factor = math.sqrt(API_DENSITY / API_BULK_DENSITY)  # [-]
    assert variations[1] / variations[2] == pytest.approx(
        density_factor, rel=ALGEBRAIC_RTOL)
    text = re.sub(r'\s+', ' ', PAGE.read_text(encoding='utf-8'))
    assert f'a factor of {density_factor:.1f}.' in text


def test_tablets_of_the_press_follow_the_washout_of_the_charge(page_run):
    namespace, printed = page_run
    press = namespace['press']
    assert press.tablet_mass == pytest.approx(PRESS_TABLET_MASS,
                                              rel=HAND_RTOL)
    assert press.production_rate == pytest.approx(PRODUCTION, rel=HAND_RTOL)
    assert namespace['CHARGE_MASS'] == CHARGE_MASS
    # The page gives the residence time of the hopper as about 3.5 min.
    residence_time = CHARGE_MASS / PRODUCTION  # [s]
    assert f'{residence_time / SECONDS_PER_MINUTE:.1f}' == '3.5'
    text = re.sub(r'\s+', ' ', PAGE.read_text(encoding='utf-8'))
    assert 'about 3.5 minutes each' in text

    profile = namespace['profile']
    assert set(profile) == {'time', 'dose', 'coefficient_of_variation',
                            'effective_particles'}
    np.testing.assert_array_equal(profile['time'], PRESS_TIMES)
    lines = printed[3].splitlines()
    assert len(lines) == len(PRESS_TIMES)
    for row, time in enumerate(PRESS_TIMES):
        api_fraction = _washed_out_fraction(time)  # [-]
        dose = api_fraction * PRESS_TABLET_MASS  # [kg]
        variation = _variation(PRESS_TABLET_MASS, api_fraction,
                               PAGE_API_PARTICLE_MASS,
                               EXCIPIENT_PARTICLE_MASS)  # [-]
        assert profile['dose'][row] == pytest.approx(dose, rel=SOLVE_RTOL)
        assert profile['coefficient_of_variation'][row] == pytest.approx(
            variation, rel=SOLVE_RTOL)
        assert profile['effective_particles'][row] == pytest.approx(
            dose / PAGE_API_PARTICLE_MASS, rel=SOLVE_RTOL)
        assert lines[row] == (
            f'{time:.0f} s: dose {dose / KILOGRAM_PER_MILLIGRAM:.2f} mg, '
            f'variation {100 * variation:.2f} %')
    # The dose rises from 5 % of the tablet to 10 %, as the page states.
    assert profile['dose'][0] == pytest.approx(
        CHARGE_API_FRACTION * PRESS_TABLET_MASS, rel=SOLVE_RTOL)
    assert np.all(np.diff(profile['dose']) > 0)
    assert f"{100 * profile['dose'][-1] / PRESS_TABLET_MASS:.1f}" == '10.0'


def test_published_values_are_reproduced(page_run):
    namespace, printed = page_run
    assert namespace['HILDEN_DENSITY'] == HILDEN_DENSITY
    assert namespace['lognormal'].particle_density == HILDEN_DENSITY
    assert printed[4].splitlines() == [
        f'bidisperse D[6,3] {HILDEN_BIDISPERSE_D63:.1f} um',
        f'lognormal D[6,3] {HILDEN_LOGNORMAL_D63:.0f} um',
        f'0.5 mg dose: {HILDEN_VARIATION:.1f} %']


def test_page_removes_its_copy_of_the_database(page_run):
    namespace, _ = page_run
    assert Path(namespace['shipped_data']).is_file()
    assert not Path(namespace['path_data']).exists()
    assert not Path(namespace['database_folder'].name).exists()


def test_page_states_that_its_sizes_are_not_measured():
    text = re.sub(r'\s+', ' ', PAGE.read_text(encoding='utf-8'))
    assert '**not measured**' in text


def test_pages_are_linked():
    assert 'content_uniformity' in INDEX.read_text(encoding='utf-8').split()
    assert ':doc:`tablet_press`' in PAGE.read_text(encoding='utf-8')
    assert ':doc:`content_uniformity`' in PRESS_PAGE.read_text(
        encoding='utf-8')
    assert 'tablet_quality.rst' in DOCSTRINGS_INDEX.read_text(
        encoding='utf-8').split()
    assert ('.. automodule:: PharmaPy.TabletQuality'
            in DOCSTRINGS_PAGE.read_text(encoding='utf-8'))
