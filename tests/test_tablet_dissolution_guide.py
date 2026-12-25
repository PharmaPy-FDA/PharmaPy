"""Execute the tablet dissolution guide and check its numbers by hand.

Scope: ``doc/online_docs/examples/tablet_dissolution.rst``. Its
``testcode`` directives run in document order in one namespace, and each
one's printed output must equal the ``testoutput`` that follows it. The
page writes a copy of the shipped property database to a temporary folder
and removes it. Runs on SciPy, without Assimulo, in about 2 s.
"""

import math
from pathlib import Path
import re
import textwrap

import numpy as np
import pytest

from PharmaPy.TabletDissolution import TIME_RTOL

from test_content_uniformity_guide import (CHARGE_MASS, CRYSTAL_WIDTH,
                                           GRID_SIZES, NUMBER_MEDIAN,
                                           QUADRATURE_RTOL,
                                           _washed_out_fraction)
from test_tablet_compaction_law import DIE_DIAMETER
from test_tablet_dissolution_law import (ALGEBRAIC_RTOL, CONTACT_ANGLE,
                                         HAND_RTOL, METRE_PER_MICROMETRE,
                                         METRE_PER_MILLIMETRE,
                                         METRE_PER_NANOMETRE,
                                         SQUAT_WETTING_TIME,
                                         SURFACE_TENSION, TALL_WETTING_TIME,
                                         VISCOSITY)
from test_tablet_press_unit import SOLVE_RTOL, TRUE_DENSITY_A, TRUE_DENSITY_B
from test_tablet_press_unit import TABLET_MASS as PRESS_TABLET_MASS

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / 'doc/online_docs/examples/tablet_dissolution.rst'
PRESS_PAGE = ROOT / 'doc/online_docs/examples/tablet_press.rst'
INDEX = ROOT / 'doc/online_docs/examples/index.rst'
DOCSTRINGS_PAGE = ROOT / 'doc/online_docs/docstrings/tablet_quality.rst'
# Directives of the page: crystals, a tablet, porosity and release law,
# tablets of a press, sink conditions, published tablets.
NUM_BLOCKS = 6  # [-]

SECONDS_PER_MINUTE = 60.0  # [s/min], exact
KILOGRAM_PER_MILLIGRAM = 1.0e-6  # [kg/mg], exact

# Rate laws of the page for acetaminophen: 30.9 um/min at every size,
# Table 1 of Ferdoush and Gonzalez (2024, Int. J. Pharm. 664:124635), and
# 0.0308 um/s at one micrometre with an exponent of 0.61, Table 4 of Yang
# et al. (2026, Int. J. Pharm. 701:127084).
CONSTANT_RATE = 30.9 / SECONDS_PER_MINUTE  # [um/s]
SIZE_RATE = 0.0308  # [um/s]
SIZE_EXPONENT = 0.61  # [-]
POWDER_TIMES = (30.0, 60.0, 120.0, 300.0)  # [s]

# Laws of the capillary radius of the page: Section 5.2 of Ferdoush and
# Gonzalez (2024), and Table 8 of Yang et al. (2026) with the contact
# angle of their Table 3.
CRITICAL_RADIUS = 9.75  # [nm]
CRITICAL_POROSITY = 0.43  # [-]
RADIUS_EXPONENT = 0.36  # [-]
RADIUS_COEFFICIENT = 5.46  # [um]
SHALLOW_ANGLE = math.radians(88.2)  # [rad]
# Example tablet of the page and the porosities it is pressed to.
TABLET_DIAMETER = 6.0  # [mm]
TABLET_HEIGHT = 5.0  # [mm]
TABLET_POROSITY = 0.30  # [-]
TABLET_TIMES = (10.0, 20.0, 40.0, 60.0, 120.0, 300.0)  # [s]
POROSITIES = (0.15, 0.20, 0.30, 0.40)  # [-]

# Dissolution test of the page: 900 mL of a liquid that dissolves 20
# mg/mL, Sections 3.3 and 4.1 of Yang et al. (2026), or 0.05 mg/mL, their
# Section 4.6, and a dose of 5 mg.
SOLUBILITY = 20.0  # [kg/m**3]
LOW_SOLUBILITY = 0.05  # [kg/m**3]
MEDIUM_VOLUME = 900.0e-6  # [m**3]
DOSE = 5.0e-6  # [kg]

# Press of the page: the press of ``test_content_uniformity_guide.py`` at
# three of its times, with the tablets tested after 30 s and 2 min.
PRESS_TIMES = (0.0, 300.0, 1800.0)  # [s]
PRESS_TEST_TIMES = (30.0, 120.0)  # [s]

# Tablets of 17 % acetaminophen of Ferdoush and Gonzalez (2024): in-die
# relative density [-], capillary radius of Table 3 [nm], radius and
# height of Table 7 [mm].
PUBLISHED_TABLETS = ((0.95, 3.74, 3.02, 5.25), (0.90, 11.35, 3.03, 5.56),
                     (0.85, 11.32, 3.03, 5.77), (0.80, 8.71, 3.04, 6.13))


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


def _page_text():
    """Return the page with every run of white space as one space."""
    return re.sub(r'\s+', ' ', PAGE.read_text(encoding='utf-8'))


def _volume_fractions():
    """Evaluate the volume fractions of the page's crystals by hand.

    Returns
    -------
    list of float
        Fraction of the volume of the crystals at each of ``GRID_SIZES``
        [-], by the trapezoidal rule with the number density
        ``exp(-log(d / median)**2 / (2 * log(width)**2)) / d`` [#/um] up
        to a factor that cancels. The volume of a crystal goes with
        ``d**3``.
    """
    log_width = math.log(CRYSTAL_WIDTH)  # [-]
    weights = [0.5] + [1.0] * (len(GRID_SIZES) - 2) + [0.5]  # [um]
    volumes = [
        weight * size ** 2 * math.exp(-math.log(size / NUMBER_MEDIAN) ** 2
                                      / (2.0 * log_width ** 2))
        for weight, size in zip(weights, GRID_SIZES)]  # [um**3], scaled
    total = math.fsum(volumes)  # [um**3], scaled

    return [volume / total for volume in volumes]


def _loose_dissolved(time, rate, exponent):
    """Evaluate the dissolved fraction of the page's loose crystals.

    Parameters
    ----------
    time : float
        Time in the liquid [s].
    rate : float
        Rate at which a crystal of one micrometre shrinks [um/s].
    exponent : float
        Exponent of the size in micrometres in the rate [-], below one.

    Returns
    -------
    float
        Dissolved fraction of the crystals [-], with the size in
        micrometres from ``d**(1 - p) = d0**(1 - p) - (1 - p) * k * t``.
    """
    power = 1.0 - exponent  # [-]
    left = 0.0  # [-]
    for fraction, size in zip(_volume_fractions(), GRID_SIZES):
        shrunk = max(size ** power - power * rate * time,
                     0.0) ** (1.0 / power)  # [um]
        left += fraction * (shrunk / size) ** 3

    return 1.0 - left


def _penetration(capillary_radius, contact_angle=CONTACT_ANGLE):
    """Evaluate the Washburn coefficient of water in a pore by hand.

    Parameters
    ----------
    capillary_radius : float
        Effective capillary radius [m].
    contact_angle : float, optional
        Contact angle [rad]. Default 64.3 degrees.

    Returns
    -------
    float
        ``radius * 72.3e-3 N/m * cos(angle) / (2 * 1.002e-3 Pa s)``
        [m**2/s].
    """
    return (capillary_radius * SURFACE_TENSION * math.cos(contact_angle)
            / (2.0 * VISCOSITY))


def _exponential_radius(porosity):
    """Evaluate the exponential law of the page by hand.

    Parameters
    ----------
    porosity : float
        Porosity of the tablet [-].

    Returns
    -------
    float
        ``9.75 nm * exp(0.36 * (porosity - 0.43) / porosity)`` [m].
    """
    return CRITICAL_RADIUS * METRE_PER_NANOMETRE * math.exp(
        RADIUS_EXPONENT * (porosity - CRITICAL_POROSITY) / porosity)


def _front_wetting_time(porosity):
    """Evaluate when the example tablet of the page is wet.

    Parameters
    ----------
    porosity : float
        Porosity of the tablet [-].

    Returns
    -------
    float
        Time at which the liquid has entered half of the height of the
        tablet, 2.5 mm, which is less than its radius [s].
    """
    depth = min(TABLET_DIAMETER, TABLET_HEIGHT) / 2.0  # [mm]

    return (depth * METRE_PER_MILLIMETRE) ** 2 / _penetration(
        _exponential_radius(porosity))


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
    namespace = {'__name__': '__tablet_dissolution_guide_page__'}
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
    assert math.fsum(_volume_fractions()) == pytest.approx(
        1.0, rel=ALGEBRAIC_RTOL)
    # Nothing has dissolved at time zero, within the round-off of the sum
    # of the fractions, and all of it once the largest crystal, 500 um,
    # has vanished: after 500 s at 1 um/s, and with an exponent of 0.5
    # after 500 ** 0.5 / 0.5 = 44.7 s.
    assert _loose_dissolved(0.0, 1.0, 0.0) == pytest.approx(
        0.0, abs=QUADRATURE_RTOL)
    assert 0.9 < _loose_dissolved(400.0, 1.0, 0.0) < 1.0
    assert _loose_dissolved(500.0, 1.0, 0.0) == 1.0
    assert 0.9 < _loose_dissolved(40.0, 1.0, 0.5) < 1.0
    assert _loose_dissolved(45.0, 1.0, 0.5) == 1.0
    # The tablets of the law tests: 0.95 and 0.80 of the published ones.
    for (_, radius, tablet_radius, height), expected in zip(
            (PUBLISHED_TABLETS[0], PUBLISHED_TABLETS[-1]),
            (SQUAT_WETTING_TIME, TALL_WETTING_TIME)):
        depth = min(tablet_radius, height / 2.0)  # [mm]
        assert (depth * METRE_PER_MILLIMETRE) ** 2 / _penetration(
            radius * METRE_PER_NANOMETRE) == pytest.approx(expected,
                                                           rel=HAND_RTOL)


def test_crystals_dissolve_as_the_two_rate_laws_say(page_run):
    namespace, printed = page_run
    np.testing.assert_array_equal(namespace['size_grid'], GRID_SIZES)
    np.testing.assert_array_equal(namespace['powder_times'], POWDER_TIMES)
    crystals = namespace['crystals']
    assert crystals.exponent == SIZE_EXPONENT
    assert crystals.rate_coefficient == pytest.approx(
        SIZE_RATE * METRE_PER_MICROMETRE, rel=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(crystals.volume_fractions,
                               _volume_fractions(), rtol=QUADRATURE_RTOL)

    lines = printed[0].splitlines()
    cases = (('constant rate', namespace['constant_rate'], CONSTANT_RATE,
              0.0),
             ('size-dependent rate', crystals, SIZE_RATE, SIZE_EXPONENT))
    for line, (name, law, rate, exponent) in zip(lines, cases):
        dissolved = [_loose_dissolved(time, rate, exponent)
                     for time in POWDER_TIMES]  # [-]
        np.testing.assert_allclose(law.dissolved_fraction(POWDER_TIMES),
                                   dissolved, rtol=QUADRATURE_RTOL)
        # The largest crystal, 500 um, vanishes last.
        power = 1.0 - exponent  # [-]
        last = GRID_SIZES[-1] ** power / (power * rate)  # [s]
        assert law.dissolution_time == pytest.approx(last,
                                                     rel=ALGEBRAIC_RTOL)
        assert line == f'{name}: ' + ', '.join(
            f'{100 * fraction:.1f} %' for fraction in dissolved) + (
                f', all in {last:.0f} s')


def test_the_rate_laws_agree_at_the_size_the_page_names():
    text = _page_text()
    assert f'{SIZE_RATE * 100.0 ** SIZE_EXPONENT:.3f}' == '0.511'
    assert f'{CONSTANT_RATE:.3f}' == '0.515'
    assert r'0.0308 \cdot 100^{0.61} = 0.511' in text
    assert 'against the 0.515 um/s' in text


def test_tablet_is_wet_and_dissolved_as_the_page_shows(page_run):
    namespace, printed = page_run
    tablet = namespace['tablet']
    assert tablet.crystals is namespace['crystals']
    assert tablet.release.diameter == pytest.approx(
        TABLET_DIAMETER * METRE_PER_MILLIMETRE, rel=ALGEBRAIC_RTOL)
    assert tablet.release.height == pytest.approx(
        TABLET_HEIGHT * METRE_PER_MILLIMETRE, rel=ALGEBRAIC_RTOL)
    wetting_time = _front_wetting_time(TABLET_POROSITY)  # [s]
    assert tablet.release.wetting_time == pytest.approx(wetting_time,
                                                        rel=ALGEBRAIC_RTOL)
    np.testing.assert_array_equal(namespace['test_times'], TABLET_TIMES)

    lines = printed[1].splitlines()
    assert lines[0] == f'wet in {wetting_time:.0f} s'
    assert f'The tablet is wet after {wetting_time:.0f} s' in _page_text()
    penetration = _penetration(_exponential_radius(TABLET_POROSITY))
    for line, time, dissolved in zip(lines[1:], TABLET_TIMES,
                                     namespace['dissolved']):
        depth = min(math.sqrt(penetration * time) / METRE_PER_MILLIMETRE,
                    TABLET_HEIGHT / 2.0)  # [mm]
        released = 1.0 - (1.0 - 2.0 * depth / TABLET_DIAMETER) ** 2 * (
            1.0 - 2.0 * depth / TABLET_HEIGHT)  # [-]
        # The crystals dissolve after their release, and no faster than
        # loose crystals that meet the liquid at time zero.
        assert dissolved < released
        assert dissolved < _loose_dissolved(time, SIZE_RATE, SIZE_EXPONENT)
        assert line == (f'{time:.0f} s: released {100 * released:.1f} %, '
                        f'dissolved {100 * dissolved:.1f} %')

    # The times are found to ``TIME_RTOL``, and the dissolved fraction
    # changes by less than ten times the relative change of the time.
    half, most = namespace['half'], namespace['most']  # [s]
    np.testing.assert_allclose(tablet.dissolved_fraction([half, most]),
                               [0.5, 0.8], rtol=10 * TIME_RTOL)
    assert lines[-1] == (f'50 % dissolved in {half:.0f} s, 80 % in '
                         f'{most:.0f} s')


def test_porosity_moves_the_two_models_as_the_page_says(page_run):
    namespace, printed = page_run
    lines = printed[2].splitlines()
    assert len(lines) == len(POROSITIES)
    front_times, pore_times = [], []  # [s]
    for line, porosity in zip(lines, POROSITIES):
        front = namespace['dissolution'].tablet(
            TABLET_DIAMETER * METRE_PER_MILLIMETRE,
            TABLET_HEIGHT * METRE_PER_MILLIMETRE, porosity)
        pores = namespace['pore_release'].tablet(
            TABLET_DIAMETER * METRE_PER_MILLIMETRE,
            TABLET_HEIGHT * METRE_PER_MILLIMETRE, porosity)
        radius = (RADIUS_COEFFICIENT * METRE_PER_MICROMETRE * porosity ** 3
                  / (1.0 - porosity) ** 2)  # [m]
        assert pores.release.penetration_coefficient == pytest.approx(
            _penetration(radius, SHALLOW_ANGLE), rel=ALGEBRAIC_RTOL)
        volume = (math.pi * TABLET_DIAMETER ** 2 / 4.0
                  * TABLET_HEIGHT)  # [mm**3]
        assert pores.release.pore_volume == pytest.approx(
            porosity * volume * METRE_PER_MILLIMETRE ** 3,
            rel=ALGEBRAIC_RTOL)
        front_times.append(front.time_to_dissolve(0.8))
        pore_times.append(pores.time_to_dissolve(0.8))
        assert line == (
            f'porosity {porosity:.2f}: wetting front wet in '
            f'{_front_wetting_time(porosity):.0f} s, 80 % dissolved in '
            f'{front_times[-1]:.0f} s; first order 80 % in '
            f'{pore_times[-1]:.0f} s')

    # A more porous tablet dissolves sooner with both models, and the
    # first-order release is the more sensitive of the two.
    assert np.all(np.diff(front_times) < 0)
    assert np.all(np.diff(pore_times) < 0)
    assert pore_times[0] / pore_times[-1] > 5 * (front_times[0]
                                                 / front_times[-1])
    # The page gives the change of the two radii over these porosities.
    low, high = POROSITIES[0], POROSITIES[-1]  # [-]
    exponential = _exponential_radius(high) / _exponential_radius(low)
    kozeny_carman = (high / low) ** 3 * ((1.0 - low) / (1.0 - high)) ** 2
    assert f'{exponential:.1f}' == '1.9'
    assert f'{kozeny_carman:.0f}' == '38'
    text = _page_text()
    assert 'about doubles' in text
    assert 'rises 38 times' in text


def test_tablets_of_the_press_dissolve_alike_as_the_dose_rises(page_run):
    namespace, printed = page_run
    press = namespace['press']
    assert namespace['CHARGE_MASS'] == CHARGE_MASS
    profile = namespace['profile']
    np.testing.assert_array_equal(profile['time'], PRESS_TIMES)
    assert profile['dissolved_fraction'].shape == (len(PRESS_TIMES),
                                                   len(PRESS_TEST_TIMES))

    lines = printed[3].splitlines()
    assert len(lines) == len(PRESS_TIMES)
    bore = math.pi * DIE_DIAMETER ** 2 / 4.0  # [m**2]
    for row, time in enumerate(PRESS_TIMES):
        api_fraction = _washed_out_fraction(time)  # [-]
        dose = api_fraction * PRESS_TABLET_MASS  # [kg]
        saturation = dose / (SOLUBILITY * MEDIUM_VOLUME)  # [-]
        relative_density = press.result.tablet_density[row]  # [-]
        true_density = 1.0 / (
            api_fraction / TRUE_DENSITY_A
            + (1.0 - api_fraction) / TRUE_DENSITY_B)  # [kg/m**3]
        height = PRESS_TABLET_MASS / (true_density * relative_density
                                      * bore)  # [m]
        assert profile['dose'][row] == pytest.approx(dose, rel=SOLVE_RTOL)
        assert profile['saturation_ratio'][row] == pytest.approx(
            saturation, rel=SOLVE_RTOL)
        assert profile['porosity'][row] == pytest.approx(
            1.0 - relative_density, rel=ALGEBRAIC_RTOL)
        assert profile['height'][row] == pytest.approx(height,
                                                       rel=SOLVE_RTOL)
        tablet = namespace['dissolution'].tablet(
            DIE_DIAMETER, height, 1.0 - relative_density)
        early, late = tablet.dissolved_fraction(PRESS_TEST_TIMES)  # [-]
        np.testing.assert_allclose(profile['dissolved_fraction'][row],
                                   [early, late], rtol=SOLVE_RTOL)
        assert lines[row] == (
            f'{time:.0f} s: dose {dose / KILOGRAM_PER_MILLIGRAM:.2f} mg, '
            f'porosity {1.0 - relative_density:.3f}, height '
            f'{height / METRE_PER_MILLIMETRE:.2f} mm, dissolved '
            f'{100 * early:.1f} % in 30 s and {100 * late:.1f} % in 2 min, '
            f'saturation ratio {saturation:.1e}')

    # The dose doubles while the tablets grow slightly more porous and
    # their dissolved fraction changes by less than 1 %, as the page says.
    assert f"{profile['dose'][-1] / profile['dose'][0]:.1f}" == '2.0'
    assert np.all(np.diff(profile['porosity']) > 0)
    np.testing.assert_allclose(profile['dissolved_fraction'][0],
                               profile['dissolved_fraction'][-1], rtol=1e-2)
    assert 'The dose doubles' in _page_text()


def test_saturation_ratios_are_the_dose_over_what_saturates(page_run):
    namespace, printed = page_run
    assert namespace['DOSE'] == pytest.approx(DOSE, rel=ALGEBRAIC_RTOL)
    high = DOSE / (SOLUBILITY * MEDIUM_VOLUME)  # [-]
    low = DOSE / (LOW_SOLUBILITY * MEDIUM_VOLUME)  # [-]
    assert namespace['dissolution'].saturation_ratio(
        namespace['DOSE']) == pytest.approx(high, rel=ALGEBRAIC_RTOL)
    assert namespace['poorly_soluble'].saturation_ratio(
        namespace['DOSE']) == pytest.approx(low, rel=ALGEBRAIC_RTOL)
    assert printed[4].splitlines() == [f'20 mg/mL: {high:.1e}',
                                       f'0.05 mg/mL: {low:.2f}']
    assert f'{100 * low:.0f} % of saturation' in _page_text()
    assert f'{100 * low:.0f}' == '11'


def test_published_tablets_are_wet_within_minutes(page_run):
    namespace, printed = page_run
    assert namespace['published_tablets'] == PUBLISHED_TABLETS
    lines = printed[5].splitlines()
    assert len(lines) == len(PUBLISHED_TABLETS)
    for line, (in_die_density, radius, tablet_radius, height) in zip(
            lines, PUBLISHED_TABLETS):
        depth = min(tablet_radius, height / 2.0)  # [mm]
        wetting_time = (depth * METRE_PER_MILLIMETRE) ** 2 / _penetration(
            radius * METRE_PER_NANOMETRE)  # [s]
        assert line == (
            f'in-die relative density {in_die_density:.2f}: wet in '
            f'{wetting_time / SECONDS_PER_MINUTE:.1f} min')


def test_page_removes_its_copy_of_the_database(page_run):
    namespace, _ = page_run
    assert Path(namespace['shipped_data']).is_file()
    assert not Path(namespace['path_data']).exists()
    assert not Path(namespace['database_folder'].name).exists()


def test_page_states_its_assumptions():
    text = _page_text()
    assert '**not measured**' in text
    assert 'sink conditions' in text


def test_pages_are_linked():
    assert 'tablet_dissolution' in INDEX.read_text(encoding='utf-8').split()
    page = PAGE.read_text(encoding='utf-8')
    assert ':doc:`tablet_press`' in page
    assert ':doc:`content_uniformity`' in page
    assert ':doc:`tablet_dissolution`' in PRESS_PAGE.read_text(
        encoding='utf-8')
    assert ('.. automodule:: PharmaPy.TabletDissolution'
            in DOCSTRINGS_PAGE.read_text(encoding='utf-8'))
