"""Solid phases and tablet presses handed to ``PharmaPy.TabletQuality``.

``ParticlePopulation.from_solid_phase`` reads ``SolidPhase`` objects built
on the property database of ``test_tablet_press_unit.py``, and
``ContentUniformity.tablet_profile`` reads the press of that module, solved
on a feed whose composition changes. Runs on SciPy, without Assimulo; the
module takes about 1 s.
"""

import numpy as np
import pytest

from PharmaPy.Errors import (PharmaPySpecificationError, PharmaPyTypeError,
                             PharmaPyValueError)
from PharmaPy.Phases import SolidPhase
from PharmaPy.Streams import SolidStream
from PharmaPy.TabletQuality import ContentUniformity, ParticlePopulation

from test_content_uniformity_law import (ALGEBRAIC_RTOL,
                                         API_PARTICLE_MASS,
                                         EXCIPIENT_PARTICLE_MASS, HAND_RTOL,
                                         METRE_PER_MICROMETRE)
from test_roller_compactor_feeds import _relaxed_volume, _sampled_stream
from test_tablet_press_unit import (SOLVE_RTOL, TABLET_MASS, TRUE_DENSITY_A,
                                    _charge, _press, _press_database)

pytestmark = pytest.mark.unit

# Crystals on a grid of unequal intervals with a number density that falls
# with the size, so that a size, an interval or a density out of place
# changes the result. The last size holds no crystals.
SIZE_GRID = np.array([5.0, 20.0, 60.0, 150.0, 400.0])  # [um]
NUMBER_DENSITY = np.array([4.0e9, 9.0e8, 5.0e7, 2.0e6, 0.0])  # [#/um]
# A shape factor that is neither that of a cube nor that of a sphere.
SHAPE_FACTOR = 0.8  # [-]
# With the trapezoid weights of the grid, 7.5, 27.5, 65, 170 and 125 um,
# the sixth and third moments are 4.026029e21 um**6 and 2.051250e15 um**3,
# and D[6,3] is the cube root of their ratio.
NUMBER_D63 = 125.2044  # [um]
# 1460 kg/m**3 * 0.8 * (125.2044e-6 m) ** 3.
NUMBER_PARTICLE_MASS = 2.292457e-9  # [kg]
# The same grid with a mass and the fractions of it at each size:
# (0.1 * 5**3 + 0.3 * 20**3 + 0.4 * 60**3 + 0.2 * 150**3) ** (1/3).
MASS_FRACTIONS = np.array([0.1, 0.3, 0.4, 0.2, 0.0])  # [-]
SOLID_MASS = 2.0  # [kg]
MASS_D63 = 91.41040  # [um]
# All of the solid is species A, the first of the five of the database.
PURE_A = [1.0, 0.0, 0.0, 0.0, 0.0]  # [-]

# A press that is fed what it draws on a charge of 100 g, so that the
# hopper turns over in about 58 s. The API fraction of the feed steps from
# 10 % to 40 % for 10 s, with ramps of 5 s.
CHARGE_MASS = 0.1  # [kg]
CHARGE_API_FRACTION = 0.10  # [-]
FEED_TIMES = np.array([0.0, 100.0, 105.0, 115.0, 120.0, 400.0])  # [s]
FEED_API_FRACTION = np.array([0.10, 0.10, 0.40, 0.40, 0.10, 0.10])  # [-]
REPORT_TIMES = np.array([0.0, 50.0, 110.0, 130.0, 200.0, 400.0])  # [s]


@pytest.fixture
def path(data_path, tmp_path):
    """Return the property database of the press tests.

    Parameters
    ----------
    data_path : dict
        Test data directories, from ``conftest.py``.
    tmp_path : pathlib.Path
        Directory of the test, from pytest.

    Returns
    -------
    str
        Path of the database that
        ``test_tablet_press_unit._press_database`` writes, in which A has
        a solid density of 1460 kg/m**3.
    """
    return _press_database(data_path, tmp_path)


def _crystals(path, distrib=NUMBER_DENSITY, **options):
    """Build a solid phase of species A with a size distribution.

    Parameters
    ----------
    path : str
        Property database.
    distrib : numpy.ndarray, optional
        Number density on ``SIZE_GRID`` [#/um], or with a ``mass`` among
        the options the fraction of that mass at each size [-].
    **options
        Other arguments of ``SolidPhase``.

    Returns
    -------
    SolidPhase
        The crystals, with ``SHAPE_FACTOR`` as their ``kv``.
    """
    return SolidPhase(path, x_distrib=SIZE_GRID, distrib=distrib,
                      mass_frac=PURE_A, kv=SHAPE_FACTOR, **options)


def _solved_press(path):
    """Solve the press on the feed whose composition changes.

    Parameters
    ----------
    path : str
        Property database.

    Returns
    -------
    press : TabletPress
        The press of ``test_tablet_press_unit.py``, solved at
        ``REPORT_TIMES``.
    api_fraction : numpy.ndarray
        Mass fraction of A in the tablets at ``REPORT_TIMES`` [-], from
        the closed form of a hopper of constant content that is fed what
        the press draws.
    """
    press = _press()
    production = press.production_rate  # [kg/s]
    press.Phases = _charge(path, CHARGE_API_FRACTION, mass=CHARGE_MASS)
    press.Inlet = _sampled_stream(
        path, FEED_TIMES, np.full(FEED_TIMES.size, production),
        FEED_API_FRACTION)
    press.solve_unit(time_grid=REPORT_TIMES)

    api_mass = _relaxed_volume(
        REPORT_TIMES, FEED_TIMES, production * FEED_API_FRACTION,
        production / CHARGE_MASS, CHARGE_API_FRACTION * CHARGE_MASS)  # [kg]

    return press, api_mass / CHARGE_MASS


def test_population_reads_a_number_distribution(path):
    crystals = ParticlePopulation.from_solid_phase(_crystals(path))

    assert crystals.d63 == pytest.approx(NUMBER_D63 * METRE_PER_MICROMETRE,
                                         rel=HAND_RTOL)
    assert crystals.particle_density == pytest.approx(TRUE_DENSITY_A,
                                                      rel=ALGEBRAIC_RTOL)
    assert crystals.shape_factor == SHAPE_FACTOR
    assert crystals.mean_particle_mass == pytest.approx(
        NUMBER_PARTICLE_MASS, rel=HAND_RTOL)


def test_population_reads_the_fractions_of_a_solid_mass(path):
    crystals = ParticlePopulation.from_solid_phase(
        _crystals(path, MASS_FRACTIONS, mass=SOLID_MASS))

    assert crystals.d63 == pytest.approx(MASS_D63 * METRE_PER_MICROMETRE,
                                         rel=HAND_RTOL)
    assert crystals.shape_factor == SHAPE_FACTOR


def test_population_reads_the_solid_of_a_stream(path):
    stream = SolidStream(path, x_distrib=SIZE_GRID, distrib=MASS_FRACTIONS,
                         mass_flow=1.0e-3, mass_frac=PURE_A,
                         kv=SHAPE_FACTOR)

    crystals = ParticlePopulation.from_solid_phase(stream)

    assert crystals.d63 == pytest.approx(MASS_D63 * METRE_PER_MICROMETRE,
                                         rel=HAND_RTOL)


def test_population_refuses_what_is_not_a_solid_phase():
    with pytest.raises(PharmaPyTypeError,
                       match="'solid' must be a PharmaPy SolidPhase; got "
                             'ndarray'):
        ParticlePopulation.from_solid_phase(NUMBER_DENSITY)


@pytest.mark.parametrize('description', [
    dict(moments=[1.0e9, 1.0e5, 1.0e1, 1.0e-3]),
    dict(moments=[1.0e9, 1.0e5, 1.0e1, 1.0e-3], x_distrib=SIZE_GRID),
    dict(mass=SOLID_MASS)])
def test_population_refuses_a_phase_without_distribution(path, description):
    solid = SolidPhase(path, mass_frac=PURE_A, **description)

    with pytest.raises(PharmaPySpecificationError,
                       match=r'has no size distribution.*Give the D\[6,3\] '
                             'of a phase that is described otherwise to '
                             'ParticlePopulation'):
        ParticlePopulation.from_solid_phase(solid)


def test_population_refuses_a_phase_without_particles(path):
    empty = _crystals(path, np.zeros(SIZE_GRID.size))

    with pytest.raises(PharmaPyValueError, match='holds no particles'):
        ParticlePopulation.from_solid_phase(empty)


def test_population_refuses_a_negative_number_density(path):
    undershoot = NUMBER_DENSITY.copy()  # [#/um]
    undershoot[2] = -5.0e7

    with pytest.raises(PharmaPyValueError,
                       match='negative values, down to -5e.*volume '
                             'fractions to '
                             r'ParticlePopulation\.from_distribution\.$'):
        ParticlePopulation.from_solid_phase(_crystals(path, undershoot))


def test_profile_follows_the_composition_of_the_tablets(path):
    """The dose and its variation at each report of a solved press.

    The expected values come from the closed form of the API fraction in
    the hopper, the hand value of the tablet mass, and the law written
    out.
    """
    press, api_fraction = _solved_press(path)
    uniformity = ContentUniformity(API_PARTICLE_MASS,
                                   EXCIPIENT_PARTICLE_MASS)

    profile = uniformity.tablet_profile(press, 'A')

    assert set(profile) == {'time', 'dose', 'coefficient_of_variation',
                            'effective_particles'}
    np.testing.assert_array_equal(profile['time'], REPORT_TIMES)
    # The step reaches the tablets and fades: the fraction rises until
    # the report at 130 s, 10 s after the end of the step, and then falls.
    assert api_fraction[3] > 1.2 * api_fraction[0]
    assert api_fraction[3] > api_fraction[2] > api_fraction[1]
    assert api_fraction[3] > api_fraction[4] > api_fraction[5]
    dose = api_fraction * TABLET_MASS  # [kg]
    variation = np.sqrt(
        (1 - api_fraction) ** 2 * API_PARTICLE_MASS / dose
        + (1 - api_fraction) * EXCIPIENT_PARTICLE_MASS / TABLET_MASS)  # [-]
    np.testing.assert_allclose(profile['dose'], dose, rtol=SOLVE_RTOL)
    np.testing.assert_allclose(profile['coefficient_of_variation'],
                               variation, rtol=SOLVE_RTOL)
    np.testing.assert_allclose(profile['effective_particles'],
                               dose / API_PARTICLE_MASS, rtol=SOLVE_RTOL)


def test_profile_takes_the_species_that_is_named(path):
    press, api_fraction = _solved_press(path)
    uniformity = ContentUniformity(API_PARTICLE_MASS)

    profile = uniformity.tablet_profile(press, 'B')

    np.testing.assert_allclose(profile['dose'],
                               (1 - api_fraction) * TABLET_MASS,
                               rtol=SOLVE_RTOL)


def test_profile_is_separate_from_the_result_of_the_press(path):
    press, _ = _solved_press(path)

    profile = ContentUniformity(API_PARTICLE_MASS).tablet_profile(press,
                                                                  'A')
    profile['time'][0] = -1.0

    assert press.result.time[0] == REPORT_TIMES[0]


def test_profile_refuses_a_press_that_was_not_solved(path):
    press = _press()
    press.Phases = _charge(path, CHARGE_API_FRACTION, mass=CHARGE_MASS)

    with pytest.raises(PharmaPySpecificationError,
                       match='The press has no tablets yet: solve it before '
                             'asking for the content uniformity of its '
                             'tablets'):
        ContentUniformity(API_PARTICLE_MASS).tablet_profile(press, 'A')


def test_profile_refuses_a_species_that_the_press_does_not_hold(path):
    press, _ = _solved_press(path)

    with pytest.raises(PharmaPyValueError,
                       match="'api' must be one of the species of the "
                             "press.*'A', 'B'.*got 'API'"):
        ContentUniformity(API_PARTICLE_MASS).tablet_profile(press, 'API')


def test_profile_refuses_what_is_not_a_press(path):
    with pytest.raises(PharmaPyTypeError,
                       match="'press' must be a PharmaPy TabletPress; got "
                             'SolidPhase'):
        ContentUniformity(API_PARTICLE_MASS).tablet_profile(
            _charge(path, CHARGE_API_FRACTION), 'A')
