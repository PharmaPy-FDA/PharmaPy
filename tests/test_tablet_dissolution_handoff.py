"""Solid phases and tablet presses handed to ``PharmaPy.TabletDissolution``.

``CrystalDissolution.from_solid_phase`` reads the solid phases of
``test_content_uniformity_handoff.py``, and
``SinkDissolution.tablet_profile`` reads the press of that module, solved
on a feed whose composition changes. Runs on SciPy, without Assimulo; the
module takes about 2 s.
"""

import functools
import math

import numpy as np
import pytest

from PharmaPy.Errors import (PharmaPySpecificationError, PharmaPyTypeError,
                             PharmaPyValueError)
from PharmaPy.Phases import SolidPhase
from PharmaPy.Streams import SolidStream
from PharmaPy.TabletDissolution import (RELEASE_LAWS, CrystalDissolution,
                                        DissolvingTablet,
                                        FirstOrderRelease, SinkDissolution,
                                        WettingFront,
                                        exponential_capillary_radius,
                                        kozeny_carman_capillary_radius)

from test_content_uniformity_handoff import (CHARGE_API_FRACTION,
                                             CHARGE_MASS, MASS_FRACTIONS,
                                             NUMBER_DENSITY, PURE_A,
                                             REPORT_TIMES, SHAPE_FACTOR,
                                             SIZE_GRID, SOLID_MASS,
                                             _crystals, _solved_press)
from test_tablet_compaction_law import DIE_DIAMETER
from test_tablet_dissolution_law import (ALGEBRAIC_RTOL, CONSTANT_RATE,
                                         CONTACT_ANGLE, HAND_RTOL,
                                         METRE_PER_MICROMETRE,
                                         SURFACE_TENSION, TWO_FRACTIONS,
                                         TWO_SIZES, VISCOSITY)
from test_tablet_press_unit import (SOLVE_RTOL, TABLET_DENSITY, TABLET_MASS,
                                    TRUE_DENSITY_A, TRUE_DENSITY_B, _charge,
                                    _press, _press_database)

pytestmark = pytest.mark.unit

# Crystals of ``SIZE_GRID`` with ``NUMBER_DENSITY``: with the trapezoid
# weights of the grid, 7.5, 27.5, 65 and 170 um, the volumes at the four
# sizes that hold crystals are 3.75e12, 1.98e14, 7.02e14 and 1.1475e15
# um**3, over their sum of 2.05125e15 um**3.
NUMBER_VOLUME_FRACTIONS = np.array(
    [1.828154e-3, 9.652651e-2, 3.422303e-1, 5.594150e-1])  # [-]
# At ``CONSTANT_RATE``, 0.5 um/s, every crystal has lost 10 um after 20 s:
# the sizes of 5, 20, 60 and 150 um have dissolved by 1, 0.875,
# 1 - (5 / 6) ** 3 and 1 - (14 / 15) ** 3, weighted by the fractions above
# and by those of ``MASS_FRACTIONS``.
SHRINK_TIME = 20.0  # [s]
NUMBER_DISSOLVED = 0.3350591  # [-]
MASS_DISSOLVED = 0.5684111  # [-]

# Acetaminophen in microcrystalline cellulose, Section 5.1 of Ferdoush
# and Gonzalez (2024, Int. J. Pharm. 664:124635): capillary radius of
# 9.75 nm at the critical porosity of 0.43, with an exponent of 0.36.
CRITICAL_RADIUS = 9.75e-9  # [m]
CRITICAL_POROSITY = 0.43  # [-]
RADIUS_EXPONENT = 0.36  # [-]
# Acetaminophen of Tables 3 and 8 of Yang et al. (2026, Int. J. Pharm.
# 701:127084): radius coefficient of 5.46 um and contact angle of 88.2
# degrees.
RADIUS_COEFFICIENT = 5.46e-6  # [m]
SHALLOW_ANGLE = math.radians(88.2)  # [rad]
# Test of the same source: 900 mL of a liquid that dissolves 20 mg/mL.
SOLUBILITY = 20.0  # [kg/m**3]
MEDIUM_VOLUME = 9.0e-4  # [m**3]

# Constructed tablet whose diameter and height differ, so that one taken
# for the other changes the result.
DIAMETER = 8.0e-3  # [m]
HEIGHT = 5.0e-3  # [m]
# At a porosity of 0.33 the exponential law gives
# 9.75 nm * exp(0.36 * (0.33 - 0.43) / 0.33) = 8.742327 nm, and with
# 72.3e-3 * cos(64.3 deg) / (2 * 1.002e-3) = 15.64549 m/s a penetration
# coefficient that wets the tablet in (2.5e-3) ** 2 / 1.367779e-7 s.
FRONT_POROSITY = 0.33  # [-]
FRONT_PENETRATION = 1.367779e-7  # [m**2/s]
FRONT_WETTING_TIME = 45.69450  # [s]
# At a porosity of 0.26 the Kozeny-Carman law gives
# 5.46 um * 0.26 ** 3 / 0.74 ** 2 = 0.1752465 um, a coefficient of
# 0.1752465e-6 * 72.3e-3 * cos(88.2 deg) / (2 * 1.002e-3), and the pores
# take 0.26 * pi * (8 mm) ** 2 / 4 * 5 mm.
PORE_POROSITY = 0.26  # [-]
PORE_PENETRATION = 1.985950e-7  # [m**2/s]
PORE_VOLUME = 6.534513e-8  # [m**3]

# Tablets of the press at 10 % of A, from the hand values of
# ``test_tablet_press_unit.py``: 156.8642 mg of a solid of 1295.978
# kg/m**3 at a relative density of 0.7019191 take 172.4405 mm**3, a
# cylinder of 3.430594 mm on the bore of 50.26548 mm**2. The exponential
# law gives 9.75 nm * exp(0.36 * (0.2980809 - 0.43) / 0.2980809) =
# 8.314036 nm at their porosity.
PRESS_POROSITY = 1 - TABLET_DENSITY  # [-]
PRESS_HEIGHT = 3.430594e-3  # [m]
PRESS_PENETRATION = 1.300771e-7  # [m**2/s]
# 15.68642 mg over the 18 g that saturate the liquid.
PRESS_DOSE = 1.568642e-5  # [kg]
PRESS_SATURATION = 8.714678e-4  # [-]
# Times of the dissolution test, fewer than the reports of the press and
# on both sides of the 22.6 s in which the tablets above are wet.
TEST_TIMES = np.array([5.0, 20.0, 60.0, 600.0])  # [s]
# The dissolved fraction of these tablets changes by less than half of
# the relative change of their penetration coefficient or of their height
# (measured, 25 Dec 2026), so the tolerances of those two hold for it:
# ``HAND_RTOL`` against hand values, with a worst miss of 7e-8, and
# ``SOLVE_RTOL`` against the closed form of the hopper, with 3e-8.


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
        ``test_tablet_press_unit._press_database`` writes, in which A and
        B have solid densities of 1460 and 1280 kg/m**3.
    """
    return _press_database(data_path, tmp_path)


def _two_sizes():
    """Build the crystals of two sizes of the law tests.

    Returns
    -------
    CrystalDissolution
        Crystals of 40 and 100 um that shrink at ``CONSTANT_RATE``.
    """
    return CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, CONSTANT_RATE)


def _front_model(**changes):
    """Build the dissolution with the laws of Ferdoush and Gonzalez.

    Parameters
    ----------
    **changes
        Constructor arguments that replace those of the model.

    Returns
    -------
    SinkDissolution
        Crystals of two sizes in tablets that wet from their surface,
        with the exponential law of the capillary radius.
    """
    arguments = dict(
        crystals=_two_sizes(),
        capillary_radius=functools.partial(
            exponential_capillary_radius, critical_radius=CRITICAL_RADIUS,
            critical_porosity=CRITICAL_POROSITY, exponent=RADIUS_EXPONENT),
        surface_tension=SURFACE_TENSION, contact_angle=CONTACT_ANGLE,
        viscosity=VISCOSITY, solubility=SOLUBILITY,
        medium_volume=MEDIUM_VOLUME)
    arguments.update(changes)

    return SinkDissolution(**arguments)


def _pore_model():
    """Build the dissolution with the laws of Yang et al. (2026).

    Returns
    -------
    SinkDissolution
        Crystals of two sizes in tablets with a first-order release and
        the Kozeny-Carman law of the capillary radius.
    """
    return _front_model(
        capillary_radius=functools.partial(
            kozeny_carman_capillary_radius,
            radius_coefficient=RADIUS_COEFFICIENT),
        contact_angle=SHALLOW_ANGLE, release='first_order')


def _press_tablets(press, api_fraction):
    """Evaluate by hand the tablets that the solved press reports.

    Parameters
    ----------
    press : TabletPress
        Solved press of ``test_content_uniformity_handoff.py``.
    api_fraction : numpy.ndarray
        Mass fraction of A in the tablets at the reports of the press
        [-], shape (num_times,), from its closed form.

    Returns
    -------
    porosity : numpy.ndarray
        One less the relative density of the tablets that the press
        reports [-], shape (num_times,).
    height : numpy.ndarray
        Height of the cylinder of the die diameter that holds a tablet
        [m], shape (num_times,), with additive solid volumes of A and B.
    """
    relative_density = np.array(press.result.tablet_density)  # [-]
    true_density = 1 / (api_fraction / TRUE_DENSITY_A
                        + (1 - api_fraction) / TRUE_DENSITY_B)  # [kg/m**3]
    volume = TABLET_MASS / (true_density * relative_density)  # [m**3]
    bore = math.pi * DIE_DIAMETER ** 2 / 4  # [m**2]

    return 1 - relative_density, volume / bore


def _front_penetration(porosity):
    """Evaluate by hand the penetration coefficient of ``_front_model``.

    Parameters
    ----------
    porosity : float
        Porosity of the tablet [-].

    Returns
    -------
    float
        Penetration coefficient [m**2/s], Eq. 29 of Ferdoush and Gonzalez
        (2024) in the Washburn coefficient.
    """
    radius = CRITICAL_RADIUS * math.exp(
        RADIUS_EXPONENT * (porosity - CRITICAL_POROSITY) / porosity)  # [m]

    return (radius * SURFACE_TENSION * math.cos(CONTACT_ANGLE)
            / (2 * VISCOSITY))


def test_crystals_read_a_number_distribution(path):
    crystals = CrystalDissolution.from_solid_phase(_crystals(path),
                                                   CONSTANT_RATE)

    # The last size of the grid holds no crystals.
    np.testing.assert_allclose(crystals.sizes,
                               SIZE_GRID[:-1] * METRE_PER_MICROMETRE,
                               rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(crystals.volume_fractions,
                               NUMBER_VOLUME_FRACTIONS, rtol=HAND_RTOL)
    assert crystals.dissolved_fraction(SHRINK_TIME) == pytest.approx(
        NUMBER_DISSOLVED, rel=HAND_RTOL)


def test_crystals_read_the_fractions_of_a_solid_mass(path):
    crystals = CrystalDissolution.from_solid_phase(
        _crystals(path, MASS_FRACTIONS, mass=SOLID_MASS), CONSTANT_RATE)

    np.testing.assert_allclose(crystals.volume_fractions,
                               MASS_FRACTIONS[:-1], rtol=ALGEBRAIC_RTOL)
    assert crystals.dissolved_fraction(SHRINK_TIME) == pytest.approx(
        MASS_DISSOLVED, rel=HAND_RTOL)


def test_crystals_read_the_solid_of_a_stream(path):
    stream = SolidStream(path, x_distrib=SIZE_GRID, distrib=MASS_FRACTIONS,
                         mass_flow=1.0e-3, mass_frac=PURE_A,
                         kv=SHAPE_FACTOR)

    crystals = CrystalDissolution.from_solid_phase(stream, CONSTANT_RATE)

    assert crystals.dissolved_fraction(SHRINK_TIME) == pytest.approx(
        MASS_DISSOLVED, rel=HAND_RTOL)


def test_crystals_keep_the_rate_law_they_are_given(path):
    # Three values that differ, so that one in the place of another shows.
    crystals = CrystalDissolution.from_solid_phase(
        _crystals(path), 3.0e-8, 0.61, 2.0e-6)

    assert crystals.rate_coefficient == 3.0e-8
    assert crystals.exponent == 0.61
    assert crystals.reference_size == 2.0e-6


def test_crystals_refuse_what_is_not_a_solid_phase():
    with pytest.raises(PharmaPyTypeError,
                       match="'solid' must be a PharmaPy SolidPhase; got "
                             'ndarray'):
        CrystalDissolution.from_solid_phase(NUMBER_DENSITY, CONSTANT_RATE)


@pytest.mark.parametrize('description', [
    dict(moments=[1.0e9, 1.0e5, 1.0e1, 1.0e-3]),
    dict(mass=SOLID_MASS)])
def test_crystals_refuse_a_phase_without_distribution(path, description):
    solid = SolidPhase(path, mass_frac=PURE_A, **description)

    with pytest.raises(PharmaPySpecificationError,
                       match='has no size distribution.*Give the sizes and '
                             'volume fractions.*to CrystalDissolution'):
        CrystalDissolution.from_solid_phase(solid, CONSTANT_RATE)


def test_crystals_refuse_a_phase_without_particles(path):
    empty = _crystals(path, np.zeros(SIZE_GRID.size))

    with pytest.raises(PharmaPyValueError, match='holds no particles'):
        CrystalDissolution.from_solid_phase(empty, CONSTANT_RATE)


def test_crystals_refuse_a_negative_number_density(path):
    undershoot = NUMBER_DENSITY.copy()  # [#/um]
    undershoot[2] = -5.0e7

    with pytest.raises(PharmaPyValueError,
                       match='negative values, down to -5e.*volume '
                             r'fractions to CrystalDissolution\.$'):
        CrystalDissolution.from_solid_phase(_crystals(path, undershoot),
                                            CONSTANT_RATE)


def test_crystals_refuse_a_rate_outside_its_range(path):
    with pytest.raises(PharmaPyValueError, match="'rate_coefficient'"):
        CrystalDissolution.from_solid_phase(_crystals(path), 0.0)


def test_tablet_wets_from_its_surface_by_default():
    model = _front_model()

    tablet = model.tablet(DIAMETER, HEIGHT, FRONT_POROSITY)

    assert isinstance(tablet, DissolvingTablet)
    assert tablet.crystals is model.crystals
    assert isinstance(tablet.release, WettingFront)
    assert tablet.release.penetration_coefficient == pytest.approx(
        FRONT_PENETRATION, rel=HAND_RTOL)
    assert tablet.release.diameter == DIAMETER
    assert tablet.release.height == HEIGHT
    assert tablet.release.wetting_time == pytest.approx(FRONT_WETTING_TIME,
                                                        rel=HAND_RTOL)


def test_tablet_releases_by_first_order_when_asked():
    tablet = _pore_model().tablet(DIAMETER, HEIGHT, PORE_POROSITY)

    assert isinstance(tablet.release, FirstOrderRelease)
    assert tablet.release.penetration_coefficient == pytest.approx(
        PORE_PENETRATION, rel=HAND_RTOL)
    assert tablet.release.pore_volume == pytest.approx(PORE_VOLUME,
                                                       rel=HAND_RTOL)


def test_tablet_takes_any_function_of_the_porosity():
    # A radius of 2e-8 m per unit of porosity: 5 nm at a porosity of
    # 0.25, times the 15.64549 m/s of the liquid.
    model = _front_model(
        capillary_radius=lambda porosity: 2.0e-8 * porosity)

    tablet = model.tablet(DIAMETER, HEIGHT, 0.25)

    assert tablet.release.penetration_coefficient == pytest.approx(
        7.822743e-8, rel=HAND_RTOL)


def test_release_laws_are_the_two_of_the_sources():
    assert RELEASE_LAWS == ('wetting_front', 'first_order')


@pytest.mark.parametrize('arguments, message', [
    ((0.0, HEIGHT, FRONT_POROSITY), "'diameter'"),
    ((DIAMETER, math.nan, FRONT_POROSITY), "'height'"),
    ((DIAMETER, HEIGHT, 0.0), "'porosity'"),
    ((DIAMETER, HEIGHT, 1.0), "'porosity' is a volume fraction"),
    ((DIAMETER, HEIGHT, 0.45),
     "'porosity' must not exceed 'critical_porosity'")])
def test_tablet_refuses(arguments, message):
    with pytest.raises(PharmaPyValueError, match=message):
        _front_model().tablet(*arguments)


def test_tablet_refuses_a_radius_that_is_not_positive():
    model = _front_model(capillary_radius=lambda porosity: -1.0e-8)

    with pytest.raises(PharmaPyValueError, match="'capillary_radius'"):
        model.tablet(DIAMETER, HEIGHT, FRONT_POROSITY)


@pytest.mark.parametrize('changes, error, message', [
    (dict(crystals=TWO_SIZES), PharmaPyTypeError,
     "'crystals' must be a CrystalDissolution; got tuple"),
    (dict(capillary_radius=CRITICAL_RADIUS), PharmaPyTypeError,
     "'capillary_radius' must be a function of the porosity.*got float"),
    (dict(release='zero_order'), PharmaPyValueError,
     "'release' must be one of .*'wetting_front', 'first_order'.*got "
     "'zero_order'"),
    (dict(surface_tension=0.0), PharmaPyValueError, "'surface_tension'"),
    (dict(viscosity=-1.0e-3), PharmaPyValueError, "'viscosity'"),
    (dict(contact_angle=64.3), PharmaPyValueError,
     "'contact_angle' must be in radians"),
    (dict(solubility=0.0), PharmaPyValueError, "'solubility'"),
    (dict(medium_volume=math.inf), PharmaPyValueError, "'medium_volume'")])
def test_model_refuses(changes, error, message):
    with pytest.raises(error, match=message):
        _front_model(**changes)


def test_saturation_ratio_matches_hand_values():
    model = _front_model()

    ratio = model.saturation_ratio(PRESS_DOSE)  # [-]
    assert isinstance(ratio, float)
    assert ratio == pytest.approx(PRESS_SATURATION, rel=HAND_RTOL)
    # None, half and twice the 18 g that saturate the liquid.
    np.testing.assert_allclose(
        model.saturation_ratio([[0.0, 9.0e-3, 36.0e-3]]), [[0.0, 0.5, 2.0]],
        rtol=ALGEBRAIC_RTOL)


def test_saturation_ratio_refuses_a_negative_dose():
    with pytest.raises(PharmaPyValueError, match="'dose'"):
        _front_model().saturation_ratio(-1.0e-6)


def test_profile_follows_the_tablets_of_the_press(path):
    """Dissolution of the tablets at each report of a solved press.

    The composition of the tablets changes along the reports, and with it
    their solid density, porosity and height. The expected tablets come
    from the closed form of the API fraction in the hopper and the
    relative density that the press reports, and their dissolution from
    ``DissolvingTablet`` built on those.
    """
    press, api_fraction = _solved_press(path)
    model = _front_model()

    profile = model.tablet_profile(press, 'A', TEST_TIMES)

    assert list(profile) == ['time', 'dose', 'saturation_ratio', 'porosity',
                             'height', 'dissolved_fraction']
    np.testing.assert_array_equal(profile['time'], REPORT_TIMES)
    dose = api_fraction * TABLET_MASS  # [kg]
    np.testing.assert_allclose(profile['dose'], dose, rtol=SOLVE_RTOL)
    np.testing.assert_allclose(profile['saturation_ratio'],
                               dose / (SOLUBILITY * MEDIUM_VOLUME),
                               rtol=SOLVE_RTOL)

    porosity, height = _press_tablets(press, api_fraction)
    # The step of the feed brings more of A, the denser solid, which
    # takes less of the die at the same tablet mass: the tablets of the
    # report at 130 s are more porous, so the reports do not hold one
    # tablet six times.
    assert porosity[3] > porosity[0] + 1e-3
    np.testing.assert_allclose(profile['porosity'], porosity,
                               rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(profile['height'], height, rtol=SOLVE_RTOL)

    assert profile['dissolved_fraction'].shape == (REPORT_TIMES.size,
                                                   TEST_TIMES.size)
    for row, (void, rise) in enumerate(zip(porosity, height)):
        expected = DissolvingTablet(model.crystals, WettingFront(
            _front_penetration(void), DIE_DIAMETER, rise))
        np.testing.assert_allclose(
            profile['dissolved_fraction'][row],
            expected.dissolved_fraction(TEST_TIMES), rtol=SOLVE_RTOL)
    # The tablets dissolve along the second axis, and the more porous
    # ones of the report at 130 s dissolve sooner than the first ones:
    # by 0.33 % at the first test time.
    assert np.all(np.diff(profile['dissolved_fraction'], axis=1) > 0)
    assert (profile['dissolved_fraction'][3, 0]
            > 1.002 * profile['dissolved_fraction'][0, 0])


def test_profile_matches_the_hand_values_of_the_first_tablets(path):
    press, _ = _solved_press(path)
    model = _front_model()

    profile = model.tablet_profile(press, 'A', TEST_TIMES)

    assert profile['dose'][0] == pytest.approx(PRESS_DOSE, rel=HAND_RTOL)
    assert profile['saturation_ratio'][0] == pytest.approx(
        PRESS_SATURATION, rel=HAND_RTOL)
    assert profile['porosity'][0] == pytest.approx(PRESS_POROSITY,
                                                   rel=HAND_RTOL)
    assert profile['height'][0] == pytest.approx(PRESS_HEIGHT,
                                                 rel=HAND_RTOL)
    expected = DissolvingTablet(model.crystals, WettingFront(
        PRESS_PENETRATION, DIE_DIAMETER, PRESS_HEIGHT))
    np.testing.assert_allclose(profile['dissolved_fraction'][0],
                               expected.dissolved_fraction(TEST_TIMES),
                               rtol=HAND_RTOL)


def test_profile_hands_the_pores_to_the_first_order_release(path):
    press, api_fraction = _solved_press(path)
    model = _pore_model()

    profile = model.tablet_profile(press, 'A', TEST_TIMES)

    porosity, height = _press_tablets(press, api_fraction)
    bore = math.pi * DIE_DIAMETER ** 2 / 4  # [m**2]
    for row, (void, rise) in enumerate(zip(porosity, height)):
        radius = RADIUS_COEFFICIENT * void ** 3 / (1 - void) ** 2  # [m]
        penetration = (radius * SURFACE_TENSION * math.cos(SHALLOW_ANGLE)
                       / (2 * VISCOSITY))  # [m**2/s]
        expected = DissolvingTablet(model.crystals, FirstOrderRelease(
            penetration, void * bore * rise))
        np.testing.assert_allclose(
            profile['dissolved_fraction'][row],
            expected.dissolved_fraction(TEST_TIMES), rtol=SOLVE_RTOL)


def test_profile_takes_the_species_that_is_named(path):
    press, api_fraction = _solved_press(path)

    profile = _front_model().tablet_profile(press, 'B', TEST_TIMES)

    np.testing.assert_allclose(profile['dose'],
                               (1 - api_fraction) * TABLET_MASS,
                               rtol=SOLVE_RTOL)


def test_profile_is_separate_from_the_result_of_the_press(path):
    press, _ = _solved_press(path)

    profile = _front_model().tablet_profile(press, 'A', TEST_TIMES)
    profile['time'][0] = -1.0
    profile['porosity'][0] = -1.0

    assert press.result.time[0] == REPORT_TIMES[0]
    assert press.result.tablet_density[0] == pytest.approx(TABLET_DENSITY,
                                                           rel=HAND_RTOL)


def test_profile_refuses_a_press_that_was_not_solved(path):
    press = _press()
    press.Phases = _charge(path, CHARGE_API_FRACTION, mass=CHARGE_MASS)

    with pytest.raises(PharmaPySpecificationError,
                       match='solve it before asking for the dissolution '
                             'of its tablets'):
        _front_model().tablet_profile(press, 'A', TEST_TIMES)


def test_profile_refuses_a_species_that_the_press_does_not_hold(path):
    press, _ = _solved_press(path)

    with pytest.raises(PharmaPyValueError,
                       match="'api' must be one of the species of the "
                             "press.*'A', 'B'.*got 'API'"):
        _front_model().tablet_profile(press, 'API', TEST_TIMES)


def test_profile_refuses_what_is_not_a_press(path):
    with pytest.raises(PharmaPyTypeError,
                       match="'press' must be a PharmaPy TabletPress; got "
                             'SolidPhase'):
        _front_model().tablet_profile(_charge(path, CHARGE_API_FRACTION),
                                      'A', TEST_TIMES)


@pytest.mark.parametrize('test_time, message', [
    (60.0, "'test_time' must be one-dimensional"),
    (TEST_TIMES.reshape(2, 2), "'test_time' must be one-dimensional"),
    ([5.0, -1.0], "'test_time' must be finite and not negative")])
def test_profile_refuses_test_times(path, test_time, message):
    press, _ = _solved_press(path)

    with pytest.raises(PharmaPyValueError, match=message):
        _front_model().tablet_profile(press, 'A', test_time)


def test_profile_refuses_tablets_outside_the_capillary_law(path):
    press, _ = _solved_press(path)
    # A critical porosity below the 0.298 of the tablets of the press.
    model = _front_model(capillary_radius=functools.partial(
        exponential_capillary_radius, critical_radius=CRITICAL_RADIUS,
        critical_porosity=0.25, exponent=RADIUS_EXPONENT))

    with pytest.raises(PharmaPyValueError,
                       match="'porosity' must not exceed "
                             "'critical_porosity'"):
        model.tablet_profile(press, 'A', TEST_TIMES)
