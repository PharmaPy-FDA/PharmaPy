"""Capillary, release and crystal laws of ``TabletDissolution``.

The laws are checked against hand values, against the tablets that
Ferdoush and Gonzalez (2024, Int. J. Pharm. 664:124635) describe, and
against the differential equations of the sources integrated with SciPy.
"""

import math

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.TabletDissolution import (REFERENCE_SIZE, CrystalDissolution,
                                        FirstOrderRelease, WettingFront,
                                        exponential_capillary_radius,
                                        kozeny_carman_capillary_radius,
                                        penetration_coefficient)

pytestmark = pytest.mark.unit

METRE_PER_MICROMETRE = 1.0e-6  # [m/um], exact
METRE_PER_MILLIMETRE = 1.0e-3  # [m/mm], exact
METRE_PER_NANOMETRE = 1.0e-9  # [m/nm], exact
# Products, quotients and powers of a few numbers of order one.
ALGEBRAIC_RTOL = 1e-12  # [-]
# Hand values are carried with seven significant digits.
HAND_RTOL = 2e-6  # [-]

# Liquid and solid of Table 2 of Ferdoush and Gonzalez (2024): water on
# microcrystalline cellulose.
SURFACE_TENSION = 72.3e-3  # [N/m]
VISCOSITY = 1.002e-3  # [Pa s]
CONTACT_ANGLE = math.radians(64.3)  # [rad]
# Their tablets of 17 % acetaminophen pressed to in-die relative densities
# of 0.95 and 0.80: capillary radius of Table 3, radius and height of
# Table 7. The first is squat (half of its height is below its radius),
# the second is tall.
SQUAT_CAPILLARY_RADIUS = 3.74 * METRE_PER_NANOMETRE  # [m]
SQUAT_RADIUS = 3.02 * METRE_PER_MILLIMETRE  # [m]
SQUAT_HEIGHT = 5.25 * METRE_PER_MILLIMETRE  # [m]
TALL_CAPILLARY_RADIUS = 8.71 * METRE_PER_NANOMETRE  # [m]
TALL_RADIUS = 3.04 * METRE_PER_MILLIMETRE  # [m]
TALL_HEIGHT = 6.13 * METRE_PER_MILLIMETRE  # [m]
# 3.74e-9 * 72.3e-3 * cos(64.3 deg) / (2 * 1.002e-3), with
# cos(64.3 deg) = 0.4336591.
SQUAT_PENETRATION = 5.851411e-8  # [m**2/s]
# (5.25e-3 / 2) ** 2 / 5.851411e-8: the faces meet first.
SQUAT_WETTING_TIME = 117.7601  # [s]
# 8.71e-9 * 72.3e-3 * 0.4336591 / (2 * 1.002e-3).
TALL_PENETRATION = 1.362722e-7  # [m**2/s]
# (3.04e-3) ** 2 / 1.362722e-7: the band reaches the axis first.
TALL_WETTING_TIME = 67.81722  # [s]

# Constructed case with round numbers: a liquid that enters 1 mm in 100 s.
ROUND_PENETRATION = 1.0e-8  # [m**2/s]
ROUND_TIME = 100.0  # [s]
ROUND_DEPTH = 1.0e-3  # [m]

# Constructed crystals: two sizes with unequal fractions, so that a
# fraction paired with the other size changes the result, shrinking at
# 0.5 um/s.
TWO_SIZES = (40.0e-6, 100.0e-6)  # [m]
TWO_FRACTIONS = (0.25, 0.75)  # [-]
CONSTANT_RATE = 0.5e-6  # [m/s]
# After 40 s the sizes are 20 and 80 um:
# 1 - (0.25 * 0.5 ** 3 + 0.75 * 0.8 ** 3).
TWO_SIZES_DISSOLVED = 0.58475  # [-]
# The fractions in the opposite order: 1 - (0.75 * 0.125 + 0.25 * 0.512).
TWO_SIZES_DISSOLVED_REVERSED = 0.77825  # [-]


def _dry_core_fraction(depth, diameter, height):
    """Evaluate the dry fraction of a cylinder from the volume of its core.

    Parameters
    ----------
    depth : float
        Depth that the liquid has reached from every surface [m].
    diameter : float
        Diameter of the cylinder [m].
    height : float
        Height of the cylinder [m].

    Returns
    -------
    float
        Volume of the dry core, a cylinder that is ``depth`` smaller on
        every side, over the volume of the cylinder [-].
    """
    core = math.pi / 4 * (diameter - 2 * depth) ** 2 * (height - 2 * depth)
    whole = math.pi / 4 * diameter ** 2 * height  # [m**3]

    return core / whole


def _integrated_size(size, rate_coefficient, exponent, time):
    """Integrate the shrinking of one crystal with SciPy.

    Parameters
    ----------
    size : float
        Initial size of the crystal [m].
    rate_coefficient : float
        Rate at which a crystal of ``REFERENCE_SIZE`` shrinks [m/s].
    exponent : float
        Exponent of the size in the rate [-].
    time : float
        Time in the liquid [s], before the crystal vanishes.

    Returns
    -------
    float
        Size of the crystal after ``time`` [m].
    """
    def rate(_, current):
        """Rate of change of the size [m/s] at the size ``current`` [m]."""
        return -rate_coefficient * (current / REFERENCE_SIZE) ** exponent

    solution = solve_ivp(rate, (0.0, time), [size], rtol=1e-10,
                         atol=1e-10 * size)

    return float(solution.y[0, -1])


def test_exponential_capillary_radius_matches_hand_values():
    # exp(ln(2) * (0.2 - 0.4) / 0.2) = 1 / 2.
    assert exponential_capillary_radius(
        0.2, 8.0e-9, 0.4, math.log(2)) == pytest.approx(
            4.0e-9, rel=ALGEBRAIC_RTOL)
    # 8e-9 * exp(0.6 * (0.25 - 0.4) / 0.25) = 8e-9 * exp(-0.36).
    assert exponential_capillary_radius(
        0.25, 8.0e-9, 0.4, 0.6) == pytest.approx(5.581411e-9,
                                                 rel=HAND_RTOL)


def test_exponential_capillary_radius_of_published_tablets():
    """Acetaminophen fit of Ferdoush and Gonzalez (2024), Section 5.2."""
    radius = exponential_capillary_radius(
        np.array([0.28, 0.40, 0.43]), 9.75e-9, 0.43, 0.36)

    # 9.75 * exp(0.36 * (0.28 - 0.43) / 0.28) and the same at 0.40.
    assert radius == pytest.approx([8.039848e-9, 9.490272e-9, 9.75e-9],
                                   rel=HAND_RTOL)


def test_exponential_capillary_radius_keeps_the_shape_of_the_porosity():
    porosity = np.array([[0.1, 0.2, 0.3], [0.15, 0.25, 0.35]])  # [-]

    radius = exponential_capillary_radius(porosity, 9.75e-9, 0.43, 0.36)

    assert radius.shape == (2, 3)
    assert np.all(np.diff(radius, axis=1) > 0)
    assert np.ndim(exponential_capillary_radius(0.2, 9.75e-9, 0.43,
                                                0.36)) == 0


@pytest.mark.parametrize('arguments, name', [
    ((0.0, 9.75e-9, 0.43, 0.36), 'porosity'),
    ((-0.1, 9.75e-9, 0.43, 0.36), 'porosity'),
    ((math.nan, 9.75e-9, 0.43, 0.36), 'porosity'),
    ((0.44, 9.75e-9, 0.43, 0.36), 'porosity'),
    (([0.2, 0.5], 9.75e-9, 0.43, 0.36), 'porosity'),
    ((0.2, 0.0, 0.43, 0.36), 'critical_radius'),
    ((0.2, 9.75e-9, 0.0, 0.36), 'critical_porosity'),
    ((0.2, 9.75e-9, 1.0, 0.36), 'critical_porosity'),
    ((0.2, 9.75e-9, 0.43, -0.1), 'exponent'),
    ((0.2, 9.75e-9, 0.43, math.inf), 'exponent')])
def test_exponential_capillary_radius_refuses(arguments, name):
    with pytest.raises(PharmaPyValueError, match=f"'{name}'"):
        exponential_capillary_radius(*arguments)


def test_kozeny_carman_capillary_radius_matches_hand_values():
    # 0.5 ** 3 / 0.5 ** 2 = 1 / 2 and 0.2 ** 3 / 0.8 ** 2 = 1 / 80.
    radius = kozeny_carman_capillary_radius(np.array([0.5, 0.2]), 4.0e-6)

    assert radius == pytest.approx([2.0e-6, 5.0e-8], rel=ALGEBRAIC_RTOL)
    assert np.ndim(kozeny_carman_capillary_radius(0.5, 4.0e-6)) == 0


def test_kozeny_carman_capillary_radius_of_published_tablet():
    """Acetaminophen of Table 8 of Yang et al. (2026) at a porosity of 0.31."""
    # 5.46 um * 0.31 ** 3 / 0.69 ** 2 = 5.46 um * 0.06257299.
    assert kozeny_carman_capillary_radius(
        0.31, 5.46e-6) == pytest.approx(3.416485e-7, rel=HAND_RTOL)


@pytest.mark.parametrize('porosity, coefficient, name', [
    (0.0, 5.46e-6, 'porosity'), (1.0, 5.46e-6, 'porosity'),
    (-0.2, 5.46e-6, 'porosity'), (math.inf, 5.46e-6, 'porosity'),
    (0.3, 0.0, 'radius_coefficient'), (0.3, -1e-6, 'radius_coefficient'),
    (0.3, math.nan, 'radius_coefficient')])
def test_kozeny_carman_capillary_radius_refuses(porosity, coefficient,
                                                name):
    with pytest.raises(PharmaPyValueError, match=f"'{name}'"):
        kozeny_carman_capillary_radius(porosity, coefficient)


def test_penetration_coefficient_matches_hand_value():
    # 2e-9 * 0.05 * cos(pi / 3) / (2 * 1e-3) with cos(pi / 3) = 1 / 2.
    assert penetration_coefficient(
        2.0e-9, 0.05, math.pi / 3, 1.0e-3) == pytest.approx(
            2.5e-8, rel=ALGEBRAIC_RTOL)


def test_penetration_coefficient_of_published_tablets():
    coefficient = penetration_coefficient(
        np.array([SQUAT_CAPILLARY_RADIUS, TALL_CAPILLARY_RADIUS]),
        SURFACE_TENSION, CONTACT_ANGLE, VISCOSITY)

    assert coefficient == pytest.approx(
        [SQUAT_PENETRATION, TALL_PENETRATION], rel=HAND_RTOL)
    assert np.ndim(penetration_coefficient(
        SQUAT_CAPILLARY_RADIUS, SURFACE_TENSION, CONTACT_ANGLE,
        VISCOSITY)) == 0


def test_penetration_coefficient_refuses_an_angle_in_degrees():
    with pytest.raises(PharmaPyValueError, match='numpy.deg2rad'):
        penetration_coefficient(SQUAT_CAPILLARY_RADIUS, SURFACE_TENSION,
                                64.3, VISCOSITY)


@pytest.mark.parametrize('arguments, name', [
    ((0.0, 0.05, 1.0, 1e-3), 'capillary_radius'),
    ((2e-9, 0.0, 1.0, 1e-3), 'surface_tension'),
    ((2e-9, 0.05, 1.0, 0.0), 'viscosity'),
    ((2e-9, 0.05, math.pi / 2, 1e-3), 'contact_angle'),
    ((2e-9, 0.05, -0.1, 1e-3), 'contact_angle'),
    ((2e-9, 0.05, math.nan, 1e-3), 'contact_angle')])
def test_penetration_coefficient_refuses(arguments, name):
    with pytest.raises(PharmaPyValueError, match=f"'{name}'"):
        penetration_coefficient(*arguments)


def test_wetting_front_matches_hand_values():
    # At a depth of 1 mm, a tablet of 8 mm by 4 mm is dry over 3/4 of its
    # radius and 1/2 of its height, and one of 4 mm by 8 mm over 1/2 of
    # its radius and 3/4 of its height.
    squat = WettingFront(ROUND_PENETRATION, 8.0e-3, 4.0e-3)
    tall = WettingFront(ROUND_PENETRATION, 4.0e-3, 8.0e-3)

    assert squat.depth(ROUND_TIME) == pytest.approx(ROUND_DEPTH,
                                                    rel=ALGEBRAIC_RTOL)
    # 1 - (3 / 4) ** 2 * (1 / 2) and 1 - (1 / 2) ** 2 * (3 / 4).
    assert squat.released_fraction(ROUND_TIME) == pytest.approx(
        0.71875, rel=ALGEBRAIC_RTOL)
    assert tall.released_fraction(ROUND_TIME) == pytest.approx(
        0.8125, rel=ALGEBRAIC_RTOL)
    # Both are wet when the front has travelled 2 mm: 4e-6 / 1e-8.
    assert squat.wetting_depth == pytest.approx(2.0e-3, rel=ALGEBRAIC_RTOL)
    assert squat.wetting_time == pytest.approx(400.0, rel=ALGEBRAIC_RTOL)
    assert tall.wetting_time == pytest.approx(400.0, rel=ALGEBRAIC_RTOL)


@pytest.mark.parametrize('diameter, height', [
    (2 * SQUAT_RADIUS, SQUAT_HEIGHT), (2 * TALL_RADIUS, TALL_HEIGHT)])
def test_wetting_front_leaves_the_dry_core_of_the_tablet(diameter, height):
    front = WettingFront(SQUAT_PENETRATION, diameter, height)
    time = np.array([0.0, 5.0, 20.0, 60.0, 100.0])  # [s]

    released = front.released_fraction(time)

    assert released[0] == 0.0
    for instant, fraction in zip(time[1:], released[1:]):
        depth = math.sqrt(SQUAT_PENETRATION * instant)  # [m]
        assert 0.0 < fraction < 1.0
        assert 1 - fraction == pytest.approx(
            _dry_core_fraction(depth, diameter, height),
            rel=ALGEBRAIC_RTOL)


def test_wetting_time_of_published_tablets():
    """Tablets of Ferdoush and Gonzalez (2024): Eq. 21, Tables 3 and 7."""
    squat = WettingFront(SQUAT_PENETRATION, 2 * SQUAT_RADIUS, SQUAT_HEIGHT)
    tall = WettingFront(TALL_PENETRATION, 2 * TALL_RADIUS, TALL_HEIGHT)

    assert squat.wetting_time == pytest.approx(SQUAT_WETTING_TIME,
                                               rel=HAND_RTOL)
    assert tall.wetting_time == pytest.approx(TALL_WETTING_TIME,
                                              rel=HAND_RTOL)


def test_wetting_front_is_complete_from_the_wetting_time_on():
    front = WettingFront(ROUND_PENETRATION, 8.0e-3, 4.0e-3)
    time = np.array([[399.0, 400.0], [401.0, 4000.0]])  # [s]

    released = front.released_fraction(time)

    assert released.shape == (2, 2)
    assert released[0, 0] < 1.0
    assert np.all(released.ravel()[1:] == 1.0)
    assert np.ndim(front.released_fraction(100.0)) == 0


@pytest.mark.parametrize('release', [
    WettingFront(ROUND_PENETRATION, 8.0e-3, 4.0e-3),
    WettingFront(ROUND_PENETRATION, 4.0e-3, 8.0e-3),
    FirstOrderRelease(ROUND_PENETRATION, 8.0e-9)])
def test_release_per_depth_is_the_slope_of_the_released_fraction(release):
    depth = np.array([0.2e-3, 0.9e-3, 1.7e-3])  # [m]
    # Central difference over 1 nm: its error is far below the tolerance
    # for the cubic and the exponential, and round-off is about 1e-7 of
    # the slope.
    step = 1.0e-9  # [m]
    slope = (release.released_at_depth(depth + step)
             - release.released_at_depth(depth - step)) / (2 * step)

    assert release.release_per_depth(depth) == pytest.approx(slope,
                                                             rel=1e-6)
    assert np.all(slope > 0)


def test_release_per_depth_of_a_wet_tablet_is_zero():
    front = WettingFront(ROUND_PENETRATION, 8.0e-3, 4.0e-3)

    gain = front.release_per_depth(np.array([1.999e-3, 2.0e-3, 3.0e-3]))

    assert gain[0] > 0
    assert np.all(gain[1:] == 0.0)
    assert np.ndim(front.release_per_depth(1.0e-3)) == 0


@pytest.mark.parametrize('arguments, name', [
    ((0.0, 8e-3, 4e-3), 'penetration_coefficient'),
    ((math.nan, 8e-3, 4e-3), 'penetration_coefficient'),
    ((1e-8, 0.0, 4e-3), 'diameter'),
    ((1e-8, 8e-3, -4e-3), 'height')])
def test_wetting_front_refuses(arguments, name):
    with pytest.raises(PharmaPyValueError, match=f"'{name}'"):
        WettingFront(*arguments)


@pytest.mark.parametrize('release', [
    WettingFront(ROUND_PENETRATION, 8.0e-3, 4.0e-3),
    FirstOrderRelease(ROUND_PENETRATION, 8.0e-9)])
@pytest.mark.parametrize('time', [-1.0, math.nan, [0.0, math.inf]])
def test_release_refuses_a_time(release, time):
    with pytest.raises(PharmaPyValueError, match="'time'"):
        release.released_fraction(time)


def test_first_order_release_matches_hand_values():
    # Pores of 8 mm**3 have a length of 2 mm; the liquid is 1 mm deep at
    # 100 s and 2 mm deep at 400 s: 1 - exp(-1 / 2) and 1 - exp(-1).
    release = FirstOrderRelease(ROUND_PENETRATION, 8.0e-9)

    assert release.pore_length == pytest.approx(2.0e-3, rel=ALGEBRAIC_RTOL)
    assert release.released_fraction(
        np.array([0.0, 100.0, 400.0])) == pytest.approx(
            [0.0, 0.3934693, 0.6321206], rel=HAND_RTOL)
    assert np.ndim(release.released_fraction(100.0)) == 0


def test_first_order_release_integrates_the_published_rate():
    """Eqs. 13 and 16 of Yang et al. (2026) as they are printed."""
    capillary_radius = 3.4e-7  # [m]
    contact_angle = math.radians(88.2)  # [rad]
    pore_volume = 3.0e-8  # [m**3]
    time = 60.0  # [s]

    def release_rate(instant):
        """Rate of Eq. 13 [1/s] at the time ``instant`` [s]."""
        return (math.sqrt(capillary_radius * SURFACE_TENSION
                          * math.cos(contact_angle) / (2 * VISCOSITY))
                / pore_volume ** (1 / 3) / (2 * math.sqrt(instant)))

    # The rate has an integrable singularity at time zero, which the
    # quadrature resolves to its default tolerance of 1.5e-8.
    exponent, _ = quad(release_rate, 0.0, time)
    release = FirstOrderRelease(
        penetration_coefficient(capillary_radius, SURFACE_TENSION,
                                contact_angle, VISCOSITY), pore_volume)

    assert 0.3 < exponent < 3.0
    assert 1 - release.released_fraction(time) == pytest.approx(
        math.exp(-exponent), rel=1e-6)


def test_first_order_release_has_no_end():
    release = FirstOrderRelease(ROUND_PENETRATION, 8.0e-9)

    assert release.wetting_depth == math.inf
    assert release.wetting_time == math.inf
    assert 0.99 < release.released_fraction(1.0e5) < 1.0


@pytest.mark.parametrize('coefficient, pore_volume, name', [
    (0.0, 8e-9, 'penetration_coefficient'), (1e-8, 0.0, 'pore_volume'),
    (1e-8, math.inf, 'pore_volume')])
def test_first_order_release_refuses(coefficient, pore_volume, name):
    with pytest.raises(PharmaPyValueError, match=f"'{name}'"):
        FirstOrderRelease(coefficient, pore_volume)


def test_crystals_of_one_size_follow_the_closed_form():
    # A crystal of 100 um that shrinks at 0.5 um/s is 75 um after 50 s
    # and vanishes at 200 s: 1 - 0.75 ** 3.
    crystals = CrystalDissolution([100.0e-6], [1.0], CONSTANT_RATE)

    assert crystals.dissolved_fraction(50.0) == pytest.approx(
        0.578125, rel=ALGEBRAIC_RTOL)
    assert crystals.dissolution_time == pytest.approx(200.0,
                                                      rel=ALGEBRAIC_RTOL)
    assert np.ndim(crystals.dissolved_fraction(50.0)) == 0


def test_crystals_pair_each_fraction_with_its_size():
    forward = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, CONSTANT_RATE)
    reversed_ = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS[::-1],
                                   CONSTANT_RATE)
    shuffled = CrystalDissolution(TWO_SIZES[::-1], TWO_FRACTIONS[::-1],
                                  CONSTANT_RATE)

    assert forward.dissolved_fraction(40.0) == pytest.approx(
        TWO_SIZES_DISSOLVED, rel=ALGEBRAIC_RTOL)
    assert reversed_.dissolved_fraction(40.0) == pytest.approx(
        TWO_SIZES_DISSOLVED_REVERSED, rel=ALGEBRAIC_RTOL)
    assert shuffled.dissolved_fraction(40.0) == pytest.approx(
        TWO_SIZES_DISSOLVED, rel=ALGEBRAIC_RTOL)


def test_crystals_dissolve_from_zero_to_one():
    crystals = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, CONSTANT_RATE)
    # The crystals of 40 um vanish at 80 s and those of 100 um at 200 s.
    time = np.array([[0.0, 40.0, 80.0], [150.0, 200.0, 900.0]])  # [s]

    dissolved = crystals.dissolved_fraction(time)

    assert crystals.dissolution_time == pytest.approx(200.0,
                                                      rel=ALGEBRAIC_RTOL)
    assert dissolved.shape == (2, 3)
    assert dissolved[0, 0] == 0.0
    assert np.all(np.diff(dissolved.ravel()[:5]) > 0)
    assert dissolved[1, 1] == pytest.approx(1.0, rel=ALGEBRAIC_RTOL)
    assert dissolved[1, 2] == dissolved[1, 1]
    # At 80 s only the large crystals are left, at 60 um:
    # 1 - 0.75 * 0.6 ** 3.
    assert dissolved[0, 2] == pytest.approx(0.838, rel=ALGEBRAIC_RTOL)


def test_size_dependent_rate_matches_hand_values():
    # Exponent 1/2 with 0.1 um/s at 1 um: the square root of the size in
    # micrometres falls by 0.05 per second, from 10 to 5 in 100 s, so the
    # crystal of 100 um is 25 um: 1 - (1 / 4) ** 3. It vanishes at 200 s.
    growing = CrystalDissolution([100.0e-6], [1.0], 0.1e-6, exponent=0.5)
    # Exponent -1 with 1 um/s at 1 um: the square of the size in
    # micrometres falls by 2 per second, from 100 to 64 in 18 s, so the
    # crystal of 10 um is 8 um: 1 - 0.8 ** 3. It vanishes at 50 s.
    falling = CrystalDissolution([10.0e-6], [1.0], 1.0e-6, exponent=-1.0)

    assert growing.dissolved_fraction(100.0) == pytest.approx(
        0.984375, rel=ALGEBRAIC_RTOL)
    assert growing.dissolution_time == pytest.approx(200.0,
                                                     rel=ALGEBRAIC_RTOL)
    assert falling.dissolved_fraction(18.0) == pytest.approx(
        0.488, rel=ALGEBRAIC_RTOL)
    assert falling.dissolution_time == pytest.approx(50.0,
                                                     rel=ALGEBRAIC_RTOL)


@pytest.mark.parametrize('exponent', [0.61, 0.0, -0.4])
def test_size_dependent_rate_integrates_the_published_law(exponent):
    """Eq. 6 of Yang et al. (2026) far from saturation, per crystal.

    The rate is that of acetaminophen in their Table 8, 0.0308 um/s at
    1 um, with their exponent of 0.61 and with two others.
    """
    rate_coefficient = 0.0308e-6  # [m/s]
    time = 12.0  # [s]
    crystals = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS,
                                  rate_coefficient, exponent=exponent)

    left = sum(
        fraction * (_integrated_size(size, rate_coefficient, exponent,
                                     time) / size) ** 3
        for size, fraction in zip(TWO_SIZES, TWO_FRACTIONS))  # [-]

    assert 0.002 < 1 - left < 0.5
    # The integration is to a relative tolerance of 1e-10 in the size.
    assert crystals.dissolved_fraction(time) == pytest.approx(1 - left,
                                                              rel=1e-7)


def test_constant_rate_does_not_depend_on_the_reference_size():
    time = np.array([10.0, 40.0, 120.0])  # [s]
    default = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, CONSTANT_RATE)
    other = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, CONSTANT_RATE,
                               exponent=0.0, reference_size=3.0e-5)

    assert other.dissolved_fraction(time) == pytest.approx(
        default.dissolved_fraction(time), rel=ALGEBRAIC_RTOL)


def test_rate_coefficient_is_the_rate_at_the_reference_size():
    # The same law stated at 1 um and at 100 um: with an exponent of 1/2
    # the rate at 100 um is ten times the rate at 1 um.
    time = np.array([10.0, 40.0, 120.0])  # [s]
    at_micrometre = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, 0.02e-6,
                                       exponent=0.5)
    at_hundred = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, 0.2e-6,
                                    exponent=0.5, reference_size=100.0e-6)

    dissolved = at_micrometre.dissolved_fraction(time)

    assert np.all((dissolved > 0.01) & (dissolved < 0.99))
    assert at_hundred.dissolved_fraction(time) == pytest.approx(
        dissolved, rel=ALGEBRAIC_RTOL)


def test_sizes_without_crystals_are_left_out():
    # A grid that starts at zero, as the size grid of a crystallizer may.
    crystals = CrystalDissolution([0.0, 40.0e-6, 70.0e-6, 100.0e-6],
                                  [0.0, 0.25, 0.0, 0.75], CONSTANT_RATE)

    assert crystals.sizes == pytest.approx(TWO_SIZES)
    assert crystals.volume_fractions == pytest.approx(TWO_FRACTIONS)
    assert crystals.dissolved_fraction(40.0) == pytest.approx(
        TWO_SIZES_DISSOLVED, rel=ALGEBRAIC_RTOL)


def test_fractions_are_divided_by_their_sum():
    # Fractions that sum to one within the allowance of the distribution,
    # FRACTION_SUM_ATOL of TabletQuality, still dissolve to one.
    excess = 1 + 5.0e-7  # [-]
    crystals = CrystalDissolution(
        TWO_SIZES, [fraction * excess for fraction in TWO_FRACTIONS],
        CONSTANT_RATE)

    assert crystals.dissolved_fraction(900.0) == pytest.approx(
        1.0, rel=ALGEBRAIC_RTOL)
    assert crystals.dissolved_fraction(40.0) == pytest.approx(
        TWO_SIZES_DISSOLVED, rel=ALGEBRAIC_RTOL)


@pytest.mark.parametrize('sizes, fractions, message', [
    ([0.0, 100e-6], [0.5, 0.5], 'size zero'),
    ([40e-6, 100e-6], [0.5, 0.6], 'sum to one'),
    ([40e-6, -100e-6], [0.5, 0.5], "'sizes'"),
    ([40e-6, 100e-6], [1.0], 'one fraction per size'),
    ([[40e-6, 100e-6]], [[0.5, 0.5]], 'one-dimensional')])
def test_crystals_refuse_a_distribution(sizes, fractions, message):
    with pytest.raises(PharmaPyValueError, match=message):
        CrystalDissolution(sizes, fractions, CONSTANT_RATE)


@pytest.mark.parametrize('keywords, name', [
    ({'rate_coefficient': 0.0}, 'rate_coefficient'),
    ({'rate_coefficient': math.nan}, 'rate_coefficient'),
    ({'rate_coefficient': 1e-7, 'exponent': 1.0}, 'exponent'),
    ({'rate_coefficient': 1e-7, 'exponent': math.nan}, 'exponent'),
    ({'rate_coefficient': 1e-7, 'exponent': -math.inf}, 'exponent'),
    ({'rate_coefficient': 1e-7, 'exponent': 'half'}, 'exponent'),
    ({'rate_coefficient': 1e-7, 'reference_size': 0.0}, 'reference_size')])
def test_crystals_refuse_a_rate(keywords, name):
    with pytest.raises(PharmaPyValueError, match=f"'{name}'"):
        CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, **keywords)


@pytest.mark.parametrize('time', [-1.0, math.nan, [0.0, math.inf]])
def test_crystals_refuse_a_time(time):
    crystals = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, CONSTANT_RATE)

    with pytest.raises(PharmaPyValueError, match="'time'"):
        crystals.dissolved_fraction(time)
