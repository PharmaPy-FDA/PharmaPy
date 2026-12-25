"""Dissolution profile of a tablet, ``DissolvingTablet``.

The profile is checked in its limits (release or crystals much faster
than the other), against an integral in closed form, and against the
convolution in time of the release rates that the sources print,
evaluated with SciPy.
"""

import math

import numpy as np
import pytest
from numpy.polynomial import Polynomial
from scipy.integrate import quad

from PharmaPy.Errors import PharmaPyTypeError, PharmaPyValueError
from PharmaPy.TabletDissolution import (QUADRATURE_NODES, TIME_RTOL,
                                        CrystalDissolution,
                                        DissolvingTablet,
                                        FirstOrderRelease, WettingFront)

pytestmark = pytest.mark.unit

# Products, quotients and powers of a few numbers of order one.
ALGEBRAIC_RTOL = 1e-12  # [-]
# Accuracy of the profile with the default rule where crystals vanish
# while the tablet still releases others: the measurement behind
# ``QUADRATURE_NODES`` gave 2e-8.
PROFILE_ATOL = 5e-8  # [-]

# Constructed tablet: 8 mm by 5 mm, wet when the front has travelled
# 2.5 mm, at (2.5e-3) ** 2 / 1.2e-7 = 52.083 s. Its diameter and height
# differ so that one taken for the other changes the result.
PENETRATION = 1.2e-7  # [m**2/s]
DIAMETER = 8.0e-3  # [m]
HEIGHT = 5.0e-3  # [m]
# Pores of 8 mm**3 have a length of 2 mm.
PORE_VOLUME = 8.0e-9  # [m**3]
PORE_LENGTH = 2.0e-3  # [m]
# Crystals of two sizes with unequal fractions.
TWO_SIZES = (40.0e-6, 100.0e-6)  # [m]
TWO_FRACTIONS = (0.25, 0.75)  # [-]
# At 4 um/s they vanish 10 s and 25 s after their release, while the
# tablet still wets; at 0.5 um/s the large ones last 200 s.
FAST_RATE = 4.0e-6  # [m/s]
SLOW_RATE = 0.5e-6  # [m/s]


def _front_rate_times_root(instant, radius, height):
    """Evaluate the wetting rate of a cylinder without its singularity.

    Eq. 22 of Ferdoush and Gonzalez (2024, Int. J. Pharm. 664:124635)
    with ``PENETRATION`` for the group of the liquid and the pores,
    multiplied by the square root of the time.

    Parameters
    ----------
    instant : float
        Time since the tablet met the liquid [s], before it is wet.
    radius : float
        Radius of the tablet [m].
    height : float
        Height of the tablet [m].

    Returns
    -------
    float
        Rate of wetting times ``sqrt(instant)`` [1/s**0.5].
    """
    depth = math.sqrt(PENETRATION * instant)  # [m]

    return (math.sqrt(PENETRATION) * (1 - depth / radius)
            * (1 / height + 1 / radius - 3 * depth / (radius * height)))


def _first_order_rate_times_root(instant, pore_length):
    """Evaluate the release rate of bound crystals without its singularity.

    Eq. 13 of Yang et al. (2026, Int. J. Pharm. 701:127084) times the
    bound fraction that their Eq. 16 gives, multiplied by the square root
    of the time.

    Parameters
    ----------
    instant : float
        Time since the tablet met the liquid [s].
    pore_length : float
        Cube root of the volume of the pores [m].

    Returns
    -------
    float
        Rate of release times ``sqrt(instant)`` [1/s**0.5].
    """
    bound = math.exp(-math.sqrt(PENETRATION * instant) / pore_length)

    return math.sqrt(PENETRATION) / (2 * pore_length) * bound


def _convolution_in_time(rate_times_root, crystals, time, end, lifetimes):
    """Integrate a release rate against the dissolution of loose crystals.

    Parameters
    ----------
    rate_times_root : callable
        Release rate times the square root of the time, a function of the
        time [s] without a singularity at zero.
    crystals : CrystalDissolution
        Crystals of the tablet.
    time : float
        Time at which the dissolved fraction is wanted [s].
    end : float
        Time at which the release ends [s], or ``time`` if it is sooner.
    lifetimes : sequence of float
        Time in the liquid at which the crystals of each size vanish [s],
        where the integrand has a kink.

    Returns
    -------
    float
        Dissolved fraction of the drug of the tablet [-], to the 1e-12 of
        the adaptive quadrature.
    """
    kinks = sorted(time - life for life in lifetimes
                   if 0 < time - life < end)  # [s]
    edges = [0.0] + kinks + [end]  # [s]

    def smooth(instant):
        """Integrand over ``1 / sqrt(instant)`` at ``instant`` [s]."""
        return rate_times_root(instant) * float(
            crystals.dissolved_fraction(time - instant))

    # The weight handles the singularity of the rate at time zero.
    total, _ = quad(smooth, edges[0], edges[1], weight='alg',
                    wvar=(-0.5, 0), epsabs=1e-13, epsrel=1e-12)
    for low, high in zip(edges[1:-1], edges[2:]):
        part, _ = quad(lambda instant: smooth(instant) / math.sqrt(instant),
                       low, high, epsabs=1e-13, epsrel=1e-12)
        total += part

    return total


@pytest.fixture
def front():
    """Wetting front in the constructed tablet.

    Returns
    -------
    WettingFront
        Tablet of ``DIAMETER`` by ``HEIGHT`` [m] with ``PENETRATION``
        [m**2/s].
    """
    return WettingFront(PENETRATION, DIAMETER, HEIGHT)


@pytest.fixture
def first_order():
    """First-order release of the constructed tablet.

    Returns
    -------
    FirstOrderRelease
        Tablet with pores of ``PORE_VOLUME`` [m**3] and ``PENETRATION``
        [m**2/s].
    """
    return FirstOrderRelease(PENETRATION, PORE_VOLUME)


def test_tablet_before_any_crystal_vanishes_matches_the_closed_form(front):
    # One size at a constant rate: until the first crystals vanish, at
    # 200 s, the integrand over the depth is a polynomial.
    life = 200.0  # [s]
    time = 30.0  # [s]
    tablet = DissolvingTablet(
        CrystalDissolution([100.0e-6], [1.0], SLOW_RATE), front)

    depth = Polynomial([0.0, 1.0])  # [m]
    released = 1 - (1 - 2 * depth / DIAMETER) ** 2 * (1 - 2 * depth / HEIGHT)
    age_over_life = (time - depth ** 2 / PENETRATION) / life  # [-]
    integral = (released.deriv() * (1 - (1 - age_over_life) ** 3)).integ()
    reach = math.sqrt(PENETRATION * time)  # [m]
    expected = integral(reach) - integral(0.0)  # [-]

    assert reach < front.wetting_depth
    assert 0.2 < expected < 0.4
    assert tablet.dissolved_fraction(time) == pytest.approx(
        expected, rel=ALGEBRAIC_RTOL)
    assert np.ndim(tablet.dissolved_fraction(time)) == 0


@pytest.mark.parametrize('time', [12.0, 20.0, 30.0, 52.0, 60.0])
def test_front_tablet_matches_the_published_convolution(front, time):
    """Eqs. 22 and 23 of Ferdoush and Gonzalez (2024) in time."""
    crystals = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, FAST_RATE)
    tablet = DissolvingTablet(crystals, front)

    expected = _convolution_in_time(
        lambda instant: _front_rate_times_root(instant, DIAMETER / 2,
                                               HEIGHT),
        crystals, time, min(time, front.wetting_time), (10.0, 25.0))

    assert 0.5 < expected < 0.999
    assert tablet.dissolved_fraction(time) == pytest.approx(
        expected, abs=PROFILE_ATOL)


@pytest.mark.parametrize('exponent, rate', [(0.0, SLOW_RATE),
                                            (0.61, 0.0308e-6)])
@pytest.mark.parametrize('time', [30.0, 150.0, 400.0, 3000.0])
def test_first_order_tablet_matches_the_published_convolution(
        first_order, exponent, rate, time):
    """Eqs. 13 and 16 of Yang et al. (2026) with loose crystals in time."""
    crystals = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, rate,
                                  exponent=exponent)
    tablet = DissolvingTablet(crystals, first_order)
    lifetimes = [
        CrystalDissolution([size], [1.0], rate,
                           exponent=exponent).dissolution_time
        for size in TWO_SIZES]  # [s]

    expected = _convolution_in_time(
        lambda instant: _first_order_rate_times_root(instant, PORE_LENGTH),
        crystals, time, time, lifetimes)

    assert 0.05 < expected < 1 - 1e-5
    assert tablet.dissolved_fraction(time) == pytest.approx(
        expected, abs=PROFILE_ATOL)


@pytest.mark.parametrize('release', [
    WettingFront(PENETRATION, DIAMETER, HEIGHT),
    FirstOrderRelease(PENETRATION, PORE_VOLUME)])
def test_crystals_that_dissolve_at_once_follow_the_release(release):
    # Crystals of 1 um at 1 m/s vanish in a microsecond.
    tablet = DissolvingTablet(CrystalDissolution([1.0e-6], [1.0], 1.0),
                              release)
    time = np.array([1.0, 30.0, 52.0, 300.0])  # [s]

    released = release.released_fraction(time)

    assert np.any(released < 0.5) and np.any(released > 0.9)
    # The crystals of the last microsecond are the difference.
    assert tablet.dissolved_fraction(time) == pytest.approx(released,
                                                            abs=1e-6)


@pytest.mark.parametrize('release', [
    WettingFront(1.0e3, DIAMETER, HEIGHT),
    FirstOrderRelease(1.0e3, PORE_VOLUME)])
def test_tablet_that_releases_at_once_dissolves_as_loose_crystals(release):
    # With a coefficient of 1e3 m**2/s the front crosses the tablet in
    # microseconds, and the first-order release is complete to 1e-9 in
    # less than 2 ms.
    crystals = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, SLOW_RATE)
    tablet = DissolvingTablet(crystals, release)
    time = np.array([[10.0, 40.0], [120.0, 500.0]])  # [s]

    dissolved = tablet.dissolved_fraction(time)

    assert dissolved.shape == (2, 2)
    # A delay of 2 ms changes the dissolved fraction by less than 1e-4.
    assert dissolved == pytest.approx(crystals.dissolved_fraction(time),
                                      abs=1e-4)
    assert dissolved[1, 1] == pytest.approx(1.0, rel=ALGEBRAIC_RTOL)


def test_tablet_dissolves_from_zero_to_one(front):
    crystals = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, SLOW_RATE)
    tablet = DissolvingTablet(crystals, front)
    end = front.wetting_time + crystals.dissolution_time  # [s]
    time = np.linspace(0.0, 1.2 * end, 61)  # [s]

    dissolved = tablet.dissolved_fraction(time)

    assert dissolved[0] == 0.0
    assert np.all(np.diff(dissolved[time <= end]) > 0)
    assert np.all(dissolved <= front.released_fraction(time)
                  + ALGEBRAIC_RTOL)
    assert np.all(dissolved <= crystals.dissolved_fraction(time)
                  + ALGEBRAIC_RTOL)
    assert dissolved[time >= end] == pytest.approx(1.0, rel=ALGEBRAIC_RTOL)
    assert dissolved[-1] <= 1.0 + ALGEBRAIC_RTOL


def test_very_fast_first_order_release_keeps_its_accuracy():
    # Pores of 1e-15 m**3 have a length of 10 um, which the front reaches
    # at (1e-5) ** 2 / 1.2e-7 s. At 3000 s the front is 1.9e3 pore lengths
    # deep, where a rule over the whole depth would miss the release near
    # the surface.
    pore_time = 8.333333e-4  # [s]
    crystals = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, SLOW_RATE)
    tablet = DissolvingTablet(crystals,
                              FirstOrderRelease(PENETRATION, 1.0e-15))
    time = np.array([10.0, 150.0, 3000.0])  # [s]

    # The front is at a depth of ``pore_length`` times an exponential
    # variable when a crystal leaves, so the release time is ``pore_time``
    # times its square, whose mean is two: the crystals start that much
    # later on average. The next term of the expansion is below 1e-9.
    delayed = crystals.dissolved_fraction(time - 2 * pore_time)

    assert np.max(np.abs(delayed - crystals.dissolved_fraction(time))
                  ) > 1e-5
    assert tablet.dissolved_fraction(time) == pytest.approx(delayed,
                                                            abs=1e-8)


def test_more_nodes_do_not_change_the_profile(front):
    crystals = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, FAST_RATE)
    time = np.array([12.0, 30.0, 52.0])  # [s]

    default = DissolvingTablet(crystals, front).dissolved_fraction(time)
    fine = DissolvingTablet(crystals, front, quadrature_nodes=4
                            * QUADRATURE_NODES).dissolved_fraction(time)
    coarse = DissolvingTablet(
        crystals, front, quadrature_nodes=4).dissolved_fraction(time)

    assert default == pytest.approx(fine, abs=PROFILE_ATOL)
    # Four nodes are too few for these kinks, so the argument is in use.
    assert np.max(np.abs(coarse - fine)) > 1e-5


def test_time_to_dissolve_of_a_tablet_limited_by_its_release(first_order):
    # Crystals that dissolve at once: the fraction 1 - exp(-1) has
    # dissolved when the front is one pore length deep, at
    # (2e-3) ** 2 / 1.2e-7 s, and 1 - exp(-2) at four times that.
    tablet = DissolvingTablet(CrystalDissolution([1.0e-6], [1.0], 1.0),
                              first_order)

    times = tablet.time_to_dissolve(
        np.array([1 - math.exp(-1.0), 1 - math.exp(-2.0)]))

    # The crystals add their microsecond.
    assert times == pytest.approx([33.33333, 133.3333], rel=1e-6)


def test_time_to_dissolve_of_a_tablet_limited_by_its_crystals():
    # A tablet that is wet in microseconds: crystals of 100 um at
    # 0.5 um/s are 75 um after 50 s, with 1 - 0.75 ** 3 dissolved.
    tablet = DissolvingTablet(
        CrystalDissolution([100.0e-6], [1.0], SLOW_RATE),
        WettingFront(1.0e3, DIAMETER, HEIGHT))

    time = tablet.time_to_dissolve(0.578125)

    assert np.ndim(time) == 0
    assert time == pytest.approx(50.0, rel=1e-6)


@pytest.mark.parametrize('release', [
    WettingFront(PENETRATION, DIAMETER, HEIGHT),
    FirstOrderRelease(PENETRATION, PORE_VOLUME)])
def test_time_to_dissolve_inverts_the_profile(release):
    tablet = DissolvingTablet(
        CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, SLOW_RATE), release)
    fraction = np.array([[0.05, 0.5], [0.8, 0.99]])  # [-]

    time = tablet.time_to_dissolve(fraction)

    assert time.shape == (2, 2)
    assert np.all(np.diff(time.ravel()) > 0)
    # The slope of the profile is at most 0.05 1/s here, so a relative
    # error of TIME_RTOL in a time of up to 3000 s moves the fraction by
    # less than 1e-6.
    assert TIME_RTOL < 1e-8
    assert tablet.dissolved_fraction(time) == pytest.approx(fraction,
                                                            abs=1e-6)


def test_time_to_dissolve_refuses_a_fraction_out_of_reach(first_order):
    tablet = DissolvingTablet(
        CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, SLOW_RATE),
        first_order)

    with pytest.raises(PharmaPyValueError, match='round-off'):
        tablet.time_to_dissolve(math.nextafter(1.0, 0.0))


@pytest.mark.parametrize('fraction', [0.0, 1.0, -0.2, math.nan,
                                      [0.5, 1.5]])
def test_time_to_dissolve_refuses(front, fraction):
    tablet = DissolvingTablet(
        CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, SLOW_RATE), front)

    with pytest.raises(PharmaPyValueError, match="'fraction'"):
        tablet.time_to_dissolve(fraction)


@pytest.mark.parametrize('time', [-1.0, math.nan, [0.0, math.inf]])
def test_tablet_refuses_a_time(front, time):
    tablet = DissolvingTablet(
        CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, SLOW_RATE), front)

    with pytest.raises(PharmaPyValueError, match="'time'"):
        tablet.dissolved_fraction(time)


def test_tablet_refuses_other_objects(front):
    crystals = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, SLOW_RATE)

    with pytest.raises(PharmaPyTypeError, match="'crystals'"):
        DissolvingTablet(front, front)
    with pytest.raises(PharmaPyTypeError, match="'release'"):
        DissolvingTablet(crystals, crystals)


@pytest.mark.parametrize('nodes', [1, 0, 2.5, True, 'many'])
def test_tablet_refuses_quadrature_nodes(front, nodes):
    crystals = CrystalDissolution(TWO_SIZES, TWO_FRACTIONS, SLOW_RATE)

    with pytest.raises(PharmaPyValueError, match="'quadrature_nodes'"):
        DissolvingTablet(crystals, front, quadrature_nodes=nodes)
