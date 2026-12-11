"""Feed factor law of ``PharmaPy.Feeders.FeedFactor``.

The weight form is checked at hopper masses where the exponential is a
power of one half, so the expected feed factors are fractions of the span
worked out by hand. The vertical-stress form is checked against Eqs. 2 to 4
of Tian et al. (2019) written with the stress, and against the screw speeds
of Fig. 4 of Shahab et al. (2026). Feed factors are in kg/rev, hopper masses
in kg, densities in kg/m**3, stresses in Pa and screw speeds in rev/s.
"""

import numpy as np
import pytest

from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.Feeders import FeedFactor

pytestmark = pytest.mark.unit

STANDARD_GRAVITY = 9.80665  # [m/s**2], a defined value
SECONDS_PER_HOUR = 3600.0  # [s/h], exact
SECONDS_PER_MINUTE = 60.0  # [s/min], exact
# A few double roundings in the products and the exponential.
ALGEBRAIC_RTOL = 1e-12  # [-]

# Weight form: an unequal minimum and span, so swapping the two is caught.
SATURATED = 6.0e-4  # [kg/rev]
MINIMUM = 4.4e-4  # [kg/rev]
DECAY = 0.8  # [1/kg]

# Vertical-stress form: Table A.5 of Shahab et al. (2026), in SI, with the
# two densities in the order of the authors' implementation, which is the
# one that reproduces that paper's Fig. 4.
SCREW_PITCH_VOLUME = 1.5e-6  # [m**3/rev]
DENSITY_UNSTRESSED = 330.0  # [kg/m**3]
DENSITY_SATURATED = 400.0  # [kg/m**3]
DENSITY_CONSTANT = 200.0  # [Pa]
HOPPER_AREA = 0.07  # [m**2]


def _paper_feed_factor(**changes):
    """Build the vertical-stress law of the paper's excipient feeder.

    Parameters
    ----------
    **changes
        Replacements for the keyword arguments of
        ``FeedFactor.from_vertical_stress``, in their units.

    Returns
    -------
    FeedFactor
        Law built from the module constants and the replacements.
    """
    arguments = dict(screw_pitch_volume=SCREW_PITCH_VOLUME,
                     density_unstressed=DENSITY_UNSTRESSED,
                     density_saturated=DENSITY_SATURATED,
                     density_constant=DENSITY_CONSTANT,
                     hopper_area=HOPPER_AREA)
    arguments.update(changes)

    return FeedFactor.from_vertical_stress(**arguments)


def test_empty_hopper_gives_minimum_and_full_hopper_saturates():
    feed_factor = FeedFactor(SATURATED, MINIMUM, DECAY)
    # exp(-60) is far below double precision relative to the span.
    full_mass = 60.0 / DECAY  # [kg]

    assert feed_factor(0.0) == pytest.approx(MINIMUM, rel=ALGEBRAIC_RTOL)
    assert feed_factor(full_mass) == pytest.approx(SATURATED,
                                                   rel=ALGEBRAIC_RTOL)


def test_span_halves_every_ln2_over_decay():
    feed_factor = FeedFactor(SATURATED, MINIMUM, DECAY)
    halving_mass = np.log(2.0) / DECAY  # [kg], exponential equals 1/2
    span = SATURATED - MINIMUM  # [kg/rev]

    assert feed_factor(halving_mass) == pytest.approx(
        SATURATED - span / 2, rel=ALGEBRAIC_RTOL)
    assert feed_factor(2 * halving_mass) == pytest.approx(
        SATURATED - span / 4, rel=ALGEBRAIC_RTOL)
    assert feed_factor(3 * halving_mass) == pytest.approx(
        SATURATED - span / 8, rel=ALGEBRAIC_RTOL)


def test_array_of_masses_keeps_its_shape_and_order():
    feed_factor = FeedFactor(SATURATED, MINIMUM, DECAY)
    halving_mass = np.log(2.0) / DECAY  # [kg]
    masses = halving_mass * np.array([[0.0, 1.0, 2.0],
                                      [3.0, 2.0, 0.0]])  # [kg], shape (2, 3)
    span = SATURATED - MINIMUM  # [kg/rev]
    expected = SATURATED - span * np.array([[1, 1 / 2, 1 / 4],
                                            [1 / 8, 1 / 4, 1]])  # [kg/rev]

    result = feed_factor(masses)

    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, expected, rtol=ALGEBRAIC_RTOL)


@pytest.mark.parametrize('mass', [0.0, 0.3, 2.5, 5.0, 40.0])  # [kg]
def test_vertical_stress_form_follows_tian_equations(mass):
    feed_factor = _paper_feed_factor()

    stress = mass * STANDARD_GRAVITY / HOPPER_AREA  # [Pa], Tian Eq. 4
    density = DENSITY_SATURATED + np.exp(-stress / DENSITY_CONSTANT) * (
        DENSITY_UNSTRESSED - DENSITY_SATURATED)  # [kg/m**3], Tian Eq. 3
    expected = density * SCREW_PITCH_VOLUME  # [kg/rev], Tian Eq. 2

    assert feed_factor(mass) == pytest.approx(expected, rel=ALGEBRAIC_RTOL)


def test_vertical_stress_form_parameters():
    feed_factor = _paper_feed_factor()

    assert feed_factor.saturated == pytest.approx(6.0e-4, rel=ALGEBRAIC_RTOL)
    assert feed_factor.minimum == pytest.approx(4.95e-4, rel=ALGEBRAIC_RTOL)
    # 9.80665 / (0.07 * 200) = 0.70047... 1/kg
    assert feed_factor.decay == pytest.approx(0.7004750, rel=1e-7)


@pytest.mark.parametrize('setpoint_per_hour, mass, screw_speed_rpm', [
    (9.0, 5.0, 251.0),  # excipient, full hopper
    (9.0, 2.5, 258.0),  # excipient, at the refill threshold
    (1.0, 5.0, 28.0),  # API
])
def test_paper_figure_screw_speeds(setpoint_per_hour, mass, screw_speed_rpm):
    """Screw speeds that hold the paper's flows are those of its Fig. 4.

    The speeds are read from the figure, to about one rev/min.
    """
    feed_factor = _paper_feed_factor()
    mass_flow = setpoint_per_hour / SECONDS_PER_HOUR  # [kg/s]

    screw_speed = mass_flow / feed_factor(mass)  # [rev/s]

    assert screw_speed * SECONDS_PER_MINUTE == pytest.approx(
        screw_speed_rpm, abs=1.0)


def test_wider_hopper_needs_proportionally_more_mass():
    """The same mass over twice the area exerts half the stress."""
    narrow = _paper_feed_factor()
    wide = _paper_feed_factor(hopper_area=2 * HOPPER_AREA)
    mass = 1.7  # [kg]

    assert wide(2 * mass) == pytest.approx(narrow(mass), rel=ALGEBRAIC_RTOL)
    assert wide(mass) < narrow(mass)


@pytest.mark.parametrize('arguments, name', [
    ((0.0, MINIMUM, DECAY), 'saturated'),
    ((-SATURATED, MINIMUM, DECAY), 'saturated'),
    ((np.inf, MINIMUM, DECAY), 'saturated'),
    ((SATURATED, 0.0, DECAY), 'minimum'),
    ((SATURATED, np.nan, DECAY), 'minimum'),
    ((SATURATED, MINIMUM, -DECAY), 'decay'),
    ((SATURATED, MINIMUM, 'fast'), 'decay'),
])
def test_weight_form_rejects_invalid_parameters(arguments, name):
    with pytest.raises(PharmaPyValueError, match=f"'{name}' must be"):
        FeedFactor(*arguments)


def test_weight_form_rejects_minimum_above_saturated():
    with pytest.raises(PharmaPyValueError, match="exceeds 'saturated'"):
        FeedFactor(saturated=MINIMUM, minimum=SATURATED, decay=DECAY)


def test_zero_decay_gives_constant_minimum():
    feed_factor = FeedFactor(SATURATED, MINIMUM, decay=0.0)

    np.testing.assert_allclose(feed_factor(np.array([0.0, 3.0, 50.0])),
                               MINIMUM, rtol=ALGEBRAIC_RTOL)


@pytest.mark.parametrize('name', [
    'screw_pitch_volume', 'density_unstressed', 'density_saturated',
    'density_constant', 'hopper_area'])
@pytest.mark.parametrize('value', [0.0, -1.0, np.nan])
def test_vertical_stress_form_rejects_invalid_parameters(name, value):
    with pytest.raises(PharmaPyValueError, match=f"'{name}' must be"):
        _paper_feed_factor(**{name: value})


def test_vertical_stress_form_rejects_densities_as_printed_in_the_paper():
    """Table A.5 lists the unstressed density above the saturated one."""
    with pytest.raises(PharmaPyValueError,
                       match="exceeds 'density_saturated'"):
        _paper_feed_factor(density_unstressed=400.0, density_saturated=330.0)
