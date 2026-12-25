"""Filling efficacy law of ``PharmaPy.TabletPresses``.

``FillingEfficacy`` is checked against hand values of three published
regressions, against each of its terms, and against the tablet weight that
PharmaPy 2.0 reports. Speeds are in rev/min and lengths in mm where a name
says so; the law takes only their ratios.
"""

import math

import numpy as np
import pytest

from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.TabletPresses import DieTooling, FillingEfficacy

pytestmark = pytest.mark.unit

METRE_PER_MILLIMETRE = 1.0e-3  # [m/mm], exact
# Sums of four products of numbers of order one.
ALGEBRAIC_ATOL = 1e-12  # [-]
# Hand values are carried with five significant digits.
HAND_RTOL = 2e-4  # [-]

# Natoli NP-400 press with D-type tooling: Table E.8 of Shahab et al.
# (2026, Comput. Chem. Eng. 209:109593).
DIE_DIAMETER_MM = 8.0  # [mm]
CUP_DEPTH_MM = 0.3302  # [mm]
# On this press the feed frame turns 15 rev/min faster than the turret:
# section 3.1 of Shahab et al. (2025, Int. J. Pharm. 678:125663).
FEED_FRAME_LEAD = 15.0  # [rev/min]


def _speed_ratio(turret_speed):
    """Evaluate the speed ratio of the press at a turret speed.

    Parameters
    ----------
    turret_speed : float
        Turret speed [rev/min].

    Returns
    -------
    float
        Feed frame speed over turret speed [-].
    """
    return (turret_speed + FEED_FRAME_LEAD) / turret_speed


# Blends of microcrystalline cellulose and 10 % acetaminophen with
# colloidal silica, dosing positions of 7 to 11 mm and turret speeds of 25
# to 35 rev/min: Table 4.17 and section 4.2 of Bachawala (2024, PhD thesis,
# Purdue University). Table E.8 of Shahab et al. (2026) lists these
# coefficients.
SILICA_THESIS = dict(
    speed_coefficient=0.1289,  # [-]
    fill_coefficient=1.9683,  # [-]
    fill_squared_coefficient=-1.0759,  # [-]
    speed_ratio_range=(_speed_ratio(35.0), _speed_ratio(25.0)),  # [-]
    fill_ratio_range=(7.0 / DIE_DIAMETER_MM, 11.0 / DIE_DIAMETER_MM))  # [-]
# The same campaign as regressed in Table 6 of Bachawala et al. (2025,
# Pharmaceuticals 18:1514), with an intercept.
SILICA_PAPER = dict(
    SILICA_THESIS,
    intercept=0.0862,  # [-]
    speed_coefficient=-0.0472,  # [-]
    fill_coefficient=2.1036,  # [-]
    fill_squared_coefficient=-1.1375)  # [-]
# Blends with magnesium stearate, dosing positions of 9 to 13 mm and turret
# speeds of 11 to 22 rev/min: Table 5 and section 2.1 of Bachawala et al.
# (2025).
LUBRICANT_PAPER = dict(
    speed_coefficient=0.076,  # [-]
    fill_coefficient=1.281,  # [-]
    fill_squared_coefficient=-0.533,  # [-]
    speed_ratio_range=(_speed_ratio(22.0), _speed_ratio(11.0)),  # [-]
    fill_ratio_range=(9.0 / DIE_DIAMETER_MM, 13.0 / DIE_DIAMETER_MM))  # [-]
REGRESSIONS = {'silica_thesis': SILICA_THESIS, 'silica_paper': SILICA_PAPER,
               'lubricant_paper': LUBRICANT_PAPER}
# A regression with four coefficients that differ, on ranges wide enough
# for the finite differences below.
DISTINCT = dict(intercept=0.05, speed_coefficient=0.2, fill_coefficient=1.5,
                fill_squared_coefficient=-0.7, speed_ratio_range=(1.0, 3.0),
                fill_ratio_range=(0.5, 1.5))  # [-]

# Nominal settings and bulk densities of Table 1 of Shahab et al. (2026).
PAPER_DOSING_POSITION_MM = 8.0  # [mm]
PAPER_TURRET_SPEED = 20.0  # [rev/min]
PAPER_API_BULK_DENSITY = 280.0  # [kg/m**3]
PAPER_EXCIPIENT_BULK_DENSITY = 360.0  # [kg/m**3]
PAPER_API_MASS_FRACTION = 0.1  # [-], 1 kg/h of API in 10 kg/h of blend
PAPER_TABLET_MASS = 161.0e-6  # [kg], section 4.1 of Shahab et al. (2026)
# One unit of the last digit that the paper prints.
PAPER_TABLET_MASS_ATOL = 1.0e-6  # [kg]


@pytest.mark.parametrize('name, speed_ratio, fill_ratio, expected', [
    # 0.19335 + 1.9683 - 1.0759
    ('silica_thesis', 1.5, 1.0, 1.08575),
    # 0.20624 + 2.460375 - 1.0759 * 1.5625
    ('silica_thesis', 1.6, 1.25, 0.985521),
    # 0.0862 - 0.0708 + 2.1036 - 1.1375
    ('silica_paper', 1.5, 1.0, 0.9815),
    # 0.0862 - 0.06844 + 2.6295 - 1.1375 * 1.5625
    ('silica_paper', 1.45, 1.25, 0.869916),
    # 0.152 + 1.60125 - 0.533 * 1.5625
    ('lubricant_paper', 2.0, 1.25, 0.920438),
    # 0.133 + 1.9215 - 0.533 * 2.25
    ('lubricant_paper', 1.75, 1.5, 0.85525),
])
def test_efficacy_matches_hand_values_of_published_regressions(
        name, speed_ratio, fill_ratio, expected):
    law = FillingEfficacy(**REGRESSIONS[name])

    assert law.efficacy(speed_ratio, fill_ratio) == pytest.approx(
        expected, rel=HAND_RTOL)


def test_speed_term_is_linear_in_the_speed_ratio():
    law = FillingEfficacy(**DISTINCT)
    fill_ratio = 0.8  # [-]

    low, middle, high = law.efficacy(np.array([1.2, 1.7, 2.7]), fill_ratio)

    assert middle - low == pytest.approx(
        DISTINCT['speed_coefficient'] * 0.5, abs=ALGEBRAIC_ATOL)
    assert high - middle == pytest.approx(
        DISTINCT['speed_coefficient'] * 1.0, abs=ALGEBRAIC_ATOL)


def test_fill_terms_are_a_parabola_in_the_fill_ratio():
    law = FillingEfficacy(**DISTINCT)
    centre, step = 0.9, 0.3  # [-]

    below, at, above = law.efficacy(
        1.4, np.array([centre - step, centre, centre + step]))

    # Central differences are exact for a parabola.
    slope = (above - below) / (2 * step)  # [-]
    curvature = (above - 2 * at + below) / step ** 2  # [-]
    assert slope == pytest.approx(
        DISTINCT['fill_coefficient']
        + 2 * DISTINCT['fill_squared_coefficient'] * centre,
        abs=ALGEBRAIC_ATOL)
    assert curvature == pytest.approx(
        2 * DISTINCT['fill_squared_coefficient'], abs=ALGEBRAIC_ATOL)


def test_intercept_shifts_the_efficacy_and_defaults_to_zero():
    without = {key: value for key, value in DISTINCT.items()
               if key != 'intercept'}
    shifted = FillingEfficacy(**DISTINCT)
    plain = FillingEfficacy(**without)

    assert plain.intercept == 0.0
    assert (shifted.efficacy(2.2, 0.7) - plain.efficacy(2.2, 0.7)
            == pytest.approx(DISTINCT['intercept'], abs=ALGEBRAIC_ATOL))
    # 0.2 * 2.2 + 1.5 * 0.7 - 0.7 * 0.49
    assert plain.efficacy(2.2, 0.7) == pytest.approx(1.147, rel=HAND_RTOL)


def test_efficacy_broadcasts_its_two_inputs():
    law = FillingEfficacy(**DISTINCT)
    speed_ratios = np.array([1.2, 1.7, 2.7])  # [-]
    fill_ratios = np.array([[0.6], [1.3]])  # [-]

    table = law.efficacy(speed_ratios, fill_ratios)

    assert table.shape == (2, 3)
    for row, fill_ratio in enumerate(fill_ratios[:, 0]):
        for column, speed_ratio in enumerate(speed_ratios):
            assert table[row, column] == pytest.approx(
                law.efficacy(speed_ratio, fill_ratio), abs=ALGEBRAIC_ATOL)
    assert np.ndim(law.efficacy(1.2, 0.6)) == 0


def test_paper_tablet_weight_follows_with_the_positive_speed_term():
    """Reproduce the 161 mg of PharmaPy 2.0 and not with the printed sign.

    The paper runs its press at a speed ratio of 1.75, above the 1.6 of
    the tablets behind the regression, so the range is widened here to
    evaluate the paper's own point.
    """
    tooling = DieTooling(DIE_DIAMETER_MM * METRE_PER_MILLIMETRE,
                         CUP_DEPTH_MM * METRE_PER_MILLIMETRE)
    speed_ratio = _speed_ratio(PAPER_TURRET_SPEED)  # [-]
    fill_ratio = PAPER_DOSING_POSITION_MM / DIE_DIAMETER_MM  # [-]
    widened = dict(SILICA_THESIS, speed_ratio_range=(
        SILICA_THESIS['speed_ratio_range'][0], speed_ratio))
    # Mass-weighted mean of the bulk densities of the two powders.
    bulk_density = (
        PAPER_API_MASS_FRACTION * PAPER_API_BULK_DENSITY
        + (1 - PAPER_API_MASS_FRACTION)
        * PAPER_EXCIPIENT_BULK_DENSITY)  # [kg/m**3]
    filled = bulk_density * tooling.fill_volume(
        PAPER_DOSING_POSITION_MM * METRE_PER_MILLIMETRE)  # [kg]

    as_coded = FillingEfficacy(**widened)
    as_printed = FillingEfficacy(**dict(
        widened, speed_coefficient=-widened['speed_coefficient']))

    assert speed_ratio == pytest.approx(1.75)
    assert filled * as_coded.efficacy(speed_ratio, fill_ratio) == (
        pytest.approx(PAPER_TABLET_MASS, abs=PAPER_TABLET_MASS_ATOL))
    # 144.4755 mg * (-0.225575 + 1.9683 - 1.0759)
    assert filled * as_printed.efficacy(speed_ratio, fill_ratio) == (
        pytest.approx(96.34e-6, rel=HAND_RTOL))


@pytest.mark.parametrize('name', sorted(REGRESSIONS))
def test_ends_of_the_ranges_are_admitted(name):
    regression = REGRESSIONS[name]
    law = FillingEfficacy(**regression)

    corners = law.efficacy(np.array(regression['speed_ratio_range']),
                           np.array(regression['fill_ratio_range'])[:, None])

    assert corners.shape == (2, 2)
    assert np.all(corners > 0)


def test_settings_converted_from_other_units_reach_the_ends():
    """Admit ends that a unit conversion moves outside by a rounding."""
    silica = FillingEfficacy(**SILICA_THESIS)
    lowest_fill = SILICA_THESIS['fill_ratio_range'][0]  # [-]
    # Dosing position and die diameter in cm in place of mm.
    fill_ratio = (7.0 / 10.0) / (DIE_DIAMETER_MM / 10.0)  # [-]
    lubricant = FillingEfficacy(**LUBRICANT_PAPER)
    highest_speed = LUBRICANT_PAPER['speed_ratio_range'][1]  # [-]
    radian_per_revolution = 2 * math.pi  # [rad/rev]
    second_per_minute = 60.0  # [s/min]
    # The two speeds in rad/s in place of rev/min.
    feed_frame_speed = ((11.0 + FEED_FRAME_LEAD) * radian_per_revolution
                        / second_per_minute)  # [rad/s]
    turret_speed = (11.0 * radian_per_revolution
                    / second_per_minute)  # [rad/s]
    speed_ratio = feed_frame_speed / turret_speed  # [-]

    assert fill_ratio < lowest_fill
    assert speed_ratio > highest_speed
    assert silica.efficacy(1.5, fill_ratio) == pytest.approx(
        silica.efficacy(1.5, lowest_fill), abs=ALGEBRAIC_ATOL)
    assert lubricant.efficacy(speed_ratio, 1.25) == pytest.approx(
        lubricant.efficacy(highest_speed, 1.25), abs=ALGEBRAIC_ATOL)


@pytest.mark.parametrize('speed_ratio, fill_ratio, name, value', [
    (1.6 * (1 + 1e-9), 1.0, 'speed_ratio', '1.6'),
    (_speed_ratio(35.0) * (1 - 1e-9), 1.0, 'speed_ratio', '1.42857'),
    (1.75, 1.0, 'speed_ratio', '1.75'),
    (1.5, 1.375 * (1 + 1e-9), 'fill_ratio', '1.375'),
    (1.5, 0.875 * (1 - 1e-9), 'fill_ratio', '0.875'),
    (1.5, 0.78125, 'fill_ratio', '0.78125'),
    (np.array([1.5, 1.55, 1.7]), 1.0, 'speed_ratio', '1.7'),
    (1.5, np.array([[1.0, 0.8], [1.2, 1.3]]), 'fill_ratio', '0.8'),
])
def test_settings_outside_the_regressed_ranges_are_refused(
        speed_ratio, fill_ratio, name, value):
    law = FillingEfficacy(**SILICA_THESIS)

    with pytest.raises(PharmaPyValueError,
                       match=f"'{name}' is {value} .*outside the range"):
        law.efficacy(speed_ratio, fill_ratio)


@pytest.mark.parametrize('speed_ratio, fill_ratio, name', [
    (-1.5, 1.0, 'speed_ratio'),
    (float('nan'), 1.0, 'speed_ratio'),
    (float('inf'), 1.0, 'speed_ratio'),
    ('fast', 1.0, 'speed_ratio'),
    (1.5, -1.0, 'fill_ratio'),
    (1.5, float('nan'), 'fill_ratio'),
    (1.5, np.array([1.0, np.inf]), 'fill_ratio'),
])
def test_invalid_settings_are_refused(speed_ratio, fill_ratio, name):
    law = FillingEfficacy(**SILICA_THESIS)

    with pytest.raises(PharmaPyValueError,
                       match=f"'{name}' must be finite and not negative"):
        law.efficacy(speed_ratio, fill_ratio)


def test_inputs_that_do_not_broadcast_are_refused():
    law = FillingEfficacy(**SILICA_THESIS)

    with pytest.raises(PharmaPyValueError,
                       match=r'got the shapes \(2,\) and \(3,\)'):
        law.efficacy(np.array([1.5, 1.55]), np.array([1.0, 1.1, 1.2]))


@pytest.mark.parametrize('speed_ratio, fill_ratio, efficacy', [
    # 0.3 - 0.5 * 2.5 + 0.5
    (2.5, 0.5, '-0.45'),
    # 0.3 - 0.5 * 2.0 + 0.7
    (2.0, 0.7, '0'),
    (np.array([1.0, 2.5]), np.array([[1.4], [0.5]]), '-0.45'),
])
def test_efficacy_that_is_not_positive_is_refused(speed_ratio, fill_ratio,
                                                  efficacy):
    law = FillingEfficacy(intercept=0.3, speed_coefficient=-0.5,
                          fill_coefficient=1.0, fill_squared_coefficient=0.0,
                          speed_ratio_range=(1.0, 3.0),
                          fill_ratio_range=(0.5, 1.5))

    with pytest.raises(
            PharmaPyValueError,
            match=f'filling efficacy is {efficacy} at a speed ratio of'):
        law.efficacy(speed_ratio, fill_ratio)


def test_smallest_positive_efficacy_is_accepted():
    law = FillingEfficacy(intercept=0.3, speed_coefficient=-0.5,
                          fill_coefficient=1.0, fill_squared_coefficient=0.0,
                          speed_ratio_range=(1.0, 3.0),
                          fill_ratio_range=(0.5, 1.5))

    # 0.3 - 0.5 * 2.0 + 0.75
    assert law.efficacy(2.0, 0.75) == pytest.approx(0.05, rel=HAND_RTOL)


@pytest.mark.parametrize('name, value, message', [
    ('speed_coefficient', float('nan'), 'must be finite'),
    ('fill_coefficient', float('inf'), 'must be finite'),
    ('fill_squared_coefficient', 'steep', 'must hold numbers'),
    ('intercept', float('-inf'), 'must be finite'),
    ('fill_coefficient', [1.0, 2.0], r'must have the shape \(\)'),
    ('speed_ratio_range', (1.6, 1.4), 'must hold a positive smallest'),
    ('speed_ratio_range', (0.0, 1.4), 'must hold a positive smallest'),
    ('speed_ratio_range', (-1.0, 1.4), 'must hold a positive smallest'),
    ('speed_ratio_range', (1.4,), r'must have the shape \(2,\)'),
    ('speed_ratio_range', (1.4, float('inf')), 'must be finite'),
    ('fill_ratio_range', (1.4, 0.9), 'must hold a positive smallest'),
    ('fill_ratio_range', (0.0, 0.9), 'must hold a positive smallest'),
    ('fill_ratio_range', (0.9, 1.0, 1.1), r'must have the shape \(2,\)'),
    ('fill_ratio_range', (float('nan'), 1.0), 'must be finite'),
])
def test_invalid_regressions_are_refused(name, value, message):
    arguments = dict(SILICA_THESIS, **{name: value})

    with pytest.raises(PharmaPyValueError, match=f"'{name}' {message}"):
        FillingEfficacy(**arguments)


def test_setting_that_was_not_varied_is_a_range_of_zero_width():
    """Accept a regression from tablets pressed at one speed ratio."""
    fixed = _speed_ratio(30.0)  # [-]
    law = FillingEfficacy(**dict(SILICA_THESIS,
                                 speed_ratio_range=(fixed, fixed)))

    assert law.speed_ratio_range == (fixed, fixed)
    # 0.19335 + 1.9683 - 1.0759
    assert law.efficacy(fixed, 1.0) == pytest.approx(1.08575, rel=HAND_RTOL)
    with pytest.raises(PharmaPyValueError, match="'speed_ratio' is 1.6 "):
        law.efficacy(1.6, 1.0)


def test_ranges_are_stored_as_pairs_of_floats():
    law = FillingEfficacy(**dict(SILICA_THESIS,
                                 fill_ratio_range=np.array([1, 2])))

    assert law.fill_ratio_range == (1.0, 2.0)
    # Plain floats, so that the ranges print and compare as numbers.
    assert all(type(end) is float for end in law.fill_ratio_range)
    assert law.speed_ratio_range == pytest.approx((50.0 / 35.0, 1.6))
