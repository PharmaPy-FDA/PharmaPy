"""Compaction law of ``PharmaPy.RollerCompactors.JohansonCompaction``.

The pieces of the rolling theory are checked against closed forms and
balances: the entry angle at friction angles with a hand solution, the nip
angle against the stress gradients of the two regions, the force factor
against its integral at a compressibility of one, and the peak pressure
against the roll force it must carry. The whole law is then compared with
the 18 measured ribbons of Huang et al. (2024, Comput. Chem. Eng.
183:108586), with both parameter sets of that paper. Lengths are in m,
pressures in Pa, roll speeds in rev/s, densities in kg/m**3 and angles in
rad unless a name says otherwise.
"""

from collections import namedtuple

import numpy as np
import pytest

from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.RollerCompactors import JohansonCompaction

pytestmark = pytest.mark.unit

PASCAL_PER_BAR = 1.0e5  # [Pa/bar], exact
PASCAL_PER_MEGAPASCAL = 1.0e6  # [Pa/MPa], exact
SECONDS_PER_MINUTE = 60.0  # [s/min], exact
SECONDS_PER_HOUR = 3600.0  # [s/h], exact
# A few double roundings in products and powers.
ALGEBRAIC_RTOL = 1e-12  # [-]
# SciPy's quad integrates to a relative error of 1.5e-8 by default.
QUADRATURE_RTOL = 1e-7  # [-]
# Central differences with a step of 1e-5 rad and trapezoids on 20001 points
# resolve the smooth nip stress profile to about 1e-8.
NUMERICAL_RTOL = 1e-6  # [-]

# Alexanderwerk WP120 with knurled rolls and a blend of 10 % acetaminophen
# in microcrystalline cellulose: Table 2 of Huang et al. (2024).
ROLL_DIAMETER = 0.120  # [m]
ROLL_WIDTH = 0.040  # [m]
ROLL_FORCE_COEFFICIENT = 0.369e3 / PASCAL_PER_BAR  # [N/Pa], 0.369 kN/bar
EFFECTIVE_FRICTION_ANGLE = np.radians(44.5)  # [rad]
WALL_FRICTION_ANGLE = np.radians(35.1)  # [rad]
TRUE_DENSITY = 1558.3  # [kg/m**3]

# Table 4 of Huang et al. (2024): K [-], gamma_0 [-], beta [-] and the gap
# compensation [m] of the model without ('traditional') and with
# ('compensated') the correction for knurled rolls.
TRADITIONAL = dict(compressibility=4.189,
                   preconsolidation_solid_fraction=0.307,
                   relaxation_factor=1.244, gap_compensation=0.0)
COMPENSATED = dict(compressibility=4.828,
                   preconsolidation_solid_fraction=0.291,
                   relaxation_factor=1.051, gap_compensation=0.318e-3)

# Table 3 of Huang et al. (2024): roll gap [mm], roll speed [rpm], roll
# pressure [bar], measured ribbon solid fraction [-], measured mass
# throughput [kg/h] and the role of the run in the regression.
Ribbon = namedtuple('Ribbon', 'name gap_mm speed_rpm pressure_bar '
                    'solid_fraction throughput_kg_h role')
EXPERIMENTS = (
    Ribbon('C1', 1.20, 4.0, 44.9, 0.761, 6.35, 'test'),
    Ribbon('C2', 1.20, 4.0, 73.9, 0.816, 7.45, 'training'),
    Ribbon('C3', 1.36, 4.0, 30.5, 0.660, 6.53, 'test'),
    Ribbon('C4', 1.40, 4.0, 36.9, 0.696, 7.39, 'training'),
    Ribbon('C5', 1.40, 4.0, 58.9, 0.743, 7.57, 'training'),
    Ribbon('C6', 1.40, 4.0, 74.1, 0.812, 7.97, 'test'),
    Ribbon('C7', 1.60, 4.0, 30.6, 0.681, 7.67, 'training'),
    Ribbon('C8', 1.60, 4.0, 37.0, 0.684, 7.81, 'training'),
    Ribbon('C9', 1.80, 4.0, 30.6, 0.640, 7.67, 'training'),
    Ribbon('C10', 1.80, 6.0, 28.6, 0.601, 12.60, 'training'),
    Ribbon('C11', 1.80, 8.0, 28.7, 0.632, 15.41, 'training'),
    Ribbon('C12', 1.80, 4.0, 44.8, 0.745, 8.55, 'training'),
    Ribbon('C13', 1.80, 6.0, 44.6, 0.664, 11.25, 'test'),
    Ribbon('C14', 1.80, 8.0, 44.9, 0.717, 16.66, 'training'),
    Ribbon('C15', 2.00, 4.0, 30.6, 0.648, 9.17, 'training'),
    Ribbon('C16', 2.00, 4.0, 44.6, 0.699, 10.06, 'training'),
    Ribbon('C17', 2.20, 4.0, 30.6, 0.648, 9.80, 'training'),
    Ribbon('C18', 2.40, 4.0, 28.6, 0.617, 10.01, 'training'),
)
# Root mean squared percentage errors [%] that Table 4 of Huang et al.
# (2024) reports for the compensated model, by role and output.
PUBLISHED_ERRORS = {('training', 'solid_fraction'): 2.77,
                    ('test', 'solid_fraction'): 3.51,
                    ('training', 'throughput'): 3.87,
                    ('test', 'throughput'): 9.17}
# [%], the published parameters carry three or four significant figures,
# which moves the errors by a few hundredths of a percentage point.
PUBLISHED_ERROR_ATOL = 0.1

# A hand case with round numbers and unequal dimensions.
HAND_DIAMETER = 0.100  # [m]
HAND_WIDTH = 0.050  # [m]
HAND_GAP = 2.0e-3  # [m]
HAND_COMPRESSIBILITY = 4.0  # [-]
HAND_PRECONSOLIDATION = 0.30  # [-]
HAND_RELAXATION = 1.25  # [-]


def _law(**changes):
    """Build a compaction law of the WP120 compactor.

    Parameters
    ----------
    **changes
        Constructor arguments that replace those of the WP120 with the
        compensated parameter set, in the units of ``JohansonCompaction``.

    Returns
    -------
    JohansonCompaction
        The law.
    """
    arguments = dict(roll_diameter=ROLL_DIAMETER, roll_width=ROLL_WIDTH,
                     roll_force_coefficient=ROLL_FORCE_COEFFICIENT,
                     effective_friction_angle=EFFECTIVE_FRICTION_ANGLE,
                     wall_friction_angle=WALL_FRICTION_ANGLE, **COMPENSATED)
    arguments.update(changes)

    return JohansonCompaction(**arguments)


def _hand_law(**changes):
    """Build the hand case: round numbers and a compressibility of four.

    Parameters
    ----------
    **changes
        Constructor arguments that replace those of the hand case.

    Returns
    -------
    JohansonCompaction
        The law.
    """
    arguments = dict(roll_diameter=HAND_DIAMETER, roll_width=HAND_WIDTH,
                     compressibility=HAND_COMPRESSIBILITY,
                     preconsolidation_solid_fraction=HAND_PRECONSOLIDATION,
                     relaxation_factor=HAND_RELAXATION, gap_compensation=0.0)
    arguments.update(changes)

    return _law(**arguments)


def _nip_stress(angle, gap_ratio, compressibility):
    """Stress in the nip region over its value at the gap.

    The powder moves with the rolls, so the mass between two roll positions
    is conserved: the density times ``(1 + s - cos(theta)) * cos(theta)``
    is constant, and the stress is the density to the power ``K``.

    Parameters
    ----------
    angle : float or numpy.ndarray
        Angular position measured from the gap [rad].
    gap_ratio : float
        Roll gap over roll diameter [-].
    compressibility : float
        Exponent of the stress-density power law [-].

    Returns
    -------
    float or numpy.ndarray
        Stress ratio [-], one at the gap.
    """
    cosine = np.cos(angle)  # [-]

    return (gap_ratio / ((1 + gap_ratio - cosine) * cosine)) ** compressibility


def _slip_gradient(angle, gap_ratio, effective_angle, wall_angle):
    """Relative stress gradient of the slip region (Johanson 1965).

    Parameters
    ----------
    angle : float or numpy.ndarray
        Angular position measured from the gap [rad].
    gap_ratio : float
        Roll gap over roll diameter [-].
    effective_angle : float
        Effective angle of internal friction [rad].
    wall_angle : float
        Wall friction angle [rad].

    Returns
    -------
    float or numpy.ndarray
        Stress gradient along the roll axis of symmetry over the stress,
        times the roll radius [-], positive towards the gap.
    """
    nu = 0.5 * (np.pi - np.arcsin(np.sin(wall_angle)
                                  / np.sin(effective_angle))
                - wall_angle)  # [rad]
    mu = np.pi / 4 - effective_angle / 2  # [rad]
    half_sum = 0.5 * (angle + nu + np.pi / 2)  # [rad]

    return (4 * (np.pi / 2 - angle - nu) * np.tan(effective_angle)
            / ((1 + gap_ratio - np.cos(angle))
               * (1 / np.tan(half_sum - mu) - 1 / np.tan(half_sum + mu))))


def _nip_gradient(angle, gap_ratio, compressibility):
    """Relative stress gradient of the nip region by central differences.

    Parameters
    ----------
    angle : float or numpy.ndarray
        Angular position measured from the gap [rad].
    gap_ratio : float
        Roll gap over roll diameter [-].
    compressibility : float
        Exponent of the stress-density power law [-].

    Returns
    -------
    float or numpy.ndarray
        Stress gradient along the roll axis of symmetry over the stress,
        times the roll radius [-], positive towards the gap. The position
        along the axis is ``radius * sin(theta)``, hence the cosine.
    """
    step = 1e-5  # [rad]
    log_slope = ((np.log(_nip_stress(angle + step, gap_ratio,
                                     compressibility))
                  - np.log(_nip_stress(angle - step, gap_ratio,
                                       compressibility)))
                 / (2 * step))  # [1/rad]

    return -log_slope / np.cos(angle)


def _trapezoid(values, positions):
    """Integrate samples with the trapezoid rule.

    Parameters
    ----------
    values : numpy.ndarray
        Integrand samples, shape (num_points,).
    positions : numpy.ndarray
        Sample positions, shape (num_points,).

    Returns
    -------
    float
        The integral, in the unit of ``values`` times that of
        ``positions``.
    """
    return float(np.sum(0.5 * (values[1:] + values[:-1])
                        * np.diff(positions)))


def _percentage_errors(law, role):
    """Root mean squared percentage errors of a law on the measured ribbons.

    Parameters
    ----------
    law : JohansonCompaction
        The compaction law.
    role : str
        ``'training'`` or ``'test'``: the runs of Table 3 to compare with.

    Returns
    -------
    dict
        Errors [%] of the ribbon solid fraction and of the mass throughput,
        keyed ``'solid_fraction'`` and ``'throughput'``.
    """
    solid_fraction, throughput = [], []
    for run in EXPERIMENTS:
        if run.role != role:
            continue

        pressure = run.pressure_bar * PASCAL_PER_BAR  # [Pa]
        gap = run.gap_mm * 1e-3  # [m]
        speed = run.speed_rpm / SECONDS_PER_MINUTE  # [rev/s]
        flow = law.mass_throughput(pressure, gap, speed,
                                   TRUE_DENSITY) * SECONDS_PER_HOUR  # [kg/h]

        solid_fraction.append(law.ribbon_solid_fraction(pressure, gap)
                              / run.solid_fraction - 1)
        throughput.append(flow / run.throughput_kg_h - 1)

    return {'solid_fraction': 100 * np.sqrt(np.mean(np.square(
                solid_fraction))),
            'throughput': 100 * np.sqrt(np.mean(np.square(throughput)))}


def test_entry_angle_has_a_hand_solution_at_two_friction_pairs():
    # Equal angles: asin(1) = 90 deg, so nu = 45 deg - delta / 2 and the
    # entry angle is 45 deg + delta / 2 = 65 deg at delta = 40 deg.
    equal = _law(effective_friction_angle=np.radians(40.0),
                 wall_friction_angle=np.radians(40.0))
    assert equal.entry_angle == pytest.approx(np.radians(65.0),
                                              rel=ALGEBRAIC_RTOL)

    # delta = 45 deg and phi = 30 deg: sin(30) / sin(45) = sin(45), so
    # nu = (180 - 45 - 30) / 2 = 52.5 deg and the entry angle is 37.5 deg.
    unequal = _law(effective_friction_angle=np.radians(45.0),
                   wall_friction_angle=np.radians(30.0))
    assert unequal.entry_angle == pytest.approx(np.radians(37.5),
                                                rel=ALGEBRAIC_RTOL)


@pytest.mark.parametrize('parameters', [TRADITIONAL, COMPENSATED],
                         ids=['traditional', 'compensated'])
@pytest.mark.parametrize('gap_mm', [1.2, 2.4])
def test_nip_angle_is_where_the_two_stress_gradients_agree(parameters,
                                                           gap_mm):
    law = _law(**parameters)
    gap = gap_mm * 1e-3  # [m]
    gap_ratio = gap / ROLL_DIAMETER  # [-]
    compressibility = parameters['compressibility']  # [-]

    nip = law.nip_angle(gap)  # [rad]

    assert 0 < nip < law.entry_angle
    assert _nip_gradient(nip, gap_ratio, compressibility) == pytest.approx(
        _slip_gradient(nip, gap_ratio, EFFECTIVE_FRICTION_ANGLE,
                       WALL_FRICTION_ANGLE), rel=NUMERICAL_RTOL)

    # The gradients cross once: the powder sticks below the nip angle, where
    # the nip gradient is the smaller one, and slips above it.
    angles = np.linspace(1e-3, law.entry_angle - 1e-3, 2001)  # [rad]
    sticks = (_nip_gradient(angles, gap_ratio, compressibility)
              < _slip_gradient(angles, gap_ratio, EFFECTIVE_FRICTION_ANGLE,
                               WALL_FRICTION_ANGLE))
    assert np.array_equal(sticks, angles < nip)


def test_nip_angle_is_the_first_crossing_when_the_gradients_cross_twice():
    # A powder as rough on the roll as inside, at 44.5 deg, enters at
    # 45 + 22.25 = 67.25 deg. Beyond about 60 deg the stress would fall
    # towards the gap without slip, which gives a second crossing.
    law = _law(wall_friction_angle=EFFECTIVE_FRICTION_ANGLE)
    gap = 1.4e-3  # [m]
    gap_ratio = gap / ROLL_DIAMETER  # [-]
    compressibility = COMPENSATED['compressibility']  # [-]

    nip = law.nip_angle(gap)  # [rad]

    assert law.entry_angle == pytest.approx(np.radians(67.25),
                                            rel=ALGEBRAIC_RTOL)
    assert _nip_gradient(nip, gap_ratio, compressibility) == pytest.approx(
        _slip_gradient(nip, gap_ratio, EFFECTIVE_FRICTION_ANGLE,
                       EFFECTIVE_FRICTION_ANGLE), rel=NUMERICAL_RTOL)

    angles = np.linspace(1e-3, law.entry_angle - 1e-3, 2001)  # [rad]
    sticks = (_nip_gradient(angles, gap_ratio, compressibility)
              < _slip_gradient(angles, gap_ratio, EFFECTIVE_FRICTION_ANGLE,
                               EFFECTIVE_FRICTION_ANGLE))
    crossings = angles[1:][sticks[1:] != sticks[:-1]]  # [rad]
    assert crossings.size == 2
    assert np.all(sticks[angles < nip])
    assert crossings[0] - np.diff(angles)[0] <= nip <= crossings[0]


def test_force_factor_has_a_closed_form_at_unit_compressibility():
    # With K = 1 the integrand is s / (1 + s - cos(theta)), whose integral
    # is 2 * s / sqrt(s * (2 + s)) * atan(sqrt((2 + s) / s) * tan(a / 2)).
    law = _hand_law(compressibility=1.0)
    gap_ratio = HAND_GAP / HAND_DIAMETER  # [-]
    nip = law.nip_angle(HAND_GAP)  # [rad]

    expected = (2 * gap_ratio / np.sqrt(gap_ratio * (2 + gap_ratio))
                * np.arctan(np.sqrt((2 + gap_ratio) / gap_ratio)
                            * np.tan(nip / 2)))  # [-]

    assert law.force_factor(HAND_GAP) == pytest.approx(
        expected, rel=QUADRATURE_RTOL)


@pytest.mark.parametrize('parameters', [TRADITIONAL, COMPENSATED],
                         ids=['traditional', 'compensated'])
def test_peak_pressure_carries_the_roll_force(parameters):
    law = _law(**parameters)
    gap = 1.4e-3  # [m]
    roll_pressure = 40.0 * PASCAL_PER_BAR  # [Pa]

    peak = law.peak_pressure(roll_pressure, gap)  # [Pa]

    # Roll force: the nip stress on the strip of width W and length
    # (D / 2) * cos(theta) * d(theta) along the axis between the rolls.
    angles = np.linspace(0.0, law.nip_angle(gap), 20001)  # [rad]
    stress = peak * _nip_stress(angles, gap / ROLL_DIAMETER,
                                parameters['compressibility'])  # [Pa]
    roll_force = _trapezoid(stress * ROLL_WIDTH * ROLL_DIAMETER / 2
                            * np.cos(angles), angles)  # [N]

    # 40 bar on 0.369 kN/bar is 14.76 kN.
    assert roll_force == pytest.approx(14.76e3, rel=NUMERICAL_RTOL)


def test_solid_fractions_follow_the_power_law_and_the_relaxation():
    law = _hand_law()
    # Roll pressure that puts 1 MPa on the powder at the gap.
    unit_pressure = (PASCAL_PER_MEGAPASCAL * HAND_WIDTH * HAND_DIAMETER
                     * law.force_factor(HAND_GAP)
                     / (2 * ROLL_FORCE_COEFFICIENT))  # [Pa]

    assert law.peak_pressure(unit_pressure, HAND_GAP) == pytest.approx(
        PASCAL_PER_MEGAPASCAL, rel=ALGEBRAIC_RTOL)
    # At 1 MPa the solid fraction is gamma_0 = 0.30; 16 times the pressure
    # doubles it at K = 4, and the ribbon relaxes by 1.25 to 0.48.
    assert law.gap_solid_fraction(unit_pressure, HAND_GAP) == pytest.approx(
        0.30, rel=ALGEBRAIC_RTOL)
    assert law.gap_solid_fraction(16 * unit_pressure, HAND_GAP) == (
        pytest.approx(0.60, rel=ALGEBRAIC_RTOL))
    assert law.ribbon_solid_fraction(16 * unit_pressure, HAND_GAP) == (
        pytest.approx(0.48, rel=ALGEBRAIC_RTOL))


def test_solid_fraction_above_one_is_refused():
    law = _hand_law()
    unit_pressure = (PASCAL_PER_MEGAPASCAL * HAND_WIDTH * HAND_DIAMETER
                     * law.force_factor(HAND_GAP)
                     / (2 * ROLL_FORCE_COEFFICIENT))  # [Pa]
    # gamma_0 = 0.30 and K = 4 reach a solid fraction of one at a peak
    # pressure of (1 / 0.30) ** 4 MPa.
    limit = unit_pressure / HAND_PRECONSOLIDATION ** 4  # [Pa]

    below = law.gap_solid_fraction(0.999 * limit, HAND_GAP)  # [-]
    assert below == pytest.approx(0.999 ** 0.25, rel=ALGEBRAIC_RTOL)

    for pressures in (1.001 * limit, np.array([0.5, 1.001, 0.9]) * limit):
        with pytest.raises(PharmaPyValueError, match='above 1'):
            law.gap_solid_fraction(pressures, HAND_GAP)
        with pytest.raises(PharmaPyValueError, match='above 1'):
            law.ribbon_solid_fraction(pressures, HAND_GAP)
        with pytest.raises(PharmaPyValueError, match='above 1'):
            law.mass_throughput(pressures, HAND_GAP, 0.1, TRUE_DENSITY)


def test_force_factor_follows_parameters_changed_after_a_call():
    """The force factor is kept between calls; a new parameter renews it."""
    law = _hand_law(compressibility=1.0)
    first = law.force_factor(HAND_GAP)  # [-]
    assert law.force_factor(HAND_GAP) == first

    narrow_gap = 0.5 * HAND_GAP  # [m]
    assert law.force_factor(narrow_gap) == pytest.approx(
        _hand_law(compressibility=1.0).force_factor(narrow_gap),
        rel=ALGEBRAIC_RTOL)
    assert law.force_factor(narrow_gap) < 0.8 * first

    # The compressibility goes last: at 4 the stress near the nip angle is
    # too small for a friction angle to move the force factor.
    changes = dict(effective_friction_angle=np.radians(50.0),
                   wall_friction_angle=np.radians(25.0),
                   roll_diameter=2 * HAND_DIAMETER,
                   compressibility=HAND_COMPRESSIBILITY)
    applied = dict(compressibility=1.0)
    for name, value in changes.items():
        before = law.force_factor(HAND_GAP)  # [-]
        setattr(law, name, value)
        applied[name] = value

        expected = _hand_law(**applied).force_factor(HAND_GAP)  # [-]
        assert law.force_factor(HAND_GAP) == pytest.approx(
            expected, rel=ALGEBRAIC_RTOL)
        # Each change moves the force factor, the effective friction
        # angle the least, by 0.7 %: a value kept from before would show.
        assert abs(expected / before - 1) > 5e-3


def test_throughput_is_the_strip_that_the_rolls_carry_through_the_gap():
    compensation = 0.5e-3  # [m]
    law = _hand_law(gap_compensation=compensation)
    roll_pressure = 30.0 * PASCAL_PER_BAR  # [Pa]
    roll_speed = 0.1  # [rev/s]
    density = 1500.0  # [kg/m**3]

    at_gap = law.gap_solid_fraction(roll_pressure, HAND_GAP)  # [-]
    # One revolution carries a strip 0.1 * pi m long, 0.05 m wide and
    # 2.0 + 0.5 mm thick: 3.927e-5 m**3, so 3.927e-6 m**3/s at 0.1 rev/s
    # and 5.8905e-3 kg/s of pore-free solid at 1500 kg/m**3.
    solid_flow = 5.890486225480862e-3  # [kg/s]

    flow = law.mass_throughput(roll_pressure, HAND_GAP, roll_speed, density)

    assert flow == pytest.approx(solid_flow * at_gap, rel=ALGEBRAIC_RTOL)

    # The relaxed ribbon is 1.25 times thicker and as much less dense, so
    # it carries the same mass at the surface speed of the rolls.
    ribbon_density = density * law.ribbon_solid_fraction(
        roll_pressure, HAND_GAP)  # [kg/m**3]
    ribbon_thickness = HAND_RELAXATION * (HAND_GAP + compensation)  # [m]
    surface_speed = np.pi * HAND_DIAMETER * roll_speed  # [m/s]
    assert flow == pytest.approx(
        ribbon_density * ribbon_thickness * HAND_WIDTH * surface_speed,
        rel=ALGEBRAIC_RTOL)


def test_throughput_follows_the_true_density_of_each_powder():
    law = _hand_law()
    roll_pressure = 30.0 * PASCAL_PER_BAR  # [Pa]
    roll_speed = 0.1  # [rev/s]
    densities = np.array([900.0, 1200.0, 1500.0])  # [kg/m**3]

    at_gap = law.gap_solid_fraction(roll_pressure, HAND_GAP)  # [-]
    # A strip of 0.1 * pi m by 0.05 m by 2.0 mm per revolution at
    # 0.1 rev/s: 3.1416e-6 m**3/s through the gap.
    strip_flow = 3.141592653589793e-6  # [m**3/s]

    flow = law.mass_throughput(roll_pressure, HAND_GAP, roll_speed,
                               densities)  # [kg/s]

    assert flow.shape == (3,)
    np.testing.assert_allclose(flow, strip_flow * densities * at_gap,
                               rtol=ALGEBRAIC_RTOL)


def test_shapes_follow_the_roll_pressure_and_the_roll_speed():
    law = _law()
    gap = 1.8e-3  # [m]
    pressures = np.array([[30.0], [45.0], [60.0]]) * PASCAL_PER_BAR  # [Pa]
    speeds = np.array([4.0, 8.0]) / SECONDS_PER_MINUTE  # [rev/s]

    assert isinstance(law.ribbon_solid_fraction(pressures[0, 0], gap), float)
    assert isinstance(law.mass_throughput(pressures[0, 0], gap, speeds[0],
                                          TRUE_DENSITY), float)

    solid_fraction = law.ribbon_solid_fraction(pressures, gap)  # [-]
    flow = law.mass_throughput(pressures, gap, speeds,
                               TRUE_DENSITY)  # [kg/s]
    assert solid_fraction.shape == (3, 1)
    assert flow.shape == (3, 2)

    for row, pressure in enumerate(pressures[:, 0]):
        assert solid_fraction[row, 0] == pytest.approx(
            law.ribbon_solid_fraction(pressure, gap), rel=ALGEBRAIC_RTOL)
        for column, speed in enumerate(speeds):
            assert flow[row, column] == pytest.approx(
                law.mass_throughput(pressure, gap, speed, TRUE_DENSITY),
                rel=ALGEBRAIC_RTOL)

    # Twice the roll speed carries twice the mass.
    assert flow[:, 1] == pytest.approx(2 * flow[:, 0], rel=ALGEBRAIC_RTOL)


def test_a_wider_gap_gives_a_less_dense_ribbon_at_the_same_pressure():
    law = _law()
    roll_pressure = 30.6 * PASCAL_PER_BAR  # [Pa]
    gaps = np.array([1.2, 1.6, 2.0, 2.4]) * 1e-3  # [m]

    solid_fraction = [law.ribbon_solid_fraction(roll_pressure, gap)
                      for gap in gaps]  # [-]

    assert np.all(np.diff(solid_fraction) < 0)


@pytest.mark.parametrize('role', ['training', 'test'])
def test_compensated_model_reproduces_the_published_fit(role):
    errors = _percentage_errors(_law(**COMPENSATED), role)  # [%]

    for output in ('solid_fraction', 'throughput'):
        assert errors[output] == pytest.approx(
            PUBLISHED_ERRORS[role, output], abs=PUBLISHED_ERROR_ATOL)


def test_traditional_model_leaves_its_range_at_the_two_densest_ribbons():
    """Huang et al. (2024) report that runs C2 and C6 violate the bound.

    With a relaxation factor of 1.244 a ribbon cannot exceed a solid
    fraction of 1 / 1.244 = 0.804 while the powder at the gap stays below
    one; the two measured ribbons above that value are C2 and C6.
    """
    law = _law(**TRADITIONAL)
    refused = []
    for run in EXPERIMENTS:
        pressure = run.pressure_bar * PASCAL_PER_BAR  # [Pa]
        gap = run.gap_mm * 1e-3  # [m]
        try:
            solid_fraction = law.ribbon_solid_fraction(pressure, gap)  # [-]
        except PharmaPyValueError:
            refused.append(run.name)
        else:
            assert solid_fraction <= 1 / 1.244

    assert refused == ['C2', 'C6']
    assert [run.name for run in EXPERIMENTS
            if run.solid_fraction > 1 / 1.244] == ['C2', 'C6']


def test_compensated_set_approximates_the_pressure_step_of_pharmapy_2():
    """Fig. 8 of Shahab et al. (2026): 30 to 90 bar at a gap of 1.4 mm.

    That paper reports a ribbon solid fraction that rises from 0.67 to 0.85
    and a ribbon density that rises from 0.86 to 1.1 g/cm**3, with the
    traditional parameters. Those put a solid fraction above one at the
    gap at 90 bar, which the law refuses. Both ends of the step are
    therefore evaluated with the compensated parameters: an approximation
    of the figure, not a reproduction of its parameter set.
    """
    gap = 1.4e-3  # [m]
    # 10 % of a powder of 1460 kg/m**3 in one of 1280 kg/m**3 (Table 2 of
    # Shahab et al.), with additive volumes.
    blend_density = 1 / (0.1 / 1460.0 + 0.9 / 1280.0)  # [kg/m**3]
    # The reported values carry two significant figures.
    solid_fraction_atol = 0.02  # [-]
    density_atol = 0.03e3  # [kg/m**3]

    start, end = _law(**COMPENSATED).ribbon_solid_fraction(
        np.array([30.0, 90.0]) * PASCAL_PER_BAR, gap)  # [-]

    assert start == pytest.approx(0.67, abs=solid_fraction_atol)
    assert end == pytest.approx(0.85, abs=solid_fraction_atol)
    assert start * blend_density == pytest.approx(0.86e3, abs=density_atol)
    assert end * blend_density == pytest.approx(1.1e3, abs=density_atol)


def test_parameter_set_of_pharmapy_2_is_refused_at_90_bar():
    gap = 1.4e-3  # [m]

    with pytest.raises(PharmaPyValueError, match='above 1'):
        _law(**TRADITIONAL).ribbon_solid_fraction(90.0 * PASCAL_PER_BAR, gap)


@pytest.mark.parametrize('changes, name', [
    (dict(roll_diameter=0.0), 'roll_diameter'),
    (dict(roll_width=-0.04), 'roll_width'),
    (dict(roll_force_coefficient=np.nan), 'roll_force_coefficient'),
    (dict(effective_friction_angle=0.0), 'effective_friction_angle'),
    (dict(effective_friction_angle=44.5, wall_friction_angle=35.1),
     'effective_friction_angle'),
    (dict(wall_friction_angle=0.0), 'wall_friction_angle'),
    (dict(wall_friction_angle=np.radians(50.0)), 'wall_friction_angle'),
    (dict(compressibility=0.0), 'compressibility'),
    (dict(preconsolidation_solid_fraction=0.0),
     'preconsolidation_solid_fraction'),
    (dict(preconsolidation_solid_fraction=1.2),
     'preconsolidation_solid_fraction'),
    (dict(relaxation_factor=0.95), 'relaxation_factor'),
    (dict(gap_compensation=-1e-4), 'gap_compensation'),
    (dict(gap_compensation=np.inf), 'gap_compensation'),
])
def test_invalid_parameters_are_refused(changes, name):
    with pytest.raises(PharmaPyValueError, match=name):
        _law(**changes)


def test_boundary_parameters_are_accepted():
    # No relaxation, a solid fraction of one at 1 MPa and a powder as rough
    # on the roll as inside are the ends of the stated ranges.
    law = _law(relaxation_factor=1.0, preconsolidation_solid_fraction=1.0,
               wall_friction_angle=EFFECTIVE_FRICTION_ANGLE)

    assert law.relaxation_factor == 1.0
    assert law.ribbon_solid_fraction(0.0, 1.4e-3) == 0.0


@pytest.mark.parametrize('call, name', [
    (lambda law: law.nip_angle(0.0), 'roll_gap'),
    (lambda law: law.force_factor(-1.4e-3), 'roll_gap'),
    (lambda law: law.peak_pressure(3e6, np.nan), 'roll_gap'),
    (lambda law: law.peak_pressure(-3e6, 1.4e-3), 'roll_pressure'),
    (lambda law: law.gap_solid_fraction([3e6, np.inf], 1.4e-3),
     'roll_pressure'),
    (lambda law: law.ribbon_solid_fraction('high', 1.4e-3),
     'roll_pressure'),
    (lambda law: law.mass_throughput(3e6, 1.4e-3, -0.1, TRUE_DENSITY),
     'roll_speed'),
    (lambda law: law.mass_throughput(3e6, 1.4e-3, 0.1, 0.0),
     'true_density'),
    (lambda law: law.mass_throughput(3e6, 1.4e-3, 0.1, [1500.0, -1.0]),
     'true_density'),
    (lambda law: law.mass_throughput(3e6, 1.4e-3, [0.1, np.nan], 1500.0),
     'roll_speed'),
])
def test_invalid_operating_values_are_refused(call, name):
    with pytest.raises(PharmaPyValueError, match=name):
        call(_law())


def test_friction_angles_without_a_nip_angle_are_refused():
    # A powder as rough on the roll as inside, at 80 deg, enters at
    # 45 + 40 = 85 deg, and its slip gradient stays above the nip gradient
    # at every angle: the two do not cross.
    law = _law(effective_friction_angle=np.radians(80.0),
               wall_friction_angle=np.radians(80.0))

    with pytest.raises(PharmaPyValueError, match='no root'):
        law.nip_angle(1.4e-3)
