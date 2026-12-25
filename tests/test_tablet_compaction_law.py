"""Die geometry and compaction law of ``PharmaPy.TabletPresses``.

``DieTooling`` is checked against the sphere that a punch cup is cut from
and ``TabletCompaction`` against the Kawakita equation in its original
volume-reduction form, the end points of the recovery and strength laws and
hand values at the nominal settings of PharmaPy 2.0. Lengths are in m,
pressures in Pa and densities in kg/m**3 unless a name says otherwise.
"""

import math

import numpy as np
import pytest

from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.TabletPresses import DieTooling, TabletCompaction

pytestmark = pytest.mark.unit

METRE_PER_MILLIMETRE = 1.0e-3  # [m/mm], exact
PASCAL_PER_MEGAPASCAL = 1.0e6  # [Pa/MPa], exact
# A few double roundings in products and quotients.
ALGEBRAIC_RTOL = 1e-12  # [-]
# Hand values are carried with five significant digits.
HAND_RTOL = 2e-4  # [-]
# One-sided difference over a step of 1e-7 in relative density: the
# truncation error is the step times half the curvature over the slope,
# below 1e-6 here.
SLOPE_RTOL = 1e-5  # [-]

# Natoli NP-400 with D-type tooling and a blend of 10 % acetaminophen in
# microcrystalline cellulose: Table E.8 of Shahab et al. (2026, Comput.
# Chem. Eng. 209:109593).
DIE_DIAMETER = 8.0 * METRE_PER_MILLIMETRE  # [m]
CUP_DEPTH = 0.3302 * METRE_PER_MILLIMETRE  # [m]
PARAMETERS = dict(
    kawakita_a=0.8245,  # [-]
    kawakita_b=97.48e-9,  # [1/Pa]
    critical_density=0.198,  # [-]
    recovery_at_full_density=0.0804,  # [-]
    recovery_onset_density=0.5662,  # [-]
    strength_at_full_density=11.6709 * PASCAL_PER_MEGAPASCAL,  # [Pa]
    strength_onset_density=0.5662)  # [-]
# A powder whose Kawakita equation ends below full density, at
# 0.3 / (1 - 0.6) = 0.75, with onsets that differ from each other.
STIFF = dict(PARAMETERS, kawakita_a=0.6, critical_density=0.3,
             recovery_onset_density=0.45, strength_onset_density=0.55)
STIFF_LIMIT = 0.75  # [-]


@pytest.fixture
def tooling():
    """Build the die and punches of the PharmaPy 2.0 tablet press.

    Returns
    -------
    DieTooling
        Die of 8 mm with cups of 0.3302 mm.
    """
    return DieTooling(DIE_DIAMETER, CUP_DEPTH)


@pytest.fixture
def compaction():
    """Build the compaction law of the PharmaPy 2.0 blend.

    Returns
    -------
    TabletCompaction
        Law with the parameters of Table E.8 of Shahab et al. (2026).
    """
    return TabletCompaction(**PARAMETERS)


def _cap_from_its_sphere(base_diameter, height):
    """Evaluate a spherical cap from the radius of its sphere.

    Parameters
    ----------
    base_diameter : float
        Diameter of the circle on which the cap stands [m].
    height : float
        Height of the cap [m].

    Returns
    -------
    float
        Volume of the cap [m**3], ``pi * height ** 2 * (3 * R - height) /
        3`` with ``R`` the radius of the sphere through the base circle and
        the top of the cap.
    """
    base_radius = base_diameter / 2  # [m]
    sphere_radius = (base_radius ** 2 + height ** 2) / (2 * height)  # [m]

    return math.pi * height ** 2 * (3 * sphere_radius - height) / 3


@pytest.mark.parametrize('diameter_mm, depth_mm', [(8.0, 0.3302),
                                                   (10.0, 2.0)])
def test_cup_volume_is_the_cap_cut_from_its_sphere(diameter_mm, depth_mm):
    diameter = diameter_mm * METRE_PER_MILLIMETRE  # [m]
    depth = depth_mm * METRE_PER_MILLIMETRE  # [m]

    cup = DieTooling(diameter, depth).cup_volume  # [m**3]

    assert cup == pytest.approx(_cap_from_its_sphere(diameter, depth),
                                rel=ALGEBRAIC_RTOL)


def test_deepest_cup_holds_half_a_sphere():
    diameter = 6.0e-3  # [m]

    cup = DieTooling(diameter, diameter / 2).cup_volume  # [m**3]

    assert cup == pytest.approx(2 * math.pi * (diameter / 2) ** 3 / 3,
                                rel=ALGEBRAIC_RTOL)


def test_flat_punches_leave_cylinders():
    diameter = 10.0e-3  # [m]
    flat = DieTooling(diameter)
    bore = math.pi * diameter ** 2 / 4  # [m**2]

    assert flat.cup_volume == 0
    assert flat.punch_area == pytest.approx(bore, rel=ALGEBRAIC_RTOL)
    assert flat.fill_volume(7.0e-3) == pytest.approx(bore * 7.0e-3,
                                                     rel=ALGEBRAIC_RTOL)
    assert flat.compact_volume(2.5e-3) == pytest.approx(bore * 2.5e-3,
                                                        rel=ALGEBRAIC_RTOL)


def test_open_die_holds_one_cup_and_closed_die_two(tooling):
    bore = math.pi * DIE_DIAMETER ** 2 / 4  # [m**2]
    cup = _cap_from_its_sphere(DIE_DIAMETER, CUP_DEPTH)  # [m**3]

    assert tooling.fill_volume(0.0) == pytest.approx(cup,
                                                     rel=ALGEBRAIC_RTOL)
    assert tooling.compact_volume(0.0) == pytest.approx(2 * cup,
                                                        rel=ALGEBRAIC_RTOL)
    assert (tooling.fill_volume(9.0e-3) - tooling.fill_volume(4.0e-3)
            == pytest.approx(bore * 5.0e-3, rel=ALGEBRAIC_RTOL))
    assert (tooling.compact_volume(4.0e-3) - tooling.compact_volume(1.0e-3)
            == pytest.approx(bore * 3.0e-3, rel=ALGEBRAIC_RTOL))


def test_tooling_of_pharmapy_2_has_hand_volumes(tooling):
    # Cup: pi * 0.3302 / 6 * (3 * 64 / 4 + 0.3302 ** 2)
    #    = 0.172892 * 48.1090 = 8.3177 mm**3.
    # Bore: pi * 64 / 4 = 50.2655 mm**2.
    # Filled to 8 mm: 402.124 + 8.318 = 410.44 mm**3.
    # Closed to 3 mm: 150.796 + 2 * 8.318 = 167.43 mm**3.
    cubic = METRE_PER_MILLIMETRE ** 3  # [m**3/mm**3]

    assert tooling.cup_volume == pytest.approx(8.3177 * cubic,
                                               rel=HAND_RTOL)
    assert tooling.fill_volume(8.0e-3) == pytest.approx(410.44 * cubic,
                                                        rel=HAND_RTOL)
    assert tooling.compact_volume(3.0e-3) == pytest.approx(167.43 * cubic,
                                                           rel=HAND_RTOL)


def test_volumes_follow_the_shape_of_the_settings(tooling):
    depths = np.array([[6.0, 7.0, 8.0], [9.0, 10.0, 11.0]]) * 1e-3  # [m]

    filled = tooling.fill_volume(depths)  # [m**3]
    closed = tooling.compact_volume(depths)  # [m**3]

    assert filled.shape == closed.shape == (2, 3)
    assert filled[1, 0] == pytest.approx(tooling.fill_volume(9.0e-3),
                                         rel=ALGEBRAIC_RTOL)
    assert closed[0, 2] == pytest.approx(tooling.compact_volume(8.0e-3),
                                         rel=ALGEBRAIC_RTOL)
    assert np.ndim(tooling.fill_volume(8.0e-3)) == 0


@pytest.mark.parametrize('arguments, name', [
    ((0.0,), 'die_diameter'),
    ((-8.0e-3,), 'die_diameter'),
    ((float('nan'),), 'die_diameter'),
    (('wide',), 'die_diameter'),
    ((8.0e-3, -1.0e-4), 'cup_depth'),
    ((8.0e-3, float('inf')), 'cup_depth'),
    ((8.0e-3, 4.1e-3), 'hemisphere'),
])
def test_invalid_tooling_is_refused(arguments, name):
    with pytest.raises(PharmaPyValueError, match=name):
        DieTooling(*arguments)


@pytest.mark.parametrize('method, name', [('fill_volume', 'dosing_position'),
                                          ('compact_volume', 'thickness')])
@pytest.mark.parametrize('value', [-1.0e-3, float('nan'), [3.0e-3, -1e-9]])
def test_invalid_die_settings_are_refused(tooling, method, name, value):
    with pytest.raises(PharmaPyValueError, match=name):
        getattr(tooling, method)(value)


@pytest.mark.parametrize('parameters', [PARAMETERS, STIFF],
                         ids=['pharmapy_2', 'stiff'])
def test_pressure_is_the_kawakita_equation_in_volume_reduction(parameters):
    law = TabletCompaction(**parameters)
    a, b = parameters['kawakita_a'], parameters['kawakita_b']  # [-], [1/Pa]
    densities = np.array([0.31, 0.45, 0.62, 0.74])  # [-]

    # C = (V0 - V) / V0 with the volume inversely proportional to the
    # density, and P from C = a * b * P / (1 + b * P).
    reduction = 1 - parameters['critical_density'] / densities  # [-]
    expected = reduction / (b * (a - reduction))  # [Pa]

    np.testing.assert_allclose(law.pressure(densities), expected,
                               rtol=ALGEBRAIC_RTOL)


def test_density_at_a_pressure_gives_that_pressure_back(compaction):
    a, b = PARAMETERS['kawakita_a'], PARAMETERS['kawakita_b']
    pressures = np.array([1.0, 10.0, 82.0, 300.0]) * 1e6  # [Pa]

    reduction = a * b * pressures / (1 + b * pressures)  # [-]
    densities = PARAMETERS['critical_density'] / (1 - reduction)  # [-]

    assert np.all(densities < 1)
    np.testing.assert_allclose(compaction.pressure(densities), pressures,
                               rtol=1e-9)


def test_half_of_the_volume_reduction_takes_one_over_b(compaction):
    half_way = (PARAMETERS['critical_density']
                / (1 - PARAMETERS['kawakita_a'] / 2))  # [-]

    assert compaction.pressure(half_way) == pytest.approx(
        1 / PARAMETERS['kawakita_b'], rel=ALGEBRAIC_RTOL)


def test_powder_bears_no_pressure_before_it_jams(compaction):
    critical = PARAMETERS['critical_density']  # [-]
    loose = np.array([0.0, 0.1, critical])  # [-]

    np.testing.assert_array_equal(compaction.pressure(loose), 0.0)
    assert compaction.pressure(critical + 1e-6) > 0


def test_pressure_ends_at_the_limit_density():
    stiff = TabletCompaction(**STIFF)
    full = TabletCompaction(**dict(STIFF, kawakita_a=1.0))

    assert stiff.limit_density == pytest.approx(STIFF_LIMIT,
                                                rel=ALGEBRAIC_RTOL)
    # 1e-6 below the limit the reduction is within 1e-6 of a, and the
    # pressure is some 1e5 times 1 / b.
    assert stiff.pressure(STIFF_LIMIT - 1e-6) > 1e5 / STIFF['kawakita_b']
    for density in (stiff.limit_density, STIFF_LIMIT, 0.8, [0.5, 0.9]):
        with pytest.raises(PharmaPyValueError, match='densest state'):
            stiff.pressure(density)

    assert full.limit_density == np.inf
    # With a of 1, P = C / (b * (1 - C)) and C = 1 - 0.3 at full density.
    assert full.pressure(1.0) == pytest.approx(
        0.7 / (STIFF['kawakita_b'] * 0.3), rel=ALGEBRAIC_RTOL)


@pytest.mark.parametrize('parameters', [PARAMETERS, STIFF],
                         ids=['pharmapy_2', 'stiff'])
def test_recovery_grows_linearly_from_its_onset_to_full_density(parameters):
    compaction = TabletCompaction(**parameters)
    onset = parameters['recovery_onset_density']  # [-]
    full = parameters['recovery_at_full_density']  # [-]

    np.testing.assert_array_equal(
        compaction.elastic_recovery([0.0, 0.3, onset]), 0.0)
    assert compaction.elastic_recovery(1.0) == pytest.approx(
        full, rel=ALGEBRAIC_RTOL)
    assert compaction.elastic_recovery((onset + 1) / 2) == pytest.approx(
        full / 2, rel=ALGEBRAIC_RTOL)
    assert compaction.elastic_recovery(onset + 0.25 * (1 - onset)) == (
        pytest.approx(full / 4, rel=ALGEBRAIC_RTOL))


@pytest.mark.parametrize('parameters', [PARAMETERS, STIFF],
                         ids=['pharmapy_2', 'stiff'])
def test_tablet_is_less_dense_than_the_compact_by_the_recovery(parameters):
    compaction = TabletCompaction(**parameters)
    onset = parameters['recovery_onset_density']  # [-]
    full = parameters['recovery_at_full_density']  # [-]

    assert compaction.tablet_density(1.0) == pytest.approx(
        1 - full, rel=ALGEBRAIC_RTOL)
    assert compaction.tablet_density(0.4) == 0.4
    assert compaction.tablet_density(onset) == onset
    # Half way to full density a compact of (onset + 1) / 2 recovers by
    # half of the full recovery.
    assert compaction.tablet_density((onset + 1) / 2) == pytest.approx(
        (onset + 1) / 2 * (1 - full / 2), rel=ALGEBRAIC_RTOL)


def test_strength_runs_from_zero_at_its_onset_to_the_full_value():
    law = TabletCompaction(**STIFF)
    onset = STIFF['strength_onset_density']  # [-]
    full = STIFF['strength_at_full_density']  # [Pa]
    step = 1e-7  # [-]

    np.testing.assert_array_equal(
        law.tensile_strength([0.0, 0.5, onset]), 0.0)
    assert law.tensile_strength(1.0) == pytest.approx(full,
                                                      rel=ALGEBRAIC_RTOL)
    # The derivative of the law is full * rho * exp(rho - onset) /
    # (1 - onset), which at the onset is full * onset / (1 - onset).
    slope = law.tensile_strength(onset + step) / step  # [Pa]
    assert slope == pytest.approx(full * onset / (1 - onset),
                                  rel=SLOPE_RTOL)

    rising = law.tensile_strength(np.linspace(onset, 1.0, 46))  # [Pa]
    assert np.all(np.diff(rising) > 0)


def test_onsets_of_the_three_laws_are_independent():
    law = TabletCompaction(**STIFF)
    between = 0.50  # [-], above 0.30 and 0.45 and below 0.55

    assert law.pressure(between) > 0
    assert law.elastic_recovery(between) > 0
    assert law.tensile_strength(between) == 0
    assert law.pressure(0.40) > 0
    assert law.elastic_recovery(0.40) == 0


def test_nominal_tablet_of_pharmapy_2_has_hand_properties(tooling,
                                                          compaction):
    # A tablet of 161.5 mg of a blend with a true density of 1.298 g/cm3,
    # closed to 3 mm: 161.5 / (1.298 * 167.43) = 0.74313.
    weight = 161.5e-6  # [kg]
    true_density = 1298.0  # [kg/m**3]
    in_die = weight / (true_density
                       * tooling.compact_volume(3.0e-3))  # [-]
    assert in_die == pytest.approx(0.74313, rel=HAND_RTOL)

    # Pressure: (0.74313 - 0.198) / (97.48e-9 * (0.198 - 0.1755 * 0.74313))
    #         = 0.54513 / (97.48e-9 * 0.067581) = 82.75 MPa,
    # on a bore of 50.2655 mm**2: 4.159 kN.
    pressure = compaction.pressure(in_die)  # [Pa]
    assert pressure == pytest.approx(82.75e6, rel=5 * HAND_RTOL)
    assert pressure * tooling.punch_area == pytest.approx(
        4.159e3, rel=5 * HAND_RTOL)

    # Recovery: 0.0804 * (0.74313 - 0.5662) / 0.4338 = 0.032790,
    # tablet: 0.74313 * (1 - 0.032790) = 0.71876.
    assert compaction.elastic_recovery(in_die) == pytest.approx(
        0.032790, rel=5 * HAND_RTOL)
    tablet = compaction.tablet_density(in_die)  # [-]
    assert tablet == pytest.approx(0.71876, rel=HAND_RTOL)

    # Strength: 11.6709 * (1 - 0.28124 / 0.4338 * exp(0.15256)) MPa.
    expected = 11.6709e6 * (1 - 0.28124 / 0.4338
                            * math.exp(0.15256))  # [Pa]
    assert expected == pytest.approx(2.855e6, rel=1e-3)
    assert compaction.tensile_strength(tablet) == pytest.approx(
        expected, rel=10 * HAND_RTOL)


def test_results_follow_the_shape_of_the_densities(compaction):
    densities = np.array([[0.30, 0.55, 0.70], [0.80, 0.90, 1.00]])  # [-]

    for method in ('pressure', 'elastic_recovery', 'tablet_density',
                   'tensile_strength'):
        values = getattr(compaction, method)(densities)
        assert values.shape == (2, 3)
        assert values[1, 0] == pytest.approx(
            getattr(compaction, method)(0.80), rel=ALGEBRAIC_RTOL)
        assert np.ndim(getattr(compaction, method)(0.80)) == 0


@pytest.mark.parametrize('method', ['pressure', 'elastic_recovery',
                                    'tablet_density', 'tensile_strength'])
def test_a_compact_denser_than_its_solid_is_refused(compaction, method):
    assert np.isfinite(getattr(compaction, method)(1.0))
    for density in (1.0 + 1e-9, 1.19, [0.7, 1.05]):
        with pytest.raises(PharmaPyValueError,
                           match='denser than the solid'):
            getattr(compaction, method)(density)


@pytest.mark.parametrize('method', ['pressure', 'elastic_recovery',
                                    'tablet_density', 'tensile_strength'])
@pytest.mark.parametrize('density', [-0.1, float('nan'), [0.5, -1e-9]])
def test_invalid_densities_are_refused(compaction, method, density):
    with pytest.raises(PharmaPyValueError, match='density'):
        getattr(compaction, method)(density)


@pytest.mark.parametrize('name, value', [
    ('kawakita_a', 0.0),
    ('kawakita_a', 1.0 + 1e-9),
    ('kawakita_a', float('nan')),
    ('kawakita_b', 0.0),
    ('kawakita_b', -1e-8),
    ('critical_density', 0.0),
    ('critical_density', 1.0),
    ('recovery_at_full_density', -0.01),
    ('recovery_at_full_density', 1.0),
    ('recovery_onset_density', -0.01),
    ('recovery_onset_density', 1.0),
    ('strength_at_full_density', 0.0),
    ('strength_at_full_density', float('inf')),
    ('strength_onset_density', -0.01),
    ('strength_onset_density', 1.0),
    ('strength_onset_density', 'porous'),
])
def test_invalid_parameters_are_refused(name, value):
    with pytest.raises(PharmaPyValueError, match=name):
        TabletCompaction(**dict(PARAMETERS, **{name: value}))


def test_boundary_parameters_are_accepted():
    law = TabletCompaction(**dict(
        PARAMETERS, kawakita_a=1.0, recovery_at_full_density=0.0,
        recovery_onset_density=0.0, strength_onset_density=0.0))

    assert law.elastic_recovery(0.9) == 0
    assert law.tablet_density(0.9) == 0.9
    # With an onset of zero the strength law is full * (1 - (1 - rho) *
    # exp(rho)), which is zero for a tablet without solid.
    assert law.tensile_strength(0.0) == 0
    assert law.tensile_strength(0.5) == pytest.approx(
        PARAMETERS['strength_at_full_density'] * (1 - 0.5 * math.exp(0.5)),
        rel=ALGEBRAIC_RTOL)
