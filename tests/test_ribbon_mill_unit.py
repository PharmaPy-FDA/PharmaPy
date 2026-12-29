"""``RibbonMill`` on constant ribbons, ribbons in time and a compactor.

The granule size model is a hand regression whose parameters are worked out
here term by term, so that the settings and the ribbon solid fraction that
reach it can be told apart. The sizes d10, d50 and d90 are checked through
the published two-mode Weibull equation written with the standard library.
The compactor is the Alexanderwerk WP120 of
``test_roller_compactor_unit.py``. Species A and B of the shipped database
(tests/Flowsheet/data) stand in for the API and the excipient. Sizes,
screens and gaps are in m and mill speeds in rev/s. Runs in about a
second, without Assimulo.
"""

import copy
import json
import math

import numpy as np
import pytest

from PharmaPy.Blenders import _species_flow_profile
from PharmaPy.Errors import (PharmaPyNonImplementedError,
                             PharmaPySpecificationError, PharmaPyTypeError,
                             PharmaPyValueError)
from PharmaPy.Mills import (PARAMETER_NAMES, BimodalWeibull,
                            LinearGranuleSize, RibbonMill, read_milling_runs)
from PharmaPy.Phases import SolidPhase
from PharmaPy.RollerCompactors import JohansonCompaction, RollerCompactor
from PharmaPy.Streams import LiquidStream, SolidStream
from PharmaPy.ThermoModule import MissingPropertyError

pytestmark = pytest.mark.unit

PASCAL_PER_BAR = 1.0e5  # [Pa/bar], exact
SECONDS_PER_MINUTE = 60.0  # [s/min], exact
SECONDS_PER_HOUR = 3600.0  # [s/h], exact

# A few double roundings in products, sums and interpolations, and in the
# search for a percentile, which stops at four spacings of doubles.
ALGEBRAIC_RTOL = 1e-12  # [-]

# Mill settings of the runs M8 and M18 of Table 5 of Huang et al. (2024,
# Comput. Chem. Eng. 183:108586): screens of 2500 and 1250 um, 60 rev/min
# and a gap of 1 mm.
UPPER_SCREEN = 2.5e-3  # [m]
LOWER_SCREEN = 1.25e-3  # [m]
MILL_SPEED = 1.0  # [rev/s]
ROTOR_SCREEN_GAP = 1.0e-3  # [m]
SETTINGS = dict(upper_screen=UPPER_SCREEN, lower_screen=LOWER_SCREEN,
                mill_speed=MILL_SPEED, rotor_screen_gap=ROTOR_SCREEN_GAP)
# Smallest and largest value of each input in Table 5, converted by hand:
# screens [m], mill speed [rev/s], gap [m] and ribbon solid fraction [-].
PUBLISHED_RANGES = np.array([
    [2.0e-3, 0.8e-3, 25 / 60, 0.5e-3, 0.636],
    [3.15e-3, 1.6e-3, 100 / 60, 1.5e-3, 0.804]])
# The hand regression of ``test_granule_size_models.py``, in which every
# input moves a parameter and no two rows or columns are alike. Rows: fines
# fraction [-], fines and coarse size [m], fines and coarse shape [-];
# columns: upper and lower screen [1/m], mill speed [s/rev], rotor-screen
# gap [1/m], ribbon solid fraction [-], each times the unit of the row.
HAND_COEFFICIENTS = np.array([
    [0.0, -100.0, 0.0, 0.0, -0.5],
    [0.0, 0.1, 1.0e-4, 0.0, 0.0],
    [0.05, 0.5, 0.0, 0.2, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.5],
    [0.0, 0.0, 0.2, 400.0, 0.0]])
HAND_INTERCEPTS = np.array([0.9, 2.0e-4, 4.0e-4, 2.0, 3.0])
# Parameters of the hand regression at the settings above and a ribbon
# solid fraction of 0.7:
#   0.9 - 100 * 1.25e-3 - 0.5 * 0.7 = 0.425
#   2e-4 + 0.1 * 1.25e-3 + 1e-4 * 1 = 4.25e-4
#   4e-4 + 0.05 * 2.5e-3 + 0.5 * 1.25e-3 + 0.2 * 1e-3 = 1.35e-3
#   2 + 0.5 * 0.7 = 2.35
#   3 + 0.2 * 1 + 400 * 1e-3 = 3.6
HAND_SOLID_FRACTION = 0.7  # [-]
HAND_PARAMETERS = (0.425, 4.25e-4, 1.35e-3, 2.35, 3.6)
# Sizes that the mill reports and the volume fraction below each [-].
REPORTED = (('d10', 0.10), ('d50', 0.50), ('d90', 0.90))

# Ribbon of the nominal line of Shahab et al. (2026, Comput. Chem. Eng.
# 209:109593): 10 kg/h with 10 % of the API.
RIBBON_FLOW = 10.0 / SECONDS_PER_HOUR  # [kg/s]
RIBBON_API_FRACTION = 0.10  # [-]
# Database values of the two powders.
SOLID_DENSITY_A = 1230.0  # [kg/m**3]
SOLID_DENSITY_B = 864.7  # [kg/m**3]

# A ribbon in time whose three samples differ in every quantity, so that a
# value held, read at the wrong sample or averaged instead of weighted by
# the flow shows.
SAMPLE_TIMES = np.array([0.0, 10.0, 30.0])  # [s]
SAMPLE_FLOWS = np.array([2.0e-3, 4.0e-3, 1.0e-3])  # [kg/s]
SAMPLE_API_FRACTIONS = np.array([0.1, 0.3, 0.2])  # [-]
SAMPLE_SOLID_FRACTIONS = np.array([0.65, 0.75, 0.70])  # [-]

# Compactor and operation of ``test_roller_compactor_unit.py``: Tables 2
# and 4 of Huang et al. (2024) and Table 3 of Shahab et al. (2026).
ROLL_GAP = 1.4e-3  # [m]
ROLL_PRESSURE = 30.0 * PASCAL_PER_BAR  # [Pa]
ROLL_SPEED = 4.5 / SECONDS_PER_MINUTE  # [rev/s]
ROLL_TIME_CONSTANT = 3.0  # [s], Table C.7 of Shahab et al. (2026)
# A second roll pressure, at which the ribbon stays inside the solid
# fractions of Table 5.
HIGH_ROLL_PRESSURE = 60.0 * PASCAL_PER_BAR  # [Pa]


@pytest.fixture
def path(data_path):
    """Return the shipped five-species property database.

    Parameters
    ----------
    data_path : dict
        Test data directories, from ``conftest.py``.

    Returns
    -------
    str
        Path of ``tests/Flowsheet/data/compound_database.json``.
    """
    return str(data_path['flowsheet'] / 'compound_database.json')


def _powder_fractions(api_fraction):
    """Write the mass fractions of a blend of A in B on the database.

    Parameters
    ----------
    api_fraction : float
        Mass fraction of species A [-].

    Returns
    -------
    list of float
        Mass fractions of A, B, C, D and the solvent [-].
    """
    return [api_fraction, 1.0 - api_fraction, 0.0, 0.0, 0.0]


def _ribbon(path, solid_fraction=HAND_SOLID_FRACTION, mass_flow=RIBBON_FLOW,
            api_fraction=RIBBON_API_FRACTION, **options):
    """Build a constant ribbon of A in B.

    Parameters
    ----------
    path : str
        Property database.
    solid_fraction : float or None, optional
        Solid fraction of the ribbon [-]. None leaves it unstated.
    mass_flow : float, optional
        Mass flow [kg/s].
    api_fraction : float, optional
        Mass fraction of species A [-].
    **options
        Other arguments of ``SolidStream``.

    Returns
    -------
    SolidStream
        The ribbon.
    """
    ribbon = SolidStream(path, mass_flow=mass_flow,
                         mass_frac=_powder_fractions(api_fraction),
                         **options)
    if solid_fraction is not None:
        ribbon.solid_fraction = solid_fraction

    return ribbon


def _sampled_ribbon(path, times=SAMPLE_TIMES, flows=SAMPLE_FLOWS,
                    api_fractions=SAMPLE_API_FRACTIONS,
                    solid_fractions=SAMPLE_SOLID_FRACTIONS):
    """Build a ribbon that carries profiles, as a solved compactor's does.

    Parameters
    ----------
    path : str
        Property database.
    times : numpy.ndarray, optional
        Sample times [s], shape (num_samples,).
    flows : numpy.ndarray, optional
        Mass flow at the samples [kg/s], shape (num_samples,).
    api_fractions : numpy.ndarray, optional
        Mass fraction of species A at the samples [-], shape
        (num_samples,).
    solid_fractions : numpy.ndarray or None, optional
        Solid fraction of the ribbon at the samples [-]. None leaves it
        out of the profiles.

    Returns
    -------
    SolidStream
        Stream whose own mass flow, composition and solid fraction, 10
        kg/h with 10 % A at 0.66, match none of the samples.
    """
    ribbon = _ribbon(path, solid_fraction=0.66)
    profiles = {
        'mass_flow': np.array(flows, dtype=float),
        'mass_frac': np.array([_powder_fractions(fraction)
                               for fraction in api_fractions])}
    if solid_fractions is not None:
        profiles['solid_fraction'] = np.array(solid_fractions, dtype=float)

    ribbon.time_upstream = np.array(times, dtype=float)  # [s]
    ribbon.y_upstream = profiles
    ribbon.y_inlet = profiles

    return ribbon


def _hand_model():
    """Build the hand regression over the published ranges.

    Returns
    -------
    LinearGranuleSize
        The regression.
    """
    return LinearGranuleSize(coefficients=HAND_COEFFICIENTS,
                             intercepts=HAND_INTERCEPTS,
                             input_ranges=PUBLISHED_RANGES)


def _mill(**changes):
    """Build a mill with the hand regression at the settings above.

    Parameters
    ----------
    **changes
        Constructor arguments that replace those.

    Returns
    -------
    RibbonMill
        Mill without an inlet.
    """
    arguments = dict(size_model=_hand_model(), **SETTINGS)
    arguments.update(changes)

    return RibbonMill(**arguments)


def _hand_parameters(solid_fraction, upper_screen=UPPER_SCREEN,
                     lower_screen=LOWER_SCREEN, mill_speed=MILL_SPEED,
                     rotor_screen_gap=ROTOR_SCREEN_GAP):
    """Work out the hand regression term by term.

    Parameters
    ----------
    solid_fraction : float
        Solid fraction of the ribbon [-].
    upper_screen : float, optional
        Opening of the upper screen [m].
    lower_screen : float, optional
        Opening of the lower screen [m].
    mill_speed : float, optional
        Mill speed [rev/s].
    rotor_screen_gap : float, optional
        Rotor-screen gap [m].

    Returns
    -------
    tuple of float
        Fines fraction [-], fines and coarse size [m], fines and coarse
        shape [-].
    """
    return (0.9 - 100.0 * lower_screen - 0.5 * solid_fraction,
            2.0e-4 + 0.1 * lower_screen + 1.0e-4 * mill_speed,
            (4.0e-4 + 0.05 * upper_screen + 0.5 * lower_screen
             + 0.2 * rotor_screen_gap),
            2.0 + 0.5 * solid_fraction,
            3.0 + 0.2 * mill_speed + 400.0 * rotor_screen_gap)


def _volume_below(size, parameters):
    """Evaluate Eq. 12 of Huang et al. (2024) with the standard library.

    Parameters
    ----------
    size : float
        Granule size [m].
    parameters : sequence of float
        Fines fraction [-], fines and coarse size [m], fines and coarse
        shape [-].

    Returns
    -------
    float
        Volume fraction of the granules below the size [-].
    """
    fines_fraction, fines_size, coarse_size, fines_shape, coarse_shape = (
        float(value) for value in parameters)
    fines = 1.0 - math.exp(-(size / fines_size) ** fines_shape)  # [-]
    coarse = 1.0 - math.exp(-(size / coarse_size) ** coarse_shape)  # [-]

    return fines_fraction * fines + (1.0 - fines_fraction) * coarse


def _assert_granules(result, row, parameters):
    """Check the distribution that a mill reports at one time.

    Parameters
    ----------
    result : DynamicResult
        Result of a solved mill.
    row : int
        Index of the time.
    parameters : sequence of float
        Expected fines fraction [-], fines and coarse size [m], fines and
        coarse shape [-].
    """
    for name, expected in zip(PARAMETER_NAMES, parameters):
        assert getattr(result, name)[row] == pytest.approx(
            expected, rel=ALGEBRAIC_RTOL), name

    for name, fraction in REPORTED:
        assert _volume_below(getattr(result, name)[row], parameters) == (
            pytest.approx(fraction, rel=ALGEBRAIC_RTOL)), name


def _compactor(path):
    """Build the compactor at its nominal operation with a hopper charge.

    Parameters
    ----------
    path : str
        Property database.

    Returns
    -------
    RollerCompactor
        Unsolved compactor at 30 bar, fed 10 kg/h of 10 % A in B, with
        0.2 kg of 40 % A in its hopper.
    """
    law = JohansonCompaction(
        roll_diameter=0.120, roll_width=0.040,
        roll_force_coefficient=0.369e3 / PASCAL_PER_BAR,
        effective_friction_angle=np.radians(44.5),
        wall_friction_angle=np.radians(35.1), compressibility=4.828,
        preconsolidation_solid_fraction=0.291, relaxation_factor=1.051,
        gap_compensation=0.318e-3)
    compactor = RollerCompactor(
        compaction=law, roll_gap=ROLL_GAP,
        roll_pressure_setpoint=ROLL_PRESSURE, roll_speed_setpoint=ROLL_SPEED,
        pressure_time_constant=ROLL_TIME_CONSTANT,
        speed_time_constant=ROLL_TIME_CONSTANT)
    compactor.Inlet = SolidStream(
        path, mass_flow=RIBBON_FLOW,
        mass_frac=_powder_fractions(RIBBON_API_FRACTION))
    compactor.Phases = SolidPhase(path, mass=0.2,
                                  mass_frac=_powder_fractions(0.40))

    return compactor


def test_granules_leave_at_the_flow_and_composition_of_the_ribbon(path):
    mill = _mill()
    mill.Inlet = _ribbon(path)

    time, parameters = mill.solve_unit(runtime=30.0)

    np.testing.assert_array_equal(time, [0.0, 30.0])
    assert parameters.shape == (2, 5)
    np.testing.assert_allclose(parameters, [HAND_PARAMETERS] * 2,
                               rtol=ALGEBRAIC_RTOL)
    result = mill.result
    np.testing.assert_array_equal(result.time, time)
    np.testing.assert_allclose(result.mass_flow, [RIBBON_FLOW] * 2,
                               rtol=ALGEBRAIC_RTOL)
    assert result.mass_frac.shape == (2, 5)
    np.testing.assert_allclose(
        result.mass_frac[:, :2],
        [[RIBBON_API_FRACTION, 1.0 - RIBBON_API_FRACTION]] * 2,
        rtol=ALGEBRAIC_RTOL)
    # The absent species are at zero, not at the sentinel of a phase.
    np.testing.assert_array_equal(result.mass_frac[:, 2:], 0.0)
    np.testing.assert_array_equal(result.ribbon_solid_fraction,
                                  [HAND_SOLID_FRACTION] * 2)
    for row in range(2):
        _assert_granules(result, row, HAND_PARAMETERS)
    assert result.d10.shape == result.d50.shape == result.d90.shape == (2,)
    assert np.all(result.d10 < result.d50)
    assert np.all(result.d50 < result.d90)
    # The median lies between the size parameters of the two modes.
    assert HAND_PARAMETERS[1] < result.d50[0] < HAND_PARAMETERS[2]
    assert mill.elapsed_time == 30.0


@pytest.mark.parametrize('name, value', [
    ('upper_screen', 3.0e-3), ('lower_screen', 1.0e-3),
    ('mill_speed', 1.5), ('rotor_screen_gap', 0.6e-3)])
def test_each_mill_setting_reaches_the_size_model(path, name, value):
    mill = _mill(**{name: value})
    mill.Inlet = _ribbon(path)

    _, changed = mill.solve_unit(runtime=5.0)
    # A setting can be reassigned between two solves.
    setattr(mill, name, SETTINGS[name])
    _, nominal = mill.solve_unit(runtime=5.0)

    expected = _hand_parameters(HAND_SOLID_FRACTION, **{name: value})
    assert expected != HAND_PARAMETERS
    np.testing.assert_allclose(changed, [expected] * 2, rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(nominal, [HAND_PARAMETERS] * 2,
                               rtol=ALGEBRAIC_RTOL)
    _assert_granules(mill.result, 1, HAND_PARAMETERS)


def test_ribbon_in_time_is_read_between_its_samples(path):
    mill = _mill()
    mill.Inlet = _sampled_ribbon(path)
    # Halfway between the first two samples, halfway between the last two
    # and after the last one.
    times = np.array([5.0, 20.0, 40.0])  # [s]

    time, parameters = mill.solve_unit(time_grid=times)

    result = mill.result
    np.testing.assert_array_equal(time, times)
    # (2 + 4) / 2, (4 + 1) / 2 and 1 g/s.
    np.testing.assert_allclose(result.mass_flow, [3.0e-3, 2.5e-3, 1.0e-3],
                               rtol=ALGEBRAIC_RTOL)
    # The species flows are linear in time, not the fractions: A flows at
    # (0.2 + 1.2) / 2 = 0.7 g/s in 3 g/s, then at (1.2 + 0.2) / 2 = 0.7 g/s
    # in 2.5 g/s. Means of the fractions would be 0.2 and 0.25.
    np.testing.assert_allclose(result.mass_frac[:, 0], [0.7 / 3.0, 0.28, 0.2],
                               rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(result.mass_frac.sum(axis=1), 1.0,
                               rtol=ALGEBRAIC_RTOL)
    solid_fractions = [0.70, 0.725, 0.70]  # [-]
    np.testing.assert_allclose(result.ribbon_solid_fraction, solid_fractions,
                               rtol=ALGEBRAIC_RTOL)
    for row, solid_fraction in enumerate(solid_fractions):
        _assert_granules(result, row, _hand_parameters(solid_fraction))
    np.testing.assert_allclose(parameters[1], _hand_parameters(0.725),
                               rtol=ALGEBRAIC_RTOL)
    # Rows 0 and 2 share a solid fraction and differ from row 1.
    assert result.fines_shape[1] > result.fines_shape[0]


def test_runtime_reports_its_ends_and_the_samples_between_them(path):
    mill = _mill()
    mill.Inlet = _sampled_ribbon(path)

    first, _ = mill.solve_unit(runtime=15.0)
    first_fractions = mill.result.ribbon_solid_fraction.copy()  # [-]
    second, _ = mill.solve_unit(runtime=25.0)

    np.testing.assert_array_equal(first, [0.0, 10.0, 15.0])
    np.testing.assert_array_equal(second, [15.0, 30.0, 40.0])
    # A quarter of the way from the second sample to the third.
    np.testing.assert_allclose(first_fractions, [0.65, 0.75, 0.7375],
                               rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(mill.result.ribbon_solid_fraction,
                               [0.7375, 0.70, 0.70], rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(mill.result.mass_flow,
                               [3.25e-3, 1.0e-3, 1.0e-3],
                               rtol=ALGEBRAIC_RTOL)
    assert mill.elapsed_time == 40.0


def test_zero_runtime_reports_the_granules_at_a_new_setting(path):
    mill = _mill()
    mill.Inlet = _ribbon(path)
    mill.solve_unit(runtime=12.0)
    wide_gap = 1.4e-3  # [m]

    mill.rotor_screen_gap = wide_gap
    time, parameters = mill.solve_unit(runtime=0.0)

    np.testing.assert_array_equal(time, [12.0])
    assert parameters.shape == (1, 5)
    _assert_granules(mill.result, 0, _hand_parameters(
        HAND_SOLID_FRACTION, rotor_screen_gap=wide_gap))
    assert mill.elapsed_time == 12.0
    assert mill.Outlet.time_upstream.tolist() == [12.0]


def test_no_granules_are_reported_while_no_ribbon_enters(path):
    # Rolls that stand at 0 and 10 s, run at 20 s and stand again at 30 s.
    # The solid fraction stated for a ribbon that does not flow is outside
    # the range of the size model.
    ribbon = _sampled_ribbon(
        path, times=[0.0, 10.0, 20.0, 30.0], flows=[0.0, 0.0, 2.0e-3, 0.0],
        api_fractions=[0.1, 0.1, 0.3, 0.2],
        solid_fractions=[0.2, 0.7, 0.7, 0.2])
    mill = _mill()
    mill.Inlet = ribbon
    times = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 30.0])  # [s]

    _, parameters = mill.solve_unit(time_grid=times)

    result = mill.result
    standing = np.array([True, True, True, False, False, True])
    np.testing.assert_allclose(result.mass_flow,
                               [0.0, 0.0, 0.0, 1.0e-3, 2.0e-3, 0.0],
                               rtol=ALGEBRAIC_RTOL)
    assert np.all(np.isnan(parameters[standing]))
    for name in PARAMETER_NAMES + tuple(name for name, _ in REPORTED):
        np.testing.assert_array_equal(np.isnan(getattr(result, name)),
                                      standing)
    for row in (3, 4):
        _assert_granules(result, row, _hand_parameters(0.7))
    # While nothing flows the composition is the one that the ribbon
    # states. At 15 s all of the 1 g/s is the blend of the third sample.
    np.testing.assert_allclose(result.mass_frac[:, 0],
                               [0.1, 0.1, 0.1, 0.3, 0.3, 0.2],
                               rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(result.ribbon_solid_fraction,
                               [0.2, 0.45, 0.7, 0.7, 0.7, 0.2],
                               rtol=ALGEBRAIC_RTOL)
    outlet = mill.Outlet
    assert outlet.mass_flow == 0.0
    assert outlet.size_distribution is None

    # A constant ribbon that does not flow is accepted in the same way.
    idle = _mill()
    idle.Inlet = _ribbon(path, mass_flow=0.0)
    _, idle_parameters = idle.solve_unit(runtime=10.0)
    assert np.all(np.isnan(idle_parameters))
    np.testing.assert_array_equal(idle.result.mass_flow, [0.0, 0.0])
    np.testing.assert_allclose(idle.result.mass_frac[:, :2],
                               [[RIBBON_API_FRACTION,
                                 1.0 - RIBBON_API_FRACTION]] * 2,
                               rtol=ALGEBRAIC_RTOL)
    assert idle.Outlet.size_distribution is None


def test_ribbon_outside_the_size_model_is_refused_while_it_flows(path):
    ribbon = _sampled_ribbon(
        path, times=[0.0, 10.0, 20.0, 30.0], flows=[0.0, 0.0, 2.0e-3, 0.0],
        api_fractions=[0.1, 0.1, 0.3, 0.2],
        solid_fractions=[0.2, 0.7, 0.7, 0.2])
    mill = _mill()
    mill.Inlet = ribbon
    mill.solve_unit(time_grid=[0.0, 20.0])
    result = mill.result
    outlet = mill.Outlet

    # At 25 s the ribbon flows at 1 g/s with a solid fraction of 0.45.
    with pytest.raises(PharmaPyValueError, match='ribbon_solid_fraction'):
        mill.solve_unit(time_grid=[20.0, 25.0])
    mill.upper_screen = 5.0e-3
    with pytest.raises(PharmaPyValueError, match='upper_screen'):
        mill.solve_unit(runtime=0.0)

    assert mill.elapsed_time == 20.0
    assert mill.result is result and mill.Outlet is outlet


def test_given_distribution_does_not_depend_on_the_ribbon(path):
    # Run M8 of Table 5 of Huang et al. (2024), in m.
    measured = (0.305, 468e-6, 978e-6, 2.66, 4.06)
    unstated = RibbonMill(BimodalWeibull(*measured))
    unstated.Inlet = _sampled_ribbon(path, solid_fractions=None)
    stated = RibbonMill(BimodalWeibull(*measured))
    stated.Inlet = _ribbon(path, solid_fraction=0.9)

    _, parameters = unstated.solve_unit(runtime=40.0)
    stated.solve_unit(runtime=40.0)

    assert parameters.shape == (4, 5)
    np.testing.assert_array_equal(parameters, [measured] * 4)
    for row in range(4):
        _assert_granules(unstated.result, row, measured)
    np.testing.assert_allclose(unstated.result.mass_flow,
                               [2.0e-3, 4.0e-3, 1.0e-3, 1.0e-3],
                               rtol=ALGEBRAIC_RTOL)
    assert np.all(np.isnan(unstated.result.ribbon_solid_fraction))
    # A solid fraction beyond the published runs is reported, not judged.
    np.testing.assert_array_equal(stated.result.ribbon_solid_fraction, 0.9)
    _assert_granules(stated.result, 1, measured)
    np.testing.assert_array_equal(stated.result.d50, unstated.result.d50[0])


def test_mill_follows_a_solved_roller_compactor(path):
    compactor = _compactor(path)
    compactor.roll_pressure_setpoint = HIGH_ROLL_PRESSURE
    compactor_times = np.array([0.0, 2.0, 8.0, 300.0])  # [s]
    compactor.solve_unit(time_grid=compactor_times)
    ribbon = compactor.result
    mill = _mill()
    mill.Inlet = compactor.Outlet

    time, parameters = mill.solve_unit(runtime=300.0)

    result = mill.result
    np.testing.assert_array_equal(time, compactor_times)
    np.testing.assert_allclose(result.mass_flow, ribbon.mass_flow,
                               rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(result.mass_frac[:, :2],
                               ribbon.mass_frac[:, :2], rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(result.ribbon_solid_fraction,
                               ribbon.solid_fraction, rtol=ALGEBRAIC_RTOL)
    for row, solid_fraction in enumerate(ribbon.solid_fraction):
        _assert_granules(result, row, _hand_parameters(solid_fraction))
    # The compactor makes the ribbon denser as its pressure rises and
    # washes the charge of 40 % A out, so no two rows are alike, and the
    # hand regression then gives less fines and a larger median.
    assert np.all(np.diff(ribbon.solid_fraction) > 0)
    assert ribbon.solid_fraction[-1] - ribbon.solid_fraction[0] > 0.09
    assert np.all(np.diff(result.mass_frac[:, 0]) < 0)
    assert np.all(np.diff(parameters[:, 0]) < 0)
    assert np.all(np.diff(result.d50) > 0)

    # Another mill reads the same ribbon between two samples of the
    # compactor.
    between = _mill()
    between.Inlet = compactor.Outlet
    between.solve_unit(time_grid=[5.0])
    assert between.result.ribbon_solid_fraction[0] == pytest.approx(
        (ribbon.solid_fraction[1] + ribbon.solid_fraction[2]) / 2,
        rel=ALGEBRAIC_RTOL)
    assert between.result.mass_flow[0] == pytest.approx(
        (ribbon.mass_flow[1] + ribbon.mass_flow[2]) / 2, rel=ALGEBRAIC_RTOL)


def test_published_regression_mills_the_ribbon_of_the_nominal_line(path):
    runs = read_milling_runs()
    training = np.array([role == 'training' for role in runs.roles])
    model = LinearGranuleSize.fit(runs.inputs[training],
                                  runs.parameters[training])
    compactor = _compactor(path)
    compactor.solve_unit(runtime=60.0)
    solid_fraction = compactor.Outlet.solid_fraction  # [-]
    mill = RibbonMill(model, **SETTINGS)
    mill.Inlet = compactor.Outlet

    mill.solve_unit(runtime=60.0)

    direct = model.distribution(ribbon_solid_fraction=solid_fraction,
                                **SETTINGS)
    # The compactor holds 30 bar, so the ribbon is the same at all times.
    np.testing.assert_allclose(mill.result.ribbon_solid_fraction,
                               solid_fraction, rtol=ALGEBRAIC_RTOL)
    for name, fraction in REPORTED:
        np.testing.assert_allclose(getattr(mill.result, name),
                                   direct.percentile(fraction),
                                   rtol=ALGEBRAIC_RTOL)
    assert mill.Outlet.size_distribution.percentile(0.5) == pytest.approx(
        direct.percentile(0.5), rel=ALGEBRAIC_RTOL)
    # Granules of a ribbon mill on these screens: between a tenth of the
    # lower screen and the upper screen.
    assert 0.1 * LOWER_SCREEN < mill.result.d50[-1] < UPPER_SCREEN


def test_outlet_stream_is_the_final_granules_with_their_profiles(path):
    # Conditions away from the defaults of a stream, so that an outlet at
    # the defaults shows.
    ribbon = _sampled_ribbon(path)
    ribbon.temp, ribbon.pres = 305.0, 1.2e5  # [K], [Pa]
    mill = _mill()
    mill.Inlet = ribbon
    times = np.array([0.0, 10.0, 20.0])  # [s]

    time, parameters = mill.solve_unit(time_grid=times)

    outlet = mill.Outlet
    result = mill.result
    assert isinstance(outlet, SolidStream)
    assert outlet.mass_flow == pytest.approx(2.5e-3, rel=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(outlet.mass_frac[:2], [0.28, 0.72],
                               rtol=ALGEBRAIC_RTOL)
    assert (outlet.temp, outlet.pres) == (305.0, 1.2e5)
    assert outlet.path_data == ribbon.path_data
    # Pore-free solid volume of the final granules.
    true_density = 1.0 / (0.28 / SOLID_DENSITY_A
                          + 0.72 / SOLID_DENSITY_B)  # [kg/m**3]
    assert outlet.vol_flow == pytest.approx(2.5e-3 / true_density,
                                            rel=ALGEBRAIC_RTOL)
    final = outlet.size_distribution
    assert isinstance(final, BimodalWeibull) and final.shape == ()
    for name, expected in zip(PARAMETER_NAMES, _hand_parameters(0.725)):
        assert getattr(final, name) == pytest.approx(expected,
                                                     rel=ALGEBRAIC_RTOL)
    assert not hasattr(outlet, 'solid_fraction')

    np.testing.assert_array_equal(outlet.time_upstream, times)
    assert outlet.y_upstream is outlet.y_inlet
    names = sorted(PARAMETER_NAMES + (
        'd10', 'd50', 'd90', 'mass_flow', 'mass_frac',
        'ribbon_solid_fraction'))
    assert sorted(outlet.y_inlet) == names
    for name in names:
        np.testing.assert_array_equal(outlet.y_inlet[name],
                                      getattr(result, name))
    assert outlet.y_inlet['mass_frac'].shape == (3, 5)
    # Neither the grid, the returned arrays nor the profiles of the outlet
    # are the arrays of the result.
    times[:] = -1.0
    time[:] = -1.0
    parameters[:] = -1.0
    for name in names:
        outlet.y_inlet[name][:] = -1.0
    np.testing.assert_array_equal(result.time, [0.0, 10.0, 20.0])
    assert np.all(result.mass_flow > 0) and np.all(result.mass_frac >= 0)
    assert np.all(result.ribbon_solid_fraction > 0)
    for row, solid_fraction in enumerate([0.65, 0.75, 0.725]):
        _assert_granules(result, row, _hand_parameters(solid_fraction))

    by_species = result.retrieve_state('mass_frac')
    assert list(by_species) == ['A', 'B', 'C', 'D', 'solvent']
    np.testing.assert_array_equal(by_species['B'], result.mass_frac[:, 1])


def _delivered(outlet):
    """Integrate the species flows that a unit downstream reads.

    Parameters
    ----------
    outlet : SolidStream
        Outlet of a solved mill.

    Returns
    -------
    numpy.ndarray
        Mass of each species over the profiles of the outlet [kg], by the
        trapezoidal rule, which is exact for flows that are linear between
        the samples, shape (5,).
    """
    times, flows = _species_flow_profile(outlet, 5)  # [s], [kg/s]

    return 0.5 * np.diff(times) @ (flows[1:] + flows[:-1])


@pytest.mark.parametrize('times', [
    [0.0, 20.0], [0.0, 10.0, 20.0], [4.0, 13.0, 20.0], [20.0]],
    ids=['ends', 'samples', 'between_samples', 'end_only'])
def test_outlet_carries_a_whole_ribbon_pulse_whatever_is_reported(path,
                                                                  times):
    # A pulse of 10 % A that rises to 2 g/s at 10 s and ends at 20 s holds
    # 2 * 20 / 2 = 20 g: 2 g of A and 18 g of B.
    mill = _mill()
    mill.Inlet = _sampled_ribbon(
        path, times=[0.0, 10.0, 20.0], flows=[0.0, 2.0e-3, 0.0],
        api_fractions=[0.1] * 3, solid_fractions=[0.7] * 3)

    time, parameters = mill.solve_unit(time_grid=times)

    np.testing.assert_array_equal(time, times)
    np.testing.assert_array_equal(mill.result.time, times)
    assert parameters.shape == (len(times), 5)
    assert mill.result.mass_flow.shape == (len(times),)
    outlet = mill.Outlet
    np.testing.assert_array_equal(outlet.time_upstream,
                                  sorted({0.0, 10.0, 20.0, *times}))
    np.testing.assert_allclose(_delivered(outlet),
                               [2.0e-3, 18.0e-3, 0.0, 0.0, 0.0],
                               rtol=ALGEBRAIC_RTOL)
    # The outlet holds the granules of the peak, reported or not.
    peak = list(outlet.time_upstream).index(10.0)
    for name, expected in zip(PARAMETER_NAMES, HAND_PARAMETERS):
        assert outlet.y_inlet[name][peak] == pytest.approx(
            expected, rel=ALGEBRAIC_RTOL), name


def test_outlets_of_consecutive_solves_carry_the_ribbon_once(path):
    mill = _mill()
    mill.Inlet = _sampled_ribbon(path)
    # A flows at 0.2, 1.2 and 0.2 g/s at 0, 10 and 30 s, so at 0.95 g/s at
    # 15 s; the ribbon flows at 2, 4, 3.25 and 1 g/s.
    api_before = 0.5 * (10 * (0.2 + 1.2) + 5 * (1.2 + 0.95))  # [g]
    api_after = 0.5 * 15 * (0.95 + 0.2)  # [g]
    total_before = 0.5 * (10 * (2 + 4) + 5 * (4 + 3.25))  # [g]
    total_after = 0.5 * 15 * (3.25 + 1)  # [g]

    mill.solve_unit(time_grid=[15.0])
    before = _delivered(mill.Outlet)  # [kg]
    first_times = mill.Outlet.time_upstream
    # The report starts after the elapsed time of the mill.
    mill.solve_unit(time_grid=[24.0, 30.0])
    after = _delivered(mill.Outlet)  # [kg]

    np.testing.assert_array_equal(first_times, [0.0, 10.0, 15.0])
    np.testing.assert_array_equal(mill.Outlet.time_upstream,
                                  [15.0, 24.0, 30.0])
    np.testing.assert_allclose(
        1e3 * before[:2], [api_before, total_before - api_before],
        rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(
        1e3 * after[:2], [api_after, total_after - api_after],
        rtol=ALGEBRAIC_RTOL)


def test_ribbon_is_refused_at_a_sample_that_is_not_reported(path):
    mill = _mill()
    # The outlet would carry granules at 10 s that the size model does not
    # describe.
    mill.Inlet = _sampled_ribbon(path, solid_fractions=[0.65, 0.95, 0.70])

    with pytest.raises(PharmaPyValueError, match='is 0.95'):
        mill.solve_unit(time_grid=[0.0, 30.0])
    assert mill.elapsed_time == 0.0 and not hasattr(mill, 'result')


def test_solve_that_cannot_build_its_outlet_leaves_the_previous_one(
        path, tmp_path):
    """A trace of a species without a solid density enters.

    The volume flow of the outlet stream asks for that density after the
    granules have been evaluated.
    """
    with open(path, encoding='utf-8') as source:
        database = json.load(source)
    database['solvent'].pop('rho_solid', None)
    incomplete = tmp_path / 'compounds.json'
    incomplete.write_text(json.dumps(database), encoding='utf-8')
    mill = _mill()
    mill.Inlet = _ribbon(str(incomplete))
    mill.solve_unit(runtime=1.0)
    result, outlet, outputs = mill.result, mill.Outlet, mill.outputs
    values = copy.deepcopy(outputs)

    wet = SolidStream(str(incomplete), mass_flow=2 * RIBBON_FLOW,
                      mass_frac=[0.1, 0.899, 0.0, 0.0, 0.001])
    wet.solid_fraction = 0.75
    mill.Inlet = wet
    with pytest.raises(MissingPropertyError, match='rho_solid'):
        mill.solve_unit(runtime=2.0)

    assert mill.result is result and mill.Outlet is outlet
    assert mill.outputs is outputs and mill.elapsed_time == 1.0
    for name, profile in values.items():
        np.testing.assert_array_equal(mill.outputs[name], profile)
        np.testing.assert_array_equal(getattr(mill.result, name), profile)
    assert outlet.mass_flow == RIBBON_FLOW
    assert outlet.size_distribution.fines_fraction == pytest.approx(
        HAND_PARAMETERS[0], rel=ALGEBRAIC_RTOL)

    # A retry continues from 1 s.
    mill.Inlet = _ribbon(str(incomplete))
    time, _ = mill.solve_unit(runtime=2.0)
    np.testing.assert_array_equal(time, [1.0, 3.0])


@pytest.mark.parametrize('name, value, message', [
    ('mass_flow', -2.0e-3, 'mass_flow'),
    ('mass_flow', np.nan, 'mass_flow'),
    ('mass_frac', np.array([1.0]), 'shape'),
    ('mass_frac', np.array([0.1, 0.5, 0.0, 0.0, 0.0]), 'sum to one'),
    ('mass_frac', np.array([1.1, -0.1, 0.0, 0.0, 0.0]), 'nonnegative'),
    ('solid_fraction', 1.2, 'solid_fraction')],
    ids=['negative_flow', 'flow_not_finite', 'one_fraction',
         'fractions_short', 'negative_fraction', 'solid_fraction'])
def test_ribbon_changed_after_its_assignment_is_checked_again(
        path, name, value, message):
    mill = _mill()
    mill.Inlet = _ribbon(path)
    mill.solve_unit(runtime=5.0)
    result, outlet = mill.result, mill.Outlet

    setattr(mill.Inlet, name, value)
    with pytest.raises(PharmaPyValueError, match=message):
        mill.solve_unit(runtime=5.0)
    assert mill.elapsed_time == 5.0
    assert mill.result is result and mill.Outlet is outlet

    # The assignment refuses the same stream.
    with pytest.raises(PharmaPyValueError, match=message):
        mill.Inlet = mill.Inlet


def _staged_ribbon(path, flows, fractions):
    """Build a ribbon in time from whole rows of mass fractions.

    Parameters
    ----------
    path : str
        Property database.
    flows : sequence of float
        Mass flow every 10 s from zero [kg/s], shape (num_samples,).
    fractions : sequence of sequence of float
        Mass fractions at those times [-], shape (num_samples, 5).

    Returns
    -------
    SolidStream
        Ribbon with a solid fraction of 0.7 throughout.
    """
    ribbon = _sampled_ribbon(
        path, times=10.0 * np.arange(len(flows)), flows=flows,
        api_fractions=[0.0] * len(flows), solid_fractions=[0.7] * len(flows))
    ribbon.y_inlet['mass_frac'] = np.array(fractions, dtype=float)

    return ribbon


def test_idle_ribbon_without_a_composition_takes_that_of_its_flow(path):
    """Rolls that stand state no composition: rows of zeros.

    The ribbon takes the fractions with which it starts, and keeps those
    with which it stopped until it starts again.
    """
    nothing = [0.0] * 5
    ribbon = _staged_ribbon(
        path, [0.0, 2.0e-3, 0.0, 0.0, 1.0e-3, 0.0],
        [nothing, _powder_fractions(0.3), nothing, nothing,
         _powder_fractions(0.2), nothing])
    mill = _mill()
    mill.Inlet = ribbon

    mill.solve_unit(time_grid=[0.0, 5.0, 10.0, 20.0, 25.0, 30.0, 40.0, 50.0])

    result = mill.result
    np.testing.assert_allclose(
        result.mass_frac[:, 0], [0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.2, 0.2],
        rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(result.mass_frac.sum(axis=1), 1.0,
                               rtol=ALGEBRAIC_RTOL)
    np.testing.assert_array_equal(
        np.isnan(result.d50),
        [True, False, False, True, True, True, False, True])
    # The stream of the final, idle time still has a composition.
    outlet = mill.Outlet
    assert outlet.mass_flow == 0.0 and outlet.size_distribution is None
    np.testing.assert_allclose(outlet.mass_frac[:2], [0.2, 0.8],
                               rtol=ALGEBRAIC_RTOL)
    # 0.5 * 20 s * 2 g/s of 30 % A and 0.5 * 20 s * 1 g/s of 20 % A.
    np.testing.assert_allclose(_delivered(outlet)[:2], [8.0e-3, 22.0e-3],
                               rtol=ALGEBRAIC_RTOL)

    # Reporting only the ribbon that flows works in the same way.
    late = _mill()
    late.Inlet = _staged_ribbon(path, [0.0, 2.0e-3],
                                [nothing, _powder_fractions(0.3)])
    late.solve_unit(time_grid=[10.0])
    assert late.result.mass_frac[0, 0] == pytest.approx(0.3,
                                                        rel=ALGEBRAIC_RTOL)


def test_flowing_ribbon_without_a_composition_is_refused(path):
    mill = _mill()
    with pytest.raises(PharmaPyValueError, match='sum to one'):
        mill.Inlet = _staged_ribbon(path, [1.0e-3, 2.0e-3],
                                    [[0.0] * 5, _powder_fractions(0.3)])
    assert mill.Inlet is None


def test_ribbon_that_never_flows_takes_the_composition_of_its_stream(path):
    nothing = [0.0] * 5
    mill = _mill()
    mill.Inlet = _staged_ribbon(path, [0.0, 0.0], [nothing, nothing])

    mill.solve_unit(runtime=10.0)

    np.testing.assert_allclose(
        mill.result.mass_frac,
        [_powder_fractions(RIBBON_API_FRACTION)] * 2, rtol=ALGEBRAIC_RTOL)
    assert mill.Outlet.mass_flow == 0.0

    # Nothing is left to build the outlet from when the stream states none
    # either.
    mill.Inlet.mass_frac = np.zeros(5)
    with pytest.raises(PharmaPyValueError, match='states no composition'):
        mill.solve_unit(runtime=10.0)
    assert mill.elapsed_time == 10.0


def test_granules_of_a_mill_are_not_milled_again(path):
    measured = BimodalWeibull(0.305, 468e-6, 978e-6, 2.66, 4.06)
    constant = _mill()
    constant.Inlet = _ribbon(path)
    constant.solve_unit(runtime=10.0)
    # The flow stops at the end, so the outlet has no final distribution,
    # but it carries the granules of the first 20 s.
    stopped = _mill()
    stopped.Inlet = _sampled_ribbon(path, flows=[2.0e-3, 4.0e-3, 0.0])
    stopped.solve_unit(runtime=30.0)
    assert stopped.Outlet.size_distribution is None
    assert np.isfinite(stopped.Outlet.y_inlet['d50'][0])
    # Granules without profiles.
    granules = _ribbon(path)
    granules.size_distribution = measured

    second = RibbonMill(measured)
    for inlet in (constant.Outlet, stopped.Outlet, granules):
        with pytest.raises(PharmaPyNonImplementedError,
                           match='size distribution'):
            second.Inlet = inlet
    assert second.Inlet is None


def test_solve_needs_an_inlet_and_valid_time_arguments(path):
    unfed = _mill()
    with pytest.raises(PharmaPySpecificationError, match='Inlet'):
        unfed.solve_unit(runtime=10.0)

    mill = _mill()
    mill.Inlet = _ribbon(path)
    with pytest.raises(PharmaPyValueError, match='exactly one'):
        mill.solve_unit()
    with pytest.raises(PharmaPyValueError, match='exactly one'):
        mill.solve_unit(runtime=5.0, time_grid=[0.0, 5.0])
    with pytest.raises(PharmaPyValueError, match='runtime'):
        mill.solve_unit(runtime=-1.0)
    mill.solve_unit(runtime=5.0)
    with pytest.raises(PharmaPyValueError, match='ribbon mill'):
        mill.solve_unit(time_grid=[0.0, 10.0])
    assert mill.elapsed_time == 5.0


def test_ribbon_must_be_known_from_the_elapsed_time_of_the_mill(path):
    late = _sampled_ribbon(path, times=[5.0, 10.0, 30.0])
    mill = _mill()
    mill.Inlet = late
    with pytest.raises(PharmaPySpecificationError, match='start at 5 s'):
        mill.solve_unit(runtime=20.0)
    assert mill.elapsed_time == 0.0 and not hasattr(mill, 'result')

    # A mill that has run past the last sample takes the ribbon as it is
    # then.
    mill.Inlet = _ribbon(path)
    mill.solve_unit(runtime=50.0)
    mill.Inlet = late
    time, _ = mill.solve_unit(runtime=10.0)
    np.testing.assert_array_equal(time, [50.0, 60.0])
    np.testing.assert_allclose(mill.result.ribbon_solid_fraction, 0.70,
                               rtol=ALGEBRAIC_RTOL)


@pytest.mark.parametrize('changes, error, message', [
    (dict(size_model='linear'), PharmaPyTypeError, 'str'),
    (dict(size_model=HAND_COEFFICIENTS), PharmaPyTypeError, 'ndarray'),
    (dict(mill_speed=None), PharmaPySpecificationError, 'mill_speed'),
    (dict(upper_screen=None, rotor_screen_gap=None),
     PharmaPySpecificationError, 'upper_screen.*rotor_screen_gap'),
    (dict(upper_screen=0.0), PharmaPyValueError, 'upper_screen'),
    (dict(lower_screen=-1.0e-3), PharmaPyValueError, 'lower_screen'),
    (dict(mill_speed=np.inf), PharmaPyValueError, 'mill_speed'),
    (dict(rotor_screen_gap='wide'), PharmaPyValueError, 'rotor_screen_gap'),
])
def test_invalid_mills_are_refused(changes, error, message):
    with pytest.raises(error, match=message):
        _mill(**changes)


def test_given_distribution_takes_no_settings_and_is_one_distribution():
    measured = BimodalWeibull(0.305, 468e-6, 978e-6, 2.66, 4.06)
    several = BimodalWeibull([0.305, 0.247], 468e-6, 978e-6, 2.66, 4.06)

    with pytest.raises(PharmaPySpecificationError, match='lower_screen'):
        RibbonMill(measured, lower_screen=LOWER_SCREEN)
    with pytest.raises(PharmaPyValueError, match='one distribution'):
        RibbonMill(several)

    mill = RibbonMill(measured)
    assert mill.size_model is measured
    assert (mill.upper_screen, mill.lower_screen, mill.mill_speed,
            mill.rotor_screen_gap) == (None,) * 4


def test_inlet_must_be_one_ribbon_stream(path, data_path):
    mill = _mill()
    powder = SolidPhase(path, mass=1.0, mass_frac=_powder_fractions(0.1))
    liquid = LiquidStream(path, mass_flow=1e-3,
                          mass_frac=[0.0, 0.0, 0.0, 0.0, 1.0])
    sizes = np.linspace(10.0, 200.0, 20)  # [um]
    sized = SolidStream(
        path, mass_frac=_powder_fractions(1.0),
        distrib=np.exp(-(sizes - 100.0) ** 2 / 800.0),  # [#/um/s]
        x_distrib=sizes, kv=0.5)
    sized.solid_fraction = HAND_SOLID_FRACTION
    # A stream with sample times and no profiles to read at them.
    sampled = _ribbon(path)
    sampled.time_upstream = np.array([0.0, 10.0])  # [s]
    negative = _ribbon(path)
    negative.mass_flow = -1e-3

    with pytest.raises(PharmaPyTypeError, match='SolidPhase'):
        mill.Inlet = powder
    with pytest.raises(PharmaPyTypeError, match='LiquidStream'):
        mill.Inlet = liquid
    with pytest.raises(PharmaPyTypeError, match='list'):
        mill.Inlet = [_ribbon(path)]
    with pytest.raises(PharmaPyNonImplementedError,
                       match='size distribution'):
        mill.Inlet = sized
    with pytest.raises(PharmaPyValueError, match='y_inlet'):
        mill.Inlet = sampled
    with pytest.raises(PharmaPyValueError, match='mass_flow'):
        mill.Inlet = negative
    assert mill.Inlet is None

    # A database with the four species A, B, C and solv.
    other_path = str(data_path['integration'] / 'pfr_test_pure_comp.json')
    other = SolidStream(other_path, mass_flow=RIBBON_FLOW,
                        mass_frac=[0.1, 0.9, 0.0, 0.0])
    other.solid_fraction = HAND_SOLID_FRACTION
    ribbon = _ribbon(path)
    mill.Inlet = ribbon
    with pytest.raises(PharmaPyValueError, match='keep the species'):
        mill.Inlet = other
    assert mill.Inlet is ribbon
    assert mill.name_species == ['A', 'B', 'C', 'D', 'solvent']


def test_regression_needs_the_solid_fraction_of_the_ribbon(path):
    mill = _mill()
    # The profiles of a ribbon in time are read, not its own attribute.
    profiles_without = _sampled_ribbon(path, solid_fractions=None)
    assert profiles_without.solid_fraction == 0.66

    with pytest.raises(PharmaPySpecificationError, match='solid_fraction'):
        mill.Inlet = _ribbon(path, solid_fraction=None)
    with pytest.raises(PharmaPySpecificationError, match='RollerCompactor'):
        mill.Inlet = profiles_without
    assert mill.Inlet is None


@pytest.mark.parametrize('solid_fraction', [
    1.2, -0.1, np.nan, 'dense', [0.6, 0.7]])
def test_solid_fraction_of_a_constant_ribbon_is_one_fraction(
        path, solid_fraction):
    mill = _mill()
    with pytest.raises(PharmaPyValueError, match='solid_fraction'):
        mill.Inlet = _ribbon(path, solid_fraction=solid_fraction)
    assert mill.Inlet is None


@pytest.mark.parametrize('solid_fractions', [
    [0.65, 0.75], [0.65, 1.01, 0.70], [0.65, np.inf, 0.70],
    [[0.65], [0.75], [0.70]], 0.7])
def test_solid_fraction_of_a_ribbon_in_time_has_one_value_per_sample(
        path, solid_fractions):
    # Also for a given distribution, which reports the solid fraction.
    for mill in (_mill(), RibbonMill(BimodalWeibull(*HAND_PARAMETERS))):
        ribbon = _sampled_ribbon(path)
        ribbon.y_inlet['solid_fraction'] = solid_fractions
        with pytest.raises(PharmaPyValueError, match='solid_fraction'):
            mill.Inlet = ribbon
        assert mill.Inlet is None
