"""``LossInWeightFeeder`` as a source unit of a ``SimulationExec`` flowsheet.

The excipient feeder of Shahab et al. (2026) is solved through
``SolveFlowsheet`` and through its own ``solve_unit``, and the flowsheet
reports are checked against the feeder's states: the raw material table
(charge and refills), the stream table and the processing time. The powder
is a two-species charge on the shipped five-species database
(tests/Flowsheet/data), whose solid densities and molar masses give the
hand values. Runs on SciPy, without Assimulo, in well under a second per
test.
"""

import numpy as np
import pytest

from PharmaPy.CheckModule import check_modeling_objects
from PharmaPy.Errors import PharmaPyNonImplementedError
from PharmaPy.Feeders import FeedFactor, LossInWeightFeeder
from PharmaPy.Phases import SolidPhase
from PharmaPy.SimExec import SimulationExec
from PharmaPy.Streams import SolidStream

pytestmark = pytest.mark.unit

SECONDS_PER_HOUR = 3600.0  # [s/h], exact
# A few double roundings in products and sums.
ALGEBRAIC_RTOL = 1e-12  # [-]

# Powder charge: unequal fractions of species A and B of the database.
CHARGE_FRACTIONS = [0.1, 0.9, 0.0, 0.0, 0.0]  # [-], mass fractions
CHARGE_MASS = 5.0  # [kg]
# Database values of the two species of the charge.
SOLID_DENSITY_A = 1230.0  # [kg/m**3]
SOLID_DENSITY_B = 864.7  # [kg/m**3]
MOLAR_MASS_A = 0.100  # [kg/mol]
MOLAR_MASS_B = 0.050  # [kg/mol]
# Ideal mixing of the solid volumes of the two species.
CHARGE_DENSITY = 1.0 / (0.1 / SOLID_DENSITY_A
                        + 0.9 / SOLID_DENSITY_B)  # [kg/m**3]

# Excipient feeder of Shahab et al. (2026): Table A.5 in SI with the
# densities in the order of the authors' implementation, that
# implementation's controller gains in SI, the refill of the paper between
# 2.5 and 4.5 kg, and an assumed refill flow that takes about 10 s.
SCREW_PITCH_VOLUME = 1.5e-6  # [m**3/rev]
DENSITY_UNSTRESSED = 330.0  # [kg/m**3]
DENSITY_SATURATED = 400.0  # [kg/m**3]
DENSITY_CONSTANT = 200.0  # [Pa]
HOPPER_AREA = 0.07  # [m**2]
SETPOINT = 9.0 / SECONDS_PER_HOUR  # [kg/s], 9 kg/h
API_SETPOINT = 1.0 / SECONDS_PER_HOUR  # [kg/s], 1 kg/h
PROPORTIONAL_GAIN = 180.0  # [rev/kg]
INTEGRAL_GAIN = 300.0  # [rev/(kg s)]
START_MASS = 2.5  # [kg]
STOP_MASS = 4.5  # [kg]
REFILL_FLOW = 0.2  # [kg/s]
# The first refill of the 9 kg/h feeder runs from 1006 s to 1016 s.
RUNTIME = 1100.0  # [s]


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


def _feeder(path, setpoint=SETPOINT, refill=True):
    """Build a charged feeder of Shahab et al. (2026).

    Parameters
    ----------
    path : str
        Property database.
    setpoint : float, optional
        Mass-flow setpoint [kg/s].
    refill : bool, optional
        Whether the hopper is refilled between 2.5 and 4.5 kg.

    Returns
    -------
    LossInWeightFeeder
        Feeder with the vertical-stress feed factor of Table A.5 and a
        5 kg charge.
    """
    law = FeedFactor.from_vertical_stress(
        screw_pitch_volume=SCREW_PITCH_VOLUME,
        density_unstressed=DENSITY_UNSTRESSED,
        density_saturated=DENSITY_SATURATED,
        density_constant=DENSITY_CONSTANT, hopper_area=HOPPER_AREA)
    settings = {}
    if refill:
        settings = dict(refill_start_mass=START_MASS,
                        refill_stop_mass=STOP_MASS,
                        refill_mass_flow=REFILL_FLOW)
    feeder = LossInWeightFeeder(law, setpoint, PROPORTIONAL_GAIN,
                                INTEGRAL_GAIN, **settings)
    feeder.Phases = SolidPhase(path, mass=CHARGE_MASS,
                               mass_frac=CHARGE_FRACTIONS)

    return feeder


def _solved_flowsheet(path, runtime=RUNTIME, **feeder_settings):
    """Solve a flowsheet whose only unit is a feeder.

    Parameters
    ----------
    path : str
        Property database.
    runtime : float, optional
        Duration of the solve [s].
    **feeder_settings
        Arguments of ``_feeder``, in their units.

    Returns
    -------
    SimulationExec
        Solved flowsheet with the feeder as ``F01``.
    """
    flowsheet = SimulationExec(path, flowsheet={'F01': []})
    flowsheet.F01 = _feeder(path, **feeder_settings)
    flowsheet.SolveFlowsheet(kwargs_run={'F01': {'runtime': runtime}},
                             verbose=False)

    return flowsheet


def test_flowsheet_solves_the_feeder_as_solve_unit_does(path, recwarn):
    alone = _feeder(path)
    alone.solve_unit(runtime=RUNTIME)

    flowsheet = _solved_flowsheet(path)

    # The feeder has no inlet stream, and none is reported as missing.
    assert not [warning for warning in recwarn
                if 'not detected' in str(warning.message)]
    feeder = flowsheet.F01
    assert feeder.elapsed_time == RUNTIME
    for name in ('time', 'mass', 'refilled_mass', 'mass_flow'):
        np.testing.assert_array_equal(getattr(feeder.result, name),
                                      getattr(alone.result, name))
    assert feeder.refilled_mass > STOP_MASS - START_MASS
    assert flowsheet.time_processing == {'F01': RUNTIME}
    summary = repr(flowsheet.result)
    assert 'F01' in summary and 'LossInWeightFeeder' in summary


def test_raw_materials_count_the_charge_and_the_refills(path):
    flowsheet = _solved_flowsheet(path)
    feeder = flowsheet.F01

    raw = flowsheet.GetRawMaterials()

    assert list(raw.index.get_level_values(1)) == ['Inlet_0',
                                                   'Initial_holdup']
    refill = raw.xs('Inlet_0', level=1).iloc[0]
    charge = raw.xs('Initial_holdup', level=1).iloc[0]
    assert charge['mass'] == CHARGE_MASS
    assert charge['mass_A'] == pytest.approx(0.5, rel=ALGEBRAIC_RTOL)
    assert charge['mass_B'] == pytest.approx(4.5, rel=ALGEBRAIC_RTOL)
    assert refill['mass'] == feeder.refilled_mass
    assert refill['mass_A'] == pytest.approx(0.1 * feeder.refilled_mass,
                                             rel=ALGEBRAIC_RTOL)
    assert refill['mass_B'] == pytest.approx(0.9 * feeder.refilled_mass,
                                             rel=ALGEBRAIC_RTOL)
    # What entered is in the hopper or was delivered: 2.75 kg at 9 kg/h
    # for 1100 s, less under 20 g not delivered during start-up.
    delivered = raw['mass'].sum() - feeder.Solid_1.mass  # [kg]
    assert 2.73 < delivered < 2.75

    moles = flowsheet.GetRawMaterials(basis='mole')
    charge_moles = moles.xs('Initial_holdup', level=1).iloc[0]
    assert charge_moles['moles_A'] == pytest.approx(0.5 / MOLAR_MASS_A,
                                                    rel=ALGEBRAIC_RTOL)
    assert charge_moles['moles_B'] == pytest.approx(4.5 / MOLAR_MASS_B,
                                                    rel=ALGEBRAIC_RTOL)

    detail = flowsheet.GetRawMaterials(totals=False)
    volumes = detail['vol'].to_numpy()  # [m**3], refill and charge
    np.testing.assert_allclose(
        volumes, np.array([feeder.refilled_mass, CHARGE_MASS])
        / CHARGE_DENSITY, rtol=ALGEBRAIC_RTOL)


@pytest.mark.parametrize('settings, runtime', [
    ({'refill': False}, 600.0),
    # With refill settings, before the hopper has fallen to 2.5 kg.
    ({'refill': True}, 600.0),
])
def test_raw_materials_are_the_charge_before_any_refill(path, settings,
                                                        runtime):
    flowsheet = _solved_flowsheet(path, runtime=runtime, **settings)

    raw = flowsheet.GetRawMaterials()

    assert flowsheet.F01.Inlet is None
    assert list(raw.index.get_level_values(1)) == ['Initial_holdup']
    assert raw['mass'].iloc[0] == CHARGE_MASS


def test_charge_snapshot_keeps_the_charged_mass(path):
    feeder = _feeder(path)
    charged = feeder.Solid_1

    feeder.solve_unit(runtime=RUNTIME)

    snapshot = feeder.__original_phase__
    assert snapshot is not charged
    assert charged.mass < CHARGE_MASS
    assert snapshot.mass == CHARGE_MASS
    assert snapshot.vol == pytest.approx(CHARGE_MASS / CHARGE_DENSITY,
                                         rel=ALGEBRAIC_RTOL)


def test_refill_powder_is_an_amount_of_the_charge(path):
    feeder = _feeder(path)
    assert feeder.Inlet is None

    feeder.solve_unit(runtime=RUNTIME)

    refill = feeder.Inlet
    assert isinstance(refill, SolidPhase)
    assert not isinstance(refill, SolidStream)
    assert refill.mass == feeder.refilled_mass
    np.testing.assert_allclose(refill.mass_frac[:2], [0.1, 0.9],
                               rtol=ALGEBRAIC_RTOL)
    assert refill.y_upstream is None


def test_stream_table_reports_the_outlet(path):
    flowsheet = _solved_flowsheet(path)
    feeder = flowsheet.F01

    table = flowsheet.result.GetStreamTable()

    outlet = table.xs('Outlet', level=1).iloc[0]
    final_flow = feeder.result.mass_flow[-1]  # [kg/s]
    assert outlet['mass_flow'] == final_flow
    assert outlet['vol_flow'] == pytest.approx(final_flow / CHARGE_DENSITY,
                                               rel=ALGEBRAIC_RTOL)
    assert outlet['mass_frac_A'] == pytest.approx(0.1, rel=ALGEBRAIC_RTOL)
    assert outlet['mass_frac_B'] == pytest.approx(0.9, rel=ALGEBRAIC_RTOL)


def test_labor_report_counts_a_continuous_solids_unit(path):
    flowsheet = _solved_flowsheet(path)

    labor = flowsheet.GetLabor()

    # SimulationExec staffs a continuous unit that handles solids with two
    # operators, and a batch one with three.
    assert labor.loc['F01', 'has_solids'] == 1
    assert labor.loc['F01', 'is_batch'] == 0
    assert labor.loc['F01', 'num_workers'] == 2


def test_two_feeders_run_side_by_side(path):
    """The excipient and API feeders of Shahab et al. (2026), unconnected."""
    flowsheet = SimulationExec(path, flowsheet={'F01': [], 'F02': []})
    flowsheet.F01 = _feeder(path)
    flowsheet.F02 = _feeder(path, setpoint=API_SETPOINT)

    flowsheet.SolveFlowsheet(kwargs_run={'F01': {'runtime': RUNTIME},
                                         'F02': {'runtime': RUNTIME}},
                             verbose=False)

    assert flowsheet.F01.result.mass_flow[-1] == pytest.approx(SETPOINT,
                                                               rel=1e-3)
    assert flowsheet.F02.result.mass_flow[-1] == pytest.approx(API_SETPOINT,
                                                               rel=1e-3)
    # The 1 kg/h feeder has delivered 0.3 kg and is not yet refilled.
    assert flowsheet.F02.Inlet is None
    raw = flowsheet.GetRawMaterials()
    assert [key[:2] for key in raw.index] == [
        ('F01', 'Inlet_0'), ('F01', 'Initial_holdup'),
        ('F02', 'Initial_holdup')]


def test_inlet_stream_is_refused(path):
    feeder = _feeder(path)
    stream = SolidStream(path, mass_flow=SETPOINT,
                         mass_frac=CHARGE_FRACTIONS)

    with pytest.raises(PharmaPyNonImplementedError,
                       match='LossInWeightFeeder takes no inlet stream: '
                             '.* got SolidStream'):
        feeder.Inlet = stream

    assert feeder.Inlet is None


def test_missing_charge_is_reported_by_the_modeling_check():
    law = FeedFactor(saturated=6.0e-4, minimum=4.4e-4, decay=0.8)
    feeder = LossInWeightFeeder(law, SETPOINT, PROPORTIONAL_GAIN,
                                INTEGRAL_GAIN)

    with pytest.warns(UserWarning, match='not detected') as caught:
        check_modeling_objects(feeder, 'F01')

    message = str(caught[0].message)
    assert 'Phases' in message
    assert 'Inlet' not in message
