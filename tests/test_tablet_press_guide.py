"""Execute the tablet press guide and check its numbers by hand.

Scope: ``doc/online_docs/examples/tablet_press.rst``. Its ``testcode``
directives run in document order in one namespace, and each one's printed
output must equal the ``testoutput`` that follows it. The page writes a
copy of the shipped property database to a temporary folder and removes
it. Runs on SciPy, without Assimulo, in about 4 s.
"""

import math
from pathlib import Path
import re
import textwrap

import numpy as np
import pytest

from PharmaPy.TabletPresses import TabletPress

from test_roller_compactor_feeds import _fed_mass
from test_tablet_compaction_law import CUP_DEPTH, DIE_DIAMETER, PARAMETERS
from test_tablet_filling_efficacy import SILICA_THESIS
from test_tablet_press_unit import (BULK_DENSITY, COMPRESSION_FORCE,
                                    HOPPER_AREA, IN_DIE_DENSITY,
                                    NUM_STATIONS, PRODUCTION, TABLET_DENSITY,
                                    TABLET_MASS, TENSILE_STRENGTH,
                                    TRUE_DENSITY_A, TRUE_DENSITY_B)

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / 'doc/online_docs/examples/tablet_press.rst'
BLENDER_PAGE = ROOT / 'doc/online_docs/examples/continuous_blender.rst'
INDEX = ROOT / 'doc/online_docs/examples/index.rst'
# Directives of the page: laws, press and hopper, overfed hopper, change of
# thickness, settings of PharmaPy 2.0, press fed by a blender.
NUM_BLOCKS = 6  # [-]

SECONDS_PER_MINUTE = 60.0  # [s/min], exact
SECONDS_PER_HOUR = 3600.0  # [s/h], exact

# Settings of the page: the dosing position of Table 1 of Shahab et al.
# (2026, Comput. Chem. Eng. 209:109593), and a turret speed inside the 25
# to 35 rev/min of the filling regression with the feed frame 15 rev/min
# above it. They are the settings of ``test_tablet_press_unit.py``, whose
# hand values are imported above.
DOSING_POSITION = 8.0e-3  # [m]
TURRET_SPEED = 30.0  # [rev/min]
FEED_FRAME_SPEED = 45.0  # [rev/min]
# Settings of Table 1 of Shahab et al. (2026), with the feed frame
# 15 rev/min above the turret.
PAPER_TURRET_SPEED = 20.0  # [rev/min]
PAPER_FEED_FRAME_SPEED = 35.0  # [rev/min]
API_FRACTION = 0.10  # [-]
LINE_FLOW = 10.0 / SECONDS_PER_HOUR  # [kg/s], 10 kg/h
HOPPER_HEIGHT = 0.65  # [m]
# Half of the hopper: 0.5 * 0.65 m * 31.67 cm**2 * 352 kg/m**3.
CHARGE_MASS = 0.3623048  # [kg]
LINE_TIMES = (0.0, 30.0, 60.0, 120.0, 300.0, 900.0)  # [s]

# Hand values, on a bore of 50.26548 mm**2 with punch cups of 8.317682
# mm**3 and a tablet of 156.8642 mg with 121.0393 mm**3 of solid:
#   2.5 mm  closed die 50.26548 * 2.5 + 2 * 8.317682 = 142.2991 mm**3,
#           relative density 121.0393 / 142.2991 = 0.8505977
#   4.0 mm  closed die 217.6973 mm**3, relative density 0.555998
THIN_IN_DIE_DENSITY = 0.8505977  # [-]
THIN_COMPRESSION_FORCE = 6907.034  # [N]
THIN_TABLET_DENSITY = 0.8057627  # [-]
THIN_TENSILE_STRENGTH = 5.030593e6  # [Pa]
PRECOMPRESSION_FORCE = 1838.250  # [N]
# At the settings of PharmaPy 2.0 the efficacy is 0.1289 * 35 / 20 + 1.9683
# - 1.0759 = 1.117975 and the tablet 1.117975 * 352 kg/m**3 * 410.4415
# mm**3; closed to 2.5 mm its relative density is 0.8758434.
PAPER_TABLET_MASS = 161.5199e-6  # [kg]
PAPER_THIN_COMPRESSION_FORCE = 7891.926  # [N]
PAPER_THIN_TENSILE_STRENGTH = 5.588722e6  # [Pa]
# Tablets that section 4.1 of Shahab et al. (2026) reports.
REPORTED_TABLET_MASS = 161.0e-6  # [kg]
REPORTED_COMPRESSION_FORCE = 8.0e3  # [N]
REPORTED_TENSILE_STRENGTH = 5.0e6  # [Pa]

# A few double roundings in products and sums.
ALGEBRAIC_RTOL = 1e-12  # [-]
# Hand values are carried with seven significant digits.
HAND_RTOL = 1e-6  # [-]
# The press solves at a relative tolerance of 1e-10; against closed forms
# and quadratures its tests miss by less than 1e-7.
SOLVE_RTOL = 1e-6  # [-]
# The page prints the time at which the hopper fills with six digits.
PRINTED_RTOL = 1e-5  # [-]


def _blocks(directive):
    """Extract the page's directives of one kind.

    Parameters
    ----------
    directive : str
        ``'testcode'`` or ``'testoutput'``.

    Returns
    -------
    tuple of str
        Dedented contents in document order, without trailing whitespace.
    """
    text = PAGE.read_text(encoding='utf-8').expandtabs()
    blocks = []
    for match in re.finditer(rf'^( *)\.\. {directive}::.*\n', text,
                             re.MULTILINE):
        indentation = len(match.group(1))
        lines = []
        for line in text[match.end():].splitlines():
            if line.strip() and len(line) - len(line.lstrip()) <= indentation:
                break
            lines.append(line.rstrip())
        blocks.append(textwrap.dedent('\n'.join(lines)).strip('\n'))
    return tuple(blocks)


def _compact(in_die_density):
    """Evaluate the compaction law of the page with the standard library.

    Parameters
    ----------
    in_die_density : float
        Relative density of the compact in the closed die [-].

    Returns
    -------
    dict
        ``pressure`` [Pa] from the equation of Kawakita and Luedde in its
        volume-reduction form, ``C = a * b * P / (1 + b * P)`` with
        ``C = 1 - critical_density / in_die_density``; ``force`` [N] on the
        bore of the die; ``tablet_density`` [-] after the elastic recovery
        and ``strength`` [Pa], Eqs. E.8 to E.10 of Shahab et al. (2026).
    """
    law = PARAMETERS
    reduction = 1.0 - law['critical_density'] / in_die_density  # [-]
    pressure = reduction / (law['kawakita_b']
                            * (law['kawakita_a'] - reduction))  # [Pa]
    recovery = law['recovery_at_full_density'] * (
        in_die_density - law['recovery_onset_density']) / (
            1.0 - law['recovery_onset_density'])  # [-]
    tablet_density = in_die_density * (1.0 - recovery)  # [-]
    onset = law['strength_onset_density']  # [-]
    strength = law['strength_at_full_density'] * (
        1.0 - (1.0 - tablet_density) / (1.0 - onset)
        * math.exp(tablet_density - onset))  # [Pa]

    return {'pressure': pressure,
            'force': pressure * math.pi * DIE_DIAMETER ** 2 / 4.0,
            'tablet_density': tablet_density, 'strength': strength}


def _tablet(thickness, turret_speed=TURRET_SPEED,
            feed_frame_speed=FEED_FRAME_SPEED, api_fraction=API_FRACTION):
    """Evaluate the tablets of the page with the standard library.

    Parameters
    ----------
    thickness : float
        Main compression thickness [m].
    turret_speed, feed_frame_speed : float, optional
        Speeds of the turret and of the feed frame [rev/min].
    api_fraction : float, optional
        Mass fraction of the API in the tablet [-], the rest excipient.

    Returns
    -------
    dict
        ``open_die`` [m**3], ``efficacy`` [-], ``tablet_mass`` [kg],
        ``production`` [kg/s], ``true_density`` [kg/m**3] with additive
        volumes and ``in_die_density`` [-], Eqs. E.1 to E.7 of Shahab et
        al. (2026) at a dosing position of 8 mm with the cup of a punch
        taken from the sphere it is cut from; and, where that density is
        at most 1, the entries of ``_compact`` at it.
    """
    bore = math.pi * DIE_DIAMETER ** 2 / 4.0  # [m**2]
    sphere_radius = ((DIE_DIAMETER / 2.0) ** 2 + CUP_DEPTH ** 2) / (
        2.0 * CUP_DEPTH)  # [m]
    cup = math.pi * CUP_DEPTH ** 2 * (3.0 * sphere_radius
                                      - CUP_DEPTH) / 3.0  # [m**3]
    fill_ratio = DOSING_POSITION / DIE_DIAMETER  # [-]
    efficacy = (SILICA_THESIS['speed_coefficient'] * feed_frame_speed
                / turret_speed
                + SILICA_THESIS['fill_coefficient'] * fill_ratio
                + SILICA_THESIS['fill_squared_coefficient']
                * fill_ratio ** 2)  # [-]
    open_die = bore * DOSING_POSITION + cup  # [m**3]
    tablet_mass = efficacy * BULK_DENSITY * open_die  # [kg]
    true_density = 1.0 / (api_fraction / TRUE_DENSITY_A
                          + (1.0 - api_fraction)
                          / TRUE_DENSITY_B)  # [kg/m**3]
    in_die_density = tablet_mass / (true_density * (bore * thickness
                                                    + 2.0 * cup))  # [-]

    tablet = {'open_die': open_die, 'efficacy': efficacy,
              'tablet_mass': tablet_mass,
              'production': (tablet_mass * NUM_STATIONS * turret_speed
                             / SECONDS_PER_MINUTE),
              'true_density': true_density,
              'in_die_density': in_die_density}
    if in_die_density <= 1.0:
        tablet.update(_compact(in_die_density))

    return tablet


@pytest.fixture(scope='module')
def page_run():
    """Run the page once, keeping what each block printed.

    Yields
    ------
    tuple
        The namespace after the last block, and the printed text per block.

    Notes
    -----
    The last block of the page removes its copy of the database. The
    fixture removes it only after the tests of this module, so that they
    see what the page left, and also when a block fails.
    """
    namespace = {'__name__': '__tablet_press_guide_page__'}
    printed = []
    try:
        for source in _blocks('testcode'):
            lines = []
            namespace['print'] = lambda *values: lines.append(
                ' '.join(str(value) for value in values))
            exec(compile(source, f'{PAGE.name}:testcode', 'exec'), namespace)
            printed.append('\n'.join(lines))
        yield namespace, printed
    finally:
        if 'database_folder' in namespace:
            namespace['database_folder'].cleanup()


def test_page_has_matching_code_and_output_blocks():
    assert len(_blocks('testcode')) == len(_blocks('testoutput')) == NUM_BLOCKS


def test_every_block_prints_what_the_page_shows(page_run):
    _, printed = page_run
    assert list(printed) == list(_blocks('testoutput'))


def test_hand_evaluation_agrees_with_the_hand_values():
    """Anchor the evaluation that the tests below compare the page with."""
    nominal = _tablet(3.0e-3)
    thin = _tablet(2.5e-3)
    paper = _tablet(2.5e-3, PAPER_TURRET_SPEED, PAPER_FEED_FRAME_SPEED)
    for value, expected in (
            (nominal['tablet_mass'], TABLET_MASS),
            (nominal['production'], PRODUCTION),
            (nominal['in_die_density'], IN_DIE_DENSITY),
            (nominal['force'], COMPRESSION_FORCE),
            (nominal['tablet_density'], TABLET_DENSITY),
            (nominal['strength'], TENSILE_STRENGTH),
            (thin['in_die_density'], THIN_IN_DIE_DENSITY),
            (thin['force'], THIN_COMPRESSION_FORCE),
            (thin['tablet_density'], THIN_TABLET_DENSITY),
            (thin['strength'], THIN_TENSILE_STRENGTH),
            (_tablet(4.0e-3)['force'], PRECOMPRESSION_FORCE),
            (paper['tablet_mass'], PAPER_TABLET_MASS),
            (paper['force'], PAPER_THIN_COMPRESSION_FORCE),
            (paper['strength'], PAPER_THIN_TENSILE_STRENGTH)):
        assert value == pytest.approx(expected, rel=HAND_RTOL)
    assert 0.5 * HOPPER_HEIGHT * HOPPER_AREA * BULK_DENSITY == pytest.approx(
        CHARGE_MASS, rel=HAND_RTOL)


def test_parts_carry_the_published_parameters(page_run):
    namespace, printed = page_run
    tooling = namespace['tooling']
    filling = namespace['filling']
    compaction = namespace['compaction']
    assert tooling.die_diameter == pytest.approx(DIE_DIAMETER,
                                                 rel=ALGEBRAIC_RTOL)
    assert tooling.cup_depth == pytest.approx(CUP_DEPTH, rel=ALGEBRAIC_RTOL)
    for name, expected in PARAMETERS.items():
        assert getattr(compaction, name) == pytest.approx(
            expected, rel=ALGEBRAIC_RTOL), name
    for name, expected in SILICA_THESIS.items():
        assert getattr(filling, name) == pytest.approx(
            expected, rel=ALGEBRAIC_RTOL), name
    assert filling.intercept == 0.0

    nominal = _tablet(3.0e-3)
    lines = printed[0].splitlines()
    assert lines[0] == (f"open die {1e9 * nominal['open_die']:.1f} mm3, "
                        f"filling efficacy {nominal['efficacy']:.2f}")
    assert len(lines) == 4
    for line, in_die_density in zip(lines[1:], (0.70, 0.80, 0.90)):
        compact = _compact(in_die_density)
        assert line == (
            f"in-die density {in_die_density:.2f}: "
            f"{compact['pressure'] / 1e6:.0f} MPa, "
            f"{compact['force'] / 1e3:.2f} kN, "
            f"tablet density {compact['tablet_density']:.3f}, "
            f"strength {compact['strength'] / 1e6:.2f} MPa")


def test_balanced_press_makes_the_hand_tablets(page_run):
    namespace, printed = page_run
    assert namespace['production'] == pytest.approx(PRODUCTION,
                                                    rel=HAND_RTOL)
    assert namespace['CHARGE_MASS'] == pytest.approx(CHARGE_MASS,
                                                     rel=HAND_RTOL)
    settings = namespace['SETTINGS']
    assert settings['num_stations'] == NUM_STATIONS
    for name, expected in (
            ('hopper_area', HOPPER_AREA), ('hopper_height', HOPPER_HEIGHT),
            ('dosing_position', DOSING_POSITION),
            ('main_compression_thickness', 3.0e-3),
            ('turret_speed', TURRET_SPEED / SECONDS_PER_MINUTE),
            ('feed_frame_speed', FEED_FRAME_SPEED / SECONDS_PER_MINUTE),
            ('bulk_density', BULK_DENSITY)):
        assert settings[name] == pytest.approx(expected,
                                               rel=ALGEBRAIC_RTOL), name

    nominal = _tablet(3.0e-3)
    precompression = _tablet(4.0e-3)
    assert printed[1].splitlines() == [
        f"tablet {1e6 * nominal['tablet_mass']:.1f} mg, "
        f"production {SECONDS_PER_HOUR * nominal['production']:.2f} kg/h",
        f"true density {nominal['true_density']:.0f} kg/m3",
        # The feed equals the production: half of the height stays.
        f"hopper level {0.5 * HOPPER_HEIGHT:.3f} m",
        f"in-die density {nominal['in_die_density']:.3f}, "
        f"pre-compression {precompression['force'] / 1e3:.2f} kN, "
        f"main compression {nominal['force'] / 1e3:.2f} kN",
        f"tablet density {nominal['tablet_density']:.3f}, "
        f"strength {nominal['strength'] / 1e6:.2f} MPa"]


def test_overfed_hopper_fills_at_the_hand_time(page_run):
    namespace, printed = page_run
    lines = printed[2].splitlines()
    # The free half of the hopper takes the feed less the tablets.
    filling_time = CHARGE_MASS / (LINE_FLOW - PRODUCTION)  # [s]
    reported = re.fullmatch(
        r'The hopper fills above its height of 0\.65 m at ([\d.]+) s',
        lines[0])
    assert float(reported.group(1)) == pytest.approx(filling_time,
                                                     rel=PRINTED_RTOL)
    # The solve of 600 s was refused and left the press as it was.
    assert filling_time < 600.0
    overfed = namespace['overfed']
    assert overfed.elapsed_time == 0.0
    assert not hasattr(overfed, 'result')
    assert overfed.hopper_mass.sum() == pytest.approx(CHARGE_MASS,
                                                      rel=HAND_RTOL)

    balancing_speed = TURRET_SPEED * LINE_FLOW / PRODUCTION  # [rev/min]
    assert (SECONDS_PER_MINUTE * namespace['balancing_speed']
            == pytest.approx(balancing_speed, rel=HAND_RTOL))
    assert lines[1] == f'{balancing_speed:.1f} rpm would press 10 kg/h'
    # Faster than the tablets behind the regression, and not refused at the
    # speed ratio of the page, as the page states.
    assert balancing_speed > 35.0
    balanced = TabletPress(
        namespace['tooling'], namespace['filling'], namespace['compaction'],
        **dict(namespace['SETTINGS'],
               turret_speed=namespace['balancing_speed'],
               feed_frame_speed=(FEED_FRAME_SPEED / TURRET_SPEED
                                 * namespace['balancing_speed'])))
    assert balanced.production_rate == pytest.approx(LINE_FLOW,
                                                     rel=ALGEBRAIC_RTOL)


def test_thinner_tablets_are_denser_and_stronger(page_run):
    namespace, printed = page_run
    press = namespace['press']
    result = press.result
    # The last solve that was not refused: 300 s at 2.5 mm.
    assert result.time[0] == 900.0
    assert result.time[-1] == press.elapsed_time == 1200.0
    assert press.main_compression_thickness == pytest.approx(
        2.5e-3, rel=ALGEBRAIC_RTOL)
    for name, expected in (
            ('in_die_density', THIN_IN_DIE_DENSITY),
            ('compression_force', THIN_COMPRESSION_FORCE),
            ('tablet_density', THIN_TABLET_DENSITY),
            ('tensile_strength', THIN_TENSILE_STRENGTH)):
        np.testing.assert_allclose(getattr(result, name), expected,
                                   rtol=HAND_RTOL, err_msg=name)
    np.testing.assert_allclose(result.tablet_mass, TABLET_MASS,
                               rtol=HAND_RTOL)
    # The feed equals the production through the three solves.
    np.testing.assert_allclose(result.hopper_mass.sum(axis=1), CHARGE_MASS,
                               rtol=SOLVE_RTOL)

    lines = printed[3].splitlines()
    forces = []  # [N]
    for line, thickness_mm in zip(lines, (2.75, 2.5)):
        tablet = _tablet(thickness_mm * 1e-3)
        forces.append(tablet['force'])
        assert line == (
            f"{thickness_mm:.2f} mm: "
            f"in-die density {tablet['in_die_density']:.3f}, "
            f"{tablet['force'] / 1e3:.2f} kN, "
            f"tablet density {tablet['tablet_density']:.3f}, "
            f"strength {tablet['strength'] / 1e6:.2f} MPa")
    assert COMPRESSION_FORCE < forces[0] < forces[1]

    denser_than_solid = _tablet(2.0e-3)['in_die_density']  # [-]
    assert denser_than_solid > 1.0
    assert lines[2].startswith("2.00 mm: 'relative_density'")
    assert f'got {denser_than_solid:.4g}' in lines[2]
    assert lines[3] == 'press at 1200 s'


def test_paper_settings_are_refused_then_extrapolated(page_run):
    namespace, printed = page_run
    lines = printed[4].splitlines()
    speed_ratio = PAPER_FEED_FRAME_SPEED / PAPER_TURRET_SPEED  # [-]
    assert speed_ratio > SILICA_THESIS['speed_ratio_range'][1]
    assert lines[0].startswith(f"'speed_ratio' is {speed_ratio:g} [-]")

    paper_press = namespace['paper_press']
    assert paper_press.tablet_mass == pytest.approx(PAPER_TABLET_MASS,
                                                    rel=HAND_RTOL)
    assert lines[1] == f'tablet {1e6 * PAPER_TABLET_MASS:.1f} mg'
    tablets = {}
    for line, thickness_mm in zip(lines[2:], (3.0, 2.5)):
        tablet = _tablet(thickness_mm * 1e-3, PAPER_TURRET_SPEED,
                         PAPER_FEED_FRAME_SPEED)
        tablets[thickness_mm] = tablet
        assert line == (f"{thickness_mm:.1f} mm: "
                        f"{tablet['force'] / 1e3:.1f} kN, "
                        f"{tablet['strength'] / 1e6:.1f} MPa")
    # The solves of zero duration did not advance the press.
    assert paper_press.elapsed_time == 0.0
    result = paper_press.result
    assert result.compression_force[-1] == pytest.approx(
        PAPER_THIN_COMPRESSION_FORCE, rel=HAND_RTOL)
    assert result.tensile_strength[-1] == pytest.approx(
        PAPER_THIN_TENSILE_STRENGTH, rel=HAND_RTOL)

    # What the page states of the reported tablets: the weight agrees, the
    # force and the strength at the stated 3 mm are little more than half
    # of the reported ones, and those at 2.5 mm come close to them.
    assert abs(PAPER_TABLET_MASS - REPORTED_TABLET_MASS) < 1.0e-6
    for name, reported in (('force', REPORTED_COMPRESSION_FORCE),
                           ('strength', REPORTED_TENSILE_STRENGTH)):
        assert (abs(tablets[2.5][name] - reported)
                < 0.3 * abs(tablets[3.0][name] - reported)), name
        assert 0.5 < tablets[3.0][name] / reported < 0.6, name


def test_line_hopper_takes_the_blend_less_the_tablets(page_run):
    namespace, printed = page_run
    blend = namespace['blender'].Outlet
    blend_flow = (blend.y_inlet['mass_flow'][:, np.newaxis]
                  * blend.y_inlet['mass_frac'])  # [kg/s]
    tablets = namespace['tablets']
    assert tablets is namespace['line'].result
    np.testing.assert_array_equal(tablets.time, LINE_TIMES)
    # The feeders are set to the production. The blend reached it within
    # 8e-5 at the end of the page's run (23 Dec 2026).
    assert blend.y_inlet['mass_flow'][-1] == pytest.approx(PRODUCTION,
                                                           rel=1e-3)

    content = tablets.hopper_mass.sum(axis=1)  # [kg]
    for row, end in enumerate(LINE_TIMES):
        fed = _fed_mass(blend.time_upstream, blend_flow, 0.0, end)  # [kg]
        assert content[row] == pytest.approx(
            CHARGE_MASS + fed.sum() - PRODUCTION * end, rel=SOLVE_RTOL), end
    # The charge supplies the tablets until the blend arrives.
    assert np.all(np.diff(content) < 0)
    assert 0.31 < content[-1] < 0.32

    # The first blend is richer in API; the hopper shows it as 10.6 % at
    # most among the reported times, and the tablets return to the feeds.
    api_fraction = tablets.mass_frac[:, 0]  # [-]
    assert api_fraction[0] == pytest.approx(API_FRACTION,
                                            rel=ALGEBRAIC_RTOL)
    assert api_fraction.argmax() == 2
    assert 0.105 < api_fraction.max() < 0.107
    assert abs(api_fraction[-1] - API_FRACTION) < 2e-4
    # A tablet that is richer in API is less dense relative to its solid.
    for row, fraction in enumerate(api_fraction):
        tablet = _tablet(3.0e-3, api_fraction=fraction)
        assert tablets.in_die_density[row] == pytest.approx(
            tablet['in_die_density'], rel=SOLVE_RTOL)
        assert tablets.compression_force[row] == pytest.approx(
            tablet['force'], rel=SOLVE_RTOL)
    assert tablets.compression_force.argmin() == api_fraction.argmax()

    lines = printed[5].splitlines()
    assert len(lines) == len(LINE_TIMES) - 1
    for row, line in enumerate(lines, start=1):
        assert line == (f'{LINE_TIMES[row]:.0f} s: '
                        f'hopper {1e3 * content[row]:.0f} g, '
                        f'tablets with {100 * api_fraction[row]:.2f} % API, '
                        f'{tablets.compression_force[row]:.0f} N')


def test_page_removes_its_copy_of_the_database(page_run):
    namespace, _ = page_run
    assert Path(namespace['shipped_data']).is_file()
    assert not Path(namespace['path_data']).exists()
    assert not Path(namespace['database_folder'].name).exists()


def test_page_states_that_its_values_are_not_fitted():
    text = re.sub(r'\s+', ' ', PAGE.read_text(encoding='utf-8'))
    assert '**not fitted**' in text


def test_pages_are_linked():
    assert 'tablet_press' in INDEX.read_text(encoding='utf-8').split()
    assert ':doc:`tablet_press`' in BLENDER_PAGE.read_text(encoding='utf-8')
    page = PAGE.read_text(encoding='utf-8')
    assert ':doc:`continuous_blender`' in page
    assert ':doc:`loss_in_weight_feeder`' in page
