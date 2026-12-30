Tablet press
============

``TabletPress`` makes tablets from a powder blend: a rotary press fills a die
with powder, closes it between two punches and ejects the tablet. The model
follows the tablet press of Shahab et al. (2026, Appendix E): a filling
efficacy gives the weight of the tablet (Bachawala et al., 2025), the equation
of Kawakita and Lüdde (1971) the force on the punches, and the laws of
Gonzalez (2019) and of Kuentz and Leuenberger (2000) the elastic recovery and
the tensile strength of the tablet, below a well-mixed hopper (Huang, 2023).

.. important::

   The parameters on this page are those of Shahab et al. (2026, Table E.8),
   for a Natoli NP-400 press with D-type tooling of 8 mm and blends of 10 %
   acetaminophen in microcrystalline cellulose (Huang, 2023; Shahab et al.,
   2025). The filling efficacy is the regression of Bachawala (2024, Table
   4.17) on such blends with colloidal silica, at dosing positions of 7 to
   11 mm and turret speeds of 25 to 35 rpm with the feed frame 15 rpm
   faster. They are **not fitted** to your powder or your press, and the
   efficacy is not used outside the dosing positions and the speed ratios
   of those tablets: regress the laws from tablets of your own before you
   rely on the numbers.

Model
-----

The feed frame fills the open die, of diameter :math:`d`, down to the lower
punch at the dosing position :math:`H_{fill}`. The tablet weighs the bulk
density :math:`\rho_b` of the powder times the volume of the open die, times a
filling efficacy that is regressed on the ratio of the feed frame speed
:math:`n_F` to the turret speed :math:`n_T` and on :math:`H_{fill} / d`
(Bachawala et al., 2025, Eq. 4; Shahab et al., 2026, Eqs. E.2 and E.4):

.. math::

   W = \left[ \varphi_0 + \varphi_1 \frac{n_F}{n_T}
   + \varphi_2 \frac{H_{fill}}{d}
   + \varphi_3 \left( \frac{H_{fill}}{d} \right)^2 \right]
   \rho_b \left( \frac{\pi d^2}{4} H_{fill} + V_{cup} \right),

with :math:`V_{cup} = \pi h \, (3 d^2 / 4 + h^2) / 6` the volume of the concave
face of a punch of cup depth :math:`h`. A turret of :math:`N_{stat}` stations
makes :math:`N_{stat} \, n_T` tablets per unit of time, and a well-mixed hopper
above the feed frame takes the difference from the feed. With :math:`m_i` the
mass of species :math:`i` in the hopper, :math:`F_{in,i}` its feed and
:math:`A_{hopper}` the cross-section of the hopper (Huang, 2023, Eqs. 3.16 and
3.17),

.. math::

   \dot m_{tab} = W \, N_{stat} \, n_T, \qquad
   \frac{dm_i}{dt} = F_{in,i} - \dot m_{tab} \frac{m_i}{\sum_j m_j}, \qquad
   h_{hopper} = \frac{\sum_j m_j}{\rho_b A_{hopper}}.

The punches close the die to the main compression thickness
:math:`M_{thick}`, which sets the relative density of the compact from the
true density :math:`\rho_t` of the powder. The punches then bear the pressure
of the equation of Kawakita and Lüdde (1971), with the parameters :math:`a`
and :math:`b` and the relative density :math:`\rho_c` at which the powder
starts to bear pressure (Shahab et al., 2026, Eqs. E.5 to E.7):

.. math::

   \rho_{die} = \frac{W}{\rho_t \left( \dfrac{\pi d^2}{4} M_{thick}
   + 2 V_{cup} \right)}, \qquad
   F_{main} = \frac{\pi d^2}{4} \,
   \frac{\rho_{die} - \rho_c}{b \left[ \rho_c - (1 - a) \rho_{die} \right]}.

The tablet expands when it leaves the die, and its tensile strength follows
from its relative density after that recovery (Eqs. E.8 to E.10):

.. math::

   \varepsilon_p = \varepsilon_0
   \frac{\rho_{die} - \rho_{c,\varepsilon}}{1 - \rho_{c,\varepsilon}}, \qquad
   \rho_{tab} = \rho_{die} (1 - \varepsilon_p), \qquad
   \sigma_T = \sigma_0 \left[ 1 - \frac{1 - \rho_{tab}}{1 - \rho_{c,\sigma}}
   e^{\rho_{tab} - \rho_{c,\sigma}} \right].

The force, the recovery and the strength are zero below their onset densities
:math:`\rho_c`, :math:`\rho_{c,\varepsilon}` and :math:`\rho_{c,\sigma}`. A
tablet has the composition of the hopper.

Die, filling and compaction
---------------------------

``DieTooling`` holds the die and the punches, ``FillingEfficacy`` the
regression of the tablet weight with the ranges of the two ratios behind it,
and ``TabletCompaction`` the compaction law. All take SI units, and none of
their parameters has a default except a flat punch face and a regression
without intercept. The blocks of this page run in order and share their names.
They run on SciPy, so they do not need Assimulo.

.. testcode::

   import json
   from pathlib import Path
   import tempfile

   import numpy as np

   from PharmaPy.Blenders import AxialRate, ContinuousBlender
   from PharmaPy.Errors import PharmaPyValueError
   from PharmaPy.Feeders import FeedFactor, LossInWeightFeeder
   from PharmaPy.Phases import SolidPhase
   from PharmaPy.Streams import SolidStream
   from PharmaPy.TabletPresses import (DieTooling, FillingEfficacy,
                                       TabletCompaction, TabletPress)

   for repository_root in (Path.cwd(), *Path.cwd().parents):
       shipped_data = repository_root / "tests" / "Flowsheet" / "data" / "compound_database.json"
       if shipped_data.is_file():
           break
   else:
       raise FileNotFoundError("Run this guide inside the PharmaPy checkout.")

   METRE_PER_MILLIMETRE = 1.0e-3  # [m/mm]
   CUBIC_MILLIMETRE_PER_CUBIC_METRE = 1.0e9  # [mm**3/m**3]
   MILLIGRAM_PER_KILOGRAM = 1.0e6  # [mg/kg]
   GRAM_PER_KILOGRAM = 1.0e3  # [g/kg]
   NEWTON_PER_KILONEWTON = 1.0e3  # [N/kN]
   PASCAL_PER_MEGAPASCAL = 1.0e6  # [Pa/MPa]
   SECONDS_PER_HOUR = 3600.0  # [s/h]
   SECONDS_PER_MINUTE = 60.0  # [s/min]

   # Shahab et al. (2026), Table E.8.
   DIE_DIAMETER = 8.0 * METRE_PER_MILLIMETRE  # [m]
   tooling = DieTooling(die_diameter=DIE_DIAMETER,
                        cup_depth=0.3302 * METRE_PER_MILLIMETRE)  # [m]
   # Turret speeds of the tablets behind the regression, and the speed by
   # which the feed frame leads the turret on that press.
   SLOWEST_TURRET = 25.0  # [rev/min]
   FASTEST_TURRET = 35.0  # [rev/min]
   FEED_FRAME_LEAD = 15.0  # [rev/min]
   REGRESSION = dict(
       speed_coefficient=0.1289,  # [-]
       fill_coefficient=1.9683,  # [-]
       fill_squared_coefficient=-1.0759,  # [-]
       # Dosing positions of 7 to 11 mm.
       fill_ratio_range=[7.0e-3 / DIE_DIAMETER, 11.0e-3 / DIE_DIAMETER])  # [-]
   filling = FillingEfficacy(
       speed_ratio_range=[1.0 + FEED_FRAME_LEAD / FASTEST_TURRET,
                          1.0 + FEED_FRAME_LEAD / SLOWEST_TURRET],  # [-]
       **REGRESSION)
   compaction = TabletCompaction(
       kawakita_a=0.8245,  # [-]
       kawakita_b=97.48e-9,  # [1/Pa]
       critical_density=0.198,  # [-]
       recovery_at_full_density=0.0804,  # [-]
       recovery_onset_density=0.5662,  # [-]
       strength_at_full_density=11.6709 * PASCAL_PER_MEGAPASCAL,  # [Pa]
       strength_onset_density=0.5662)  # [-]

   DOSING_POSITION = 8.0 * METRE_PER_MILLIMETRE  # [m]
   TURRET_SPEED = 30.0 / SECONDS_PER_MINUTE  # [rev/s], 30 rpm
   FEED_FRAME_SPEED = 45.0 / SECONDS_PER_MINUTE  # [rev/s], 45 rpm
   open_die = tooling.fill_volume(DOSING_POSITION)  # [m**3]
   efficacy = filling.efficacy(FEED_FRAME_SPEED / TURRET_SPEED,
                               DOSING_POSITION / DIE_DIAMETER)  # [-]
   print(f"open die {CUBIC_MILLIMETRE_PER_CUBIC_METRE * open_die:.1f} mm3, "
         f"filling efficacy {efficacy:.2f}")
   for in_die_density in (0.70, 0.80, 0.90):
       pressure = compaction.pressure(in_die_density)  # [Pa]
       force = pressure * tooling.punch_area  # [N]
       tablet_density = compaction.tablet_density(in_die_density)  # [-]
       strength = compaction.tensile_strength(tablet_density)  # [Pa]
       print(f"in-die density {in_die_density:.2f}: "
             f"{pressure / PASCAL_PER_MEGAPASCAL:.0f} MPa, "
             f"{force / NEWTON_PER_KILONEWTON:.2f} kN, "
             f"tablet density {tablet_density:.3f}, "
             f"strength {strength / PASCAL_PER_MEGAPASCAL:.2f} MPa")

.. testoutput::

   open die 410.4 mm3, filling efficacy 1.09
   in-die density 0.70: 69 MPa, 3.44 kN, tablet density 0.683, strength 2.08 MPa
   in-die density 0.80: 107 MPa, 5.39 kN, tablet density 0.765, strength 3.97 MPa
   in-die density 0.90: 180 MPa, 9.04 kN, tablet density 0.844, strength 6.14 MPa

An efficacy above 1 means that the feed frame packs the powder in the die
above its bulk density. The pressure rises steeply with the relative density
in the die, and the strength of the tablet with it.

Press and hopper
----------------

``TabletPress`` takes the three parts, the number of stations, the
cross-section of the hopper and the settings: the dosing position, the main
compression thickness, the speeds of the turret and of the feed frame, and
the bulk density of the powder. The tablet weight and the production follow
from the settings alone, so ``tablet_mass`` [kg] and ``production_rate``
[kg/s] are available before a solve.

The true density of the powder comes from the solid densities of its species
in the property database, with additive volumes. Species A and B of the test
database stand in for the API and the excipient. A copy of that database gives
them the true densities of the blend of Shahab et al. (2026, Table 1), because
with the solid densities of the shipped database a tablet of this weight would
be denser than its solid at this thickness.

.. testcode::

   with open(shipped_data) as database:
       compounds = json.load(database)
   compounds["A"]["rho_solid"] = 1460.0  # [kg/m**3], API
   compounds["B"]["rho_solid"] = 1280.0  # [kg/m**3], excipient
   database_folder = tempfile.TemporaryDirectory()
   path_data = str(Path(database_folder.name) / "compound_database.json")
   with open(path_data, "w") as database:
       json.dump(compounds, database)

   BLEND = [0.1, 0.9, 0.0, 0.0, 0.0]  # [-], mass fractions
   # Mass-weighted mean of the bulk densities of the API and the excipient,
   # 280 and 360 kg/m**3 (Shahab et al., 2026, Table 1).
   BULK_DENSITY = 352.0  # [kg/m**3]
   HOPPER_AREA = 31.67e-4  # [m**2], Shahab et al. (2026), Table E.8
   HOPPER_HEIGHT = 0.65  # [m], an example height
   SETTINGS = dict(
       num_stations=22,  # [-]
       hopper_area=HOPPER_AREA,
       hopper_height=HOPPER_HEIGHT,
       dosing_position=DOSING_POSITION,
       main_compression_thickness=3.0 * METRE_PER_MILLIMETRE,  # [m]
       turret_speed=TURRET_SPEED,
       feed_frame_speed=FEED_FRAME_SPEED,
       bulk_density=BULK_DENSITY)
   # The hopper starts half full.
   CHARGE_MASS = 0.5 * HOPPER_HEIGHT * HOPPER_AREA * BULK_DENSITY  # [kg]

   press = TabletPress(
       tooling, filling, compaction,
       precompression_thickness=4.0 * METRE_PER_MILLIMETRE,  # [m]
       **SETTINGS)
   production = press.production_rate  # [kg/s]
   print(f"tablet {MILLIGRAM_PER_KILOGRAM * press.tablet_mass:.1f} mg, "
         f"production {SECONDS_PER_HOUR * production:.2f} kg/h")

   press.Phases = SolidPhase(path_data, mass=CHARGE_MASS, mass_frac=BLEND)
   press.Inlet = SolidStream(path_data, mass_flow=production,
                             mass_frac=BLEND)
   press.solve_unit(runtime=600.0)
   tablets = press.result
   print(f"true density {float(press.Inlet.getDensity()):.0f} kg/m3")
   print(f"hopper level {tablets.hopper_level[-1]:.3f} m")
   print(f"in-die density {tablets.in_die_density[-1]:.3f}, "
         f"pre-compression "
         f"{tablets.precompression_force[-1] / NEWTON_PER_KILONEWTON:.2f} kN, "
         f"main compression "
         f"{tablets.compression_force[-1] / NEWTON_PER_KILONEWTON:.2f} kN")
   print(f"tablet density {tablets.tablet_density[-1]:.3f}, strength "
         f"{tablets.tensile_strength[-1] / PASCAL_PER_MEGAPASCAL:.2f} MPa")

.. testoutput::

   tablet 156.9 mg, production 6.21 kg/h
   true density 1296 kg/m3
   hopper level 0.325 m
   in-die density 0.723, pre-compression 1.84 kN, main compression 3.81 kN
   tablet density 0.702, strength 2.49 MPa

The feed equals the production here, so the hopper keeps its level.
``result`` holds the profiles over ``time`` [s]: ``hopper_mass`` [kg] per
species and ``hopper_level`` [m], and of the tablets the ``mass_flow`` [kg/s],
the ``mass_frac`` [-], the ``tablet_mass`` [kg], the relative density in the
die ``in_die_density`` [-], the ``compression_force`` [N], the relative
density after ejection ``tablet_density`` [-] and the ``tensile_strength``
[Pa]. With a ``precompression_thickness`` the same compaction law also gives
the ``precompression_force`` [N]. ``Outlet`` is a ``SolidStream`` with the mass
flow and the composition of the tablets, and it carries the final
``tablet_mass``, ``tablet_density`` and ``tensile_strength`` as attributes.

The press holds its settings, so they fix the production, and the hopper takes
the difference from the feed. At the settings above the press makes less than
the 10 kg/h of the line of Shahab et al. (2026, Table 1). A solve in which the
hopper would fill above its height, or run empty, is refused and leaves the
press as it was.

.. testcode::

   LINE_FLOW = 10.0 / SECONDS_PER_HOUR  # [kg/s], 10 kg/h
   overfed = TabletPress(tooling, filling, compaction, **SETTINGS)
   overfed.Phases = SolidPhase(path_data, mass=CHARGE_MASS, mass_frac=BLEND)
   overfed.Inlet = SolidStream(path_data, mass_flow=LINE_FLOW,
                               mass_frac=BLEND)
   try:
       overfed.solve_unit(runtime=600.0)
   except PharmaPyValueError as error:
       print(str(error).split(",")[0])

   # At one speed ratio the production is proportional to the turret speed.
   balancing_speed = TURRET_SPEED * LINE_FLOW / production  # [rev/s]
   print(f"{SECONDS_PER_MINUTE * balancing_speed:.1f} rpm would press "
         "10 kg/h")

.. testoutput::

   The hopper fills above its height of 0.65 m at 344.307 s
   48.3 rpm would press 10 kg/h

That turret speed is beyond the 35 rpm of the fastest tablets behind the
filling regression. The press does not refuse it: the regression knows the two
speeds through their ratio only, which is the one the press checks. The
examples below feed the press at its production instead.

Change of thickness
-------------------

The settings can be reassigned between two solves. Closing the die further
presses the same tablet into a smaller volume: the force, the relative density
and the strength rise, as in Fig. 9 of Shahab et al. (2026).

.. testcode::

   for thickness_mm in (2.75, 2.5):
       press.main_compression_thickness = (
           thickness_mm * METRE_PER_MILLIMETRE)  # [m]
       press.solve_unit(runtime=300.0)
       tablets = press.result
       print(f"{thickness_mm:.2f} mm: in-die density "
             f"{tablets.in_die_density[-1]:.3f}, "
             f"{tablets.compression_force[-1] / NEWTON_PER_KILONEWTON:.2f} kN, "
             f"tablet density {tablets.tablet_density[-1]:.3f}, strength "
             f"{tablets.tensile_strength[-1] / PASCAL_PER_MEGAPASCAL:.2f} MPa")

   press.main_compression_thickness = 2.0 * METRE_PER_MILLIMETRE  # [m]
   try:
       press.solve_unit(runtime=300.0)
   except PharmaPyValueError as error:
       print("2.00 mm:", str(error).split(": ", 1)[1].split(". Raise")[0])
   press.main_compression_thickness = 2.5 * METRE_PER_MILLIMETRE  # [m]
   print(f"press at {press.elapsed_time:.0f} s")

.. testoutput::

   2.75 mm: in-die density 0.782, 4.95 kN, tablet density 0.750, strength 3.60 MPa
   2.50 mm: in-die density 0.851, 6.91 kN, tablet density 0.806, strength 5.03 MPa
   2.00 mm: 'relative_density' is a relative density and must be at most 1; got 1.033: the compact would be denser than the solid it is made of
   press at 1200 s

A thickness at which the tablet would be denser than its solid is refused,
and the press stays at the end of its last solve. The compaction law also
refuses a relative density from :math:`\rho_c / (1 - a)` on where that is
below 1, the densest state that the Kawakita equation admits. Both limits hold
at every time of a solve, also between the reported times, because a feed that
changes in time changes the true density of the powder.

Comparison with PharmaPy 2.0
----------------------------

Shahab et al. (2026, Table 1) run the turret at 20 rpm. With the feed frame
15 rpm faster the speed ratio is 1.75, above the 1.6 of the slowest tablets
behind the filling regression, so the press refuses it. A ``FillingEfficacy``
with a wider range of the speed ratio extrapolates the regression. The model
then gives the tablet weight of that paper, but not its compression force and
tensile strength at the stated thickness of 3 mm.

.. testcode::

   PAPER_SPEEDS = dict(
       turret_speed=20.0 / SECONDS_PER_MINUTE,  # [rev/s]
       feed_frame_speed=(20.0 + FEED_FRAME_LEAD)
       / SECONDS_PER_MINUTE)  # [rev/s]
   try:
       TabletPress(tooling, filling, compaction,
                   **dict(SETTINGS, **PAPER_SPEEDS)).tablet_mass
   except PharmaPyValueError as error:
       print(str(error).split(": ")[1].split(". ")[0])

   extrapolated = FillingEfficacy(
       speed_ratio_range=[1.0 + FEED_FRAME_LEAD / FASTEST_TURRET,
                          1.0 + FEED_FRAME_LEAD / 20.0],  # [-]
       **REGRESSION)
   paper_press = TabletPress(tooling, extrapolated, compaction,
                             **dict(SETTINGS, **PAPER_SPEEDS))
   paper_press.Phases = SolidPhase(path_data, mass=CHARGE_MASS,
                                   mass_frac=BLEND)
   paper_press.Inlet = SolidStream(
       path_data, mass_flow=paper_press.production_rate, mass_frac=BLEND)
   print(f"tablet {MILLIGRAM_PER_KILOGRAM * paper_press.tablet_mass:.1f} mg")
   for thickness_mm in (3.0, 2.5):
       paper_press.main_compression_thickness = (
           thickness_mm * METRE_PER_MILLIMETRE)  # [m]
       paper_press.solve_unit(runtime=0.0)
       tablets = paper_press.result
       print(f"{thickness_mm:.1f} mm: "
             f"{tablets.compression_force[-1] / NEWTON_PER_KILONEWTON:.1f} kN, "
             f"{tablets.tensile_strength[-1] / PASCAL_PER_MEGAPASCAL:.1f} MPa")

.. testoutput::

   'speed_ratio' is 1.75 [-], outside the range 1.42857 to 1.6 [-] of the tablets behind this filling efficacy
   tablet 161.5 mg
   3.0 mm: 4.2 kN, 2.9 MPa
   2.5 mm: 7.9 kN, 5.6 MPa

The paper reports tablets of 161 mg at about 8 kN and 5 MPa (section 4.1).
The weight agrees at the settings of its Table 1. The force and the strength do
not: at the 3 mm of that table the model gives little more than half of the
reported values. It comes close to them at 2.5 mm, a thickness that the paper
does not state. The cause of the difference is not known, so this is a
comparison and not a reproduction of the nominal case. A solve of zero
duration, as above, reports the tablets at the current settings without
advancing the press.

Fed by a blender
----------------

The outlet of a solved ``ContinuousBlender`` or ``LossInWeightFeeder`` carries
the profiles of its mass flow and composition. A press that is given such an
outlet reads them at its own times, on the time axis it shares with the unit
upstream: linearly between the samples, and at the last sample afterwards.

Below, two feeders deliver the API and the excipient at the rate of the
press. A blender that starts empty delivers nothing at first, so the hopper
needs its charge to supply the tablets until the blend arrives. The feeder
and blender values are those of the :doc:`loss_in_weight_feeder` and
:doc:`continuous_blender` pages.

.. testcode::

   feed_factor = FeedFactor.from_vertical_stress(
       screw_pitch_volume=1.5e-6,  # [m**3/rev]
       density_unstressed=330.0,  # [kg/m**3]
       density_saturated=400.0,  # [kg/m**3]
       density_constant=200.0,  # [Pa]
       hopper_area=0.07)  # [m**2]


   def feeder(setpoint, powder):
       """Build a feeder charged with 5 kg of ``powder``."""
       unit = LossInWeightFeeder(feed_factor, setpoint,
                                 proportional_gain=180.0,  # [rev/kg]
                                 integral_gain=300.0)  # [rev/(kg s)]
       unit.Phases = SolidPhase(path_data, mass=5.0, mass_frac=powder)
       return unit


   LINE_TIME = 900.0  # [s]
   api_feeder = feeder(0.1 * production, [1.0, 0.0, 0.0, 0.0, 0.0])
   excipient_feeder = feeder(0.9 * production, [0.0, 1.0, 0.0, 0.0, 0.0])
   for unit in (api_feeder, excipient_feeder):
       unit.solve_unit(runtime=LINE_TIME)

   # Per species: A, B, C, D, solvent.
   blender = ContinuousBlender(
       num_compartments=10,
       forward_rate=AxialRate(
           speed_coefficient=SECONDS_PER_MINUTE * np.array(
               [5.0e-3, 2.5e-3, 2.5e-3, 2.5e-3, 2.5e-3]),  # [1/rev]
           constant=[0.1, 0.098, 0.098, 0.098, 0.098]),  # [1/s]
       backward_rate=AxialRate(
           speed_coefficient=SECONDS_PER_MINUTE * np.array(
               [6.0e-4, 1.3e-3, 1.3e-3, 1.3e-3, 1.3e-3])),  # [1/rev]
       blender_speed=250.0 / SECONDS_PER_MINUTE)  # [rev/s], 250 rpm
   blender.Inlets = [api_feeder.Outlet, excipient_feeder.Outlet]
   blender.solve_unit(runtime=LINE_TIME)

   line = TabletPress(tooling, filling, compaction, **SETTINGS)
   line.Phases = SolidPhase(path_data, mass=CHARGE_MASS, mass_frac=BLEND)
   line.Inlet = blender.Outlet
   line.solve_unit(time_grid=[0.0, 30.0, 60.0, 120.0, 300.0, 900.0])
   tablets = line.result
   for row in range(1, len(tablets.time)):
       print(f"{tablets.time[row]:.0f} s: hopper "
             f"{GRAM_PER_KILOGRAM * tablets.hopper_mass[row].sum():.0f} g, "
             f"tablets with {100 * tablets.mass_frac[row, 0]:.2f} % API, "
             f"{tablets.compression_force[row]:.0f} N")
   database_folder.cleanup()

.. testoutput::

   30 s: hopper 322 g, tablets with 10.48 % API, 3798 N
   60 s: hopper 316 g, tablets with 10.59 % API, 3797 N
   120 s: hopper 315 g, tablets with 10.44 % API, 3799 N
   300 s: hopper 315 g, tablets with 10.16 % API, 3803 N
   900 s: hopper 315 g, tablets with 10.01 % API, 3805 N

The blender holds back more excipient than API, so the first blend it
delivers is richer in API than its feeds. The hopper dilutes it in its charge,
and the tablets return to the 10 % of the feeds over a few residence times of
the hopper, which then holds about 3 minutes of production. The API has the
higher true density, so a tablet that is richer in API is less dense relative
to its solid and takes a little less force. The last line removes the copy of
the database.

Limits of the model
-------------------

- The filling efficacy and the compaction law are regressions on the tablets
  of one blend in one press with one tooling. The efficacy refuses settings
  outside the two ranges it is given; the compaction parameters hold over the
  relative densities of the tablets behind them, which the model does not
  know.
- The efficacy knows the two speeds through their ratio only. A turret speed
  beyond those of the tablets behind the regression is therefore not refused
  where the ratio is inside its range.
- The press holds its settings without delay. There is no controller of the
  tablet weight, of the force or of the hopper level, so the settings fix the
  production and the hopper takes the difference from the feed. A solve in
  which the hopper would run empty, or fill above its height, is refused.
- The bulk density is a setting, the same in the hopper and in the die
  whatever the composition. It can be reassigned between two solves.
- The effects of glidants and lubricants on the bulk density, the recovery
  and the strength (Bachawala et al., 2025), and parameters of granules, are
  not included: a formulation with them needs laws regressed from its own
  tablets.
- The hopper is well mixed and the feed frame holds no powder, so a tablet has
  the composition of the hopper at that time.
- The true density is that of the species in the property database, with
  additive volumes. Shahab et al. (2026) take the mass-weighted mean of the
  true densities, which is 1298 kg/m\ :sup:`3` for this blend.
- There is no energy balance: the tablets take the temperature and pressure of
  the inlet.
- Particle sizes have no effect. The outlet of a solved ``RibbonMill`` is read
  as a powder of its mass flow and composition: the size distribution and the
  size profiles of the granules are ignored, and the tablets do not carry
  them. The bulk density, the filling efficacy and the compaction law must then
  be those of the granules. An inlet or a charge with the ``distrib`` of a
  solid phase is refused.
- After the last sample of a feed profile the feed keeps that sample.
- The units are assigned to each other by hand, as above. Connecting them in a
  ``SimulationExec`` flowsheet is not supported yet.
- Eq. E.4 of Shahab et al. (2026) prints the speed term of the efficacy with a
  minus sign, and Table E.8 lists its coefficient as 1.289. The 161 mg of that
  paper follow with +0.1289, the form and the value of Table 4.17 of
  Bachawala (2024), which is what this page uses.
- Eq. E.3 of Shahab et al. (2026) draws the bulk density times the volume of
  the open die from the hopper for each tablet. Here the hopper loses the
  tablets that are made, which differ from it by the filling efficacy, as in
  Huang (2023).
- Eq. 2 of Bachawala et al. (2025) counts one punch cup in the closed die,
  Eq. E.6 of Shahab et al. (2026) two. ``DieTooling`` counts two, the volume
  between two concave punches.

References
----------

- Bachawala, S. (2024). Rational function framework to integrate tableting
  reduced order models with upstream unit operations. PhD thesis, Purdue
  University. https://doi.org/10.25394/PGS.27214431.v1
- Bachawala, S.; Nasilowski, D. T.; Gonzalez, M. (2025). Rational
  function-based approach for integrating tableting reduced-order models with
  upstream unit operations: Lubricants and glidants case study.
  *Pharmaceuticals*, 18(10), 1514. https://doi.org/10.3390/ph18101514
- Gonzalez, M. (2019). Generalized loading-unloading contact laws for
  elasto-plastic spheres with bonding strength. *Journal of the Mechanics and
  Physics of Solids*, 122, 633-656. https://doi.org/10.1016/j.jmps.2018.09.023
- Huang, Y.-S. (2023). Digital twin development and advanced process control
  for continuous pharmaceutical manufacturing. PhD thesis, Purdue University.
  https://doi.org/10.25394/PGS.23735379.v1
- Kawakita, K.; Lüdde, K.-H. (1971). Some considerations on powder compression
  equations. *Powder Technology*, 4(2), 61-68.
  https://doi.org/10.1016/0032-5910(71)80001-3
- Kuentz, M.; Leuenberger, H. (2000). A new theoretical approach to tablet
  strength of a binary mixture consisting of a well and a poorly compactable
  substance. *European Journal of Pharmaceutics and Biopharmaceutics*, 49(2),
  151-159. https://doi.org/10.1016/S0939-6411(99)00078-8
- Shahab, M.; Bachawala, S.; Gonzalez, M.; Nagy, Z.; Reklaitis, G. (2025). A
  hybrid system for design space estimation in a rotary tablet press.
  *International Journal of Pharmaceutics*, 678, 125663.
  https://doi.org/10.1016/j.ijpharm.2025.125663
- Shahab, M.; Matsunami, K.; Nagy, Z. K.; Reklaitis, G. V. (2026). PharmaPy 2.0:
  Dynamic process modeling and analysis of end-to-end continuous pharmaceutical
  manufacturing. *Computers and Chemical Engineering*, 209, 109593.
  https://doi.org/10.1016/j.compchemeng.2026.109593
