Ribbon mill
===========

``RibbonMill`` breaks the ribbon of a roller compactor into granules, the
second step of dry granulation. The model follows the mill of Shahab et al.
(2026, Appendix D) and of Huang et al. (2024): the granules have a size
distribution with two modes, whose parameters a regression gives from the mill
settings and the solid fraction of the ribbon.

.. important::

   The regression on this page is fitted to the milling runs of Huang et al.
   (2024), Table 5: ribbons of 10 % acetaminophen in microcrystalline
   cellulose, milled in the two-stage mill of an Alexanderwerk WP120 with
   upper screens of 2.0 to 3.15 mm, lower screens of 0.8 to 1.6 mm, mill
   speeds of 25 to 100 rpm, rotor-screen gaps of 0.5 to 1.5 mm and ribbon
   solid fractions of 0.636 to 0.804. It is **not fitted** to your powder or
   your mill, and it is not used outside those ranges: fit the regression to
   runs of your own before you rely on the numbers.

Model
-----

The volume fraction of the granules below a size :math:`x` is the sum of a
fines mode and a coarse mode, each a Weibull distribution (Huang et al., 2024,
Eq. 12):

.. math::

   Q_v(x) = a_1 \left[ 1 - e^{-(x / p_1)^{m_1}} \right]
   + (1 - a_1) \left[ 1 - e^{-(x / p_2)^{m_2}} \right],

with :math:`a_1` the volume fraction of the fines mode, :math:`p_1` and
:math:`p_2` the size parameters of the two modes [m] and :math:`m_1` and
:math:`m_2` their shape parameters. The distribution is valid for
:math:`0 \le a_1 \le 1`, :math:`0 < p_1 \le p_2` and :math:`m_1, m_2 > 1`.

A size model gives the five parameters :math:`Y = [a_1, p_1, p_2, m_1, m_2]`
from five inputs :math:`U`: the openings of the upper and the lower screen [m],
the mill speed [rev/s], the rotor-screen gap [m] and the solid fraction of the
ribbon [-]. Three are available:

- ``LinearGranuleSize``, a linear regression :math:`Y = c_0 + C \, U`;
- ``NetworkGranuleSize``, the neural network of Huang et al. (2024, Eqs. 13
  and 14) and of Shahab et al. (2026, Eq. D.1), with one hidden layer. Inputs
  and parameters are scaled so that the smallest training value is 0.1 and the
  largest 0.9, and

  .. math::

     Y_s = L_2 \tanh (L_1 \, U_s + C_1) + C_2;

- a ``BimodalWeibull`` that is given, for example a measured distribution.

The mill holds no material. At every time the granules leave at the mass flow
and the composition at which the ribbon enters, with the distribution of the
size model at the solid fraction of that ribbon.

Granule size distribution
-------------------------

``BimodalWeibull`` takes the five parameters in SI units. The runs of Huang et
al. (2024) ship with PharmaPy, and ``read_milling_runs`` returns them in SI
units: the names, the roles (training or test), the inputs and the fitted
parameters of the measured granules. The blocks of this page run in order and
share their names. They run on SciPy, so they do not need Assimulo.

.. testcode::

   from pathlib import Path

   import numpy as np

   from PharmaPy.Errors import PharmaPyValueError
   from PharmaPy.Mills import (BimodalWeibull, LinearGranuleSize, RibbonMill,
                               read_milling_runs)
   from PharmaPy.Phases import SolidPhase
   from PharmaPy.RollerCompactors import JohansonCompaction, RollerCompactor
   from PharmaPy.Streams import SolidStream

   for repository_root in (Path.cwd(), *Path.cwd().parents):
       path_data = repository_root / "tests" / "Flowsheet" / "data" / "compound_database.json"
       if path_data.is_file():
           break
   else:
       raise FileNotFoundError("Run this guide inside the PharmaPy checkout.")
   path_data = str(path_data)

   MICROMETRE_PER_METRE = 1.0e6  # [um/m]
   PASCAL_PER_BAR = 1.0e5  # [Pa/bar]
   SECONDS_PER_HOUR = 3600.0  # [s/h]
   SECONDS_PER_MINUTE = 60.0  # [s/min]
   REPORTED_FRACTIONS = [0.10, 0.50, 0.90]  # [-], d10, d50 and d90

   runs = read_milling_runs()
   print(f"{len(runs.names)} runs, "
         f"{sum(role == 'training' for role in runs.roles)} for training")

   # Run M8: screens of 2.5 and 1.25 mm, 60 rpm, a gap of 1 mm and a ribbon
   # solid fraction of 0.665.
   measured = BimodalWeibull(*runs.parameters[runs.names.index("M8")])
   print(f"fines mode {100 * measured.fines_fraction:.1f} % by volume")
   sizes = MICROMETRE_PER_METRE * measured.percentile(REPORTED_FRACTIONS)  # [um]
   print("d10, d50, d90: " + ", ".join(f"{size:.0f}" for size in sizes) + " um")
   LOWER_SCREEN = 1.25e-3  # [m]
   print(f"{100 * measured.cumulative(LOWER_SCREEN):.1f} % below the lower screen")

.. testoutput::

   29 runs, 23 for training
   fines mode 30.5 % by volume
   d10, d50, d90: 319, 754, 1151 um
   95.4 % below the lower screen

``cumulative`` gives the volume fraction below a size, ``density`` its
derivative [1/m] and ``percentile`` the size below which a volume fraction
lies. The parameters can be arrays, and each method then returns one row per
distribution. The sizes of these runs are circle-equivalent diameters of
the projected area of a granule, so a few granules are larger than the
opening of the lower screen.

Size models
-----------

``LinearGranuleSize.fit`` regresses the five parameters on the inputs of a set
of runs by least squares. On the 23 training runs of Huang et al. (2024) it is
the linear regression that the paper compares its network with, and it
reproduces the error that the paper reports for it: 13.4 % over the
percentiles D5 to D95 of all 29 runs. The network of the paper reaches 11.0 %,
but its weights are not published.

.. testcode::

   training = np.array([role == "training" for role in runs.roles])
   size_model = LinearGranuleSize.fit(runs.inputs[training],
                                      runs.parameters[training])

   # Mill settings of the runs M8 and M18, and of Shahab et al. (2026).
   SETTINGS = dict(
       upper_screen=2.5e-3,  # [m]
       lower_screen=LOWER_SCREEN,
       mill_speed=60.0 / SECONDS_PER_MINUTE,  # [rev/s], 60 rpm
       rotor_screen_gap=1.0e-3)  # [m]

   for name in ("M8", "M18"):
       row = runs.names.index(name)
       solid_fraction = runs.inputs[row, -1]  # [-]
       granules = BimodalWeibull(*runs.parameters[row])
       predicted = size_model.distribution(
           ribbon_solid_fraction=solid_fraction, **SETTINGS)
       print(f"{name}, solid fraction {solid_fraction:.3f}: d50 "
             f"{MICROMETRE_PER_METRE * predicted.percentile(0.5):.0f} um "
             f"(measured {MICROMETRE_PER_METRE * granules.percentile(0.5):.0f})")

   try:
       size_model.distribution(ribbon_solid_fraction=0.85, **SETTINGS)
   except PharmaPyValueError as error:
       print(str(error).split(" of the milling runs")[0])

.. testoutput::

   M8, solid fraction 0.665: d50 708 um (measured 754)
   M18, solid fraction 0.768: d50 811 um (measured 919)
   'ribbon_solid_fraction' is 0.85 [-], outside the range 0.636 to 0.804 [-]

A denser ribbon gives larger granules with less fines. A regression says
nothing outside the runs it was fitted to, so an input outside their ranges is
refused, and so are parameters that the Weibull distribution does not admit.

With trained weights, ``NetworkGranuleSize`` takes them as arrays, or reads
them with ``NetworkGranuleSize.from_files(folder)`` from the six files of the
mill model of Shahab et al. (2026): ``L1.csv``, ``L1_const.csv``, ``L2.csv``,
``L2_const.csv``, ``U_max_min.csv`` and ``Y_max_min.csv``, in the units of the
paper (screens and sizes in um, the mill speed in rpm and the gap in mm). The
network is used like the regression above.

Mill after a roller compactor
-----------------------------

``RibbonMill`` takes a size model and the four mill settings, which can be
reassigned between solves. Its ``Inlet`` is a ``SolidStream`` that states the
solid fraction of the ribbon: the ``Outlet`` of a solved ``RollerCompactor``
does, and carries the profiles of the ribbon in time, which the mill reads at
its own times as the compactor reads those of a blender. The compactor below
is that of the :doc:`roller_compactor` page, with its roll speed set so that
the rolls pass the 10 kg/h of the feed at 30 bar. The roll pressure is then
stepped to 60 bar, which is inside the solid fractions of the milling runs.

.. testcode::

   compaction = JohansonCompaction(
       roll_diameter=0.120,  # [m]
       roll_width=0.040,  # [m]
       roll_force_coefficient=0.369e3 / PASCAL_PER_BAR,  # [N/Pa]
       effective_friction_angle=np.radians(44.5),  # [rad]
       wall_friction_angle=np.radians(35.1),  # [rad]
       compressibility=4.828,  # [-]
       preconsolidation_solid_fraction=0.291,  # [-]
       relaxation_factor=1.051,  # [-]
       gap_compensation=0.318e-3)  # [m]
   ROLL_GAP = 1.4e-3  # [m]
   ROLL_PRESSURE = 30.0 * PASCAL_PER_BAR  # [Pa]
   FEED_FLOW = 10.0 / SECONDS_PER_HOUR  # [kg/s], 10 kg/h
   BLEND = [0.1, 0.9, 0.0, 0.0, 0.0]  # [-], mass fractions
   HOPPER_CHARGE = 0.5  # [kg]

   blend_feed = SolidStream(path_data, mass_flow=FEED_FLOW, mass_frac=BLEND)
   true_density = float(blend_feed.getDensity())  # [kg/m**3]
   # The throughput is linear in the roll speed.
   balanced_speed = FEED_FLOW / compaction.mass_throughput(
       ROLL_PRESSURE, ROLL_GAP, 1.0, true_density)  # [rev/s]


   def stepped_compactor(roll_pressure):
       """Solve the compactor for a step to ``roll_pressure`` [Pa]."""
       unit = RollerCompactor(compaction, roll_gap=ROLL_GAP,
                              roll_pressure_setpoint=ROLL_PRESSURE,
                              roll_speed_setpoint=balanced_speed,
                              pressure_time_constant=3.0,  # [s]
                              speed_time_constant=3.0)  # [s]
       unit.Inlet = blend_feed
       unit.Phases = SolidPhase(path_data, mass=HOPPER_CHARGE, mass_frac=BLEND)
       unit.roll_pressure_setpoint = roll_pressure
       unit.solve_unit(time_grid=[0.0, 3.0, 9.0, 30.0, 300.0])
       return unit


   compactor = stepped_compactor(60.0 * PASCAL_PER_BAR)
   mill = RibbonMill(size_model, **SETTINGS)
   mill.Inlet = compactor.Outlet
   mill.solve_unit(runtime=300.0)
   granules = mill.result
   for row in range(granules.time.size):
       print(f"{granules.time[row]:.0f} s: "
             f"{SECONDS_PER_HOUR * granules.mass_flow[row]:.2f} kg/h, "
             f"ribbon solid fraction {granules.ribbon_solid_fraction[row]:.3f}, "
             f"fines mode {100 * granules.fines_fraction[row]:.1f} %, "
             f"d50 {MICROMETRE_PER_METRE * granules.d50[row]:.0f} um")

   final = mill.Outlet.size_distribution
   print(f"final granules: {100 * final.cumulative(500.0e-6):.1f} % below 500 um")

.. testoutput::

   0 s: 10.00 kg/h, ribbon solid fraction 0.664, fines mode 43.2 %, d50 707 um
   3 s: 11.07 kg/h, ribbon solid fraction 0.735, fines mode 42.0 %, d50 779 um
   9 s: 11.48 kg/h, ribbon solid fraction 0.763, fines mode 41.6 %, d50 806 um
   30 s: 11.54 kg/h, ribbon solid fraction 0.767, fines mode 41.5 %, d50 810 um
   300 s: 11.54 kg/h, ribbon solid fraction 0.767, fines mode 41.5 %, d50 810 um
   final granules: 23.8 % below 500 um

With a ``runtime`` the mill reports its two ends and the samples of the ribbon
between them; a ``time_grid`` gives other times, at which the ribbon is read
linearly between its samples. ``result`` holds the profiles ``time`` [s],
``mass_flow`` [kg/s], ``mass_frac`` [-], ``ribbon_solid_fraction`` [-], the
five parameters ``fines_fraction`` [-], ``fines_size`` [m], ``coarse_size``
[m], ``fines_shape`` [-] and ``coarse_shape`` [-], and the sizes ``d10``,
``d50`` and ``d90`` [m]. While no ribbon enters, no granules leave, and the
parameters and sizes are reported as NaN.

``Outlet`` is a ``SolidStream`` with the final flow and composition and the
final distribution as its ``size_distribution`` attribute. It carries the same
quantities as profiles for a unit downstream, at the start and the end of the
solve, at every sample of the ribbon between them and at the reported times.
The mass of each species that leaves the mill is therefore that of the ribbon,
also when a coarse ``time_grid`` skips samples. The size model is evaluated at
all of these times, so it can refuse a ribbon at a sample that is not reported.

Shahab et al. (2026, Fig. 8) step the roll pressure to 90 bar. That ribbon is
denser than any of the milling runs, so the regression refuses it, and the
mill is left as it was.

.. testcode::

   dense = stepped_compactor(90.0 * PASCAL_PER_BAR)
   print(f"ribbon solid fraction {dense.Outlet.solid_fraction:.3f} at 90 bar")
   mill.Inlet = dense.Outlet
   try:
       mill.solve_unit(runtime=0.0)
   except PharmaPyValueError as error:
       print(str(error).split(" of the milling runs")[0])
   print(f"mill at {mill.elapsed_time:.0f} s")

.. testoutput::

   ribbon solid fraction 0.834 at 90 bar
   'ribbon_solid_fraction' is 0.834007 [-], outside the range 0.636 to 0.804 [-]
   mill at 300 s

Given distribution
------------------

A mill can also be given one ``BimodalWeibull``, such as the measured granules
of a run. It then takes no settings, the granules have that distribution
whatever the ribbon, and the inlet does not need a solid fraction.

.. testcode::

   fixed = RibbonMill(measured)
   fixed.Inlet = blend_feed
   fixed.solve_unit(runtime=60.0)
   print(f"{SECONDS_PER_HOUR * fixed.result.mass_flow[-1]:.2f} kg/h, "
         f"d50 {MICROMETRE_PER_METRE * fixed.result.d50[-1]:.0f} um")

.. testoutput::

   10.00 kg/h, d50 754 um

Limits of the model
-------------------

- The size models are regressions on the granules of one blend in one mill.
  They carry no physics of breakage, hold only inside the ranges of the runs
  they were fitted to, and refuse inputs outside them.
- The linear regression is the one shipped because the weights of the network
  of Huang et al. (2024) and Shahab et al. (2026) are not published. Its
  error over the percentiles of the 29 runs is 13.4 %, against 11.0 % for
  that network, and larger on the six test runs.
- The mill is a static map: it holds no material, so the granules follow the
  ribbon without delay and without mixing along the time axis.
- The distribution is by volume and is carried as the five Weibull parameters.
  It is not a population of the solid phase, so the ``Outlet`` has no
  ``distrib``, and a number distribution is not derived.
- The granules have the composition of the ribbon in every size class, and no
  bulk or tapped density.
- There is no energy balance: the granules take the temperature and pressure
  of the inlet.
- The mill takes a ribbon only: the granules that leave one mill cannot be
  given to another.
- After the last sample of a ribbon profile the ribbon keeps that sample.
- The units are assigned to each other by hand, as above. Connecting them in a
  ``SimulationExec`` flowsheet is not supported yet.
- Eq. 14 of Huang et al. (2024) and Eq. D.1 of Shahab et al. (2026) print the
  hidden bias of the network outside the hyperbolic tangent, where it would
  only shift the output bias. ``NetworkGranuleSize`` adds it inside, as the
  code of that mill model does.

References
----------

- Huang, Y.-S.; Lagare, R. B.; Bailey, P.; Sixon, D.; Gonzalez, M.; Nagy, Z. K.;
  Reklaitis, G. V. (2024). Hybrid model development and nonlinear model
  predictive control implementation for continuous dry granulation process.
  *Computers and Chemical Engineering*, 183, 108586.
  https://doi.org/10.1016/j.compchemeng.2024.108586
- Shahab, M.; Matsunami, K.; Nagy, Z. K.; Reklaitis, G. V. (2026). PharmaPy 2.0:
  Dynamic process modeling and analysis of end-to-end continuous pharmaceutical
  manufacturing. *Computers and Chemical Engineering*, 209, 109593.
  https://doi.org/10.1016/j.compchemeng.2026.109593
