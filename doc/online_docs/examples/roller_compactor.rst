Roller compactor
================

``RollerCompactor`` presses the blend of a continuous tableting line into a
ribbon between two rolls, the first step of dry granulation. The model follows
the roller compactor of Shahab et al. (2026, Appendix C): the rolling theory of
Johanson (1965) in the form of Huang et al. (2024), with the roll pressure and
roll speed dynamics of Hsu et al. (2010).

.. important::

   The compaction parameters on this page are those of Huang et al. (2024),
   Tables 2 and 4, regressed from ribbons of 10 % acetaminophen in
   microcrystalline cellulose on an Alexanderwerk WP120 with knurled rolls, at
   roll pressures of 29 to 74 bar, roll gaps of 1.2 to 2.4 mm and roll speeds
   of 4 to 8 rpm. They are **not fitted** to your powder or your compactor:
   regress them from ribbons of your own before you rely on the numbers.

Model
-----

The powder slips on the rolls down to the nip angle :math:`\alpha` and moves
with them from there to the gap. With :math:`D` the roll diameter, :math:`W`
the roll width, :math:`S` the roll gap and :math:`s = S / D`, the nip angle is
where the stress gradients of the two regions agree:

.. math::

   \frac{4 \, (\pi / 2 - \alpha - \nu) \tan \delta}
        {\cot (A - \mu) - \cot (A + \mu)}
   = \frac{K \, (2 \cos \alpha - 1 - s) \tan \alpha}{\cos \alpha},

.. math::

   A = \frac{\alpha + \nu + \pi / 2}{2}, \qquad
   \nu = \frac{1}{2} \left( \pi - \arcsin \frac{\sin \phi}{\sin \delta}
   - \phi \right), \qquad
   \mu = \frac{\pi}{4} - \frac{\delta}{2}.

:math:`\delta` is the effective angle of internal friction of the powder,
:math:`\phi` its friction angle on the roll surface and :math:`K` its
compressibility. The roll force, which is the hydraulic pressure :math:`P_H`
times the roll force coefficient :math:`A_{RF}`, fixes the peak pressure on the
powder at the gap:

.. math::

   P_{max} = \frac{2 \, A_{RF} \, P_H}{W \, D \, F}, \qquad
   F = \int_0^{\alpha} \left[ \frac{s}{(1 + s - \cos \theta) \cos \theta}
   \right]^K \cos \theta \, d\theta.

A power law gives the solid fraction at the gap, :math:`\gamma_G`, which falls
by the relaxation factor :math:`\beta` when the ribbon leaves the rolls:

.. math::

   \gamma_G = \gamma_0 \left( \frac{P_{max}}{1\ \mathrm{MPa}} \right)^{1 / K},
   \qquad \gamma_R = \frac{\gamma_G}{\beta}.

The rolls carry the powder through the gap at their surface speed. With
:math:`N` the roll speed [rev/s], :math:`\rho_t` the true density of the powder
[kg/m\ :sup:`3`] and :math:`S_c` a gap compensation for the powder held in the
surface of knurled rolls, the mass throughput [kg/s] is

.. math::

   F_R = \pi \, D \, W \, (S + S_c) \, N \, \rho_t \, \gamma_G.

The compactor holds its roll gap, so the rolls set the throughput, and a
well-mixed hopper above them takes the difference from the feed. With
:math:`m_i` the mass of species :math:`i` in the hopper [kg] and
:math:`F_{in,i}` its feed [kg/s],

.. math::

   \frac{dm_i}{dt} = F_{in,i} - F_R \, \frac{m_i}{\sum_j m_j}, \qquad
   \tau_P \, \frac{dP_H}{dt} = P_H^{set} - P_H, \qquad
   \tau_N \, \frac{dN}{dt} = N^{set} - N.

The roll pressure and the roll speed follow their setpoints with first-order
lags. The ribbon has the composition of the hopper and the envelope density
:math:`\gamma_R \, \rho_t`.

Compaction law
--------------

``JohansonCompaction`` takes the geometry of the rolls and the parameters of
the powder, all in SI units and the angles in radians. Only
``gap_compensation`` has a default, zero, which is the law without it. The
blocks of this page run in order and share their names. They run on SciPy, so
they do not need Assimulo.

.. testcode::

   from pathlib import Path

   import numpy as np

   from PharmaPy.Blenders import AxialRate, ContinuousBlender
   from PharmaPy.Errors import PharmaPyValueError
   from PharmaPy.Feeders import FeedFactor, LossInWeightFeeder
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

   PASCAL_PER_BAR = 1.0e5  # [Pa/bar]
   PASCAL_PER_MEGAPASCAL = 1.0e6  # [Pa/MPa]
   SECONDS_PER_HOUR = 3600.0  # [s/h]
   SECONDS_PER_MINUTE = 60.0  # [s/min]
   GRAM_PER_KILOGRAM = 1000.0  # [g/kg]

   # Alexanderwerk WP120 and the blend of Huang et al. (2024), Table 2.
   WP120 = dict(
       roll_diameter=0.120,  # [m]
       roll_width=0.040,  # [m]
       roll_force_coefficient=0.369e3 / PASCAL_PER_BAR,  # [N/Pa], 0.369 kN/bar
       effective_friction_angle=np.radians(44.5),  # [rad]
       wall_friction_angle=np.radians(35.1))  # [rad]
   # Table 4 of Huang et al. (2024), the set with the gap compensation.
   compaction = JohansonCompaction(
       **WP120,
       compressibility=4.828,  # [-]
       preconsolidation_solid_fraction=0.291,  # [-]
       relaxation_factor=1.051,  # [-]
       gap_compensation=0.318e-3)  # [m]
   HUANG_TRUE_DENSITY = 1558.3  # [kg/m**3], blend of Huang et al. (2024)
   ROLL_GAP = 1.4e-3  # [m]
   MEASURED_SPEED = 4.0 / SECONDS_PER_MINUTE  # [rev/s], 4 rpm

   print(f"nip angle {np.degrees(compaction.nip_angle(ROLL_GAP)):.1f} deg")
   # Runs C4, C5 and C6 of Table 3 of Huang et al. (2024): roll pressure
   # [bar], measured ribbon solid fraction [-] and throughput [kg/h].
   for pressure_bar, measured_fraction, measured_flow in (
           (36.9, 0.696, 7.39), (58.9, 0.743, 7.57), (74.1, 0.812, 7.97)):
       roll_pressure = pressure_bar * PASCAL_PER_BAR  # [Pa]
       peak = compaction.peak_pressure(roll_pressure, ROLL_GAP)  # [Pa]
       fraction = compaction.ribbon_solid_fraction(roll_pressure,
                                                   ROLL_GAP)  # [-]
       flow = compaction.mass_throughput(
           roll_pressure, ROLL_GAP, MEASURED_SPEED,
           HUANG_TRUE_DENSITY)  # [kg/s]
       print(f"{pressure_bar:.1f} bar: peak {peak / PASCAL_PER_MEGAPASCAL:.0f} MPa, "
             f"solid fraction {fraction:.3f} (measured {measured_fraction:.3f}), "
             f"{SECONDS_PER_HOUR * flow:.2f} kg/h (measured {measured_flow:.2f})")

.. testoutput::

   nip angle 22.2 deg
   36.9 bar: peak 84 MPa, solid fraction 0.693 (measured 0.696), 7.06 kg/h (measured 7.39)
   58.9 bar: peak 134 MPa, solid fraction 0.764 (measured 0.743), 7.78 kg/h (measured 7.57)
   74.1 bar: peak 169 MPa, solid fraction 0.801 (measured 0.812), 8.16 kg/h (measured 7.97)

A higher roll pressure gives a denser ribbon, and with it a larger mass
throughput at the same gap and roll speed. The nip angle depends on the gap and
the powder only.

Hopper and rolls
----------------

Assign a ``SolidStream`` to ``Inlet`` and, to start with powder in the hopper,
a ``SolidPhase`` to ``Phases``. The roll pressure and the roll speed start at
their setpoints. ``solve_unit`` takes a ``runtime`` or a ``time_grid`` [s], and
a second call continues from the end of the first; the setpoints, the roll gap
and the inlet can be changed in between.

Species A and B of the test database stand in for the API and the excipient.
The true density of the blend comes from their solid densities in the
database, with additive volumes. They are lighter than the blend of Huang et
al. (2024), so the rolls draw less mass per revolution than in the block above.

.. testcode::

   FEED_FLOW = 10.0 / SECONDS_PER_HOUR  # [kg/s], 10 kg/h
   BLEND = [0.1, 0.9, 0.0, 0.0, 0.0]  # [-], mass fractions
   # Nominal operation of Shahab et al. (2026), Table 3.
   ROLL_PRESSURE = 30.0 * PASCAL_PER_BAR  # [Pa]
   NOMINAL_SPEED = 4.5 / SECONDS_PER_MINUTE  # [rev/s], 4.5 rpm


   def compactor(roll_speed):
       """Build the compactor at a roll speed setpoint [rev/s]."""
       return RollerCompactor(compaction, roll_gap=ROLL_GAP,
                              roll_pressure_setpoint=ROLL_PRESSURE,
                              roll_speed_setpoint=roll_speed,
                              pressure_time_constant=3.0,  # [s]
                              speed_time_constant=3.0)  # [s]


   blend_feed = SolidStream(path_data, mass_flow=FEED_FLOW, mass_frac=BLEND)
   true_density = float(blend_feed.getDensity())  # [kg/m**3]
   filling = compactor(NOMINAL_SPEED)
   filling.Inlet = blend_feed
   filling.solve_unit(time_grid=[0.0, 600.0])
   ribbon = filling.result
   print(f"true density {true_density:.0f} kg/m3")
   print(f"ribbon {SECONDS_PER_HOUR * ribbon.mass_flow[-1]:.2f} kg/h, "
         f"solid fraction {ribbon.solid_fraction[-1]:.3f}, "
         f"{ribbon.ribbon_density[-1]:.0f} kg/m3")
   print(f"hopper {GRAM_PER_KILOGRAM * ribbon.hopper_mass[-1].sum():.0f} g "
         "after 600 s")

.. testoutput::

   true density 891 kg/m3
   ribbon 4.35 kg/h, solid fraction 0.664, 592 kg/m3
   hopper 941 g after 600 s

At 4.5 rpm the rolls draw less than the 10 kg/h that is fed, and the hopper
fills. ``result`` holds the profiles ``time`` [s], ``hopper_mass`` [kg] per
species, ``roll_pressure`` [Pa], ``roll_speed`` [rev/s], and of the ribbon the
``mass_flow`` [kg/s], the ``mass_frac`` [-], the ``solid_fraction`` [-] and the
envelope density ``ribbon_density`` [kg/m\ :sup:`3`]. ``Outlet`` is a
``SolidStream`` with the final flow and composition, and with the final solid
fraction of the ribbon as its ``solid_fraction`` attribute.

The inlet is checked when it is assigned and again at each solve: its flow must
be finite and not negative, and its mass fractions must sum to one wherever
powder flows. If a solve fails, the result, the outlet and the hopper content
of the previous one stay in place for a retry. A species that washes out can
end below zero by the tolerance of the solver; it is set to zero, and a larger
deficit stops the solve.

The throughput is linear in the roll speed, so the speed that passes the feed
follows from the run above.

.. testcode::

   balanced_speed = NOMINAL_SPEED * FEED_FLOW / ribbon.mass_flow[-1]  # [rev/s]
   filling.roll_speed_setpoint = balanced_speed
   filling.solve_unit(time_grid=[600.0, 603.0, 630.0])
   ribbon = filling.result
   for row in (1, 2):
       print(f"{ribbon.time[row]:.0f} s: rolls at "
             f"{SECONDS_PER_MINUTE * ribbon.roll_speed[row]:.2f} rpm draw "
             f"{SECONDS_PER_HOUR * ribbon.mass_flow[row]:.2f} kg/h")

.. testoutput::

   603 s: rolls at 8.19 rpm draw 7.92 kg/h
   630 s: rolls at 10.34 rpm draw 10.00 kg/h

Roll pressure step
------------------

Shahab et al. (2026, Fig. 8) step the roll pressure from 30 to 90 bar. The
denser ribbon carries more mass through the same gap, so the rolls then draw
more than the feed: the hopper needs a charge to supply the difference. Note
that 90 bar is above the roll pressures of the calibration.

.. testcode::

   HIGH_PRESSURE = 90.0 * PASCAL_PER_BAR  # [Pa]
   HOPPER_CHARGE = 0.5  # [kg]

   step = compactor(balanced_speed)
   step.Inlet = blend_feed
   step.Phases = SolidPhase(path_data, mass=HOPPER_CHARGE, mass_frac=BLEND)
   step.roll_pressure_setpoint = HIGH_PRESSURE
   step.solve_unit(time_grid=[0.0, 3.0, 9.0, 30.0, 300.0])
   ribbon = step.result
   for row in range(ribbon.time.size):
       print(f"{ribbon.time[row]:.0f} s: "
             f"{ribbon.roll_pressure[row] / PASCAL_PER_BAR:.1f} bar, "
             f"solid fraction {ribbon.solid_fraction[row]:.3f}, "
             f"ribbon {SECONDS_PER_HOUR * ribbon.mass_flow[row]:.2f} kg/h, "
             f"hopper {GRAM_PER_KILOGRAM * ribbon.hopper_mass[row].sum():.0f} g")

   try:
       step.solve_unit(runtime=600.0)
   except PharmaPyValueError as error:
       print(str(error).split(":")[0])

.. testoutput::

   0 s: 30.0 bar, solid fraction 0.664, ribbon 10.00 kg/h, hopper 500 g
   3 s: 67.9 bar, solid fraction 0.787, ribbon 11.84 kg/h, hopper 499 g
   9 s: 87.0 bar, solid fraction 0.828, ribbon 12.47 kg/h, hopper 495 g
   30 s: 90.0 bar, solid fraction 0.834, ribbon 12.56 kg/h, hopper 480 g
   300 s: 90.0 bar, solid fraction 0.834, ribbon 12.56 kg/h, hopper 289 g
   The hopper runs empty at 706.864 s, before the end of the solve at 900 s

The roll pressure reaches 63 % of the step after its time constant of 3 s, and
the solid fraction of the ribbon follows it without delay. A solve in which the
hopper would run empty is refused and leaves the compactor as it was, at
300 s.

Shahab et al. (2026, Table C.7) use the parameter set of Huang et al. (2024)
without the gap compensation. With it the power law gives a solid fraction
above 1 at the gap from about 67 bar at this roll gap, which no powder can
reach, so the 90 bar of that figure is refused. The step above is therefore an
approximation of Fig. 8, with the compensated set from 30 to 90 bar: the solid
fraction rises from 0.664 to 0.834, where the figure shows about 0.67 to 0.85.

.. testcode::

   paper_set = JohansonCompaction(
       **WP120,
       compressibility=4.189,  # [-]
       preconsolidation_solid_fraction=0.307,  # [-]
       relaxation_factor=1.244)  # [-]
   paper_fraction = paper_set.ribbon_solid_fraction(ROLL_PRESSURE,
                                                    ROLL_GAP)  # [-]
   print(f"30 bar: solid fraction {paper_fraction:.3f}")
   try:
       paper_set.ribbon_solid_fraction(HIGH_PRESSURE, ROLL_GAP)
   except PharmaPyValueError as error:
       print("90 bar:", str(error).split(",")[0])

.. testoutput::

   30 bar: solid fraction 0.663
   90 bar: The compaction power law gives a solid fraction of 1.072 at the gap

Fed by a blender
----------------

The outlet of a solved ``ContinuousBlender`` or ``LossInWeightFeeder`` carries
the profiles of its mass flow and composition. A compactor that is given such
an outlet reads them at its own times, on the time axis it shares with the
unit upstream: linearly between the samples, and at the last sample
afterwards. A change of the feed between two reported times still reaches the
hopper and the ribbon. The outlet of the compactor carries the reported times
only, so use ``runtime``, or a ``time_grid`` that resolves the transient, when
the ribbon feeds another unit.

A blender that starts empty delivers nothing at first, and rolls that turn over
an empty hopper would draw more than they are fed. Below, the rolls stand
still while the hopper collects the blend, and are started after 300 s. A
charged hopper, as in the block above, is the other way to start. The feeder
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


   COLLECTING_TIME = 300.0  # [s]
   api_feeder = feeder(0.1 * FEED_FLOW, [1.0, 0.0, 0.0, 0.0, 0.0])
   excipient_feeder = feeder(0.9 * FEED_FLOW, [0.0, 1.0, 0.0, 0.0, 0.0])
   for unit in (api_feeder, excipient_feeder):
       unit.solve_unit(runtime=COLLECTING_TIME)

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
   blender.solve_unit(runtime=COLLECTING_TIME)

   line = compactor(0.0)
   line.Inlet = blender.Outlet
   line.solve_unit(runtime=COLLECTING_TIME)
   collected = line.result.hopper_mass[-1]  # [kg], per species
   print(f"hopper {GRAM_PER_KILOGRAM * collected.sum():.0f} g "
         f"with {100 * collected[0] / collected.sum():.1f} % API")

   line.roll_speed_setpoint = balanced_speed
   line.solve_unit(time_grid=[300.0, 310.0, 330.0, 600.0])
   ribbon = line.result
   for row in (1, 2, 3):
       print(f"{ribbon.time[row]:.0f} s: "
             f"{SECONDS_PER_HOUR * ribbon.mass_flow[row]:.2f} kg/h "
             f"with {100 * ribbon.mass_frac[row, 0]:.1f} % API, "
             f"solid fraction {ribbon.solid_fraction[row]:.3f}")

.. testoutput::

   hopper 758 g with 10.5 % API
   310 s: 9.66 kg/h with 10.5 % API, solid fraction 0.664
   330 s: 10.01 kg/h with 10.4 % API, solid fraction 0.664
   600 s: 10.01 kg/h with 10.2 % API, solid fraction 0.664

The blender holds back more excipient than API, so the powder it has delivered
after 300 s is richer in API than its feeds. The hopper then holds about
4.6 minutes of throughput, and the ribbon approaches the 10 % of the feeds over
a few of those residence times. The blender was solved for 300 s only, so
after that the compactor is fed its last sample.

Limits of the model
-------------------

- The compressibility, the pre-consolidation solid fraction, the relaxation
  factor and the gap compensation are regressed from ribbons of one powder in
  one compactor. They hold over the roll pressures, gaps and speeds of that
  calibration; the 90 bar above is outside it.
- The roll gap stays at its setpoint. The feed screw that a compactor moves to
  hold the gap, and the gap dynamics of Hsu et al. (2010), are not modelled, so
  the rolls set the throughput and the hopper takes the difference from the
  feed.
- The hopper is well mixed and has no capacity limit: where the rolls draw less
  than the feed it fills without bound. A solve in which it would run empty is
  refused.
- The stress and the density between the rolls follow the roll pressure
  without delay. The time constants of 3 s are those of Shahab et al. (2026);
  Hsu et al. (2010) use 6 s, and neither is a measured value of a particular
  compactor.
- The true density is that of the species in the property database, with
  additive volumes, and the mass throughput is proportional to it.
- There is no energy balance: the ribbon takes the temperature and pressure of
  the inlet. An inlet or a charge with a particle size distribution is refused.
  Milling the ribbon into granules is on the :doc:`ribbon_mill` page.
- After the last sample of a feed profile the feed keeps that sample.
- The units are assigned to each other by hand, as above. Connecting them in a
  ``SimulationExec`` flowsheet is not supported yet.
- Eq. 8 of Huang et al. (2024) and Eq. C.6 of Shahab et al. (2026) print the
  integrand of :math:`F` with :math:`1 - s - \cos \theta`. The sign used here
  is that of the distance between the rolls, as in Eq. 5 of Hsu et al. (2010).

References
----------

- Hsu, S.-H.; Reklaitis, G. V.; Venkatasubramanian, V. (2010). Modeling and
  control of roller compaction for pharmaceutical manufacturing. Part I:
  Process dynamics and control framework. *Journal of Pharmaceutical
  Innovation*, 5, 14-23. https://doi.org/10.1007/s12247-010-9076-0
- Huang, Y.-S.; Lagare, R. B.; Bailey, P.; Sixon, D.; Gonzalez, M.; Nagy, Z. K.;
  Reklaitis, G. V. (2024). Hybrid model development and nonlinear model
  predictive control implementation for continuous dry granulation process.
  *Computers and Chemical Engineering*, 183, 108586.
  https://doi.org/10.1016/j.compchemeng.2024.108586
- Johanson, J. R. (1965). A rolling theory for granular solids. *Journal of
  Applied Mechanics*, 32(4), 842-848. https://doi.org/10.1115/1.3627325
- Shahab, M.; Matsunami, K.; Nagy, Z. K.; Reklaitis, G. V. (2026). PharmaPy 2.0:
  Dynamic process modeling and analysis of end-to-end continuous pharmaceutical
  manufacturing. *Computers and Chemical Engineering*, 209, 109593.
  https://doi.org/10.1016/j.compchemeng.2026.109593
