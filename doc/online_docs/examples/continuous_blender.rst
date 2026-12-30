Continuous blender
==================

``ContinuousBlender`` mixes the powder flows of the feeders of a continuous
tableting line and delivers the blend to the next unit. The model follows the
blender of Shahab et al. (2026, Appendix B), whose equations and parameter
values come from Su et al. (2017).

.. important::

   The rate parameters on this page are those of Su et al. (2017), Table 3, and
   Shahab et al. (2026), Table B.6, measured for one API and one excipient in
   one blender. They are **not fitted** to your powders or your blender: fit
   the rates to residence time measurements of your own equipment before you
   rely on the numbers.

Model
-----

The blender is a chain of :math:`N` well-mixed compartments along its axis.
Powder enters the first compartment and leaves from the last. Each species
moves on its own: with :math:`m_i` its mass in compartment :math:`i` [kg],

.. math::

   \frac{dm_1}{dt} &= F_{in} - F_f \, m_1 + F_b \, m_2, \\
   \frac{dm_i}{dt} &= F_f \, (m_{i-1} - m_i) + F_b \, (m_{i+1} - m_i), \\
   \frac{dm_N}{dt} &= F_f \, m_{N-1} - (F_f + F_b) \, m_N, \qquad
   F_{out} = F_f \, m_N.

:math:`F_{in}` and :math:`F_{out}` are the feed and the outlet flow of the
species [kg/s]. :math:`F_f` and :math:`F_b` are its forward and backward rates
[1/s], the fractions of the content of a compartment that move to the next and
to the previous compartment per second. Both are linear in the blender speed
:math:`\omega` [rev/s]:

.. math::

   F_f = a \, \omega + b, \qquad F_b = c \, \omega + d.

At a steady state the holdup of a species is its feed times its mean residence
time, which depends on the two rates and on :math:`N` only. A species with a
longer residence time is richer in the holdup than in the flow.

Rates
-----

``AxialRate`` takes the speed coefficient [1/rev] and the constant [1/s], as one
value for all species or one value per species in the order of the property
database. The two papers give the coefficients per rpm; a coefficient per rev/s
is 60 times larger. Species A and B of the test database stand in for the API
and the excipient, and the three species that are not fed take the excipient
values. The blocks of this page run in order and share their names. They run on
SciPy, so they do not need Assimulo.

.. testcode::

   from pathlib import Path

   import numpy as np

   from PharmaPy.Blenders import AxialRate, ContinuousBlender
   from PharmaPy.Feeders import FeedFactor, LossInWeightFeeder
   from PharmaPy.Phases import SolidPhase
   from PharmaPy.Streams import SolidStream

   for repository_root in (Path.cwd(), *Path.cwd().parents):
       path_data = repository_root / "tests" / "Flowsheet" / "data" / "compound_database.json"
       if path_data.is_file():
           break
   else:
       raise FileNotFoundError("Run this guide inside the PharmaPy checkout.")
   path_data = str(path_data)

   SECONDS_PER_HOUR = 3600.0  # [s/h]
   SECONDS_PER_MINUTE = 60.0  # [s/min]
   GRAM_PER_KILOGRAM = 1000.0  # [g/kg]

   # Per species: A, B, C, D, solvent.
   forward_rate = AxialRate(
       speed_coefficient=SECONDS_PER_MINUTE * np.array(
           [5.0e-3, 2.5e-3, 2.5e-3, 2.5e-3, 2.5e-3]),  # [1/rev]
       constant=[0.1, 0.098, 0.098, 0.098, 0.098])  # [1/s]
   backward_rate = AxialRate(
       speed_coefficient=SECONDS_PER_MINUTE * np.array(
           [6.0e-4, 1.3e-3, 1.3e-3, 1.3e-3, 1.3e-3]))  # [1/rev]
   BLENDER_SPEED = 250.0 / SECONDS_PER_MINUTE  # [rev/s], 250 rpm

   for name, law in (("forward", forward_rate), ("backward", backward_rate)):
       api_rate, excipient_rate = law(BLENDER_SPEED)[:2]  # [1/s]
       print(f"{name}: API {api_rate:.3f} 1/s, excipient {excipient_rate:.3f} 1/s")

.. testoutput::

   forward: API 1.350 1/s, excipient 0.723 1/s
   backward: API 0.150 1/s, excipient 0.325 1/s

Start-up
--------

Assign one or more ``SolidStream`` objects to ``Inlets``. The blender starts
empty, as in Shahab et al. (2026). ``solve_unit`` takes a ``runtime`` or a
``time_grid`` [s], and a second call continues from the end of the first; the
inlets and the blender speed can be changed in between.

Inlet flows must be finite and nonnegative. Supply finite, nonnegative
mass fractions that sum to one within roundoff whenever powder flows.
The blender checks both constant streams and sampled profiles again at
each solve. If validation, integration or outlet construction fails, the
previous result and holdup remain available for a retry.

.. testcode::

   API_FLOW = 1.0 / SECONDS_PER_HOUR  # [kg/s], 1 kg/h
   EXCIPIENT_FLOW = 9.0 / SECONDS_PER_HOUR  # [kg/s], 9 kg/h
   PURE_API = [1.0, 0.0, 0.0, 0.0, 0.0]  # [-], mass fractions
   PURE_EXCIPIENT = [0.0, 1.0, 0.0, 0.0, 0.0]  # [-], mass fractions


   def blender(**options):
       """Build the blender; ``options`` are its other arguments."""
       return ContinuousBlender(num_compartments=10,
                                forward_rate=forward_rate,
                                backward_rate=backward_rate,
                                blender_speed=BLENDER_SPEED, **options)


   def report(result, row):
       """Print the outlet of one reported time."""
       print(f"{result.time[row]:.0f} s: "
             f"{SECONDS_PER_HOUR * result.mass_flow[row]:.2f} kg/h "
             f"with {100 * result.mass_frac[row, 0]:.1f} % API")


   constant_feeds = [
       SolidStream(path_data, mass_flow=API_FLOW, mass_frac=PURE_API),
       SolidStream(path_data, mass_flow=EXCIPIENT_FLOW,
                   mass_frac=PURE_EXCIPIENT)]
   start_up = blender()
   start_up.Inlets = constant_feeds
   start_up.solve_unit(time_grid=[0.0, 5.0, 20.0, 300.0])
   for row in (1, 2, 3):
       report(start_up.result, row)
   holdup = start_up.result.holdup[-1]  # [kg], per species
   print(f"holdup {GRAM_PER_KILOGRAM * holdup.sum():.1f} g "
         f"with {100 * holdup[0] / holdup.sum():.1f} % API")

.. testoutput::

   5 s: 0.13 kg/h with 88.0 % API
   20 s: 5.20 kg/h with 19.2 % API
   300 s: 10.00 kg/h with 10.0 % API
   holdup 60.0 g with 3.8 % API

The API moves faster than the excipient, so the first powder that leaves an
empty blender is mostly API, and the settled holdup is leaner in API than the
flow. ``result`` holds the profiles ``time`` [s], ``compartment_mass`` [kg],
``holdup`` [kg] per species, ``mass_flow`` [kg/s] and ``mass_frac`` [-] of the
outlet. ``Outlet`` is a ``SolidStream`` with the final flow and composition.

At zero flow, the reported composition is a placeholder. It uses the
composition of the powder fed over the solve, or the initial holdup during
washout. Negative compartment masses within the solver's absolute tolerance
are set to zero. A larger deficit stops the solve. During washout, once all
compartment masses fall below that resolution, the blender reports empty.

With ``initial_holdup="steady_state"`` the first solve starts from the holdup
that its feed keeps unchanged, so that the start-up is skipped.

.. testcode::

   steady = blender(initial_holdup="steady_state")
   steady.Inlets = constant_feeds
   steady.solve_unit(time_grid=[0.0, 5.0])
   for row in (0, 1):
       report(steady.result, row)

.. testoutput::

   0 s: 10.00 kg/h with 10.0 % API
   5 s: 10.00 kg/h with 10.0 % API

Fed by feeders
--------------

The outlet of a solved ``LossInWeightFeeder`` carries the profiles of its mass
flow and composition. A blender that is given such outlets reads them at its
own times, on the time axis it shares with the feeders: linearly between their
samples, and at their last sample afterwards. The integration is restarted at
every sample, so that a short disturbance of a feed is not stepped over.
Even with a sparse feeder ``time_grid``, the feeder outlet carries all solver
steps from the start of the solve, including the refill switches. Only the
feeder's reports follow that grid. The blender outlet carries its reported
samples, so use ``runtime`` or a grid that resolves the transient when passing
the blend to another unit.

Below, the excipient feeder is refilled after about 1000 s. The feeder values
are those of the :doc:`loss_in_weight_feeder` page.

.. testcode::

   feed_factor = FeedFactor.from_vertical_stress(
       screw_pitch_volume=1.5e-6,  # [m**3/rev]
       density_unstressed=330.0,  # [kg/m**3]
       density_saturated=400.0,  # [kg/m**3]
       density_constant=200.0,  # [Pa]
       hopper_area=0.07)  # [m**2]


   def feeder(setpoint, powder, **refill):
       """Build a feeder charged with 5 kg of ``powder``."""
       unit = LossInWeightFeeder(feed_factor, setpoint,
                                 proportional_gain=180.0,  # [rev/kg]
                                 integral_gain=300.0,  # [rev/(kg s)]
                                 **refill)
       unit.Phases = SolidPhase(path_data, mass=5.0, mass_frac=powder)
       return unit


   api_feeder = feeder(API_FLOW, PURE_API)
   excipient_feeder = feeder(EXCIPIENT_FLOW, PURE_EXCIPIENT,
                             refill_start_mass=2.5,  # [kg]
                             refill_stop_mass=4.5,  # [kg]
                             refill_mass_flow=0.2)  # [kg/s]
   RUNTIME = 1100.0  # [s]
   for unit in (api_feeder, excipient_feeder):
       unit.solve_unit(runtime=RUNTIME)

   line = blender()
   line.Inlets = [api_feeder.Outlet, excipient_feeder.Outlet]
   line.solve_unit(time_grid=np.linspace(0.0, RUNTIME, 2201))  # every 0.5 s

   blend = line.result
   settled = blend.time > 900.0  # [s], after the start-up
   total_flow = API_FLOW + EXCIPIENT_FLOW  # [kg/s]
   feed_bump = excipient_feeder.result.mass_flow.max() \
       - EXCIPIENT_FLOW  # [kg/s]
   blend_bump = blend.mass_flow[settled].max() - total_flow  # [kg/s]
   print(f"total feed up to {100 * feed_bump / total_flow:.2f} % "
         "over the setpoint")
   print(f"blend up to {100 * blend_bump / total_flow:.2f} % "
         "over the setpoint, "
         f"API down to {100 * blend.mass_frac[settled, 0].min():.2f} %")

.. testoutput::

   total feed up to 0.86 % over the setpoint
   blend up to 0.41 % over the setpoint, API down to 9.96 %

The refill makes the excipient feeder overfeed for a few seconds. The blender
spreads that disturbance over its residence time, so the blend shows less than
half of it, together with a dip of its API fraction.

A :doc:`roller_compactor` or a :doc:`tablet_press` that is given the outlet of
the blender reads its profiles in the same way.

Comparison with Fig. 5a
~~~~~~~~~~~~~~~~~~~~~~~

Shahab et al. (2026, p. 9, Fig. 5a) plot simulated **flows**. Reading the
curves against the 200 s and 2 kg/h tick intervals gives these approximate
landmarks. The guide values below use the two solved feeders above.

.. list-table::
   :header-rows: 1

   * - Landmark
     - Fig. 5a (approximate)
     - Guide
   * - Inflow and outflow first reach 8 kg/h
     - 10 s and 35 s
     - 9 s and 37 s
   * - Inflow and outflow at 200 s
     - Both 10 kg/h
     - Both 10.00 kg/h
   * - Inflow peak near the refill at 1000 s
     - About 10.2 kg/h
     - 10.09 kg/h
   * - Outflow during the refill response
     - Near 10 kg/h, with a much smaller rise
     - Peak of 10.04 kg/h at 1033 s

The guide refills over about 10 s. To approximate the abrupt refill in
Fig. 4, change only ``refill_mass_flow`` from 0.2 to 20 kg/s, so the 2 kg
rise takes about 0.1 s. The predicted inflow peak then rises to 10.19 kg/h
and the outflow still peaks at 10.04 kg/h, about 4 s earlier. The guide
also uses continuous PI control (see :doc:`loss_in_weight_feeder`). The
plot supports the startup delay, settled throughput and damping. Its line
width precludes a precise outlet peak comparison. The 9.96 % API minimum
is a prediction of the guide model. Fig. 5a gives no composition data.

Limits of the model
-------------------

- The species move independently, each at its own rates. The papers fit
  different rates to the API and to the excipient, which is what makes an empty
  blender discharge the API first; that start-up composition is a property of
  the fitted rates, not a measured one.
- The radial compartments of Su et al. (2017) are left out. The implementation
  behind Shahab et al. (2026) spreads the feed evenly over them, and they then
  stay equal, so the outlet is that of the axial chain. The model therefore
  gives no measure of the mixing across the blender.
- The rates do not depend on the holdup, so the blender does not fill up or
  choke.
- There is no energy balance: the inlets must share one temperature and
  pressure, which the outlet takes. Inlets with a particle size distribution
  are refused.
- After the last sample of a feed profile the feed keeps that sample. A blender
  that is solved for longer than its feeders is therefore fed their final
  flows.
- The feeders are assigned to the blender by hand, as above. Connecting them in
  a ``SimulationExec`` flowsheet is not supported yet.

References
----------

- Portillo, P. M.; Muzzio, F. J.; Ierapetritou, M. G. (2008). Using compartment
  modeling to investigate mixing behavior of a continuous mixer. *Journal of
  Pharmaceutical Innovation*, 3(3), 161-174.
  https://doi.org/10.1007/s12247-008-9036-0
- Shahab, M.; Matsunami, K.; Nagy, Z. K.; Reklaitis, G. V. (2026). PharmaPy 2.0:
  Dynamic process modeling and analysis of end-to-end continuous pharmaceutical
  manufacturing. *Computers and Chemical Engineering*, 209, 109593.
  https://doi.org/10.1016/j.compchemeng.2026.109593
- Su, Q.; Moreno, M.; Giridhar, A.; Reklaitis, G. V.; Nagy, Z. K. (2017). A
  systematic framework for process control design and risk analysis in
  continuous pharmaceutical solid-dosage manufacturing. *Journal of
  Pharmaceutical Innovation*, 12(4), 327-346.
  https://doi.org/10.1007/s12247-017-9297-6
