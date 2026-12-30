Loss-in-weight feeder
=====================

``LossInWeightFeeder`` is a screw feeder that holds a powder mass-flow setpoint
while its hopper empties and is refilled. It is the source unit of a continuous
tableting line and the first drug-product unit in PharmaPy. The model follows
the feeder of Shahab et al. (2026, Appendix A), whose equations come from Tian
et al. (2019) and Wang et al. (2017).

.. important::

   The parameter values on this page are those of Shahab et al. (2026), Table
   A.5, with the two densities in the order of the authors' implementation
   (see `Source of the parameter values`_). They are **not fitted** to a
   particular powder or feeder: fit the feed factor and the controller gains to
   calibration runs of your own feeder before you rely on the numbers.

Model
-----

The screw delivers the feed factor :math:`f\!f` [kg/rev], the powder mass moved
per screw revolution, times the screw speed :math:`u` [rev/s]. The powder
entering the screw is denser under a fuller hopper, so the feed factor rises
with the hopper mass :math:`W` [kg] (Wang et al., 2017, Eq. 3):

.. math::

   f\!f(W) = f\!f_{sat} - (f\!f_{sat} - f\!f_{min}) \, e^{-\lambda W}.

A proportional-integral controller on the delivered mass flow :math:`F` [kg/s]
sets the screw speed, and the hopper loses what the screw delivers and gains the
refill flow :math:`F_r` [kg/s]:

.. math::

   F = f\!f(W) \, u, \qquad
   u = K_p \, (F_{set} - F) + I, \qquad
   \frac{dI}{dt} = K_i \, (F_{set} - F), \qquad
   \frac{dW}{dt} = F_r - F.

:math:`K_p` [rev/kg] and :math:`K_i` [rev/(kg s)] are the controller gains and
:math:`I` [rev/s] is the integral term. The flow approaches the setpoint with
the time constant :math:`(1 + K_p f\!f) / (K_i f\!f)`, and the screw speed then
follows :math:`F_{set} / f\!f(W)`: it rises as the hopper empties.

The screw only turns forward. After a setpoint cut between two solves the
control law can ask for a negative speed; the screw then stands still, and
:math:`I` restarts from :math:`-K_p F_{set}`, the value for zero speed, so that
the flow rises from zero without a delay when the setpoint asks for powder.

Feed factor
-----------

``FeedFactor`` takes the saturated value, the minimum value and the decay
constant :math:`\lambda` [1/kg]. ``FeedFactor.from_vertical_stress`` builds the
same law from the effective density of the powder under the weight of the
hopper content (Tian et al., 2019, Eqs. 2 to 4), the form used by Shahab et al.
(2026). The blocks of this page run in order and share their names. They run on
SciPy, so they do not need Assimulo.

.. testcode::

   from pathlib import Path

   import numpy as np

   from PharmaPy.Feeders import FeedFactor, LossInWeightFeeder
   from PharmaPy.Phases import SolidPhase
   from PharmaPy.SimExec import SimulationExec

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

   feed_factor = FeedFactor.from_vertical_stress(
       screw_pitch_volume=1.5e-6,  # [m**3/rev]
       density_unstressed=330.0,  # [kg/m**3]
       density_saturated=400.0,  # [kg/m**3]
       density_constant=200.0,  # [Pa]
       hopper_area=0.07)  # [m**2]
   for hopper_mass in (5.0, 2.5):  # [kg]
       print(f"{hopper_mass} kg in the hopper: "
             f"{GRAM_PER_KILOGRAM * feed_factor(hopper_mass):.3f} g/rev")

.. testoutput::

   5.0 kg in the hopper: 0.597 g/rev
   2.5 kg in the hopper: 0.582 g/rev

Discharge
---------

Charge the hopper through ``Phases`` with one ``SolidPhase``. Two species of
the test database stand in for an API and an excipient. The gains are those of
the implementation behind Shahab et al. (2026): 3.0 rpm per kg/h and 5.0 rpm per
kg/h and second. ``solve_unit`` takes a ``runtime`` or a ``time_grid`` [s], and
a second call continues from the end of the first.

.. testcode::

   SETPOINT = 9.0 / SECONDS_PER_HOUR  # [kg/s], 9 kg/h
   CHARGE = 5.0  # [kg]
   POWDER = [0.1, 0.9, 0.0, 0.0, 0.0]  # [-], mass fractions of A, B, C, D, solvent
   # 1 rpm/(kg/h) = (1/60 rev/s) / (1/3600 kg/s) = 60 rev/kg
   GAIN_TO_SI = SECONDS_PER_HOUR / SECONDS_PER_MINUTE  # [(rev/kg)/(rpm/(kg/h))]
   PROPORTIONAL_GAIN = 3.0 * GAIN_TO_SI  # [rev/kg], 180
   INTEGRAL_GAIN = 5.0 * GAIN_TO_SI  # [rev/(kg s)], 300


   def feeder(**settings):
       """Build a charged feeder; ``settings`` are refill settings."""
       unit = LossInWeightFeeder(feed_factor, SETPOINT,
                                 proportional_gain=PROPORTIONAL_GAIN,
                                 integral_gain=INTEGRAL_GAIN,
                                 **settings)
       unit.Phases = SolidPhase(path_data, mass=CHARGE, mass_frac=POWDER)
       return unit


   discharge = feeder()
   discharge.solve_unit(runtime=1000.0)
   result = discharge.result
   print(f"hopper {result.mass[-1]:.2f} kg, "
         f"screw {SECONDS_PER_MINUTE * result.screw_speed[-1]:.0f} rpm, "
         f"flow {SECONDS_PER_HOUR * result.mass_flow[-1]:.2f} kg/h")

.. testoutput::

   hopper 2.51 kg, screw 258 rpm, flow 9.00 kg/h

``result`` holds the profiles ``time`` [s], ``mass`` [kg], ``integral_term``
[rev/s], ``refilled_mass`` [kg], ``feed_factor`` [kg/rev], ``screw_speed``
[rev/s] and ``mass_flow`` [kg/s]. ``Outlet`` is a ``SolidStream`` with the final
mass flow and the composition of the charge. A solve in which the hopper would
run empty raises an error and leaves the feeder unchanged.

A size distribution or moments of the charge follow the powder to the outlet.
They must describe the mass of the charge, otherwise ``Phases`` refuses it.

Refill
------

With the three refill settings, powder enters the hopper at
``refill_mass_flow`` from the time the hopper mass falls to
``refill_start_mass`` until it rises to ``refill_stop_mass``. The feed factor
rises during the refill, so the feeder overfeeds until the controller has
slowed the screw.

A feeder that measures its flow from the loss of hopper weight cannot do so
while the hopper is refilled. ``hold_screw_speed_during_refill=True`` keeps the
screw at the speed it had when the refill started, and the overfeed is then the
full rise of the feed factor. The refill flow below, which fills the hopper in
about 10 s, is an assumption.

.. testcode::

   REFILL = dict(refill_start_mass=2.5,  # [kg]
                 refill_stop_mass=4.5,  # [kg]
                 refill_mass_flow=0.2)  # [kg/s]
   time_grid = np.linspace(0.0, 1100.0, 11001)  # [s], every 0.1 s

   for hold in (False, True):
       unit = feeder(hold_screw_speed_during_refill=hold, **REFILL)
       unit.solve_unit(time_grid=time_grid)
       result = unit.result
       refilling = np.diff(result.refilled_mass) > 0
       refill_start = result.time[:-1][refilling][0]  # [s]
       overfeed = result.mass_flow.max() / SETPOINT - 1  # [-]
       print(f"{'screw speed held' if hold else 'controller active'}: "
             f"refill starts at {refill_start:.0f} s and adds "
             f"{result.refilled_mass[-1]:.2f} kg, "
             f"flow up to {100 * overfeed:.1f} % over the setpoint")

.. testoutput::

   controller active: refill starts at 1006 s and adds 2.03 kg, flow up to 1.0 % over the setpoint
   screw speed held: refill starts at 1006 s and adds 2.03 kg, flow up to 2.3 % over the setpoint

The refill adds a little more than the 2 kg between the two levels, because it
also replaces what the screw delivers while it runs. A large refill flow
approaches the instant refill of Shahab et al. (2026).

In a flowsheet
--------------

The feeder runs in ``SimulationExec`` as a source unit. The raw material table
reports the charge as the initial holdup and the powder added by refills as an
inlet. A new charge between two solves replaces the content of the hopper: the
table then reports the new charge instead of the first one, and the powder that
earlier refills added keeps its composition.

.. testcode::

   sheet = SimulationExec(path_data, flowsheet={"F01": []})
   sheet.F01 = feeder(**REFILL)
   sheet.SolveFlowsheet(kwargs_run={"F01": {"runtime": 1100.0}}, verbose=False)

   raw_materials = sheet.GetRawMaterials()
   for (_, source, _), mass in raw_materials["mass"].items():
       print(f"{source}: {mass:.2f} kg")

.. testoutput::

   Inlet_0: 2.03 kg
   Initial_holdup: 5.00 kg

Source of the parameter values
------------------------------

Shahab et al. (2026) print neither the controller gains nor the order of the two
densities that gives their Fig. 4. Both come from ``Feeder_model.py``, the
authors' unpublished script. It has no revision number; the copy used here was
received on 10 December 2026 and has the SHA-256 checksum
``07e786cb8debeba48546f524da00e068bf57f9572da9a06ed04c2b21d407f004``.

.. list-table::
   :header-rows: 1

   * - Value in ``Feeder_model.py``
     - Where
     - Value on this page
   * - ``rho_ini = 0.33``, ``rho_sat = 0.4`` g/cm\ :sup:`3`
     - ``ff_decay``
     - 330 and 400 kg/m\ :sup:`3`; Table A.5 prints them the other way round
   * - ``Kp = 3.0`` rpm/(kg/h)
     - ``PID(3.0, 5.0, 0.1, ...)`` in ``solve_UO_EXCP``
     - 3.0 x 3600 / 60 = 180 rev/kg
   * - ``Ki = 5.0`` rpm/(kg/h)/s
     - same call
     - 5.0 x 3600 / 60 = 300 rev/(kg s)
   * - ``Kd = 0.1`` rpm s/(kg/h), ``offset = 1`` rpm
     - same call and ``PID``
     - not used: the controller here has no derivative term and no bias

The excipient feeder of Fig. 4 delivers 9 kg/h from a 5 kg charge. The script
gives screw speeds of 251.4 rpm at 100 s and 257.3 rpm at 1000 s, and refills at
1005 s. The discharge above gives:

.. testcode::

   profile = discharge.result
   for time in (100.0, 1000.0):  # [s]
       speed = np.interp(time, profile.time, profile.screw_speed)  # [rev/s]
       print(f"{time:.0f} s: {SECONDS_PER_MINUTE * speed:.1f} rpm")

.. testoutput::

   100 s: 251.5 rpm
   1000 s: 257.7 rpm

With the densities in the printed order the screw would run at about 301 rpm and
slow down as the hopper empties, unlike in Fig. 4.

Limits of the model
-------------------

- The controller sees the delivered mass flow without noise or delay, and the
  screw follows the commanded speed at once. The implementation behind Shahab
  et al. (2026) uses a discrete controller sampled every second; the continuous
  one here has the same proportional and integral gains.
- The screw speed has no upper limit.
- The impeller term of Tian et al. (2019, Eq. 4) is left out. The
  implementation behind Shahab et al. (2026) evaluates it at a fixed time, where
  it changes the effective density by less than 0.2 %.
- The refill powder is the powder of the charge. After a held refill, control
  resumes from the held speed without a step, which is an assumption. So is the
  restart from rest after a setpoint cut.
- ``Outlet`` carries the mass-flow and composition profiles of the last solve,
  which a :doc:`continuous_blender` reads when it is given that outlet.
  The outlet samples every solver step, including refill switches, even
  when ``time_grid`` requests only a few rows in ``result``. The feeder
  cannot yet feed another unit through the connections of a
  ``SimulationExec`` flowsheet.

References
----------

- Shahab, M.; Matsunami, K.; Nagy, Z. K.; Reklaitis, G. V. (2026). PharmaPy 2.0:
  Dynamic process modeling and analysis of end-to-end continuous pharmaceutical
  manufacturing. *Computers and Chemical Engineering*, 209, 109593.
  https://doi.org/10.1016/j.compchemeng.2026.109593
- Tian, G.; Koolivand, A.; Arden, N. S.; Lee, S.; O'Connor, T. F. (2019). Quality
  risk assessment and mitigation of pharmaceutical continuous manufacturing using
  flowsheet modeling approach. *Computers and Chemical Engineering*, 129, 106508.
  https://doi.org/10.1016/j.compchemeng.2019.06.033
- Wang, Z.; Escotet-Espinoza, M. S.; Ierapetritou, M. (2017). Process analysis and
  optimization of continuous pharmaceutical manufacturing using flowsheet models.
  *Computers and Chemical Engineering*, 107, 77-91.
  https://doi.org/10.1016/j.compchemeng.2017.02.030
