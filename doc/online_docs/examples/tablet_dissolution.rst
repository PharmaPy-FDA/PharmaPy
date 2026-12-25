Tablet dissolution
==================

``DissolvingTablet`` estimates the fraction of the drug of a tablet that has
dissolved in time. It takes two steps: the liquid enters the pores of the
tablet and releases the crystals of the drug, and the released crystals
dissolve. This is the two-stage model of Ferdoush and Gonzalez (2024), with the
laws of Yang et al. (2026) for tablets made by direct compression as
alternatives; the two population balances of the latter are the dissolution
model of Shahab et al. (2026, Eqs. 6 to 8). ``SinkDissolution`` builds the
tablets from the crystals, the liquid and the tablets of a ``TabletPress``.

.. important::

   The model holds under sink conditions: the liquid stays far from saturation
   while the tablet dissolves. The parameters of the pores and of the crystals
   are not measured: the sources fit them to dissolution profiles of their own
   tablets. The crystal sizes on this page are examples and are **not
   measured**. Fit the parameters to dissolution data of your own formulation
   before you rely on the numbers.

Model
-----

A liquid enters the pores of a tablet by capillary action to a depth
:math:`x` that grows with the square root of time, the Washburn equation
(Ferdoush and Gonzalez, 2024, Eq. 19; Yang et al., 2026, Eq. 13),

.. math::

   x = \sqrt{K t}, \qquad K = \frac{r_e \, \gamma \cos \theta}{2 \eta},

with the surface tension :math:`\gamma` and the viscosity :math:`\eta` of the
liquid, the contact angle :math:`\theta` between the liquid and the solid, and
the effective capillary radius :math:`r_e` of the pores. The radius is the one
parameter that is fitted to the dissolution of tablets. It rises with the
porosity :math:`\varepsilon` of the tablet, and each source gives a law for
it:

.. math::

   r_e = r_c \exp \left( a \, \frac{\varepsilon - \varepsilon_c}
   {\varepsilon} \right)
   \qquad \text{or} \qquad
   r_e = r_c \, \frac{\varepsilon^3}{(1 - \varepsilon)^2} .

The first is ``exponential_capillary_radius`` (Ferdoush and Gonzalez, 2024, Eq.
29), up to the porosity :math:`\varepsilon_c` at which the powder no longer
forms a tablet. The second is ``kozeny_carman_capillary_radius`` (Yang et al.,
2026, Eq. 14).

The tablet releases its drug as the liquid advances, by one of two laws. In
``WettingFront`` the liquid enters a flat-faced cylinder of diameter :math:`D`
and height :math:`H` from all of its surface, and the drug of the wet part is
released (Ferdoush and Gonzalez, 2024, Eq. 21):

.. math::

   R = 1 - \left( 1 - \frac{2 x}{D} \right)^2
   \left( 1 - \frac{2 x}{H} \right),

until the fronts meet at the depth :math:`\min(D, H) / 2`, when the tablet is
wet. In ``FirstOrderRelease`` the crystals that are still bound leave the
tablet in proportion to their number, at the rate of penetration over a length
of the pores (Yang et al., 2026, Eqs. 13 and 16):

.. math::

   R = 1 - \exp \left( - \frac{x}{L_p} \right), \qquad
   L_p = (\varepsilon V)^{1/3},

with the volume :math:`V` of the tablet. This release slows down without an
end.

A released crystal of size :math:`L` shrinks at a rate that may depend on its
size,

.. math::

   \frac{dL}{dt} = - k \left( \frac{L}{L_{ref}} \right)^p ,

with :math:`p = 0` in Ferdoush and Gonzalez (2024), who neglect the size
dependence of their Eq. 6, and with :math:`L_{ref}` of one micrometre in Yang
et al. (2026, Eq. 6). ``CrystalDissolution`` solves the population balance of
the crystals along its characteristics, without a size grid of its own: with the
fraction :math:`f_i` of the volume of the crystals at the initial size
:math:`L_{0,i}`, the dissolved fraction of loose crystals after a time
:math:`t` in the liquid is

.. math::

   F_c(t) = 1 - \sum_i f_i \left( \frac{L_i(t)}{L_{0,i}} \right)^3 .

Each crystal of a tablet starts to dissolve when it is released, so the
dissolved fraction of the drug of the tablet is the convolution of the two
steps (Ferdoush and Gonzalez, 2024, Eq. 23):

.. math::

   F(t) = \int_0^t \frac{dR}{d\tau} \, F_c(t - \tau) \, d\tau .

``DissolvingTablet`` evaluates it with a Gauss-Legendre rule in the depth of
the liquid front.

Crystals
--------

``CrystalDissolution`` takes the sizes of the crystals and the fraction of
their volume at each size, or reads them with ``from_solid_phase`` from a
``SolidPhase`` that has a size distribution, such as the crystals that leave a
crystallizer. Sizes and rates are in metres and metres per second, except the
grid of a ``SolidPhase``, which PharmaPy keeps in micrometres. The blocks of
this page run in order and share their names. They run on SciPy, so they do not
need Assimulo.

The crystals below are an example: lognormal by number with a median of 60 um
and a geometric standard deviation of 1.5, on a grid of 1 to 500 um, as on the
:doc:`content_uniformity` page. The two rate laws are those that the sources
fit to the dissolution of acetaminophen powder: a constant rate of 30.9 um/min
(Ferdoush and Gonzalez, 2024, Table 1), and a rate of 0.0308 um/s at one
micrometre with an exponent of 0.61 (Yang et al., 2026, Table 4).

.. testcode::

   import functools
   import json
   from pathlib import Path
   import tempfile

   import numpy as np

   from PharmaPy.Phases import SolidPhase
   from PharmaPy.Streams import SolidStream
   from PharmaPy.TabletDissolution import (CrystalDissolution,
                                           SinkDissolution, WettingFront,
                                           exponential_capillary_radius,
                                           kozeny_carman_capillary_radius,
                                           penetration_coefficient)
   from PharmaPy.TabletPresses import (DieTooling, FillingEfficacy,
                                       TabletCompaction, TabletPress)

   for repository_root in (Path.cwd(), *Path.cwd().parents):
       shipped_data = repository_root / "tests" / "Flowsheet" / "data" / "compound_database.json"
       if shipped_data.is_file():
           break
   else:
       raise FileNotFoundError("Run this guide inside the PharmaPy checkout.")

   METRE_PER_MICROMETRE = 1.0e-6  # [m/um]
   METRE_PER_NANOMETRE = 1.0e-9  # [m/nm]
   METRE_PER_MILLIMETRE = 1.0e-3  # [m/mm]
   KILOGRAM_PER_MILLIGRAM = 1.0e-6  # [kg/mg]
   SECONDS_PER_MINUTE = 60.0  # [s/min]

   API_DENSITY = 1460.0  # [kg/m**3], true density
   EXCIPIENT_DENSITY = 1280.0  # [kg/m**3], true density
   with open(shipped_data) as database:
       compounds = json.load(database)
   compounds["A"]["rho_solid"] = API_DENSITY
   compounds["B"]["rho_solid"] = EXCIPIENT_DENSITY
   database_folder = tempfile.TemporaryDirectory()
   path_data = str(Path(database_folder.name) / "compound_database.json")
   with open(path_data, "w") as database:
       json.dump(compounds, database)

   # Example crystals. Only the shape of the number density counts: its
   # scale cancels in the fractions of the volume.
   size_grid = np.arange(1.0, 501.0)  # [um]
   NUMBER_MEDIAN = 60.0  # [um]
   CRYSTAL_WIDTH = 1.5  # [-], geometric standard deviation
   number_density = np.exp(
       -np.log(size_grid / NUMBER_MEDIAN) ** 2
       / (2 * np.log(CRYSTAL_WIDTH) ** 2)) / size_grid  # [#/um]
   api_crystals = SolidPhase(path_data, x_distrib=size_grid,
                             distrib=number_density,
                             mass_frac=[1.0, 0.0, 0.0, 0.0, 0.0])

   # Acetaminophen: Ferdoush and Gonzalez (2024), Table 1, and Yang et al.
   # (2026), Table 4.
   constant_rate = CrystalDissolution.from_solid_phase(
       api_crystals,
       rate_coefficient=30.9 * METRE_PER_MICROMETRE / SECONDS_PER_MINUTE)
   crystals = CrystalDissolution.from_solid_phase(
       api_crystals,
       rate_coefficient=0.0308 * METRE_PER_MICROMETRE,  # [m/s]
       exponent=0.61)  # [-]

   powder_times = np.array([30.0, 60.0, 120.0, 300.0])  # [s]
   for name, law in (("constant rate", constant_rate),
                     ("size-dependent rate", crystals)):
       dissolved = law.dissolved_fraction(powder_times)  # [-]
       print(f"{name}: " + ", ".join(
           f"{100 * fraction:.1f} %" for fraction in dissolved)
           + f", all in {law.dissolution_time:.0f} s")

.. testoutput::

   constant rate: 41.7 %, 67.7 %, 91.0 %, 99.8 %, all in 971 s
   size-dependent rate: 38.2 %, 62.8 %, 87.6 %, 99.8 %, all in 940 s

The two laws agree at a size of 100 um, where the second gives
:math:`0.0308 \cdot 100^{0.61} = 0.511` um/s against the 0.515 um/s of the
first, and differ on both sides of it: with the exponent, small crystals
dissolve more slowly and large ones faster. The rate coefficient belongs to
the measure of size in which it was fitted, a diameter in both sources, and to
the liquid and the stirring of that fit.

A tablet
--------

``SinkDissolution`` gathers the crystals, the liquid and the two laws, and its
``tablet`` builds the ``DissolvingTablet`` of a flat-faced cylinder from its
diameter, its height and its porosity. The capillary radius law is a function
of the porosity: one of the two of this module with its parameters bound by
``functools.partial``, or any other. The contact angle is in radians. The
solubility of the drug and the volume of the liquid do not change the
dissolved fraction: they say whether the liquid stays far from saturation, see
`Sink conditions`_.

The tablet below is an example of 6 mm by 5 mm with the parameters that
Ferdoush and Gonzalez (2024) report for acetaminophen in microcrystalline
cellulose: water with a contact angle of 64.3 degrees (their Table 2) and a
capillary radius of 9.75 nm at the critical porosity of 0.43, with an exponent
of 0.36 (their Section 5.2). The liquid is the 900 mL of their test, and
acetaminophen dissolves to 20 mg/mL in water at 37 C (Yang et al., 2026,
Section 4.1).

.. testcode::

   SURFACE_TENSION = 72.3e-3  # [N/m]
   VISCOSITY = 1.002e-3  # [Pa s]
   SOLUBILITY = 20.0  # [kg/m**3], 20 mg/mL
   MEDIUM_VOLUME = 900.0e-6  # [m**3], 900 mL

   dissolution = SinkDissolution(
       crystals,
       capillary_radius=functools.partial(
           exponential_capillary_radius,
           critical_radius=9.75 * METRE_PER_NANOMETRE,  # [m]
           critical_porosity=0.43,  # [-]
           exponent=0.36),  # [-]
       surface_tension=SURFACE_TENSION,
       contact_angle=np.deg2rad(64.3),  # [rad]
       viscosity=VISCOSITY,
       solubility=SOLUBILITY,
       medium_volume=MEDIUM_VOLUME)

   TABLET_DIAMETER = 6.0 * METRE_PER_MILLIMETRE  # [m]
   TABLET_HEIGHT = 5.0 * METRE_PER_MILLIMETRE  # [m]
   tablet = dissolution.tablet(TABLET_DIAMETER, TABLET_HEIGHT,
                               porosity=0.30)
   print(f"wet in {tablet.release.wetting_time:.0f} s")
   test_times = np.array([10.0, 20.0, 40.0, 60.0, 120.0, 300.0])  # [s]
   released = tablet.release.released_fraction(test_times)  # [-]
   dissolved = tablet.dissolved_fraction(test_times)  # [-]
   for time, wet, done in zip(test_times, released, dissolved):
       print(f"{time:.0f} s: released {100 * wet:.1f} %, dissolved "
             f"{100 * done:.1f} %")
   half, most = tablet.time_to_dissolve([0.5, 0.8])  # [s]
   print(f"50 % dissolved in {half:.0f} s, 80 % in {most:.0f} s")

.. testoutput::

   wet in 48 s
   10 s: released 79.2 %, dissolved 8.7 %
   20 s: released 92.5 %, dissolved 20.3 %
   40 s: released 99.5 %, dissolved 41.7 %
   60 s: released 100.0 %, dissolved 58.3 %
   120 s: released 100.0 %, dissolved 85.9 %
   300 s: released 100.0 %, dissolved 99.8 %
   50 % dissolved in 49 s, 80 % in 101 s

The tablet is wet after 48 s, but its crystals need longer: the dissolved
fraction stays below the released fraction by the crystals that are in the
liquid and have not dissolved yet. ``time_to_dissolve`` gives the time at which
a fraction of the drug has dissolved. At a fraction of 0.5 it is the
dissolution time :math:`t_{50}` of Shahab et al. (2026), who take a value below
5 minutes as feasible (their Table 2).

Porosity and release law
------------------------

A denser tablet has narrower pores, takes up the liquid more slowly and
dissolves later. The block below presses the same tablet to four porosities
and compares the two models. The second takes the first-order release with the
capillary radius coefficient of 5.46 um and the contact angle of 88.2 degrees
of Yang et al. (2026, Tables 3 and 8), for tablets of 10 % acetaminophen in
microcrystalline cellulose made by direct compression.

.. testcode::

   pore_release = SinkDissolution(
       crystals,
       capillary_radius=functools.partial(
           kozeny_carman_capillary_radius,
           radius_coefficient=5.46 * METRE_PER_MICROMETRE),  # [m]
       surface_tension=SURFACE_TENSION,
       contact_angle=np.deg2rad(88.2),  # [rad]
       viscosity=VISCOSITY,
       solubility=SOLUBILITY,
       medium_volume=MEDIUM_VOLUME,
       release="first_order")

   for porosity in (0.15, 0.20, 0.30, 0.40):
       front = dissolution.tablet(TABLET_DIAMETER, TABLET_HEIGHT, porosity)
       pores = pore_release.tablet(TABLET_DIAMETER, TABLET_HEIGHT, porosity)
       print(f"porosity {porosity:.2f}: wetting front wet in "
             f"{front.release.wetting_time:.0f} s, 80 % dissolved in "
             f"{front.time_to_dissolve(0.8):.0f} s; first order 80 % in "
             f"{pores.time_to_dissolve(0.8):.0f} s")

.. testoutput::

   porosity 0.15: wetting front wet in 80 s, 80 % dissolved in 106 s; first order 80 % in 748 s
   porosity 0.20: wetting front wet in 62 s, 80 % dissolved in 103 s; first order 80 % in 377 s
   porosity 0.30: wetting front wet in 48 s, 80 % dissolved in 101 s; first order 80 % in 180 s
   porosity 0.40: wetting front wet in 42 s, 80 % dissolved in 100 s; first order 80 % in 130 s

The two models were fitted to different tablets and need not agree. From the
lowest to the highest of these porosities the capillary radius of the first
about doubles, while that of the second rises 38 times, so the first-order
release is much more sensitive to how far the tablet is pressed. With the
wetting front, these tablets are wet well before their crystals have
dissolved, and the porosity hardly moves the profile. The parameters of a law
hold with the release law and the contact angle of their fit: the release
depends on the product :math:`r_e \cos \theta`, not on the two apart.

Tablets of a press
------------------

``tablet_profile`` takes a solved ``TabletPress``, the name of the species
that is the drug and the times of the dissolution test, and returns the
dissolved fraction of the tablets that the press makes at each time of its
last solve. A tablet is taken as a flat-faced cylinder of the diameter of the
die, with the porosity that the press reports after ejection and the height
that holds its volume. The press below is the one of the :doc:`tablet_press`
page. Its hopper starts with a blend of 5 % of the drug and is fed the blend
of 10 % at the rate at which the press makes tablets.

.. testcode::

   PASCAL_PER_MEGAPASCAL = 1.0e6  # [Pa/MPa]

   # Shahab et al. (2026), Table E.8; see the tablet press page.
   DIE_DIAMETER = 8.0 * METRE_PER_MILLIMETRE  # [m]
   press = TabletPress(
       DieTooling(die_diameter=DIE_DIAMETER,
                  cup_depth=0.3302 * METRE_PER_MILLIMETRE),  # [m]
       FillingEfficacy(
           speed_coefficient=0.1289,  # [-]
           fill_coefficient=1.9683,  # [-]
           fill_squared_coefficient=-1.0759,  # [-]
           speed_ratio_range=[1.0 + 15.0 / 35.0, 1.0 + 15.0 / 25.0],  # [-]
           fill_ratio_range=[7.0e-3 / DIE_DIAMETER,
                             11.0e-3 / DIE_DIAMETER]),  # [-]
       TabletCompaction(
           kawakita_a=0.8245,  # [-]
           kawakita_b=97.48e-9,  # [1/Pa]
           critical_density=0.198,  # [-]
           recovery_at_full_density=0.0804,  # [-]
           recovery_onset_density=0.5662,  # [-]
           strength_at_full_density=11.6709 * PASCAL_PER_MEGAPASCAL,  # [Pa]
           strength_onset_density=0.5662),  # [-]
       num_stations=22,  # [-]
       hopper_area=31.67e-4,  # [m**2]
       dosing_position=8.0 * METRE_PER_MILLIMETRE,  # [m]
       main_compression_thickness=3.0 * METRE_PER_MILLIMETRE,  # [m]
       turret_speed=30.0 / SECONDS_PER_MINUTE,  # [rev/s]
       feed_frame_speed=45.0 / SECONDS_PER_MINUTE,  # [rev/s]
       bulk_density=352.0)  # [kg/m**3]

   CHARGE_MASS = 0.36  # [kg], an example charge
   press.Phases = SolidPhase(path_data, mass=CHARGE_MASS,
                             mass_frac=[0.05, 0.95, 0.0, 0.0, 0.0])
   press.Inlet = SolidStream(path_data, mass_flow=press.production_rate,
                             mass_frac=[0.10, 0.90, 0.0, 0.0, 0.0])
   press.solve_unit(time_grid=[0.0, 300.0, 1800.0])

   profile = dissolution.tablet_profile(press, "A",
                                        test_time=[30.0, 120.0])  # [s]
   for row, time in enumerate(profile["time"]):
       early, late = profile["dissolved_fraction"][row]  # [-]
       print(f"{time:.0f} s: dose "
             f"{profile['dose'][row] / KILOGRAM_PER_MILLIGRAM:.2f} mg, "
             f"porosity {profile['porosity'][row]:.3f}, height "
             f"{profile['height'][row] / METRE_PER_MILLIMETRE:.2f} mm, "
             f"dissolved {100 * early:.1f} % in 30 s and "
             f"{100 * late:.1f} % in 2 min, saturation ratio "
             f"{profile['saturation_ratio'][row]:.1e}")
   database_folder.cleanup()

.. testoutput::

   0 s: dose 7.84 mg, porosity 0.294, height 3.43 mm, dissolved 32.9 % in 30 s and 86.3 % in 2 min, saturation ratio 4.4e-04
   300 s: dose 13.82 mg, porosity 0.297, height 3.43 mm, dissolved 33.0 % in 30 s and 86.3 % in 2 min, saturation ratio 7.7e-04
   1800 s: dose 15.69 mg, porosity 0.298, height 3.43 mm, dissolved 33.0 % in 30 s and 86.3 % in 2 min, saturation ratio 8.7e-04

The dose doubles as the charge washes out of the hopper, while the dissolved
fraction hardly changes: the composition of a tablet reaches the model through
its porosity only. The drug has the denser solid, so a tablet of the same mass
with more of it is slightly more porous. ``dissolved_fraction`` has one row per
time of the press and one column per time of the test. The last line removes
the copy of the database.

The crystals are given to the model apart from the press, whose streams carry
no size distribution, and every tablet is taken to hold them, whatever its
composition.

Sink conditions
---------------

The model takes the liquid as far from saturation for the whole test. The rate
of a crystal in Yang et al. (2026, Eq. 6) carries the factor :math:`1 - C /
C_s`, with the concentration :math:`C` of the drug in the liquid and its
solubility :math:`C_s`, which the model takes as one; Ferdoush and Gonzalez
(2024, Section 2) do the same, because little solid dissolves in the liquid
of the test. ``saturation_ratio`` is the dose over the mass of the drug that
saturates the liquid, which is :math:`C / C_s` once the tablet has dissolved,
its largest value. The model overstates the rate of the crystals by at most
that ratio.

.. testcode::

   LOMUSTINE_SOLUBILITY = 0.05  # [kg/m**3], Yang et al. (2026), Section 4.6
   poorly_soluble = SinkDissolution(
       crystals, dissolution.capillary_radius, SURFACE_TENSION,
       np.deg2rad(64.3), VISCOSITY, solubility=LOMUSTINE_SOLUBILITY,
       medium_volume=MEDIUM_VOLUME)
   DOSE = 5.0 * KILOGRAM_PER_MILLIGRAM  # [kg]
   print(f"20 mg/mL: {dissolution.saturation_ratio(DOSE):.1e}")
   print(f"0.05 mg/mL: {poorly_soluble.saturation_ratio(DOSE):.2f}")

.. testoutput::

   20 mg/mL: 2.8e-04
   0.05 mg/mL: 0.11

A dose of 5 mg leaves 900 mL of a liquid that dissolves 20 mg/mL far from
saturation. In a liquid that dissolves 0.05 mg/mL, the solubility that Yang et
al. (2026) take for lomustine, the same dose reaches 11 % of saturation, and
the last crystals dissolve up to 11 % more slowly than the model says. A ratio
of one or more is a dose that the liquid cannot dissolve.

Published tablets
-----------------

Ferdoush and Gonzalez (2024) report the capillary radius that they fit to each
of their tablets of 17 % acetaminophen (their Table 3) and the size of those
tablets (their Table 7). With the liquid of their Table 2, the wetting front
gives the times at which these tablets are wet:

.. testcode::

   # In-die relative density, capillary radius [nm], radius and height of
   # the tablet [mm]: Tables 3 and 7 of Ferdoush and Gonzalez (2024).
   published_tablets = (
       (0.95, 3.74, 3.02, 5.25),
       (0.90, 11.35, 3.03, 5.56),
       (0.85, 11.32, 3.03, 5.77),
       (0.80, 8.71, 3.04, 6.13))
   for in_die_density, capillary_radius, radius, height in published_tablets:
       front = WettingFront(
           penetration_coefficient(
               capillary_radius * METRE_PER_NANOMETRE, SURFACE_TENSION,
               np.deg2rad(64.3), VISCOSITY),
           diameter=2 * radius * METRE_PER_MILLIMETRE,
           height=height * METRE_PER_MILLIMETRE)
       print(f"in-die relative density {in_die_density:.2f}: wet in "
             f"{front.wetting_time / SECONDS_PER_MINUTE:.1f} min")

.. testoutput::

   in-die relative density 0.95: wet in 2.0 min
   in-die relative density 0.90: wet in 0.7 min
   in-die relative density 0.85: wet in 0.8 min
   in-die relative density 0.80: wet in 1.1 min

The source describes the wetting of its acetaminophen tablets as fast, 1 to 5
minutes over its three formulations (its Section 5.2), with the dissolution of
the crystals in control of the profile.

Limits of the model
-------------------

- Sink conditions. A dose that comes near to saturating the liquid dissolves
  more slowly than the model says; see `Sink conditions`_. Dissolution that is
  limited by the solubility is not covered.
- The capillary radius, the rate coefficient and the exponent are fitted to
  dissolution profiles and belong to their formulation, liquid and stirring.
  The capillary radii that Ferdoush and Gonzalez (2024) fit to single tablets
  have wide confidence intervals (their Table 3), and their exponential law
  is the trend through them.
- A fitted capillary radius holds with the contact angle of its fit. Yang et
  al. (2026) report their coefficients with an angle of 88.2 degrees, whose
  cosine is 0.031: one of those coefficients with another angle gives another
  release.
- The exponential law holds up to the critical porosity of its fit and
  refuses a more porous tablet.
- The tablet is a flat-faced cylinder that keeps its shape. Swelling, cracks
  and disintegration enter through the fitted parameters only. A tablet from
  punches with cups is replaced by the cylinder of its volume, and the tablet
  is taken to keep the diameter of the die after ejection.
- Tablets made from granules are not covered: Yang et al. (2026) add the
  breakage and the erosion of the granules for those.
- The drug is spread evenly over the tablet and is all in the crystals that
  the model is given. The drug product units do not carry a size
  distribution, so nothing accounts for a change of the crystals between the
  crystallizer and the press.
- A crystal keeps its shape while it shrinks, and the exponent of the rate is
  below one, so that every crystal dissolves in a finite time.
- A ``SolidPhase`` that is described by its moments has no size distribution
  to read. A negative number density is refused, not set to zero.

References
----------

- Ferdoush, S.; Gonzalez, M. (2024). A two-stage mechanistic reduced-order
  model of pharmaceutical tablet dissolution: Population balance modeling and
  tablet wetting functions. *International Journal of Pharmaceutics*, 664,
  124635. https://doi.org/10.1016/j.ijpharm.2024.124635
- Shahab, M.; Matsunami, K.; Nagy, Z. K.; Reklaitis, G. V. (2026). PharmaPy 2.0:
  Dynamic process modeling and analysis of end-to-end continuous pharmaceutical
  manufacturing. *Computers and Chemical Engineering*, 209, 109593.
  https://doi.org/10.1016/j.compchemeng.2026.109593
- Yang, M.-H.; Rossi, F.; Zhang, X.; Reklaitis, G. V.; Nagy, Z. K. (2026).
  Predictive population balance modeling of pharmaceutical tablet
  disintegration and dissolution behavior. *International Journal of
  Pharmaceutics*, 701, 127084. https://doi.org/10.1016/j.ijpharm.2026.127084
