Content uniformity
==================

``ContentUniformity`` estimates how much the dose varies from tablet to tablet
because a tablet holds a finite number of particles of the active ingredient
(API). The model follows Eq. 5 of Shahab et al. (2026): the equation of Johnson
for a dose of randomly mixed particles (Rohrs et al., 2006), written with the
D[6,3] mean size of Hilden et al. (2012), with the excipient load and a term
for the particles of the excipients.

.. important::

   The result is the least variation that the particles allow, in a random
   mixture. An assay of tablets also sees a blend whose composition drifts,
   tablets of unequal weight, segregation and its own error, none of which is
   in the model. The particle sizes on this page are examples and are **not
   measured**: describe your own API and excipients, as they are in the blend,
   before you rely on the numbers.

Model
-----

A material enters through the mean of the masses of its particles weighted by
mass, :math:`\bar m`. With the true density :math:`\rho` of the particles, a
shape factor :math:`k_v`, the volume of a particle over the cube of its size,
and the fraction :math:`f_i` of the volume of the particles at the size
:math:`d_i` (Hilden et al., 2012, Eqs. 12 and 13),

.. math::

   \bar m = \rho \, k_v \, D[6,3]^3, \qquad
   D[6,3]^3 = \sum_i f_i \, d_i^3 .

The cube weights the largest particles. For sizes that are lognormally
distributed by volume, with the median :math:`d_{50}` and the geometric
standard deviation :math:`\sigma_g` (Hilden et al., 2012, Eq. 18),

.. math::

   D[6,3] = d_{50} \exp \left( 1.5 \ln^2 \sigma_g \right).

Tablets of mass :math:`W` with a mass fraction :math:`x` of API hold the dose
:math:`x W`. For tablets pressed from a random mixture, the coefficient of
variation of the dose, its standard deviation over its mean, is

.. math::

   CV^2 = (1 - x)^2 \, \frac{\bar m_{API}}{x W}
   + (1 - x) \, \frac{\bar m_{exc}}{W}.

The first term with spheres, :math:`k_v = \pi / 6`, is Eq. 5 of Shahab et al.
(2026): the equation of Johnson (Rohrs et al., 2006, Appendix I) times the
excipient load :math:`1 - x`. That factor is there because a tablet has a
fixed mass, so that an API particle more leaves that much less room for the
rest. The second term counts the particles of the excipients, with
:math:`\bar m_{exc}` the mean of their masses weighted by mass, and vanishes
for excipients much finer than the API. The docstring of
``ContentUniformity`` derives both terms.

Particles
---------

``ParticlePopulation`` holds the D[6,3], the density and the shape factor of
the particles of one material. It is built from D[6,3] itself, from a size
distribution by volume with ``from_distribution``, from the median and the
width of a lognormal distribution with ``from_lognormal``, or with
``from_solid_phase`` from a ``SolidPhase`` that has a size distribution, such
as the crystals that leave a crystallizer. Sizes are in metres, except the
grid of a ``SolidPhase``, which PharmaPy keeps in micrometres. The blocks of
this page run in order and share their names. They run on SciPy, so they do
not need Assimulo.

The crystals below are an example: lognormal by number with a median of 60 um
and a geometric standard deviation of 1.5, on a grid of 1 to 500 um. The
excipient is an example too, with a median of 100 um by volume and a width of
1.6. Species A and B of the test database stand in for the API and the
excipient, with the true densities of the blend of Shahab et al. (2026, Table
1), as on the :doc:`tablet_press` page.

.. testcode::

   import json
   from pathlib import Path
   import tempfile

   import numpy as np

   from PharmaPy.Phases import SolidPhase
   from PharmaPy.Streams import SolidStream
   from PharmaPy.TabletPresses import (DieTooling, FillingEfficacy,
                                       TabletCompaction, TabletPress)
   from PharmaPy.TabletQuality import (ContentUniformity, ParticlePopulation,
                                       weighted_mean_size)

   for repository_root in (Path.cwd(), *Path.cwd().parents):
       shipped_data = repository_root / "tests" / "Flowsheet" / "data" / "compound_database.json"
       if shipped_data.is_file():
           break
   else:
       raise FileNotFoundError("Run this guide inside the PharmaPy checkout.")

   METRE_PER_MICROMETRE = 1.0e-6  # [m/um]
   KILOGRAM_PER_MILLIGRAM = 1.0e-6  # [kg/mg]
   KILOGRAM_PER_MICROGRAM = 1.0e-9  # [kg/ug]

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
   crystals = SolidPhase(path_data, x_distrib=size_grid,
                         distrib=number_density,
                         mass_frac=[1.0, 0.0, 0.0, 0.0, 0.0])

   api = ParticlePopulation.from_solid_phase(crystals)
   excipient = ParticlePopulation.from_lognormal(
       median=100.0 * METRE_PER_MICROMETRE,  # [m]
       geometric_std=1.6,  # [-]
       particle_density=EXCIPIENT_DENSITY)
   for name, particles in (("API", api), ("excipient", excipient)):
       print(f"{name}: D[6,3] {particles.d63 / METRE_PER_MICROMETRE:.1f} um, "
             f"density {particles.particle_density:.0f} kg/m3, "
             f"shape factor {particles.shape_factor:.3f}, particle mass "
             f"{particles.mean_particle_mass / KILOGRAM_PER_MICROGRAM:.2f} ug")

.. testoutput::

   API: D[6,3] 125.6 um, density 1460 kg/m3, shape factor 1.000, particle mass 2.89 ug
   excipient: D[6,3] 139.3 um, density 1280 kg/m3, shape factor 0.524, particle mass 1.81 ug

The crystals take the shape factor of their phase, the ``kv`` of a
``SolidPhase``, which is 1 unless it is given: cubes sized by their edge. The
excipient takes the default of a ``ParticlePopulation``, spheres sized by their
diameter, which is what laser diffraction reports. D[6,3] is well above the
median of either material, because the cube of the size weights the large
particles.

Variation of the dose
---------------------

``ContentUniformity`` takes the mean particle mass of the API and, when the
excipient is not much finer than the API, that of the excipient. With several
excipients, give the sum of the particle mass of each times its share of the
mass that is not API. ``coefficient_of_variation`` takes the mass of a tablet
and its API fraction, as numbers or as arrays.

.. testcode::

   uniformity = ContentUniformity(
       api_particle_mass=api.mean_particle_mass,
       excipient_particle_mass=excipient.mean_particle_mass)
   fine_excipient = ContentUniformity(api.mean_particle_mass)

   TABLET_MASS = 160.0 * KILOGRAM_PER_MILLIGRAM  # [kg]
   for api_fraction in (0.01, 0.05, 0.10, 0.25):
       dose = api_fraction * TABLET_MASS  # [kg]
       variation = uniformity.coefficient_of_variation(TABLET_MASS,
                                                       api_fraction)  # [-]
       api_only = fine_excipient.coefficient_of_variation(TABLET_MASS,
                                                          api_fraction)  # [-]
       particles = uniformity.effective_particles(TABLET_MASS,
                                                  api_fraction)  # [-]
       print(f"{100 * api_fraction:.0f} % API, dose "
             f"{dose / KILOGRAM_PER_MILLIGRAM:.1f} mg: {particles:.0f} "
             f"particles, variation {100 * variation:.2f} %, "
             f"{100 * api_only:.2f} % with fine excipient")

.. testoutput::

   1 % API, dose 1.6 mg: 553 particles, variation 4.22 %, 4.21 % with fine excipient
   5 % API, dose 8.0 mg: 2764 particles, variation 1.84 %, 1.81 % with fine excipient
   10 % API, dose 16.0 mg: 5528 particles, variation 1.25 %, 1.21 % with fine excipient
   25 % API, dose 40.0 mg: 13819 particles, variation 0.70 %, 0.64 % with fine excipient

``effective_particles`` is the dose over the mean particle mass: the number of
particles of that mass that make a dose. A low dose is made of few of them and
varies more. The excipient particles add little at a low drug load, where the
API term is large, and more as the load rises.

Density and shape of the particles
----------------------------------

The density in the mass of a particle is its true density, and the shape factor
is that of the size that was measured. The code of Shahab et al. (2026) takes
the particles as spheres and passes the bulk density of the API, 280 kg/m\
:sup:`3` in their Table 1, where Rohrs et al. (2006) and Hilden et al. (2012)
take the density of the particles. The bulk density counts the voids between
the particles and understates the mass of each. The same crystals in the same
tablets give:

.. testcode::

   API_BULK_DENSITY = 280.0  # [kg/m**3], Shahab et al. (2026), Table 1
   API_FRACTION = 0.10  # [-]
   cases = (
       ("cubes, true density", api),
       ("spheres, true density",
        ParticlePopulation(api.d63, API_DENSITY)),
       ("spheres, bulk density",
        ParticlePopulation(api.d63, API_BULK_DENSITY)))
   for name, particles in cases:
       variation = ContentUniformity(
           particles.mean_particle_mass).coefficient_of_variation(
               TABLET_MASS, API_FRACTION)  # [-]
       print(f"{name}: {100 * variation:.2f} %")

.. testoutput::

   cubes, true density: 1.21 %
   spheres, true density: 0.88 %
   spheres, bulk density: 0.38 %

The first line is the model of this page with fine excipient, and the last is
Eq. 5 as that code evaluates it. The variation goes with the square root of the
particle mass, so the bulk density lowers it by the square root of 1460 / 280,
a factor of 2.3.

Tablets of a press
------------------

``tablet_profile`` takes a solved ``TabletPress`` and the name of the species
that is the API, and returns the dose, its variation and the effective
particles at the times of the last solve of the press. The press below is the
one of the :doc:`tablet_press` page. Its hopper starts with a blend of 5 % API
and is fed the blend of 10 % at the rate at which the press makes tablets.

.. testcode::

   METRE_PER_MILLIMETRE = 1.0e-3  # [m/mm]
   PASCAL_PER_MEGAPASCAL = 1.0e6  # [Pa/MPa]
   SECONDS_PER_MINUTE = 60.0  # [s/min]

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
   press.solve_unit(time_grid=[0.0, 120.0, 300.0, 600.0, 1800.0])

   profile = uniformity.tablet_profile(press, "A")
   for time, dose, variation in zip(profile["time"], profile["dose"],
                                    profile["coefficient_of_variation"]):
       print(f"{time:.0f} s: dose {dose / KILOGRAM_PER_MILLIGRAM:.2f} mg, "
             f"variation {100 * variation:.2f} %")
   database_folder.cleanup()

.. testoutput::

   0 s: dose 7.84 mg, variation 1.85 %
   120 s: dose 11.27 mg, variation 1.52 %
   300 s: dose 13.82 mg, variation 1.36 %
   600 s: dose 15.24 mg, variation 1.29 %
   1800 s: dose 15.69 mg, variation 1.26 %

The charge washes out of the hopper over a few of its residence times, about
3.5 minutes each, and the dose rises to 10 % of the tablet. The variation at a
time is that among the tablets pressed at that time. The change of the dose
along the profile is a second source of variation among the tablets of a batch,
which the model does not add. The last line removes the copy of the database.

Published values
----------------

Hilden et al. (2012) give values that the model can be checked against, for
spheres with a true density of 1300 kg/m\ :sup:`3`: a powder with 5 % of its
volume at 100 um and the rest in fines of 0.1 um has a D[6,3] of 36.8 um; a
lognormal powder with a median of 50 um and a width of 1.44 has a D[6,3] of 61
um; and a dose of 0.5 mg varies by 2 % with a D[6,3] of 66 um (their Table 1).

.. testcode::

   HILDEN_DENSITY = 1300.0  # [kg/m**3]
   bidisperse = weighted_mean_size([0.1, 100.0], [0.95, 0.05])  # [um]
   lognormal = ParticlePopulation.from_lognormal(
       50.0 * METRE_PER_MICROMETRE, 1.44, HILDEN_DENSITY)
   # A dilute drug, as that table assumes: 0.5 mg in a tablet of 100 mg.
   low_dose = ContentUniformity(ParticlePopulation(
       66.0 * METRE_PER_MICROMETRE, HILDEN_DENSITY).mean_particle_mass)
   variation = low_dose.coefficient_of_variation(
       100.0 * KILOGRAM_PER_MILLIGRAM, 0.005)  # [-]
   print(f"bidisperse D[6,3] {bidisperse:.1f} um")
   print(f"lognormal D[6,3] {lognormal.d63 / METRE_PER_MICROMETRE:.0f} um")
   print(f"0.5 mg dose: {100 * variation:.1f} %")

.. testoutput::

   bidisperse D[6,3] 36.8 um
   lognormal D[6,3] 61 um
   0.5 mg dose: 2.0 %

Reading the result
------------------

Rohrs et al. (2006) relate the variation of the dose to the content uniformity
test of USP 28, whose first stage asks that 10 tablets have a relative standard
deviation of at most 6.0 % and that each holds 85 to 115 % of the label claim
(their Table 1). They find that a population of tablets passes that stage with
a probability of 0.99 when its relative standard deviation is at most 3.84 %
(their Table 2). Shahab et al. (2026) take a content uniformity below 6 % as
feasible (their Table 2). The variation of this page is one part of the
relative standard deviation that such a test sees.

Limits of the model
-------------------

- The mixture is random. Segregation, agglomerates that form in the blend, a
  composition that drifts in time and tablets of unequal weight add to the
  variation, and the model has none of them.
- The estimate is as good as the description of the large particles. A
  lognormal description is not reliable for a skewed distribution: for two
  milled powders, Rohrs et al. (2006) found that a width from the upper part of
  the distribution, :math:`(d_{97.7} / d_{50})^{0.5}`, came much closer to the
  variation they measured than a width from its middle, :math:`(d_{84.1} /
  d_{15.9})^{0.5}`, which overestimated it.
- The sizes are those of the particles as they are in the blend. The drug
  product units do not carry a size distribution, so the particles are given
  to this model apart from the streams, and nothing accounts for a change of
  the crystals between the crystallizer and the press. A measurement that
  disperses the powder more than the process does misses agglomerates (Hilden
  et al., 2012).
- A granulated blend is not covered: the granules, not the API particles, are
  then what a tablet holds a number of.
- The law holds for many particles in a dose. With few, the doses are not
  normally distributed: Rohrs et al. (2006) measured skewed doses at their two
  lowest doses, which they attribute to single large particles.
  ``effective_particles`` tells how many particles a dose amounts to.
- A ``SolidPhase`` that is described by its moments has no size distribution to
  read; its D[6,3] is the cube root of its sixth moment over its third. A
  negative number density is refused, not set to zero.
- The density is the true density of the particles and the shape factor that
  of the size that was measured. The code of Shahab et al. (2026) takes spheres
  and the bulk density of the API, which lowers the variation as shown above.
- Rohrs et al. (2006) call the equation of Johnson good up to a drug load of
  about 1 %, if the sizes of the drug and of the excipient do not differ too
  widely (fivefold), and multiply it by the excipient load between 1 % and
  10 %. The model multiplies by the excipient load at every drug load, and its
  second term is what covers excipient particles that are not fine.

References
----------

- Hilden, J.; Schrad, M.; Kuehne-Willmore, J.; Sloan, J. (2012). A
  first-principles model for prediction of product dose uniformity based on
  drug substance particle size distribution. *Journal of Pharmaceutical
  Sciences*, 101(7), 2364-2371. https://doi.org/10.1002/jps.23130
- Rohrs, B. R.; Amidon, G. E.; Meury, R. H.; Secreast, P. J.; King, H. M.;
  Skoug, C. J. (2006). Particle size limits to meet USP content uniformity
  criteria for tablets and capsules. *Journal of Pharmaceutical Sciences*,
  95(5), 1049-1059. https://doi.org/10.1002/jps.20587
- Shahab, M.; Matsunami, K.; Nagy, Z. K.; Reklaitis, G. V. (2026). PharmaPy 2.0:
  Dynamic process modeling and analysis of end-to-end continuous pharmaceutical
  manufacturing. *Computers and Chemical Engineering*, 209, 109593.
  https://doi.org/10.1016/j.compchemeng.2026.109593
