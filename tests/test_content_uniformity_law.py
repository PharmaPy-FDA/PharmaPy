"""Particle statistics and content uniformity law of ``TabletQuality``.

``weighted_mean_size``, ``ParticlePopulation`` and ``ContentUniformity``
are checked against hand values, against values that Hilden et al. (2012,
J. Pharm. Sci. 101:2364) publish, and against the formula of PharmaPy 2.0
in its own units. The variance of a random mixture is also checked against
tablets cut from simulated sequences of particles, which takes about 1 s.
"""

import math

import numpy as np
import pytest

from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.TabletQuality import (FRACTION_SUM_ATOL, SPHERE_SHAPE_FACTOR,
                                    ContentUniformity, ParticlePopulation,
                                    weighted_mean_size)

pytestmark = pytest.mark.unit

METRE_PER_MICROMETRE = 1.0e-6  # [m/um], exact
KILOGRAM_PER_MILLIGRAM = 1.0e-6  # [kg/mg], exact
KILOGRAM_PER_MICROGRAM = 1.0e-9  # [kg/ug], exact
SI_PER_GRAM_PER_CM3 = 1.0e3  # [(kg/m**3)/(g/cm**3)], exact
# Products and quotients of a few numbers of order one.
ALGEBRAIC_RTOL = 1e-12  # [-]
# Hand values are carried with seven significant digits.
HAND_RTOL = 2e-6  # [-]

# Three sizes with unequal fractions, so that a fraction paired with
# another size changes the result.
THREE_SIZES = (10.0, 40.0, 90.0)  # [um]
THREE_FRACTIONS = (0.5, 0.3, 0.2)  # [-]
# (0.5 * 10**3 + 0.3 * 40**3 + 0.2 * 90**3) ** (1/3) = 165500 ** (1/3).
THREE_SIZES_D63 = 54.90341  # [um]
# The fractions in the opposite order,
# (0.2 * 10**3 + 0.3 * 40**3 + 0.5 * 90**3) ** (1/3) = 383900 ** (1/3).
THREE_SIZES_D63_REVERSED = 72.67851  # [um]

# True densities of the API and of the excipient: Table 1 of Shahab et al.
# (2026, Comput. Chem. Eng. 209:109593).
API_DENSITY = 1460.0  # [kg/m**3]
EXCIPIENT_DENSITY = 1280.0  # [kg/m**3]
# Constructed case: API crystals that are cubes with a D[6,3] of 120 um,
# and an excipient with a lognormal distribution of median 100 um and
# geometric standard deviation 1.6. The sizes are chosen so that both
# terms of the variance count and differ.
API_D63 = 120.0e-6  # [m]
CUBE_SHAPE_FACTOR = 1.0  # [-]
# 1460 * 1 * (120e-6) ** 3.
API_PARTICLE_MASS = 2.522880e-9  # [kg]
EXCIPIENT_MEDIAN = 100.0e-6  # [m]
EXCIPIENT_GEOMETRIC_STD = 1.6  # [-]
# 100 * exp(1.5 * log(1.6) ** 2).
EXCIPIENT_D63 = 139.2854e-6  # [m]
# 1280 * pi / 6 * (139.2854e-6) ** 3.
EXCIPIENT_PARTICLE_MASS = 1.811030e-9  # [kg]
# Tablets of 160 mg with 10 % API, a dose of 16 mg.
TABLET_MASS = 160.0e-6  # [kg]
API_FRACTION = 0.10  # [-]
# 0.9 * sqrt(2.522880e-9 / 16e-6).
CV_FINE_EXCIPIENT = 0.01130136  # [-]
# sqrt(0.81 * 2.522880e-9 / 16e-6 + 0.9 * 1.811030e-9 / 160e-6).
CV_WITH_EXCIPIENT = 0.01174342  # [-]
# 16e-6 / 2.522880e-9.
EFFECTIVE_PARTICLES = 6341.958  # [-]
# The full expression for tablets of 150, 160 and 175 mg (rows) with 8 %
# and 12 % API (columns).
PROFILE_TABLET_MASSES = (150.0e-6, 160.0e-6, 175.0e-6)  # [kg]
PROFILE_API_FRACTIONS = (0.08, 0.12)  # [-]
PROFILE_CV = ((0.01374972, 0.01091625),
              (0.01331311, 0.01056962),
              (0.01272977, 0.01010649))  # [-]

# True density of the particles behind Table 1 and Example 1 of Hilden et
# al. (2012).
HILDEN_DENSITY = 1300.0  # [kg/m**3]
# A sample so much heavier than the doses of Table 1 of Hilden et al.
# (2012), at most 10 mg, that the drug is dilute, as that table assumes.
DILUTE_SAMPLE_MASS = 10.0e-3  # [kg]
DILUTE_ALLOWANCE = 1.0e-3  # [-], largest API fraction of that sample

SIMULATION_SEED = 20261223  # seed of the simulated sequences of particles
# [-], allowance between simulated tablets and the law: four standard
# errors of the smallest case. The standard deviation of n tablets has a
# standard error of about 1 / sqrt(2 * n) of itself, 0.5 % for 20,000
# tablets. With six seeds the four cases stayed within 1 % of the law.
SIMULATION_RTOL = 0.02


def _simulated_cv(api_fraction, api_particle_mass, excipient_particle_mass,
                  num_tablets, generator):
    """Measure the variation of the API mass of simulated tablets.

    Particles of two kinds follow each other in a random sequence, and
    tablets of mass one are cut from it. A particle on a cut is shared
    between two tablets in proportion to its mass on either side, which
    is how a tablet has exactly the tablet mass.

    Parameters
    ----------
    api_fraction : float
        Mass fraction of API in the sequence [-].
    api_particle_mass : float
        Mass of one API particle over the tablet mass [-].
    excipient_particle_mass : float
        Mass of one excipient particle over the tablet mass [-].
    num_tablets : int
        Number of tablets to cut.
    generator : numpy.random.Generator
        Source of the random sequence.

    Returns
    -------
    float
        Standard deviation of the API mass of the tablets over its mean
        [-].
    """
    api_number_share = (api_fraction / api_particle_mass) / (
        api_fraction / api_particle_mass
        + (1 - api_fraction) / excipient_particle_mass)  # [-]
    mean_mass = (api_number_share * api_particle_mass
                 + (1 - api_number_share) * excipient_particle_mass)  # [-]
    spare = 1.02  # [-], particles beyond the mean count of the tablets
    num_particles = int(spare * num_tablets / mean_mass)

    is_api = generator.random(num_particles) < api_number_share
    masses = np.where(is_api, api_particle_mass,
                      excipient_particle_mass)  # [-]
    total_mass = np.concatenate(([0.0], np.cumsum(masses)))  # [-]
    api_mass = np.concatenate(([0.0], np.cumsum(masses * is_api)))  # [-]
    cuts = np.arange(num_tablets + 1, dtype=float)  # [-]
    assert total_mass[-1] >= cuts[-1]

    doses = np.diff(np.interp(cuts, total_mass, api_mass))  # [-]

    return doses.std(ddof=1) / doses.mean()


def _lognormal_fractions(median, geometric_std, num_sizes=2001, span=8.0):
    """Discretize a lognormal distribution by volume.

    Parameters
    ----------
    median : float
        Median size by volume [m].
    geometric_std : float
        Geometric standard deviation [-], above one.
    num_sizes : int, optional
        Number of sizes, equally spaced in the logarithm of the size.
    span : float, optional
        Half width of the grid in standard deviations of the logarithm of
        the size [-]. Beyond eight the cube of the size times the density
        is below 1e-9 of its peak.

    Returns
    -------
    sizes : numpy.ndarray
        Sizes [m], shape (num_sizes,).
    fractions : numpy.ndarray
        Fraction of the volume at each size [-], shape (num_sizes,),
        which sum to one.
    """
    log_std = math.log(geometric_std)  # [-]
    deviates = np.linspace(-span, span, num_sizes)  # [-]
    sizes = median * np.exp(log_std * deviates)  # [m]
    weights = np.exp(-deviates ** 2 / 2)  # [-]

    return sizes, weights / weights.sum()


def _pharmapy_2_cv_percent(api_fraction, tablet_mass_mg, sizes_um,
                           fractions, density_g_cm3):
    """Evaluate the content uniformity as the code of PharmaPy 2.0 does.

    This is ``CU_tablets`` of the code of Shahab et al. (2026), Eq. 5 of
    the paper with its factor for the units.

    Parameters
    ----------
    api_fraction : float
        Mass fraction of API in the tablets [-].
    tablet_mass_mg : float
        Mass of a tablet [mg].
    sizes_um : sequence of float
        Sizes of the API particles [um].
    fractions : sequence of float
        Fraction of the API volume at each size [-].
    density_g_cm3 : float
        Density in the mass of a particle [g/cm**3].

    Returns
    -------
    float
        Coefficient of variation of the dose [%].
    """
    size_sum = sum(fraction * size ** 3
                   for fraction, size in zip(fractions, sizes_um))  # [um**3]

    return (100 * (1 - api_fraction)
            * (math.pi * density_g_cm3
               / (6 * api_fraction * tablet_mass_mg)) ** (1 / 2)
            * size_sum ** (1 / 2) * 10 ** (-9 / 2))


def test_weighted_mean_size_matches_hand_value():
    assert weighted_mean_size(THREE_SIZES, THREE_FRACTIONS) == pytest.approx(
        THREE_SIZES_D63, rel=HAND_RTOL)


def test_weighted_mean_size_pairs_each_fraction_with_its_size():
    reordered = weighted_mean_size(THREE_SIZES[::-1], THREE_FRACTIONS[::-1])
    mispaired = weighted_mean_size(THREE_SIZES, THREE_FRACTIONS[::-1])

    assert reordered == pytest.approx(THREE_SIZES_D63, rel=HAND_RTOL)
    assert mispaired == pytest.approx(THREE_SIZES_D63_REVERSED,
                                      rel=HAND_RTOL)


def test_weighted_mean_size_is_in_the_unit_of_the_sizes():
    in_metres = weighted_mean_size(
        [size * METRE_PER_MICROMETRE for size in THREE_SIZES],
        THREE_FRACTIONS)

    assert in_metres == pytest.approx(
        THREE_SIZES_D63 * METRE_PER_MICROMETRE, rel=HAND_RTOL)


@pytest.mark.parametrize('large_fraction, published', [
    (0.05, 36.8), (0.15, 53.1), (0.45, 76.6), (0.55, 81.9)])
def test_weighted_mean_size_of_published_bidisperse_powder(large_fraction,
                                                           published):
    """Particles of 100 um over fines of 0.1 um: Hilden et al. (2012)."""
    printed_digit = 0.05  # [um], half of the last digit that is printed

    d63 = weighted_mean_size([0.1, 100.0],
                             [1 - large_fraction, large_fraction])

    assert d63 == pytest.approx(published, abs=printed_digit)


def test_weighted_mean_size_allows_the_rounding_of_a_normalization():
    within = 1 + 5.0e-7  # [-], half of the documented allowance of 1e-6
    beyond = 1 + 2.0e-6  # [-], twice that allowance

    assert FRACTION_SUM_ATOL == 1.0e-6
    assert weighted_mean_size([50.0], [within]) == pytest.approx(
        50.0, rel=FRACTION_SUM_ATOL)
    with pytest.raises(PharmaPyValueError, match='must sum to one'):
        weighted_mean_size([50.0], [beyond])


@pytest.mark.parametrize('sizes, fractions, message', [
    (THREE_SIZES, (0.5, 0.5), 'one fraction per size'),
    ([[10.0, 40.0]], [[0.5, 0.5]], 'one-dimensional'),
    ([], [], 'at least one size'),
    (THREE_SIZES, (50.0, 30.0, 20.0), 'they sum to 100'),
    (THREE_SIZES, (0.7, 0.5, -0.2), "'volume_fractions' must be finite"),
    ((10.0, -40.0, 90.0), THREE_FRACTIONS, "'sizes' must be finite"),
    ((10.0, math.nan, 90.0), THREE_FRACTIONS, "'sizes' must be finite"),
    (THREE_SIZES, (0.5, math.inf, 0.2), "'volume_fractions' must be")])
def test_weighted_mean_size_refuses(sizes, fractions, message):
    with pytest.raises(PharmaPyValueError, match=message):
        weighted_mean_size(sizes, fractions)


@pytest.mark.parametrize('size_um, published_ug', [(75.0, 0.287),
                                                   (150.0, 2.297)])
def test_particle_mass_of_published_spheres(size_um, published_ug):
    """Masses of the two sizes of Example 1 of Hilden et al. (2012)."""
    printed_digit = 0.0005  # [ug], half of the last digit that is printed

    spheres = ParticlePopulation(size_um * METRE_PER_MICROMETRE,
                                 HILDEN_DENSITY)

    assert spheres.shape_factor == SPHERE_SHAPE_FACTOR
    assert spheres.mean_particle_mass / KILOGRAM_PER_MICROGRAM == (
        pytest.approx(published_ug, abs=printed_digit))


def test_published_lot_of_two_sizes():
    """Example 1 of Hilden et al. (2012): 0.517 mg with 4.8 % variation.

    The lot holds 1000 particles of 75 um and 100 of 150 um in a dose.
    The fractions of its volume follow from those counts here, and the
    published dose, standard deviation and variation from the model.
    """
    sizes = np.array([75.0, 150.0]) * METRE_PER_MICROMETRE  # [m]
    counts = np.array([1000.0, 100.0])  # [-]
    volumes = counts * sizes ** 3  # [m**3], up to the shape factor
    dose = 0.517 * KILOGRAM_PER_MILLIGRAM  # [kg], published
    printed_variation = 0.0005  # [-], half of the last digit of 4.8 %
    printed_deviation = 0.0005  # [mg], half of the last digit of 0.025 mg

    lot = ParticlePopulation.from_distribution(
        sizes, volumes / volumes.sum(), HILDEN_DENSITY)
    uniformity = ContentUniformity(lot.mean_particle_mass)
    variation = uniformity.coefficient_of_variation(
        DILUTE_SAMPLE_MASS, dose / DILUTE_SAMPLE_MASS)
    particles = uniformity.effective_particles(
        DILUTE_SAMPLE_MASS, dose / DILUTE_SAMPLE_MASS)

    assert variation == pytest.approx(0.048, abs=printed_variation)
    assert variation * dose / KILOGRAM_PER_MILLIGRAM == pytest.approx(
        0.025, abs=printed_deviation)
    assert particles ** -0.5 == pytest.approx(0.048, abs=printed_variation)


def test_lognormal_population_published_value():
    """A d50 of 50 um with a width of 1.44: 61 um in Hilden et al. (2012)."""
    printed_digit = 0.5  # [um], half of the last digit that is printed

    lognormal = ParticlePopulation.from_lognormal(
        50.0 * METRE_PER_MICROMETRE, 1.44, HILDEN_DENSITY)

    assert lognormal.d63 / METRE_PER_MICROMETRE == pytest.approx(
        61.0, abs=printed_digit)


def test_lognormal_population_matches_its_discretized_distribution():
    quadrature_rtol = 1e-8  # [-], trapezoids of a Gaussian on 2001 points

    sizes, fractions = _lognormal_fractions(EXCIPIENT_MEDIAN,
                                            EXCIPIENT_GEOMETRIC_STD)
    discretized = ParticlePopulation.from_distribution(
        sizes, fractions, EXCIPIENT_DENSITY)
    lognormal = ParticlePopulation.from_lognormal(
        EXCIPIENT_MEDIAN, EXCIPIENT_GEOMETRIC_STD, EXCIPIENT_DENSITY)

    assert lognormal.d63 == pytest.approx(EXCIPIENT_D63, rel=HAND_RTOL)
    assert discretized.d63 == pytest.approx(lognormal.d63,
                                            rel=quadrature_rtol)
    assert lognormal.mean_particle_mass == pytest.approx(
        EXCIPIENT_PARTICLE_MASS, rel=HAND_RTOL)


def test_lognormal_population_of_one_size():
    one_size = ParticlePopulation.from_lognormal(EXCIPIENT_MEDIAN, 1.0,
                                                 EXCIPIENT_DENSITY)

    assert one_size.d63 == EXCIPIENT_MEDIAN


def test_population_uses_its_shape_factor():
    cubes = ParticlePopulation(API_D63, API_DENSITY, CUBE_SHAPE_FACTOR)
    spheres = ParticlePopulation(API_D63, API_DENSITY)

    assert cubes.mean_particle_mass == pytest.approx(API_PARTICLE_MASS,
                                                     rel=HAND_RTOL)
    assert cubes.mean_particle_mass / spheres.mean_particle_mass == (
        pytest.approx(6 / math.pi, rel=ALGEBRAIC_RTOL))


def test_population_constructors_keep_density_and_shape_factor():
    sizes = np.array(THREE_SIZES) * METRE_PER_MICROMETRE  # [m]

    from_sizes = ParticlePopulation.from_distribution(
        sizes, THREE_FRACTIONS, API_DENSITY, CUBE_SHAPE_FACTOR)
    lognormal = ParticlePopulation.from_lognormal(
        EXCIPIENT_MEDIAN, EXCIPIENT_GEOMETRIC_STD, EXCIPIENT_DENSITY,
        CUBE_SHAPE_FACTOR)

    assert from_sizes.d63 == pytest.approx(
        THREE_SIZES_D63 * METRE_PER_MICROMETRE, rel=HAND_RTOL)
    assert from_sizes.particle_density == API_DENSITY
    assert from_sizes.shape_factor == CUBE_SHAPE_FACTOR
    assert lognormal.particle_density == EXCIPIENT_DENSITY
    assert lognormal.shape_factor == CUBE_SHAPE_FACTOR


@pytest.mark.parametrize('arguments, name', [
    (dict(d63=0.0, particle_density=API_DENSITY), 'd63'),
    (dict(d63=-API_D63, particle_density=API_DENSITY), 'd63'),
    (dict(d63=API_D63, particle_density=0.0), 'particle_density'),
    (dict(d63=API_D63, particle_density=math.nan), 'particle_density'),
    (dict(d63=API_D63, particle_density=API_DENSITY, shape_factor=0.0),
     'shape_factor'),
    (dict(d63=API_D63, particle_density=API_DENSITY,
          shape_factor=math.inf), 'shape_factor')])
def test_population_refuses(arguments, name):
    with pytest.raises(PharmaPyValueError,
                       match=f"'{name}' must be a finite number"):
        ParticlePopulation(**arguments)


@pytest.mark.parametrize('median, geometric_std, name', [
    (0.0, 1.6, 'median'), (EXCIPIENT_MEDIAN, 0.99, 'geometric_std'),
    (EXCIPIENT_MEDIAN, math.nan, 'geometric_std')])
def test_lognormal_population_refuses(median, geometric_std, name):
    with pytest.raises(PharmaPyValueError,
                       match=f"'{name}' must be a finite number"):
        ParticlePopulation.from_lognormal(median, geometric_std,
                                          EXCIPIENT_DENSITY)


def test_population_refuses_a_distribution_without_size():
    with pytest.raises(PharmaPyValueError, match="'d63' must be a finite"):
        ParticlePopulation.from_distribution([0.0, 50.0e-6], [1.0, 0.0],
                                             API_DENSITY)


def test_variation_with_fine_excipient_matches_hand_value():
    uniformity = ContentUniformity(API_PARTICLE_MASS)

    variation = uniformity.coefficient_of_variation(TABLET_MASS,
                                                    API_FRACTION)

    assert uniformity.excipient_particle_mass == 0.0
    assert variation == pytest.approx(CV_FINE_EXCIPIENT, rel=HAND_RTOL)


def test_variation_with_excipient_particles_matches_hand_value():
    uniformity = ContentUniformity(API_PARTICLE_MASS,
                                   EXCIPIENT_PARTICLE_MASS)

    variation = uniformity.coefficient_of_variation(TABLET_MASS,
                                                    API_FRACTION)

    assert variation == pytest.approx(CV_WITH_EXCIPIENT, rel=HAND_RTOL)


def test_variation_of_a_profile_broadcasts_masses_and_fractions():
    uniformity = ContentUniformity(API_PARTICLE_MASS,
                                   EXCIPIENT_PARTICLE_MASS)
    masses = np.array(PROFILE_TABLET_MASSES)[:, np.newaxis]  # [kg]

    variation = uniformity.coefficient_of_variation(masses,
                                                    PROFILE_API_FRACTIONS)

    assert variation.shape == (3, 2)
    np.testing.assert_allclose(variation, PROFILE_CV, rtol=HAND_RTOL)


def test_variation_of_scalars_is_a_scalar():
    uniformity = ContentUniformity(API_PARTICLE_MASS)

    assert np.ndim(uniformity.coefficient_of_variation(
        TABLET_MASS, API_FRACTION)) == 0
    assert np.ndim(uniformity.effective_particles(
        TABLET_MASS, API_FRACTION)) == 0


@pytest.mark.parametrize('dose_mg, target, d63_um', [
    (0.05, 0.015, 25.0), (0.2, 0.020, 49.0), (0.5, 0.020, 66.0),
    (0.7, 0.015, 61.0), (1.0, 0.005, 33.0), (5.0, 0.010, 90.0),
    (10.0, 0.015, 149.0)])
def test_variation_of_published_table(dose_mg, target, d63_um):
    """D[6,3] that meets a target: Table 1 of Hilden et al. (2012).

    The table prints D[6,3] to 1 um, and the variation grows with its
    power 3/2.
    """
    rounding = 1.5 * 0.5 / d63_um  # [-]
    spheres = ParticlePopulation(d63_um * METRE_PER_MICROMETRE,
                                 HILDEN_DENSITY)
    api_fraction = dose_mg * KILOGRAM_PER_MILLIGRAM / DILUTE_SAMPLE_MASS

    variation = ContentUniformity(
        spheres.mean_particle_mass).coefficient_of_variation(
            DILUTE_SAMPLE_MASS, api_fraction)

    assert api_fraction <= DILUTE_ALLOWANCE
    assert variation == pytest.approx(target,
                                      rel=rounding + DILUTE_ALLOWANCE)


def test_variation_reduces_to_the_formula_of_pharmapy_2():
    """Spheres and fine excipient give Eq. 5 of Shahab et al. (2026).

    The code of that paper passes the bulk density of the API, 0.28
    g/cm3, where the model takes the density of a particle. The second
    part states what the true density of its Table 1, 1.46 g/cm3,
    changes: sqrt(1.46 / 0.28) = 2.283481.
    """
    bulk_density = 0.28  # [g/cm**3], Table 1 of Shahab et al. (2026)
    true_density = API_DENSITY / SI_PER_GRAM_PER_CM3  # [g/cm**3]
    api_fractions = (0.08, 0.10, 0.12)  # [-]
    tablet_masses_mg = (150.0, 161.5, 170.0)  # [mg]
    sizes = np.array(THREE_SIZES) * METRE_PER_MICROMETRE  # [m]

    variations = {}
    for density in (bulk_density, true_density):
        crystals = ParticlePopulation.from_distribution(
            sizes, THREE_FRACTIONS, density * SI_PER_GRAM_PER_CM3)
        variations[density] = ContentUniformity(
            crystals.mean_particle_mass).coefficient_of_variation(
                np.array(tablet_masses_mg) * KILOGRAM_PER_MILLIGRAM,
                api_fractions)
    published = [_pharmapy_2_cv_percent(fraction, mass, THREE_SIZES,
                                        THREE_FRACTIONS, bulk_density)
                 for fraction, mass in zip(api_fractions, tablet_masses_mg)]

    np.testing.assert_allclose(100 * variations[bulk_density], published,
                               rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(
        variations[true_density] / variations[bulk_density], 2.283481,
        rtol=HAND_RTOL)


def test_variation_of_a_dilute_drug_is_that_of_a_poisson_count():
    uniformity = ContentUniformity(API_PARTICLE_MASS,
                                   EXCIPIENT_PARTICLE_MASS)
    dilute = 1.0e-9  # [-], API fraction at which the factors differ by it
    sample_mass = 1.0e3  # [kg], so that the excipient term is as small

    variation = uniformity.coefficient_of_variation(sample_mass, dilute)
    particles = uniformity.effective_particles(sample_mass, dilute)

    assert variation * math.sqrt(particles) == pytest.approx(1.0, rel=1e-6)


def test_variation_at_the_ends_of_the_composition():
    uniformity = ContentUniformity(API_PARTICLE_MASS,
                                   EXCIPIENT_PARTICLE_MASS)

    variation = uniformity.coefficient_of_variation(TABLET_MASS, [0.0, 1.0])

    assert variation[0] == math.inf
    assert variation[1] == 0.0


def test_effective_particles_match_hand_value():
    uniformity = ContentUniformity(API_PARTICLE_MASS,
                                   EXCIPIENT_PARTICLE_MASS)
    masses = np.array(PROFILE_TABLET_MASSES)[:, np.newaxis]  # [kg]

    particles = uniformity.effective_particles(TABLET_MASS, API_FRACTION)
    profile = uniformity.effective_particles(masses, PROFILE_API_FRACTIONS)

    assert particles == pytest.approx(EFFECTIVE_PARTICLES, rel=HAND_RTOL)
    assert profile.shape == (3, 2)
    np.testing.assert_allclose(
        profile, np.outer(PROFILE_TABLET_MASSES, PROFILE_API_FRACTIONS)
        / API_PARTICLE_MASS, rtol=ALGEBRAIC_RTOL)


@pytest.mark.parametrize(
    'api_fraction, api_mass, excipient_mass, num_tablets', [
        (0.10, 1.0e-2, 2.0e-3, 20000),
        (0.10, 1.0e-2, 1.0e-2, 100000),
        (0.10, 1.0e-2, 8.0e-2, 100000),
        (0.40, 1.0e-2, 2.0e-3, 20000)])
def test_variation_matches_simulated_tablets(api_fraction, api_mass,
                                             excipient_mass, num_tablets):
    """Tablets of mass one cut from random sequences of two particles.

    The particle masses are fractions of the tablet mass: fine, equal and
    coarse excipient at 10 % API, and fine excipient at 40 % API. Each
    case is also compared with the variation of a Poisson count, which
    leaves out the excipient load and the excipient particles.
    """
    tablet_mass = 1.0  # [-], the unit of the particle masses
    generator = np.random.default_rng(SIMULATION_SEED)

    simulated = _simulated_cv(api_fraction, api_mass, excipient_mass,
                              num_tablets, generator)
    variation = ContentUniformity(
        api_mass, excipient_mass).coefficient_of_variation(tablet_mass,
                                                           api_fraction)
    poisson = math.sqrt(api_mass / (api_fraction * tablet_mass))  # [-]

    assert simulated == pytest.approx(variation, rel=SIMULATION_RTOL)
    assert abs(simulated - poisson) > 2 * SIMULATION_RTOL * poisson


def test_simulated_tablets_tell_the_excipient_particles():
    """Coarse excipient raises the variation beyond the API term."""
    generator = np.random.default_rng(SIMULATION_SEED)
    api_fraction, api_mass, excipient_mass = 0.10, 1.0e-2, 8.0e-2  # [-]

    simulated = _simulated_cv(api_fraction, api_mass, excipient_mass,
                              100000, generator)
    fine = ContentUniformity(api_mass).coefficient_of_variation(
        1.0, api_fraction)

    assert simulated > (1 + 10 * SIMULATION_RTOL) * fine


@pytest.mark.parametrize('arguments, name', [
    (dict(api_particle_mass=0.0), 'api_particle_mass'),
    (dict(api_particle_mass=-API_PARTICLE_MASS), 'api_particle_mass'),
    (dict(api_particle_mass=math.nan), 'api_particle_mass'),
    (dict(api_particle_mass=API_PARTICLE_MASS,
          excipient_particle_mass=-EXCIPIENT_PARTICLE_MASS),
     'excipient_particle_mass'),
    (dict(api_particle_mass=API_PARTICLE_MASS,
          excipient_particle_mass=math.inf), 'excipient_particle_mass')])
def test_content_uniformity_refuses(arguments, name):
    with pytest.raises(PharmaPyValueError,
                       match=f"'{name}' must be a finite number"):
        ContentUniformity(**arguments)


@pytest.mark.parametrize('method', ['coefficient_of_variation',
                                    'effective_particles'])
@pytest.mark.parametrize('tablet_mass, api_fraction, message', [
    (0.0, API_FRACTION, "'tablet_mass' must be finite and positive"),
    (-TABLET_MASS, API_FRACTION, "'tablet_mass' must be finite"),
    ([TABLET_MASS, math.nan], API_FRACTION, "'tablet_mass' must be"),
    (TABLET_MASS, -0.1, "'api_fraction' must be finite and not negative"),
    (TABLET_MASS, [0.1, 1.5], "'api_fraction' is a mass fraction"),
    (TABLET_MASS, math.inf, "'api_fraction' must be finite")])
def test_tablets_are_checked(method, tablet_mass, api_fraction, message):
    uniformity = ContentUniformity(API_PARTICLE_MASS)

    with pytest.raises(PharmaPyValueError, match=message):
        getattr(uniformity, method)(tablet_mass, api_fraction)
