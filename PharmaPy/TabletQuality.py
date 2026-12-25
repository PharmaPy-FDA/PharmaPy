"""Quality attributes of tablets.

Estimates of the quality of tablets from the tablets that a press makes
and from the particles of the powders in them.
"""

import math
from typing import Dict, Sequence, Tuple, Union

import numpy as np

from PharmaPy.Errors import (PharmaPySpecificationError, PharmaPyTypeError,
                             PharmaPyValueError)
from PharmaPy.Feeders import _require_finite
from PharmaPy.Phases import SolidPhase
from PharmaPy.RollerCompactors import _require_values
from PharmaPy.TabletPresses import TabletPress

# [m/um], exact. The size grid of a ``SolidPhase`` is in micrometres.
METRE_PER_MICROMETRE = 1.0e-6
# [-], volume of a sphere over the cube of its diameter. It is the default
# shape factor because laser diffraction, the usual measurement of the
# sizes of a powder, reports the diameter of a sphere: "Model Assumptions"
# in Hilden et al. (2012, J. Pharm. Sci. 101:2364).
SPHERE_SHAPE_FACTOR = math.pi / 6
# [-], allowance on the sum of the volume fractions of a size distribution.
# Design choice: a sum that is off by a small number changes a coefficient
# of variation by half of that number, so 1e-6 is far below the digits to
# which a size distribution is known. It admits fractions normalized in
# floating point, which sum to one within about 1e-13 for a few hundred
# sizes, and refuses fractions in percent or a distribution that lost a
# tail.
FRACTION_SUM_ATOL = 1e-6


def _volume_distribution(sizes: Sequence[float],
                         volume_fractions: Sequence[float]
                         ) -> Tuple[np.ndarray, np.ndarray]:
    """Return a size distribution by volume as arrays after checks.

    Parameters
    ----------
    sizes : sequence of float
        Particle sizes in one unit of length, shape (num_sizes,), in any
        order.
    volume_fractions : sequence of float
        Fraction of the volume of the particles at each size [-], shape
        (num_sizes,), which sum to one.

    Returns
    -------
    lengths : numpy.ndarray
        ``sizes`` as a float array in their unit, shape (num_sizes,).
    fractions : numpy.ndarray
        ``volume_fractions`` as a float array [-], shape (num_sizes,).

    Raises
    ------
    PharmaPyValueError
        If a size or a fraction is not finite or is negative, if the two
        are not one-dimensional with one fraction per size, or if the
        fractions do not sum to one within ``FRACTION_SUM_ATOL``.
    """
    lengths = _require_values('sizes', sizes)  # unit of ``sizes``
    fractions = _require_values('volume_fractions',
                                volume_fractions)  # [-]

    if lengths.ndim != 1 or lengths.size == 0:
        raise PharmaPyValueError(
            "'sizes' must be a one-dimensional sequence with at least one "
            f'size; got shape {lengths.shape}.')
    if fractions.shape != lengths.shape:
        raise PharmaPyValueError(
            "'volume_fractions' must have one fraction per size, shape "
            f'{lengths.shape}; got shape {fractions.shape}.')

    total = float(fractions.sum())  # [-]
    if abs(total - 1.0) > FRACTION_SUM_ATOL:
        raise PharmaPyValueError(
            f"'volume_fractions' must sum to one; they sum to {total:g}. "
            'Divide them by their sum if they are in percent or are '
            'densities, after checking that no part of the distribution '
            'is missing.')

    return lengths, fractions


def weighted_mean_size(sizes: Sequence[float],
                       volume_fractions: Sequence[float]) -> float:
    """Evaluate the D[6,3] mean size of a size distribution by volume.

    D[6,3] is the cube root of the sixth moment of the sizes by number over
    their third moment, Eqs. 11 and 13 of Hilden et al. (2012, J. Pharm.
    Sci. 101:2364). With the fraction of the volume at each size it is::

        d63 = sum(volume_fractions * sizes ** 3) ** (1 / 3)

    which is the sum over the sizes in the equation of Johnson, as quoted
    in Appendix I of Rohrs et al. (2006, J. Pharm. Sci. 95:1049).

    Parameters
    ----------
    sizes : sequence of float
        Particle sizes in one unit of length, shape (num_sizes,), in any
        order.
    volume_fractions : sequence of float
        Fraction of the volume of the particles at each size [-], shape
        (num_sizes,), which sum to one. For particles of one density they
        are also the fractions of the mass.

    Returns
    -------
    float
        D[6,3] in the unit of ``sizes``.

    Raises
    ------
    PharmaPyValueError
        If a size or a fraction is not finite or is negative, if the two
        are not one-dimensional with one fraction per size, or if the
        fractions do not sum to one within ``FRACTION_SUM_ATOL``.

    Notes
    -----
    The cube of the size weights the largest particles: 5 % of the volume
    at 100 um over fines gives a D[6,3] of 36.8 um (Hilden et al., 2012,
    "Method Validation Considerations").
    """
    lengths, fractions = _volume_distribution(sizes, volume_fractions)

    return float(np.sum(fractions * lengths ** 3) ** (1 / 3))


def _phase_distribution(solid: SolidPhase, otherwise: str, corrected: str
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Read the sizes and volume fractions of the particles of a phase.

    Parameters
    ----------
    solid : PharmaPy.Phases.SolidPhase
        Solid phase with a size grid ``x_distrib`` [um] and a number
        distribution ``distrib`` [#/um] on it.
    otherwise : str
        What to do with a phase that is described otherwise, for the
        error message.
    corrected : str
        What takes the sizes and volume fractions of a corrected
        distribution, for the error message.

    Returns
    -------
    sizes : numpy.ndarray
        Sizes of the grid of the phase [m], shape (num_sizes,).
    volume_fractions : numpy.ndarray
        Fraction of the volume of the particles at each size [-], shape
        (num_sizes,), from ``SolidPhase.convert_distribution``.

    Raises
    ------
    PharmaPyTypeError
        If ``solid`` is not a ``SolidPhase``.
    PharmaPySpecificationError
        If the phase has no size distribution, as a phase that is
        described by its moments or by its mass alone.
    PharmaPyValueError
        If the number distribution has a negative value or is zero at
        every size.
    """
    if not isinstance(solid, SolidPhase):
        raise PharmaPyTypeError(
            "'solid' must be a PharmaPy SolidPhase; got "
            f'{type(solid).__name__}.')

    grid = getattr(solid, 'x_distrib', None)
    numbers = getattr(solid, 'distrib', None)
    if grid is None or numbers is None:
        raise PharmaPySpecificationError(
            'The solid phase has no size distribution: it needs both '
            f"'x_distrib' and 'distrib'. {otherwise}")

    numbers = np.asarray(numbers, dtype=float)  # [#/um]
    if np.any(numbers < 0):
        raise PharmaPyValueError(
            'The number distribution of the solid phase has negative '
            f'values, down to {numbers.min():g} against a largest '
            f'value of {numbers.max():g} #/um. Correct the '
            'distribution and give its sizes and volume fractions to '
            f'{corrected}.')
    if not np.any(numbers > 0):
        raise PharmaPyValueError(
            'The solid phase holds no particles: its number '
            'distribution is zero at every size.')

    sizes = np.asarray(grid, dtype=float) * METRE_PER_MICROMETRE  # [m]

    return sizes, solid.convert_distribution(num_distr=numbers)


def _api_column(press: TabletPress, api: str, quantity: str) -> int:
    """Return the column of the API in the tablets of a solved press.

    Parameters
    ----------
    press : PharmaPy.TabletPresses.TabletPress
        Solved press, whose ``result`` holds its tablets.
    api : str
        Name of the species of the press that is the API.
    quantity : str
        What is asked of the tablets, for the error message.

    Returns
    -------
    int
        Index of the API along the species axis of the mass fractions of
        the tablets, ``press.result.mass_frac``.

    Raises
    ------
    PharmaPyTypeError
        If ``press`` is not a ``TabletPress``.
    PharmaPySpecificationError
        If the press has not been solved.
    PharmaPyValueError
        If ``api`` is not a species of the press.
    """
    if not isinstance(press, TabletPress):
        raise PharmaPyTypeError(
            "'press' must be a PharmaPy TabletPress; got "
            f'{type(press).__name__}.')
    if getattr(press, 'result', None) is None:
        raise PharmaPySpecificationError(
            'The press has no tablets yet: solve it before asking for '
            f'{quantity} of its tablets.')
    if api not in press.name_species:
        raise PharmaPyValueError(
            f"'api' must be one of the species of the press, "
            f'{press.name_species}; got {api!r}.')

    return press.name_species.index(api)


class ParticlePopulation:
    """Particles of one material of a powder blend.

    A sample of a random mixture holds a number of the particles of each
    material that varies from sample to sample, and with it the mass of
    the material in the sample. That variation depends on the particles
    of the material only through the mean of their masses weighted by
    mass::

        mean_particle_mass = particle_density * shape_factor * d63 ** 3

    with ``d63`` the D[6,3] mean size: the standard deviation of the mass
    of the material in a sample that holds little of it is the square root
    of ``mean_particle_mass`` times that mass. For spheres this is Eq. 12
    of Hilden et al. (2012, J. Pharm. Sci. 101:2364).

    Parameters
    ----------
    d63 : float
        D[6,3] mean size of the particles [m]; see ``weighted_mean_size``.
    particle_density : float
        Density of one particle, the true density of the solid [kg/m**3].
    shape_factor : float, optional
        Volume of a particle over the cube of its size [-]. Default
        ``SPHERE_SHAPE_FACTOR``, for sizes that are diameters of spheres;
        it is one for cubes sized by their edge, and it is the ``kv`` of a
        ``PharmaPy.Phases.SolidPhase``.

    Raises
    ------
    PharmaPyValueError
        If a parameter is not finite or is not positive.

    Notes
    -----
    The density is that of a particle. Rohrs et al. (2006, J. Pharm. Sci.
    95:1049) define it as the density of the drug and Hilden et al. (2012)
    as the true density of the particles. The bulk density of the powder
    counts the voids between the particles and understates the mass of a
    particle.

    The sizes are those of the particles as they are in the blend. Hilden
    et al. (2012) point out that a measurement which disperses the powder
    more than the process does misses agglomerates; in their Figure 2,
    agglomerates that hold less than 10 % of the volume raise D[6,3] from
    29 to 138 um.
    """

    def __init__(self, d63: float, particle_density: float,
                 shape_factor: float = SPHERE_SHAPE_FACTOR) -> None:
        """Store the particles; see the class docstring."""
        self.d63 = _require_finite('d63', d63)  # [m]
        self.particle_density = _require_finite(
            'particle_density', particle_density)  # [kg/m**3]
        self.shape_factor = _require_finite('shape_factor',
                                            shape_factor)  # [-]

    @classmethod
    def from_distribution(cls, sizes: Sequence[float],
                          volume_fractions: Sequence[float],
                          particle_density: float,
                          shape_factor: float = SPHERE_SHAPE_FACTOR
                          ) -> 'ParticlePopulation':
        """Describe particles by their size distribution by volume.

        Parameters
        ----------
        sizes : sequence of float
            Particle sizes [m], shape (num_sizes,), in any order.
        volume_fractions : sequence of float
            Fraction of the volume, or of the mass, of the particles at
            each size [-], shape (num_sizes,), which sum to one.
        particle_density : float
            Density of one particle [kg/m**3].
        shape_factor : float, optional
            Volume of a particle over the cube of its size [-]. Default
            ``SPHERE_SHAPE_FACTOR``.

        Returns
        -------
        ParticlePopulation
            The particles, with the D[6,3] of the distribution.

        Raises
        ------
        PharmaPyValueError
            If the distribution is refused by ``weighted_mean_size``, if
            all of its volume is at a size of zero, or if a parameter is
            not finite or is not positive.
        """
        return cls(weighted_mean_size(sizes, volume_fractions),
                   particle_density, shape_factor)

    @classmethod
    def from_lognormal(cls, median: float, geometric_std: float,
                       particle_density: float,
                       shape_factor: float = SPHERE_SHAPE_FACTOR
                       ) -> 'ParticlePopulation':
        """Describe particles by a lognormal size distribution by volume.

        For sizes whose logarithm is normally distributed by volume::

            d63 = median * exp(1.5 * log(geometric_std) ** 2)

        which is Eq. 18 of Hilden et al. (2012, J. Pharm. Sci. 101:2364).

        Parameters
        ----------
        median : float
            Median size by volume, the d50 [m].
        geometric_std : float
            Geometric standard deviation of the sizes [-], at least one;
            one is particles of a single size.
        particle_density : float
            Density of one particle [kg/m**3].
        shape_factor : float, optional
            Volume of a particle over the cube of its size [-]. Default
            ``SPHERE_SHAPE_FACTOR``.

        Returns
        -------
        ParticlePopulation
            The particles, with the D[6,3] of the lognormal distribution.

        Raises
        ------
        PharmaPyValueError
            If a parameter is not finite, if the median, the density or
            the shape factor is not positive, or if the geometric standard
            deviation is below one.

        Notes
        -----
        The result is as good as the lognormal description of the large
        particles. For two milled powders, whose distributions were skewed
        to small sizes, Rohrs et al. (2006, J. Pharm. Sci. 95:1049) found
        that a width from the upper part of the distribution,
        ``(d97.7 / d50) ** 0.5``, predicted the variation they measured,
        and that the width ``(d84.1 / d15.9) ** 0.5`` overpredicted it
        (their Table 4 and Figure 4).
        """
        middle = _require_finite('median', median)  # [m]
        width = _require_finite('geometric_std', geometric_std, lower=1.0,
                                strict=False)  # [-]

        return cls(middle * math.exp(1.5 * math.log(width) ** 2),
                   particle_density, shape_factor)

    @classmethod
    def from_solid_phase(cls, solid: SolidPhase) -> 'ParticlePopulation':
        """Describe the particles of a solid phase by its distribution.

        The sizes are the grid of the phase, the fractions of the volume
        follow from its number distribution with
        ``SolidPhase.convert_distribution``, the density is the solid
        density of the phase and the shape factor is its ``kv``.

        Parameters
        ----------
        solid : PharmaPy.Phases.SolidPhase
            Solid phase with a size grid ``x_distrib`` [um] and a number
            distribution ``distrib`` [#/um] on it, such as the crystals
            that leave a crystallizer.

        Returns
        -------
        ParticlePopulation
            The particles of the phase, with their D[6,3] [m], their
            density [kg/m**3] and their shape factor [-].

        Raises
        ------
        PharmaPyTypeError
            If ``solid`` is not a ``SolidPhase``.
        PharmaPySpecificationError
            If the phase has no size distribution, as a phase that is
            described by its moments or by its mass alone.
        PharmaPyValueError
            If the number distribution has a negative value or is zero at
            every size.

        Notes
        -----
        The particles are taken to be the phase as a whole; a phase of
        several species is treated as particles of their mixture.

        A negative number density is refused, not set to zero: whether it
        is the undershoot of a solver or a defect of the distribution is
        for the user to decide, and ``from_distribution`` takes the sizes
        and fractions that follow from that decision.

        A phase that is described by seven or more moments has a D[6,3]
        of ``(moments[6] / moments[3]) ** (1 / 3)`` [m], which the
        constructor takes.
        """
        sizes, fractions = _phase_distribution(
            solid, 'Give the D[6,3] of a phase that is described otherwise '
            'to ParticlePopulation.', 'ParticlePopulation.from_distribution')

        return cls.from_distribution(sizes, fractions,
                                     float(solid.getDensity()), solid.kv)

    @property
    def mean_particle_mass(self) -> float:
        """Mean of the masses of the particles weighted by mass [kg]."""
        return self.particle_density * self.shape_factor * self.d63 ** 3


class ContentUniformity:
    """Variation of the dose of tablets from the particles they hold.

    A tablet pressed from a random mixture holds a number of particles of
    the active ingredient (API) that varies from tablet to tablet. For
    tablets of mass ``tablet_mass`` with a mass fraction ``api_fraction``
    of API, the coefficient of variation of the API mass in a tablet, its
    standard deviation over its mean ``dose``, is::

        dose = api_fraction * tablet_mass
        cv ** 2 = (1 - api_fraction) ** 2 * api_particle_mass / dose
            + (1 - api_fraction) * excipient_particle_mass / tablet_mass

    where each particle mass is the ``mean_particle_mass`` of a
    ``ParticlePopulation``.

    With an ``excipient_particle_mass`` of zero and spherical particles
    this is Eq. 5 of Shahab et al. (2026, Comput. Chem. Eng. 209:109593).
    It is the equation of Johnson for a dilute drug, as quoted in Appendix
    I of Rohrs et al. (2006, J. Pharm. Sci. 95:1049) and written with
    D[6,3] in Eq. 17 of Hilden et al. (2012, J. Pharm. Sci. 101:2364),
    times the excipient load ``1 - api_fraction`` by which Rohrs et al.
    (2006, "Number of Particles Described by Poisson Distribution")
    correct it for drug loads between 1 % and 10 %.

    Parameters
    ----------
    api_particle_mass : float
        Mean of the masses of the API particles weighted by mass [kg].
    excipient_particle_mass : float, optional
        Mean of the masses, weighted by mass, of the particles of
        everything in the tablets that is not API [kg]. For several
        excipients it is the sum of the mean particle mass of each times
        its share of the mass that is not API. Default zero, for
        excipients much finer than the API, which is the form of Shahab et
        al. (2026).

    Raises
    ------
    PharmaPyValueError
        If a particle mass is not finite, if that of the API is not
        positive or if that of the excipients is negative.

    Notes
    -----
    Derivation. Tablets of mass ``M`` are cut from a random sequence of
    particles of which a mass fraction ``x`` is API. Particle ``j`` has
    the mass ``m_j`` and holds the API mass ``a_j``, which is ``m_j`` or
    zero. The API mass of a tablet differs from ``x * M`` by the sum of
    ``a_j - x * m_j`` over its particles. These terms are independent with
    a mean of zero, and a tablet holds ``M / mean(m)`` particles on
    average, so the variance of the API mass of a tablet is
    ``M * mean((a - x * m) ** 2) / mean(m)``, which is::

        M * x * (1 - x) * ((1 - x) * api_particle_mass
                           + x * excipient_particle_mass)

    with ``mean(m ** 2) / mean(m)`` of the particles of a material as its
    particle mass. Dividing by ``(x * M) ** 2`` gives the expression
    above. It holds for tablets of many particles.

    The factor ``1 - api_fraction`` on the API term comes from the fixed
    mass of the tablet: an API particle more leaves that much less room
    for the rest. Rohrs et al. (2006) give the equation of Johnson as good
    up to a drug load of about 1 % when the sizes of drug and excipient
    differ less than fivefold; the excipient term accounts for excipient
    particles that are not much finer than those of the API.

    The result is the least variation that the particles allow. It leaves
    out a blend whose composition drifts in time, tablets of unequal mass,
    segregation, and the error of the assay. With few particles in a dose
    the doses are not normally distributed: Rohrs et al. (2006) measured
    skewed doses at their lowest doses, from single large particles.
    """

    def __init__(self, api_particle_mass: float,
                 excipient_particle_mass: float = 0.0) -> None:
        """Store the particle masses; see the class docstring."""
        self.api_particle_mass = _require_finite(
            'api_particle_mass', api_particle_mass)  # [kg]
        self.excipient_particle_mass = _require_finite(
            'excipient_particle_mass', excipient_particle_mass,
            strict=False)  # [kg]

    @staticmethod
    def _tablets(tablet_mass: Union[float, np.ndarray],
                 api_fraction: Union[float, np.ndarray]
                 ) -> Tuple[np.ndarray, np.ndarray]:
        """Return the mass and the API fraction of tablets after checks.

        Parameters
        ----------
        tablet_mass : float or numpy.ndarray
            Mass of a tablet [kg], any shape.
        api_fraction : float or numpy.ndarray
            Mass fraction of API in the tablets [-], any shape.

        Returns
        -------
        mass : numpy.ndarray
            ``tablet_mass`` as a float array of its shape [kg].
        fraction : numpy.ndarray
            ``api_fraction`` as a float array of its shape [-].

        Raises
        ------
        PharmaPyValueError
            If a tablet mass is not finite or is not positive, or if an
            API fraction is not finite or is outside zero to one.
        """
        mass = _require_values('tablet_mass', tablet_mass,
                               positive=True)  # [kg]
        fraction = _require_values('api_fraction', api_fraction)  # [-]
        if np.any(fraction > 1):
            raise PharmaPyValueError(
                "'api_fraction' is a mass fraction and must be at most 1; "
                f'got {api_fraction!r}.')

        return mass, fraction

    def coefficient_of_variation(self,
                                 tablet_mass: Union[float, np.ndarray],
                                 api_fraction: Union[float, np.ndarray]
                                 ) -> Union[float, np.ndarray]:
        """Evaluate the coefficient of variation of the dose of tablets.

        Parameters
        ----------
        tablet_mass : float or numpy.ndarray
            Mass of a tablet [kg], positive, of any shape that broadcasts
            with ``api_fraction``.
        api_fraction : float or numpy.ndarray
            Mass fraction of API in the tablets [-], from zero to one.

        Returns
        -------
        float or numpy.ndarray
            Standard deviation of the API mass of a tablet over its mean
            [-], with the broadcast shape of the two inputs. It is
            infinite where ``api_fraction`` is zero, tablets without API,
            and zero where it is one.

        Raises
        ------
        PharmaPyValueError
            If a tablet mass is not finite or is not positive, or if an
            API fraction is not finite or is outside zero to one.
        """
        mass, fraction = self._tablets(tablet_mass, api_fraction)
        excipient_load = 1 - fraction  # [-]

        with np.errstate(divide='ignore'):
            api_term = (excipient_load ** 2 * self.api_particle_mass
                        / (fraction * mass))  # [-]
        excipient_term = (excipient_load * self.excipient_particle_mass
                          / mass)  # [-]

        return np.sqrt(api_term + excipient_term)

    def effective_particles(self, tablet_mass: Union[float, np.ndarray],
                            api_fraction: Union[float, np.ndarray]
                            ) -> Union[float, np.ndarray]:
        """Evaluate the number of API particles that a dose amounts to.

        Parameters
        ----------
        tablet_mass : float or numpy.ndarray
            Mass of a tablet [kg], positive, of any shape that broadcasts
            with ``api_fraction``.
        api_fraction : float or numpy.ndarray
            Mass fraction of API in the tablets [-], from zero to one.

        Returns
        -------
        float or numpy.ndarray
            Dose over ``api_particle_mass`` [-], with the broadcast shape
            of the two inputs: the number of particles of the mean mass
            that make a dose.

        Raises
        ------
        PharmaPyValueError
            If a tablet mass is not finite or is not positive, or if an
            API fraction is not finite or is outside zero to one.

        Notes
        -----
        The inverse of its square root is the coefficient of variation of
        a dilute drug. It is far below the count of the API particles in
        a tablet, most of which are small, and it is the number to look at
        before treating the doses as normally distributed.
        """
        mass, fraction = self._tablets(tablet_mass, api_fraction)

        return fraction * mass / self.api_particle_mass

    def tablet_profile(self, press: TabletPress, api: str
                       ) -> Dict[str, np.ndarray]:
        """Evaluate the variation of the dose of the tablets of a press.

        Parameters
        ----------
        press : PharmaPy.TabletPresses.TabletPress
            Solved press. Its ``result`` holds the mass of a tablet [kg]
            and the mass fractions of the tablets [-] at the times of its
            last solve [s].
        api : str
            Name of the species of the press that is the API.

        Returns
        -------
        dict of str to numpy.ndarray
            Four arrays of shape (num_times,): ``time`` [s]; ``dose``,
            the API mass of a tablet [kg]; ``coefficient_of_variation``,
            the standard deviation of the dose over the dose [-]; and
            ``effective_particles``, the number of API particles that a
            dose amounts to [-].

        Raises
        ------
        PharmaPyTypeError
            If ``press`` is not a ``TabletPress``.
        PharmaPySpecificationError
            If the press has not been solved.
        PharmaPyValueError
            If ``api`` is not a species of the press.

        Notes
        -----
        The variation at a time is that among tablets pressed at that
        time. A composition that changes along the profile adds to the
        variation among the tablets of a batch, and is not part of it.
        """
        column = _api_column(press, api, 'the content uniformity')
        result = press.result
        tablet_mass = np.array(result.tablet_mass, dtype=float)  # [kg]
        api_fraction = np.array(result.mass_frac, dtype=float)[:, column]

        return {
            'time': np.array(result.time, dtype=float),
            'dose': api_fraction * tablet_mass,
            'coefficient_of_variation': self.coefficient_of_variation(
                tablet_mass, api_fraction),
            'effective_particles': self.effective_particles(tablet_mass,
                                                            api_fraction)}
