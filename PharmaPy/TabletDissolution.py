"""Dissolution of the drug of tablets.

Release of the drug crystals of a tablet as liquid enters its pores, and
dissolution of the crystals under sink conditions.
"""

import math
import sys
from typing import Callable, Dict, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import brentq

from PharmaPy.Errors import PharmaPyTypeError, PharmaPyValueError
from PharmaPy.Feeders import _require_finite
from PharmaPy.Phases import SolidPhase
from PharmaPy.RollerCompactors import _require_values
from PharmaPy.TabletPresses import TabletPress
from PharmaPy.TabletQuality import (_api_column, _phase_distribution,
                                    _volume_distribution)

# [m], exact: one micrometre. Size at which the rate coefficient of a
# crystal is stated. Yang et al. (2026, Int. J. Pharm. 701:127084) write
# the size in micrometres in their Eq. 6, so a rate coefficient of their
# Table 8 is the rate of a crystal of one micrometre.
REFERENCE_SIZE = 1.0e-6
# [-], nodes of the Gauss-Legendre rule over the release of a tablet.
# Design choice from a measurement. The rule is least accurate when
# crystals vanish while the tablet still releases others, which puts kinks
# in the integrand: for crystals of one and of two sizes in that case, 64
# nodes gave the dissolved fraction within 2e-8 of an adaptive quadrature
# that breaks at the kinks, 32 nodes within 4e-7 and 16 nodes within 4e-6.
QUADRATURE_NODES = 64
# [-], relative tolerance of the time at which a fraction has dissolved.
# Design choice: it is below the accuracy of the dissolved fraction with
# ``QUADRATURE_NODES``, so that the root finding adds no error of its own.
TIME_RTOL = 1.0e-9
# Release laws of ``SinkDissolution`` by name: the wetting front of
# Ferdoush and Gonzalez (2024, Int. J. Pharm. 664:124635) and the
# first-order release of Yang et al. (2026).
RELEASE_LAWS = ('wetting_front', 'first_order')


def exponential_capillary_radius(porosity: Union[float, np.ndarray],
                                 critical_radius: float,
                                 critical_porosity: float,
                                 exponent: float
                                 ) -> Union[float, np.ndarray]:
    """Evaluate a capillary radius that rises exponentially with porosity.

    Eq. 29 of Ferdoush and Gonzalez (2024, Int. J. Pharm. 664:124635)::

        radius = critical_radius * exp(
            exponent * (porosity - critical_porosity) / porosity)

    Parameters
    ----------
    porosity : float or numpy.ndarray
        Porosity of the tablet [-], above zero and up to
        ``critical_porosity``, any shape.
    critical_radius : float
        Effective capillary radius at ``critical_porosity`` [m].
    critical_porosity : float
        Porosity at which the tablet has no tensile strength, the largest
        at which the powder forms a tablet [-], above zero and below one.
    exponent : float
        Sensitivity of the radius to the porosity [-], not negative.

    Returns
    -------
    float or numpy.ndarray
        Effective capillary radius of the pores of the tablet [m], with
        the shape of ``porosity``.

    Raises
    ------
    PharmaPyValueError
        If a parameter is not finite or is outside its range, or if a
        porosity is not above zero or exceeds ``critical_porosity``.

    Notes
    -----
    The radius is not measured: the source estimates it from dissolution
    profiles. For acetaminophen in microcrystalline cellulose at
    porosities of 0.28 to 0.40 it reports a ``critical_radius`` of 9.75 nm
    and an ``exponent`` of 0.36, with a ``critical_porosity`` of 0.43.
    """
    void = _require_values('porosity', porosity, positive=True)  # [-]
    radius = _require_finite('critical_radius', critical_radius)  # [m]
    limit = _require_finite('critical_porosity', critical_porosity)  # [-]
    slope = _require_finite('exponent', exponent, strict=False)  # [-]

    if limit >= 1:
        raise PharmaPyValueError(
            "'critical_porosity' is a volume fraction and must be below "
            f'1; got {critical_porosity!r}.')
    if np.any(void > limit):
        raise PharmaPyValueError(
            "'porosity' must not exceed 'critical_porosity' "
            f'({limit:g}), above which the powder forms no tablet; got '
            f'{porosity!r}.')

    return radius * np.exp(slope * (void - limit) / void)


def kozeny_carman_capillary_radius(porosity: Union[float, np.ndarray],
                                   radius_coefficient: float
                                   ) -> Union[float, np.ndarray]:
    """Evaluate a capillary radius from the Kozeny-Carman porosity group.

    Eq. 14 of Yang et al. (2026, Int. J. Pharm. 701:127084)::

        radius = radius_coefficient * porosity ** 3 / (1 - porosity) ** 2

    The group of the porosity is the one of the Kozeny-Carman permeability
    of a packed bed.

    Parameters
    ----------
    porosity : float or numpy.ndarray
        Porosity of the tablet [-], above zero and below one, any shape.
    radius_coefficient : float
        Effective capillary radius over the porosity group [m].

    Returns
    -------
    float or numpy.ndarray
        Effective capillary radius of the pores of the tablet [m], with
        the shape of ``porosity``.

    Raises
    ------
    PharmaPyValueError
        If the coefficient is not finite or is not positive, or if a
        porosity is not finite or is outside zero to one.

    Notes
    -----
    The source fits ``radius_coefficient`` to dissolution profiles of
    tablets. The release depends on the product of the radius and the
    cosine of the contact angle, see ``penetration_coefficient``, so a
    fitted coefficient holds with the contact angle of its fit.
    """
    void = _require_values('porosity', porosity, positive=True)  # [-]
    coefficient = _require_finite('radius_coefficient',
                                  radius_coefficient)  # [m]

    if np.any(void >= 1):
        raise PharmaPyValueError(
            "'porosity' is a volume fraction and must be below 1; got "
            f'{porosity!r}.')

    return coefficient * void ** 3 / (1 - void) ** 2


def penetration_coefficient(capillary_radius: Union[float, np.ndarray],
                            surface_tension: float, contact_angle: float,
                            viscosity: float) -> Union[float, np.ndarray]:
    """Evaluate the coefficient of capillary penetration of a liquid.

    The liquid enters the pores of a solid to a depth that grows with the
    square root of time, the Washburn equation::

        depth = sqrt(coefficient * time)
        coefficient = (capillary_radius * surface_tension
                       * cos(contact_angle) / (2 * viscosity))

    which is the front of Eq. 19 of Ferdoush and Gonzalez (2024, Int. J.
    Pharm. 664:124635) and of Eq. 13 of Yang et al. (2026, Int. J. Pharm.
    701:127084).

    Parameters
    ----------
    capillary_radius : float or numpy.ndarray
        Effective capillary radius of the pores [m], any shape.
    surface_tension : float
        Surface tension of the liquid [N/m].
    contact_angle : float
        Contact angle between the liquid and the solid [rad], from zero to
        below ``pi / 2``.
    viscosity : float
        Dynamic viscosity of the liquid [Pa s].

    Returns
    -------
    float or numpy.ndarray
        Penetration coefficient [m**2/s], with the shape of
        ``capillary_radius``.

    Raises
    ------
    PharmaPyValueError
        If a parameter is not finite or is not positive, or if the contact
        angle is outside zero to below ``pi / 2``.

    Notes
    -----
    The angle is in radians, and an angle of ``pi / 2`` or more is
    refused: a liquid that does not wet the solid does not enter its
    pores by itself. The range also refuses an angle given in degrees.
    """
    radius = _require_values('capillary_radius', capillary_radius,
                             positive=True)  # [m]
    tension = _require_finite('surface_tension', surface_tension)  # [N/m]
    resistance = _require_finite('viscosity', viscosity)  # [Pa s]
    angle = _require_finite('contact_angle', contact_angle,
                            strict=False)  # [rad]

    if angle >= math.pi / 2:
        raise PharmaPyValueError(
            "'contact_angle' must be in radians and below pi / 2, the "
            f'angle of a liquid that wets the solid; got {contact_angle!r}. '
            'Convert an angle in degrees with numpy.deg2rad.')

    return radius * tension * math.cos(angle) / (2 * resistance)


class _PenetrationRelease:
    """Release of the drug of a tablet as liquid enters its pores.

    The released fraction of the drug is a function of the depth that the
    liquid has reached, ``sqrt(penetration_coefficient * time)``. Each law
    gives that function in ``released_at_depth``, its derivative in
    ``release_per_depth`` and the depth of a wet tablet in
    ``wetting_depth``.

    Parameters
    ----------
    penetration_coefficient : float
        Coefficient of capillary penetration of the liquid into the tablet
        [m**2/s]; see ``penetration_coefficient``.

    Raises
    ------
    PharmaPyValueError
        If the coefficient is not finite or is not positive.
    """

    def __init__(self, penetration_coefficient: float) -> None:
        """Store the coefficient; see the class docstring."""
        self.penetration_coefficient = _require_finite(
            'penetration_coefficient', penetration_coefficient)  # [m**2/s]

    @property
    def wetting_time(self) -> float:
        """Time at which the liquid reaches ``wetting_depth`` [s]."""
        return self.wetting_depth ** 2 / self.penetration_coefficient

    @property
    def release_depth(self) -> float:
        """Depth beyond which the tablet releases nothing more [m]."""
        return self.wetting_depth

    def depth(self, time: Union[float, np.ndarray]
              ) -> Union[float, np.ndarray]:
        """Evaluate the depth that the liquid has reached.

        Parameters
        ----------
        time : float or numpy.ndarray
            Time since the tablet met the liquid [s], not negative, any
            shape.

        Returns
        -------
        float or numpy.ndarray
            Depth of the liquid front below the surface of a tablet
            without bound [m], with the shape of ``time``.

        Raises
        ------
        PharmaPyValueError
            If a time is not finite or is negative.
        """
        elapsed = _require_values('time', time)  # [s]

        return np.sqrt(self.penetration_coefficient * elapsed)

    def released_fraction(self, time: Union[float, np.ndarray]
                          ) -> Union[float, np.ndarray]:
        """Evaluate the fraction of the drug that the tablet has released.

        Parameters
        ----------
        time : float or numpy.ndarray
            Time since the tablet met the liquid [s], not negative, any
            shape.

        Returns
        -------
        float or numpy.ndarray
            Released fraction of the drug of the tablet [-], from zero to
            one, with the shape of ``time``.

        Raises
        ------
        PharmaPyValueError
            If a time is not finite or is negative.
        """
        return self.released_at_depth(self.depth(time))


class WettingFront(_PenetrationRelease):
    """Wetting of a flat-faced cylindrical tablet from all of its surface.

    The liquid enters from the two faces and from the band at one rate,
    and the drug of the wet part is released: Eqs. 19 to 21 of Ferdoush
    and Gonzalez (2024, Int. J. Pharm. 664:124635). With ``depth`` the
    depth that the liquid has reached, the wet fraction of the volume is::

        released = 1 - (1 - 2 * depth / diameter) ** 2 * (
            1 - 2 * depth / height)

    until the fronts meet at ``wetting_depth``, the smaller of the radius
    and half of the height.

    Parameters
    ----------
    penetration_coefficient : float
        Coefficient of capillary penetration of the liquid into the tablet
        [m**2/s]; see ``penetration_coefficient``.
    diameter : float
        Diameter of the dry tablet [m].
    height : float
        Height of the dry tablet [m].

    Raises
    ------
    PharmaPyValueError
        If a parameter is not finite or is not positive.

    Notes
    -----
    The drug is taken to be spread evenly over the tablet, so that the wet
    fraction of the volume is the released fraction of the drug. The
    tablet keeps its shape: cracks and disintegration during wetting,
    which expose the drug sooner, are outside the model of the source.
    """

    def __init__(self, penetration_coefficient: float, diameter: float,
                 height: float) -> None:
        """Store the tablet; see the class docstring."""
        super().__init__(penetration_coefficient)
        self.diameter = _require_finite('diameter', diameter)  # [m]
        self.height = _require_finite('height', height)  # [m]

    @property
    def wetting_depth(self) -> float:
        """Depth at which the fronts meet and the tablet is wet [m]."""
        return min(self.diameter, self.height) / 2

    def released_at_depth(self, depth: Union[float, np.ndarray]
                          ) -> Union[float, np.ndarray]:
        """Evaluate the wet fraction of the tablet at a depth of the front.

        Parameters
        ----------
        depth : float or numpy.ndarray
            Depth that the liquid has reached [m], not negative, any
            shape.

        Returns
        -------
        float or numpy.ndarray
            Wet fraction of the volume of the tablet [-], with the shape
            of ``depth``; one from ``wetting_depth`` on.

        Raises
        ------
        PharmaPyValueError
            If a depth is not finite or is negative.
        """
        reach = np.minimum(_require_values('depth', depth),
                           self.wetting_depth)  # [m]
        dry_radius = 1 - 2 * reach / self.diameter  # [-]
        dry_height = 1 - 2 * reach / self.height  # [-]

        return 1 - dry_radius ** 2 * dry_height

    def release_per_depth(self, depth: Union[float, np.ndarray]
                          ) -> Union[float, np.ndarray]:
        """Evaluate the derivative of the wet fraction in the depth.

        Parameters
        ----------
        depth : float or numpy.ndarray
            Depth that the liquid has reached [m], not negative, any
            shape.

        Returns
        -------
        float or numpy.ndarray
            Wet fraction of the volume gained per depth of the front
            [1/m], with the shape of ``depth``; zero from
            ``wetting_depth`` on.

        Raises
        ------
        PharmaPyValueError
            If a depth is not finite or is negative.
        """
        reach = _require_values('depth', depth)  # [m]
        dry_radius = 1 - 2 * reach / self.diameter  # [-]
        dry_height = 1 - 2 * reach / self.height  # [-]
        # Surface of the dry core over the volume of the tablet: its band
        # and its two faces.
        gain = (4 * dry_radius * dry_height / self.diameter
                + 2 * dry_radius ** 2 / self.height)  # [1/m]

        return gain * (reach < self.wetting_depth)


class FirstOrderRelease(_PenetrationRelease):
    """Release of the crystals of a tablet in proportion to those bound.

    Eq. 16 of Yang et al. (2026, Int. J. Pharm. 701:127084) for tablets
    made by direct compression: the crystals still bound in the tablet
    leave it at the rate of their Eq. 13, the rate of capillary
    penetration over a length of the pores::

        d(bound)/dt = -d(depth)/dt / pore_length * bound
        pore_length = pore_volume ** (1 / 3)

    whose solution for a tablet that meets the liquid at time zero is::

        released = 1 - exp(-depth / pore_length)

    Parameters
    ----------
    penetration_coefficient : float
        Coefficient of capillary penetration of the liquid into the tablet
        [m**2/s]; see ``penetration_coefficient``.
    pore_volume : float
        Volume of the pores of the tablet, its porosity times its volume
        [m**3].

    Raises
    ------
    PharmaPyValueError
        If a parameter is not finite or is not positive.

    Notes
    -----
    The release slows down without an end: ``wetting_depth`` and
    ``wetting_time`` are infinite.
    """

    wetting_depth = math.inf  # [m]

    def __init__(self, penetration_coefficient: float,
                 pore_volume: float) -> None:
        """Store the tablet; see the class docstring."""
        super().__init__(penetration_coefficient)
        self.pore_volume = _require_finite('pore_volume',
                                           pore_volume)  # [m**3]

    @property
    def pore_length(self) -> float:
        """Cube root of the volume of the pores of the tablet [m]."""
        return self.pore_volume ** (1 / 3)

    @property
    def release_depth(self) -> float:
        """Depth beyond which the release is lost in round-off [m].

        The bound fraction ``exp(-depth / pore_length)`` is there below
        the spacing of floating-point numbers at one.
        """
        return -math.log(sys.float_info.epsilon) * self.pore_length

    def released_at_depth(self, depth: Union[float, np.ndarray]
                          ) -> Union[float, np.ndarray]:
        """Evaluate the released fraction at a depth of the front.

        Parameters
        ----------
        depth : float or numpy.ndarray
            Depth that the liquid has reached [m], not negative, any
            shape.

        Returns
        -------
        float or numpy.ndarray
            Fraction of the crystals of the tablet that are released [-],
            with the shape of ``depth``.

        Raises
        ------
        PharmaPyValueError
            If a depth is not finite or is negative.
        """
        reach = _require_values('depth', depth)  # [m]

        return -np.expm1(-reach / self.pore_length)

    def release_per_depth(self, depth: Union[float, np.ndarray]
                          ) -> Union[float, np.ndarray]:
        """Evaluate the derivative of the released fraction in the depth.

        Parameters
        ----------
        depth : float or numpy.ndarray
            Depth that the liquid has reached [m], not negative, any
            shape.

        Returns
        -------
        float or numpy.ndarray
            Fraction of the crystals released per depth of the front
            [1/m], with the shape of ``depth``.

        Raises
        ------
        PharmaPyValueError
            If a depth is not finite or is negative.
        """
        reach = _require_values('depth', depth)  # [m]

        return np.exp(-reach / self.pore_length) / self.pore_length


class CrystalDissolution:
    """Dissolution of loose crystals under sink conditions.

    A crystal in the liquid shrinks at a rate that may depend on its
    size::

        d(size)/dt = -rate_coefficient * (size / reference_size) ** exponent

    This is the population balance of the crystals solved along its
    characteristics. After a time ``time`` in the liquid a crystal of
    initial size ``size_0`` has the size given by::

        (size / reference_size) ** (1 - exponent) = (
            (size_0 / reference_size) ** (1 - exponent)
            - (1 - exponent) * rate_coefficient * time / reference_size)

    until it vanishes, and the dissolved fraction of the crystals is one
    less the sum of ``volume_fractions * (size / size_0) ** 3``.

    With an ``exponent`` of zero it is the model of Ferdoush and Gonzalez
    (2024, Int. J. Pharm. 664:124635, Eqs. 5, 6 and 9), a rate that is the
    same for every size. With an exponent it is Eq. 6 of Yang et al.
    (2026, Int. J. Pharm. 701:127084) far from saturation.

    Parameters
    ----------
    sizes : sequence of float
        Sizes of the crystals [m], shape (num_sizes,), in any order.
    volume_fractions : sequence of float
        Fraction of the volume, or of the mass, of the crystals at each
        size [-], shape (num_sizes,), which sum to one.
    rate_coefficient : float
        Rate at which a crystal of ``reference_size`` shrinks [m/s].
    exponent : float, optional
        Exponent of the size in the rate [-], below one. Default zero.
    reference_size : float, optional
        Size at which ``rate_coefficient`` is the rate [m]. Default
        ``REFERENCE_SIZE``. It has no effect with an exponent of zero.

    Raises
    ------
    PharmaPyValueError
        If a size or a fraction is not finite or is negative, if the two
        are not one-dimensional with one fraction per size, if the
        fractions do not sum to one within the ``FRACTION_SUM_ATOL`` of
        ``PharmaPy.TabletQuality``, if a size that holds crystals is
        zero, if ``rate_coefficient`` or ``reference_size`` is not finite
        or is not positive, or if ``exponent`` is not finite or is not
        below one.

    Notes
    -----
    The size is the one in which the rate coefficient was fitted, a
    diameter in both sources. The result does not depend on the shape of
    the crystals as long as they keep it while they shrink.

    Sink conditions: the liquid stays far from saturation, so that the
    rate does not fall as the drug dissolves. The rate of Yang et al.
    (2026) carries the factor ``1 - concentration / solubility``, which is
    taken as one.

    An exponent below one makes every crystal vanish in a finite time,
    ``dissolution_time`` for the largest. The sources report exponents
    from 0 to 0.61.

    Sizes without crystals are left out, and the fractions of the others
    are divided by their sum.
    """

    def __init__(self, sizes: Sequence[float],
                 volume_fractions: Sequence[float], rate_coefficient: float,
                 exponent: float = 0.0,
                 reference_size: float = REFERENCE_SIZE) -> None:
        """Store the crystals and their rate; see the class docstring."""
        lengths, fractions = _volume_distribution(sizes, volume_fractions)
        held = fractions > 0
        if np.any(lengths[held] == 0):
            raise PharmaPyValueError(
                "'sizes' must be positive where 'volume_fractions' is: a "
                'crystal of size zero holds no volume.')

        self.sizes = lengths[held]  # [m]
        self.volume_fractions = fractions[held] / fractions[held].sum()
        self.rate_coefficient = _require_finite(
            'rate_coefficient', rate_coefficient)  # [m/s]
        self.reference_size = _require_finite('reference_size',
                                              reference_size)  # [m]

        try:
            power = float(exponent)  # [-]
        except (TypeError, ValueError):
            power = math.nan
        if not (math.isfinite(power) and power < 1):
            raise PharmaPyValueError(
                "'exponent' must be a finite number below 1, so that a "
                f'crystal dissolves in a finite time; got {exponent!r}.')
        self.exponent = power  # [-]

    @classmethod
    def from_solid_phase(cls, solid: SolidPhase, rate_coefficient: float,
                         exponent: float = 0.0,
                         reference_size: float = REFERENCE_SIZE
                         ) -> 'CrystalDissolution':
        """Describe the crystals of a solid phase by its distribution.

        The sizes are the grid of the phase and the fractions of the
        volume follow from its number distribution with
        ``SolidPhase.convert_distribution``.

        Parameters
        ----------
        solid : PharmaPy.Phases.SolidPhase
            Crystals of the drug, with a size grid ``x_distrib`` [um] and
            a number distribution ``distrib`` [#/um] on it, such as the
            crystals that leave a crystallizer.
        rate_coefficient : float
            Rate at which a crystal of ``reference_size`` shrinks [m/s].
        exponent : float, optional
            Exponent of the size in the rate [-], below one. Default zero.
        reference_size : float, optional
            Size at which ``rate_coefficient`` is the rate [m]. Default
            ``REFERENCE_SIZE``.

        Returns
        -------
        CrystalDissolution
            The crystals of the phase and their dissolution.

        Raises
        ------
        PharmaPyTypeError
            If ``solid`` is not a ``SolidPhase``.
        PharmaPySpecificationError
            If the phase has no size distribution, as a phase that is
            described by its moments or by its mass alone.
        PharmaPyValueError
            If the number distribution has a negative value or is zero at
            every size, or if a parameter of the rate is outside its
            range; see the class docstring.

        Notes
        -----
        The rate coefficient must be that of the measure of size of the
        grid of the phase. The crystals are taken to reach the tablet
        with the sizes of the phase: a change of size in the units between
        the two is for the user to apply to the phase.

        A negative number density is refused, not set to zero; see
        ``PharmaPy.TabletQuality.ParticlePopulation.from_solid_phase``.
        """
        sizes, fractions = _phase_distribution(
            solid, 'Give the sizes and volume fractions of a phase that is '
            'described otherwise to CrystalDissolution.',
            'CrystalDissolution')

        return cls(sizes, fractions, rate_coefficient, exponent,
                   reference_size)

    def _transformed(self) -> Tuple[np.ndarray, float]:
        """Return the sizes and the rate in the variable that is linear.

        Returns
        -------
        start : numpy.ndarray
            ``(sizes / reference_size) ** (1 - exponent)`` [-], shape
            (num_sizes,), which falls linearly in time.
        shrink : float
            Rate at which that variable falls [1/s].
        """
        power = 1 - self.exponent  # [-]
        start = (self.sizes / self.reference_size) ** power  # [-]
        shrink = (power * self.rate_coefficient
                  / self.reference_size)  # [1/s]

        return start, shrink

    @property
    def dissolution_time(self) -> float:
        """Time in the liquid at which the largest crystal vanishes [s]."""
        start, shrink = self._transformed()

        return float(start.max() / shrink)

    def dissolved_fraction(self, time: Union[float, np.ndarray]
                           ) -> Union[float, np.ndarray]:
        """Evaluate the dissolved fraction of the crystals.

        Parameters
        ----------
        time : float or numpy.ndarray
            Time that the crystals have spent in the liquid [s], not
            negative, any shape.

        Returns
        -------
        float or numpy.ndarray
            Fraction of the mass of the crystals that has dissolved [-],
            with the shape of ``time``; one from ``dissolution_time`` on.

        Raises
        ------
        PharmaPyValueError
            If a time is not finite or is negative.
        """
        elapsed = _require_values('time', time)  # [s]
        start, shrink = self._transformed()
        left = np.maximum(start - shrink * elapsed[..., np.newaxis],
                          0.0)  # [-]
        # (size / size_0) ** 3 in the transformed variable.
        volume_left = (left / start) ** (3 / (1 - self.exponent))  # [-]

        return (1 - volume_left) @ self.volume_fractions


class DissolvingTablet:
    """Dissolution of the drug of a tablet under sink conditions.

    The crystals of a tablet start to dissolve when the tablet releases
    them, so the dissolved fraction of the drug is the convolution in time
    of the release with the dissolution of loose crystals::

        dissolved(time) = integral over the release up to time of
            crystals.dissolved_fraction(time - release_time)

    which is Eq. 23 of Ferdoush and Gonzalez (2024, Int. J. Pharm.
    664:124635). With a ``FirstOrderRelease`` it is the solution of the
    two population balances of Yang et al. (2026, Int. J. Pharm.
    701:127084, Eqs. 16 to 18) far from saturation.

    Parameters
    ----------
    crystals : CrystalDissolution
        Crystals of the drug and their dissolution as loose crystals.
    release : WettingFront or FirstOrderRelease
        Release of the crystals from the tablet.
    quadrature_nodes : int, optional
        Nodes of the Gauss-Legendre rule that evaluates the integral [-],
        at least two. Default ``QUADRATURE_NODES``.

    Raises
    ------
    PharmaPyTypeError
        If ``crystals`` is not a ``CrystalDissolution`` or ``release`` is
        not one of the release laws of this module.
    PharmaPyValueError
        If ``quadrature_nodes`` is not an integer of at least two.

    Notes
    -----
    The integral runs over the depth of the liquid front, in which the
    release has no singularity at time zero. The weights of the rule add
    up to the released fraction, so the dissolved fraction never exceeds
    it.

    Every crystal is taken to dissolve as a loose one from its release
    on, in a liquid that stays far from saturation.
    """

    def __init__(self, crystals: CrystalDissolution,
                 release: _PenetrationRelease,
                 quadrature_nodes: int = QUADRATURE_NODES) -> None:
        """Store the crystals and the release; see the class docstring."""
        if not isinstance(crystals, CrystalDissolution):
            raise PharmaPyTypeError(
                "'crystals' must be a CrystalDissolution; got "
                f'{type(crystals).__name__}.')
        if not isinstance(release, _PenetrationRelease):
            raise PharmaPyTypeError(
                "'release' must be a WettingFront or a FirstOrderRelease; "
                f'got {type(release).__name__}.')
        if (not isinstance(quadrature_nodes, (int, np.integer))
                or quadrature_nodes < 2):
            raise PharmaPyValueError(
                "'quadrature_nodes' must be an integer of at least 2; got "
                f'{quadrature_nodes!r}.')

        self.crystals = crystals
        self.release = release
        self.quadrature_nodes = int(quadrature_nodes)  # [-]

    def dissolved_fraction(self, time: Union[float, np.ndarray]
                           ) -> Union[float, np.ndarray]:
        """Evaluate the dissolved fraction of the drug of the tablet.

        Parameters
        ----------
        time : float or numpy.ndarray
            Time since the tablet met the liquid [s], not negative, any
            shape.

        Returns
        -------
        float or numpy.ndarray
            Fraction of the drug of the tablet that has dissolved [-],
            from zero to one, with the shape of ``time``.

        Raises
        ------
        PharmaPyValueError
            If a time is not finite or is negative.
        """
        elapsed = _require_values('time', time)  # [s]
        nodes, weights = np.polynomial.legendre.leggauss(
            self.quadrature_nodes)  # [-], on -1 to 1
        coefficient = self.release.penetration_coefficient  # [m**2/s]
        limit = self.release.release_depth  # [m]

        dissolved = np.empty(elapsed.shape)  # [-]
        for index, instant in np.ndenumerate(elapsed):
            reach = min(math.sqrt(coefficient * instant), limit)  # [m]
            depth = reach / 2 * (nodes + 1)  # [m]
            # Time in the liquid of the crystals released at each depth.
            # The nodes lie inside the range, so it is positive.
            age = instant - depth ** 2 / coefficient  # [s]
            dissolved[index] = reach / 2 * np.sum(
                weights * self.release.release_per_depth(depth)
                * self.crystals.dissolved_fraction(age))

        return dissolved[()]

    def time_to_dissolve(self, fraction: Union[float, np.ndarray]
                         ) -> Union[float, np.ndarray]:
        """Evaluate the time at which a fraction of the drug has dissolved.

        Parameters
        ----------
        fraction : float or numpy.ndarray
            Dissolved fraction of the drug of the tablet [-], above zero
            and below one, any shape; 0.5 gives the time of half
            dissolution.

        Returns
        -------
        float or numpy.ndarray
            Time since the tablet met the liquid [s], with the shape of
            ``fraction``, to a relative tolerance of ``TIME_RTOL``.

        Raises
        ------
        PharmaPyValueError
            If a fraction is not finite or is outside zero to one, or if
            it is within round-off of one, which the dissolved fraction
            does not resolve.
        """
        target = _require_values('fraction', fraction, positive=True)  # [-]
        if np.any(target >= 1):
            raise PharmaPyValueError(
                "'fraction' must be below 1; got "
                f'{fraction!r}. A tablet with a WettingFront is dissolved '
                "at its 'wetting_time' plus the 'dissolution_time' of its "
                'crystals.')

        # Time at which the release is over, to round-off for a
        # FirstOrderRelease, and the crystals released last have vanished.
        end = (self.release.release_depth ** 2
               / self.release.penetration_coefficient
               + self.crystals.dissolution_time)  # [s]
        if np.any(target > self.dissolved_fraction(end)):
            raise PharmaPyValueError(
                f"'fraction' is within round-off of 1 in {fraction!r}, "
                'which the dissolved fraction of the tablet does not '
                'resolve; ask for a smaller fraction.')

        times = np.empty(target.shape)  # [s]
        for index, level in np.ndenumerate(target):
            # The absolute tolerance is the smallest positive number, so
            # that the relative one decides.
            times[index] = brentq(
                lambda instant, level=level:
                self.dissolved_fraction(instant) - level,
                0.0, end, xtol=sys.float_info.min, rtol=TIME_RTOL)

        return times[()]


class SinkDissolution:
    """Dissolution of tablets in a liquid that stays far from saturation.

    Gathers what turns a tablet into a ``DissolvingTablet``: the crystals
    of the drug, the liquid, and the laws of the capillary radius and of
    the release. For a flat-faced cylindrical tablet::

        radius = capillary_radius(porosity)
        coefficient = penetration_coefficient(
            radius, surface_tension, contact_angle, viscosity)
        volume = pi * diameter ** 2 / 4 * height

    With a ``release`` of 'wetting_front' the tablet releases its drug as
    ``WettingFront(coefficient, diameter, height)``, the model of Ferdoush
    and Gonzalez (2024, Int. J. Pharm. 664:124635). With 'first_order' it
    does as ``FirstOrderRelease(coefficient, porosity * volume)``, the
    model of Yang et al. (2026, Int. J. Pharm. 701:127084) for tablets
    made by direct compression.

    Parameters
    ----------
    crystals : CrystalDissolution
        Crystals of the drug and their dissolution as loose crystals.
    capillary_radius : callable
        Law of the effective capillary radius of the pores of a tablet
        [m] as a function of its porosity [-]:
        ``exponential_capillary_radius`` or
        ``kozeny_carman_capillary_radius`` with their parameters bound by
        ``functools.partial``, or another function of the porosity.
    surface_tension : float
        Surface tension of the liquid [N/m].
    contact_angle : float
        Contact angle between the liquid and the tablet [rad], from zero
        to below ``pi / 2``.
    viscosity : float
        Dynamic viscosity of the liquid [Pa s].
    solubility : float
        Mass of the drug that saturates a volume of the liquid [kg/m**3].
    medium_volume : float
        Volume of the liquid in which one tablet dissolves [m**3].
    release : {'wetting_front', 'first_order'}, optional
        Law of the release of the drug from the tablet. Default
        'wetting_front'.

    Raises
    ------
    PharmaPyTypeError
        If ``crystals`` is not a ``CrystalDissolution`` or
        ``capillary_radius`` is not callable.
    PharmaPyValueError
        If a property of the liquid is not finite or is not positive, if
        the contact angle is outside zero to below ``pi / 2``, or if
        ``release`` is not one of ``RELEASE_LAWS``.

    Notes
    -----
    The solubility and the volume of the liquid do not change the
    dissolved fraction: they say through ``saturation_ratio`` whether the
    liquid stays far from saturation, which the model assumes.

    The parameters of a capillary radius law are fitted to dissolution
    profiles with one release law and one contact angle, and hold with
    those.
    """

    def __init__(self, crystals: CrystalDissolution,
                 capillary_radius: Callable[[float], float],
                 surface_tension: float, contact_angle: float,
                 viscosity: float, solubility: float, medium_volume: float,
                 release: str = 'wetting_front') -> None:
        """Store the crystals, the liquid and the laws; see the class."""
        if not isinstance(crystals, CrystalDissolution):
            raise PharmaPyTypeError(
                "'crystals' must be a CrystalDissolution; got "
                f'{type(crystals).__name__}.')
        if not callable(capillary_radius):
            raise PharmaPyTypeError(
                "'capillary_radius' must be a function of the porosity, "
                'such as functools.partial(exponential_capillary_radius, '
                '...); got '
                f'{type(capillary_radius).__name__}.')
        if release not in RELEASE_LAWS:
            raise PharmaPyValueError(
                f"'release' must be one of {RELEASE_LAWS}; got "
                f'{release!r}.')

        self.crystals = crystals
        self.capillary_radius = capillary_radius
        self.surface_tension = surface_tension  # [N/m]
        self.contact_angle = contact_angle  # [rad]
        self.viscosity = viscosity  # [Pa s]
        # The penetration coefficient of a pore of one metre checks the
        # three properties above.
        penetration_coefficient(1.0, surface_tension, contact_angle,
                                viscosity)
        self.solubility = _require_finite('solubility',
                                          solubility)  # [kg/m**3]
        self.medium_volume = _require_finite('medium_volume',
                                             medium_volume)  # [m**3]
        self.release = release

    def tablet(self, diameter: float, height: float, porosity: float
               ) -> DissolvingTablet:
        """Build the dissolution of a flat-faced cylindrical tablet.

        Parameters
        ----------
        diameter : float
            Diameter of the dry tablet [m].
        height : float
            Height of the dry tablet [m].
        porosity : float
            Porosity of the tablet [-], above zero and below one.

        Returns
        -------
        DissolvingTablet
            The tablet with the crystals and the release of this model.

        Raises
        ------
        PharmaPyValueError
            If a parameter is not finite or is outside its range, or if
            the capillary radius law refuses the porosity or returns a
            radius that is not finite or is not positive.
        """
        span = _require_finite('diameter', diameter)  # [m]
        rise = _require_finite('height', height)  # [m]
        void = _require_finite('porosity', porosity)  # [-]
        if void >= 1:
            raise PharmaPyValueError(
                "'porosity' is a volume fraction and must be below 1; got "
                f'{porosity!r}.')

        coefficient = penetration_coefficient(
            self.capillary_radius(void), self.surface_tension,
            self.contact_angle, self.viscosity)  # [m**2/s]
        if self.release == 'wetting_front':
            release = WettingFront(coefficient, span, rise)
        else:
            pore_volume = void * math.pi * span ** 2 / 4 * rise  # [m**3]
            release = FirstOrderRelease(coefficient, pore_volume)

        return DissolvingTablet(self.crystals, release)

    def saturation_ratio(self, dose: Union[float, np.ndarray]
                         ) -> Union[float, np.ndarray]:
        """Evaluate the dose of a tablet over what saturates the liquid.

        Parameters
        ----------
        dose : float or numpy.ndarray
            Mass of the drug of a tablet [kg], not negative, any shape.

        Returns
        -------
        float or numpy.ndarray
            ``dose / (solubility * medium_volume)`` [-], with the shape of
            ``dose``.

        Raises
        ------
        PharmaPyValueError
            If a dose is not finite or is negative.

        Notes
        -----
        The ratio is the concentration of the drug over its solubility
        once the tablet has dissolved, the largest value of the test. The
        rate of Yang et al. (2026, Int. J. Pharm. 701:127084, Eq. 6)
        carries the factor ``1 - concentration / solubility``, which this
        model takes as one: the model overstates the rate of the crystals
        by at most this ratio. A ratio of one or more is a dose that the
        liquid cannot dissolve.
        """
        mass = _require_values('dose', dose)  # [kg]

        return mass / (self.solubility * self.medium_volume)

    def tablet_profile(self, press: TabletPress, api: str,
                       test_time: Sequence[float]) -> Dict[str, np.ndarray]:
        """Evaluate the dissolution of the tablets of a press.

        The tablets that the press makes at each time of its last solve
        are taken as flat-faced cylinders of the diameter of the die, with
        the porosity that the press reports after ejection::

            porosity = 1 - tablet_density
            volume = tablet_mass / (true_density * tablet_density)
            height = volume / punch_area

        where ``true_density`` is the density of the solid of the tablets
        [kg/m**3] at their composition.

        Parameters
        ----------
        press : PharmaPy.TabletPresses.TabletPress
            Solved press. Its ``result`` holds the mass of a tablet [kg],
            the mass fractions of the tablets [-] and their relative
            density after ejection [-] at the times of its last solve [s].
        api : str
            Name of the species of the press that is the drug.
        test_time : sequence of float
            Times since a tablet met the liquid at which its dissolved
            fraction is reported [s], not negative, shape
            (num_test_times,).

        Returns
        -------
        dict of str to numpy.ndarray
            Five arrays of shape (num_times,): ``time`` [s], the times of
            the press; ``dose``, the mass of the drug of a tablet [kg];
            ``saturation_ratio`` [-], see ``saturation_ratio``;
            ``porosity`` [-] and ``height`` [m] of the tablets. And
            ``dissolved_fraction`` [-] with shape
            (num_times, num_test_times): the dissolved fraction of the
            drug of the tablets made at each time of the press, along its
            first axis, at each of ``test_time``, along its second.

        Raises
        ------
        PharmaPyTypeError
            If ``press`` is not a ``TabletPress``.
        PharmaPySpecificationError
            If the press has not been solved.
        PharmaPyValueError
            If ``api`` is not a species of the press, if ``test_time`` is
            not one-dimensional or holds a time that is not finite or is
            negative, or if the capillary radius law refuses the porosity
            of the tablets.

        Notes
        -----
        The tablet is taken to recover along its axis only, so that it
        keeps the diameter of the die, and a tablet from punches with
        cups is replaced by the flat-faced cylinder of its volume.

        The drug of every tablet is taken to be the crystals of this
        model, whatever the composition of the tablet.
        """
        column = _api_column(press, api, 'the dissolution')
        instants = _require_values('test_time', test_time)  # [s]
        if instants.ndim != 1:
            raise PharmaPyValueError(
                "'test_time' must be one-dimensional; got an array of "
                f'shape {instants.shape}.')

        result = press.result
        tablet_mass = np.array(result.tablet_mass, dtype=float)  # [kg]
        mass_frac = np.array(result.mass_frac, dtype=float)  # [-]
        relative_density = np.array(result.tablet_density,
                                    dtype=float)  # [-]
        true_density = press.Outlet.getDensity(
            mass_frac=mass_frac)  # [kg/m**3]
        volume = tablet_mass / (true_density * relative_density)  # [m**3]
        height = volume / press.tooling.punch_area  # [m]
        porosity = 1 - relative_density  # [-]
        dose = mass_frac[:, column] * tablet_mass  # [kg]

        dissolved = np.empty((height.size, instants.size))  # [-]
        for row, (rise, void) in enumerate(zip(height, porosity)):
            dissolved[row] = self.tablet(
                press.tooling.die_diameter, rise,
                void).dissolved_fraction(instants)

        return {
            'time': np.array(result.time, dtype=float), 'dose': dose,
            'saturation_ratio': self.saturation_ratio(dose),
            'porosity': porosity, 'height': height,
            'dissolved_fraction': dissolved}
