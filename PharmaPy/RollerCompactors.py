"""Roller compactors for dry granulation.

Two counter-rotating rolls draw a powder into the gap between them and
press it into a ribbon. The solid fraction of the ribbon follows from the
hydraulic pressure on the rolls and the roll gap through the rolling theory
of Johanson (1965).
"""

from typing import Union

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.Feeders import _require_finite

# [Pa], pressure that makes the peak pressure dimensionless in the
# compaction power law: Eq. 9 of Huang et al. (2024) divides it by 1 MPa.
REFERENCE_PRESSURE = 1.0e6
# [-], number of angles between the gap and the entry angle at which the
# nip-angle equation is sampled to bracket its smallest root. Design choice:
# half a degree or less between samples for any entry angle, which is far
# narrower than the slip region of a powder; a sign change that falls
# between two samples is not found and the gap is refused.
NIP_ANGLE_SAMPLES = 181


def _require_nonnegative(name: str, values: Union[float, np.ndarray]
                         ) -> np.ndarray:
    """Return an operating variable after checking that it is not negative.

    Parameters
    ----------
    name : str
        Name of the variable used in the error message.
    values : float or numpy.ndarray
        Values of the variable, in its own unit, any shape.

    Returns
    -------
    numpy.ndarray
        The values as a float array with the shape of ``values``, which is
        zero-dimensional for a scalar, in the unit of the variable.

    Raises
    ------
    PharmaPyValueError
        If a value is not a finite real number or is negative.
    """
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        array = np.array(np.nan)

    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise PharmaPyValueError(
            f"'{name}' must be finite and not negative; got {values!r}.")

    return array


class JohansonCompaction:
    """Solid fraction and throughput of a ribbon between two rolls.

    The powder slips on the rolls down to the nip angle and moves with them
    from there to the gap. With ``s = roll_gap / roll_diameter``, the nip
    angle ``alpha`` is where the stress gradients of the two regions agree::

        4 * (pi / 2 - alpha - nu) * tan(delta)
            / (cot(A - mu) - cot(A + mu))
        = K * (2 * cos(alpha) - 1 - s) * tan(alpha) / cos(alpha)

        A = (alpha + nu + pi / 2) / 2
        nu = (pi - asin(sin(phi) / sin(delta)) - phi) / 2
        mu = pi / 4 - delta / 2

    with ``delta`` the effective angle of internal friction, ``phi`` the
    wall friction angle and ``K`` the compressibility. The roll force, which
    is the hydraulic pressure times ``roll_force_coefficient``, fixes the
    peak pressure on the powder at the gap::

        P_max = 2 * roll_force / (roll_width * roll_diameter * F)
        F = integral from 0 to alpha of
            (s / ((1 + s - cos(theta)) * cos(theta))) ** K * cos(theta)

    and a power law gives the solid fraction at the gap, which falls by the
    relaxation factor ``beta`` when the ribbon leaves the rolls::

        gamma_gap = gamma_0 * (P_max / 1 MPa) ** (1 / K)
        gamma_ribbon = gamma_gap / beta

    The rolls carry the powder through the gap at their surface speed::

        mass_flow = pi * roll_diameter * roll_width
            * (roll_gap + gap_compensation) * roll_speed
            * true_density * gamma_gap

    These are Eqs. 1 to 11 of Huang et al. (2024, Comput. Chem. Eng.
    183:108586), who add the relaxation, the throughput and the gap
    compensation to the theory of Johanson (1965, J. Appl. Mech.
    32:842-848); Appendix C of Shahab et al. (2026, Comput. Chem. Eng.
    209:109593) uses them without the gap compensation.

    Parameters
    ----------
    roll_diameter : float
        Diameter of the rolls [m].
    roll_width : float
        Width of the rolls [m].
    roll_force_coefficient : float
        Roll force per unit of hydraulic pressure [N/Pa].
    effective_friction_angle : float
        Effective angle of internal friction of the powder [rad], below
        pi / 2.
    wall_friction_angle : float
        Friction angle between the powder and the roll surface [rad], at
        most ``effective_friction_angle``.
    compressibility : float
        Exponent ``K`` of the stress-density power law [-].
    preconsolidation_solid_fraction : float
        Solid fraction at the gap at a peak pressure of 1 MPa [-], at
        most 1.
    relaxation_factor : float
        Solid fraction at the gap over that of the relaxed ribbon [-], at
        least 1.
    gap_compensation : float, optional
        Thickness added to the roll gap in the throughput [m], for the
        powder held in the surface voids of knurled rolls. Default zero,
        which is a smooth roll.

    Raises
    ------
    PharmaPyValueError
        If a parameter is not finite or is outside the range stated above.

    Notes
    -----
    The steady theory assumes that the stress and the density between the
    rolls follow the roll pressure and the roll gap without delay. The
    compressibility, the pre-consolidation solid fraction, the relaxation
    factor and the gap compensation are regressed from ribbons of one powder
    in one compactor, and hold over the roll pressures, gaps and speeds of
    that calibration.

    Eq. 8 of Huang et al. and Eq. C.6 of Shahab et al. print the force
    factor with ``1 - s - cos(theta)``. The sign used here is that of the
    distance between the rolls, ``roll_gap + roll_diameter * (1 -
    cos(theta))``, as in Eq. 5 of Hsu, Reklaitis and Venkatasubramanian
    (2010, J. Pharm. Innov. 5:14-23) and Eq. 2 of Huang et al.
    """

    def __init__(self, roll_diameter: float, roll_width: float,
                 roll_force_coefficient: float,
                 effective_friction_angle: float,
                 wall_friction_angle: float, compressibility: float,
                 preconsolidation_solid_fraction: float,
                 relaxation_factor: float,
                 gap_compensation: float = 0.0) -> None:
        """Store the parameters; see the class docstring."""
        self.roll_diameter = _require_finite('roll_diameter',
                                             roll_diameter)  # [m]
        self.roll_width = _require_finite('roll_width', roll_width)  # [m]
        self.roll_force_coefficient = _require_finite(
            'roll_force_coefficient', roll_force_coefficient)  # [N/Pa]
        self.effective_friction_angle = _require_finite(
            'effective_friction_angle', effective_friction_angle)  # [rad]
        self.wall_friction_angle = _require_finite(
            'wall_friction_angle', wall_friction_angle)  # [rad]
        self.compressibility = _require_finite('compressibility',
                                               compressibility)  # [-]
        self.preconsolidation_solid_fraction = _require_finite(
            'preconsolidation_solid_fraction',
            preconsolidation_solid_fraction)  # [-]
        self.relaxation_factor = _require_finite(
            'relaxation_factor', relaxation_factor, lower=1.0,
            strict=False)  # [-]
        self.gap_compensation = _require_finite(
            'gap_compensation', gap_compensation, strict=False)  # [m]

        if self.effective_friction_angle >= np.pi / 2:
            raise PharmaPyValueError(
                "'effective_friction_angle' must be below pi / 2 rad; got "
                f'{self.effective_friction_angle:g} rad. Friction angles '
                'are in radians.')

        if self.wall_friction_angle > self.effective_friction_angle:
            raise PharmaPyValueError(
                f"'wall_friction_angle' ({self.wall_friction_angle:g} rad) "
                "exceeds 'effective_friction_angle' "
                f'({self.effective_friction_angle:g} rad): the powder would '
                'shear inside before it slips on the roll.')

        if self.preconsolidation_solid_fraction > 1:
            raise PharmaPyValueError(
                "'preconsolidation_solid_fraction' is a solid fraction and "
                'must be at most 1; got '
                f'{self.preconsolidation_solid_fraction:g}.')

    @property
    def entry_angle(self) -> float:
        """Angular position at which the slip region starts [rad].

        Returns
        -------
        float
            ``pi / 2 - nu`` [rad], measured from the gap, with ``nu`` as in
            the class docstring. The nip angle lies below it.
        """
        delta = self.effective_friction_angle  # [rad]
        phi = self.wall_friction_angle  # [rad]
        nu = 0.5 * (np.pi - np.arcsin(np.sin(phi) / np.sin(delta))
                    - phi)  # [rad]

        return np.pi / 2 - nu

    def _gradient_difference(self, angle: Union[float, np.ndarray],
                             gap_ratio: float) -> Union[float, np.ndarray]:
        """Evaluate the slip minus the nip side of the nip-angle equation.

        Parameters
        ----------
        angle : float or numpy.ndarray
            Angular position measured from the gap [rad], between zero and
            the entry angle, any shape.
        gap_ratio : float
            Roll gap over roll diameter [-].

        Returns
        -------
        float or numpy.ndarray
            Difference of the two sides of the equation in the class
            docstring [-], with the shape of ``angle``: positive below the
            nip angle, where the stress gradient without slip is the
            smaller of the two.
        """
        delta = self.effective_friction_angle  # [rad]
        nu = np.pi / 2 - self.entry_angle  # [rad]
        mu = np.pi / 4 - delta / 2  # [rad]
        half_sum = 0.5 * (angle + nu + np.pi / 2)  # [rad], A

        slip = (4 * (np.pi / 2 - angle - nu) * np.tan(delta)
                / (1 / np.tan(half_sum - mu)
                   - 1 / np.tan(half_sum + mu)))  # [-]
        nip = (self.compressibility
               * (2 * np.cos(angle) - 1 - gap_ratio)
               * np.tan(angle) / np.cos(angle))  # [-]

        return slip - nip

    def nip_angle(self, roll_gap: float) -> float:
        """Find the angle below which the powder moves with the rolls.

        Parameters
        ----------
        roll_gap : float
            Smallest distance between the two rolls [m], a scalar.

        Returns
        -------
        float
            Nip angle [rad], measured from the gap: the smallest root of
            the nip-angle equation between zero and the entry angle.

        Raises
        ------
        PharmaPyValueError
            If ``roll_gap`` is not finite and positive, or the equation has
            no root below the entry angle for these friction angles and
            this gap.

        Notes
        -----
        The powder sticks to the rolls from the gap up to the first angle
        at which the two stress gradients agree. With an entry angle beyond
        about 60 degrees the equation can have a second root, above which
        the stress would fall towards the gap without slip; that root is
        not the nip angle.
        """
        gap = _require_finite('roll_gap', roll_gap)  # [m]
        gap_ratio = gap / self.roll_diameter  # [-]
        entry = self.entry_angle  # [rad]

        # The difference is positive at the gap, where the nip side is zero,
        # so the first negative sample brackets the smallest root.
        angles = np.linspace(0.0, entry, NIP_ANGLE_SAMPLES)  # [rad]
        negative = np.nonzero(
            self._gradient_difference(angles, gap_ratio) < 0)[0]
        if negative.size == 0:
            raise PharmaPyValueError(
                'The nip-angle equation has no root below the entry angle '
                f'({entry:g} rad) at a roll gap of {gap:g} m and a roll '
                f'diameter of {self.roll_diameter:g} m: the rolling theory '
                'does not describe these friction angles and this gap.')

        first = negative[0]

        return float(brentq(self._gradient_difference, angles[first - 1],
                            angles[first], args=(gap_ratio,)))

    def force_factor(self, roll_gap: float) -> float:
        """Integrate the stress profile of the nip region.

        Parameters
        ----------
        roll_gap : float
            Smallest distance between the two rolls [m], a scalar.

        Returns
        -------
        float
            Force factor ``F`` of the class docstring [-]: the roll force
            over ``P_max * roll_width * roll_diameter / 2``.

        Raises
        ------
        PharmaPyValueError
            As for ``nip_angle``.
        """
        nip = self.nip_angle(roll_gap)  # [rad]
        gap_ratio = float(roll_gap) / self.roll_diameter  # [-]
        exponent = self.compressibility  # [-]

        def stress_arm(angle: float) -> float:
            """Stress over its peak times the lever of the roll force.

            Parameters
            ----------
            angle : float
                Angular position measured from the gap [rad].

            Returns
            -------
            float
                Integrand of the force factor [-].
            """
            cosine = np.cos(angle)  # [-]

            return ((gap_ratio / ((1 + gap_ratio - cosine) * cosine))
                    ** exponent * cosine)

        return float(quad(stress_arm, 0.0, nip)[0])

    def peak_pressure(self, roll_pressure: Union[float, np.ndarray],
                      roll_gap: float) -> Union[float, np.ndarray]:
        """Evaluate the pressure on the powder at the gap.

        Parameters
        ----------
        roll_pressure : float or numpy.ndarray
            Hydraulic pressure on the rolls [Pa], any shape.
        roll_gap : float
            Smallest distance between the two rolls [m], a scalar.

        Returns
        -------
        float or numpy.ndarray
            Peak pressure [Pa], with the shape of ``roll_pressure``.

        Raises
        ------
        PharmaPyValueError
            If ``roll_pressure`` is not finite or is negative, or as for
            ``nip_angle``.
        """
        pressure = _require_nonnegative('roll_pressure',
                                        roll_pressure)  # [Pa]
        roll_force = pressure * self.roll_force_coefficient  # [N]

        return (2 * roll_force / (self.roll_width * self.roll_diameter
                                  * self.force_factor(roll_gap)))

    def gap_solid_fraction(self, roll_pressure: Union[float, np.ndarray],
                           roll_gap: float) -> Union[float, np.ndarray]:
        """Evaluate the solid fraction of the powder at the gap.

        Parameters
        ----------
        roll_pressure : float or numpy.ndarray
            Hydraulic pressure on the rolls [Pa], any shape.
        roll_gap : float
            Smallest distance between the two rolls [m], a scalar.

        Returns
        -------
        float or numpy.ndarray
            Solid fraction at the gap [-], with the shape of
            ``roll_pressure``.

        Raises
        ------
        PharmaPyValueError
            If the power law gives a solid fraction above 1, which is a
            peak pressure beyond the range of the compaction parameters, or
            as for ``peak_pressure``.
        """
        peak = self.peak_pressure(roll_pressure, roll_gap)  # [Pa]
        solid_fraction = (self.preconsolidation_solid_fraction
                          * (peak / REFERENCE_PRESSURE)
                          ** (1 / self.compressibility))  # [-]

        if np.any(solid_fraction > 1):
            raise PharmaPyValueError(
                'The compaction power law gives a solid fraction of '
                f'{np.max(solid_fraction):.4g} at the gap, above 1, at a '
                f'roll pressure of {np.max(roll_pressure):g} Pa and a roll '
                f'gap of {float(roll_gap):g} m: the peak pressure of '
                f'{np.max(peak):.4g} Pa is beyond the range of the '
                'compaction parameters.')

        return solid_fraction

    def ribbon_solid_fraction(self, roll_pressure: Union[float, np.ndarray],
                              roll_gap: float) -> Union[float, np.ndarray]:
        """Evaluate the solid fraction of the relaxed ribbon.

        Parameters
        ----------
        roll_pressure : float or numpy.ndarray
            Hydraulic pressure on the rolls [Pa], any shape.
        roll_gap : float
            Smallest distance between the two rolls [m], a scalar.

        Returns
        -------
        float or numpy.ndarray
            Envelope density of the ribbon over the true density of the
            powder [-], with the shape of ``roll_pressure``.

        Raises
        ------
        PharmaPyValueError
            As for ``gap_solid_fraction``.
        """
        return (self.gap_solid_fraction(roll_pressure, roll_gap)
                / self.relaxation_factor)

    def mass_throughput(self, roll_pressure: Union[float, np.ndarray],
                        roll_gap: float,
                        roll_speed: Union[float, np.ndarray],
                        true_density: float) -> Union[float, np.ndarray]:
        """Evaluate the mass flow of powder through the gap.

        Parameters
        ----------
        roll_pressure : float or numpy.ndarray
            Hydraulic pressure on the rolls [Pa].
        roll_gap : float
            Smallest distance between the two rolls [m], a scalar.
        roll_speed : float or numpy.ndarray
            Rotation speed of the rolls [rev/s], of a shape that broadcasts
            with ``roll_pressure``.
        true_density : float
            True (pore-free) density of the powder [kg/m**3].

        Returns
        -------
        float or numpy.ndarray
            Mass flow of ribbon [kg/s], with the broadcast shape of
            ``roll_pressure`` and ``roll_speed``.

        Raises
        ------
        PharmaPyValueError
            If ``roll_speed`` is not finite or is negative,
            ``true_density`` is not finite and positive, or as for
            ``gap_solid_fraction``.
        """
        speed = _require_nonnegative('roll_speed', roll_speed)  # [rev/s]
        density = _require_finite('true_density', true_density)  # [kg/m**3]
        solid_fraction = self.gap_solid_fraction(roll_pressure,
                                                 roll_gap)  # [-]

        # Volume of the strip that one revolution carries through the gap.
        strip_volume = (np.pi * self.roll_diameter * self.roll_width
                        * (float(roll_gap)
                           + self.gap_compensation))  # [m**3/rev]

        return strip_volume * speed * density * solid_fraction
