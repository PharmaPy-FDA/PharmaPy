"""Roller compactors for dry granulation.

Two counter-rotating rolls draw a powder into the gap between them and
press it into a ribbon. The solid fraction of the ribbon follows from the
hydraulic pressure on the rolls and the roll gap through the rolling theory
of Johanson (1965). A hopper above the rolls takes the difference between
the powder fed and the ribbon produced.
"""

from typing import Callable, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.integrate import BDF, DenseOutput, OdeSolution, quad
from scipy.optimize import brentq

from PharmaPy.Blenders import (_constant_species_flow, _present_fractions,
                               _species_flow_profile)
from PharmaPy.Errors import (PharmaPyNonImplementedError,
                             PharmaPySpecificationError, PharmaPyTypeError,
                             PharmaPyValueError)
from PharmaPy.Feeders import (SOLVER_ATOL, _attach_outlet_profile,
                              _require_finite, _resolve_solve_times)
from PharmaPy.Phases import SolidPhase
from PharmaPy.Results import DynamicResult
from PharmaPy.Streams import SolidStream

# [Pa], pressure that makes the peak pressure dimensionless in the
# compaction power law: Eq. 9 of Huang et al. (2024) divides it by 1 MPa.
REFERENCE_PRESSURE = 1.0e6
# [-], number of angles between the gap and the entry angle at which the
# nip-angle equation is sampled to bracket its smallest root. Design choice:
# half a degree or less between samples for any entry angle, which is far
# narrower than the slip region of a powder; a sign change that falls
# between two samples is not found and the gap is refused.
NIP_ANGLE_SAMPLES = 181
# [-], default relative tolerance of the compactor states. The solver
# integrates the hopper masses less the mass fed, so the tolerance applies
# to the ribbon drawn in a solve, which can be many times the hopper
# content. Design choice: a hundredth of the 1e-8 of the feeder, which keeps
# the hopper masses within 1e-7 of the closed forms of the tests, also where
# the hopper holds a twentieth of the ribbon drawn, for up to 65 % more
# model evaluations than at 1e-8 (measured 15 Dec 2026).
COMPACTOR_RTOL = 1e-10
# [-], number of solver tolerances by which the ribbon drawn in one step may
# differ from the integral of the ribbon flow over it before the step is
# repeated. Design choice between two measured groups (28 Dec 2026): steps
# that followed the feed stayed below 18, also behind a solved blender, and
# steps that passed over a cancelling change of 0.01 % of the feed or more
# were above 900. At COMPACTOR_RTOL the limit is 1e-8 of the ribbon drawn.
FEED_CHECK_FACTOR = 100.0
# [-], Gauss-Legendre nodes per interval between feed samples in that
# integral. Three are exact for polynomials of degree five, the highest
# order of the BDF interpolant.
FEED_CHECK_NODES = 3


def _require_values(name: str, values: Union[float, np.ndarray],
                    positive: bool = False) -> np.ndarray:
    """Return an operating variable after checking its range.

    Parameters
    ----------
    name : str
        Name of the variable used in the error message.
    values : float or numpy.ndarray
        Values of the variable, in its own unit, any shape.
    positive : bool, optional
        If True the values must exceed zero; otherwise (default) they may
        equal it.

    Returns
    -------
    numpy.ndarray
        The values as a float array with the shape of ``values``, which is
        zero-dimensional for a scalar, in the unit of the variable.

    Raises
    ------
    PharmaPyValueError
        If a value is not a finite real number or is below the bound.
    """
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        array = np.array(np.nan)

    in_range = array > 0 if positive else array >= 0
    if not np.all(np.isfinite(array)) or not np.all(in_range):
        bound = 'positive' if positive else 'not negative'
        raise PharmaPyValueError(
            f"'{name}' must be finite and {bound}; got {values!r}.")

    return array


class _FeedHistory:
    """Feed of each species in time and the mass it has delivered.

    The feed is linear between its samples and stays at the last one after
    it, so the mass fed is a sum of trapezoids plus the part of the current
    interval, without quadrature error.

    Parameters
    ----------
    sample_times : numpy.ndarray
        Sample times [s], strictly increasing, shape (num_samples,). One
        sample describes a constant feed.
    species_flow : numpy.ndarray
        Mass flow of each species at the samples [kg/s], shape
        (num_samples, num_species).
    start_time : float
        Time from which the fed mass is counted [s], at or after the first
        sample.

    Attributes
    ----------
    sample_times : numpy.ndarray
        The sample times [s].
    fed_species : numpy.ndarray
        Whether the feed holds each species at any sample, shape
        (num_species,).
    """

    def __init__(self, sample_times: np.ndarray, species_flow: np.ndarray,
                 start_time: float) -> None:
        intervals = np.diff(sample_times)[:, np.newaxis]  # [s]
        self.sample_times = sample_times  # [s]
        self.fed_species = np.any(species_flow > 0, axis=0)
        self._flow = species_flow  # [kg/s]
        self._slope = np.zeros_like(species_flow)  # [kg/s**2]
        self._slope[:-1] = np.diff(species_flow, axis=0) / intervals
        self._mass = np.zeros_like(species_flow)  # [kg], fed up to a sample
        self._mass[1:] = np.cumsum(
            0.5 * (species_flow[1:] + species_flow[:-1]) * intervals, axis=0)
        self._start_mass = 0.0  # [kg]
        self._start_mass = self(start_time)[1]

    def __call__(self, times: Union[float, np.ndarray]
                 ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate the feed and the mass fed since the start time.

        Parameters
        ----------
        times : float or numpy.ndarray
            Times [s], a scalar or shape (num_times,), none before the
            first sample.

        Returns
        -------
        feed : numpy.ndarray
            Feed of each species [kg/s], shape (num_species,) for a scalar
            time and (num_times, num_species) otherwise.
        fed_mass : numpy.ndarray
            Mass of each species fed since the start time [kg], with the
            shape of ``feed``.
        """
        index = np.maximum(
            np.searchsorted(self.sample_times, times, side='right') - 1, 0)
        since = (np.asarray(times, dtype=float)
                 - self.sample_times[index])[..., np.newaxis]  # [s]
        # A rounding below zero at the end of a feed that falls to zero is
        # removed.
        feed = np.maximum(
            self._flow[index] + self._slope[index] * since, 0.0)  # [kg/s]
        fed_mass = (self._mass[index] - self._start_mass
                    + (self._flow[index] + 0.5 * self._slope[index] * since)
                    * since)  # [kg]

        return feed, fed_mass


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

        # Last force factor and the values it was evaluated for.
        self._force_factor_memo = None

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

        Notes
        -----
        The last value is kept with the gap and the parameters it depends
        on, so that repeated evaluations at one gap, as in the integration
        of a unit, cost one root search and one quadrature.
        """
        gap = _require_finite('roll_gap', roll_gap)  # [m]
        key = (gap, self.roll_diameter, self.effective_friction_angle,
               self.wall_friction_angle, self.compressibility)
        if self._force_factor_memo is not None \
                and self._force_factor_memo[0] == key:
            return self._force_factor_memo[1]

        nip = self.nip_angle(gap)  # [rad]
        gap_ratio = gap / self.roll_diameter  # [-]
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

        factor = float(quad(stress_arm, 0.0, nip)[0])  # [-]
        self._force_factor_memo = (key, factor)

        return factor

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
        pressure = _require_values('roll_pressure', roll_pressure)  # [Pa]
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
                        true_density: Union[float, np.ndarray]
                        ) -> Union[float, np.ndarray]:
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
        true_density : float or numpy.ndarray
            True (pore-free) density of the powder [kg/m**3], of a shape
            that broadcasts with the other two.

        Returns
        -------
        float or numpy.ndarray
            Mass flow of ribbon [kg/s], with the broadcast shape of
            ``roll_pressure``, ``roll_speed`` and ``true_density``.

        Raises
        ------
        PharmaPyValueError
            If ``roll_speed`` is not finite or is negative,
            ``true_density`` is not finite and positive, or as for
            ``gap_solid_fraction``.
        """
        speed = _require_values('roll_speed', roll_speed)  # [rev/s]
        density = _require_values('true_density', true_density,
                                  positive=True)  # [kg/m**3]
        solid_fraction = self.gap_solid_fraction(roll_pressure,
                                                 roll_gap)  # [-]

        # Volume of the strip that one revolution carries through the gap.
        strip_volume = (np.pi * self.roll_diameter * self.roll_width
                        * (float(roll_gap)
                           + self.gap_compensation))  # [m**3/rev]

        return strip_volume * speed * density * solid_fraction


class RollerCompactor:
    """Roller compactor with a feed hopper, in gap-controlled operation.

    The powder falls into a well-mixed hopper above the rolls. The rolls
    draw it out at the mass throughput of the compaction law and deliver it
    as a ribbon. With ``m_i`` the mass of species ``i`` in the hopper [kg]::

        dm_i/dt = F_in,i - ribbon_flow * m_i / sum(m)
        ribbon_flow = compaction.mass_throughput(
            roll_pressure, roll_gap, roll_speed, true_density)

        tau_p * d(roll_pressure)/dt = roll_pressure_setpoint - roll_pressure
        tau_w * d(roll_speed)/dt = roll_speed_setpoint - roll_speed

    with ``F_in,i`` the feed of the species [kg/s] and ``true_density`` the
    solid density of the hopper powder [kg/m**3], from the solid densities
    of its species with additive volumes. The ribbon has the composition
    of the hopper, the solid fraction that the compaction law gives at the
    roll pressure and the gap, and that solid fraction times the true
    density as its envelope density.

    The two first-order lags are Eqs. 12 and 13 of Hsu, Reklaitis and
    Venkatasubramanian (2010, J. Pharm. Innov. 5:14-23), used in Appendix C
    of Shahab et al. (2026, Comput. Chem. Eng. 209:109593). Hsu et al. use
    time constants of 6 s and Shahab et al. of 3 s; neither is a measured
    value of a particular compactor.

    The feed is constant, or follows the profiles that the outlet of a
    solved unit carries, linear between their samples. The hopper content
    is the charge plus the powder fed less the ribbon drawn. The powder fed
    is known from the feed without integration error, so the solver
    integrates only the ribbon drawn. A solver step that passes over
    samples of the feed is checked against the ribbon flow at those
    samples, and repeated up to the first of them if it missed a change.

    Assumptions: the compactor holds its roll gap at ``roll_gap``, as the
    gap control of the machine does by moving the feed screw, which is not
    modelled, so the rolls set the throughput and the hopper takes the
    difference from the feed; the hopper is well mixed and has no capacity
    limit; the stress and the density between the rolls follow the roll
    pressure without delay; there is no energy balance, so the ribbon takes
    the temperature and pressure of the inlet; and the powder carries no
    size distribution.

    Parameters
    ----------
    compaction : JohansonCompaction
        Compaction law of the powder in this compactor.
    roll_gap : float
        Smallest distance between the two rolls [m]. It can be reassigned
        between solves.
    roll_pressure_setpoint : float
        Setpoint of the hydraulic pressure on the rolls [Pa], zero or
        positive. It can be reassigned between solves.
    roll_speed_setpoint : float
        Setpoint of the rotation speed of the rolls [rev/s], zero or
        positive. It can be reassigned between solves.
    pressure_time_constant : float
        Time constant ``tau_p`` of the roll pressure [s].
    speed_time_constant : float
        Time constant ``tau_w`` of the roll speed [s].

    Attributes
    ----------
    roll_pressure : float
        Hydraulic pressure on the rolls [Pa]. It starts at its setpoint.
    roll_speed : float
        Rotation speed of the rolls [rev/s]. It starts at its setpoint.
    hopper_mass : numpy.ndarray or None
        Mass of each species in the hopper [kg], shape (num_species,). None
        until ``Inlet`` or ``Phases`` is assigned; zero without a charge.
    elapsed_time : float
        Time the compactor has been solved for [s].

    Raises
    ------
    PharmaPyTypeError
        If ``compaction`` is not a ``JohansonCompaction``.
    PharmaPyValueError
        If the gap or a time constant is not finite and positive, or a
        setpoint is not finite or is negative.
    """

    def __init__(self, compaction: JohansonCompaction, roll_gap: float,
                 roll_pressure_setpoint: float, roll_speed_setpoint: float,
                 pressure_time_constant: float,
                 speed_time_constant: float) -> None:
        if not isinstance(compaction, JohansonCompaction):
            raise PharmaPyTypeError(
                "'compaction' must be a JohansonCompaction; got "
                f'{type(compaction).__name__}.')

        self.compaction = compaction
        self.roll_gap = roll_gap
        self.roll_pressure_setpoint = roll_pressure_setpoint
        self.roll_speed_setpoint = roll_speed_setpoint
        self.pressure_time_constant = _require_finite(
            'pressure_time_constant', pressure_time_constant)  # [s]
        self.speed_time_constant = _require_finite(
            'speed_time_constant', speed_time_constant)  # [s]

        self.roll_pressure = self.roll_pressure_setpoint  # [Pa]
        self.roll_speed = self.roll_speed_setpoint  # [rev/s]
        self.hopper_mass = None  # [kg]
        self.elapsed_time = 0.0  # [s]
        self._Inlet = None
        self._Phases = None
        self._solved = False

    @property
    def roll_gap(self) -> float:
        """Smallest distance between the two rolls [m]."""
        return self._roll_gap

    @roll_gap.setter
    def roll_gap(self, gap: float) -> None:
        """Set the roll gap.

        Parameters
        ----------
        gap : float
            Smallest distance between the two rolls [m], positive.

        Raises
        ------
        PharmaPyValueError
            If the gap is not finite and positive.
        """
        self._roll_gap = _require_finite('roll_gap', gap)  # [m]

    @property
    def roll_pressure_setpoint(self) -> float:
        """Setpoint of the hydraulic pressure on the rolls [Pa]."""
        return self._roll_pressure_setpoint

    @roll_pressure_setpoint.setter
    def roll_pressure_setpoint(self, pressure: float) -> None:
        """Set the roll pressure that the compactor moves to.

        Parameters
        ----------
        pressure : float
            Hydraulic pressure on the rolls [Pa], zero or positive.

        Raises
        ------
        PharmaPyValueError
            If the pressure is not finite or is negative.
        """
        self._roll_pressure_setpoint = _require_finite(
            'roll_pressure_setpoint', pressure, strict=False)  # [Pa]

    @property
    def roll_speed_setpoint(self) -> float:
        """Setpoint of the rotation speed of the rolls [rev/s]."""
        return self._roll_speed_setpoint

    @roll_speed_setpoint.setter
    def roll_speed_setpoint(self, speed: float) -> None:
        """Set the roll speed that the compactor moves to.

        Parameters
        ----------
        speed : float
            Rotation speed of the rolls [rev/s], zero or positive.

        Raises
        ------
        PharmaPyValueError
            If the speed is not finite or is negative.
        """
        self._roll_speed_setpoint = _require_finite(
            'roll_speed_setpoint', speed, strict=False)  # [rev/s]

    def _check_powder(self, powder: SolidPhase, other: Optional[SolidPhase],
                      role: str) -> None:
        """Check a powder against what the compactor already holds.

        Parameters
        ----------
        powder : SolidPhase
            The inlet stream or the hopper charge being assigned.
        other : SolidPhase or None
            The hopper charge or the inlet stream assigned before, if any.
        role : str
            ``'inlet'`` or ``'hopper charge'``, for the error messages.

        Raises
        ------
        PharmaPyValueError
            If the species differ from those of the compactor.
        PharmaPyNonImplementedError
            If the powder carries a size distribution, or its temperature
            or pressure differs from that of ``other``.
        """
        species = list(powder.name_species)
        if self.hopper_mass is not None and species != self.name_species:
            raise PharmaPyValueError(
                f'The {role} must keep the species of the roller compactor, '
                f'{self.name_species}; got {species}.')
        if hasattr(powder, 'distrib'):
            raise PharmaPyNonImplementedError(
                'RollerCompactor does not transport a particle size '
                f'distribution: give a {role} without one.')
        if other is not None and (powder.temp != other.temp
                                  or powder.pres != other.pres):
            raise PharmaPyNonImplementedError(
                'RollerCompactor has no energy balance: the inlet and the '
                'hopper charge must share one temperature and pressure; got '
                f'{powder.temp:g} K, {powder.pres:g} Pa and '
                f'{other.temp:g} K, {other.pres:g} Pa.')

    @property
    def Inlet(self) -> Optional[SolidStream]:
        """Powder stream that feeds the hopper, or None."""
        return self._Inlet

    @Inlet.setter
    def Inlet(self, inlet: SolidStream) -> None:
        """Assign the powder stream that feeds the hopper.

        Parameters
        ----------
        inlet : SolidStream
            Powder stream with a mass flow [kg/s] of zero or more. The
            outlet of a solved feeder or blender is read from the profiles
            it carries instead of its final mass flow and composition.

        Raises
        ------
        PharmaPyTypeError
            If the inlet is not a ``SolidStream``.
        PharmaPyValueError
            If its mass flow or composition is invalid, its species differ
            from those of the compactor, or its profiles are malformed.
        PharmaPyNonImplementedError
            If the inlet carries a size distribution, or differs from the
            hopper charge in temperature or pressure.

        Notes
        -----
        The first assignment of ``Inlet`` or ``Phases`` fixes the species.
        A later inlet keeps the hopper content, so that the feed can change
        between solves.
        """
        if not isinstance(inlet, SolidStream):
            raise PharmaPyTypeError(
                "'Inlet' takes one SolidStream; got "
                f'{type(inlet).__name__}.')

        charge = None if self._Phases is None else self._Phases[0]
        self._check_powder(inlet, charge, 'inlet')
        num_species = len(inlet.name_species)
        if _species_flow_profile(inlet, num_species) is None:
            _constant_species_flow(inlet, num_species)
        else:
            _require_finite('mass_flow of an inlet', inlet.mass_flow,
                            strict=False)

        self._Inlet = inlet
        if self.hopper_mass is None:
            self.name_species = list(inlet.name_species)
            self.hopper_mass = np.zeros(len(self.name_species))  # [kg]
            self.nomenclature()

    @property
    def Phases(self) -> Optional[list]:
        """Powder charged to the hopper, as a one-entry list, or None."""
        return self._Phases

    @Phases.setter
    def Phases(self, phase: Union[SolidPhase, Sequence[SolidPhase]]) -> None:
        """Charge the hopper with powder before the first solve.

        Parameters
        ----------
        phase : SolidPhase or sequence of one SolidPhase
            Powder with its mass [kg], positive, and mass fractions [-].

        Raises
        ------
        PharmaPyTypeError
            If ``phase`` is not one ``SolidPhase``. A ``SolidStream`` is
            refused because its mass is a flow [kg/s].
        PharmaPyValueError
            If the powder mass is not finite and positive, or its species
            differ from those of the compactor.
        PharmaPyNonImplementedError
            If the charge carries a size distribution, or differs from the
            inlet in temperature or pressure.
        PharmaPySpecificationError
            If the compactor has already been solved: its hopper content is
            then a result, which a charge would overwrite.

        Notes
        -----
        Without a charge the hopper starts empty. ``hopper_mass`` becomes
        the mass of the charge times its mass fractions; the compactor does
        not change the phase object.
        """
        phases = list(phase) if isinstance(phase, (list, tuple)) else [phase]
        is_charge = len(phases) == 1 and isinstance(
            phases[0], SolidPhase) and not isinstance(phases[0], SolidStream)
        if not is_charge:
            received = ', '.join(type(item).__name__ for item in phases)
            raise PharmaPyTypeError(
                'RollerCompactor.Phases takes one SolidPhase, the powder '
                f'charged to the hopper; got {received or "an empty list"}.')
        if self._solved:
            raise PharmaPySpecificationError(
                'RollerCompactor has been solved: its hopper content '
                f'({self.hopper_mass.sum():g} kg) is a result, and a charge '
                'would overwrite it. Charge the hopper before the first '
                'solve.')

        charge = phases[0]
        mass = _require_finite('mass of the hopper charge',
                               charge.mass)  # [kg]
        self._check_powder(charge, self._Inlet, 'hopper charge')

        self._Phases = phases
        self.name_species = list(charge.name_species)
        self.hopper_mass = mass * _present_fractions(
            np.asarray(charge.mass_frac, dtype=float))  # [kg]
        self.nomenclature()

    def nomenclature(self) -> None:
        """Declare the states and the quantities derived from them.

        Notes
        -----
        The differential states are the mass of each species in the hopper
        [kg], the roll pressure [Pa] and the roll speed [rev/s]. The ribbon
        mass flow [kg/s], its mass fractions [-], its solid fraction [-]
        and its envelope density [kg/m**3] are functions of them.
        """
        species = self.name_species
        self.states_di = {
            'hopper_mass': {'type': 'diff', 'dim': len(species),
                            'index': species, 'units': 'kg'},
            'roll_pressure': {'type': 'diff', 'dim': 1, 'units': 'Pa'},
            'roll_speed': {'type': 'diff', 'dim': 1, 'units': 'rev/s'}}
        self.fstates_di = {
            'mass_flow': {'type': 'alg', 'dim': 1, 'units': 'kg/s'},
            'mass_frac': {'type': 'alg', 'dim': len(species),
                          'index': species, 'units': ''},
            'solid_fraction': {'type': 'alg', 'dim': 1, 'units': ''},
            'ribbon_density': {'type': 'alg', 'dim': 1,
                               'units': 'kg/m**3'}}

        self.name_states = list(self.states_di)
        self.dim_states = [entry['dim'] for entry in self.states_di.values()]

    def _feed_history(self) -> _FeedHistory:
        """Read the feed of the inlet from the elapsed time on.

        Returns
        -------
        _FeedHistory
            Feed of each species [kg/s] and mass fed since the elapsed
            time [kg], both as functions of time: the profiles of the
            inlet if it carries them, otherwise its constant mass flow
            times its mass fractions.

        Raises
        ------
        PharmaPySpecificationError
            If the profiles of the inlet start after the elapsed time.
        PharmaPyValueError
            If the flow, the composition or the profiles of the inlet are
            invalid. The inlet can be changed after it is assigned, so they
            are checked again here.

        Notes
        -----
        A species that the inlet stores at the zero sentinel of
        ``PharmaPy.Phases`` is absent and feeds nothing, so that it needs
        no solid density: see ``PharmaPy.Blenders._present_fractions``,
        which both readers of ``PharmaPy.Blenders`` apply.
        """
        start_time = self.elapsed_time  # [s]
        num_species = len(self.name_species)
        profile = _species_flow_profile(self._Inlet, num_species)
        if profile is None:
            feed = _constant_species_flow(self._Inlet,
                                          num_species)  # [kg/s]
            return _FeedHistory(np.array([start_time]), feed[np.newaxis],
                                start_time)

        sample_times, species_flow = profile  # [s], [kg/s]
        if sample_times[0] > start_time:
            raise PharmaPySpecificationError(
                f'The profiles of the inlet start at {sample_times[0]:g} s, '
                'after the elapsed time of the roller compactor '
                f'({start_time:g} s), so its feed until then is unknown. '
                'Solve the roller compactor on the time axis of the unit '
                'that feeds it.')

        return _FeedHistory(sample_times, species_flow, start_time)

    @staticmethod
    def _passed_fractions(feed: np.ndarray, unfed_frac: np.ndarray
                          ) -> np.ndarray:
        """Evaluate the composition that an empty hopper passes on.

        Parameters
        ----------
        feed : numpy.ndarray
            Feed of each species [kg/s], shape (num_species,) or
            (num_times, num_species).
        unfed_frac : numpy.ndarray
            Mass fractions to report where nothing is fed [-], shape
            (num_species,).

        Returns
        -------
        numpy.ndarray
            Mass fractions of the feed [-], with the shape of ``feed``;
            ``unfed_frac`` where the feed is zero, because a stream without
            flow has no composition.
        """
        total = feed.sum(axis=-1, keepdims=True)  # [kg/s]
        fed = total > 0

        return np.where(fed, feed / np.where(fed, total, 1.0), unfed_frac)

    def _ribbon(self, hopper: np.ndarray,
                pressure: Union[float, np.ndarray],
                speed: Union[float, np.ndarray], empty_frac: np.ndarray,
                empty_mass: float = 0.0
                ) -> Tuple[Union[float, np.ndarray], np.ndarray,
                           Union[float, np.ndarray]]:
        """Evaluate the ribbon that the rolls draw from the hopper.

        Parameters
        ----------
        hopper : numpy.ndarray
            Mass of each species in the hopper [kg], shape (num_species,)
            or (num_times, num_species).
        pressure : float or numpy.ndarray
            Hydraulic pressure on the rolls [Pa], a scalar or shape
            (num_times,).
        speed : float or numpy.ndarray
            Rotation speed of the rolls [rev/s], with the shape of
            ``pressure``.
        empty_frac : numpy.ndarray
            Mass fractions that the ribbon takes where the hopper is empty
            [-], with the shape of ``hopper`` or shape (num_species,):
            those of the feed, which then passes straight to the rolls.
        empty_mass : float, optional
            Hopper content at or below which the hopper counts as empty
            [kg].

        Returns
        -------
        mass_flow : float or numpy.ndarray
            Mass flow of ribbon [kg/s], with the shape of ``pressure``.
        mass_frac : numpy.ndarray
            Mass fractions of the ribbon [-], with the shape of ``hopper``.
        true_density : float or numpy.ndarray
            Solid density of the ribbon powder [kg/m**3], with the shape of
            ``pressure``.

        Raises
        ------
        PharmaPyValueError
            If the compaction law gives a solid fraction above 1 at the
            gap.
        """
        total = hopper.sum(axis=-1, keepdims=True)  # [kg]
        holds = total > empty_mass
        mass_frac = np.where(holds, hopper / np.where(holds, total, 1.0),
                             empty_frac)  # [-]
        true_density = self._Inlet.getDensity(
            mass_frac=mass_frac)  # [kg/m**3]
        mass_flow = self.compaction.mass_throughput(
            pressure, self.roll_gap, speed, true_density)  # [kg/s]

        return mass_flow, mass_frac, true_density

    def unit_model(self, time: float, states: np.ndarray, feed: np.ndarray,
                   empty_frac: np.ndarray, empty_mass: float = 0.0
                   ) -> np.ndarray:
        """Evaluate the hopper balances and the two lags.

        Parameters
        ----------
        time : float
            Time [s]. The model depends on it only through the feed.
        states : numpy.ndarray
            Mass of each species in the hopper [kg], then the roll pressure
            [Pa] and the roll speed [rev/s], shape (num_species + 2,).
        feed : numpy.ndarray
            Feed of each species to the hopper at this time [kg/s], shape
            (num_species,).
        empty_frac : numpy.ndarray
            Mass fractions of the ribbon while the hopper is empty [-],
            shape (num_species,).
        empty_mass : float, optional
            Hopper content at or below which the hopper counts as empty
            [kg].

        Returns
        -------
        numpy.ndarray
            Rate of change of the hopper masses [kg/s], of the roll
            pressure [Pa/s] and of the roll speed [rev/s**2], in the order
            of ``states``.

        Raises
        ------
        PharmaPyValueError
            If the compaction law gives a solid fraction above 1 at the
            gap.
        """
        hopper = states[:-2]  # [kg]
        pressure, speed = states[-2], states[-1]  # [Pa], [rev/s]
        # The solver may try values a rounding below zero on the way to a
        # setpoint of zero; neither variable goes below it.
        mass_flow, mass_frac, _ = self._ribbon(
            hopper, max(pressure, 0.0), max(speed, 0.0), empty_frac,
            empty_mass)

        rate = np.empty_like(states)
        rate[:-2] = feed - mass_flow * mass_frac  # [kg/s]
        rate[-2] = ((self.roll_pressure_setpoint - pressure)
                    / self.pressure_time_constant)  # [Pa/s]
        rate[-1] = ((self.roll_speed_setpoint - speed)
                    / self.speed_time_constant)  # [rev/s**2]

        return rate

    @staticmethod
    def _skips_feed(step: DenseOutput, skipped: np.ndarray,
                    ribbon_rate: Callable, rtol: float, atol: float
                    ) -> bool:
        """Tell whether a solver step missed what the feed did inside it.

        Parameters
        ----------
        step : DenseOutput
            Interpolant of the step, whose first ``num_species`` states are
            the hopper masses less the mass fed [kg].
        skipped : numpy.ndarray
            Samples of the feed strictly inside the step [s], increasing.
        ribbon_rate : callable
            Species flows of the ribbon [kg/s] at given times and states,
            see ``solve_unit``. Its last axis sets ``num_species``.
        rtol : float
            Relative tolerance of the solver [-].
        atol : float
            Absolute tolerance of the hopper masses [kg].

        Returns
        -------
        bool
            True if the ribbon drawn since the start of the step differs,
            at a skipped sample or at the end, from the integral of the
            ribbon flow by more than ``FEED_CHECK_FACTOR`` tolerances.

        Notes
        -----
        The solver evaluates the model at the end of a step only. An excess
        and a deficit of a species that cancel within the step leave its
        mass fed unchanged there, so its error estimate does not see them.
        """
        nodes = np.concatenate(
            [[step.t_min], skipped, [step.t_max]])  # [s]
        half_spans = 0.5 * np.diff(nodes)[:, np.newaxis]  # [s]
        points, weights = np.polynomial.legendre.leggauss(
            FEED_CHECK_NODES)  # [-], on (-1, 1)
        times = (nodes[:-1, np.newaxis]
                 + half_spans * (points + 1.0)).ravel()  # [s]
        rate = ribbon_rate(times, step(times).T).reshape(
            skipped.size + 1, FEED_CHECK_NODES, -1)  # [kg/s]
        drawn = np.cumsum(
            half_spans * np.einsum('j,ijk->ik', weights, rate),
            axis=0)  # [kg]
        unfed = step(nodes).T[:, :rate.shape[-1]]  # [kg]
        tolerance = atol + rtol * np.abs(unfed).max(axis=0)  # [kg]

        return bool(np.any(np.abs(unfed[1:] - unfed[0] + drawn)
                           > FEED_CHECK_FACTOR * tolerance))

    @staticmethod
    def _integrate(model: Callable, ribbon_rate: Callable,
                   sample_times: np.ndarray, initial: np.ndarray,
                   start_time: float, final_time: float, rtol: float,
                   atol: float, unit: str = 'roller compactor'
                   ) -> Tuple[np.ndarray, np.ndarray, OdeSolution]:
        """Integrate the balances without missing a change of the feed.

        Parameters
        ----------
        model : callable
            Rates of the states at a time [s] and a state vector.
        ribbon_rate : callable
            Species flows of the ribbon [kg/s] at given times and states,
            see ``solve_unit``.
        sample_times : numpy.ndarray
            Samples of the feed [s], increasing.
        initial : numpy.ndarray
            States at the start, shape (num_states,): the hopper masses
            [kg], then any other state of the unit, which for the roller
            compactor are the roll pressure [Pa] and roll speed [rev/s].
        start_time, final_time : float
            Limits of the solve [s].
        rtol : float
            Relative tolerance of the states [-].
        atol : float
            Absolute tolerance of the states, in the unit of each.
        unit : str, optional
            Name of the unit for the error message. ``TabletPress`` draws
            its hopper in the same way and shares this method.

        Returns
        -------
        times : numpy.ndarray
            Start and steps of the solver [s], shape (num_steps + 1,).
        states : numpy.ndarray
            States at those times, shape (num_steps + 1, num_states).
        interpolant : OdeSolution
            States as a function of time.

        Raises
        ------
        RuntimeError
            If the solver fails.

        Notes
        -----
        A step may pass over samples of the feed, of which a solved blender
        gives thousands. One that ``_skips_feed`` finds wrong is repeated
        with the solver restarted to end at the first sample inside it.
        """
        times, states, steps = [start_time], [initial], []
        solver = BDF(model, start_time, initial, final_time, rtol=rtol,
                     atol=atol)
        while solver.status == 'running':
            message = solver.step()
            if solver.status == 'failed':
                raise RuntimeError(
                    f'The {unit} integration failed: {message}')

            step = solver.dense_output()
            skipped = sample_times[(sample_times > step.t_min)
                                   & (sample_times < step.t_max)]
            if skipped.size and RollerCompactor._skips_feed(
                    step, skipped, ribbon_rate, rtol, atol):
                solver = BDF(model, times[-1], states[-1], skipped[0],
                             rtol=rtol, atol=atol)
                continue

            times.append(solver.t)
            states.append(solver.y)
            steps.append(step)
            if solver.status == 'finished' and solver.t < final_time:
                solver = BDF(model, solver.t, solver.y, final_time,
                             rtol=rtol, atol=atol)

        return np.array(times), np.array(states), OdeSolution(times, steps)

    @staticmethod
    def _emptying_time(interpolant: OdeSolution, checks: np.ndarray,
                       history: _FeedHistory, ribbon_rate: Callable,
                       empty_mass: float) -> Optional[float]:
        """Find when the hopper runs empty during a solve, if it does.

        Parameters
        ----------
        interpolant : OdeSolution
            States of the solve as a function of time, whose first
            ``num_species`` entries are the hopper masses less the mass fed
            since the start of the solve [kg].
        checks : numpy.ndarray
            Start, solver steps and reported times [s].
        history : _FeedHistory
            Feed of the solve.
        ribbon_rate : callable
            Species flows of the ribbon [kg/s] at given times and states,
            see ``solve_unit``.
        empty_mass : float
            Hopper content at or below which the hopper counts as empty
            [kg].

        Returns
        -------
        float or None
            First time [s] at which the hopper content is ``empty_mass``
            below zero, or None if it stays above that level.

        Notes
        -----
        The content is checked at ``checks``, at the samples of the feed
        inside the solve, and at the minimum between two of these where the
        feed overtakes the ribbon drawn. The feed is linear between them
        and the solver resolves the ribbon flow, so the net rate is taken
        to change sign at most once in between. The crossing is then
        located before the first time below the level.
        """
        def content(time: Union[float, np.ndarray]
                    ) -> Union[float, np.ndarray]:
            """Hopper content above the level that counts as run empty.

            Parameters
            ----------
            time : float or numpy.ndarray
                Times [s], a scalar or shape (num_times,).

            Returns
            -------
            float or numpy.ndarray
                Hopper content plus ``empty_mass`` [kg], with the shape of
                ``time``: negative once the hopper mass is below zero by
                more than the integration error.
            """
            unfed = interpolant(time)[:-2].sum(axis=0)  # [kg]

            return unfed + history(time)[1].sum(axis=-1) + empty_mass

        def net_rate(time: Union[float, np.ndarray]) -> np.ndarray:
            """Rate of change of the hopper content.

            Parameters
            ----------
            time : float or numpy.ndarray
                Times [s], a scalar or shape (num_times,).

            Returns
            -------
            numpy.ndarray
                Feed less ribbon [kg/s], shape (num_times,), with one entry
                for a scalar.
            """
            times = np.atleast_1d(time)  # [s]

            return (history(times)[0] - ribbon_rate(
                times, interpolant(times).T)).sum(axis=-1)

        samples = history.sample_times  # [s]
        inside = samples[(samples > interpolant.t_min)
                         & (samples < interpolant.t_max)]  # [s]
        checks = np.unique(np.concatenate([checks, inside]))  # [s]
        rates = net_rate(checks)  # [kg/s]
        turns = np.flatnonzero((rates[:-1] < 0) & (rates[1:] > 0))
        minima = [brentq(lambda time: net_rate(time)[0], checks[turn],
                         checks[turn + 1]) for turn in turns]  # [s]
        checks = np.unique(np.concatenate([checks, minima]))  # [s]
        below = np.flatnonzero(content(checks) < 0)
        if below.size == 0:
            return None

        first = below[0]

        return float(brentq(content, checks[first - 1], checks[first]))

    def solve_unit(self, runtime: Optional[float] = None,
                   time_grid: Optional[Sequence[float]] = None,
                   rtol: float = COMPACTOR_RTOL, atol: float = SOLVER_ATOL
                   ) -> Tuple[np.ndarray, np.ndarray]:
        """Integrate the compactor from its current state.

        Parameters
        ----------
        runtime : float, optional
            Duration of the solve [s], zero or positive. The solver chooses
            the reported times.
        time_grid : sequence of float, optional
            Times to report [s], strictly increasing, on the time axis of
            the compactor, which starts at zero and continues over
            consecutive solves. The solve runs from the elapsed time and
            ends at the last one. Give ``runtime`` or ``time_grid``.
        rtol : float, optional
            Relative tolerance of the integrated states [-].
        atol : float, optional
            Absolute tolerance of the hopper masses [kg], of the roll
            pressure [Pa] and of the roll speed [rev/s]. The default is far
            below the values of all three, so the relative tolerance
            governs. A hopper content at or below it counts as empty.

        Returns
        -------
        time : numpy.ndarray
            Reported times [s], shape (num_times,).
        states : numpy.ndarray
            Mass of each species in the hopper [kg], then the roll pressure
            [Pa] and the roll speed [rev/s], shape
            (num_times, num_species + 2).

        Raises
        ------
        PharmaPySpecificationError
            If no stream has been assigned to ``Inlet``, the profiles of
            the inlet start after the elapsed time of the compactor, or the
            hopper is empty and the inlet carries no flow during the solve,
            so that there is nothing to compact.
        PharmaPyValueError
            If the time arguments or tolerances are invalid, the flow, the
            composition or the profiles of the inlet are invalid, the
            compaction law gives a solid fraction above 1 at the gap at the
            roll pressure or at its setpoint, or the hopper is empty at the
            start with a feed below the throughput, or runs empty before
            the end time.
        RuntimeError
            If the solver fails, or a species ends below zero by more than
            the tolerance of its mass.

        Notes
        -----
        The final hopper content, roll pressure, roll speed and time become
        the initial conditions of the next call, so that a setpoint
        reassigned between two solves is approached through its lag.
        An error is raised before anything is published, so the compactor
        is left as it was. A zero duration reports the current state
        without integrating.

        The compactor and the unit that feeds it share one time axis: an
        inlet with profiles is read at the times of the compactor, and
        after its last sample it keeps that sample.

        The solver integrates the hopper masses less the mass fed since
        the start of the solve, which changes only with the ribbon drawn.
        Its relative tolerance therefore applies to the larger of the
        hopper content and the ribbon drawn in the solve. A mass below zero
        within that tolerance is set to zero. While the hopper is empty the
        ribbon takes the composition of the feed at that time, and where
        nothing is fed either, that of the powder fed during the solve.
        """
        if self._Inlet is None:
            raise PharmaPySpecificationError(
                'RollerCompactor has no feed: assign a SolidStream to '
                "'Inlet' before solving.")

        report_times, final_time = _resolve_solve_times(
            self.elapsed_time, runtime, time_grid, 'roller compactor')
        rtol = _require_finite('rtol', rtol)  # [-]
        atol = _require_finite('atol', atol)  # [kg], [Pa], [rev/s]

        start_time = self.elapsed_time  # [s]
        history = self._feed_history()
        feed_start = history(start_time)[0]  # [kg/s]
        fed_total = history(final_time)[1]  # [kg]
        # A content within the absolute tolerance is the rounding that a
        # hopper keeps after it has passed its feed on.
        hopper_empty = self.hopper_mass.sum() <= atol
        if hopper_empty and not np.any(feed_start) \
                and not np.any(fed_total):
            raise PharmaPySpecificationError(
                'RollerCompactor is empty and its inlet carries no flow: '
                'there is nothing to compact.')

        # The roll pressure moves monotonically to its setpoint, so the
        # larger of the two bounds the solid fraction during the solve.
        self.compaction.gap_solid_fraction(
            max(self.roll_pressure, self.roll_pressure_setpoint),
            self.roll_gap)

        # One of the three holds powder, or the solve was refused above.
        reference = fed_total if fed_total.sum() > 0 else \
            feed_start if feed_start.sum() > 0 else self.hopper_mass
        unfed_frac = reference / reference.sum()  # [-]
        initial = np.concatenate(
            [self.hopper_mass, [self.roll_pressure, self.roll_speed]])
        present = history.fed_species | (self.hopper_mass > 0)
        if hopper_empty:
            throughput = self._ribbon(
                self.hopper_mass, self.roll_pressure, self.roll_speed,
                self._passed_fractions(feed_start, unfed_frac), atol)[0]
            # A throughput within the relative tolerance of the feed is
            # left to the check of the hopper content after the solve.
            if throughput > feed_start.sum() * (1.0 + rtol):
                raise PharmaPyValueError(
                    'The hopper is empty and the rolls would draw '
                    f'{throughput:g} kg/s, more than the feed of '
                    f'{feed_start.sum():g} kg/s at {start_time:g} s. Charge '
                    'the hopper, raise the feed, or lower the roll speed or '
                    'the roll gap.')

        if final_time == start_time:
            time = np.array([final_time])  # [s]
            states = initial[np.newaxis].copy()
        else:
            def unfed_model(time: float, unfed_states: np.ndarray
                            ) -> np.ndarray:
                """Evaluate the balances without the powder that is fed.

                Parameters
                ----------
                time : float
                    Time [s].
                unfed_states : numpy.ndarray
                    States of ``unit_model``, with the hopper masses less
                    the mass fed since the start of the solve [kg].

                Returns
                -------
                numpy.ndarray
                    Rates of ``unit_model``, with those of the hopper
                    masses less the feed [kg/s]: the ribbon drawn.
                """
                feed, fed_mass = history(time)  # [kg/s], [kg]
                states = unfed_states.copy()
                # A species that is neither held nor fed stays absent: the
                # solver perturbs every state to estimate its Jacobian,
                # and a trace of such a species would need its density.
                states[:-2] = np.where(present, states[:-2] + fed_mass, 0.0)
                rate = self.unit_model(
                    time, states, feed,
                    self._passed_fractions(feed, unfed_frac), atol)
                rate[:-2] -= feed

                return rate

            def ribbon_rate(times: np.ndarray, unfed_states: np.ndarray
                            ) -> np.ndarray:
                """Evaluate the ribbon along a solution.

                Parameters
                ----------
                times : numpy.ndarray
                    Times [s], shape (num_times,).
                unfed_states : numpy.ndarray
                    States of ``unfed_model`` at those times, shape
                    (num_times, num_species + 2).

                Returns
                -------
                numpy.ndarray
                    Mass flow of each species in the ribbon [kg/s], shape
                    (num_times, num_species).
                """
                feed, fed_mass = history(times)  # [kg/s], [kg]
                mass_flow, mass_frac, _ = self._ribbon(
                    np.where(present, unfed_states[:, :-2] + fed_mass, 0.0),
                    np.maximum(unfed_states[:, -2], 0.0),
                    np.maximum(unfed_states[:, -1], 0.0),
                    self._passed_fractions(feed, unfed_frac), atol)

                return mass_flow[:, np.newaxis] * mass_frac

            time, states, interpolant = self._integrate(
                unfed_model, ribbon_rate, history.sample_times, initial,
                start_time, final_time, rtol, atol)  # [s], [kg, Pa, rev/s]
            checks = time  # [s]
            if report_times is not None:
                time = report_times.copy()  # [s]
                states = interpolant(time).T
                checks = np.concatenate([checks, time])  # [s]
            emptying_time = self._emptying_time(
                interpolant, checks, history, ribbon_rate, atol)
            if emptying_time is not None:
                raise PharmaPyValueError(
                    f'The hopper runs empty at {emptying_time:g} s, before '
                    f'the end of the solve at {final_time:g} s: the rolls '
                    'draw more than the feed. Charge the hopper, raise the '
                    'feed, or lower the roll speed or the roll gap.')

            # The solver holds each mass to its tolerance on the powder fed
            # less the ribbon drawn. A species that washes out can end that
            # far below zero; a larger deficit is not rounding.
            tolerance = atol + rtol * np.abs(states[:, :-2])  # [kg]
            states[:, :-2] += history(time)[1]
            deficit = -states[:, :-2]  # [kg]
            if np.any(deficit > tolerance):
                raise RuntimeError(
                    'The roller compactor integration produced a negative '
                    f'hopper mass of {-deficit.max():g} kg, beyond its '
                    "tolerance. Solve with a smaller 'rtol'.")
            np.maximum(states[:, :-2], 0.0, out=states[:, :-2])

        empty_frac = self._passed_fractions(history(time)[0], unfed_frac)
        self.retrieve_results(time, states, empty_frac, atol)

        return time, states

    def retrieve_results(self, time: np.ndarray, states: np.ndarray,
                         empty_frac: np.ndarray, empty_mass: float = 0.0
                         ) -> None:
        """Publish the profiles, the final state and the ribbon stream.

        Parameters
        ----------
        time : numpy.ndarray
            Reported times [s], shape (num_times,).
        states : numpy.ndarray
            Mass of each species in the hopper [kg], then the roll pressure
            [Pa] and the roll speed [rev/s], shape
            (num_times, num_species + 2).
        empty_frac : numpy.ndarray
            Mass fractions of the ribbon while the hopper is empty [-],
            shape (num_times, num_species) or (num_species,).
        empty_mass : float, optional
            Hopper content at or below which the hopper counts as empty
            [kg].

        Notes
        -----
        ``result`` holds ``time`` [s], ``hopper_mass`` [kg] with shape
        (num_times, num_species), ``roll_pressure`` [Pa], ``roll_speed``
        [rev/s], and of the ribbon the ``mass_flow`` [kg/s], the
        ``mass_frac`` [-] with shape (num_times, num_species), the
        ``solid_fraction`` [-] after relaxation and the envelope density
        ``ribbon_density`` [kg/m**3]. ``Outlet`` is a ``SolidStream`` with
        the final mass flow and mass fractions and the temperature and
        pressure of the inlet. Its ``solid_fraction`` attribute is the final
        ribbon solid fraction [-]. It also carries the profiles of this
        solve, see ``PharmaPy.Feeders._attach_outlet_profile``, with the
        ribbon solid fraction [-] under ``'solid_fraction'``, shape
        (num_times,).
        """
        hopper = states[:, :-2]  # [kg]
        # The lags do not cross zero; a rounding below it is removed.
        pressure = np.maximum(states[:, -2], 0.0)  # [Pa]
        speed = np.maximum(states[:, -1], 0.0)  # [rev/s]
        mass_flow, mass_frac, true_density = self._ribbon(
            hopper, pressure, speed, empty_frac, empty_mass)
        solid_fraction = self.compaction.ribbon_solid_fraction(
            pressure, self.roll_gap)  # [-]

        profiles = {'time': time, 'hopper_mass': hopper,
                    'roll_pressure': pressure, 'roll_speed': speed,
                    'mass_flow': mass_flow, 'mass_frac': mass_frac,
                    'solid_fraction': solid_fraction,
                    'ribbon_density': solid_fraction * true_density}
        inlet = self._Inlet
        final_flow = float(mass_flow[-1])  # [kg/s]
        outlet = SolidStream(
            inlet.path_data, temp=inlet.temp, pres=inlet.pres,
            mass_flow=final_flow, mass_frac=mass_frac[-1].copy(),
            temp_ref=inlet.temp_ref)
        if not hasattr(outlet, 'vol'):
            # A stream built from its composition gains a volume flow with
            # its mass flow.
            outlet.updatePhase(mass_flow=final_flow)
        outlet.solid_fraction = float(solid_fraction[-1])  # [-]
        _attach_outlet_profile(outlet, time, mass_flow, mass_frac)
        outlet.y_upstream['solid_fraction'] = solid_fraction.copy()

        # Nothing above changes the compactor, so that a failure leaves the
        # previous solve in place.
        self.result = DynamicResult(self.states_di, self.fstates_di,
                                    **profiles)
        self.outputs = profiles
        self.Outlet = outlet
        self.hopper_mass = hopper[-1].copy()  # [kg]
        self.roll_pressure = float(pressure[-1])  # [Pa]
        self.roll_speed = float(speed[-1])  # [rev/s]
        self.elapsed_time = float(time[-1])  # [s]
        self._solved = True
