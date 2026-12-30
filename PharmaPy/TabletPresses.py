"""Rotary tablet presses.

A rotary press fills a die with powder, closes it between two punches and
ejects a tablet. The mass of the tablet follows from the bulk density of
the powder, the volume of the open die and a filling efficacy. The force on
the punches, the density of the tablet and its tensile strength follow from
the relative density to which the punches compress the powder. A hopper
above the press takes the difference between the powder fed and the tablets
made.
"""

from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import brentq

from PharmaPy.Blenders import (_constant_species_flow, _present_fractions,
                               _species_flow_profile)
from PharmaPy.Errors import (PharmaPyNonImplementedError,
                             PharmaPySpecificationError, PharmaPyTypeError,
                             PharmaPyValueError)
from PharmaPy.Feeders import (SOLVER_ATOL, _attach_outlet_profile,
                              _require_finite, _resolve_solve_times)
from PharmaPy.Mills import RANGE_RTOL, _finite_array, _first_index
from PharmaPy.Phases import SolidPhase
from PharmaPy.Results import DynamicResult
from PharmaPy.RollerCompactors import (COMPACTOR_RTOL, RollerCompactor,
                                       _FeedHistory, _require_values)
from PharmaPy.Streams import SolidStream

# [-], default relative tolerance of the hopper masses. The press
# integrates the hopper masses less the mass fed, the form in which the
# roller compactor integrates its hopper, and takes its tolerance.
PRESS_RTOL = COMPACTOR_RTOL
# [-], halvings of the interval between two feed samples or solver steps in
# which the compact is densest. A double has 53 significant bits, so this
# many leave nothing of the interval to halve.
PEAK_HALVINGS = 53
# Settings of the press that are positive numbers, in the order of the
# arguments of ``TabletPress``: [m], [m], [rev/s], [rev/s], [kg/m**3].
SETTING_NAMES = ('dosing_position', 'main_compression_thickness',
                 'turret_speed', 'feed_frame_speed', 'bulk_density')


class DieTooling:
    """Round die closed by two punches with equal concave faces.

    The face of each punch is a spherical cap of height ``cup_depth`` on
    the bore of the die, which holds::

        punch_area = pi * die_diameter ** 2 / 4
        cup_volume = pi * cup_depth
            * (3 * die_diameter ** 2 / 4 + cup_depth ** 2) / 6

    The open die holds the bore down to the edge of the lower punch and the
    cup of that punch; the closed die holds the bore between the edges of
    the two punches and both cups::

        fill_volume = punch_area * dosing_position + cup_volume
        compact_volume = punch_area * thickness + 2 * cup_volume

    These are Eqs. E.2 and E.6 of Shahab et al. (2026, Comput. Chem. Eng.
    209:109593); the fill volume is also Eq. 9 of Bachawala et al. (2025,
    Pharmaceuticals 18:1514).

    Parameters
    ----------
    die_diameter : float
        Diameter of the bore of the die [m].
    cup_depth : float, optional
        Height of the concave face of one punch, from its edge to its
        deepest point [m], at most half of ``die_diameter``. Default zero,
        which is a flat-faced punch.

    Raises
    ------
    PharmaPyValueError
        If a parameter is not finite, if the diameter is not positive, or
        if the cup depth is negative or exceeds half of the diameter, where
        the cap would be more than a hemisphere.

    Notes
    -----
    Table E.8 of Shahab et al. (2026) lists 0.3302 mm as a half cup depth.
    It is the depth of one cup: its equations use it as the cap height, and
    section 2.1 of Bachawala et al. (2025) gives 0.3302 mm as the cup depth
    of that tooling.

    Eq. 2 of Bachawala et al. (2025) adds one cup to the closed die where
    Eq. E.6 of Shahab et al. (2026) adds two. Two is the volume between two
    concave punches, and it is what this class uses. With the tooling
    above the two differ by 8.3 mm3, so compaction parameters regressed
    with one of them shift when they are used with the other.
    """

    def __init__(self, die_diameter: float, cup_depth: float = 0.0) -> None:
        """Store the dimensions; see the class docstring."""
        self.die_diameter = _require_finite('die_diameter',
                                            die_diameter)  # [m]
        self.cup_depth = _require_finite('cup_depth', cup_depth,
                                         strict=False)  # [m]

        if self.cup_depth > self.die_diameter / 2:
            raise PharmaPyValueError(
                f"'cup_depth' ({self.cup_depth:g} m) exceeds half of "
                f"'die_diameter' ({self.die_diameter:g} m): a concave face "
                'cannot be deeper than a hemisphere on the bore.')

    @property
    def punch_area(self) -> float:
        """Cross-section of the bore, on which a punch presses [m**2]."""
        return np.pi * self.die_diameter ** 2 / 4

    @property
    def cup_volume(self) -> float:
        """Volume that the concave face of one punch holds [m**3]."""
        return (np.pi * self.cup_depth
                * (3 * self.die_diameter ** 2 / 4 + self.cup_depth ** 2) / 6)

    def fill_volume(self, dosing_position: Union[float, np.ndarray]
                    ) -> Union[float, np.ndarray]:
        """Evaluate the volume of the open die that the powder fills.

        Parameters
        ----------
        dosing_position : float or numpy.ndarray
            Depth of the edge of the lower punch below the die table when
            the die is filled [m], any shape.

        Returns
        -------
        float or numpy.ndarray
            Volume of the die cavity [m**3], with the shape of
            ``dosing_position``.

        Raises
        ------
        PharmaPyValueError
            If ``dosing_position`` is not finite or is negative.
        """
        depth = _require_values('dosing_position', dosing_position)  # [m]

        return self.punch_area * depth + self.cup_volume

    def compact_volume(self, thickness: Union[float, np.ndarray]
                       ) -> Union[float, np.ndarray]:
        """Evaluate the volume between the punches of the closed die.

        Parameters
        ----------
        thickness : float or numpy.ndarray
            Distance between the edges of the two punches [m], any shape.
            It is the thickness of the band of the tablet in the die.

        Returns
        -------
        float or numpy.ndarray
            Volume of the compact in the die [m**3], with the shape of
            ``thickness``.

        Raises
        ------
        PharmaPyValueError
            If ``thickness`` is not finite or is negative.
        """
        band = _require_values('thickness', thickness)  # [m]

        return self.punch_area * band + 2 * self.cup_volume


class FillingEfficacy:
    """Mass of powder in the open die over the mass at its bulk density.

    The feed frame does not fill the die at the bulk density of the powder:
    a tablet weighs ``efficacy * bulk_density * fill_volume``. The efficacy
    is regressed on two ratios of press settings, ``speed_ratio``, the
    feed frame speed over the turret speed, and ``fill_ratio``, the dosing
    position over the die diameter::

        efficacy = intercept + speed_coefficient * speed_ratio
            + fill_coefficient * fill_ratio
            + fill_squared_coefficient * fill_ratio ** 2

    This is Eq. 4 of Bachawala et al. (2025, Pharmaceuticals 18:1514) with
    the regression of its Tables 5 and 6, and without the intercept it is
    Eq. E.4 of Shahab et al. (2026, Comput. Chem. Eng. 209:109593).

    Parameters
    ----------
    speed_coefficient : float
        Change of the efficacy per unit of ``speed_ratio`` [-].
    fill_coefficient : float
        Coefficient of ``fill_ratio`` [-].
    fill_squared_coefficient : float
        Coefficient of the square of ``fill_ratio`` [-].
    speed_ratio_range : sequence of float
        Smallest and largest ``speed_ratio`` among the tablets behind the
        regression [-], both positive.
    fill_ratio_range : sequence of float
        Smallest and largest ``fill_ratio`` among those tablets [-], both
        positive.
    intercept : float, optional
        Efficacy that the regression leaves at ratios of zero [-]. Default
        zero, which is the form of Shahab et al. (2026).

    Raises
    ------
    PharmaPyValueError
        If a coefficient is not finite, or if a range does not hold two
        finite positive values with the first not above the second.

    Notes
    -----
    The coefficients are regressed from the tablets of one powder in one
    press with one tooling. The efficacy is a regression and is not used
    outside the two ranges; a range of zero width is a setting that was
    not varied.

    Eq. E.4 of Shahab et al. (2026) prints the speed term with a minus
    sign, and its Table E.8 lists the coefficient as 1.289. The tablet
    weight of 161 mg that the paper reports follows with
    ``speed_coefficient`` of +0.1289, which is the form and the value of
    Table 4.17 of Bachawala (2024, PhD thesis, Purdue University).
    """

    def __init__(self, speed_coefficient: float, fill_coefficient: float,
                 fill_squared_coefficient: float,
                 speed_ratio_range: Sequence[float],
                 fill_ratio_range: Sequence[float],
                 intercept: float = 0.0) -> None:
        """Store the regression; see the class docstring."""
        coefficients = (('speed_coefficient', speed_coefficient),
                        ('fill_coefficient', fill_coefficient),
                        ('fill_squared_coefficient',
                         fill_squared_coefficient),
                        ('intercept', intercept))
        for name, value in coefficients:
            setattr(self, name, float(_finite_array(name, value, ())))  # [-]

        self.speed_ratio_range = self._range('speed_ratio_range',
                                             speed_ratio_range)  # [-]
        self.fill_ratio_range = self._range('fill_ratio_range',
                                            fill_ratio_range)  # [-]

    @staticmethod
    def _range(name: str, values: Sequence[float]) -> Tuple[float, float]:
        """Return a range of a ratio after checking it.

        Parameters
        ----------
        name : str
            Name of the range used in the error message.
        values : sequence of float
            Smallest and largest value of the ratio [-].

        Returns
        -------
        tuple of float
            The smallest and the largest value [-].

        Raises
        ------
        PharmaPyValueError
            If the range does not hold two finite positive values with the
            first not above the second.
        """
        low, high = _finite_array(name, values, (2,))  # [-]

        if low <= 0 or low > high:
            raise PharmaPyValueError(
                f"'{name}' must hold a positive smallest value and then a "
                f'largest value that is not below it; got ({low:g}, '
                f'{high:g}).')

        return float(low), float(high)

    def efficacy(self, speed_ratio: Union[float, np.ndarray],
                 fill_ratio: Union[float, np.ndarray]
                 ) -> Union[float, np.ndarray]:
        """Evaluate the filling efficacy at press settings.

        Parameters
        ----------
        speed_ratio : float or numpy.ndarray
            Feed frame speed over turret speed [-], any shape.
        fill_ratio : float or numpy.ndarray
            Dosing position over die diameter [-], any shape that
            broadcasts with ``speed_ratio``.

        Returns
        -------
        float or numpy.ndarray
            Tablet mass over the bulk density times the volume of the open
            die [-], with the shape the two inputs broadcast to.

        Raises
        ------
        PharmaPyValueError
            If an input is not finite or is negative, if it is outside
            its range, if the two inputs do not broadcast, or if the
            regression gives an efficacy that is not positive.
        """
        given = (('speed_ratio', speed_ratio, self.speed_ratio_range),
                 ('fill_ratio', fill_ratio, self.fill_ratio_range))
        checked = []
        for name, values, (low, high) in given:
            ratio = _require_values(name, values)  # [-]
            outside = ((ratio < low * (1 - RANGE_RTOL))
                       | (ratio > high * (1 + RANGE_RTOL)))
            if np.any(outside):
                raise PharmaPyValueError(
                    f"'{name}' is {ratio[_first_index(outside)]:g} [-], "
                    f'outside the range {low:g} to {high:g} [-] of the '
                    'tablets behind this filling efficacy. It is a '
                    'regression and is not used outside them.')

            checked.append(ratio)

        try:
            speed, fill = np.broadcast_arrays(*checked)
        except ValueError:
            raise PharmaPyValueError(
                "'speed_ratio' and 'fill_ratio' must be scalars or arrays "
                f'of one shape; got the shapes {checked[0].shape} and '
                f'{checked[1].shape}.') from None

        efficacy = (self.intercept + self.speed_coefficient * speed
                    + self.fill_coefficient * fill
                    + self.fill_squared_coefficient * fill ** 2)  # [-]

        if np.any(efficacy <= 0):
            index = _first_index(efficacy <= 0)
            raise PharmaPyValueError(
                f'The filling efficacy is {efficacy[index]:g} at a speed '
                f'ratio of {speed[index]:g} and a fill ratio of '
                f'{fill[index]:g}; a die that holds powder has a positive '
                'efficacy. Check the coefficients and the two ranges.')

        return efficacy


class TabletCompaction:
    """Punch pressure, elastic recovery and strength of a compact.

    With ``rho`` the relative density of the compact in the closed die,
    which is its density over the true density of the powder, the punches
    bear the pressure of Kawakita and Luedde (1971, Powder Technol.
    4:61-68). Their equation relates the pressure to the degree of volume
    reduction from the density at which the powder jams,
    ``C = 1 - critical_density / rho``, as ``C = a * b * P / (1 + b * P)``,
    which solved for the pressure is::

        pressure = (rho - critical_density)
            / (kawakita_b * (critical_density - (1 - kawakita_a) * rho))

    The tablet expands when it leaves the die, and its tensile strength
    follows from its relative density ``rho_tablet`` after that recovery::

        recovery = recovery_at_full_density
            * (rho - recovery_onset_density) / (1 - recovery_onset_density)
        rho_tablet = rho * (1 - recovery)
        strength = strength_at_full_density
            * (1 - (1 - rho_tablet) / (1 - strength_onset_density)
               * exp(rho_tablet - strength_onset_density))

    These are Eqs. E.5 and E.8 to E.10 of Shahab et al. (2026, Comput.
    Chem. Eng. 209:109593), with the recovery of Gonzalez (2019, J. Mech.
    Phys. Solids 122:633-656) and the strength of Kuentz and Leuenberger
    (2000, Eur. J. Pharm. Biopharm. 49:151-159). They are also Eqs. 5 to 8
    of Bachawala et al. (2025, Pharmaceuticals 18:1514) with the exponent
    of its Eq. 6 equal to one.

    Below its onset density each quantity is zero, which is what the onset
    densities stand for in section 2.2 of Bachawala et al. (2025): the
    powder jams and starts to deform at ``critical_density``,
    ``recovery_onset_density`` is the smallest relative density in the die
    at which a recovery is observed, and ``strength_onset_density`` is the
    smallest relative density at which a tablet forms.

    Parameters
    ----------
    kawakita_a : float
        Largest degree of volume reduction that the powder reaches [-],
        above 0 and at most 1.
    kawakita_b : float
        Reciprocal of the pressure at half of that volume reduction [1/Pa].
    critical_density : float
        Relative density at which the powder jams and starts to bear
        pressure [-], above 0 and below 1.
    recovery_at_full_density : float
        Elastic recovery of a compact pressed to a relative density of 1
        [-], at least 0 and below 1.
    recovery_onset_density : float
        Smallest relative density in the die at which the tablet recovers
        [-], at least 0 and below 1.
    strength_at_full_density : float
        Tensile strength of a tablet without porosity [Pa].
    strength_onset_density : float
        Relative density at which a tablet starts to have strength [-], at
        least 0 and below 1.

    Raises
    ------
    PharmaPyValueError
        If a parameter is not finite or is outside the range stated above.

    Notes
    -----
    The parameters are regressed from tablets of one powder in one press
    and hold for that powder over the relative densities of those tablets.

    The Kawakita pressure grows without bound at the relative density
    ``critical_density / (1 - kawakita_a)``, which is the densest state
    that the equation admits. Where that density is below 1, relative
    densities from there on are refused.
    """

    def __init__(self, kawakita_a: float, kawakita_b: float,
                 critical_density: float, recovery_at_full_density: float,
                 recovery_onset_density: float,
                 strength_at_full_density: float,
                 strength_onset_density: float) -> None:
        """Store the parameters; see the class docstring."""
        self.kawakita_a = _require_finite('kawakita_a', kawakita_a)  # [-]
        self.kawakita_b = _require_finite('kawakita_b',
                                          kawakita_b)  # [1/Pa]
        self.critical_density = _require_finite('critical_density',
                                                critical_density)  # [-]
        self.recovery_at_full_density = _require_finite(
            'recovery_at_full_density', recovery_at_full_density,
            strict=False)  # [-]
        self.recovery_onset_density = _require_finite(
            'recovery_onset_density', recovery_onset_density,
            strict=False)  # [-]
        self.strength_at_full_density = _require_finite(
            'strength_at_full_density', strength_at_full_density)  # [Pa]
        self.strength_onset_density = _require_finite(
            'strength_onset_density', strength_onset_density,
            strict=False)  # [-]

        if self.kawakita_a > 1:
            raise PharmaPyValueError(
                "'kawakita_a' is a degree of volume reduction and must be "
                f'at most 1; got {self.kawakita_a:g}.')

        for name in ('critical_density', 'recovery_at_full_density',
                     'recovery_onset_density', 'strength_onset_density'):
            if getattr(self, name) >= 1:
                raise PharmaPyValueError(
                    f"'{name}' must be below 1; got {getattr(self, name):g}.")

    @property
    def limit_density(self) -> float:
        """Relative density at which the Kawakita pressure diverges [-].

        Infinite for ``kawakita_a`` of 1, where the equation admits any
        density.
        """
        if self.kawakita_a == 1:
            return np.inf

        return self.critical_density / (1 - self.kawakita_a)

    @staticmethod
    def _relative_density(name: str, values: Union[float, np.ndarray]
                          ) -> np.ndarray:
        """Return a relative density after checking that it is physical.

        Parameters
        ----------
        name : str
            Name of the density used in the error message.
        values : float or numpy.ndarray
            Density over the true density of the powder [-], any shape.

        Returns
        -------
        numpy.ndarray
            The relative density [-] as a float array with the shape of
            ``values``, which is zero-dimensional for a scalar.

        Raises
        ------
        PharmaPyValueError
            If a value is not finite, is negative or exceeds 1.
        """
        density = _require_values(name, values)  # [-]

        if np.any(density > 1):
            raise PharmaPyValueError(
                f"'{name}' is a relative density and must be at most 1; "
                f'got {np.max(density):.4g}: the compact would be denser '
                'than the solid it is made of.')

        return density

    def pressure(self, relative_density: Union[float, np.ndarray]
                 ) -> Union[float, np.ndarray]:
        """Evaluate the pressure of the punches on the compact.

        Parameters
        ----------
        relative_density : float or numpy.ndarray
            Relative density of the compact in the closed die [-], any
            shape.

        Returns
        -------
        float or numpy.ndarray
            Pressure on the punch faces [Pa], with the shape of
            ``relative_density``; zero up to ``critical_density``.

        Raises
        ------
        PharmaPyValueError
            If ``relative_density`` is not finite, is negative or exceeds
            1, or if it reaches ``limit_density``.
        """
        density = self._relative_density('relative_density',
                                         relative_density)  # [-]

        if np.any(density >= self.limit_density):
            raise PharmaPyValueError(
                f'A relative density of {np.max(density):.4g} is not below '
                f'{self.limit_density:.4g}, the densest state that the '
                "Kawakita equation admits with 'kawakita_a' of "
                f"{self.kawakita_a:g} and 'critical_density' of "
                f'{self.critical_density:g}.')

        jammed = np.maximum(density, self.critical_density)  # [-]

        return ((jammed - self.critical_density)
                / (self.kawakita_b * (self.critical_density
                                      - (1 - self.kawakita_a) * jammed)))

    def elastic_recovery(self, relative_density: Union[float, np.ndarray]
                         ) -> Union[float, np.ndarray]:
        """Evaluate the expansion of the tablet when it leaves the die.

        Parameters
        ----------
        relative_density : float or numpy.ndarray
            Relative density of the compact in the closed die [-], any
            shape.

        Returns
        -------
        float or numpy.ndarray
            Fraction by which the relative density falls after ejection
            [-], with the shape of ``relative_density``; zero up to
            ``recovery_onset_density``.

        Raises
        ------
        PharmaPyValueError
            If ``relative_density`` is not finite, is negative or exceeds
            1.
        """
        density = self._relative_density('relative_density',
                                         relative_density)  # [-]
        recovering = np.maximum(density, self.recovery_onset_density)  # [-]

        return (self.recovery_at_full_density
                * (recovering - self.recovery_onset_density)
                / (1 - self.recovery_onset_density))

    def tablet_density(self, relative_density: Union[float, np.ndarray]
                       ) -> Union[float, np.ndarray]:
        """Evaluate the relative density of the tablet out of the die.

        Parameters
        ----------
        relative_density : float or numpy.ndarray
            Relative density of the compact in the closed die [-], any
            shape.

        Returns
        -------
        float or numpy.ndarray
            Relative density of the ejected tablet [-], with the shape of
            ``relative_density``. One less this value is the porosity of
            the tablet.

        Raises
        ------
        PharmaPyValueError
            As for ``elastic_recovery``.
        """
        recovery = self.elastic_recovery(relative_density)  # [-]

        return np.asarray(relative_density, dtype=float) * (1 - recovery)

    def tensile_strength(self, tablet_density: Union[float, np.ndarray]
                         ) -> Union[float, np.ndarray]:
        """Evaluate the tensile strength of an ejected tablet.

        Parameters
        ----------
        tablet_density : float or numpy.ndarray
            Relative density of the tablet out of the die [-], any shape.

        Returns
        -------
        float or numpy.ndarray
            Tensile strength [Pa], with the shape of ``tablet_density``;
            zero up to ``strength_onset_density``.

        Raises
        ------
        PharmaPyValueError
            If ``tablet_density`` is not finite, is negative or exceeds 1.
        """
        density = self._relative_density('tablet_density',
                                         tablet_density)  # [-]
        formed = np.maximum(density, self.strength_onset_density)  # [-]

        return self.strength_at_full_density * (
            1 - (1 - formed) / (1 - self.strength_onset_density)
            * np.exp(formed - self.strength_onset_density))


def _first_crossing(margin: Callable[[np.ndarray], np.ndarray],
                    checks: np.ndarray) -> Optional[float]:
    """Find the first time at which a margin falls below zero.

    Parameters
    ----------
    margin : callable
        Margin as a function of time [s], for a scalar or an array of
        times, monotone between two consecutive ``checks`` and not
        negative at the first one.
    checks : numpy.ndarray
        Times at which the margin is evaluated [s], increasing, shape
        (num_checks,).

    Returns
    -------
    float or None
        Time [s] at which the margin first reaches zero on its way below
        it, or None if it is not negative at any check.
    """
    below = np.flatnonzero(margin(checks) < 0)
    if below.size == 0:
        return None

    first = below[0]

    return float(brentq(margin, checks[first - 1], checks[first]))


def _press_setting(name: str, meaning: str, optional: bool = False
                   ) -> property:
    """Build a press setting that is checked when it is assigned.

    Parameters
    ----------
    name : str
        Name of the setting, for the error message.
    meaning : str
        What the setting is and its unit, as the docstring of the
        attribute.
    optional : bool, optional
        Whether the setting may be None, for a stage that a press can do
        without. Default False.

    Returns
    -------
    property
        Attribute of ``TabletPress`` that holds a finite positive float,
        or None if ``optional``.
    """
    stored = '_' + name

    def read(press: 'TabletPress') -> Optional[float]:
        """Read the setting.

        Parameters
        ----------
        press : TabletPress
            The press.

        Returns
        -------
        float or None
            The setting, in the unit that ``meaning`` states.
        """
        return getattr(press, stored)

    def assign(press: 'TabletPress', value: Optional[float]) -> None:
        """Store the setting.

        Parameters
        ----------
        press : TabletPress
            The press.
        value : float or None
            New value, in the unit that ``meaning`` states.

        Raises
        ------
        PharmaPyValueError
            If the value is not finite and positive. The press then keeps
            the value it had.
        """
        if not (optional and value is None):
            value = _require_finite(name, value)

        setattr(press, stored, value)

    return property(read, assign, doc=meaning)


class TabletPress:
    """Rotary tablet press with a feed hopper, at fixed settings.

    The powder falls into a well-mixed hopper above the feed frame, and the
    press draws it out as tablets at the rate that its settings fix. With
    ``m_i`` the mass of species ``i`` in the hopper [kg] and ``F_in,i`` its
    feed [kg/s]::

        tablet_mass = filling.efficacy(feed_frame_speed / turret_speed,
                                       dosing_position / die_diameter)
            * bulk_density * tooling.fill_volume(dosing_position)
        production = tablet_mass * num_stations * turret_speed

        dm_i/dt = F_in,i - production * m_i / sum(m)
        hopper_level = sum(m) / (bulk_density * hopper_area)

    The punches close the die to ``main_compression_thickness``, which
    sets the relative density of the compact::

        in_die_density = tablet_mass / (true_density
            * tooling.compact_volume(main_compression_thickness))
        compression_force = compaction.pressure(in_die_density)
            * tooling.punch_area

    with ``true_density`` the solid density of the hopper powder
    [kg/m**3], from the solid densities of its species with additive
    volumes. The relative density of the ejected tablet and its tensile
    strength follow from ``in_die_density`` through the compaction law. A
    tablet has the composition of the hopper.

    These are Eqs. E.1 to E.10 of Shahab et al. (2026, Comput. Chem. Eng.
    209:109593), with the tablets made as the outflow of the hopper, which
    is Eqs. 3.16 and 3.17 of Huang (2023, PhD thesis, Purdue University);
    Eq. E.3 of Shahab et al. draws the bulk density times the fill volume,
    which differs from the tablets by the filling efficacy. With
    ``precompression_thickness`` the same law gives the force of the
    pre-compression stage, Eqs. 4.9 to 4.11 of Huang (2023).

    The feed is constant, or follows the profiles that the outlet of a
    solved unit carries, linear between their samples.

    Assumptions: the settings are held without delay, so the press sets
    the production and the hopper takes the difference from the feed; the
    hopper is well mixed; the powder in the hopper and in the die has the
    bulk density ``bulk_density`` whatever its composition; the feed frame
    holds no powder; there is no energy balance, so the tablets take the
    temperature and pressure of the inlet; and particle sizes have no
    effect. The granules of a solved ``RibbonMill`` are taken as a powder of
    their mass flow and composition: their ``size_distribution`` and size
    profiles are not read and the tablets do not carry them, so the bulk
    density, ``filling`` and ``compaction`` must be those of the granules. A
    powder with the ``distrib`` of a solid phase is refused.

    Parameters
    ----------
    tooling : DieTooling
        Die and punches of every station.
    filling : FillingEfficacy
        Filling efficacy of the powder in this press.
    compaction : TabletCompaction
        Compaction law of the powder.
    num_stations : int
        Number of stations of the turret [-], each of which makes one
        tablet per revolution.
    hopper_area : float
        Cross-section of the hopper [m**2].
    dosing_position : float
        Depth of the edge of the lower punch below the die table when the
        die is filled [m].
    main_compression_thickness : float
        Distance between the edges of the punches at main compression [m].
    turret_speed : float
        Rotation speed of the turret [rev/s].
    feed_frame_speed : float
        Rotation speed of the feed frame paddles [rev/s].
    bulk_density : float
        Bulk density of the powder in the hopper [kg/m**3].
    precompression_thickness : float, optional
        Distance between the edges of the punches at pre-compression [m],
        not below ``main_compression_thickness``. Default None, without a
        pre-compression force.
    hopper_height : float, optional
        Height of the hopper [m], which the powder level may not exceed.
        Default None, a hopper without a limit.

    Attributes
    ----------
    hopper_mass : numpy.ndarray or None
        Mass of each species in the hopper [kg], shape (num_species,). None
        until ``Inlet`` or ``Phases`` is assigned; zero without a charge.
    elapsed_time : float
        Time the press has been solved for [s].

    Raises
    ------
    PharmaPyTypeError
        If ``tooling``, ``filling`` or ``compaction`` is of another type.
    PharmaPyValueError
        If ``num_stations`` is not a positive whole number, if the hopper
        area, the hopper height or a setting is not finite and positive,
        or if ``precompression_thickness`` is below
        ``main_compression_thickness``. A setting is refused in the same
        way when it is reassigned.

    Notes
    -----
    The six settings from ``dosing_position`` to
    ``precompression_thickness`` are attributes that can be reassigned
    between solves. Each is checked when it is assigned. Settings outside
    the ranges of ``filling`` or beyond the densities that ``compaction``
    admits are refused at the solve.
    """

    dosing_position = _press_setting(
        'dosing_position', 'Depth of the edge of the lower punch below the '
        'die table when the die is filled [m].')
    main_compression_thickness = _press_setting(
        'main_compression_thickness', 'Distance between the edges of the '
        'punches at main compression [m].')
    turret_speed = _press_setting(
        'turret_speed', 'Rotation speed of the turret [rev/s].')
    feed_frame_speed = _press_setting(
        'feed_frame_speed', 'Rotation speed of the feed frame paddles '
        '[rev/s].')
    bulk_density = _press_setting(
        'bulk_density', 'Bulk density of the powder in the hopper '
        '[kg/m**3].')
    precompression_thickness = _press_setting(
        'precompression_thickness', 'Distance between the edges of the '
        'punches at pre-compression [m], or None without that stage.',
        optional=True)

    def __init__(self, tooling: DieTooling, filling: FillingEfficacy,
                 compaction: TabletCompaction, num_stations: int,
                 hopper_area: float, dosing_position: float,
                 main_compression_thickness: float, turret_speed: float,
                 feed_frame_speed: float, bulk_density: float,
                 precompression_thickness: Optional[float] = None,
                 hopper_height: Optional[float] = None) -> None:
        """Store the parts and the settings; see the class docstring."""
        parts = (('tooling', tooling, DieTooling),
                 ('filling', filling, FillingEfficacy),
                 ('compaction', compaction, TabletCompaction))
        for name, part, kind in parts:
            if not isinstance(part, kind):
                raise PharmaPyTypeError(
                    f"'{name}' must be a {kind.__name__}; got "
                    f'{type(part).__name__}.')

        stations = _require_finite('num_stations', num_stations)  # [-]
        if stations != int(stations):
            raise PharmaPyValueError(
                "'num_stations' must be a whole number of stations; got "
                f'{num_stations!r}.')

        self.tooling = tooling
        self.filling = filling
        self.compaction = compaction
        self.num_stations = int(stations)  # [-]
        self.hopper_area = _require_finite('hopper_area',
                                           hopper_area)  # [m**2]
        self.hopper_height = None if hopper_height is None else \
            _require_finite('hopper_height', hopper_height)  # [m]
        self.dosing_position = dosing_position  # [m]
        self.main_compression_thickness = main_compression_thickness  # [m]
        self.turret_speed = turret_speed  # [rev/s]
        self.feed_frame_speed = feed_frame_speed  # [rev/s]
        self.bulk_density = bulk_density  # [kg/m**3]
        self.precompression_thickness = precompression_thickness  # [m]
        self._settings()

        self.hopper_mass = None  # [kg]
        self.elapsed_time = 0.0  # [s]
        self._Inlet = None
        self._Phases = None
        self._solved = False

    def _settings(self) -> Dict[str, Optional[float]]:
        """Read the press settings after checking the two thicknesses.

        Returns
        -------
        dict
            The settings by name: ``dosing_position`` [m],
            ``main_compression_thickness`` [m], ``turret_speed`` [rev/s],
            ``feed_frame_speed`` [rev/s], ``bulk_density`` [kg/m**3] and
            ``precompression_thickness`` [m], which is None without a
            pre-compression stage.

        Raises
        ------
        PharmaPyValueError
            If ``precompression_thickness`` is below
            ``main_compression_thickness``.
        """
        settings = {name: getattr(self, name) for name in SETTING_NAMES}
        precompression = self.precompression_thickness  # [m]
        if precompression is not None and \
                precompression < settings['main_compression_thickness']:
            raise PharmaPyValueError(
                f"'precompression_thickness' ({precompression:g} m) is "
                "below 'main_compression_thickness' "
                f"({settings['main_compression_thickness']:g} m): the "
                'main compression would then not compress the tablet '
                'further.')

        settings['precompression_thickness'] = precompression

        return settings

    @property
    def tablet_mass(self) -> float:
        """Mass of one tablet at the current settings [kg].

        Raises
        ------
        PharmaPyValueError
            If the settings are outside the ranges of ``filling``.
        """
        try:
            efficacy = self.filling.efficacy(
                self.feed_frame_speed / self.turret_speed,
                self.dosing_position / self.tooling.die_diameter)  # [-]
        except PharmaPyValueError as error:
            raise PharmaPyValueError(
                'TabletPress cannot fill its die of '
                f'{self.tooling.die_diameter:g} m at a dosing position of '
                f'{self.dosing_position:g} m with the feed frame at '
                f'{self.feed_frame_speed:g} rev/s and the turret at '
                f'{self.turret_speed:g} rev/s: {error}') from error

        return float(efficacy * self.bulk_density
                     * self.tooling.fill_volume(self.dosing_position))

    @property
    def production_rate(self) -> float:
        """Mass of tablets made per unit of time at the settings [kg/s].

        Raises
        ------
        PharmaPyValueError
            As for ``tablet_mass``.
        """
        return self.tablet_mass * self.num_stations * self.turret_speed

    def _check_powder(self, powder: SolidPhase, other: Optional[SolidPhase],
                      role: str) -> None:
        """Check a powder against what the press already holds.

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
            If the species differ from those of the press.
        PharmaPyNonImplementedError
            If the powder carries a size distribution, or its temperature
            or pressure differs from that of ``other``.
        """
        species = list(powder.name_species)
        if self.hopper_mass is not None and species != self.name_species:
            raise PharmaPyValueError(
                f'The {role} must keep the species of the tablet press, '
                f'{self.name_species}; got {species}.')
        if hasattr(powder, 'distrib'):
            raise PharmaPyNonImplementedError(
                'TabletPress does not transport a particle size '
                f'distribution: give a {role} without one.')
        if other is not None and (powder.temp != other.temp
                                  or powder.pres != other.pres):
            raise PharmaPyNonImplementedError(
                'TabletPress has no energy balance: the inlet and the '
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
            outlet of a solved unit is read from the profiles it carries
            instead of its final mass flow and composition. The size
            profiles of the granules of a ``RibbonMill`` are not read.

        Raises
        ------
        PharmaPyTypeError
            If the inlet is not a ``SolidStream``.
        PharmaPyValueError
            If its mass flow or composition is invalid, its species differ
            from those of the press, or its profiles are malformed.
        PharmaPyNonImplementedError
            If the inlet carries a size distribution as its ``distrib``, or
            differs from the hopper charge in temperature or pressure.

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
            differ from those of the press.
        PharmaPyNonImplementedError
            If the charge carries a size distribution, or differs from the
            inlet in temperature or pressure.
        PharmaPySpecificationError
            If the press has already been solved: its hopper content is
            then a result, which a charge would overwrite.

        Notes
        -----
        Without a charge the hopper starts empty. ``hopper_mass`` becomes
        the mass of the charge times its mass fractions; the press does not
        change the phase object.
        """
        phases = list(phase) if isinstance(phase, (list, tuple)) else [phase]
        is_charge = len(phases) == 1 and isinstance(
            phases[0], SolidPhase) and not isinstance(phases[0], SolidStream)
        if not is_charge:
            received = ', '.join(type(item).__name__ for item in phases)
            raise PharmaPyTypeError(
                'TabletPress.Phases takes one SolidPhase, the powder '
                f'charged to the hopper; got {received or "an empty list"}.')
        if self._solved:
            raise PharmaPySpecificationError(
                'TabletPress has been solved: its hopper content '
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
        [kg]. The powder level in the hopper [m], the mass flow [kg/s] and
        mass fractions [-] of the tablets, the tablet mass [kg], the
        relative density of the compact in the die [-], the main
        compression force [N], the relative density of the ejected tablet
        [-] and its tensile strength [Pa] are functions of them and of the
        settings, as is the pre-compression force [N] when the press has a
        ``precompression_thickness``.
        """
        species = self.name_species
        self.states_di = {
            'hopper_mass': {'type': 'diff', 'dim': len(species),
                            'index': species, 'units': 'kg'}}
        self.fstates_di = {
            'hopper_level': {'type': 'alg', 'dim': 1, 'units': 'm'},
            'mass_flow': {'type': 'alg', 'dim': 1, 'units': 'kg/s'},
            'mass_frac': {'type': 'alg', 'dim': len(species),
                          'index': species, 'units': ''},
            'tablet_mass': {'type': 'alg', 'dim': 1, 'units': 'kg'},
            'in_die_density': {'type': 'alg', 'dim': 1, 'units': ''},
            'compression_force': {'type': 'alg', 'dim': 1, 'units': 'N'},
            'tablet_density': {'type': 'alg', 'dim': 1, 'units': ''},
            'tensile_strength': {'type': 'alg', 'dim': 1, 'units': 'Pa'}}
        if self.precompression_thickness is not None:
            self.fstates_di['precompression_force'] = {
                'type': 'alg', 'dim': 1, 'units': 'N'}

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
                f'after the elapsed time of the tablet press ({start_time:g} '
                's), so its feed until then is unknown. Solve the tablet '
                'press on the time axis of the unit that feeds it.')

        return _FeedHistory(sample_times, species_flow, start_time)

    @staticmethod
    def _content_checks(history: _FeedHistory, start_time: float,
                        final_time: float, production: float) -> np.ndarray:
        """Find the times between which the hopper content is monotone.

        Parameters
        ----------
        history : _FeedHistory
            Feed of the solve.
        start_time : float
            Start of the solve [s].
        final_time : float
            End of the solve [s], after ``start_time``.
        production : float
            Mass flow of tablets [kg/s].

        Returns
        -------
        numpy.ndarray
            The start, the end, the samples of the feed between them and
            the times at which the feed crosses the production [s],
            increasing, shape (num_checks,).

        Notes
        -----
        The feed is linear between its samples, so the content, which
        changes at the feed less the production, turns only at a sample or
        where the two are equal.
        """
        samples = history.sample_times  # [s]
        inside = samples[(samples > start_time) & (samples < final_time)]
        nodes = np.concatenate([[start_time], inside, [final_time]])  # [s]
        excess = history(nodes)[0].sum(axis=-1) - production  # [kg/s]
        turns = np.flatnonzero(excess[:-1] * excess[1:] < 0)
        turn_times = nodes[turns] + (
            excess[turns] / (excess[turns] - excess[turns + 1])
            * (nodes[turns + 1] - nodes[turns]))  # [s]

        return np.sort(np.concatenate([nodes, turn_times]))

    @staticmethod
    def _hopper_fractions(hopper: np.ndarray, empty_frac: np.ndarray,
                          empty_mass: float) -> np.ndarray:
        """Evaluate the composition of the powder that the dies take.

        Parameters
        ----------
        hopper : numpy.ndarray
            Mass of each species in the hopper [kg], shape
            (num_times, num_species).
        empty_frac : numpy.ndarray
            Mass fractions that the tablets take where the hopper is empty
            [-], with the shape of ``hopper`` or shape (num_species,):
            those of the feed, which then passes straight to the dies.
        empty_mass : float
            Hopper content at or below which the hopper counts as empty
            [kg].

        Returns
        -------
        numpy.ndarray
            Mass fractions of the tablets [-], with the shape of
            ``hopper``.
        """
        total = hopper.sum(axis=-1, keepdims=True)  # [kg]
        holds = total > empty_mass

        return np.where(holds, hopper / np.where(holds, total, 1.0),
                        empty_frac)

    def _in_die_density(self, mass_frac: np.ndarray, tablet_mass: float,
                        thickness: float) -> np.ndarray:
        """Evaluate the relative density of the compact between the punches.

        Parameters
        ----------
        mass_frac : numpy.ndarray
            Mass fractions of the tablets [-], shape
            (num_times, num_species).
        tablet_mass : float
            Mass of one tablet [kg].
        thickness : float
            Distance between the edges of the punches [m].

        Returns
        -------
        numpy.ndarray
            Solid volume of a tablet over the volume of the closed die [-],
            shape (num_times,).
        """
        true_density = self._Inlet.getDensity(
            mass_frac=mass_frac)  # [kg/m**3]

        return tablet_mass / (
            true_density * self.tooling.compact_volume(thickness))

    def _check_compact(self, times: np.ndarray, in_die_density: np.ndarray,
                       tablet_mass: float, thickness: float) -> None:
        """Refuse a compact that the compaction law does not admit.

        Parameters
        ----------
        times : numpy.ndarray
            Times [s], shape (num_times,).
        in_die_density : numpy.ndarray
            Relative density of the compact at main compression at those
            times [-], shape (num_times,).
        tablet_mass : float
            Mass of one tablet [kg].
        thickness : float
            Main compression thickness [m].

        Raises
        ------
        PharmaPyValueError
            If the densest compact would be denser than its solid or than
            the densest state of the compaction law.
        """
        densest = np.argmax(in_die_density)
        try:
            self.compaction.pressure(in_die_density[densest])
        except PharmaPyValueError as error:
            raise PharmaPyValueError(
                f'TabletPress cannot press a tablet of {tablet_mass:g} kg '
                f'to a main compression thickness of {thickness:g} m at '
                f'{times[densest]:g} s: {error} Raise the thickness or '
                'lower the dosing position.') from error

    def _check_solve(self, hopper: Callable, history: _FeedHistory,
                     nodes: np.ndarray, unfed_frac: np.ndarray,
                     empty_mass: float, tablet_mass: float,
                     thickness: float) -> None:
        """Refuse a solve that makes an inadmissible compact at any time.

        Parameters
        ----------
        hopper : callable
            Mass of each species in the hopper [kg], shape
            (num_times, num_species), at an array of times [s].
        history : _FeedHistory
            Feed of the solve.
        nodes : numpy.ndarray
            Start and end of the solve, feed samples and solver steps
            between them and reported times [s], increasing.
        unfed_frac : numpy.ndarray
            Mass fractions of the feed where nothing is fed [-], shape
            (num_species,).
        empty_mass : float
            Hopper content at or below which the hopper counts as empty
            [kg].
        tablet_mass : float
            Mass of one tablet [kg].
        thickness : float
            Main compression thickness [m].

        Raises
        ------
        PharmaPyValueError
            As for ``_check_compact``.

        Notes
        -----
        The settings are fixed during a solve, so the in-die density
        changes only with the solid volume per mass of powder ``v``. With
        ``m`` the hopper content [kg], ``F`` the feed [kg/s] and ``v_F``
        its solid volume per mass, ``dv/dt = F / m * (v_F - v)``. Between
        two feed samples ``F`` and ``F * v_F`` are linear, so ``v_F`` is
        monotone, and ``v`` peaks at most once, where a falling ``v_F``
        meets it. That peak is no higher than ``v_F`` at the earlier node:
        it is located only where the compact of that feed is refused.
        """
        def densities(times: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            """Evaluate the compacts of the hopper powder and of the feed.

            Parameters
            ----------
            times : numpy.ndarray
                Times [s], shape (num_times,).

            Returns
            -------
            pressed : numpy.ndarray
                Relative density of the compact in the die [-], shape
                (num_times,).
            fed : numpy.ndarray
                That of a tablet with the composition of the feed at those
                times [-], shape (num_times,).
            """
            feed_frac = RollerCompactor._passed_fractions(
                history(times)[0], unfed_frac)  # [-]
            mass_frac = self._hopper_fractions(hopper(times), feed_frac,
                                               empty_mass)  # [-]

            return tuple(
                self._in_die_density(fractions, tablet_mass, thickness)
                for fractions in (mass_frac, feed_frac))

        pressed, fed = densities(nodes)  # [-]
        self._check_compact(nodes, pressed, tablet_mass, thickness)

        limit = min(self.compaction.limit_density, 1.0)  # [-]
        peaked = np.flatnonzero(
            (fed[:-1] >= limit) & (pressed[:-1] < fed[:-1])
            & (pressed[1:] > fed[1:]))
        if peaked.size == 0:
            return

        rising, falling = nodes[peaked], nodes[peaked + 1]  # [s]
        for _ in range(PEAK_HALVINGS):
            middle = 0.5 * (rising + falling)  # [s]
            pressed, fed = densities(middle)  # [-]
            rises = pressed < fed
            rising = np.where(rises, middle, rising)
            falling = np.where(rises, falling, middle)

        self._check_compact(falling, densities(falling)[0], tablet_mass,
                            thickness)

    @staticmethod
    def _without_rounding(hopper: np.ndarray, fed_mass: np.ndarray,
                          rtol: float, atol: float) -> np.ndarray:
        """Evaluate the hopper masses without solver error below zero.

        Parameters
        ----------
        hopper : numpy.ndarray
            Mass of each species in the hopper from the solver [kg], shape
            (num_times, num_species).
        fed_mass : numpy.ndarray
            Mass of each species fed since the start of the solve [kg],
            with the shape of ``hopper``.
        rtol : float
            Relative tolerance of the solve [-].
        atol : float
            Absolute tolerance of the solve [kg]. A hopper content at or
            below it counts as empty.

        Returns
        -------
        numpy.ndarray
            Mass of each species in the hopper [kg], with the shape of
            ``hopper``: zero where a hopper that holds powder has a
            species below zero.

        Raises
        ------
        RuntimeError
            If a hopper that holds powder has a species below zero by more
            than the tolerance of its mass.

        Notes
        -----
        The solver holds each mass to its tolerance on the powder fed less
        the tablets made, so a species that washes out can end below zero
        by that much. The masses of an empty hopper are kept as they are:
        they are what the tolerances leave of its content, and its tablets
        take the composition of the feed.
        """
        holds = hopper.sum(axis=1, keepdims=True) > atol
        tolerance = atol + rtol * np.abs(hopper - fed_mass)  # [kg]
        if np.any(holds & (-hopper > tolerance)):
            raise RuntimeError(
                'The tablet press integration produced a negative hopper '
                f'mass of {hopper[holds[:, 0]].min():g} kg, beyond its '
                "tolerance. Solve with a smaller 'rtol'.")

        return np.where(holds, np.maximum(hopper, 0.0), hopper)

    def _tablets(self, hopper: np.ndarray, empty_frac: np.ndarray,
                 empty_mass: float, tablet_mass: float,
                 settings: Dict[str, Optional[float]]
                 ) -> Dict[str, np.ndarray]:
        """Evaluate the tablets that the press makes from the hopper.

        Parameters
        ----------
        hopper : numpy.ndarray
            Mass of each species in the hopper [kg], shape
            (num_times, num_species).
        empty_frac : numpy.ndarray
            Mass fractions that the tablets take where the hopper is empty
            [-], with the shape of ``hopper`` or shape (num_species,):
            those of the feed, which then passes straight to the dies.
        empty_mass : float
            Hopper content at or below which the hopper counts as empty
            [kg].
        tablet_mass : float
            Mass of one tablet [kg].
        settings : dict
            The settings, from ``_settings``.

        Returns
        -------
        dict
            By name and in this order: ``mass_frac`` [-] with the shape of
            ``hopper``, and with shape (num_times,) ``in_die_density``
            [-], ``compression_force`` [N], ``tablet_density`` [-],
            ``tensile_strength`` [Pa] and, with a pre-compression
            thickness, ``precompression_force`` [N].

        Raises
        ------
        PharmaPyValueError
            If the compact would be denser than its solid or than the
            densest state of the compaction law.
        """
        mass_frac = self._hopper_fractions(hopper, empty_frac,
                                           empty_mass)  # [-]
        in_die_density = self._in_die_density(
            mass_frac, tablet_mass,
            settings['main_compression_thickness'])  # [-]
        pressure = self.compaction.pressure(in_die_density)  # [Pa]
        punch_area = self.tooling.punch_area  # [m**2]
        tablet_density = self.compaction.tablet_density(
            in_die_density)  # [-]
        tablets = {
            'mass_frac': mass_frac, 'in_die_density': in_die_density,
            'compression_force': pressure * punch_area,
            'tablet_density': tablet_density,
            'tensile_strength': self.compaction.tensile_strength(
                tablet_density)}
        precompression = settings['precompression_thickness']  # [m]
        if precompression is not None:
            # The compact is less dense here than at main compression, so
            # the law that admitted that density admits this one.
            tablets['precompression_force'] = punch_area * (
                self.compaction.pressure(self._in_die_density(
                    mass_frac, tablet_mass, precompression)))  # [N]

        return tablets

    def unit_model(self, time: float, states: np.ndarray, feed: np.ndarray,
                   production: float, empty_frac: np.ndarray,
                   empty_mass: float = 0.0) -> np.ndarray:
        """Evaluate the hopper balances.

        Parameters
        ----------
        time : float
            Time [s]. The model depends on it only through the feed.
        states : numpy.ndarray
            Mass of each species in the hopper [kg], shape (num_species,).
        feed : numpy.ndarray
            Feed of each species to the hopper at this time [kg/s], shape
            (num_species,).
        production : float
            Mass flow of tablets [kg/s].
        empty_frac : numpy.ndarray
            Mass fractions of the tablets while the hopper is empty [-],
            shape (num_species,).
        empty_mass : float, optional
            Hopper content at or below which the hopper counts as empty
            [kg].

        Returns
        -------
        numpy.ndarray
            Rate of change of the hopper masses [kg/s], shape
            (num_species,).
        """
        total = states.sum()  # [kg]
        mass_frac = states / total if total > empty_mass else empty_frac

        return feed - production * mass_frac

    def solve_unit(self, runtime: Optional[float] = None,
                   time_grid: Optional[Sequence[float]] = None,
                   rtol: float = PRESS_RTOL, atol: float = SOLVER_ATOL
                   ) -> Tuple[np.ndarray, np.ndarray]:
        """Integrate the press from its current state.

        Parameters
        ----------
        runtime : float, optional
            Duration of the solve [s], zero or positive. The solver chooses
            the reported times.
        time_grid : sequence of float, optional
            Times to report [s], strictly increasing, on the time axis of
            the press, which starts at zero and continues over consecutive
            solves. The solve runs from the elapsed time and ends at the
            last one. Give ``runtime`` or ``time_grid``.
        rtol : float, optional
            Relative tolerance of the integrated states [-].
        atol : float, optional
            Absolute tolerance of the hopper masses [kg]. The default is
            far below them, so the relative tolerance governs. A hopper
            content at or below it counts as empty.

        Returns
        -------
        time : numpy.ndarray
            Reported times [s], shape (num_times,).
        states : numpy.ndarray
            Mass of each species in the hopper [kg], shape
            (num_times, num_species).

        Raises
        ------
        PharmaPySpecificationError
            If no stream has been assigned to ``Inlet``, the profiles of
            the inlet start after the elapsed time of the press, or the
            hopper is empty and the inlet carries no flow during the solve,
            so that there is nothing to press.
        PharmaPyValueError
            If the time arguments or the tolerances are invalid, the
            pre-compression thickness is below the main compression one,
            the settings are outside the ranges of the filling efficacy,
            the flow, the composition or the profiles of the inlet are
            invalid, the hopper is empty at the start with a feed below
            the production, runs empty or fills above its height before
            the end time, or the compact would at any time of the solve be
            denser than the compaction law admits.
        RuntimeError
            If the solver fails, or a species ends below zero by more than
            the tolerance of its mass.

        Notes
        -----
        The final hopper content and time become the initial conditions of
        the next call, so that a setting or the inlet can be reassigned
        between two solves. An error is raised before anything is
        published, so the press is left as it was. A zero duration reports
        the current state without integrating.

        The press and the unit that feeds it share one time axis: an inlet
        with profiles is read at the times of the press, and after its last
        sample it keeps that sample.

        The hopper content is the content at the start plus the powder fed
        less the tablets made, both known without integration error, so
        the times at which the hopper runs empty or fills up do not depend
        on the solver; a content within ``atol`` plus ``rtol`` times the
        tablets made of either limit does not count as past it, and a
        content below zero within that margin starts the next solve as
        zero. The solver integrates the hopper masses less the mass fed,
        which change only with the tablets made, and its relative
        tolerance applies to the larger of the hopper content and the
        tablets made in the solve. A species below zero within that
        tolerance in a hopper that holds powder is set to zero. While the
        hopper is empty the tablets take the composition of the feed at
        that time.

        The solver may pass over feed samples, but repeats a step that did
        not follow the feed between them. The relative density in the die
        is checked at the feed samples, the solver steps and the reported
        times, and where it peaks between them, so that no refusal depends
        on the reported times.
        """
        if self._Inlet is None:
            raise PharmaPySpecificationError(
                'TabletPress has no feed: assign a SolidStream to '
                "'Inlet' before solving.")

        report_times, final_time = _resolve_solve_times(
            self.elapsed_time, runtime, time_grid, 'tablet press')
        rtol = _require_finite('rtol', rtol)  # [-]
        atol = _require_finite('atol', atol)  # [kg]
        settings = self._settings()
        tablet_mass = self.tablet_mass  # [kg]
        production = (tablet_mass * self.num_stations
                      * settings['turret_speed'])  # [kg/s]

        start_time = self.elapsed_time  # [s]
        history = self._feed_history()
        feed_start = history(start_time)[0]  # [kg/s]
        fed_total = history(final_time)[1]  # [kg]
        # A hopper that has passed its feed on keeps a content within the
        # tolerances of that solve, of either sign. It starts from zero
        # here, so that a shortfall that counted as nothing does not empty
        # the hopper later.
        start_mass = max(self.hopper_mass.sum(), 0.0)  # [kg]
        hopper_empty = start_mass <= atol
        if hopper_empty and not np.any(feed_start) \
                and not np.any(fed_total):
            raise PharmaPySpecificationError(
                'TabletPress is empty and its inlet carries no flow: there '
                'is nothing to press.')

        # A production within the relative tolerance of the feed counts
        # as balanced, here and in the check of the hopper content below.
        if hopper_empty and production > feed_start.sum() * (1.0 + rtol):
            raise PharmaPyValueError(
                'The hopper is empty and the press would draw '
                f'{production:g} kg/s, more than the feed of '
                f'{feed_start.sum():g} kg/s at {start_time:g} s. Charge the '
                'hopper, raise the feed, or lower the turret speed or the '
                'dosing position.')

        capacity = np.inf if self.hopper_height is None else (
            settings['bulk_density'] * self.hopper_area
            * self.hopper_height)  # [kg]
        if start_mass > capacity + atol:
            raise PharmaPyValueError(
                f'The hopper holds {start_mass:g} kg at {start_time:g} s, '
                f'more than the {capacity:g} kg that its height of '
                f'{self.hopper_height:g} m takes at a bulk density of '
                f"{settings['bulk_density']:g} kg/m**3.")

        def content(time: Union[float, np.ndarray]
                    ) -> Union[float, np.ndarray]:
            """Evaluate the hopper content during the solve.

            Parameters
            ----------
            time : float or numpy.ndarray
                Times [s], a scalar or shape (num_times,).

            Returns
            -------
            float or numpy.ndarray
                Mass of powder in the hopper [kg], with the shape of
                ``time``: the content at the start plus the powder fed
                less the tablets made.
            """
            return (start_mass + history(time)[1].sum(axis=-1)
                    - production * (time - start_time))

        # An instant at which the hopper is empty and nothing is fed has
        # no composition, and reports that of a powder of this solve. One
        # of the three holds powder, or the solve was refused above.
        reference = fed_total if fed_total.sum() > 0 else \
            feed_start if feed_start.sum() > 0 else self.hopper_mass
        unfed_frac = reference / reference.sum()  # [-]
        if final_time == start_time:
            time = np.array([final_time])  # [s]
            states = self.hopper_mass[np.newaxis].copy()
        else:
            checks = self._content_checks(history, start_time, final_time,
                                          production)  # [s]

            def slack(time: Union[float, np.ndarray]
                      ) -> Union[float, np.ndarray]:
                """Evaluate the content that the tolerances cannot tell.

                Parameters
                ----------
                time : float or numpy.ndarray
                    Times [s], a scalar or shape (num_times,).

                Returns
                -------
                float or numpy.ndarray
                    The absolute tolerance plus the relative tolerance of
                    the tablets made since the start [kg], with the shape
                    of ``time``.
                """
                return atol + rtol * production * (time - start_time)

            emptying_time = _first_crossing(
                lambda time: content(time) + slack(time), checks)
            if emptying_time is not None:
                raise PharmaPyValueError(
                    f'The hopper runs empty at {emptying_time:g} s, before '
                    f'the end of the solve at {final_time:g} s: the press '
                    f'draws {production:g} kg/s, more than the feed. Charge '
                    'the hopper, raise the feed, or lower the turret speed '
                    'or the dosing position.')

            overflow_time = _first_crossing(
                lambda time: capacity + slack(time) - content(time), checks)
            if overflow_time is not None:
                raise PharmaPyValueError(
                    f'The hopper fills above its height of '
                    f'{self.hopper_height:g} m at {overflow_time:g} s, '
                    f'before the end of the solve at {final_time:g} s: the '
                    f'press draws {production:g} kg/s, less than the feed. '
                    'Lower the feed, or raise the turret speed or the '
                    'dosing position.')

            def unfed_model(time: float, unfed_states: np.ndarray
                            ) -> np.ndarray:
                """Evaluate the balances without the powder that is fed.

                Parameters
                ----------
                time : float
                    Time [s].
                unfed_states : numpy.ndarray
                    Hopper masses less the mass fed since the start of the
                    solve [kg], shape (num_species,).

                Returns
                -------
                numpy.ndarray
                    Rates of ``unit_model`` less the feed [kg/s]: the
                    tablets made.
                """
                feed, fed_mass = history(time)  # [kg/s], [kg]
                rate = self.unit_model(
                    time, unfed_states + fed_mass, feed, production,
                    RollerCompactor._passed_fractions(feed, unfed_frac),
                    atol)

                return rate - feed

            def tablet_rate(times: np.ndarray, unfed_states: np.ndarray
                            ) -> np.ndarray:
                """Evaluate the tablets made along a solution.

                Parameters
                ----------
                times : numpy.ndarray
                    Times [s], shape (num_times,).
                unfed_states : numpy.ndarray
                    States of ``unfed_model`` at those times, shape
                    (num_times, num_species).

                Returns
                -------
                numpy.ndarray
                    Mass flow of each species in the tablets [kg/s], shape
                    (num_times, num_species).
                """
                feed, fed_mass = history(times)  # [kg/s], [kg]

                return production * self._hopper_fractions(
                    unfed_states + fed_mass,
                    RollerCompactor._passed_fractions(feed, unfed_frac),
                    atol)

            # An empty hopper passes the feed on until it starts to fill.
            # Its content is known, and integrating it would leave errors
            # of the species that cancel in the content but not in the
            # composition of the first powder that it holds.
            filling_time = start_time  # [s]
            if hopper_empty:
                filled = np.flatnonzero(content(checks) > slack(checks))
                filling_time = checks[filled[0] - 1] if filled.size \
                    else final_time

            def passed_on(times: np.ndarray) -> np.ndarray:
                """Evaluate the masses in the hopper while it is empty.

                Parameters
                ----------
                times : numpy.ndarray
                    Times [s], shape (num_times,).

                Returns
                -------
                numpy.ndarray
                    Mass of each species [kg], shape
                    (num_times, num_species): those at the start, plus the
                    change of the content with the composition of the feed.
                """
                change = content(times) - start_mass  # [kg]

                return self.hopper_mass + change[:, np.newaxis] * \
                    RollerCompactor._passed_fractions(history(times)[0],
                                                      unfed_frac)

            time = np.unique(checks[checks <= filling_time])  # [s]
            hopper = passed_on
            if filling_time < final_time:
                initial = self.hopper_mass  # [kg]
                if hopper_empty:
                    initial = (passed_on(time[-1:])
                               - history(time[-1:])[1])[0]  # [kg]

                steps, _, interpolant = RollerCompactor._integrate(
                    unfed_model, tablet_rate, history.sample_times, initial,
                    filling_time, final_time, rtol, atol,
                    'tablet press')  # [s]
                time = np.concatenate([time[:-1], steps])  # [s]

                def hopper(times: np.ndarray) -> np.ndarray:
                    """Evaluate the hopper masses during the solve.

                    Parameters
                    ----------
                    times : numpy.ndarray
                        Times [s], shape (num_times,).

                    Returns
                    -------
                    numpy.ndarray
                        Mass of each species [kg], shape
                        (num_times, num_species).
                    """
                    integrated = interpolant(
                        np.maximum(times, filling_time)).T  # [kg]

                    return np.where(
                        (times < filling_time)[:, np.newaxis],
                        passed_on(times), integrated + history(times)[1])

            nodes = np.union1d(checks, time)  # [s]
            if report_times is not None:
                time = report_times.copy()  # [s]
                nodes = np.union1d(nodes, time)  # [s]

            self._check_solve(hopper, history, nodes, unfed_frac, atol,
                              tablet_mass,
                              settings['main_compression_thickness'])
            states = self._without_rounding(
                hopper(time), history(time)[1], rtol, atol)

        empty_frac = RollerCompactor._passed_fractions(
            history(time)[0], unfed_frac)
        self._check_compact(
            time, self._in_die_density(
                self._hopper_fractions(states, empty_frac, atol),
                tablet_mass, settings['main_compression_thickness']),
            tablet_mass, settings['main_compression_thickness'])
        tablets = self._tablets(states, empty_frac, atol, tablet_mass,
                                settings)
        self.retrieve_results(time, states, tablets, tablet_mass,
                              production, settings['bulk_density'])

        return time, states

    def retrieve_results(self, time: np.ndarray, states: np.ndarray,
                         tablets: Dict[str, np.ndarray], tablet_mass: float,
                         production: float, bulk_density: float) -> None:
        """Publish the profiles, the final state and the tablet stream.

        Parameters
        ----------
        time : numpy.ndarray
            Reported times [s], shape (num_times,).
        states : numpy.ndarray
            Mass of each species in the hopper [kg], shape
            (num_times, num_species).
        tablets : dict
            Composition and properties of the tablets, from ``_tablets``.
        tablet_mass : float
            Mass of one tablet during the solve [kg].
        production : float
            Mass flow of tablets during the solve [kg/s].
        bulk_density : float
            Bulk density of the hopper powder during the solve [kg/m**3].

        Notes
        -----
        ``result`` holds ``time`` [s], ``hopper_mass`` [kg] with shape
        (num_times, num_species), ``hopper_level`` [m], and of the tablets
        the ``mass_flow`` [kg/s], the ``mass_frac`` [-] with shape
        (num_times, num_species), the ``tablet_mass`` [kg], the relative
        density in the die ``in_die_density`` [-], the
        ``compression_force`` [N], the relative density after ejection
        ``tablet_density`` [-], the ``tensile_strength`` [Pa] and, with a
        pre-compression thickness, the ``precompression_force`` [N].
        ``Outlet`` is a ``SolidStream`` with the mass flow of tablets, the
        final mass fractions and the temperature and pressure of the
        inlet. Its ``tablet_mass``, ``tablet_density`` and
        ``tensile_strength`` attributes are the final values. It also
        carries the profiles of this solve, see
        ``PharmaPy.Feeders._attach_outlet_profile``, with every other
        quantity of the tablets under its name.
        """
        num_times = time.size
        profiles = {
            'time': time, 'hopper_mass': states,
            'hopper_level': (states.sum(axis=1)
                             / (bulk_density * self.hopper_area)),
            'mass_flow': np.full(num_times, production),
            'mass_frac': tablets['mass_frac'],
            'tablet_mass': np.full(num_times, tablet_mass)}
        profiles.update({name: values for name, values in tablets.items()
                         if name != 'mass_frac'})

        inlet = self._Inlet
        outlet = SolidStream(
            inlet.path_data, temp=inlet.temp, pres=inlet.pres,
            mass_flow=production, mass_frac=profiles['mass_frac'][-1].copy(),
            temp_ref=inlet.temp_ref)
        if not hasattr(outlet, 'vol'):
            # A stream built from its composition gains a volume flow with
            # its mass flow.
            outlet.updatePhase(mass_flow=production)

        outlet.tablet_mass = tablet_mass  # [kg]
        outlet.tablet_density = float(
            profiles['tablet_density'][-1])  # [-]
        outlet.tensile_strength = float(
            profiles['tensile_strength'][-1])  # [Pa]
        _attach_outlet_profile(outlet, time, profiles['mass_flow'],
                               profiles['mass_frac'])
        for name, values in profiles.items():
            if name not in ('time', 'hopper_mass', 'hopper_level',
                            'mass_flow', 'mass_frac'):
                outlet.y_upstream[name] = values.copy()

        # Nothing above changes the press, so that a failure leaves the
        # previous solve in place.
        self.nomenclature()
        self.result = DynamicResult(self.states_di, self.fstates_di,
                                    **profiles)
        self.outputs = profiles
        self.Outlet = outlet
        self.hopper_mass = states[-1].copy()  # [kg]
        self.elapsed_time = float(time[-1])  # [s]
        self._solved = True
