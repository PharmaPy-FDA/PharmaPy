"""Rotary tablet presses.

A rotary press fills a die with powder, closes it between two punches and
ejects a tablet. The mass of the tablet follows from the bulk density of
the powder, the volume of the open die and a filling efficacy. The force on
the punches, the density of the tablet and its tensile strength follow from
the relative density to which the punches compress the powder.
"""

from typing import Sequence, Tuple, Union

import numpy as np

from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.Feeders import _require_finite
from PharmaPy.Mills import RANGE_RTOL, _finite_array, _first_index
from PharmaPy.RollerCompactors import _require_values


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
