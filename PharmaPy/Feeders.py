"""Loss-in-weight powder feeders.

A screw feeder delivers the mass flow ``feed_factor * screw_speed``, where
the feed factor [kg/rev] is the powder mass one screw revolution carries and
the screw speed is in [rev/s]. The feed factor depends on the powder mass
in the hopper, which consolidates the powder entering the screw.
"""

from typing import Union

import numpy as np

from PharmaPy.CrystallizationKernels import STANDARD_GRAVITY
from PharmaPy.Errors import PharmaPyValueError


def _require_finite(name: str, value: float, lower: float = 0.0,
                    strict: bool = True) -> float:
    """Return a parameter as a float after checking its range.

    Parameters
    ----------
    name : str
        Parameter name used in the error message.
    value : float
        Parameter value, in the unit of the parameter.
    lower : float, optional
        Lower bound, in the same unit. Default zero.
    strict : bool, optional
        If True (default) the value must exceed ``lower``; otherwise it may
        equal it.

    Returns
    -------
    float
        The value, in the unit of the parameter.

    Raises
    ------
    PharmaPyValueError
        If the value is not a finite real number or is below the bound.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = float('nan')

    in_range = number > lower if strict else number >= lower
    if not np.isfinite(number) or not in_range:
        bound = 'greater than' if strict else 'at least'
        raise PharmaPyValueError(
            f"'{name}' must be a finite number {bound} {lower:g}; "
            f'got {value!r}.')

    return number


class FeedFactor:
    """Powder mass per screw revolution as a function of hopper mass.

    The feed factor rises from ``minimum`` for an empty hopper towards
    ``saturated`` for a full one::

        ff(W) = saturated - (saturated - minimum) * exp(-decay * W)

    with ``W`` the powder mass in the hopper [kg]. This is Eq. 3 of Wang,
    Escotet-Espinoza and Ierapetritou (2017, Comput. Chem. Eng. 107:77-91).
    The law is empirical: its three parameters are regressed from a
    calibration run of one powder in one feeder and hold over the hopper
    masses that run covered.

    Parameters
    ----------
    saturated : float
        Feed factor approached at large hopper mass [kg/rev].
    minimum : float
        Feed factor of an empty hopper [kg/rev], at most ``saturated``.
    decay : float
        Exponential constant [1/kg]. Zero gives the constant ``minimum``.

    Raises
    ------
    PharmaPyValueError
        If a parameter is not finite, ``saturated`` or ``minimum`` is not
        positive, ``decay`` is negative, or ``minimum`` exceeds
        ``saturated``.
    """

    def __init__(self, saturated: float, minimum: float, decay: float) -> None:
        """Store the three parameters; see the class docstring."""
        self.saturated = _require_finite('saturated', saturated)  # [kg/rev]
        self.minimum = _require_finite('minimum', minimum)  # [kg/rev]
        self.decay = _require_finite('decay', decay, strict=False)  # [1/kg]

        if self.minimum > self.saturated:
            raise PharmaPyValueError(
                f"'minimum' ({self.minimum:g} kg/rev) exceeds 'saturated' "
                f'({self.saturated:g} kg/rev): the feed factor law describes '
                'a powder that consolidates as the hopper fills.')

    @classmethod
    def from_vertical_stress(cls, screw_pitch_volume: float,
                             density_unstressed: float,
                             density_saturated: float,
                             density_constant: float,
                             hopper_area: float) -> 'FeedFactor':
        """Build the law from the powder density under vertical stress.

        Parameters
        ----------
        screw_pitch_volume : float
            Volume one screw revolution displaces [m**3/rev].
        density_unstressed : float
            Effective powder density in the screw under no vertical stress
            [kg/m**3], at most ``density_saturated``.
        density_saturated : float
            Effective powder density approached at large vertical stress
            [kg/m**3].
        density_constant : float
            Stress over which the density difference falls by a factor e
            [Pa].
        hopper_area : float
            Horizontal cross-section of the hopper [m**2] that carries the
            powder weight.

        Returns
        -------
        FeedFactor
            Law with ``saturated = density_saturated * screw_pitch_volume``
            [kg/rev], ``minimum = density_unstressed * screw_pitch_volume``
            [kg/rev] and ``decay = g / (hopper_area * density_constant)``
            [1/kg].

        Raises
        ------
        PharmaPyValueError
            If a parameter is not finite and positive, or
            ``density_unstressed`` exceeds ``density_saturated``.

        Notes
        -----
        Eqs. 2 to 4 of Tian et al. (2019, Comput. Chem. Eng. 129:106508),
        used in Appendix A of Shahab et al. (2026, Comput. Chem. Eng.
        209:109593)::

            ff = rho_eff * V_screwpitch
            rho_eff = rho_sat + exp(-sigma_V / beta) * (rho_ini - rho_sat)
            sigma_V = W * g / A_feeder

        with ``rho_ini`` the unstressed density, ``beta`` the density
        constant and ``g`` the standard acceleration of gravity. The vertical
        stress is the powder weight over the hopper area, without wall
        friction, which holds for a powder bed that is shallow compared with
        the hopper width. Eq. 4 of Tian et al. adds an oscillating impeller
        term whose units that paper does not state; it is not included. The
        implementation behind Shahab et al. evaluates that term at a fixed
        time, where it changes the effective density by less than 0.2 % at
        the conditions of that paper.
        """
        volume = _require_finite('screw_pitch_volume',
                                 screw_pitch_volume)  # [m**3/rev]
        unstressed = _require_finite('density_unstressed',
                                     density_unstressed)  # [kg/m**3]
        saturated = _require_finite('density_saturated',
                                    density_saturated)  # [kg/m**3]
        constant = _require_finite('density_constant',
                                   density_constant)  # [Pa]
        area = _require_finite('hopper_area', hopper_area)  # [m**2]

        if unstressed > saturated:
            raise PharmaPyValueError(
                f"'density_unstressed' ({unstressed:g} kg/m**3) exceeds "
                f"'density_saturated' ({saturated:g} kg/m**3): the law "
                'describes a powder that consolidates under vertical stress.')

        # sigma_V / beta = W * g / (A_feeder * beta)
        decay = STANDARD_GRAVITY / (area * constant)  # [1/kg]

        return cls(saturated=saturated * volume, minimum=unstressed * volume,
                   decay=decay)

    def __call__(self, mass: Union[float, np.ndarray]
                 ) -> Union[float, np.ndarray]:
        """Evaluate the feed factor at a hopper mass.

        Parameters
        ----------
        mass : float or numpy.ndarray
            Powder mass in the hopper [kg], any shape. The value is not
            range checked: a negative mass extrapolates below ``minimum``.

        Returns
        -------
        float or numpy.ndarray
            Feed factor [kg/rev], with the shape of ``mass``.
        """
        span = self.saturated - self.minimum  # [kg/rev]

        return self.saturated - span * np.exp(-self.decay * mass)
