"""Loss-in-weight powder feeders.

A screw feeder delivers the mass flow ``feed_factor * screw_speed``, where
the feed factor [kg/rev] is the powder mass one screw revolution carries and
the screw speed is in [rev/s]. The feed factor depends on the powder mass
in the hopper, which consolidates the powder entering the screw.
"""

from copy import deepcopy
from typing import Optional, Sequence, Tuple, Union

import numpy as np
from scipy.integrate import solve_ivp

from PharmaPy.CrystallizationKernels import STANDARD_GRAVITY
from PharmaPy.Errors import (PharmaPyNonImplementedError,
                             PharmaPySpecificationError, PharmaPyTypeError,
                             PharmaPyValueError)
from PharmaPy.Phases import SolidPhase, classify_phases
from PharmaPy.Results import DynamicResult
from PharmaPy.Streams import SolidStream

# Implicit method, so that a fast controller does not limit the step size;
# it is the default method of PharmaPy's SciPy backend.
SOLVER_METHOD = 'BDF'
# [-], default relative tolerance of the feeder states. Design choice: the
# states vary smoothly, so a tight tolerance costs few steps (about 200 for
# a 1000 s discharge), and the solution stays within 2e-8 of the closed form
# at a constant feed factor.
SOLVER_RTOL = 1e-8
# Default absolute tolerance of the hopper and refilled masses [kg] and of
# the integral term [rev/s]. Design choice: far below the hopper masses and
# screw speeds of a feeder, so that the relative tolerance governs.
SOLVER_ATOL = 1e-10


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


def _resolve_solve_times(elapsed_time: float, runtime: Optional[float],
                         time_grid: Optional[Sequence[float]], unit: str
                         ) -> Tuple[Optional[np.ndarray], float]:
    """Resolve the reporting times and the end time of a solve.

    Parameters
    ----------
    elapsed_time : float
        Time the unit has already been solved for [s].
    runtime : float or None
        Duration from the elapsed time [s], zero or positive.
    time_grid : sequence of float or None
        Reporting times on the unit's time axis [s], shape (num_times,).
    unit : str
        Name of the unit used in the error message, such as ``'feeder'``.

    Returns
    -------
    report_times : numpy.ndarray or None
        ``time_grid`` as a float array [s], or None with ``runtime``.
    final_time : float
        End of the solve on the unit's time axis [s].

    Raises
    ------
    PharmaPyValueError
        If both or neither of the two are given, ``runtime`` is not finite
        or is negative, or ``time_grid`` is not a one-dimensional finite,
        strictly increasing sequence that starts at or after the elapsed
        time.
    """
    if (runtime is None) == (time_grid is None):
        raise PharmaPyValueError(
            "Give exactly one of 'runtime' and 'time_grid'.")

    if runtime is not None:
        duration = _require_finite('runtime', runtime, strict=False)  # [s]
        return None, elapsed_time + duration

    try:
        grid = np.asarray(time_grid, dtype=float)  # [s]
    except (TypeError, ValueError):
        grid = np.array(np.nan)

    valid = (grid.ndim == 1 and grid.size > 0
             and bool(np.all(np.isfinite(grid)))
             and bool(np.all(np.diff(grid) > 0))
             and grid[0] >= elapsed_time)
    if not valid:
        raise PharmaPyValueError(
            "'time_grid' must be a one-dimensional sequence of finite, "
            'strictly increasing times [s] that starts at or after the '
            f'elapsed time of the {unit} ({elapsed_time:g} s).')

    return grid, float(grid[-1])


def _attach_outlet_profile(stream: SolidStream, time: np.ndarray,
                           mass_flow: np.ndarray, mass_frac: np.ndarray
                           ) -> None:
    """Attach the profiles of a solve to the outlet stream of a unit.

    Parameters
    ----------
    stream : SolidStream
        Outlet stream, which holds the final mass flow and composition.
    time : numpy.ndarray
        Reported times [s], shape (num_times,).
    mass_flow : numpy.ndarray
        Mass flow at those times [kg/s], shape (num_times,).
    mass_frac : numpy.ndarray
        Mass fractions at those times [-], shape (num_times, num_species).

    Notes
    -----
    The stream gains ``time_upstream`` [s] and, as both ``y_upstream`` and
    ``y_inlet``, a mapping of ``'mass_flow'`` [kg/s] and ``'mass_frac'``
    [-] to copies of the profiles. These are the attributes that a
    flowsheet connection sets on the stream it transfers, so a unit that
    is given the stream directly finds the profiles where a connected
    unit does.
    """
    profiles = {'mass_flow': np.array(mass_flow, dtype=float),
                'mass_frac': np.array(mass_frac, dtype=float)}
    stream.time_upstream = np.array(time, dtype=float)  # [s]
    stream.y_upstream = profiles  # [kg/s], [-]
    stream.y_inlet = profiles  # [kg/s], [-]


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


class LossInWeightFeeder:
    """Screw feeder that holds a mass-flow setpoint as its hopper empties.

    The hopper powder is one solid phase of uniform composition. The screw
    delivers ``feed_factor(W) * screw_speed``, and a proportional-integral
    controller on the delivered mass flow sets the screw speed::

        u = (Kp * F_set + I) / (1 + Kp * ff(W))
        F = ff(W) * u
        dW/dt = F_refill - F
        dI/dt = Ki * (F_set - F)

    with ``W`` the hopper mass [kg], ``I`` the integral term of the
    controller [rev/s], ``u`` the screw speed [rev/s], ``F`` the delivered
    mass flow [kg/s] and ``ff`` the feed factor [kg/rev]. The first line is
    the solution of the control law ``u = Kp * (F_set - ff * u) + I``.

    With a refill, powder enters at the constant ``refill_mass_flow`` from
    the time the hopper mass falls to ``refill_start_mass`` until it rises
    to ``refill_stop_mass``; ``F_refill`` is zero otherwise, and always
    zero without a refill.

    A feeder that measures the flow from the loss of hopper weight cannot
    do so while the hopper is refilled. With
    ``hold_screw_speed_during_refill`` the screw keeps the speed ``u_hold``
    it had when the refill started, and the integral term follows
    ``I = u_hold * (1 + Kp * ff(W)) - Kp * F_set``, the value at which the
    control law returns ``u_hold``, so that the screw speed is continuous
    when control resumes.

    Assumptions: the controller sees the delivered mass flow without noise
    or delay, during a refill too unless the screw speed is held; the screw
    follows the commanded speed at once; the screw speed is not limited;
    control resumes after a hold without a step in the screw speed; the
    refill is the powder of the charge; and the powder leaves with the
    composition, temperature and size distribution of the charge.

    Parameters
    ----------
    feed_factor : FeedFactor
        Feed factor law of the powder in this feeder [kg/rev].
    mass_flow_setpoint : float
        Mass flow the controller tracks [kg/s], zero or positive. It can be
        reassigned between solves.
    proportional_gain : float
        Controller gain ``Kp`` [rev/kg], zero or positive: screw speed
        [rev/s] per unit of mass-flow error [kg/s].
    integral_gain : float
        Controller gain ``Ki`` [rev/(kg s)], positive.
    refill_start_mass : float, optional
        Hopper mass at or below which the refill runs [kg], positive. Give
        the three refill settings together; without them the hopper is not
        refilled.
    refill_stop_mass : float, optional
        Hopper mass at or above which the refill stops [kg], greater than
        ``refill_start_mass``.
    refill_mass_flow : float, optional
        Mass flow of powder into the hopper during a refill [kg/s],
        positive.
    hold_screw_speed_during_refill : bool, optional
        If True, the screw speed stays constant during a refill instead of
        following the controller. Default False. It needs the refill
        settings.

    Raises
    ------
    PharmaPyTypeError
        If ``feed_factor`` is not a ``FeedFactor`` or
        ``hold_screw_speed_during_refill`` is not a bool.
    PharmaPyValueError
        If the setpoint, a gain or a refill setting is not finite or is out
        of range, only some of the refill settings are given,
        ``refill_stop_mass`` does not exceed ``refill_start_mass``, or the
        screw speed is to be held without refill settings.

    Notes
    -----
    At a constant feed factor the mass flow approaches the setpoint as a
    first-order response with the time constant
    ``(1 + Kp * ff) / (Ki * ff)`` [s], which follows from differentiating
    ``F = ff * u`` at constant ``ff``. The hopper mass changes the feed
    factor slowly compared with that time constant, so the screw speed
    tracks ``F_set / ff(W)``.

    The controller of the implementation behind Shahab et al. (2026,
    Comput. Chem. Eng. 209:109593) is a discrete one sampled every second;
    its proportional and integral gains are 180 rev/kg and 300 rev/(kg s)
    in the units used here.

    That paper adds the refill at once: 2.0 kg when the hopper falls to
    2.5 kg. Here the refill is a flow, so the hopper mass stays continuous;
    a large ``refill_mass_flow`` approaches the refill of the paper. The
    mass a refill adds exceeds the difference of the two masses by what the
    screw delivers while it lasts. The controller of that paper acts
    through the refill, which is the default here; holding the screw speed
    is an addition.

    In a ``SimulationExec`` flowsheet the feeder is a source unit. Raw
    material accounting reports the charge as the initial holdup and the
    powder added by refills as the raw inlet ``Inlet``. The feeder takes no
    inlet stream, and it does not yet publish the outlet profiles that a
    downstream unit reads.
    """

    def __init__(self, feed_factor: FeedFactor, mass_flow_setpoint: float,
                 proportional_gain: float, integral_gain: float,
                 refill_start_mass: Optional[float] = None,
                 refill_stop_mass: Optional[float] = None,
                 refill_mass_flow: Optional[float] = None,
                 hold_screw_speed_during_refill: bool = False) -> None:
        """Store the feed factor law, the controller and the refill.

        See the class docstring for the parameters and their units.
        """
        if not isinstance(feed_factor, FeedFactor):
            raise PharmaPyTypeError(
                "'feed_factor' must be a FeedFactor; got "
                f'{type(feed_factor).__name__}.')

        self.feed_factor = feed_factor
        self.mass_flow_setpoint = mass_flow_setpoint  # [kg/s]
        self.proportional_gain = _require_finite(
            'proportional_gain', proportional_gain, strict=False)  # [rev/kg]
        self.integral_gain = _require_finite(
            'integral_gain', integral_gain)  # [rev/(kg s)]

        refill = {'refill_start_mass': refill_start_mass,
                  'refill_stop_mass': refill_stop_mass,
                  'refill_mass_flow': refill_mass_flow}
        given = [name for name, value in refill.items() if value is not None]
        if given and len(given) < len(refill):
            raise PharmaPyValueError(
                'Give the three refill settings together or none of them; '
                f'got only {", ".join(given)}.')
        if given:
            refill = {name: _require_finite(name, value)
                      for name, value in refill.items()}
            if refill['refill_stop_mass'] <= refill['refill_start_mass']:
                raise PharmaPyValueError(
                    f"'refill_stop_mass' ({refill['refill_stop_mass']:g} kg)"
                    " must exceed 'refill_start_mass' "
                    f"({refill['refill_start_mass']:g} kg).")

        self.refill_start_mass = refill['refill_start_mass']  # [kg] or None
        self.refill_stop_mass = refill['refill_stop_mass']  # [kg] or None
        self.refill_mass_flow = refill['refill_mass_flow']  # [kg/s] or None

        if not isinstance(hold_screw_speed_during_refill, bool):
            raise PharmaPyTypeError(
                "'hold_screw_speed_during_refill' must be True or False; "
                f'got {hold_screw_speed_during_refill!r}.')
        if hold_screw_speed_during_refill and not given:
            raise PharmaPyValueError(
                "'hold_screw_speed_during_refill' needs the three refill "
                'settings.')
        self.hold_screw_speed_during_refill = hold_screw_speed_during_refill

        self.integral_term = 0.0  # [rev/s], controller state
        self.refilled_mass = 0.0  # [kg], added by refills since the start
        self.refilling = False  # whether a refill is running
        self.held_screw_speed = None  # [rev/s] while a refill holds it
        self.elapsed_time = 0.0  # [s]
        self._Phases = None
        self._refill_powder = None

        # Read by SimulationExec for its reports.
        self.oper_mode = 'Continuous'

        self.nomenclature()

    @property
    def mass_flow_setpoint(self) -> float:
        """Mass flow the controller tracks [kg/s]."""
        return self._mass_flow_setpoint

    @mass_flow_setpoint.setter
    def mass_flow_setpoint(self, setpoint: float) -> None:
        """Set the mass flow the controller tracks.

        Parameters
        ----------
        setpoint : float
            Mass flow [kg/s], zero or positive.

        Raises
        ------
        PharmaPyValueError
            If the setpoint is not finite or is negative.
        """
        self._mass_flow_setpoint = _require_finite(
            'mass_flow_setpoint', setpoint, strict=False)  # [kg/s]

    @property
    def Inlet(self) -> Optional[SolidPhase]:
        """Powder that refills have added, as an amount [kg], or None.

        ``SimulationExec`` accounts it as a raw material. It has the
        composition, temperature and pressure of the charge, and is None
        until a refill has added powder.
        """
        return self._refill_powder

    @Inlet.setter
    def Inlet(self, inlet: object) -> None:
        """Refuse an inlet stream.

        Parameters
        ----------
        inlet : object
            Any object.

        Raises
        ------
        PharmaPyNonImplementedError
            Always: the hopper is charged through ``Phases`` and refilled
            through the refill settings.
        """
        raise PharmaPyNonImplementedError(
            'LossInWeightFeeder takes no inlet stream: charge the hopper '
            "through 'Phases' and refill it through the refill settings; got "
            f'{type(inlet).__name__}.')

    @property
    def Phases(self) -> Optional[list]:
        """Powder charge of the hopper, as a one-entry list, or None."""
        return self._Phases

    @Phases.setter
    def Phases(self, phase: Union[SolidPhase, Sequence[SolidPhase]]) -> None:
        """Charge the hopper with powder.

        Parameters
        ----------
        phase : SolidPhase or sequence of one SolidPhase
            Powder with its mass [kg], positive, mass fractions [-] and
            temperature [K]. The feeder updates its mass as it discharges.

        Raises
        ------
        PharmaPyTypeError
            If ``phase`` is not one ``SolidPhase``. A ``SolidStream`` is
            refused because its mass is a flow [kg/s].
        PharmaPyValueError
            If the powder mass is not finite and positive.

        Notes
        -----
        A deep copy of the charge is kept as ``__original_phase__``, the
        initial holdup that ``SimulationExec.get_holdup`` reports as a raw
        material; its volume [m**3] is the mass over the solid density.
        """
        phases = list(phase) if isinstance(phase, (list, tuple)) else [phase]

        is_charge = len(phases) == 1 and isinstance(
            phases[0], SolidPhase) and not isinstance(phases[0], SolidStream)
        if not is_charge:
            received = ', '.join(type(item).__name__ for item in phases)
            raise PharmaPyTypeError(
                'LossInWeightFeeder.Phases takes one SolidPhase, the powder '
                f'charged to the hopper; got {received or "an empty list"}.')

        _require_finite('mass of the hopper charge', phases[0].mass)  # [kg]

        self._Phases = phases
        classify_phases(self)

        charge = deepcopy(phases[0])
        if not hasattr(charge, 'vol'):
            # A phase built from its composition gains a volume with its
            # mass, which the raw material table reads.
            charge.updatePhase(mass=charge.mass)
        self.__original_phase__ = charge

    def nomenclature(self) -> None:
        """Declare the states and the quantities derived from them.

        Notes
        -----
        Differential states are the hopper mass [kg], the integral term of
        the controller [rev/s] and the mass that refills have added [kg].
        The feed factor [kg/rev], the screw speed [rev/s] and the delivered
        mass flow [kg/s] are functions of the first two.
        """
        self.states_di = {
            'mass': {'type': 'diff', 'dim': 1, 'units': 'kg'},
            'integral_term': {'type': 'diff', 'dim': 1, 'units': 'rev/s'},
            'refilled_mass': {'type': 'diff', 'dim': 1, 'units': 'kg'}}
        self.fstates_di = {
            'feed_factor': {'type': 'alg', 'dim': 1, 'units': 'kg/rev'},
            'screw_speed': {'type': 'alg', 'dim': 1, 'units': 'rev/s'},
            'mass_flow': {'type': 'alg', 'dim': 1, 'units': 'kg/s'}}

        self.name_states = list(self.states_di)
        self.dim_states = [entry['dim'] for entry in self.states_di.values()]

    def flatten_states(self) -> None:
        """Do nothing: ``result`` already holds one array per profile.

        Notes
        -----
        ``SimulationExec.SolveFlowsheet`` calls ``flatten_states`` on every
        solved unit outside ``PharmaPy.Containers``.
        """

    def _delivery(self, mass: Union[float, np.ndarray],
                  integral_term: Union[float, np.ndarray]
                  ) -> Tuple[Union[float, np.ndarray], ...]:
        """Evaluate the feed factor, screw speed and mass flow.

        Parameters
        ----------
        mass : float or numpy.ndarray
            Hopper mass [kg], any shape.
        integral_term : float or numpy.ndarray
            Integral term of the controller [rev/s], with the shape of
            ``mass``.

        Returns
        -------
        feed_factor : float or numpy.ndarray
            Feed factor [kg/rev], with the shape of ``mass``.
        screw_speed : float or numpy.ndarray
            Screw speed [rev/s], with the shape of ``mass``.
        mass_flow : float or numpy.ndarray
            Delivered mass flow [kg/s], with the shape of ``mass``.
        """
        feed_factor = self.feed_factor(mass)  # [kg/rev]

        # Solution of u = Kp * (F_set - ff * u) + I for the screw speed u.
        screw_speed = (
            self.proportional_gain * self.mass_flow_setpoint + integral_term
            ) / (1.0 + self.proportional_gain * feed_factor)  # [rev/s]
        mass_flow = feed_factor * screw_speed  # [kg/s]

        return feed_factor, screw_speed, mass_flow

    def unit_model(self, time: float, states: np.ndarray,
                   refilling: bool = False,
                   held_screw_speed: Optional[float] = None) -> np.ndarray:
        """Evaluate the hopper mass balance and the controller integral.

        Parameters
        ----------
        time : float
            Time [s]. The model does not depend on it explicitly.
        states : numpy.ndarray
            Hopper mass [kg], integral term [rev/s] and refilled mass [kg],
            shape (3,).
        refilling : bool, optional
            Whether a refill is running.
        held_screw_speed : float, optional
            Screw speed [rev/s] that replaces the controller's. The integral
            term is then not integrated: ``solve_unit`` sets it from the
            hopper mass with ``_tracking_integral``.

        Returns
        -------
        numpy.ndarray
            Rate of the hopper mass [kg/s], of the integral term [rev/s**2]
            and of the refilled mass [kg/s], shape (3,).
        """
        mass, integral_term, _ = states  # [kg], [rev/s], [kg]

        if held_screw_speed is None:
            _, _, mass_flow = self._delivery(mass, integral_term)  # [kg/s]
            integral_rate = self.integral_gain * (
                self.mass_flow_setpoint - mass_flow)  # [rev/s**2]
        else:
            mass_flow = self.feed_factor(mass) * held_screw_speed  # [kg/s]
            integral_rate = 0.0  # [rev/s**2]

        refill_flow = self.refill_mass_flow if refilling else 0.0  # [kg/s]

        return np.array([refill_flow - mass_flow, integral_rate,
                         refill_flow])

    def _tracking_integral(self, mass: Union[float, np.ndarray],
                           screw_speed: float) -> Union[float, np.ndarray]:
        """Return the integral term that gives a screw speed.

        Parameters
        ----------
        mass : float or numpy.ndarray
            Hopper mass [kg], any shape.
        screw_speed : float
            Screw speed the control law is to return [rev/s].

        Returns
        -------
        float or numpy.ndarray
            Integral term [rev/s], with the shape of ``mass``: the control
            law ``u = (Kp * F_set + I) / (1 + Kp * ff(W))`` solved for
            ``I``.
        """
        loop = 1.0 + self.proportional_gain * self.feed_factor(mass)  # [-]

        return (screw_speed * loop
                - self.proportional_gain * self.mass_flow_setpoint)

    def _held_speed(self, refilling: bool, held_screw_speed: Optional[float],
                    states: np.ndarray) -> Optional[float]:
        """Return the screw speed a solver segment holds, if it holds one.

        Parameters
        ----------
        refilling : bool
            Whether a refill runs in the segment.
        held_screw_speed : float or None
            Screw speed held before the segment [rev/s], or None.
        states : numpy.ndarray
            Hopper mass [kg], integral term [rev/s] and refilled mass [kg]
            at the start of the segment, shape (3,).

        Returns
        -------
        float or None
            None unless the segment is a refill that holds the screw speed;
            then the speed already held, or the controller's screw speed at
            the start of the segment [rev/s].
        """
        if not (refilling and self.hold_screw_speed_during_refill):
            return None
        if held_screw_speed is not None:
            return held_screw_speed

        return float(self._delivery(states[0], states[1])[1])

    def _refill_mode(self, mass: float, refilling: bool) -> bool:
        """Decide whether a refill runs at the start of a solve.

        Parameters
        ----------
        mass : float
            Hopper mass [kg].
        refilling : bool
            Whether a refill was running when the last solve ended.

        Returns
        -------
        bool
            True at or below ``refill_start_mass``, False at or above
            ``refill_stop_mass`` and without a refill, and ``refilling``
            between the two masses.
        """
        if self.refill_mass_flow is None or mass >= self.refill_stop_mass:
            return False

        return bool(refilling or mass <= self.refill_start_mass)

    def _switch_events(self, refilling: bool) -> list:
        """Build the events that end a solver segment.

        Parameters
        ----------
        refilling : bool
            Whether a refill runs in the segment.

        Returns
        -------
        list of callable
            Functions of time [s], the states and the further arguments of
            ``unit_model`` that return a mass [kg] and cross zero when the
            hopper is empty and,
            with a refill, when the hopper mass reaches the mass that
            switches the refill: rising to ``refill_stop_mass`` during a
            refill, falling to ``refill_start_mass`` otherwise.
        """
        def hopper_mass(time: float, states: np.ndarray, *model) -> float:
            """Return the hopper mass [kg], which is zero when empty."""
            return states[0]

        hopper_mass.terminal = True
        hopper_mass.direction = -1.0
        events = [hopper_mass]

        if self.refill_mass_flow is not None:
            switch_mass = (self.refill_stop_mass if refilling
                           else self.refill_start_mass)  # [kg]

            def refill_switch(time: float, states: np.ndarray,
                              *model) -> float:
                """Return the hopper mass above the switching mass [kg]."""
                return states[0] - switch_mass

            # A segment starts on the far side of its switching mass, so
            # the first crossing in either direction is the switch.
            refill_switch.terminal = True
            events.append(refill_switch)

        return events

    def _solve_times(self, runtime: Optional[float],
                     time_grid: Optional[Sequence[float]]
                     ) -> Tuple[Optional[np.ndarray], float]:
        """Resolve the reporting times and the end time of a solve.

        Parameters
        ----------
        runtime : float or None
            Duration from the elapsed time [s], zero or positive.
        time_grid : sequence of float or None
            Reporting times on the unit's time axis [s], shape (num_times,).

        Returns
        -------
        report_times : numpy.ndarray or None
            ``time_grid`` as a float array [s], or None with ``runtime``.
        final_time : float
            End of the solve on the unit's time axis [s].

        Raises
        ------
        PharmaPyValueError
            See ``_resolve_solve_times``.
        """
        return _resolve_solve_times(self.elapsed_time, runtime, time_grid,
                                    'feeder')

    def solve_unit(self, runtime: Optional[float] = None,
                   time_grid: Optional[Sequence[float]] = None,
                   rtol: float = SOLVER_RTOL, atol: float = SOLVER_ATOL
                   ) -> Tuple[np.ndarray, np.ndarray]:
        """Integrate the feeder from its current hopper mass.

        Parameters
        ----------
        runtime : float, optional
            Duration from the elapsed time [s], zero or positive. The
            results are reported at the solver's own steps.
        time_grid : sequence of float, optional
            Reporting times on the unit's time axis [s], shape (num_times,),
            strictly increasing and not before the elapsed time. The solve
            ends at the last one. Give ``runtime`` or ``time_grid``.
        rtol : float, optional
            Relative tolerance of both states [-].
        atol : float, optional
            Absolute tolerance of the hopper mass [kg], of the integral term
            [rev/s] and of the refilled mass [kg].

        Returns
        -------
        time : numpy.ndarray
            Reported times [s], shape (num_times,).
        states : numpy.ndarray
            Hopper mass [kg], integral term [rev/s] and refilled mass [kg],
            shape (num_times, 3).

        Raises
        ------
        PharmaPySpecificationError
            If no powder has been charged through ``Phases``.
        PharmaPyValueError
            If the time arguments or tolerances are invalid, or the hopper
            runs empty before the end time.
        RuntimeError
            If the solver fails.

        Notes
        -----
        The final states, the time, whether a refill is running and the
        screw speed it holds become the initial conditions of the next call,
        so a held screw speed outlasts a change of the setpoint. Invalid
        arguments, an empty hopper and a solver failure raise before
        anything is published, so the feeder is left as it was. A zero
        duration reports the current state without integrating.

        The solver stops and restarts where a refill starts or stops. The
        states are continuous there and the hopper mass changes slope; with
        ``runtime`` those times are among the reported ones.
        """
        if self._Phases is None:
            raise PharmaPySpecificationError(
                'LossInWeightFeeder has no powder: assign a SolidPhase to '
                "'Phases' before solving.")

        report_times, final_time = self._solve_times(runtime, time_grid)
        rtol = _require_finite('rtol', rtol)  # [-]
        atol = _require_finite('atol', atol)  # [kg], [rev/s], [kg]

        segment_start = self.elapsed_time  # [s]
        segment_states = np.array(
            [self.Solid_1.mass, self.integral_term,
             self.refilled_mass])  # [kg], [rev/s], [kg]
        refilling = self._refill_mode(segment_states[0], self.refilling)
        held = self._held_speed(refilling, self.held_screw_speed,
                                segment_states)  # [rev/s] or None
        if held is not None:
            segment_states[1] = self._tracking_integral(
                segment_states[0], held)  # [rev/s]

        if final_time == segment_start:
            times = [np.array([segment_start])]  # [s]
            rows = [segment_states[np.newaxis, :]]
        else:
            times, rows = [], []

        remaining = report_times  # [s], not yet reported
        while segment_start < final_time:
            solution = solve_ivp(
                self.unit_model, (segment_start, final_time), segment_states,
                method=SOLVER_METHOD, t_eval=remaining,
                events=self._switch_events(refilling),
                args=(refilling, held), rtol=rtol, atol=atol)

            if solution.status == -1:
                raise RuntimeError(
                    'The feeder integration failed: ' + solution.message)
            if solution.t_events[0].size > 0:
                raise PharmaPyValueError(
                    f'The hopper runs empty at {solution.t_events[0][0]:g} s,'
                    f' before the end of the solve at {final_time:g} s. '
                    'Charge more powder, lower the mass-flow setpoint, '
                    'shorten the run or refill the hopper faster.')

            # solve_ivp returns empty lists, not arrays, for a segment
            # that holds none of the reporting times.
            segment_times = np.asarray(solution.t, dtype=float)  # [s]
            segment_rows = np.asarray(solution.y, dtype=float).reshape(
                segment_states.size, -1).T  # [kg], [rev/s], [kg]
            if held is not None:
                # The integral term follows the hopper mass.
                segment_rows[:, 1] = self._tracking_integral(
                    segment_rows[:, 0], held)  # [rev/s]

            # Without reporting times, a segment starts with the row that
            # ended the one before it.
            repeated = 1 if remaining is None and times else 0
            times.append(segment_times[repeated:])
            rows.append(segment_rows[repeated:])

            if solution.status == 0:
                break

            # A refill started or stopped: restart from that state.
            segment_start = float(solution.t_events[1][0])  # [s]
            segment_states = solution.y_events[1][0]  # [kg], [rev/s], [kg]
            if held is not None:
                segment_states[1] = self._tracking_integral(
                    segment_states[0], held)  # [rev/s]
            refilling = not refilling
            held = self._held_speed(refilling, None, segment_states)
            if remaining is not None:
                remaining = remaining[remaining > segment_start]  # [s]

        time = np.concatenate(times)  # [s]
        states = np.concatenate(rows)  # [kg], [rev/s], [kg]

        self.retrieve_results(time, states)
        self.refilling = refilling
        self.held_screw_speed = held

        return time, states

    def retrieve_results(self, time: np.ndarray, states: np.ndarray) -> None:
        """Publish a solved segment and commit its final state.

        Parameters
        ----------
        time : numpy.ndarray
            Reported times [s], shape (num_times,).
        states : numpy.ndarray
            Hopper mass [kg], integral term [rev/s] and refilled mass [kg],
            shape (num_times, 3).

        Notes
        -----
        ``result`` and ``outputs`` hold the profiles of this solve: the
        three states, the feed factor [kg/rev], the screw speed [rev/s] and
        the mass flow [kg/s]. The refilled mass counts from the first solve
        of the feeder. The hopper powder takes the final mass, and
        ``Outlet`` is a ``SolidStream`` with the final mass flow and the
        composition, temperature and pressure of the charge; its volume
        flow [m**3/s] is the mass flow over the solid density. A size
        distribution of the charge [#/um] is scaled to the mass left in the
        hopper and carried to the outlet as a number rate [#/um/s] with the
        same shape. ``Outlet`` also carries the mass-flow and composition
        profiles of this solve, see ``_attach_outlet_profile``. ``Inlet``
        becomes the powder that refills have added.
        """
        mass = states[:, 0]  # [kg]
        integral_term = states[:, 1]  # [rev/s]
        refilled_mass = states[:, 2]  # [kg]
        feed_factor, screw_speed, mass_flow = self._delivery(
            mass, integral_term)  # [kg/rev], [rev/s], [kg/s]

        profiles = {'time': time, 'mass': mass,
                    'integral_term': integral_term,
                    'refilled_mass': refilled_mass,
                    'feed_factor': feed_factor, 'screw_speed': screw_speed,
                    'mass_flow': mass_flow}
        self.result = DynamicResult(self.states_di, self.fstates_di,
                                    **profiles)
        self.outputs = profiles

        powder = self.Solid_1
        final_mass = float(mass[-1])  # [kg]
        final_flow = float(mass_flow[-1])  # [kg/s]
        size_distribution = {}
        if hasattr(powder, 'distrib'):
            # The number density [#/um] scales with the mass it describes:
            # by the mass left in the hopper, and by the mass flow [kg/s]
            # for the number rate [#/um/s] of the outlet, from which the
            # stream derives its mass flow.
            per_mass = powder.distrib / powder.mass  # [#/um/kg]
            powder.updatePhase(distrib=per_mass * final_mass,
                               mass=final_mass)
            size_distribution = {'distrib': per_mass * final_flow,
                                 'x_distrib': powder.x_distrib,
                                 'kv': powder.kv}
            final_flow = 0.0  # [kg/s], derived from the number rate
        else:
            powder.updatePhase(mass=final_mass)

        self.integral_term = float(integral_term[-1])  # [rev/s]
        self.refilled_mass = float(refilled_mass[-1])  # [kg]
        self.elapsed_time = float(time[-1])  # [s]

        self.Outlet = SolidStream(
            powder.path_data, temp=powder.temp, pres=powder.pres,
            mass_flow=final_flow, mass_frac=powder.mass_frac.copy(),
            temp_ref=powder.temp_ref, **size_distribution)
        if not hasattr(self.Outlet, 'vol'):
            # A stream built from its composition gains a volume flow with
            # its mass flow, which the stream table reads.
            self.Outlet.updatePhase(mass_flow=final_flow)
        _attach_outlet_profile(
            self.Outlet, time, mass_flow,
            np.tile(self.Outlet.mass_frac, (time.size, 1)))

        if self.refilled_mass > 0:
            refill = SolidPhase(
                powder.path_data, temp=powder.temp, temp_ref=powder.temp_ref,
                pres=powder.pres, mass=self.refilled_mass,
                mass_frac=powder.mass_frac.copy())
            # SimulationExec takes an inlet without an upstream unit as a
            # raw material; SolidPhase does not define the attribute.
            refill.y_upstream = None
            self._refill_powder = refill
