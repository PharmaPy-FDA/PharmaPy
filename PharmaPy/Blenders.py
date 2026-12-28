"""Continuous powder blenders.

A continuous blender is modelled as a chain of well-mixed compartments along
its axis. Each species leaves a compartment towards the outlet at a forward
rate and towards the inlet at a backward rate, both in [1/s] and both linear
in the blender speed [rev/s].
"""

from typing import Optional, Sequence, Tuple, Union

import numpy as np
from scipy.integrate import solve_ivp

from PharmaPy.Errors import (PharmaPyNonImplementedError,
                             PharmaPySpecificationError, PharmaPyTypeError,
                             PharmaPyValueError)
from PharmaPy.Feeders import (SOLVER_METHOD, SOLVER_RTOL,
                              _attach_outlet_profile, _require_finite,
                              _resolve_solve_times)
from PharmaPy.Phases import eps as ZERO_SENTINEL
from PharmaPy.Results import DynamicResult
from PharmaPy.Streams import SolidStream

# Default absolute tolerance of the compartment masses [kg]. Design choice:
# a compartment of a blender fed at 1 kg/h holds about 1e-4 kg of that
# powder, so this is far below the masses of interest and the relative
# tolerance governs.
SOLVER_ATOL = 1e-12

# Holdups that a blender can start its first solve with.
INITIAL_HOLDUPS = ('empty', 'steady_state')


def _rate_values(name: str, values: Union[float, Sequence[float]]
                 ) -> np.ndarray:
    """Return rate parameters as a float array after checking them.

    Parameters
    ----------
    name : str
        Parameter name used in the error message.
    values : float or sequence of float
        One value, or one per species, in the unit of the parameter.

    Returns
    -------
    numpy.ndarray
        The values, in the unit of the parameter, shape () or
        (num_species,).

    Raises
    ------
    PharmaPyValueError
        If the values are not finite real numbers, or have more than one
        dimension or no entry.
    """
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        array = np.array(np.nan)

    if array.ndim > 1 or array.size == 0 or not np.all(np.isfinite(array)):
        raise PharmaPyValueError(
            f"'{name}' must be a finite number or a one-dimensional "
            f'sequence of finite numbers, one per species; got {values!r}.')

    return array


def _present_fractions(mass_frac: np.ndarray,
                       mass_flow: Optional[Union[float, np.ndarray]] = None
                       ) -> np.ndarray:
    """Read the mass fractions of a powder with its absent species at zero.

    Parameters
    ----------
    mass_frac : numpy.ndarray
        Mass fractions as a phase stores them [-], species on the last
        axis.
    mass_flow : float or numpy.ndarray, optional
        Total flow [kg/s] per row, scalar for a constant inlet. If omitted,
        require a composition for every row.

    Returns
    -------
    numpy.ndarray
        The mass fractions [-], same shape, with zero for every entry at
        or below the zero sentinel.

    Raises
    ------
    PharmaPyValueError
        If fractions are negative or nonfinite, or do not sum to one
        within roundoff for powder in motion.

    Notes
    -----
    A phase stores an absent species at the sentinel ``PharmaPy.Phases.eps``
    instead of zero. Fed at that fraction, the species would be carried as
    a trace that the different rates of the species move away from the
    sentinel, and the outlet stream would then ask for its solid density.
    """
    if not np.all(np.isfinite(mass_frac)) or np.any(mass_frac < 0):
        raise PharmaPyValueError(
            "Inlet 'mass_frac' must be finite and nonnegative.")
    fractions = np.where(mass_frac <= ZERO_SENTINEL, 0.0, mass_frac)  # [-]
    # Allow one machine epsilon per species for summation and one for
    # dropping each possible sentinel. Never rescale a bad composition.
    tolerance = 2 * fractions.shape[-1] * ZERO_SENTINEL  # [-]
    flowing = True if mass_flow is None else mass_flow > 0
    if np.any(flowing & (np.abs(fractions.sum(axis=-1) - 1) > tolerance)):
        raise PharmaPyValueError(
            "Inlet 'mass_frac' must sum to one at every positive mass flow.")
    return fractions


def _constant_species_flow(stream: SolidStream, num_species: int) -> np.ndarray:
    """Validate a constant inlet at assignment and again at each solve.

    Parameters
    ----------
    stream : SolidStream
        Mutable inlet without a transfer profile.
    num_species : int
        Number of blender species [-].

    Returns
    -------
    numpy.ndarray
        Species flows [kg/s], shape (num_species,).

    Raises
    ------
    PharmaPyValueError
        If the flow or composition is invalid.
    """
    flow = _require_finite('mass_flow of an inlet', stream.mass_flow,
                           strict=False)  # [kg/s]
    fractions = np.asarray(stream.mass_frac, dtype=float)  # [-]
    if fractions.shape != (num_species,):
        raise PharmaPyValueError(
            f"Inlet 'mass_frac' must have shape ({num_species},).")
    return flow * _present_fractions(fractions, flow)


def _species_flow_profile(stream: SolidStream, num_species: int
                          ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Read the species flows that an inlet carries as profiles.

    Parameters
    ----------
    stream : SolidStream
        Inlet stream.
    num_species : int
        Number of species of the stream [-].

    Returns
    -------
    tuple of numpy.ndarray or None
        Sample times [s], shape (num_samples,), and the mass flow of each
        species at those times [kg/s], shape (num_samples, num_species):
        the mass flow times the mass fractions of each sample, with the
        absent species at zero (see ``_present_fractions``). None for a
        stream without ``time_upstream``, which feeds at its constant mass
        flow.

    Raises
    ------
    PharmaPyValueError
        If ``y_inlet`` lacks ``'mass_flow'`` or ``'mass_frac'``, their
        shapes are not (num_samples,) and (num_samples, num_species), the
        times are empty or not strictly increasing, a value is not finite
        or is negative, or a flowing composition does not sum to one.
    """
    sample_times = getattr(stream, 'time_upstream', None)
    if sample_times is None:
        return None

    profiles = getattr(stream, 'y_inlet', None)
    try:
        times = np.atleast_1d(np.asarray(sample_times, dtype=float))  # [s]
        mass_flow = np.atleast_1d(
            np.asarray(profiles['mass_flow'], dtype=float))  # [kg/s]
        mass_frac = np.atleast_2d(
            np.asarray(profiles['mass_frac'], dtype=float))  # [-]
    except (TypeError, KeyError, ValueError):
        times = mass_flow = mass_frac = np.array(np.nan)

    valid = (times.ndim == 1 and times.size > 0
             and mass_flow.shape == times.shape
             and mass_frac.shape == (times.size, num_species)
             and bool(np.all(np.isfinite(times)))
             and bool(np.all(np.diff(times) > 0))
             and bool(np.all(np.isfinite(mass_flow)))
             and bool(np.all(mass_flow >= 0))
             and bool(np.all(np.isfinite(mass_frac)))
             and bool(np.all(mass_frac >= 0)))
    if not valid:
        raise PharmaPyValueError(
            "An inlet with 'time_upstream' must carry in 'y_inlet' a "
            "'mass_flow' [kg/s] of shape (num_samples,) and a 'mass_frac' "
            f'[-] of shape (num_samples, {num_species}), finite and not '
            'negative, at one or more finite, strictly increasing times [s].')

    return times, mass_flow[:, np.newaxis] * _present_fractions(
        mass_frac, mass_flow)


class AxialRate:
    """Rate at which powder leaves a blender compartment along the axis.

    The rate is linear in the blender speed::

        rate = speed_coefficient * blender_speed + constant

    with the rate in [1/s], the mass that leaves per unit of mass held and
    of time, and the blender speed in [rev/s]. This is the form of Eqs. A19
    and A20 of Su et al. (2017, J. Pharm. Innov. 12:327-346), who fitted
    both parameters for each powder of a Gericke GCM-500 blender, and of
    Eqs. B.2 and B.3 of Shahab et al. (2026, Comput. Chem. Eng.
    209:109593). A coefficient quoted in [1/(s rpm)] is multiplied by
    60 s/min to give [1/rev].

    Parameters
    ----------
    speed_coefficient : float or sequence of float
        Rate per unit of blender speed [1/rev]: one value for all species,
        or one per species in database order, shape (num_species,).
    constant : float or sequence of float, optional
        Rate at zero blender speed [1/s], with the same two options.
        Default zero.

    Raises
    ------
    PharmaPyValueError
        If a parameter is not finite, has more than one dimension, or the
        two are sequences of different lengths.
    """

    def __init__(self, speed_coefficient: Union[float, Sequence[float]],
                 constant: Union[float, Sequence[float]] = 0.0) -> None:
        coefficient = _rate_values('speed_coefficient',
                                   speed_coefficient)  # [1/rev]
        offset = _rate_values('constant', constant)  # [1/s]
        if coefficient.ndim == 1 and offset.ndim == 1 \
                and coefficient.size != offset.size:
            raise PharmaPyValueError(
                "'speed_coefficient' and 'constant' give one value per "
                f'species, but have {coefficient.size} and {offset.size} '
                'entries.')

        self.speed_coefficient = coefficient
        self.constant = offset

    def __call__(self, blender_speed: float) -> np.ndarray:
        """Evaluate the rate at a blender speed.

        Parameters
        ----------
        blender_speed : float
            Blender speed [rev/s].

        Returns
        -------
        numpy.ndarray
            Rate [1/s], shape () for one value for all species or
            (num_species,) for one per species.
        """
        return self.speed_coefficient * blender_speed + self.constant


class ContinuousBlender:
    """Continuous powder blender as a chain of well-mixed compartments.

    ``num_compartments`` equal compartments follow one another along the
    blender axis. Powder enters the first and leaves from the last. For
    each species, with ``m_i`` its mass in compartment ``i`` [kg]::

        dm_1/dt = F_in - F_f * m_1 + F_b * m_2
        dm_i/dt = F_f * (m_{i-1} - m_i) + F_b * (m_{i+1} - m_i)
        dm_N/dt = F_f * m_{N-1} - (F_f + F_b) * m_N
        F_out = F_f * m_N

    with ``F_f`` and ``F_b`` the forward and backward rates of the species
    [1/s], ``F_in`` its feed [kg/s], the sum over the inlets, and ``F_out``
    its outlet flow [kg/s]. With one compartment the balance is
    ``dm_1/dt = F_in - F_f * m_1``.

    This is the compartment model of Su et al. (2017, J. Pharm. Innov.
    12:327-346, Eq. A18), used in Appendix B of Shahab et al. (2026,
    Comput. Chem. Eng. 209:109593), without its radial direction. With the
    feed spread evenly over the radial compartments, as in the
    implementation behind Shahab et al., the radial compartments of an
    axial position stay equal, and their sum follows the equations above.
    The boundary terms are those of that implementation; the two papers
    print the interior balance only.

    Assumptions: the species move independently, each at its own rates, so
    the holdup can differ in composition from the flow, and a blender that
    starts empty first discharges the species that moves fastest; there is
    no energy balance, so the inlets share one temperature and pressure,
    which the outlet takes; and the powders carry no size distribution.

    An inlet feeds at its constant mass flow, unless it carries the
    profiles that a solved unit attaches to its outlet (``time_upstream``
    and ``y_inlet``). The species flows of such an inlet [kg/s] are
    interpolated linearly between its samples and held after the last one,
    and the integration is restarted at every sample, so that a
    disturbance between two samples cannot be stepped over.

    Parameters
    ----------
    num_compartments : int
        Number of compartments along the axis [-], at least one.
    forward_rate : AxialRate
        Rate towards the outlet [1/s], positive at the blender speed for
        every species.
    backward_rate : AxialRate
        Rate towards the inlet [1/s], zero or positive at the blender speed
        for every species.
    blender_speed : float
        Blender speed [rev/s], zero or positive. It can be reassigned
        between solves.
    initial_holdup : str, optional
        Holdup at the start of the first solve: ``'empty'``, as in Shahab
        et al. (2026), or ``'steady_state'``, the holdup that the feed and
        the blender speed at the start of that solve would keep unchanged.
        A feed that changes afterwards, such as the start-up of a feeder,
        still passes through the blender.

    Attributes
    ----------
    compartment_mass : numpy.ndarray or None
        Mass of each species in each compartment [kg], shape
        (num_compartments, num_species), from the inlet end to the outlet
        end. None until ``Inlets`` is assigned, then zero until the first
        solve, which replaces it.
    elapsed_time : float
        Time the blender has been solved for [s].

    Raises
    ------
    PharmaPyTypeError
        If a rate is not an ``AxialRate``.
    PharmaPyValueError
        If ``num_compartments`` is not a positive integer,
        ``blender_speed`` is not finite or is negative, or
        ``initial_holdup`` is not one of the two choices.
    """

    def __init__(self, num_compartments: int, forward_rate: AxialRate,
                 backward_rate: AxialRate, blender_speed: float,
                 initial_holdup: str = 'empty') -> None:
        is_count = isinstance(num_compartments, (int, np.integer)) \
            and not isinstance(num_compartments, bool)
        if not is_count or num_compartments < 1:
            raise PharmaPyValueError(
                "'num_compartments' must be an integer of at least 1; got "
                f'{num_compartments!r}.')
        for name, rate in (('forward_rate', forward_rate),
                           ('backward_rate', backward_rate)):
            if not isinstance(rate, AxialRate):
                raise PharmaPyTypeError(
                    f"'{name}' must be an AxialRate; got "
                    f'{type(rate).__name__}.')

        if initial_holdup not in INITIAL_HOLDUPS:
            raise PharmaPyValueError(
                f"'initial_holdup' must be one of {INITIAL_HOLDUPS}; got "
                f'{initial_holdup!r}.')

        self.num_compartments = int(num_compartments)  # [-]
        self.forward_rate = forward_rate
        self.backward_rate = backward_rate
        self.blender_speed = blender_speed
        self.initial_holdup = initial_holdup

        self.compartment_mass = None  # [kg]
        self.elapsed_time = 0.0  # [s]
        self._Inlets = None
        self._solved = False

    @property
    def blender_speed(self) -> float:
        """Blender speed [rev/s]."""
        return self._blender_speed

    @blender_speed.setter
    def blender_speed(self, speed: float) -> None:
        """Set the blender speed.

        Parameters
        ----------
        speed : float
            Blender speed [rev/s], zero or positive.

        Raises
        ------
        PharmaPyValueError
            If the speed is not finite or is negative.
        """
        self._blender_speed = _require_finite(
            'blender_speed', speed, strict=False)  # [rev/s]

    @property
    def Inlets(self) -> Optional[list]:
        """Powder streams that feed the first compartment, or None."""
        return self._Inlets

    @Inlets.setter
    def Inlets(self, inlets: Union[SolidStream, Sequence[SolidStream]]
               ) -> None:
        """Assign the powder streams that feed the blender.

        Parameters
        ----------
        inlets : SolidStream or sequence of SolidStream
            One or more powder streams on the same property database, with
            mass flows [kg/s] of zero or more. The outlet of a solved
            feeder or blender is read from the profiles it carries instead
            of its final mass flow and composition.

        Raises
        ------
        PharmaPyTypeError
            If an inlet is not a ``SolidStream``.
        PharmaPyValueError
            If no inlet is given, the inlets do not share their species, a
            mass flow or composition is invalid, the profiles of an
            inlet are malformed, or a rate has one value per species for
            another number of species.
        PharmaPyNonImplementedError
            If the inlets differ in temperature or pressure, because the
            blender has no energy balance, or an inlet carries a size
            distribution, which the blender does not transport.

        Notes
        -----
        The first assignment starts the blender empty. A later one keeps
        the holdup, so that the feeds can change between solves, and must
        keep the species.
        """
        streams = list(inlets) if isinstance(inlets, (list, tuple)) \
            else [inlets]
        if not streams:
            raise PharmaPyValueError(
                "'Inlets' needs at least one SolidStream.")
        for stream in streams:
            if not isinstance(stream, SolidStream):
                raise PharmaPyTypeError(
                    "'Inlets' takes SolidStream objects; got "
                    f'{type(stream).__name__}.')

        first = streams[0]
        species = list(first.name_species)
        for stream in streams:
            if list(stream.name_species) != species:
                raise PharmaPyValueError(
                    'The inlets of a blender must share their species, in '
                    f'the same order; got {species} and '
                    f'{list(stream.name_species)}.')
            if stream.temp != first.temp or stream.pres != first.pres:
                raise PharmaPyNonImplementedError(
                    'ContinuousBlender has no energy balance: its inlets '
                    'must share one temperature and pressure; got '
                    f'{first.temp:g} K, {first.pres:g} Pa and '
                    f'{stream.temp:g} K, {stream.pres:g} Pa.')
            if hasattr(stream, 'distrib'):
                raise PharmaPyNonImplementedError(
                    'ContinuousBlender does not transport a particle size '
                    'distribution: give inlets without one.')
            if _species_flow_profile(stream, len(species)) is None:
                _constant_species_flow(stream, len(species))
            else:
                _require_finite('mass_flow of an inlet', stream.mass_flow,
                                strict=False)

        if self._Inlets is not None and species != self.name_species:
            raise PharmaPyValueError(
                'The new inlets must keep the species of the blender '
                f'holdup, {self.name_species}; got {species}.')

        previous = self._Inlets, getattr(self, 'name_species', None)
        self._Inlets = streams
        self.name_species = species
        try:
            self._rates()
        except PharmaPyValueError:
            self._Inlets, name_species = previous
            if name_species is None:
                del self.name_species
            else:
                self.name_species = name_species
            raise

        if self.compartment_mass is None:
            self.compartment_mass = np.zeros(
                (self.num_compartments, len(species)))  # [kg]
        self.nomenclature()

    def nomenclature(self) -> None:
        """Declare the states and the quantities derived from them.

        Notes
        -----
        The differential states are the masses of each species in each
        compartment [kg]. The holdup of each species [kg], the outlet mass
        flow [kg/s] and the outlet mass fractions [-] are functions of
        them.
        """
        species = self.name_species
        self.states_di = {
            'compartment_mass': {'type': 'diff', 'dim': len(species),
                                 'index': species, 'units': 'kg'}}
        self.fstates_di = {
            'holdup': {'type': 'alg', 'dim': len(species), 'index': species,
                       'units': 'kg'},
            'mass_flow': {'type': 'alg', 'dim': 1, 'units': 'kg/s'},
            'mass_frac': {'type': 'alg', 'dim': len(species),
                          'index': species, 'units': ''}}

        self.name_states = list(self.states_di)
        self.dim_states = [self.num_compartments * len(species)]

    def _rates(self) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate the forward and backward rates of every species.

        Returns
        -------
        forward : numpy.ndarray
            Rate towards the outlet [1/s], shape (num_species,).
        backward : numpy.ndarray
            Rate towards the inlet [1/s], shape (num_species,).

        Raises
        ------
        PharmaPyValueError
            If a rate has one value per species for another number of
            species, a forward rate is not positive, or a backward rate is
            negative at the blender speed.
        """
        num_species = len(self.name_species)
        rates = []
        for name, law, strict in (('forward_rate', self.forward_rate, True),
                                  ('backward_rate', self.backward_rate,
                                   False)):
            values = np.asarray(law(self.blender_speed))  # [1/s]
            if values.ndim == 1 and values.size != num_species:
                raise PharmaPyValueError(
                    f"'{name}' has {values.size} values, but the inlets "
                    f'have {num_species} species: {self.name_species}.')
            values = np.broadcast_to(values, (num_species,)).astype(float)
            in_range = values > 0 if strict else values >= 0
            if not np.all(in_range):
                bound = 'positive' if strict else 'zero or positive'
                raise PharmaPyValueError(
                    f"'{name}' must be {bound} for every species at the "
                    f'blender speed of {self.blender_speed:g} rev/s; got '
                    f'{values.tolist()} 1/s for {self.name_species}.')
            rates.append(values)

        return rates[0], rates[1]

    def _feeds(self) -> Tuple[np.ndarray, list]:
        """Collect the constant and the sampled species feeds of the inlets.

        Returns
        -------
        constant : numpy.ndarray
            Sum of the species feeds of the inlets without profiles [kg/s],
            shape (num_species,), with the absent species of each inlet at
            zero (see ``_present_fractions``).
        sampled : list of tuple of numpy.ndarray
            For each inlet with profiles, its sample times [s], shape
            (num_samples,), and species flows [kg/s], shape
            (num_samples, num_species).

        Raises
        ------
        PharmaPyValueError
            If a flow, composition or profile is invalid.
        """
        num_species = len(self.name_species)
        constant = np.zeros(num_species)  # [kg/s]
        sampled = []
        for stream in self._Inlets:
            profile = _species_flow_profile(stream, num_species)
            if profile is None:
                constant += _constant_species_flow(stream, num_species)
            else:
                sampled.append(profile)

        return constant, sampled

    @staticmethod
    def _feed_at(times: np.ndarray, constant: np.ndarray, sampled: list
                 ) -> np.ndarray:
        """Evaluate the feed of each species at given times.

        Parameters
        ----------
        times : numpy.ndarray
            Times [s], shape (num_times,), none before the first sample of
            a sampled feed.
        constant : numpy.ndarray
            Constant feed of each species [kg/s], shape (num_species,).
        sampled : list of tuple of numpy.ndarray
            Sample times [s] and species flows [kg/s] of the inlets with
            profiles, from ``_feeds``.

        Returns
        -------
        numpy.ndarray
            Feed of each species [kg/s], shape (num_times, num_species):
            the constant feed plus the sampled ones, interpolated linearly
            between their samples and held after the last one.
        """
        feed = np.tile(constant, (times.size, 1))  # [kg/s]
        for sample_times, species_flow in sampled:
            for species in range(constant.size):
                feed[:, species] += np.interp(times, sample_times,
                                              species_flow[:, species])

        return feed

    def unit_model(self, time: float, states: np.ndarray,
                   forward: np.ndarray, backward: np.ndarray,
                   feed: np.ndarray,
                   feed_slope: Union[float, np.ndarray] = 0.0,
                   feed_time: float = 0.0) -> np.ndarray:
        """Evaluate the species balances of the compartments.

        Parameters
        ----------
        time : float
            Time [s]. The model depends on it only through a feed that
            changes in time.
        states : numpy.ndarray
            Mass of each species in each compartment [kg], compartment by
            compartment from the inlet end, shape
            (num_compartments * num_species,).
        forward : numpy.ndarray
            Rate towards the outlet [1/s], shape (num_species,).
        backward : numpy.ndarray
            Rate towards the inlet [1/s], shape (num_species,).
        feed : numpy.ndarray
            Feed of each species to the first compartment at ``feed_time``
            [kg/s], shape (num_species,).
        feed_slope : float or numpy.ndarray, optional
            Rate of change of the feed of each species [kg/s**2], shape
            (num_species,). Zero for a constant feed.
        feed_time : float, optional
            Time at which the feed equals ``feed`` [s].

        Returns
        -------
        numpy.ndarray
            Rate of change of the masses [kg/s], in the order of
            ``states``.
        """
        mass = states.reshape(self.num_compartments, -1)  # [kg]
        rate = -forward * mass  # [kg/s]
        rate[1:] += forward * mass[:-1] - backward * mass[1:]
        rate[:-1] += backward * mass[1:]
        rate[0] += feed + feed_slope * (time - feed_time)

        return rate.ravel()

    def _jacobian(self, forward: np.ndarray, backward: np.ndarray
                  ) -> np.ndarray:
        """Build the constant Jacobian of ``unit_model``.

        Parameters
        ----------
        forward : numpy.ndarray
            Rate towards the outlet [1/s], shape (num_species,).
        backward : numpy.ndarray
            Rate towards the inlet [1/s], shape (num_species,).

        Returns
        -------
        numpy.ndarray
            Derivative of each rate of change with respect to each mass
            [1/s], square, in the order of the states of ``unit_model``.
        """
        num_species = forward.size
        size = self.num_compartments * num_species
        jacobian = np.zeros((size, size))  # [1/s]
        for compartment in range(self.num_compartments):
            for species in range(num_species):
                row = compartment * num_species + species
                jacobian[row, row] = -forward[species]
                if compartment > 0:
                    jacobian[row, row] -= backward[species]
                    jacobian[row, row - num_species] = forward[species]
                if compartment < self.num_compartments - 1:
                    jacobian[row, row + num_species] = backward[species]

        return jacobian

    def _steady_holdup(self, forward: np.ndarray, backward: np.ndarray,
                       feed: np.ndarray) -> np.ndarray:
        """Find the holdup that a constant feed keeps unchanged.

        Parameters
        ----------
        forward : numpy.ndarray
            Rate towards the outlet [1/s], shape (num_species,).
        backward : numpy.ndarray
            Rate towards the inlet [1/s], shape (num_species,).
        feed : numpy.ndarray
            Feed of each species [kg/s], shape (num_species,).

        Returns
        -------
        numpy.ndarray
            Masses [kg] at which ``unit_model`` is zero, in the order of
            its states. The balances are linear, ``J m + f = 0`` with
            ``J`` their Jacobian and ``f`` the feed of the first
            compartment, and ``J`` is not singular because the forward
            rates are positive.
        """
        jacobian = self._jacobian(forward, backward)  # [1/s]
        source = np.zeros(jacobian.shape[0])  # [kg/s]
        source[:feed.size] = feed

        return np.linalg.solve(jacobian, -source)

    def solve_unit(self, runtime: Optional[float] = None,
                   time_grid: Optional[Sequence[float]] = None,
                   rtol: float = SOLVER_RTOL, atol: float = SOLVER_ATOL
                   ) -> Tuple[np.ndarray, np.ndarray]:
        """Integrate the blender from its current holdup.

        Parameters
        ----------
        runtime : float, optional
            Duration of the solve [s], zero or positive. The solver chooses
            the reported times.
        time_grid : sequence of float, optional
            Times to report [s], strictly increasing, on the time axis of
            the blender, which starts at zero and continues over
            consecutive solves. The solve runs from the elapsed time and
            ends at the last one. Give ``runtime`` or ``time_grid``.
        rtol : float, optional
            Relative tolerance of the compartment masses [-].
        atol : float, optional
            Absolute tolerance of the compartment masses [kg].

        Returns
        -------
        time : numpy.ndarray
            Reported times [s], shape (num_times,).
        states : numpy.ndarray
            Mass of each species in each compartment [kg], shape
            (num_times, num_compartments, num_species).

        Raises
        ------
        PharmaPySpecificationError
            If no stream has been assigned to ``Inlets``, the profiles of
            an inlet start after the elapsed time of the blender, or the
            blender is empty and its inlets carry no flow during the solve,
            so that there is nothing to blend.
        PharmaPyValueError
            If the time arguments or tolerances are invalid, a rate is out
            of range at the blender speed, or an inlet flow, composition
            or profile is invalid.
        RuntimeError
            If the solver fails or a mass falls below minus ``atol``.

        Notes
        -----
        The final holdup and time become the initial conditions of the next
        call. Invalid arguments and a solver failure raise before anything
        is published, so the blender is left as it was. A zero duration
        reports the current state without integrating. With
        ``initial_holdup='steady_state'`` the first solve starts from the
        steady holdup of the feed at its start.

        The blender and the units that feed it share one time axis: an
        inlet with profiles is read at the times of the blender, and after
        its last sample it keeps that sample. The integration is restarted
        at every sample inside the solve, between which the feed is linear
        in time. With ``runtime`` the reported times therefore include
        those samples.
        """
        if self._Inlets is None:
            raise PharmaPySpecificationError(
                'ContinuousBlender has no feed: assign one or more '
                "SolidStream objects to 'Inlets' before solving.")

        report_times, final_time = _resolve_solve_times(
            self.elapsed_time, runtime, time_grid, 'blender')
        rtol = _require_finite('rtol', rtol)  # [-]
        atol = _require_finite('atol', atol)  # [kg]
        forward, backward = self._rates()  # [1/s]
        constant, sampled = self._feeds()  # [kg/s]
        start_time = self.elapsed_time  # [s]
        for sample_times, _ in sampled:
            if sample_times[0] > start_time:
                raise PharmaPySpecificationError(
                    f'The profiles of an inlet start at {sample_times[0]:g} '
                    's, after the elapsed time of the blender '
                    f'({start_time:g} s), so its feed until then is '
                    'unknown. Solve the blender on the time axis of the '
                    'units that feed it.')

        # The feed is linear in time between two consecutive breaks.
        inside = [sample_times[(sample_times > start_time)
                               & (sample_times < final_time)]
                  for sample_times, _ in sampled]
        breaks = np.unique(np.concatenate(
            [[start_time, final_time]] + inside))  # [s]
        feeds = self._feed_at(breaks, constant, sampled)  # [kg/s]
        initial = self.compartment_mass.ravel()  # [kg]
        if self.initial_holdup == 'steady_state' and not self._solved:
            initial = self._steady_holdup(forward, backward, feeds[0])
        if not np.any(feeds) and not np.any(initial):
            raise PharmaPySpecificationError(
                'ContinuousBlender is empty and its inlets carry no flow: '
                'there is nothing to blend.')

        if final_time == start_time:
            time = np.array([final_time])  # [s]
            states = initial[np.newaxis].copy()  # [kg]
            fed = feeds[0]  # [kg/s], the composition is what is used
        else:
            time, states = self._integrate(
                breaks, feeds, initial, report_times, forward, backward,
                rtol, atol)
            # Once the entire inventory is below the mass resolution in
            # washout, dividing residuals would report a spurious blend.
            if not np.any(feeds):
                states[np.all(states <= atol, axis=1)] = 0.0
            # Trapezoids are exact for a feed that is linear between the
            # breaks.
            durations = np.diff(breaks)[:, np.newaxis]  # [s]
            fed = (0.5 * (feeds[1:] + feeds[:-1]) * durations).sum(
                axis=0)  # [kg]

        # During washout there may be no feed to define a composition
        # for zero-flow rows. The initial inventory is then nonempty.
        basis = fed if fed.sum() > 0 else initial.reshape(
            self.num_compartments, -1).sum(axis=0)  # [kg/s] or [kg]
        feed_frac = basis / basis.sum()  # [-]
        states = states.reshape(time.size, self.num_compartments, -1)
        self.retrieve_results(time, states, forward, feed_frac)

        return time, states

    def _integrate(self, breaks: np.ndarray, feeds: np.ndarray,
                   initial: np.ndarray, report_times: Optional[np.ndarray],
                   forward: np.ndarray, backward: np.ndarray, rtol: float,
                   atol: float) -> Tuple[np.ndarray, np.ndarray]:
        """Integrate the balances segment by segment between feed breaks.

        Parameters
        ----------
        breaks : numpy.ndarray
            Start of the solve, the feed samples inside it and its end [s],
            strictly increasing, shape (num_breaks,).
        feeds : numpy.ndarray
            Feed of each species at the breaks [kg/s], shape
            (num_breaks, num_species). It is linear in between.
        initial : numpy.ndarray
            Masses at the first break [kg], in the order of the states of
            ``unit_model``.
        report_times : numpy.ndarray or None
            Times to report [s], or None to report the times that the
            solver chooses.
        forward : numpy.ndarray
            Rate towards the outlet [1/s], shape (num_species,).
        backward : numpy.ndarray
            Rate towards the inlet [1/s], shape (num_species,).
        rtol : float
            Relative tolerance of the masses [-].
        atol : float
            Absolute tolerance of the masses [kg].

        Returns
        -------
        time : numpy.ndarray
            Reported times [s], shape (num_times,).
        states : numpy.ndarray
            Masses at those times [kg], shape (num_times, num_states).

        Raises
        ------
        RuntimeError
            If the solver fails or a mass falls below minus ``atol``.
        """
        jacobian = self._jacobian(forward, backward)  # [1/s]
        segment_states = initial  # [kg]
        times, rows = [], []
        for index in range(breaks.size - 1):
            begin, end = breaks[index], breaks[index + 1]  # [s]
            slope = (feeds[index + 1] - feeds[index]) / (end - begin)
            if report_times is None:
                segment_reports = None
            else:
                # A reporting time on a break belongs to the segment that
                # ends there, and the start of the solve to the first one.
                after = report_times >= begin if index == 0 \
                    else report_times > begin
                reported = report_times[after & (report_times <= end)]
                # The end is always evaluated, to start the next segment.
                segment_reports = np.union1d(reported, [end])  # [s]

            solution = solve_ivp(
                self.unit_model, (begin, end), segment_states,
                method=SOLVER_METHOD, t_eval=segment_reports,
                args=(forward, backward, feeds[index], slope, begin),
                jac=jacobian, rtol=rtol, atol=atol)
            if solution.status != 0:
                raise RuntimeError(
                    f'The blender integration failed between {begin:g} s '
                    f'and {end:g} s: {solution.message}')

            segment_rows = solution.y.T  # [kg]
            # Near zero the absolute tolerance sets the mass resolution.
            # Reject larger deficits before advancing to another segment.
            if np.any(segment_rows < -atol):
                raise RuntimeError(
                    'The blender integration produced a negative compartment '
                    f'mass of {segment_rows.min():g} kg beyond '
                    f'atol={atol:g} kg.')
            np.maximum(segment_rows, 0.0, out=segment_rows)
            segment_states = segment_rows[-1]
            if report_times is None:
                # A segment starts with the row that ended the one before.
                kept = slice(1 if times else 0, None)
            else:
                kept = slice(0, reported.size)
            times.append(solution.t[kept])
            rows.append(segment_rows[kept])

        return np.concatenate(times), np.concatenate(rows)

    def retrieve_results(self, time: np.ndarray, states: np.ndarray,
                         forward: np.ndarray, feed_frac: np.ndarray) -> None:
        """Publish the profiles, the final holdup and the outlet stream.

        Parameters
        ----------
        time : numpy.ndarray
            Reported times [s], shape (num_times,).
        states : numpy.ndarray
            Mass of each species in each compartment [kg], shape
            (num_times, num_compartments, num_species).
        forward : numpy.ndarray
            Rate towards the outlet used in the solve [1/s], shape
            (num_species,).
        feed_frac : numpy.ndarray
            Mass fractions of the powder fed during the solve, or of the
            initial inventory if none was fed [-], shape (num_species,).

        Notes
        -----
        ``result`` holds ``time`` [s], ``compartment_mass`` [kg] with shape
        (num_times, num_compartments, num_species), the ``holdup`` of each
        species in the blender [kg], the outlet ``mass_flow`` [kg/s] and
        the outlet ``mass_frac`` [-], the last three with time on the first
        axis and species on the last. ``Outlet`` is a ``SolidStream`` with
        the final mass flow and mass fractions and the temperature and
        pressure of the inlets. It also carries the mass-flow and
        composition profiles of this solve, see
        ``PharmaPy.Feeders._attach_outlet_profile``.

        A stream without flow has no composition. Where the outlet flow is
        zero, as at the start of an empty blender, ``mass_frac`` is the
        composition of the powder fed during the solve, so that the profile
        is defined. During washout the initial inventory supplies this
        composition instead.
        """
        species_flow = forward * states[:, -1, :]  # [kg/s]
        mass_flow = species_flow.sum(axis=1)  # [kg/s]
        flowing = mass_flow > 0
        mass_frac = np.where(
            flowing[:, np.newaxis],
            species_flow / np.where(flowing, mass_flow, 1.0)[:, np.newaxis],
            feed_frac)  # [-]

        profiles = {'time': time, 'compartment_mass': states,
                    'holdup': states.sum(axis=1), 'mass_flow': mass_flow,
                    'mass_frac': mass_frac}
        first = self._Inlets[0]
        final_flow = float(mass_flow[-1])  # [kg/s]
        outlet = SolidStream(
            first.path_data, temp=first.temp, pres=first.pres,
            mass_flow=final_flow, mass_frac=mass_frac[-1].copy(),
            temp_ref=first.temp_ref)
        if not hasattr(outlet, 'vol'):
            # A stream built from its composition gains a volume flow with
            # its mass flow.
            outlet.updatePhase(mass_flow=final_flow)
        _attach_outlet_profile(outlet, time, mass_flow, mass_frac)

        self.result = DynamicResult(self.states_di, self.fstates_di,
                                    **profiles)
        self.outputs = profiles
        self.Outlet = outlet
        self.compartment_mass = states[-1].copy()  # [kg]
        self.elapsed_time = float(time[-1])  # [s]
        self._solved = True
