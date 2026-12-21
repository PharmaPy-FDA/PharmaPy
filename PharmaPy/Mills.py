"""Mills that break compacted ribbons into granules.

A mill turns the ribbon of a roller compactor into granules. Their size
distribution has a fines mode and a coarse mode and is described by volume
with a two-mode Weibull distribution, whose five parameters a regression on
milling runs or a neural network gives from the mill settings and the
ribbon solid fraction.
"""

import csv
from collections import namedtuple
from importlib.resources import files
from os import PathLike
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

from PharmaPy.Errors import PharmaPyNonImplementedError, PharmaPyValueError
from PharmaPy.RollerCompactors import _require_values

METRE_PER_MICROMETRE = 1.0e-6  # [m/um], exact
METRE_PER_MILLIMETRE = 1.0e-3  # [m/mm], exact
SECONDS_PER_MINUTE = 60.0  # [s/min], exact

# Inputs of a granule size model, in the order of its arrays, and their
# units.
INPUT_NAMES = ('upper_screen', 'lower_screen', 'mill_speed',
               'rotor_screen_gap', 'ribbon_solid_fraction')
INPUT_UNITS = ('m', 'm', 'rev/s', 'm', '-')
NUM_INPUTS = len(INPUT_NAMES)
# Parameters of the two-mode Weibull distribution, in the order of the
# arrays of a granule size model: [-], [m], [m], [-], [-].
PARAMETER_NAMES = ('fines_fraction', 'fines_size', 'coarse_size',
                   'fines_shape', 'coarse_shape')
# Numeric columns of a table of milling runs, inputs then parameters, each
# with the exact factor that brings it to the SI unit used here.
_RUN_COLUMNS = (
    ('upper_screen_um', METRE_PER_MICROMETRE),
    ('lower_screen_um', METRE_PER_MICROMETRE),
    ('mill_speed_rpm', 1 / SECONDS_PER_MINUTE),
    ('rotor_screen_gap_mm', METRE_PER_MILLIMETRE),
    ('ribbon_solid_fraction', 1.0),
    ('fines_fraction', 1.0),
    ('fines_size_um', METRE_PER_MICROMETRE),
    ('coarse_size_um', METRE_PER_MICROMETRE),
    ('fines_shape', 1.0),
    ('coarse_shape', 1.0),
)
# Table 5 of Huang et al. (2024, Comput. Chem. Eng. 183:108586), inside the
# PharmaPy package.
PUBLISHED_RUNS = 'data/ribbon_milling_huang_2024.csv'
# [-], relative allowance at the two ends of the range of an input. Design
# choice: it admits a setting that equals an end of the range up to the
# rounding of a unit conversion, which is a few times 1e-16, and is far
# below the three or four digits to which mill settings are known.
RANGE_RTOL = 1e-12
# [-], scaled values of the smallest and the largest training value of each
# input and output of the network: Eq. 13 of Huang et al. (2024).
SCALED_RANGE = (0.1, 0.9)
# Files of a trained network in the layout of the mill model of Shahab et
# al. (2026, Comput. Chem. Eng. 209:109593), by constructor argument.
NETWORK_FILES = {'hidden_weights': 'L1.csv',
                 'hidden_biases': 'L1_const.csv',
                 'output_weights': 'L2.csv',
                 'output_biases': 'L2_const.csv',
                 'input_ranges': 'U_max_min.csv',
                 'parameter_ranges': 'Y_max_min.csv'}

MillingRuns = namedtuple('MillingRuns', 'names roles inputs parameters')

# [-], relative width of the bracket at which the search for a percentile
# stops. Design choice: four times the relative spacing of doubles, which is
# the smallest relative tolerance that SciPy's bracketing root finders
# accept. A halved bracket always reaches it, because two neighbouring
# doubles are closer than that.
PERCENTILE_RTOL = 4 * np.finfo(float).eps


def _first_index(mask: np.ndarray) -> Tuple[int, ...]:
    """Return the position of the first true entry of a mask.

    Parameters
    ----------
    mask : numpy.ndarray
        Boolean array of any shape with at least one true entry.

    Returns
    -------
    tuple of int
        Index of the first true entry in row-major order, empty for a
        zero-dimensional mask.
    """
    return tuple(int(axis_index) for axis_index in np.argwhere(mask)[0])


class BimodalWeibull:
    """Two-mode Weibull size distribution of granules, by volume.

    The volume fraction of the granules below a size ``x`` is::

        Q(x) = a1 * (1 - exp(-(x / p1) ** m1))
            + (1 - a1) * (1 - exp(-(x / p2) ** m2))

    with ``a1`` the volume fraction of the fines mode, ``p1`` and ``p2`` the
    size parameters of the fines and the coarse mode and ``m1`` and ``m2``
    their shape parameters. This is Eq. 12 of Huang et al. (2024, Comput.
    Chem. Eng. 183:108586); the mill model of Shahab et al. (2026, Comput.
    Chem. Eng. 209:109593, Appendix D) gives the same five parameters.

    Parameters
    ----------
    fines_fraction : float or numpy.ndarray
        Volume fraction of the fines mode ``a1`` [-], from 0 to 1.
    fines_size : float or numpy.ndarray
        Size parameter of the fines mode ``p1`` [m], above zero. The mode
        holds 63.2 % of its volume below it.
    coarse_size : float or numpy.ndarray
        Size parameter of the coarse mode ``p2`` [m], at least
        ``fines_size``.
    fines_shape : float or numpy.ndarray
        Shape parameter of the fines mode ``m1`` [-], above 1.
    coarse_shape : float or numpy.ndarray
        Shape parameter of the coarse mode ``m2`` [-], above 1.

    Attributes
    ----------
    shape : tuple of int
        Common shape of the five parameters, empty for one distribution.
        Arrays broadcast against each other, so that a scalar is shared by
        all distributions.
    fines_fraction, fines_shape, coarse_shape : numpy.ndarray
        The dimensionless parameters [-], each with the shape ``shape``.
    fines_size, coarse_size : numpy.ndarray
        The size parameters [m], each with the shape ``shape``.

    Raises
    ------
    PharmaPyValueError
        If a parameter is not finite or is outside the range stated above,
        or if the parameters cannot be broadcast to one shape.

    Notes
    -----
    The ranges are the constraints of Eq. 12 of Huang et al. (2024). A
    shape parameter above 1 makes the density of a mode zero at zero size.
    That paper states ``p1 < p2``; equal size parameters are accepted
    because its Table 5 reports a measured distribution with them (run M3).

    The sizes of that paper are circle-equivalent diameters from image
    analysis. The distribution is by volume: a number distribution of the
    same granules does not follow from it without a smallest size, since
    its density grows without bound towards zero size where ``m1 < 3``.
    """

    def __init__(self, fines_fraction: Union[float, np.ndarray],
                 fines_size: Union[float, np.ndarray],
                 coarse_size: Union[float, np.ndarray],
                 fines_shape: Union[float, np.ndarray],
                 coarse_shape: Union[float, np.ndarray]) -> None:
        """Check and store the parameters; see the class docstring."""
        checked = (
            _require_values('fines_fraction', fines_fraction),
            _require_values('fines_size', fines_size, positive=True),
            _require_values('coarse_size', coarse_size, positive=True),
            _require_values('fines_shape', fines_shape, positive=True),
            _require_values('coarse_shape', coarse_shape, positive=True))
        try:
            broadcast = np.broadcast_arrays(*checked)
        except ValueError:
            shapes = ', '.join(str(values.shape) for values in checked)
            raise PharmaPyValueError(
                'The five Weibull parameters must be scalars or arrays of '
                f'one shape; got the shapes {shapes}.') from None

        (self.fines_fraction,  # [-]
         self.fines_size,  # [m]
         self.coarse_size,  # [m]
         self.fines_shape,  # [-]
         self.coarse_shape  # [-]
         ) = (np.array(values) for values in broadcast)
        self.shape = self.fines_fraction.shape

        self._refuse(self.fines_fraction > 1, 'fines_fraction',
                     self.fines_fraction, 'must be at most 1')
        self._refuse(self.coarse_size < self.fines_size, 'coarse_size',
                     self.coarse_size, "must be at least 'fines_size'")
        for name in ('fines_shape', 'coarse_shape'):
            values = getattr(self, name)  # [-]
            self._refuse(
                values <= 1, name, values,
                'must exceed 1, so that the density of the mode is zero at '
                'zero size')

    @staticmethod
    def _refuse(outside: np.ndarray, name: str, values: np.ndarray,
                requirement: str) -> None:
        """Raise an error for the first parameter value outside its range.

        Parameters
        ----------
        outside : numpy.ndarray
            Whether each value is outside the range, with the shape of
            ``values``.
        name : str
            Name of the parameter used in the error message.
        values : numpy.ndarray
            Values of the parameter, in its own unit.
        requirement : str
            The range, worded to follow the parameter name.

        Raises
        ------
        PharmaPyValueError
            If any value is outside the range.
        """
        if not np.any(outside):
            return

        index = _first_index(outside)
        place = f' at index {index}' if index else ''
        raise PharmaPyValueError(
            f"'{name}' {requirement}; got {values[index]:g}{place}.")

    def _along(self, values: np.ndarray, num_axes: int) -> np.ndarray:
        """Give a parameter trailing axes for the points of an argument.

        Parameters
        ----------
        values : numpy.ndarray
            A parameter, in its own unit, with the shape of the
            distribution.
        num_axes : int
            Number of axes of the argument.

        Returns
        -------
        numpy.ndarray
            The parameter with ``num_axes`` axes of length one appended.
        """
        return values.reshape(self.shape + (1,) * num_axes)

    def _volume_below(self, sizes: np.ndarray) -> np.ndarray:
        """Evaluate the cumulative distribution at aligned sizes.

        Parameters
        ----------
        sizes : numpy.ndarray
            Sizes [m], not negative, with the shape of the distribution
            followed by the axes of the points.

        Returns
        -------
        numpy.ndarray
            Volume fraction below each size [-], with the shape of
            ``sizes``.
        """
        num_axes = sizes.ndim - len(self.shape)
        fines_fraction, fines_size, coarse_size, fines_shape, coarse_shape \
            = (self._along(values, num_axes) for values in (
                self.fines_fraction, self.fines_size, self.coarse_size,
                self.fines_shape, self.coarse_shape))
        # expm1 keeps the digits of the small fractions below the modes.
        fines_below = -np.expm1(-(sizes / fines_size) ** fines_shape)  # [-]
        coarse_below = -np.expm1(
            -(sizes / coarse_size) ** coarse_shape)  # [-]

        return (fines_fraction * fines_below
                + (1 - fines_fraction) * coarse_below)

    def cumulative(self, size: Union[float, np.ndarray]
                   ) -> Union[float, np.ndarray]:
        """Evaluate the volume fraction of the granules below a size.

        Parameters
        ----------
        size : float or numpy.ndarray
            Granule sizes [m], not negative, any shape.

        Returns
        -------
        float or numpy.ndarray
            Volume fraction below each size [-], with the shape of the
            distribution followed by that of ``size``: one row per
            distribution and one column per size for two vectors.

        Raises
        ------
        PharmaPyValueError
            If a size is not finite or is negative.
        """
        sizes = _require_values('size', size)  # [m]
        aligned = np.broadcast_to(sizes, self.shape + sizes.shape)  # [m]

        return self._volume_below(aligned)[()]

    def density(self, size: Union[float, np.ndarray]
                ) -> Union[float, np.ndarray]:
        """Evaluate the volume density of the granules at a size.

        The density is the derivative of the cumulative distribution::

            q(x) = a1 * m1 / p1 * (x / p1) ** (m1 - 1)
                    * exp(-(x / p1) ** m1)
                + (1 - a1) * m2 / p2 * (x / p2) ** (m2 - 1)
                    * exp(-(x / p2) ** m2)

        Parameters
        ----------
        size : float or numpy.ndarray
            Granule sizes [m], not negative, any shape.

        Returns
        -------
        float or numpy.ndarray
            Volume fraction per unit of size [1/m], with the shape of the
            distribution followed by that of ``size``.

        Raises
        ------
        PharmaPyValueError
            If a size is not finite or is negative.
        """
        sizes = _require_values('size', size)  # [m]
        fines_fraction, fines_size, coarse_size, fines_shape, coarse_shape \
            = (self._along(values, sizes.ndim) for values in (
                self.fines_fraction, self.fines_size, self.coarse_size,
                self.fines_shape, self.coarse_shape))
        fines_ratio = sizes / fines_size  # [-]
        coarse_ratio = sizes / coarse_size  # [-]
        fines_density = (
            fines_shape / fines_size * fines_ratio ** (fines_shape - 1)
            * np.exp(-fines_ratio ** fines_shape))  # [1/m]
        coarse_density = (
            coarse_shape / coarse_size * coarse_ratio ** (coarse_shape - 1)
            * np.exp(-coarse_ratio ** coarse_shape))  # [1/m]

        return (fines_fraction * fines_density
                + (1 - fines_fraction) * coarse_density)[()]

    def percentile(self, volume_fraction: Union[float, np.ndarray]
                   ) -> Union[float, np.ndarray]:
        """Find the size below which a volume fraction of the granules lies.

        Parameters
        ----------
        volume_fraction : float or numpy.ndarray
            Volume fractions [-], above 0 and below 1, any shape; 0.5 gives
            the median size d50.

        Returns
        -------
        float or numpy.ndarray
            Granule sizes [m], with the shape of the distribution followed
            by that of ``volume_fraction``.

        Raises
        ------
        PharmaPyValueError
            If a volume fraction is not finite or is not between 0 and 1.

        Notes
        -----
        The cumulative distribution of the mixture lies between those of
        its two modes, so the size sought lies between the sizes at which
        each mode alone holds the volume fraction, which have the closed
        form ``p * (-log(1 - fraction)) ** (1 / m)``. That bracket is
        halved, for all distributions and fractions at once, until its
        width is ``PERCENTILE_RTOL`` of the size.
        """
        fractions = _require_values('volume_fraction', volume_fraction,
                                    positive=True)  # [-]
        self._refuse(fractions >= 1, 'volume_fraction', fractions,
                     'must be below 1')

        full_shape = self.shape + fractions.shape
        target = np.broadcast_to(fractions, full_shape)  # [-]
        depth = -np.log1p(-target)  # [-], (x / p) ** m of one mode alone
        fines_alone = self._along(self.fines_size, fractions.ndim) * depth \
            ** (1 / self._along(self.fines_shape, fractions.ndim))  # [m]
        coarse_alone = self._along(self.coarse_size, fractions.ndim) \
            * depth ** (1 / self._along(self.coarse_shape,
                                        fractions.ndim))  # [m]
        lower = np.minimum(fines_alone, coarse_alone)  # [m]
        upper = np.maximum(fines_alone, coarse_alone)  # [m]

        while np.any(upper - lower > PERCENTILE_RTOL * lower):
            middle = 0.5 * (lower + upper)  # [m]
            below_target = self._volume_below(middle) < target
            lower = np.where(below_target, middle, lower)
            upper = np.where(below_target, upper, middle)

        return (0.5 * (lower + upper))[()]


def read_milling_runs(path: Optional[Union[str, PathLike]] = None
                      ) -> MillingRuns:
    """Read a table of milling runs and their fitted size distributions.

    Parameters
    ----------
    path : str or os.PathLike, optional
        Comma-separated file with a header and one row per run. Its columns
        are ``run`` (name), ``role`` (for example ``training`` or ``test``),
        ``upper_screen_um`` and ``lower_screen_um`` [um],
        ``mill_speed_rpm`` [rev/min], ``rotor_screen_gap_mm`` [mm],
        ``ribbon_solid_fraction`` [-], and the Weibull parameters
        ``fines_fraction`` [-], ``fines_size_um`` and ``coarse_size_um``
        [um], ``fines_shape`` and ``coarse_shape`` [-]. Default: the 29
        runs of Table 5 of Huang et al. (2024, Comput. Chem. Eng.
        183:108586), which ships with PharmaPy.

    Returns
    -------
    MillingRuns
        ``names`` and ``roles`` as tuples of str, ``inputs`` with shape
        (num_runs, 5) in the order and SI units of ``INPUT_NAMES`` and
        ``INPUT_UNITS``, and ``parameters`` with shape (num_runs, 5) in the
        order of ``PARAMETER_NAMES``, with the size parameters in m.

    Raises
    ------
    PharmaPyValueError
        If the table has no runs, lacks a column, or holds an entry that
        is not a finite number.

    Notes
    -----
    The runs of Huang et al. (2024) were made with a blend of 10 %
    acetaminophen in microcrystalline cellulose on an Alexanderwerk WP120
    roller compactor with a two-stage mill. Their ribbon solid fraction is
    the prediction of the compaction model of that paper, not a
    measurement, and their Weibull parameters are fits to granule sizes
    from image analysis. Six of the runs are marked ``test``, as in the
    paper.
    """
    source = (files('PharmaPy').joinpath(PUBLISHED_RUNS) if path is None
              else Path(path))
    with source.open('r', encoding='utf-8') as table:
        rows = list(csv.DictReader(table))

    if not rows:
        raise PharmaPyValueError(f"The table '{source}' holds no runs.")

    numeric = [column for column, _ in _RUN_COLUMNS]
    missing = [column for column in ['run', 'role'] + numeric
               if column not in rows[0]]
    if missing:
        raise PharmaPyValueError(
            f"The table '{source}' lacks the columns {missing}.")

    values = np.empty((len(rows), len(numeric)))  # units of the table
    for row_index, row in enumerate(rows):
        for column_index, column in enumerate(numeric):
            try:
                values[row_index, column_index] = float(row[column])
            except (TypeError, ValueError):
                values[row_index, column_index] = np.nan

    if not np.all(np.isfinite(values)):
        row_index, column_index = _first_index(~np.isfinite(values))
        raise PharmaPyValueError(
            f"Run '{rows[row_index]['run']}' of the table '{source}' has "
            f"no finite number under '{numeric[column_index]}'; got "
            f'{rows[row_index][numeric[column_index]]!r}.')

    # [m], [m], [rev/s], [m], [-], then [-], [m], [m], [-], [-]
    in_si = values * np.array([factor for _, factor in _RUN_COLUMNS])

    return MillingRuns(
        names=tuple(row['run'].strip() for row in rows),
        roles=tuple(row['role'].strip() for row in rows),
        inputs=in_si[:, :NUM_INPUTS], parameters=in_si[:, NUM_INPUTS:])


def _finite_array(name: str, values: np.ndarray,
                  shape: Optional[Tuple[int, ...]] = None,
                  num_columns: Optional[int] = None) -> np.ndarray:
    """Return an array after checking that it is finite and its shape.

    Parameters
    ----------
    name : str
        Name of the array used in the error message.
    values : numpy.ndarray
        The array, in its own units.
    shape : tuple of int, optional
        Shape the array must have.
    num_columns : int, optional
        Number of columns that a two-dimensional array with any number
        of rows must have, instead of ``shape``.

    Returns
    -------
    numpy.ndarray
        A float copy of the array.

    Raises
    ------
    PharmaPyValueError
        If the array is not numeric, is not finite or has another
        shape.
    """
    try:
        array = np.array(values, dtype=float)
    except (TypeError, ValueError):
        raise PharmaPyValueError(
            f"'{name}' must hold numbers; got {values!r}.") from None

    if shape is not None:
        fits = array.shape == shape
        wanted = str(shape)
    else:
        fits = array.ndim == 2 and array.shape[1] == num_columns
        wanted = f'(rows, {num_columns})'

    if not fits:
        raise PharmaPyValueError(
            f"'{name}' must have the shape {wanted}; got the shape "
            f'{array.shape}.')

    if not np.all(np.isfinite(array)):
        raise PharmaPyValueError(f"'{name}' must be finite.")

    return array


class _GranuleSizeModel:
    """Granule size distribution as a function of the mill settings.

    A subclass maps the upper and lower screen sizes, the mill speed, the
    rotor-screen gap and the solid fraction of the ribbon to the five
    parameters of a two-mode Weibull distribution. The map is regressed on
    milling runs and is used only inside the ranges those runs cover.

    Parameters
    ----------
    input_ranges : numpy.ndarray
        Smallest (first row) and largest (second row) value of each input
        in the runs behind the model, shape (2, 5), in the order and units
        of ``INPUT_NAMES`` and ``INPUT_UNITS``.

    Raises
    ------
    PharmaPyValueError
        If the ranges do not have that shape, are not finite, are negative
        or have a smallest value above the largest.
    """

    def __init__(self, input_ranges: np.ndarray) -> None:
        """Check and store the ranges; see the class docstring."""
        ranges = _require_values('input_ranges', input_ranges)
        if ranges.shape != (2, NUM_INPUTS):
            raise PharmaPyValueError(
                f"'input_ranges' must have the shape (2, {NUM_INPUTS}): "
                'the smallest and the largest value of each input; got '
                f'the shape {ranges.shape}.')

        if np.any(ranges[0] > ranges[1]):
            column, = _first_index(ranges[0] > ranges[1])
            raise PharmaPyValueError(
                f"'input_ranges' has a smallest value above the largest "
                f"for '{INPUT_NAMES[column]}': {ranges[0, column]:g} "
                f'against {ranges[1, column]:g}.')

        # [m], [m], [rev/s], [m], [-]
        self.input_ranges = ranges.copy()

    def _parameters(self, inputs: np.ndarray) -> np.ndarray:
        """Evaluate the Weibull parameters at points inside the ranges.

        Parameters
        ----------
        inputs : numpy.ndarray
            Inputs in the order and units of ``INPUT_NAMES`` and
            ``INPUT_UNITS``, shape (num_points, 5).

        Returns
        -------
        numpy.ndarray
            Weibull parameters in the order of ``PARAMETER_NAMES``, with
            the size parameters in m, shape (num_points, 5).

        Raises
        ------
        PharmaPyNonImplementedError
            Always: a subclass supplies the map.
        """
        raise PharmaPyNonImplementedError(
            f'{type(self).__name__} does not define the map from the mill '
            'settings to the Weibull parameters.')

    def distribution(self, upper_screen: Union[float, np.ndarray],
                     lower_screen: Union[float, np.ndarray],
                     mill_speed: Union[float, np.ndarray],
                     rotor_screen_gap: Union[float, np.ndarray],
                     ribbon_solid_fraction: Union[float, np.ndarray]
                     ) -> BimodalWeibull:
        """Give the size distribution of the granules at mill settings.

        Parameters
        ----------
        upper_screen : float or numpy.ndarray
            Opening of the upper screen of the mill [m].
        lower_screen : float or numpy.ndarray
            Opening of the lower screen of the mill [m].
        mill_speed : float or numpy.ndarray
            Rotation speed of the mill rotors [rev/s].
        rotor_screen_gap : float or numpy.ndarray
            Distance between a rotor and its screen [m].
        ribbon_solid_fraction : float or numpy.ndarray
            Solid fraction of the ribbon that enters the mill [-].

        Returns
        -------
        BimodalWeibull
            One distribution for scalars. Arrays broadcast against each
            other and give one distribution per entry, with their common
            shape.

        Raises
        ------
        PharmaPyValueError
            If an input is not finite, is negative or lies outside the
            range of the runs behind the model, if the inputs cannot be
            broadcast to one shape, or if the model gives Weibull
            parameters outside their own ranges.
        """
        given = (upper_screen, lower_screen, mill_speed, rotor_screen_gap,
                 ribbon_solid_fraction)
        checked = [_require_values(name, values)
                   for name, values in zip(INPUT_NAMES, given)]
        try:
            broadcast = np.broadcast_arrays(*checked)
        except ValueError:
            shapes = ', '.join(str(values.shape) for values in checked)
            raise PharmaPyValueError(
                'The five inputs of a size model must be scalars or arrays '
                f'of one shape; got the shapes {shapes}.') from None

        shape = broadcast[0].shape
        # [m], [m], [rev/s], [m], [-]
        inputs = np.stack([values.ravel() for values in broadcast], axis=1)
        low, high = self.input_ranges
        outside = ((inputs < low * (1 - RANGE_RTOL))
                   | (inputs > high * (1 + RANGE_RTOL)))
        if np.any(outside):
            row, column = _first_index(outside)
            unit = INPUT_UNITS[column]
            raise PharmaPyValueError(
                f"'{INPUT_NAMES[column]}' is {inputs[row, column]:g} "
                f'[{unit}], outside the range {low[column]:g} to '
                f'{high[column]:g} [{unit}] of the milling runs behind '
                'this size model. The model is a regression and is not '
                'used outside them.')

        parameters = self._parameters(inputs)  # [-], [m], [m], [-], [-]
        try:
            return BimodalWeibull(*(
                parameters[:, column].reshape(shape)
                for column in range(parameters.shape[1])))
        except PharmaPyValueError as error:
            raise PharmaPyValueError(
                'The size model gives Weibull parameters outside their '
                f'ranges at these mill settings: {error}') from error


class LinearGranuleSize(_GranuleSizeModel):
    """Linear regression of the Weibull parameters on the mill settings.

    Each of the five Weibull parameters ``y_i`` is a linear function of the
    five inputs ``u_j``::

        y_i = intercepts[i] + sum over j of coefficients[i, j] * u_j

    with the inputs in the order of ``INPUT_NAMES`` and the parameters in
    that of ``PARAMETER_NAMES``. This is the multiple linear regression
    that Huang et al. (2024, Comput. Chem. Eng. 183:108586, section 5.2)
    compare with their neural network. That paper does not print its
    coefficients; ``fit`` on the 23 training runs of its Table 5 gives the
    errors that its Fig. 8 reports for the regression.

    Parameters
    ----------
    coefficients : numpy.ndarray
        Change of each Weibull parameter per unit of each input, shape
        (5, 5): one row per parameter and one column per input, in the
        unit of the parameter ([-] or [m]) over that of the input
        (``INPUT_UNITS``).
    intercepts : numpy.ndarray
        Value of each Weibull parameter at inputs of zero, shape (5,),
        [-], [m], [m], [-], [-].
    input_ranges : numpy.ndarray
        Smallest and largest value of each input in the runs behind the
        regression, shape (2, 5), in the units of ``INPUT_UNITS``.

    Raises
    ------
    PharmaPyValueError
        If an array does not have its shape or is not finite, or the
        ranges are refused by the base class.

    Notes
    -----
    The regression is empirical. It holds for the powder, the compactor
    and the mill of its runs, inside the ranges they cover; a range of
    each input alone does not show which combinations of inputs the runs
    hold.
    """

    def __init__(self, coefficients: np.ndarray, intercepts: np.ndarray,
                 input_ranges: np.ndarray) -> None:
        """Check and store the regression; see the class docstring."""
        super().__init__(input_ranges)
        num_parameters = len(PARAMETER_NAMES)
        # [-] or [m] over [m], [m], [rev/s], [m], [-]
        self.coefficients = _finite_array(
            'coefficients', coefficients, (num_parameters, NUM_INPUTS))
        # [-], [m], [m], [-], [-]
        self.intercepts = _finite_array(
            'intercepts', intercepts, (num_parameters,))

    @classmethod
    def fit(cls, inputs: np.ndarray, parameters: np.ndarray
            ) -> 'LinearGranuleSize':
        """Regress the Weibull parameters of milling runs on their inputs.

        Parameters
        ----------
        inputs : numpy.ndarray
            Inputs of the runs in the order and units of ``INPUT_NAMES``
            and ``INPUT_UNITS``, shape (num_runs, 5).
        parameters : numpy.ndarray
            Weibull parameters fitted to the granules of the runs, in the
            order of ``PARAMETER_NAMES`` with the size parameters in m,
            shape (num_runs, 5).

        Returns
        -------
        LinearGranuleSize
            The ordinary least-squares regression, with the smallest and
            the largest value of each input among the runs as its ranges.

        Raises
        ------
        PharmaPyValueError
            If an array does not have its shape or is not finite, if the
            two hold different numbers of runs, if an input has the same
            value in all runs, or if the runs do not vary the inputs
            independently of each other, which takes at least six runs.

        Notes
        -----
        Each input is first scaled to run from 0 to 1 over the runs, so
        that screen sizes in m and speeds in rev/s weigh alike in the
        test of independence; the coefficients returned are those of the
        unscaled inputs.
        """
        runs = _finite_array('inputs', inputs,
                                 num_columns=NUM_INPUTS)
        fitted = _finite_array('parameters', parameters,
                                   num_columns=len(PARAMETER_NAMES))
        if len(runs) != len(fitted):
            raise PharmaPyValueError(
                f"'inputs' holds {len(runs)} runs and 'parameters' "
                f'{len(fitted)}.')

        low = runs.min(axis=0)  # [m], [m], [rev/s], [m], [-]
        high = runs.max(axis=0)  # [m], [m], [rev/s], [m], [-]
        span = high - low  # [m], [m], [rev/s], [m], [-]
        if np.any(span == 0):
            column, = _first_index(span == 0)
            raise PharmaPyValueError(
                f"'{INPUT_NAMES[column]}' has the same value in all runs, "
                'so the runs do not show its effect.')

        design = np.column_stack(
            [np.ones(len(runs)), (runs - low) / span])  # [-]
        solution, _, rank, _ = np.linalg.lstsq(design, fitted, rcond=None)
        if rank < design.shape[1]:
            raise PharmaPyValueError(
                f'The {len(runs)} runs do not vary the {NUM_INPUTS} inputs '
                'independently of each other, so their effects cannot be '
                f'told apart; this takes at least {design.shape[1]} runs.')

        coefficients = solution[1:].T / span
        intercepts = solution[0] - coefficients @ low

        return cls(coefficients, intercepts, np.array([low, high]))

    def _parameters(self, inputs: np.ndarray) -> np.ndarray:
        """Evaluate the regression; see the base class.

        Parameters
        ----------
        inputs : numpy.ndarray
            Inputs in the order and units of ``INPUT_NAMES`` and
            ``INPUT_UNITS``, shape (num_points, 5).

        Returns
        -------
        numpy.ndarray
            Weibull parameters, [-], [m], [m], [-], [-], shape
            (num_points, 5).
        """
        return inputs @ self.coefficients.T + self.intercepts


class NetworkGranuleSize(_GranuleSizeModel):
    """Neural network with one hidden layer for the Weibull parameters.

    The five inputs ``u`` and the five Weibull parameters ``y`` are scaled
    linearly so that the smallest and the largest value of each in the
    training runs become ``scaled_range``, and a hidden layer with a
    hyperbolic tangent links the scaled values::

        u_s = low + (high - low) * (u - u_min) / (u_max - u_min)
        y_s = output_weights @ tanh(hidden_weights @ u_s + hidden_biases)
            + output_biases
        y = y_min + (y_max - y_min) * (y_s - low) / (high - low)

    with ``(low, high) = scaled_range``. These are Eqs. 13 and 14 of Huang
    et al. (2024, Comput. Chem. Eng. 183:108586), who use three hidden
    neurons, and the network of Eq. D.1 of Shahab et al. (2026, Comput.
    Chem. Eng. 209:109593). The trained weights of those papers are not
    published, so they are inputs here.

    Parameters
    ----------
    hidden_weights : numpy.ndarray
        Weights from the scaled inputs to the hidden neurons [-], shape
        (num_hidden, 5), with the columns in the order of ``INPUT_NAMES``.
    hidden_biases : numpy.ndarray
        Biases of the hidden neurons [-], shape (num_hidden,).
    output_weights : numpy.ndarray
        Weights from the hidden neurons to the scaled Weibull parameters
        [-], shape (5, num_hidden), with the rows in the order of
        ``PARAMETER_NAMES``.
    output_biases : numpy.ndarray
        Biases of the scaled Weibull parameters [-], shape (5,).
    input_ranges : numpy.ndarray
        Smallest and largest value of each input in the training runs,
        shape (2, 5), in the units of ``INPUT_UNITS``. They scale the
        inputs and bound the settings at which the network is used.
    parameter_ranges : numpy.ndarray
        Smallest and largest value of each Weibull parameter in the
        training runs, shape (2, 5), [-], [m], [m], [-], [-].
    scaled_range : tuple of float, optional
        Scaled values ``(low, high)`` of the smallest and the largest
        training value [-]. Default (0.1, 0.9), from Eq. 13 of Huang et
        al. (2024); it must be the range the weights were trained with.

    Raises
    ------
    PharmaPyValueError
        If an array does not have its shape or is not finite, if an input
        has the same smallest and largest value, or if a range has a
        smallest value that is not below (``scaled_range``) or is above
        (``parameter_ranges``) the largest.

    Notes
    -----
    Eq. 14 of Huang et al. (2024) and Eq. D.1 of Shahab et al. (2026) print
    the hidden biases outside the hyperbolic tangent, where they would only
    shift the output biases. They are added inside it here, as in the usual
    hidden layer.

    The network is empirical. It holds for the powder, the compactor and
    the mill of its training runs, inside the ranges they cover; Huang et
    al. (2024) note that it can give parameters outside the constraints of
    the Weibull distribution beyond them.
    """

    def __init__(self, hidden_weights: np.ndarray, hidden_biases: np.ndarray,
                 output_weights: np.ndarray, output_biases: np.ndarray,
                 input_ranges: np.ndarray, parameter_ranges: np.ndarray,
                 scaled_range: Tuple[float, float] = SCALED_RANGE) -> None:
        """Check and store the network; see the class docstring."""
        super().__init__(input_ranges)
        num_parameters = len(PARAMETER_NAMES)
        self.hidden_weights = _finite_array(
            'hidden_weights', hidden_weights,
            num_columns=NUM_INPUTS)  # [-]
        num_hidden = len(self.hidden_weights)
        self.hidden_biases = _finite_array(
            'hidden_biases', hidden_biases, (num_hidden,))  # [-]
        self.output_weights = _finite_array(
            'output_weights', output_weights,
            (num_parameters, num_hidden))  # [-]
        self.output_biases = _finite_array(
            'output_biases', output_biases, (num_parameters,))  # [-]
        # [-], [m], [m], [-], [-]
        self.parameter_ranges = _finite_array(
            'parameter_ranges', parameter_ranges, (2, num_parameters))
        self.scaled_range = tuple(_finite_array(
            'scaled_range', scaled_range, (2,)))  # [-]

        low, high = self.input_ranges
        if np.any(low == high):
            column, = _first_index(low == high)
            raise PharmaPyValueError(
                f"'input_ranges' has the same smallest and largest value "
                f"for '{INPUT_NAMES[column]}', which cannot be scaled.")

        if np.any(self.parameter_ranges[0] > self.parameter_ranges[1]):
            column, = _first_index(
                self.parameter_ranges[0] > self.parameter_ranges[1])
            raise PharmaPyValueError(
                "'parameter_ranges' has a smallest value above the largest "
                f"for '{PARAMETER_NAMES[column]}'.")

        if self.scaled_range[0] >= self.scaled_range[1]:
            raise PharmaPyValueError(
                "'scaled_range' must hold a smaller and then a larger "
                f'value; got {self.scaled_range}.')

    @classmethod
    def from_files(cls, folder: Union[str, PathLike],
                   scaled_range: Tuple[float, float] = SCALED_RANGE
                   ) -> 'NetworkGranuleSize':
        """Build the network from the six files of the PharmaPy 2.0 model.

        Parameters
        ----------
        folder : str or os.PathLike
            Folder with comma-separated tables of numbers without headers:
            ``L1.csv`` with the hidden weights, shape (num_hidden, 5);
            ``L1_const.csv`` with the hidden biases, one per row;
            ``L2.csv`` with the output weights, shape (5, num_hidden);
            ``L2_const.csv`` with the output biases, one per row;
            ``U_max_min.csv`` with the largest (first row) and the smallest
            (second row) value of each input in the training runs, in um,
            um, rev/min, mm and [-]; and ``Y_max_min.csv`` with the largest
            and the smallest value of each Weibull parameter, with the
            size parameters in um.
        scaled_range : tuple of float, optional
            Scaled values of the smallest and the largest training value
            [-]. Default (0.1, 0.9), as in Eq. 13 of Huang et al. (2024).

        Returns
        -------
        NetworkGranuleSize
            The network, with its ranges converted to m and rev/s.

        Raises
        ------
        PharmaPyValueError
            If a file is missing or is not a table of numbers, if the
            biases are not one per row, or if the constructor refuses the
            arrays.

        Notes
        -----
        The layout is that of the mill model of Shahab et al. (2026), which
        feeds the screen sizes in um, the mill speed in rev/min and the
        rotor-screen gap in mm to the network and reads the size parameters
        in um.
        """
        folder = Path(folder)
        tables = {}
        for name, file_name in NETWORK_FILES.items():
            path = folder / file_name
            if not path.is_file():
                raise PharmaPyValueError(
                    f"The folder '{folder}' has no file '{file_name}' for "
                    f"the '{name}' of the network.")

            try:
                tables[name] = np.loadtxt(path, delimiter=',', ndmin=2)
            except ValueError as error:
                raise PharmaPyValueError(
                    f"'{path}' is not a comma-separated table of numbers "
                    f'without a header: {error}') from None

        for name in ('hidden_biases', 'output_biases'):
            if tables[name].shape[1] != 1:
                raise PharmaPyValueError(
                    f"'{NETWORK_FILES[name]}' must hold one bias per row; "
                    f'got the shape {tables[name].shape}.')

            tables[name] = tables[name][:, 0]

        factors = np.array([factor for _, factor in _RUN_COLUMNS])
        for name, to_si in (('input_ranges', factors[:NUM_INPUTS]),
                            ('parameter_ranges', factors[NUM_INPUTS:])):
            if tables[name].shape != (2, len(to_si)):
                raise PharmaPyValueError(
                    f"'{NETWORK_FILES[name]}' must hold the largest and "
                    f'then the smallest values in two rows of {len(to_si)}'
                    f'; got the shape {tables[name].shape}.')

            # The files hold the largest values first.
            tables[name] = tables[name][::-1] * to_si

        return cls(scaled_range=scaled_range, **tables)

    def _parameters(self, inputs: np.ndarray) -> np.ndarray:
        """Evaluate the network; see the base class.

        Parameters
        ----------
        inputs : numpy.ndarray
            Inputs in the order and units of ``INPUT_NAMES`` and
            ``INPUT_UNITS``, shape (num_points, 5).

        Returns
        -------
        numpy.ndarray
            Weibull parameters, [-], [m], [m], [-], [-], shape
            (num_points, 5).
        """
        low, high = self.scaled_range  # [-]
        input_low, input_high = self.input_ranges
        parameter_low, parameter_high = self.parameter_ranges
        scaled_inputs = low + (high - low) * (inputs - input_low) / (
            input_high - input_low)  # [-]
        hidden = np.tanh(scaled_inputs @ self.hidden_weights.T
                         + self.hidden_biases)  # [-]
        scaled_parameters = (hidden @ self.output_weights.T
                             + self.output_biases)  # [-]

        return parameter_low + (parameter_high - parameter_low) * (
            scaled_parameters - low) / (high - low)
