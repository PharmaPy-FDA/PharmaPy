"""Mills that break compacted ribbons into granules.

A mill turns the ribbon of a roller compactor into granules. Their size
distribution has a fines mode and a coarse mode and is described by volume
with a two-mode Weibull distribution.
"""

from typing import Tuple, Union

import numpy as np

from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.RollerCompactors import _require_values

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
    Chem. Eng. 183:108586) and Eq. D.1 of Shahab et al. (2026, Comput.
    Chem. Eng. 209:109593).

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
