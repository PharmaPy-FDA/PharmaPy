"""Neural network of ``PharmaPy.Mills.NetworkGranuleSize``.

No trained weights are published, so the network is checked with hand
weights: against Eqs. 13 and 14 of Huang et al. (2024, Comput. Chem. Eng.
183:108586) written with the standard library, and against cases whose
result can be worked out on paper. The reader of weight files is checked on
files written here in the layout of the mill model of Shahab et al. (2026,
Comput. Chem. Eng. 209:109593). Screen sizes, gaps and granule sizes are in
m and mill speeds in rev/s unless a name says otherwise.
"""

import math

import numpy as np
import pytest

from PharmaPy.Errors import PharmaPyValueError
from PharmaPy.Mills import INPUT_NAMES, NetworkGranuleSize

pytestmark = pytest.mark.unit

# A few double roundings in products, sums and hyperbolic tangents.
ALGEBRAIC_RTOL = 1e-12  # [-]

# Smallest and largest value of each input in Table 5 of Huang et al.
# (2024), converted by hand to m, m, rev/s, m and [-].
INPUT_RANGES = np.array([
    [2.0e-3, 0.8e-3, 25 / 60, 0.5e-3, 0.636],
    [3.15e-3, 1.6e-3, 100 / 60, 1.5e-3, 0.804]])
# Hand ranges of the Weibull parameters [-], [m], [m], [-], [-]. Any scaled
# output between 0.1 and 0.9 gives a valid distribution with them.
PARAMETER_RANGES = np.array([
    [0.1, 2.0e-4, 6.0e-4, 1.5, 3.0],
    [0.9, 5.0e-4, 1.6e-3, 3.0, 6.0]])
# A hand network with two hidden neurons [-]. No two rows or columns are
# alike, and the output weights keep the scaled outputs between 0.1 and
# 0.9.
HIDDEN_WEIGHTS = np.array([[1.0, -0.5, 0.25, 0.0, 2.0],
                           [-0.75, 0.5, 0.0, 1.5, -1.0]])
HIDDEN_BIASES = np.array([0.1, -0.2])
OUTPUT_WEIGHTS = np.array([[0.2, -0.1], [0.1, 0.15], [-0.05, 0.25],
                           [0.3, 0.0], [0.0, -0.2]])
OUTPUT_BIASES = np.array([0.5, 0.45, 0.55, 0.4, 0.6])
# Mill settings inside the ranges, none at the middle of its range.
SETTINGS = dict(upper_screen=2.5e-3, lower_screen=1.25e-3, mill_speed=1.0,
                rotor_screen_gap=0.8e-3, ribbon_solid_fraction=0.70)

# A network with three hidden neurons [-], as its files hold it in the
# units of Shahab et al. (2026): ranges with the largest values first, in
# um, um, rev/min, mm and [-] for the inputs and with the size parameters
# in um.
FILE_TABLES = {
    'L1.csv': [[0.5, -1.0, 0.25, 0.75, 1.5],
               [-0.25, 0.5, 1.0, -0.5, 0.0],
               [1.25, 0.0, -0.75, 0.25, -1.0]],
    'L1_const.csv': [[0.1], [-0.2], [0.3]],
    'L2.csv': [[0.1, -0.1, 0.05], [0.05, 0.1, -0.1], [-0.05, 0.1, 0.1],
               [0.15, 0.0, -0.05], [0.0, -0.1, 0.1]],
    'L2_const.csv': [[0.5], [0.45], [0.55], [0.4], [0.6]],
    'U_max_min.csv': [[3150, 1600, 100, 1.5, 0.804],
                      [2000, 800, 25, 0.5, 0.636]],
    'Y_max_min.csv': [[0.9, 500, 1600, 3.0, 6.0],
                      [0.1, 200, 600, 1.5, 3.0]],
}


def _network(**changes):
    """Build the hand network with two hidden neurons.

    Parameters
    ----------
    **changes
        Constructor arguments of ``NetworkGranuleSize`` that replace the
        hand weights, biases or ranges.

    Returns
    -------
    NetworkGranuleSize
        The network.
    """
    arguments = dict(hidden_weights=HIDDEN_WEIGHTS,
                     hidden_biases=HIDDEN_BIASES,
                     output_weights=OUTPUT_WEIGHTS,
                     output_biases=OUTPUT_BIASES,
                     input_ranges=INPUT_RANGES,
                     parameter_ranges=PARAMETER_RANGES)
    arguments.update(changes)

    return NetworkGranuleSize(**arguments)


def _published_network(settings, hidden_weights, hidden_biases,
                       output_weights, output_biases, input_ranges,
                       parameter_ranges):
    """Evaluate Eqs. 13 and 14 of Huang et al. (2024) term by term.

    Parameters
    ----------
    settings : dict
        The five inputs by name, in m, rev/s and [-].
    hidden_weights, output_weights : numpy.ndarray
        Weights of the network [-], shapes (num_hidden, 5) and
        (5, num_hidden).
    hidden_biases, output_biases : numpy.ndarray
        Biases of the network [-], shapes (num_hidden,) and (5,).
    input_ranges, parameter_ranges : numpy.ndarray
        Smallest and largest training values, shape (2, 5), in the units
        of the inputs and of the Weibull parameters.

    Returns
    -------
    list of float
        Weibull parameters [-], [m], [m], [-], [-].
    """
    scaled_inputs = [
        0.8 / (input_ranges[1][column] - input_ranges[0][column])
        * (settings[name] - input_ranges[0][column]) + 0.1
        for column, name in enumerate(INPUT_NAMES)]  # [-]
    hidden = [
        math.tanh(sum(weight * value
                      for weight, value in zip(weights, scaled_inputs))
                  + bias)
        for weights, bias in zip(hidden_weights, hidden_biases)]  # [-]
    scaled_outputs = [
        sum(weight * value for weight, value in zip(weights, hidden)) + bias
        for weights, bias in zip(output_weights, output_biases)]  # [-]

    return [
        (scaled - 0.1) / 0.8
        * (parameter_ranges[1][row] - parameter_ranges[0][row])
        + parameter_ranges[0][row]
        for row, scaled in enumerate(scaled_outputs)]


def _parameters(distribution):
    """Collect the five parameters of a distribution.

    Parameters
    ----------
    distribution : BimodalWeibull
        A distribution of any shape.

    Returns
    -------
    list of numpy.ndarray
        Fines fraction [-], fines and coarse size [m], fines and coarse
        shape [-].
    """
    return [distribution.fines_fraction, distribution.fines_size,
            distribution.coarse_size, distribution.fines_shape,
            distribution.coarse_shape]


def _write_files(folder, **changes):
    """Write the six files of a network.

    Parameters
    ----------
    folder : pathlib.Path
        Folder of the files.
    **changes
        Text that replaces a file, by its name without ``.csv``, or None
        to leave the file out.

    Returns
    -------
    pathlib.Path
        The folder.
    """
    for file_name, table in FILE_TABLES.items():
        text = '\n'.join(','.join(repr(float(cell)) for cell in row)
                         for row in table) + '\n'
        text = changes.get(file_name[:-len('.csv')], text)
        if text is not None:
            (folder / file_name).write_text(text, encoding='utf-8')

    return folder


@pytest.mark.parametrize('changes', [
    {}, dict(upper_screen=3.1e-3, mill_speed=0.5),
    dict(lower_screen=0.85e-3, rotor_screen_gap=1.4e-3,
         ribbon_solid_fraction=0.80)],
    ids=['nominal', 'upper_and_speed', 'lower_gap_and_ribbon'])
def test_network_is_the_published_equations(changes):
    settings = dict(SETTINGS, **changes)
    expected = _published_network(
        settings, HIDDEN_WEIGHTS, HIDDEN_BIASES, OUTPUT_WEIGHTS,
        OUTPUT_BIASES, INPUT_RANGES, PARAMETER_RANGES)

    distribution = _network().distribution(**settings)

    assert distribution.shape == ()
    np.testing.assert_allclose(_parameters(distribution), expected,
                               rtol=ALGEBRAIC_RTOL)


def test_hidden_biases_act_inside_the_hyperbolic_tangent():
    # Without hidden weights both neurons give tanh(atanh(0.5)) = 0.5, so a
    # scaled output is half the sum of its two weights plus its bias:
    # 0.55, 0.575, 0.65, 0.55 and 0.5. A scaled value s is the fraction
    # (s - 0.1) / 0.8 of the way through its range:
    #   0.1 + 0.5625 * 0.8 = 0.55
    #   2e-4 + 0.59375 * 3e-4 = 3.78125e-4
    #   6e-4 + 0.6875 * 1e-3 = 1.2875e-3
    #   1.5 + 0.5625 * 1.5 = 2.34375
    #   3 + 0.5 * 3 = 4.5
    network = _network(hidden_weights=np.zeros((2, 5)),
                       hidden_biases=np.full(2, math.atanh(0.5)))

    distribution = network.distribution(**SETTINGS)

    np.testing.assert_allclose(
        _parameters(distribution),
        [0.55, 3.78125e-4, 1.2875e-3, 2.34375, 4.5], rtol=ALGEBRAIC_RTOL)


@pytest.mark.parametrize('column', range(len(INPUT_NAMES)),
                         ids=INPUT_NAMES)
@pytest.mark.parametrize('position, scaled', [(0.0, 0.1), (0.5, 0.5),
                                              (1.0, 0.9)],
                         ids=['smallest', 'middle', 'largest'])
def test_each_input_is_scaled_over_its_own_range(column, position, scaled):
    # The first neuron reads one input alone and the second nothing, and
    # the fines fraction, whose range is 0.1 to 0.9, is its own scaled
    # value: 0.5 * tanh(scaled input) + 0.3.
    hidden_weights = np.zeros((2, 5))
    hidden_weights[0, column] = 1.0
    network = _network(hidden_weights=hidden_weights,
                       hidden_biases=np.zeros(2),
                       output_weights=np.array([[0.5, 0.0]] * 5),
                       output_biases=np.full(5, 0.3))
    low, high = INPUT_RANGES[:, column]
    settings = dict(SETTINGS,
                    **{INPUT_NAMES[column]: low + position * (high - low)})

    distribution = network.distribution(**settings)

    assert distribution.fines_fraction == pytest.approx(
        0.5 * math.tanh(scaled) + 0.3, rel=ALGEBRAIC_RTOL)


def test_another_scaled_range_changes_both_scalings():
    # Scaled from 0 to 1, the smallest lower screen is a scaled input of
    # zero, so the neuron gives zero and the scaled fines fraction is its
    # bias of 0.3, which is 0.1 + 0.3 * 0.8 = 0.34 in its range.
    hidden_weights = np.zeros((2, 5))
    hidden_weights[0, 1] = 1.0
    network = _network(hidden_weights=hidden_weights,
                       hidden_biases=np.zeros(2),
                       output_weights=np.array([[0.5, 0.0]] * 5),
                       output_biases=np.full(5, 0.3),
                       scaled_range=(0.0, 1.0))

    distribution = network.distribution(**dict(
        SETTINGS, lower_screen=INPUT_RANGES[0, 1]))

    assert network.scaled_range == (0.0, 1.0)
    assert distribution.fines_fraction == pytest.approx(
        0.34, rel=ALGEBRAIC_RTOL)


def test_network_follows_the_inputs_given_as_arrays():
    network = _network()
    solid_fractions = np.array([0.80, 0.64, 0.70])  # [-]

    several = network.distribution(**dict(
        SETTINGS, ribbon_solid_fraction=solid_fractions))

    assert several.shape == (3,)
    for row, solid_fraction in enumerate(solid_fractions):
        expected = _published_network(
            dict(SETTINGS, ribbon_solid_fraction=solid_fraction),
            HIDDEN_WEIGHTS, HIDDEN_BIASES, OUTPUT_WEIGHTS, OUTPUT_BIASES,
            INPUT_RANGES, PARAMETER_RANGES)
        np.testing.assert_allclose(
            [values[row] for values in _parameters(several)], expected,
            rtol=ALGEBRAIC_RTOL)


def test_network_is_read_from_the_files_of_pharmapy_2(tmp_path):
    network = NetworkGranuleSize.from_files(_write_files(tmp_path))

    assert network.hidden_weights.shape == (3, 5)
    np.testing.assert_array_equal(network.hidden_biases, [0.1, -0.2, 0.3])
    np.testing.assert_array_equal(network.output_weights,
                                  FILE_TABLES['L2.csv'])
    np.testing.assert_array_equal(network.output_biases,
                                  [0.5, 0.45, 0.55, 0.4, 0.6])
    # The files hold the largest values first and in um, rev/min and mm.
    np.testing.assert_allclose(network.input_ranges, INPUT_RANGES,
                               rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(network.parameter_ranges, PARAMETER_RANGES,
                               rtol=ALGEBRAIC_RTOL)

    expected = _published_network(
        SETTINGS, FILE_TABLES['L1.csv'],
        [0.1, -0.2, 0.3], FILE_TABLES['L2.csv'],
        [0.5, 0.45, 0.55, 0.4, 0.6], INPUT_RANGES, PARAMETER_RANGES)
    np.testing.assert_allclose(
        _parameters(network.distribution(**SETTINGS)), expected,
        rtol=ALGEBRAIC_RTOL)
    assert network.scaled_range == (0.1, 0.9)
    assert NetworkGranuleSize.from_files(
        tmp_path, scaled_range=(0.0, 1.0)).scaled_range == (0.0, 1.0)


@pytest.mark.parametrize('changes, message', [
    (dict(L2=None), "has no file 'L2.csv' for the 'output_weights'"),
    (dict(L1='a,b,c,d,e\n0.5,-1.0,0.25,0.75,1.5\n'),
     'L1.csv.* is not a comma-separated table of numbers'),
    (dict(L1_const='0.1,-0.2,0.3\n'),
     "'L1_const.csv' must hold one bias per row"),
    (dict(U_max_min='2000,800,25,0.5,0.636\n3150,1600,100,1.5,0.804\n'),
     "smallest value above the largest for 'upper_screen'"),
    (dict(Y_max_min='0.9,500,1600,3.0,6.0\n'),
     r"'Y_max_min.csv' must hold the largest and then the smallest.*"
     r'\(1, 5\)'),
    (dict(L2='0.1,-0.1\n0.05,0.1\n-0.05,0.1\n0.15,0.0\n0.0,-0.1\n'),
     r"'output_weights' must have the shape \(5, 3\)"),
], ids=['file_missing', 'header', 'biases_in_a_row', 'smallest_first',
        'one_row_of_ranges', 'neuron_counts'])
def test_files_that_do_not_hold_a_network_are_refused(tmp_path, changes,
                                                      message):
    folder = _write_files(tmp_path, **changes)

    with pytest.raises(PharmaPyValueError, match=message):
        NetworkGranuleSize.from_files(folder)


def test_settings_outside_the_training_runs_are_refused():
    with pytest.raises(PharmaPyValueError,
                       match=r"'ribbon_solid_fraction' is 0\.85 \[-\], "
                             'outside the range'):
        _network().distribution(**dict(SETTINGS,
                                       ribbon_solid_fraction=0.85))


def test_outputs_outside_the_weibull_ranges_are_refused():
    # A scaled fines fraction near 1.2 is above its range of 0.1 to 0.9.
    network = _network(output_biases=[1.2, 0.45, 0.55, 0.4, 0.6])

    with pytest.raises(PharmaPyValueError,
                       match="outside their ranges.*'fines_fraction' must "
                             'be at most 1'):
        network.distribution(**SETTINGS)


@pytest.mark.parametrize('changes, message', [
    (dict(hidden_weights=HIDDEN_WEIGHTS[:, :4]),
     r"'hidden_weights' must have the shape \(rows, 5\)"),
    (dict(hidden_biases=[0.1, -0.2, 0.3]),
     r"'hidden_biases' must have the shape \(2,\)"),
    (dict(output_weights=OUTPUT_WEIGHTS.T),
     r"'output_weights' must have the shape \(5, 2\)"),
    (dict(output_biases=OUTPUT_BIASES[:4]),
     r"'output_biases' must have the shape \(5,\)"),
    (dict(output_weights=np.full((5, 2), np.nan)),
     "'output_weights' must be finite"),
    (dict(parameter_ranges=PARAMETER_RANGES.T),
     r"'parameter_ranges' must have the shape \(2, 5\)"),
    (dict(parameter_ranges=PARAMETER_RANGES[::-1]),
     "'parameter_ranges' has a smallest value above the largest for "
     "'fines_fraction'"),
    (dict(input_ranges=np.array([INPUT_RANGES[0], INPUT_RANGES[0]])),
     "same smallest and largest value for 'upper_screen'"),
    (dict(scaled_range=(0.9, 0.1)), "'scaled_range' must hold a smaller"),
    (dict(scaled_range=(0.5, 0.5)), "'scaled_range' must hold a smaller"),
    (dict(scaled_range=(0.1, 0.5, 0.9)),
     r"'scaled_range' must have the shape \(2,\)"),
], ids=['input_columns', 'bias_count', 'output_transposed',
        'output_bias_count', 'not_finite', 'ranges_transposed',
        'ranges_reversed', 'input_never_changes', 'scaled_reversed',
        'scaled_equal', 'scaled_three'])
def test_invalid_networks_are_refused(changes, message):
    with pytest.raises(PharmaPyValueError, match=message):
        _network(**changes)
