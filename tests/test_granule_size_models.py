"""Granule size models of ``PharmaPy.Mills`` and their table of runs.

The table of milling runs that ships with PharmaPy is compared with rows of
Table 5 of Huang et al. (2024, Comput. Chem. Eng. 183:108586) converted by
hand. The linear regression is checked on a law with hand coefficients that
it must recover, on the conditions that define a least-squares fit, and
against the errors that the paper reports for its own linear regression.
Screen sizes, gaps and granule sizes are in m and mill speeds in rev/s
unless a name says otherwise.
"""

import numpy as np
import pytest

from PharmaPy.Errors import (PharmaPyNonImplementedError,
                             PharmaPyValueError)
from PharmaPy.Mills import (INPUT_NAMES, BimodalWeibull, LinearGranuleSize,
                            _GranuleSizeModel, read_milling_runs)

pytestmark = pytest.mark.unit

# A few double roundings in products and sums.
ALGEBRAIC_RTOL = 1e-12  # [-]
# The least-squares solver works on a design matrix with a condition number
# of 11 on the published training runs. It recovers the hand coefficients
# to 2e-12 of the largest in their row and leaves residuals orthogonal to
# the inputs to 1e-14 (measured 21 Dec 2026); two digits are kept in
# reserve.
FIT_RTOL = 1e-10  # [-]
# Fig. 8(c) of Huang et al. (2024) prints the error of its linear
# regression over the percentiles D5, D10, ... D95 of the 29 runs as
# 13.4 % and its coefficient of determination as 0.960.
PUBLISHED_ERROR = 13.4  # [%]
PUBLISHED_ERROR_ATOL = 0.05  # [%], half of the last printed digit
PUBLISHED_R_SQUARED = 0.960  # [-]
PUBLISHED_R_SQUARED_ATOL = 0.0005  # [-], half of the last printed digit
PUBLISHED_FRACTIONS = np.arange(1, 20) / 20  # [-], D5 to D95
# The six runs that section 5.2 of Huang et al. (2024) keeps for testing.
PUBLISHED_TEST_RUNS = ('M7', 'M12', 'M16', 'M21', 'M22', 'M29')

# Rows of Table 5 of Huang et al. (2024) converted by hand: screens from um
# and the gap from mm to m, 60 and 25 rev/min to 1 and 25 / 60 rev/s, and
# the size parameters from um to m. Each row differs from the others in
# another column.
HAND_ROWS = {
    'M7': ([2.5e-3, 1.25e-3, 1.0, 0.5e-3, 0.664],
           [0.194, 404e-6, 919e-6, 2.74, 4.20]),
    'M13': ([3.15e-3, 1.25e-3, 25 / 60, 1.0e-3, 0.764],
            [0.237, 408e-6, 1073e-6, 2.27, 3.81]),
    'M28': ([2.5e-3, 1.6e-3, 25 / 60, 1.0e-3, 0.802],
            [0.330, 933e-6, 1532e-6, 1.76, 4.72]),
}
# Sums of the ten numeric columns of Table 5 in the units of the paper,
# which guard every cell of the table: screens [um], mill speed [rev/min],
# gap [mm], solid fraction [-], then fines fraction [-], size parameters
# [um] and shape parameters [-]; and the exact factors to the units here.
PUBLISHED_COLUMN_SUMS = np.array([72800.0, 38050.0, 1415.0, 29.0, 21.078,
                                  10.714, 14966.0, 33406.0, 67.6, 130.91])
PAPER_UNITS_IN_SI = np.array([1e-6, 1e-6, 1 / 60, 1e-3, 1.0,
                              1.0, 1e-6, 1e-6, 1.0, 1.0])
# Smallest and largest value of each input in Table 5, converted by hand.
PUBLISHED_RANGES = np.array([
    [2.0e-3, 0.8e-3, 25 / 60, 0.5e-3, 0.636],
    [3.15e-3, 1.6e-3, 100 / 60, 1.5e-3, 0.804]])

# A hand regression in which every input moves a parameter and no two rows
# or columns are alike. Rows: fines fraction [-], fines and coarse size
# [m], fines and coarse shape [-]; columns: upper and lower screen [1/m],
# mill speed [s/rev], rotor-screen gap [1/m], ribbon solid fraction [-],
# each times the unit of the row.
HAND_COEFFICIENTS = np.array([
    [0.0, -100.0, 0.0, 0.0, -0.5],
    [0.0, 0.1, 1.0e-4, 0.0, 0.0],
    [0.05, 0.5, 0.0, 0.2, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.5],
    [0.0, 0.0, 0.2, 400.0, 0.0]])
HAND_INTERCEPTS = np.array([0.9, 2.0e-4, 4.0e-4, 2.0, 3.0])
# Mill settings inside the published ranges and the parameters that the
# hand regression gives there, worked out term by term:
#   0.9 - 100 * 1.25e-3 - 0.5 * 0.7 = 0.425
#   2e-4 + 0.1 * 1.25e-3 + 1e-4 * 1 = 4.25e-4
#   4e-4 + 0.05 * 2.5e-3 + 0.5 * 1.25e-3 + 0.2 * 1e-3 = 1.35e-3
#   2 + 0.5 * 0.7 = 2.35
#   3 + 0.2 * 1 + 400 * 1e-3 = 3.6
HAND_SETTINGS = dict(upper_screen=2.5e-3, lower_screen=1.25e-3,
                     mill_speed=1.0, rotor_screen_gap=1.0e-3,
                     ribbon_solid_fraction=0.7)
HAND_PARAMETERS = (0.425, 4.25e-4, 1.35e-3, 2.35, 3.6)


@pytest.fixture(scope='module')
def published():
    """Read the runs of Huang et al. (2024) that ship with PharmaPy.

    Returns
    -------
    MillingRuns
        The 29 runs, in SI units.
    """
    return read_milling_runs()


@pytest.fixture(scope='module')
def training(published):
    """Select the training runs of Huang et al. (2024).

    Parameters
    ----------
    published : MillingRuns
        The 29 runs.

    Returns
    -------
    numpy.ndarray
        Whether each run is a training run, shape (29,).
    """
    return np.array([role == 'training' for role in published.roles])


def _hand_model(**changes):
    """Build the hand regression over the published ranges.

    Parameters
    ----------
    **changes
        Constructor arguments of ``LinearGranuleSize`` that replace the
        hand coefficients, intercepts or ranges.

    Returns
    -------
    LinearGranuleSize
        The regression.
    """
    arguments = dict(coefficients=HAND_COEFFICIENTS,
                     intercepts=HAND_INTERCEPTS,
                     input_ranges=PUBLISHED_RANGES)
    arguments.update(changes)

    return LinearGranuleSize(**arguments)


def _write_table(folder, rows, header=None):
    """Write a table of milling runs.

    Parameters
    ----------
    folder : pathlib.Path
        Folder of the file.
    rows : list of str
        Comma-separated rows below the header.
    header : str, optional
        Header row. Default: the columns that ``read_milling_runs`` reads.

    Returns
    -------
    pathlib.Path
        Path of the file.
    """
    if header is None:
        header = ('run,role,upper_screen_um,lower_screen_um,mill_speed_rpm,'
                  'rotor_screen_gap_mm,ribbon_solid_fraction,'
                  'fines_fraction,fines_size_um,coarse_size_um,fines_shape,'
                  'coarse_shape')
    path = folder / 'runs.csv'
    path.write_text('\n'.join([header] + rows) + '\n', encoding='utf-8')

    return path


def test_published_runs_are_table_5_of_huang_2024(published):
    assert published.names == tuple(f'M{number}' for number in range(1, 30))
    assert tuple(name for name, role in zip(published.names,
                                            published.roles)
                 if role == 'test') == PUBLISHED_TEST_RUNS
    assert set(published.roles) == {'training', 'test'}
    assert published.inputs.shape == (29, 5)
    assert published.parameters.shape == (29, 5)

    for name, (inputs, parameters) in HAND_ROWS.items():
        row = published.names.index(name)
        np.testing.assert_allclose(published.inputs[row], inputs,
                                   rtol=ALGEBRAIC_RTOL)
        np.testing.assert_allclose(published.parameters[row], parameters,
                                   rtol=ALGEBRAIC_RTOL)

    np.testing.assert_allclose(
        np.concatenate([published.inputs.sum(axis=0),
                        published.parameters.sum(axis=0)]),
        PUBLISHED_COLUMN_SUMS * PAPER_UNITS_IN_SI, rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(
        [published.inputs.min(axis=0), published.inputs.max(axis=0)],
        PUBLISHED_RANGES, rtol=ALGEBRAIC_RTOL)
    # Every row is a valid distribution, also the one with equal sizes.
    assert BimodalWeibull(*published.parameters.T).shape == (29,)


def test_a_table_of_other_runs_is_read_in_its_units(tmp_path):
    path = _write_table(tmp_path, [
        'A, training ,3000,1000,90,2.0,0.70,0.25,350,1200,2.5,4.5',
        'B,test,2000,500,30,0.5,0.60,0.75,150,800,1.5,3.5'])

    runs = read_milling_runs(path)

    assert runs.names == ('A', 'B')
    assert runs.roles == ('training', 'test')
    np.testing.assert_allclose(
        runs.inputs, [[3.0e-3, 1.0e-3, 1.5, 2.0e-3, 0.70],
                      [2.0e-3, 0.5e-3, 0.5, 0.5e-3, 0.60]],
        rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(
        runs.parameters, [[0.25, 350e-6, 1200e-6, 2.5, 4.5],
                          [0.75, 150e-6, 800e-6, 1.5, 3.5]],
        rtol=ALGEBRAIC_RTOL)


def test_a_table_without_a_column_is_refused(tmp_path):
    path = _write_table(
        tmp_path, ['A,training,3000,1000,90,2.0,0.70,0.25,350,1200,2.5'],
        header='run,role,upper_screen_um,lower_screen_um,mill_speed_rpm,'
               'rotor_screen_gap_mm,ribbon_solid_fraction,fines_fraction,'
               'fines_size_um,coarse_size_um,fines_shape')

    with pytest.raises(PharmaPyValueError,
                       match=r"lacks the columns \['coarse_shape'\]"):
        read_milling_runs(path)


def test_a_table_without_runs_is_refused(tmp_path):
    with pytest.raises(PharmaPyValueError, match='holds no runs'):
        read_milling_runs(_write_table(tmp_path, []))


@pytest.mark.parametrize('entry', ['fast', '', 'nan'])
def test_a_table_entry_that_is_not_a_number_is_refused(tmp_path, entry):
    path = _write_table(tmp_path, [
        'A,training,3000,1000,90,2.0,0.70,0.25,350,1200,2.5,4.5',
        f'B,test,2000,500,{entry},0.5,0.60,0.75,150,800,1.5,3.5'])

    with pytest.raises(PharmaPyValueError,
                       match="Run 'B'.*'mill_speed_rpm'"):
        read_milling_runs(path)


def test_fit_recovers_a_linear_law_on_the_published_settings(published,
                                                             training):
    inputs = published.inputs[training]
    exact = inputs @ HAND_COEFFICIENTS.T + HAND_INTERCEPTS

    model = LinearGranuleSize.fit(inputs, exact)

    scale = np.abs(HAND_COEFFICIENTS).max(axis=1, keepdims=True)
    np.testing.assert_allclose(model.coefficients / scale,
                               HAND_COEFFICIENTS / scale, atol=FIT_RTOL)
    np.testing.assert_allclose(model.intercepts, HAND_INTERCEPTS,
                               rtol=FIT_RTOL)
    np.testing.assert_array_equal(
        model.input_ranges, [inputs.min(axis=0), inputs.max(axis=0)])


def test_fit_leaves_residuals_that_no_input_explains(published, training):
    inputs = published.inputs[training]
    measured = published.parameters[training]

    model = LinearGranuleSize.fit(inputs, measured)

    # A least-squares fit is the one whose residuals sum to zero and are
    # orthogonal to every input.
    residuals = inputs @ model.coefficients.T + model.intercepts - measured
    assert np.abs(residuals).max(axis=0).min() > 0
    design = np.column_stack([np.ones(len(inputs)), inputs])
    products = design.T @ residuals
    bound = (np.linalg.norm(design, axis=0)[:, np.newaxis]
             * np.linalg.norm(residuals, axis=0))
    assert np.all(np.abs(products) <= FIT_RTOL * bound)


def test_fit_reproduces_the_published_linear_regression(published,
                                                        training):
    model = LinearGranuleSize.fit(published.inputs[training],
                                  published.parameters[training])

    predicted = model.distribution(*published.inputs.T).percentile(
        PUBLISHED_FRACTIONS)  # [m]
    measured = BimodalWeibull(*published.parameters.T).percentile(
        PUBLISHED_FRACTIONS)  # [m]
    error = 100 * np.sqrt(np.mean((predicted / measured - 1) ** 2))  # [%]
    r_squared = 1 - (np.sum((predicted - measured) ** 2)
                     / np.sum((measured - measured.mean()) ** 2))  # [-]

    assert error == pytest.approx(PUBLISHED_ERROR,
                                  abs=PUBLISHED_ERROR_ATOL)
    assert r_squared == pytest.approx(PUBLISHED_R_SQUARED,
                                      abs=PUBLISHED_R_SQUARED_ATOL)


def test_distribution_holds_the_parameters_of_the_regression():
    distribution = _hand_model().distribution(**HAND_SETTINGS)

    assert distribution.shape == ()
    np.testing.assert_allclose(
        [distribution.fines_fraction, distribution.fines_size,
         distribution.coarse_size, distribution.fines_shape,
         distribution.coarse_shape], HAND_PARAMETERS, rtol=ALGEBRAIC_RTOL)


def test_distribution_follows_the_inputs_given_as_arrays():
    model = _hand_model()
    solid_fractions = np.array([0.80, 0.64, 0.70])  # [-]
    settings = dict(HAND_SETTINGS, ribbon_solid_fraction=solid_fractions)

    several = model.distribution(**settings)

    assert several.shape == (3,)
    for row, solid_fraction in enumerate(solid_fractions):
        single = model.distribution(**dict(
            HAND_SETTINGS, ribbon_solid_fraction=solid_fraction))
        assert several.fines_fraction[row] == pytest.approx(
            single.fines_fraction, rel=ALGEBRAIC_RTOL)
        assert several.fines_shape[row] == pytest.approx(
            single.fines_shape, rel=ALGEBRAIC_RTOL)
    # Only the fines fraction and the fines shape depend on the ribbon.
    np.testing.assert_allclose(several.coarse_size, HAND_PARAMETERS[2],
                               rtol=ALGEBRAIC_RTOL)

    speeds = np.array([[0.5], [1.5]])  # [rev/s]
    grid = model.distribution(**dict(settings, mill_speed=speeds))
    assert grid.shape == (2, 3)
    # 3 + 0.2 * 1.5 + 400 * 1e-3 = 3.7, in the second row only.
    np.testing.assert_allclose(grid.coarse_shape,
                               [[3.5] * 3, [3.7] * 3], rtol=ALGEBRAIC_RTOL)
    np.testing.assert_allclose(grid.fines_fraction[1],
                               0.775 - 0.5 * solid_fractions,
                               rtol=ALGEBRAIC_RTOL)


@pytest.mark.parametrize('column', range(len(INPUT_NAMES)),
                         ids=INPUT_NAMES)
@pytest.mark.parametrize('end, step', [(0, -1.0e-9), (1, 1.0e-9)],
                         ids=['below', 'above'])
def test_settings_outside_the_runs_are_refused(column, end, step):
    name = INPUT_NAMES[column]
    edge = PUBLISHED_RANGES[end, column]
    model = _hand_model()

    with pytest.raises(PharmaPyValueError,
                       match=f"'{name}' is .* outside the range"):
        model.distribution(**dict(HAND_SETTINGS,
                                  **{name: edge * (1 + step)}))

    # The end of the range itself is inside, also when the rounding of a
    # unit conversion puts it a few spacings of doubles beyond.
    rounding = 4 * np.finfo(float).eps * np.sign(step)  # [-]
    for inside in (edge, edge * (1 + rounding)):
        assert model.distribution(
            **dict(HAND_SETTINGS, **{name: inside})).shape == ()


def test_error_names_the_first_setting_outside_the_runs():
    solid_fractions = np.array([0.70, 0.85, 0.90])  # [-]

    with pytest.raises(PharmaPyValueError,
                       match=r"'ribbon_solid_fraction' is 0\.85 \[-\], "
                             r'outside the range 0\.636 to 0\.804 \[-\]'):
        _hand_model().distribution(**dict(
            HAND_SETTINGS, ribbon_solid_fraction=solid_fractions))


def test_parameters_outside_the_weibull_ranges_are_refused():
    # 1.6 - 100 * 1.25e-3 - 0.5 * 0.7 = 1.125, above a fraction of one.
    model = _hand_model(intercepts=[1.6, 2.0e-4, 4.0e-4, 2.0, 3.0])

    with pytest.raises(PharmaPyValueError,
                       match="outside their ranges.*'fines_fraction' must "
                             r'be at most 1; got 1\.125'):
        model.distribution(**HAND_SETTINGS)


@pytest.mark.parametrize('setting, value', [
    ('mill_speed', float('nan')), ('upper_screen', -2.5e-3),
    ('ribbon_solid_fraction', 'dense')])
def test_settings_that_are_not_numbers_are_refused(setting, value):
    with pytest.raises(PharmaPyValueError, match=f"'{setting}'"):
        _hand_model().distribution(**dict(HAND_SETTINGS,
                                          **{setting: value}))


def test_settings_of_different_lengths_are_refused():
    with pytest.raises(PharmaPyValueError, match=r'\(2,\).*\(3,\)'):
        _hand_model().distribution(**dict(
            HAND_SETTINGS, mill_speed=[0.5, 1.5],
            ribbon_solid_fraction=[0.64, 0.70, 0.80]))


def test_fit_refuses_an_input_that_never_changes(published, training):
    inputs = published.inputs[training].copy()
    inputs[:, 3] = 1.0e-3

    with pytest.raises(PharmaPyValueError,
                       match="'rotor_screen_gap' has the same value"):
        LinearGranuleSize.fit(inputs, published.parameters[training])


def test_fit_refuses_inputs_that_change_together(published, training):
    inputs = published.inputs[training].copy()
    # The lower screen is half the upper one in every run.
    inputs[:, 1] = 0.5 * inputs[:, 0]

    with pytest.raises(PharmaPyValueError,
                       match='do not vary the 5 inputs independently'):
        LinearGranuleSize.fit(inputs, published.parameters[training])


def test_fit_refuses_fewer_runs_than_coefficients(published):
    # M7, M13, M16, M21 and M28 differ in every input but are one run short
    # of the six coefficients of each parameter.
    rows = [published.names.index(name)
            for name in ('M7', 'M13', 'M16', 'M21', 'M28')]

    with pytest.raises(PharmaPyValueError, match='at least 6 runs'):
        LinearGranuleSize.fit(published.inputs[rows],
                              published.parameters[rows])


def _changed(values, row, column, value):
    """Copy an array with one entry replaced.

    Parameters
    ----------
    values : numpy.ndarray
        The array, in its own units.
    row, column : int
        Position of the entry.
    value : float
        New value, in the unit of the column.

    Returns
    -------
    numpy.ndarray
        The changed copy.
    """
    changed = values.copy()
    changed[row, column] = value

    return changed


@pytest.mark.parametrize('change, message', [
    # A ribbon cannot be denser than its solid.
    (lambda inputs, parameters: (_changed(inputs, 0, 4, 1.1), parameters),
     "'ribbon_solid_fraction' .* at most 1 .*largest is 1.1"),
    (lambda inputs, parameters: (_changed(inputs, 0, 2, -1.0), parameters),
     'not negative'),
    # Run 3 with more fines than granules, then with its modes swapped and
    # with a shape that has a density without bound at zero size.
    (lambda inputs, parameters: (inputs, _changed(parameters, 3, 0, 1.1)),
     r"'fines_fraction' must be at most 1; got 1.1 at index \(3,\)"),
    (lambda inputs, parameters: (inputs, _changed(parameters, 3, 1, 5e-3)),
     r"'coarse_size' must be at least 'fines_size'.* at index \(3,\)"),
    (lambda inputs, parameters: (inputs, _changed(parameters, 3, 4, 0.9)),
     r"'coarse_shape' must exceed 1.* at index \(3,\)"),
    (lambda inputs, parameters: (inputs[:0], parameters[:0]),
     'hold no milling runs'),
], ids=['solid_fraction', 'negative_speed', 'fines_fraction', 'sizes',
        'shape', 'no_runs'])
def test_fit_refuses_runs_that_cannot_exist(published, training, change,
                                            message):
    inputs, parameters = change(published.inputs[training],
                                published.parameters[training])

    with pytest.raises(PharmaPyValueError, match=message):
        LinearGranuleSize.fit(inputs, parameters)


@pytest.mark.parametrize('change, message', [
    (lambda inputs, parameters: (inputs[:-1], parameters),
     "'inputs' holds 22 runs and 'parameters' 23"),
    (lambda inputs, parameters: (inputs[:, :4], parameters),
     r"'inputs' must have the shape \(rows, 5\)"),
    (lambda inputs, parameters: (inputs, parameters[:, 0]),
     r"'parameters' must have the shape \(rows, 5\)"),
    (lambda inputs, parameters: (inputs, np.where(
        parameters == parameters[0, 0], np.nan, parameters)),
     "'parameters' must be finite"),
], ids=['run_counts', 'input_columns', 'parameter_columns', 'not_finite'])
def test_fit_refuses_arrays_that_do_not_match(published, training, change,
                                              message):
    inputs, parameters = change(published.inputs[training],
                                published.parameters[training])

    with pytest.raises(PharmaPyValueError, match=message):
        LinearGranuleSize.fit(inputs, parameters)


@pytest.mark.parametrize('changes, message', [
    (dict(coefficients=HAND_COEFFICIENTS[:, :4]),
     r"'coefficients' must have the shape \(5, 5\)"),
    (dict(coefficients=np.full((5, 5), np.inf)),
     "'coefficients' must be finite"),
    (dict(coefficients='steep'), "'coefficients' must hold numbers"),
    (dict(intercepts=HAND_INTERCEPTS[:4]),
     r"'intercepts' must have the shape \(5,\)"),
    (dict(input_ranges=PUBLISHED_RANGES.T),
     r"'input_ranges' must have the shape \(2, 5\)"),
    (dict(input_ranges=PUBLISHED_RANGES[::-1]),
     "smallest value above the largest for 'upper_screen'"),
    (dict(input_ranges=PUBLISHED_RANGES * np.nan), "'input_ranges'"),
    (dict(input_ranges=np.array([PUBLISHED_RANGES[0], [
        3.15e-3, 1.6e-3, 100 / 60, 1.5e-3, 1.01]])),
     "'ribbon_solid_fraction' .* at most 1"),
], ids=['coefficient_columns', 'coefficients_infinite',
        'coefficients_text', 'intercept_count', 'ranges_transposed',
        'ranges_reversed', 'ranges_not_finite', 'solid_fraction_above_1'])
def test_invalid_regressions_are_refused(changes, message):
    with pytest.raises(PharmaPyValueError, match=message):
        _hand_model(**changes)


def test_a_size_model_without_a_map_says_so():
    with pytest.raises(PharmaPyNonImplementedError,
                       match='_GranuleSizeModel does not define the map'):
        _GranuleSizeModel(PUBLISHED_RANGES).distribution(**HAND_SETTINGS)
