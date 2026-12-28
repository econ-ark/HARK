"""
General purpose  / miscellaneous functions.  Includes functions to approximate
continuous distributions with discrete ones, utility functions (and their
derivatives), manipulation of discrete distributions, and basic plotting tools.
"""

import cProfile
import os
import pstats
import re
import shutil

import numpy as np  # Python's numeric library, abbreviated "np"
from scipy.interpolate import interp1d

from HARK._numba import njit, prange

from inspect import signature


class get_it_from:
    """
    Class whose instances act as a special case trivial constructor that merely
    grabs an attribute or entry from the named attribute. This is useful when
    there are constructed model inputs that are "built together". Simply have a
    constructor that makes a dictionary (or object) containing the several inputs,
    then use get_it_from(that_dict_name) as the constructor for each of them.

    Parameters
    ----------
    name : str
        Name of the parent dictionary or object from which to take the object.
    """

    def __init__(self, name):
        self.name = name

    def __call__(self, parent, query):
        if isinstance(parent, (int, float, bool, complex, str)):
            return parent  # the desired result is the thing itself
        elif isinstance(parent, dict):
            return parent[query]
        else:
            return getattr(parent, query)


# ==============================================================================
# ============== Some basic function tools  ====================================
# ==============================================================================


def get_arg_names(function):
    """
    Returns a list of strings naming all of the arguments for the passed function.

    Parameters
    ----------
    function : function
        A function whose argument names are wanted.

    Returns
    -------
    argNames : [string]
        The names of the arguments of function.
    """
    argCount = function.__code__.co_argcount
    argNames = function.__code__.co_varnames[:argCount]
    return argNames


class NullFunc:
    """
    A trivial class that acts as a placeholder "do nothing" function.
    """

    def __call__(self, *args):
        """
        Returns meaningless output no matter what the input(s) is.  If no input,
        returns None.  Otherwise, returns an array of NaNs (or a single NaN) of
        the same size as the first input.
        """
        if len(args) == 0:
            return None
        else:
            arg = args[0]
            if hasattr(arg, "shape"):
                return np.zeros_like(arg) + np.nan
            else:
                return np.nan

    def distance(self, other):
        """
        Trivial distance metric that only cares whether the other object is also
        an instance of NullFunc.  Intentionally does not inherit from HARKobject
        as this might create dependency problems.

        Parameters
        ----------
        other : any
            Any object for comparison to this instance of NullFunc.

        Returns
        -------
        (unnamed) : float
            The distance between self and other.  Returns 0 if other is also a
            NullFunc; otherwise returns an arbitrary high number.
        """
        if other.__class__ is self.__class__:
            return 0.0
        else:
            return 1000.0


def apply_fun_to_vals(fun, vals):
    """
    Applies a function to the arguments defined in `vals`.
    This is equivalent to `fun(**vals)`, except
    that `vals` may contain keys that are not named arguments
    of `fun`.

    Parameters
    ----------
    fun: callable

    vals: dict
    """
    return fun(*[vals[var] for var in signature(fun).parameters])


# =======================================================
# ================ Other useful functions ===============
# =======================================================


def make_assets_grid(aXtraMin, aXtraMax, aXtraCount, aXtraExtra, aXtraNestFac):
    """
    Constructs the base grid of post-decision states, representing end-of-period
    assets above the absolute minimum. Has three modes, depending on aXtraNestFac:

    aXtraNestFac = -1 : Uniformly spaced grid.
    aXtraNestFac = 0  : Ordinary exponentially spaced grid.
    aXtraNestFac >= 1 : Multi-exponentially nested grid.

    See :func:`HARK.utilities.make_grid_exp_mult` for more info

    Parameters
    ----------
    aXtraMin: float
        Minimum value for the assets-above-minimum grid.
    aXtraMax: float
        Maximum value for the assets-above-minimum grid.
    aXtraCount: int
        Number of nodes in the assets-above-minimum grid, not counting extra values.
    aXtraExtra: [float]
        Additional values to insert in the assets-above-minimum grid.
    aXtraNestFac: int
        Level of exponential nesting for grid. If -1, the grid is linearly spaced.

    Returns
    -------
    aXtraGrid:     np.ndarray
        Base array of values for the post-decision-state grid.
    """
    # Set up post decision state grid:
    if aXtraNestFac == -1:
        aXtraGrid = np.linspace(aXtraMin, aXtraMax, aXtraCount)
    elif (aXtraNestFac >= 0) and type(aXtraNestFac) is int:
        aXtraGrid = make_grid_exp_mult(
            ming=aXtraMin, maxg=aXtraMax, ng=aXtraCount, timestonest=aXtraNestFac
        )
    else:
        raise ValueError(
            "Please ensure aXtraNestFac is either -1 or a positive integer."
        )

    # Add in additional points for the grid:
    if aXtraExtra is not None:
        temp_list = []
        for i in aXtraExtra:
            if i is not None:
                temp_list.append(i)
        aXtraGrid = np.sort(np.unique(np.concatenate((aXtraGrid, temp_list))))

    return aXtraGrid


# ==============================================================================
# ============== Functions for generating state space grids  ===================
# ==============================================================================


def make_grid_exp_mult(ming, maxg, ng, timestonest=20, offset=0.0):
    r"""
    Makes a multi-exponentially spaced grid.
    If the function :math:`\ln(1+x)` were applied timestonest times, the grid would
    become linearly spaced. If timestonest is 0, the grid is exponentially spaced.
    If timestonest is -1, the grid is linearly spaced.

    NOTE: The bounds of the grid must be non-negative, else this function will
    return an invalid grid with NaNs in it. If you want a non-linearly spaced
    grid that spans negative numbers, use make_polynomial_grid or specify an offset.

    Parameters
    ----------
    ming : float
        Minimum value of the grid, which must be non-negative.
    maxg : float
        Maximum value of the grid, which must be greater than ming.
    ng : int
        The number of gridpoints
    timestonest : int, optional
        The number of times to nest the exponentiation; the default is 20.
    offset : float
        Offset added to the final grid, so it spans [ming+offset, maxg+offset].
        The default is zero.

    Returns
    -------
    points : np.array
        A multi-exponentially spaced grid.

    Notes
    -----
    Original Matab code can be found in Chris Carroll's
    [Solution Methods for Microeconomic Dynamic Optimization Problems]
    (https://www.econ2.jhu.edu/people/ccarroll/solvingmicrodsops/) toolkit.
    """
    if timestonest == -1:
        grid = np.linspace(ming, maxg, ng) + offset
        return grid
    if timestonest > 0:
        Lming = ming
        Lmaxg = maxg
        for j in range(timestonest):
            Lming = np.log(Lming + 1)
            Lmaxg = np.log(Lmaxg + 1)
        Lgrid = np.linspace(Lming, Lmaxg, ng)
        grid = Lgrid
        for j in range(timestonest):
            grid = np.exp(grid) - 1
    else:
        Lming = np.log(ming)
        Lmaxg = np.log(maxg)
        Lgrid = np.linspace(Lming, Lmaxg, ng)
        grid = np.exp(Lgrid)
    grid += offset
    return grid


def make_polynomial_grid(ming, maxg, ng, order=1.0):
    """
    Construct a polynomially spaced grid with chosen polynomial order.
    A uniformly spaced grid on [0,1] is raised to the chosen order, then linearly
    remapped to the specified interval. Supports any real valued grid bounds.

    Parameters
    ----------
    ming : float
        Lower bound of grid.
    maxg : float
        Upper bound of grid.
    ng : int
        Number of points in the grid.
    order : float, optional
        Polynomial spacing order for the grid. The default is 1.0, or linear.

    Returns
    -------
    grid : np.array
        Polynomial spaced grid on [ming, maxg] with ng points.
    """
    grid = np.linspace(0.0, 1.0, ng) ** order * (maxg - ming) + ming
    return grid


# ==============================================================================
# ============== Uncategorized general functions  ===================
# ==============================================================================


def _validate_percentiles(percentiles):
    """Default to ``[0.5]`` if ``None``; otherwise validate and return."""
    if percentiles is None:
        return [0.5]
    if (
        not isinstance(percentiles, (list, np.ndarray))
        or min(percentiles) <= 0
        or max(percentiles) >= 1
    ):
        raise ValueError(
            "Percentiles should be a list or numpy array of floats between 0 and 1"
        )
    return percentiles


def _sort_and_cum_dist(data, weights, presorted):
    """Sort ``data``/``weights`` if needed and return ``(data_sorted,
    weights_sorted, cum_dist)`` where ``cum_dist`` is the normalized cumulative
    weight."""
    if weights is None:
        weights = np.ones(data.size)
    if presorted:
        data_sorted = data
        weights_sorted = weights
    else:
        order = np.argsort(data)
        data_sorted = data[order]
        weights_sorted = weights[order]
    cum_dist = np.cumsum(weights_sorted) / np.sum(weights_sorted)
    return data_sorted, weights_sorted, cum_dist


def get_percentiles(data, weights=None, percentiles=None, presorted=False):
    """
    Calculates the requested percentiles of (weighted) data.  Median by default.

    Parameters
    ----------
    data : numpy.array
        A 1D array of float data.
    weights : np.array
        A weighting vector for the data.
    percentiles : [float]
        A list or numpy.array of percentiles to calculate for the data.  Each element should
        be in (0,1).
    presorted : boolean
        Indicator for whether data has already been sorted.

    Returns
    -------
    pctl_out : numpy.array
        The requested percentiles of the data.
    """
    percentiles = _validate_percentiles(percentiles)
    if data.size < 2:
        return np.zeros(np.array(percentiles).shape) + np.nan
    data_sorted, _, cum_dist = _sort_and_cum_dist(data, weights, presorted)
    inv_CDF = interp1d(cum_dist, data_sorted, bounds_error=False, assume_sorted=True)
    return inv_CDF(percentiles)


def get_lorenz_shares(data, weights=None, percentiles=None, presorted=False):
    """
    Calculates the Lorenz curve at the requested percentiles of (weighted) data.
    Median by default.

    Parameters
    ----------
    data : numpy.array
        A 1D array of float data.
    weights : numpy.array
        A weighting vector for the data.
    percentiles : [float]
        A list or numpy.array of percentiles to calculate for the data.  Each element should
        be in (0,1).
    presorted : boolean
        Indicator for whether data has already been sorted.

    Returns
    -------
    lorenz_out : numpy.array
        The requested Lorenz curve points of the data.
    """
    percentiles = _validate_percentiles(percentiles)
    data_sorted, weights_sorted, cum_dist = _sort_and_cum_dist(data, weights, presorted)
    temp = data_sorted * weights_sorted
    cum_data = np.cumsum(temp) / sum(temp)
    lorenzFunc = interp1d(cum_dist, cum_data, bounds_error=False, assume_sorted=True)
    return lorenzFunc(percentiles)


def get_gini(data, weights=None, presorted=False):
    """
    Calculates the Gini coefficient of (weighted) data: one minus twice the area
    under its Lorenz curve. It is zero when every value is the same, and (n-1)/n
    when one of n equally weighted values holds the whole total.

    Parameters
    ----------
    data : numpy.array
        A 1D array of nonnegative float data, with a positive total.
    weights : numpy.array
        A weighting vector for the data.
    presorted : boolean
        Indicator for whether data has already been sorted.

    Returns
    -------
    gini : float
        The Gini coefficient of the data.
    """
    data_sorted, weights_sorted, cum_dist = _sort_and_cum_dist(data, weights, presorted)
    cum_data = np.cumsum(data_sorted * weights_sorted)
    lorenz = cum_data / cum_data[-1]
    lorenz_below = np.concatenate(([0.0], lorenz[:-1]))
    weight_shares = np.diff(np.concatenate(([0.0], cum_dist)))
    return float(1.0 - np.sum(weight_shares * (lorenz + lorenz_below)))


def calc_subpop_avg(data, reference, cutoffs, weights=None):
    """
    Calculates the average of (weighted) data between cutoff percentiles of a
    reference variable.

    Parameters
    ----------
    data : numpy.array
        A 1D array of float data.
    reference : numpy.array
        A 1D array of float data of the same length as data.
    cutoffs : [(float,float)]
        A list of doubles with the lower and upper percentile bounds (should be
        in [0,1]).
    weights : numpy.array
        A weighting vector for the data.

    Returns
    -------
    slice_avg
        The (weighted) average of data that falls within the cutoff percentiles
        of reference.

    """
    if weights is None:  # Set equiprobable weights if none were given
        weights = np.ones(data.size)

    # Sort the data and generate a cumulative distribution
    order = np.argsort(reference)
    data_sorted = data[order]
    weights_sorted = weights[order]
    cum_dist = np.cumsum(weights_sorted) / np.sum(weights_sorted)
    cum_dist_below = np.concatenate(([0.0], cum_dist[:-1]))

    # For each set of cutoffs, calculate the average of data that falls within
    # the cutoff percentiles of reference. Each observation counts by the share
    # of its weight that lies between the cutoffs.
    slice_avg = []
    for bot, top in cutoffs:
        overlap = np.minimum(cum_dist, top) - np.maximum(cum_dist_below, bot)
        overlap = np.maximum(overlap, 0.0)
        slice_avg.append(np.sum(data_sorted * overlap) / np.sum(overlap))
    return slice_avg


def epanechnikov_kernel(x, ref_x, h=1.0):
    """
    The Epanechnikov kernel, which has been shown to be the most efficient kernel
    for non-parametric regression.

    Parameters
    ----------
    x : np.array
        Values at which to evaluate the kernel
    x_ref : float
        The reference point
    h : float
        Kernel bandwidth

    Returns
    -------
    out : np.array
        Kernel values at each value of x
    """
    u = (x - ref_x) / h  # Normalize distance by bandwidth
    out = 0.75 * (1.0 - u**2)
    out[np.abs(u) > 1.0] = 0.0  # Kernel = 0 outside [-1,1]
    return out


def triangle_kernel(x, ref_x, h=1.0):
    """
    The triangle or "hat" kernel.

    Parameters
    ----------
    x : np.array
        Values at which to evaluate the kernel
    x_ref : float
        The reference point
    h : float
        Kernel bandwidth

    Returns
    -------
    out : np.array
        Kernel values at each value of x
    """
    u = (x - ref_x) / h  # Normalize distance by bandwidth
    these = np.abs(u) <= 1.0  # Kernel = 0 outside [-1,1]
    out = np.zeros_like(u)  # Initialize kernel output
    out[these] = 1.0 - np.abs(u[these])  # Evaluate kernel
    return out


kernel_dict = {
    "epanechnikov": epanechnikov_kernel,
    "triangle": triangle_kernel,
    "hat": triangle_kernel,
}


def kernel_regression(x, y, bot=None, top=None, N=500, h=None, kernel="epanechnikov"):
    """
    Performs a non-parametric Nadaraya-Watson 1D kernel regression on given data
    with optionally specified range, number of points, and kernel bandwidth.

    Parameters
    ----------
    x : np.array
        The independent variable in the kernel regression.
    y : np.array
        The dependent variable in the kernel regression.
    bot : float
        Minimum value of interest in the regression; defaults to min(x).
    top : float
        Maximum value of interest in the regression; defaults to max(y).
    N : int
        Number of points to compute.
    h : float
        The bandwidth of the (Epanechnikov) kernel. To-do: GENERALIZE.

    Returns
    -------
    regression : LinearInterp
        A piecewise locally linear kernel regression: y = f(x).
    """
    # Fix omitted inputs
    if bot is None:
        bot = np.min(x)
    if top is None:
        top = np.max(x)
    if h is None:
        h = 2.0 * (top - bot) / float(N)  # This is an arbitrary default

    # Get kernel if possible
    try:
        kern = kernel_dict[kernel]
    except KeyError:
        raise ValueError(f"Can't find a kernel named '{kernel}'!") from None

    # Construct a local linear approximation
    x_vec = np.linspace(bot, top, num=N)
    # Evaluate the kernel for all evaluation points at once
    weights = kern(x[:, None], x_vec[None, :], h)
    weight_sums = np.sum(weights, axis=0)
    # Avoid division by zero when weights are extremely small
    weight_sums[weight_sums == 0] = np.nan
    y_vec = np.dot(weights.T, y) / weight_sums
    regression = interp1d(x_vec, y_vec, bounds_error=False, assume_sorted=True)
    return regression


def make_polynomial_params(coeffs, T, offset=0.0, step=1.0):
    """
    Make a T-length array of parameters using polynomial coefficients.

    Parameters
    ----------
    coeffs : [float]
        Arbitrary length list of polynomial coefficients.
    T : int
        Number of elements in the output.
    offset : float, optional
        Value at which the X values should start. The default is 0.0.
    step : float, optional
        Increment of the X values. The default is 1.0.

    Returns
    -------
    param_vals : np.array
        T-length array of parameter values calculated using the polynomial coefficients.
    """
    X = offset + step * np.arange(T)
    # np.polyval expects highest power first
    return np.polyval(coeffs[::-1], X)


@njit
def jump_to_grid_1D(m_vals, probs, Dist_mGrid):  # pragma: nocover
    """
    Distributes values onto a predefined grid, maintaining the means.


    Parameters
    ----------
    m_vals: np.array
            Market resource values

    probs: np.array
            Shock probabilities associated with combinations of m_vals.
            Can be thought of as the probability mass function  of (m_vals).

    dist_mGrid : np.array
            Grid over normalized market resources

    Returns
    -------
    probGrid.flatten(): np.array
             Probabilities of each gridpoint on the combined grid of market resources

    """

    probGrid = np.zeros(len(Dist_mGrid))
    mIndex = np.digitize(m_vals, Dist_mGrid) - 1
    mIndex[m_vals <= Dist_mGrid[0]] = -1
    mIndex[m_vals >= Dist_mGrid[-1]] = len(Dist_mGrid) - 1

    for i in range(len(m_vals)):
        if mIndex[i] == -1:
            mlowerIndex = 0
            mupperIndex = 0
            mlowerWeight = 1.0
            mupperWeight = 0.0
        elif mIndex[i] == len(Dist_mGrid) - 1:
            mlowerIndex = -1
            mupperIndex = -1
            mlowerWeight = 1.0
            mupperWeight = 0.0
        else:
            mlowerIndex = mIndex[i]
            mupperIndex = mIndex[i] + 1
            mlowerWeight = (Dist_mGrid[mupperIndex] - m_vals[i]) / (
                Dist_mGrid[mupperIndex] - Dist_mGrid[mlowerIndex]
            )
            mupperWeight = 1.0 - mlowerWeight

        probGrid[mlowerIndex] += probs[i] * mlowerWeight
        probGrid[mupperIndex] += probs[i] * mupperWeight

    return probGrid.flatten()


@njit
def jump_to_grid_2D(
    m_vals, perm_vals, probs, dist_mGrid, dist_pGrid
):  # pragma: nocover
    """
    Distributes values onto a predefined grid, maintaining the means. m_vals and perm_vals are realizations of market resources and permanent income while
    dist_mGrid and dist_pGrid are the predefined grids of market resources and permanent income, respectively. That is, m_vals and perm_vals do not necesarily lie on their
    respective grids. Returns probabilities of each gridpoint on the combined grid of market resources and permanent income.


    Parameters
    ----------
    m_vals: np.array
            Market resource values

    perm_vals: np.array
            Permanent income values

    probs: np.array
            Shock probabilities associated with combinations of m_vals and perm_vals.
            Can be thought of as the probability mass function  of (m_vals, perm_vals).

    dist_mGrid : np.array
            Grid over normalized market resources

    dist_pGrid : np.array
            Grid over permanent income
    Returns
    -------
    probGrid.flatten(): np.array
             Probabilities of each gridpoint on the combined grid of market resources and permanent income
    """

    probGrid = np.zeros((len(dist_mGrid), len(dist_pGrid)))

    # Maybe use np.searchsorted as opposed to np.digitize
    mIndex = (
        np.digitize(m_vals, dist_mGrid) - 1
    )  # Array indicating in which bin each values of m_vals lies in relative to dist_mGrid. Bins lie between between point of Dist_mGrid.
    # For instance, if mval lies between dist_mGrid[4] and dist_mGrid[5] it is in bin 4 (would be 5 if 1 was not subtracted in the previous line).
    mIndex[
        m_vals <= dist_mGrid[0]
    ] = -1  # if the value is less than the smallest value on dist_mGrid assign it an index of -1
    mIndex[m_vals >= dist_mGrid[-1]] = (
        len(dist_mGrid) - 1
    )  # if value if greater than largest value on dist_mGrid assign it an index of the length of the grid minus 1

    # the following three lines hold the same intuition as above
    pIndex = np.digitize(perm_vals, dist_pGrid) - 1
    pIndex[perm_vals <= dist_pGrid[0]] = -1
    pIndex[perm_vals >= dist_pGrid[-1]] = len(dist_pGrid) - 1

    for i in range(len(m_vals)):
        if (
            mIndex[i] == -1
        ):  # if mval is below smallest gridpoint, then assign it a weight of 1.0 for lower weight.
            mlowerIndex = 0
            mupperIndex = 0
            mlowerWeight = 1.0
            mupperWeight = 0.0
        elif (
            mIndex[i] == len(dist_mGrid) - 1
        ):  # if mval is greater than maximum gridpoint, then assign the following weights
            mlowerIndex = -1
            mupperIndex = -1
            mlowerWeight = 1.0
            mupperWeight = 0.0
        else:  # Standard case where mval does not lie past any extremes
            # identify which two points on the grid the mval is inbetween
            mlowerIndex = mIndex[i]
            mupperIndex = mIndex[i] + 1
            # Assign weight to the indices that bound the m_vals point. Intuitively, an mval perfectly between two points on the mgrid will assign a weight of .5 to the gridpoint above and below
            mlowerWeight = (
                (dist_mGrid[mupperIndex] - m_vals[i])
                / (dist_mGrid[mupperIndex] - dist_mGrid[mlowerIndex])
            )  # Metric to determine weight of gridpoint/index below. Intuitively, mvals that are close to gridpoint/index above are assigned a smaller mlowerweight.
            mupperWeight = 1.0 - mlowerWeight  # weight of gridpoint/ index above

        # Same logic as above except the weights here concern the permanent income grid
        if pIndex[i] == -1:
            plowerIndex = 0
            pupperIndex = 0
            plowerWeight = 1.0
            pupperWeight = 0.0
        elif pIndex[i] == len(dist_pGrid) - 1:
            plowerIndex = -1
            pupperIndex = -1
            plowerWeight = 1.0
            pupperWeight = 0.0
        else:
            plowerIndex = pIndex[i]
            pupperIndex = pIndex[i] + 1
            plowerWeight = (dist_pGrid[pupperIndex] - perm_vals[i]) / (
                dist_pGrid[pupperIndex] - dist_pGrid[plowerIndex]
            )
            pupperWeight = 1.0 - plowerWeight

        # Compute probabilities of each gridpoint on the combined market resources and permanent income grid by looping through each point on the combined market resources and permanent income grid,
        # assigning probabilities to each gridpoint based off the probabilities of the surrounding mvals and pvals and their respective weights placed on the gridpoint.
        # Note* probs[i] is the probability of mval AND pval occurring

        probGrid[mlowerIndex][plowerIndex] += (
            probs[i] * mlowerWeight * plowerWeight
        )  # probability of gridpoint below mval and pval
        probGrid[mlowerIndex][pupperIndex] += (
            probs[i] * mlowerWeight * pupperWeight
        )  # probability of gridpoint below mval and above pval
        probGrid[mupperIndex][plowerIndex] += (
            probs[i] * mupperWeight * plowerWeight
        )  # probability of gridpoint above mval and below pval
        probGrid[mupperIndex][pupperIndex] += (
            probs[i] * mupperWeight * pupperWeight
        )  # probability of gridpoint above mval and above pval

    return probGrid.flatten()


@njit(parallel=True)
def gen_tran_matrix_1D(
    dist_mGrid,
    bNext,
    shk_prbs,
    perm_shks,
    tran_shks,
    LivPrb,
    NewBornDist,
    PermGroFac=1.0,
):  # pragma: nocover
    """
    Computes Transition Matrix across normalized market resources.
    This function is built to non-stochastic simulate the IndShockConsumerType.
    This function is used exclusively when Harmenberg Neutral Measure is applied and/or if permanent income is not a state variable
    For more information, see https://econ-ark.org/materials/harmenberg-aggregation?launch

    Parameters
    ----------
    dist_mGrid : np.array
        Grid over normalized market resources

    bNext : np.array
        Grid over bank balances

    shk_prbs : np.array
        Array of shock probabilities over combinations of permanent and transitory shocks

    perm_shks : np.array
        Array of shocks to permanent income. Shocks should follow Harmenberg neutral measure

    tran_shks : np.array
        Array of shocks to transitory

    LivPrb : float
        Mass carried by survivors; newborns take the complement. This is the
        probability of not dying, times the survivors' income-weighted growth
        relative to newborns under the Harmenberg neutral measure with mortality
        (see NewKeynesianConsumerType._neutral_measure_surv_growth).

    NewBornDist : np.array
        array representing distribution of newborns across grid of normalized market resources and grid of permanent income.

    PermGroFac : float
        Deterministic permanent income growth factor this period; it divides the
        continuation of normalized bank balances along with the permanent shock.

    Returns
    -------
    TranMatrix : np.array
        Transition Matrix over normalized market resources grid.


    """

    TranMatrix = np.zeros((len(dist_mGrid), len(dist_mGrid)))
    for i in prange(len(dist_mGrid)):
        mNext_ij = (
            bNext[i] / (PermGroFac * perm_shks) + tran_shks
        )  # Compute next period's market resources given todays bank balances bnext[i]
        TranMatrix[:, i] += (
            LivPrb * jump_to_grid_1D(mNext_ij, shk_prbs, dist_mGrid)
            + (1.0 - LivPrb) * NewBornDist
        )  # this is the transition matrix if given you are unemployed today and unemployed tomorrow so you assume the unemployed consumption policy
    return TranMatrix


@njit(parallel=True)
def gen_tran_matrix_2D(
    dist_mGrid,
    dist_pGrid,
    bNext,
    shk_prbs,
    perm_shks,
    tran_shks,
    LivPrb,
    NewBornDist,
    PermGroFac=1.0,
):  # pragma: nocover
    """
    Computes Transition Matrix over normalized market resources and permanent income.
    This function is built to non-stochastic simulate the IndShockConsumerType.

    Parameters
    ----------
    dist_mGrid : np.array
        Grid over normalized market resources

    dist_pGrid : np.array
        Grid over permanent income

    bNext : np.array
        Grid over bank balances

    shk_prbs : np.array
        Array of shock probabilities over combinations of perm and tran shocks

    perm_shks : np.array
        Array of shocks to permanent income

    tran_shks : np.array
        Array of shocks to transitory income

    LivPrb : float
        Probability of not dying

    NewBornDist : np.array
         array representing distribution of newborns across grid of normalized market resources and grid of permanent income.

    PermGroFac : float
        Deterministic permanent income growth factor this period; it multiplies
        the permanent shock in both the level of permanent income and the
        continuation of normalized bank balances.

    Returns
    -------
    TranMatrix : np.array
        Transition Matrix over normalized market resources grid and permanent income grid
    """
    TranMatrix = np.zeros(
        (len(dist_mGrid) * len(dist_pGrid), len(dist_mGrid) * len(dist_pGrid))
    )
    for i in prange(len(dist_mGrid)):
        mNext_ij = (
            bNext[i] / (PermGroFac * perm_shks) + tran_shks
        )  # Compute next period's market resources given todays bank balances bnext[i]
        for j in prange(len(dist_pGrid)):
            pNext_ij = (
                dist_pGrid[j] * PermGroFac * perm_shks
            )  # Computes next period's permanent income level by applying growth and the permanent income shock
            TranMatrix[:, i * len(dist_pGrid) + j] += (
                LivPrb
                * jump_to_grid_2D(mNext_ij, pNext_ij, shk_prbs, dist_mGrid, dist_pGrid)
                + (1.0 - LivPrb) * NewBornDist
            )  # this is the transition matrix if given you are unemployed today and unemployed tomorrow so you assume the unemployed consumption policy
    return TranMatrix


# ==============================================================================
# ============== Some basic plotting tools  ====================================
# ==============================================================================


def _plot_functions_grid(
    functions, bottom, top, N, legend_kwds, xlabel, ylabel, x_grid, evaluate
):
    """Plot one or more 1D ``functions`` over ``[bottom, top]``.

    ``x_grid(bottom, top, N)`` produces the abscissa, and
    ``evaluate(function, x)`` returns the ordinate values.
    """
    import matplotlib.pyplot as plt

    plt.ion()
    function_list = functions if type(functions) == list else [functions]
    for function in function_list:
        x = x_grid(bottom, top, N)
        plt.plot(x, evaluate(function, x))
    plt.xlim([bottom, top])
    if xlabel is not None:
        plt.xlabel(xlabel)
    if ylabel is not None:
        plt.ylabel(ylabel)
    if legend_kwds is not None:
        plt.legend(**legend_kwds)
    plt.show(block=False)


def plot_funcs(
    functions, bottom, top, N=1000, legend_kwds=None, xlabel=None, ylabel=None
):
    """
    Plots 1D function(s) over a given range.

    Parameters
    ----------
    functions : [function] or function
        A single function, or a list of functions, to be plotted.
    bottom : float
        The lower limit of the domain to be plotted.
    top : float
        The upper limit of the domain to be plotted.
    N : int
        Number of points in the domain to evaluate.
    legend_kwds: None or dictionary
        If not None, the keyword dictionary to pass to plt.legend
    xlabel : None or str
        Optional horizontal axis label.
    ylabel : None or str
        Optional vertical axis label.

    Returns
    -------
    none
    """
    _plot_functions_grid(
        functions,
        bottom,
        top,
        N,
        legend_kwds,
        xlabel,
        ylabel,
        x_grid=lambda b, t, n: np.linspace(b, t, n, endpoint=True),
        evaluate=lambda f, x: f(x),
    )


def plot_funcs_der(
    functions, bottom, top, N=1000, legend_kwds=None, xlabel=None, ylabel=None
):
    """
    Plots the first derivative of 1D function(s) over a given range.

    Parameters
    ----------
    function : function
        A function or list of functions, the derivatives of which are to be plotted.
    bottom : float
        The lower limit of the domain to be plotted.
    top : float
        The upper limit of the domain to be plotted.
    N : int
        Number of points in the domain to evaluate.
    legend_kwds: None or dictionary
        If not None, the keyword dictionary to pass to plt.legend
    xlabel : None or str
        Optional horizontal axis label.
    ylabel : None or str
        Optional vertical axis label.

    Returns
    -------
    none
    """
    _plot_functions_grid(
        functions,
        bottom,
        top,
        N,
        legend_kwds,
        xlabel,
        ylabel,
        x_grid=lambda b, t, n: np.arange(b, t, (t - b) / n),
        evaluate=lambda f, x: f.derivative(x),
    )


def plot_func_slices(
    func,
    bot,
    top,
    N=1000,
    xdim=0,
    zdim=1,
    zmin=None,
    zmax=None,
    zn=11,
    zorder=1.0,
    Z=None,
    const=None,
    legend_kwds=None,
    xlabel=None,
    ylabel=None,
):
    """
    Plots "slices" of a function with more than one argument. User specifies
    range of the "x" (horizontal) dimension and selects which other dimension
    is "z". Can specify set of z values explicitly with list Z or describe an
    exponentially spaced grid with zmin, zmax, (zn, zorder).

    Parameters
    ----------
    func : callable
        The function whose slices are to be plotted. Must take more than one argument.
    bot : float
        Lowest value in the xdim to plot.
    top : float
        Highest value in the xdim to plot.
    N : int
        Number of x values to plot for each slice (default 1000).
    xdim : int
        Index of the input that serves as "x", the horizontal plot dimension (default 0).
    zdim : int
        Index of the input that serves as "z", which is varied for each slice plotted (default 1).
    zmin : None or float
        If specified, the lowest value of z that will be plotted.
    zmax : None or float
        If specified, the highest value of z that will be plotted.
    zn : int
        The number of slices to plot if zmin and zmax are specified (default 11).
    zorder : float
        The exponential order of the set of z values, if zmin and zmax are specified (default 1.0).
    Z : None or [float]
        A user-specified list (or array) of z values. Cannot be used of zmin and zmax are provided.
    const : None or [float]
        Constant values at which to hold fixed function arguments *other* than x and z.
        E.g. if user wants to plot f(x, 3.0, z, 5.0), they specify xdim=0, zdim=2, const=[3.0, 5.0].
    legend_kwds: None or dictionary
        If not None, the keyword dictionary to pass to plt.legend
    xlabel : None or str
        Optional horizontal axis label.
    ylabel : None or str
        Optional vertical axis label.

    Returns
    -------
    None
    """
    import matplotlib.pyplot as plt

    plt.ion()

    if xdim == zdim:
        raise ValueError("xdim and zdim cannot refer to the same argument!")

    # Check whether the set for z has been correctly specified
    if (zmin is not None) and (zmax is not None):
        if Z is None:
            if zmax > zmin:
                Z = make_polynomial_grid(zmin, zmax, zn, order=zorder)
            else:
                raise ValueError("zmax must be greater than zmin!")
        else:
            raise ValueError(
                "Cannot provide set Z if zmin and zmax are also specified!"
            )
    if Z is None:
        raise ValueError("Must specify set Z or grid of z with zmin and zmax!")

    # Build the vectors of x values and constant values
    X = np.linspace(bot, top, num=N)
    if const is not None:
        Q = [const[j] * np.ones(N) for j in range(len(const))]
    else:
        Q = []
    D = 2 + len(Q)

    # Assemble a list of function arguments in the right order, leaving z blank
    args = []
    i = 0
    for d in range(D):
        if d == xdim:
            args.append(X)
        elif d == zdim:
            args.append(None)
        else:
            args.append(Q[i])
            i += 1

    # Plot a slice for each z in Z
    for j in range(len(Z)):
        z = Z[j]
        args[zdim] = z * np.ones(N)
        plt.plot(X, func(*args))

    # Format and display the figure
    plt.xlim(bot, top)
    if xlabel is not None:
        plt.xlabel(xlabel)
    if ylabel is not None:
        plt.ylabel(ylabel)
    if legend_kwds is not None:
        plt.legend(**legend_kwds)
    plt.show(block=False)


def plot_SSJ(jac, S, outcome=None, shock=None, t_max=None):
    """
    Plots selected columns of an HA-SSJ matrix.

    Parameters
    ----------
    jac : np.array
        T x T array representing an HA-SSJ matrix.
    S : int | Sequence[int]
        Which columns of the SSJ should be plotted, representing how many periods
        ahead the shock happens after announcement at t=0.
    outcome : str, optional
        The name or description of the outcome to be plotted.
    shock : str, optional
        The name or description of the variable that is shocked at t=s.
    t_max : int, optional
        Optional last period t to plot, truncating the graph to the right.

    Returns
    -------
    None
    """
    import matplotlib.pyplot as plt

    plt.ion()

    top = jac.shape[0] + 1 if t_max is None else t_max + 1
    if isinstance(S, (int, np.integer)) and not isinstance(S, bool):
        S = [S]
    for s in S:
        plt.plot(jac[:, s], "-", label="s=" + str(s))
    plt.legend()
    plt.xlabel(r"time $t$")
    if outcome is None:
        plt.ylabel("rate of change")
    else:
        plt.ylabel("rate of change of " + outcome)
    if outcome is not None and shock is not None:
        plt.title("SSJ for " + outcome + " with respect to " + shock + r" at time $s$")
    elif shock is not None:
        plt.title("SSJ with respect to " + shock + r" at time $s$")
    elif outcome is not None:
        plt.title("SSJ for " + outcome + r" for a shock at time $s$")
    plt.tight_layout()
    plt.xlim(-1, top)
    plt.show(block=False)


###############################################################################


def determine_platform():  # pragma: nocover
    """
    Utility function to return the platform currenlty in use.

    Returns
    ---------
    pf: str
        'darwin' (MacOS), 'debian'(debian Linux) or 'win' (windows)
    """
    import platform

    pform = platform.system().lower()
    if "darwin" in pform:
        pf = "darwin"  # MacOS
    elif "debian" in pform:
        pf = "debian"  # Probably cloud (MyBinder, CoLab, ...)
    elif "ubuntu" in pform:
        pf = "debian"  # Probably cloud (MyBinder, CoLab, ...)
    elif "win" in pform:
        pf = "win"
    elif "linux" in pform:
        pf = "linux"
    else:
        raise ValueError("Not able to find out the platform.")
    return pf


def test_latex_installation(pf):  # pragma: no cover
    """Test to check if latex is installed on the machine.

    Parameters
    -----------
    pf: str (platform)
        output of determine_platform()

    Returns
    --------
    bool: Boolean
        True if latex found, else installed in the case of debian
        otherwise ImportError raised to direct user to install latex manually
    """
    # Test whether latex is installed (some of the figures require it)
    latexExists = False

    if shutil.which("latex"):
        latexExists = True
        return True

    if not latexExists:
        print("Some of the figures below require a full installation of LaTeX")
        # If running on Mac or Win, user can be assumed to be able to install
        # any missing packages in response to error messages; but not on cloud
        # so load LaTeX by hand (painfully slowly)
        if "debian" in pf:  # CoLab and MyBinder are both ubuntu
            print("Installing LaTeX now; please wait 3-5 minutes")
            from IPython.utils import io

            with io.capture_output() as captured:  # Hide hideously long output
                os.system("apt-get update")
                os.system(
                    "apt-get install texlive texlive-latex-extra texlive-xetex dvipng"
                )
                latexExists = True
            return True
        else:
            raise ImportError(
                "Please install a full distribution of LaTeX on your computer then rerun. \n \
            A full distribution means textlive, texlive-latex-extras, texlive-xetex, dvipng, and ghostscript"
            )


def in_ipynb():
    """If the ipython process contains 'terminal' assume not in a notebook.

    Returns
    --------
    bool: Boolean
          True if called from a jupyter notebook, else False
    """
    try:
        if "terminal" in str(type(get_ipython())):
            return False
        else:
            return True
    except NameError:
        return False


def setup_latex_env_notebook(pf, latexExists):  # pragma: nocover
    """This is needed for use of the latex_envs notebook extension
    which allows the use of environments in Markdown.

    Parameters
    -----------
    pf: str (platform)
        output of determine_platform()
    """
    import os

    import matplotlib.pyplot as plt

    plt.rc("font", family="serif")
    plt.rc("text", usetex=latexExists)
    if latexExists:
        latex_preamble = (
            r"\usepackage{amsmath}\usepackage{amsfonts}"
            r"\usepackage[T1]{fontenc}"
            r"\providecommand{\Ex}{\mathbb{E}}"
            r"\providecommand{\StE}{\check}"
            r"\providecommand{\Trg}{\hat}"
            r"\providecommand{\PermGroFac}{\Gamma}"
            r"\providecommand{\cLev}{\pmb{\mathrm{c}}}"
            r"\providecommand{\mLev}{\pmb{\mathrm{m}}}"
            r"\providecommand{\Rfree}{\mathsf{R}}"
            r"\providecommand{\DiscFac}{\beta}"
            r"\providecommand{\CRRA}{\rho}"
            r"\providecommand{\MPC}{\kappa}"
            r"\providecommand{\UnempPrb}{\wp}"
        )
        # Latex expects paths to be separated by /. \ might result in pieces
        # being interpreted as commands.
        latexdefs_path = os.getcwd().replace(os.path.sep, "/") + "/latexdefs.tex"
        if os.path.isfile(latexdefs_path):
            latex_preamble = latex_preamble + r"\input{" + latexdefs_path + r"}"
        else:  # the required latex_envs package needs this file to exist even if it is empty
            from pathlib import Path

            Path(latexdefs_path).touch()
        plt.rcParams["text.latex.preamble"] = latex_preamble


def make_figs(figure_name, saveFigs, drawFigs, target_dir="Figures"):
    """Utility function to save figure in multiple formats and display the image.

    Parameters
    ----------
    figure_name: str
                name of the figure
    saveFigs: bool
              True if the figure needs to be written to disk else False
    drawFigs: bool
              True if the figure should be displayed using plt.draw()
    target_dir: str, default = 'Figures/'
              Name of folder to save figures to in the current directory

    """
    import matplotlib.pyplot as plt

    if saveFigs:
        import os

        # Where to put any figures that the user wants to save
        my_file_path = os.getcwd()  # Find pathname to this file:
        Figures_dir = os.path.join(
            my_file_path, f"{target_dir}"
        )  # LaTeX document assumes figures will be here
        if not os.path.exists(Figures_dir):
            os.makedirs(Figures_dir)  # If dir does not exist, create it
        # Save the figures in several formats
        print(f"Saving figure {figure_name} in {target_dir}")
        plt.savefig(
            os.path.join(target_dir, f"{figure_name}.jpg"),
            # metadata is not supported for jpg
        )  # For web/html
        plt.savefig(
            os.path.join(target_dir, f"{figure_name}.png"),
            metadata={"CreationDate": None},
        )  # For web/html
        plt.savefig(
            os.path.join(target_dir, f"{figure_name}.pdf"),
            metadata={"CreationDate": None},
        )  # For LaTeX
        plt.savefig(
            os.path.join(target_dir, f"{figure_name}.svg"),
            metadata={"Date": None},
        )  # For html5
    # Make sure it's possible to plot it by checking for GUI
    if drawFigs and find_gui():
        plt.ion()  # Counterintuitively, you want interactive mode on if you don't want to interact
        plt.draw()  # Change to false if you want to pause after the figure
        plt.pause(2)


def find_gui():
    """Quick fix to check if matplotlib is running in a GUI environment.

    Returns
    -------
    bool: Boolean
          True if it's a GUI environment, False if not.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    if plt.get_backend() == "Agg":
        return False
    return True


def benchmark(
    agent, sort_by="tottime", max_print=10, filename="restats", return_output=False
):  # pragma: nocover
    """
    Profiling tool for HARK models. Calling `benchmark` on agents calls the solver for
    the agents and provides time to solve as well as the top `max_print` function calls
    in terms of  `sort_by`. Optionally allows for saving a text copy of the profile
    as well as returning the `Stats` object for further inspection.

    For more details on the python profilers, see
    https://docs.python.org/3/library/profile.html#the-stats-class

    Parameters
    ----------
    agent: AgentType
            A HARK AgentType with a solve() method.
    sort_by: string
            A string to sort the stats by.
    max_print: int
            Number of lines to print
    filename: string
            Optional filename to save output.
    return_output: bool
            Boolean to determine whether Stats object should be returned.

    Returns
    -------
    stats: Stats (optional)
          Profiling object with call statistics.
    """
    cProfile.run("agent.solve()", filename)
    stats = pstats.Stats(filename)
    stats.strip_dirs()
    stats.sort_stats(sort_by)
    stats.print_stats(max_print)
    if return_output:
        return stats


simpledec = re.compile(r"\d*\.\d{8,20}")


def mround(match):
    return f"{float(match.group()):.5f}"


def round_in_file(filename):  # pragma: nocover
    with open(filename, "r+") as file:
        filetext = file.read()
        filetext = re.sub(simpledec, mround, filetext)
        file.seek(0)
        file.write(filetext)
        file.truncate()


def files_in_dir(mypath):
    return [
        os.path.join(mypath, f)
        for f in os.listdir(mypath)
        if os.path.isfile(os.path.join(mypath, f))
    ]


def anderson_accelerate(
    sweep,
    x0,
    depth=20,
    tol=1e-10,
    maxit=10000,
    lo=None,
    hi=None,
    mix_cap=10.0,
    verbose=False,
):
    """Find a fixed point of ``sweep`` by Anderson mixing of its iterates.

    Plain iteration ``x <- sweep(x)`` of a contraction converges at the rate
    of its modulus, which for the stationary consumption problem approaches
    one at the growth impatience edge.  Anderson mixing extrapolates from the
    last ``depth`` residuals ``f = sweep(x) - x``: the next iterate is
    ``sweep(x) - dG @ gamma`` with ``gamma`` the least-squares solution of
    ``dF @ gamma = f`` over the stored residual differences (type-II mixing
    with mixing parameter one).  Each step costs one evaluation of ``sweep``.

    The least squares is weighted by ``1 / (1 + |x|)`` entry by entry, so
    that entries of different scale are fitted alike, and the mixing
    coefficients are capped at ``mix_cap`` in absolute value, which stops the
    first steps from extrapolating far beyond the history they rest on.
    Convergence is confirmed by one plain step before returning, since a
    mixed iterate can have a small residual without being near the fixed
    point.  Two more cheap safeguards keep the mixing from wandering:
    iterates are clipped to ``[lo, hi]`` when bounds are given, and when an
    evaluation is not finite the history is dropped and the iteration restarts
    from the last iterate with a finite image.

    Parameters
    ----------
    sweep : callable
        Maps a one-dimensional array to an array of the same shape.
    x0 : array_like
        Starting point.
    depth : int
        Number of past residual differences mixed; the vector's length caps
        what is useful, and smooth maps reward a deeper memory.
    tol : float
        Convergence threshold on the move ``max |sweep(x) - x|``, the largest
        change of any entry (the same measure as HARK's distance between
        successive solutions of an infinite-horizon problem).
    maxit : int
        Maximum number of evaluations of ``sweep``.
    lo, hi : float or array_like, optional
        Bounds applied to every iterate.
    mix_cap : float
        Largest mixing coefficient allowed; a larger solution is scaled down.
    verbose : bool
        Print the move for the first three steps and every 25th step after.

    Returns
    -------
    x : np.array
        The last iterate; when ``converged``, the image of a plain step that
        confirmed the threshold.
    info : dict
        ``sweeps`` (evaluations of ``sweep``), ``converged``, ``move`` (the
        last move) and ``restarts`` (number of history resets).
    """
    x = np.array(x0, dtype=float).ravel()

    def clip(v):
        return v if lo is None and hi is None else np.clip(v, lo, hi)

    def evaluate(v):
        return np.asarray(sweep(v), dtype=float).ravel()

    G_hist = []
    F_hist = []
    restarts = 0
    move = np.inf
    x_good = None
    next_Gx = None
    sweeps = 0
    while sweeps < maxit:
        if next_Gx is None:
            sweeps += 1
            Gx = evaluate(x)
        else:
            Gx, next_Gx = next_Gx, None
        if not np.all(np.isfinite(Gx)):
            if x_good is None:
                break
            # A mixed iterate left the map's domain: restart from the last
            # iterate with a finite image, with a plain step.
            G_hist, F_hist = [], []
            restarts += 1
            x, x_good = x_good, None
            continue
        f = Gx - x
        move = float(np.max(np.abs(f)))
        if verbose and (sweeps <= 3 or sweeps % 25 == 0):
            print(f"anderson sweep {sweeps}: move {move:.3e}")
        x_good = x
        G_hist.append(Gx)
        F_hist.append(f)
        if len(F_hist) > depth + 1:
            G_hist.pop(0)
            F_hist.pop(0)
        if move < tol:
            # Confirm with one plain step before returning: a mixed iterate can
            # have a small residual without being close to the fixed point.
            x_c = clip(Gx)
            sweeps += 1
            G2 = evaluate(x_c)
            if not np.all(np.isfinite(G2)):
                return x_c, {
                    "sweeps": sweeps,
                    "converged": True,
                    "move": move,
                    "restarts": restarts,
                }
            move_c = float(np.max(np.abs(G2 - x_c)))
            if move_c < tol:
                return clip(G2), {
                    "sweeps": sweeps,
                    "converged": True,
                    "move": move_c,
                    "restarts": restarts,
                }
            # Not confirmed: carry on from the plain step, whose image is known.
            x, next_Gx = x_c, G2
            continue
        if len(F_hist) == 1:
            x = clip(Gx)
            continue
        dF = np.column_stack(
            [F_hist[i + 1] - F_hist[i] for i in range(len(F_hist) - 1)]
        )
        dG = np.column_stack(
            [G_hist[i + 1] - G_hist[i] for i in range(len(G_hist) - 1)]
        )
        weight = 1.0 / (1.0 + np.abs(x))
        gamma = np.linalg.lstsq(dF * weight[:, None], f * weight, rcond=None)[0]
        largest = float(np.max(np.abs(gamma)))
        if largest > mix_cap:
            gamma *= mix_cap / largest
        x_new = Gx - dG @ gamma
        if np.all(np.isfinite(x_new)):
            x = clip(x_new)
        else:
            G_hist, F_hist = [], []
            restarts += 1
            x = clip(Gx)
    return clip(x), {
        "sweeps": sweeps,
        "converged": False,
        "move": move,
        "restarts": restarts,
    }
