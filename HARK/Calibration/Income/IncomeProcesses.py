"""
This file has various classes and functions for constructing income processes.
"""

import numpy as np
from scipy.stats import norm
from HARK.metric import MetricObject
from HARK.distributions import (
    add_discrete_outcome,
    add_discrete_outcome_constant_mean,
    combine_indep_dstns,
    DiscreteDistribution,
    DiscreteDistributionLabeled,
    IndexDistribution,
    LogNormalMeanOne,
    LogNormalTruncatedMeanOne,
    LogNormalTruncatedJumplessMeanOne,
    LogNormal,
    PointMassAtInfimum,
    Uniform,
    make_tauchen_ar1,
)
from HARK.interpolation import IdentityFunction, LinearInterp
from HARK.utilities import get_percentiles, make_polynomial_params


def _split_lifecycle_lengths(T_cycle, T_retire):
    """Return ``(normal_length, retire_length)`` for a lifecycle income process."""
    if T_retire > 0:
        return T_retire, T_cycle - T_retire
    return T_cycle, 0


def _build_lifecycle_unemployment_lists(
    normal_length,
    retire_length,
    UnempPrb,
    IncUnemp,
    UnempPrbRet,
    IncUnempRet,
):
    """
    Build per-period unemployment probability and income lists.

    Accepts either scalar (float/int/None) values that change only at
    retirement, or pre-built lists of length ``T_cycle``. Raises with a
    descriptive message otherwise.
    """
    scalars = [UnempPrb, IncUnemp, UnempPrbRet, IncUnempRet]
    if all(isinstance(x, (float, int)) or x is None for x in scalars):
        UnempPrb_list = [UnempPrb] * normal_length + [UnempPrbRet] * retire_length
        IncUnemp_list = [IncUnemp] * normal_length + [IncUnempRet] * retire_length
    elif all(isinstance(x, list) for x in [UnempPrb, IncUnemp]):
        UnempPrb_list = UnempPrb
        IncUnemp_list = IncUnemp
    else:
        raise Exception(
            "Unemployment must be specified either using floats for UnempPrb, "
            "IncUnemp, UnempPrbRet, and IncUnempRet, in which case the "
            "unemployment probability and income change only with retirement, or "
            "using lists of length T_cycle for UnempPrb and IncUnemp, specifying "
            "each feature at every age."
        )
    return UnempPrb_list, IncUnemp_list


def _build_lifecycle_conditional(
    T_cycle,
    T_retire,
    UnempPrb,
    IncUnemp,
    UnempPrbRet,
    IncUnempRet,
    PermShkStd,
    TranShkStd,
    PermShkCount,
    TranShkCount,
    neutral_measure,
):
    """Build the ``conditional`` dict for ``IndexDistribution`` from raw inputs.

    Shared by ``construct_lognormal_income_process_unemployment`` and
    ``construct_HANK_lognormal_income_process_unemployment``.
    """
    normal_length, retire_length = _split_lifecycle_lengths(T_cycle, T_retire)
    UnempPrb_list, IncUnemp_list = _build_lifecycle_unemployment_lists(
        normal_length, retire_length, UnempPrb, IncUnemp, UnempPrbRet, IncUnempRet
    )
    PermShkCount_list, TranShkCount_list, neutral_measure_list = (
        _build_lifecycle_shock_count_lists(
            normal_length, retire_length, PermShkCount, TranShkCount, neutral_measure
        )
    )
    return {
        "sigma_Perm": PermShkStd,
        "sigma_Tran": TranShkStd,
        "n_approx_Perm": PermShkCount_list,
        "n_approx_Tran": TranShkCount_list,
        "neutral_measure": neutral_measure_list,
        "UnempPrb": UnempPrb_list,
        "IncUnemp": IncUnemp_list,
    }


def _expand_expense_shock_schedule(shock_groups):
    """Build the per-age expense shock distribution list.

    ``shock_groups`` holds 9 shock distributions, one per age band of the
    source data (51-55, 56-60, 61-65, 66-70, 71-75, 76-80, 81-85, 86-90, 91+).
    Positions 0-49 of the result are ``None``; each of the first eight groups
    then fills 5 consecutive positions and the last fills 31, for a total
    length of 121.

    The band labels are the source data's age ranges, not position indices:
    the offset between list position and calendar age follows the caller's
    age convention.
    """
    out = 50 * [None]
    for shks in shock_groups[:-1]:
        out += 5 * [np.array(shks)]
    out += 31 * [np.array(shock_groups[-1])]
    return out


def _build_lifecycle_shock_count_lists(
    normal_length,
    retire_length,
    PermShkCount,
    TranShkCount,
    neutral_measure,
):
    """Build per-period shock count and neutral-measure lists for the lifecycle."""
    PermShkCount_list = [PermShkCount] * normal_length + [1] * retire_length
    TranShkCount_list = [TranShkCount] * normal_length + [1] * retire_length
    neutral_measure_list = [neutral_measure] * len(PermShkCount_list)
    return PermShkCount_list, TranShkCount_list, neutral_measure_list


class BinaryIncShkDstn(DiscreteDistribution):
    """
    A one period income shock distribution (transitory, permanent, or other)
    with only two outcomes. One probability and value are specified, and the
    other is implied to make it a mean one distribution.

    Parameters
    ----------
    shk_prob : float
        Probability of one of the income shock outcomes.
    shk_val : float
        Value of the specified income shock outcome.
    seed : int, optional
        Random seed. The default is 0.

    Returns
    -------
    ShkDstn : DiscreteDistribution
        Binary income shock distribuion.
    """

    def __init__(self, shk_prob, shk_val, seed=0):
        if shk_prob > 1.0 or shk_prob < 0.0:
            raise ValueError("Shock probability must be between 0 and 1!")

        other_prob = 1.0 - shk_prob
        other_val = (1.0 - shk_prob * shk_val) / other_prob
        probs = [shk_prob, other_prob]
        vals = [shk_val, other_val]
        super().__init__(pmv=probs, atoms=vals, seed=seed)


# The laws a bounded income shock can follow, by how its tails are treated
_SHOCK_TAILS = {
    "truncated": LogNormalTruncatedMeanOne,
    "jumpless": LogNormalTruncatedJumplessMeanOne,
}


# The default bounds of an income shock's log where the model integrates against
# the shocks' continuous laws (IncShkExpectation "continuous"), in standard
# deviations of the underlying normal, by how its tails are treated: the
# jumpless law, the default there, is cut off at -3, where its density is zero,
# and has no upper bound unless one is given; the truncated distribution is cut off at
# +-3. Where the model
# sums over the atoms, a bound left None is no bound. An infinite bound is no
# bound.
SHOCK_BOUND_DEFAULT = {"truncated": 3.0, "jumpless": 3.0}


def _shock_bounds(inf, sup, tails):
    """
    The bounds of an income shock's log, in standard deviations, for the
    treatment of its tails: a bound left None takes SHOCK_BOUND_DEFAULT's value
    for tails, below and above, and an infinite bound is no bound (None here).
    The jumpless distribution takes no upper bound by default: one left None is none,
    and a finite one given makes it jumpless at both bounds.
    """
    bound = SHOCK_BOUND_DEFAULT[tails]
    inf = -bound if inf is None else float(inf)
    if tails == "jumpless" and sup is None:
        sup = np.inf
    sup = bound if sup is None else float(sup)
    return (None if np.isneginf(inf) else inf), (None if np.isposinf(sup) else sup)


def _check_tails(tails):
    """Refuse a treatment of the tails other than those in _SHOCK_TAILS."""
    if tails not in _SHOCK_TAILS:
        raise ValueError(
            "The tails of a bounded income shock must be one of "
            + ", ".join(repr(name) for name in _SHOCK_TAILS)
            + ", not "
            + repr(tails)
            + "."
        )


def _check_bound(name, bound):
    """Refuse a bound that is not a number, an infinite value or None."""
    if bound is not None and np.isnan(float(bound)):
        raise ValueError(
            f"{name} is nan: a bound must be a number, an infinite value or None."
        )


def _bounds_by_period(name, bound, T_cycle):
    """
    A shock's bound in each of the T_cycle periods, as the income constructor
    takes it: one number (or None) for every period, or a list with one for each
    period, as PermShkStd and TranShkStd are given. A list of another length, or
    a bound that is nan, is refused.
    """
    if bound is None or np.ndim(bound) == 0:
        bounds = [bound] * T_cycle
    else:
        bounds = list(bound)
        if len(bounds) != T_cycle:
            raise ValueError(
                f"{name} has {len(bounds)} entries: give one number for every "
                f"period, or one for each of the T_cycle = {T_cycle} periods."
            )
    for bound in bounds:
        _check_bound(name, bound)
    return [None if bound is None else float(bound) for bound in bounds]


def _income_shock_bounds(
    T_cycle,
    PermShk_inf,
    PermShk_sup,
    TranShk_inf,
    TranShk_sup,
    PermShk_tails,
    TranShk_tails,
    IncShkExpectation="atoms",
):
    """
    The bounds of the permanent and transitory shocks' logs for an income
    constructor, in each of the T_cycle periods: each bound by period
    (_bounds_by_period), with the tails, as lists of the one-period
    distributions' keywords; empty where neither shock is bounded in any period.
    Where the model sums over the atoms (IncShkExpectation "atoms"), None, the
    default, or an infinite bound is no bound on that side. Where it integrates
    against the continuous laws ("continuous"), a bound left None takes the
    default for its tails (_shock_bounds), since that expectation needs laws
    bounded below.
    """
    _check_tails(PermShk_tails)
    _check_tails(TranShk_tails)
    bounds = {
        name: _bounds_by_period(name, bound, T_cycle)
        for name, bound in (
            ("PermShk_inf", PermShk_inf),
            ("PermShk_sup", PermShk_sup),
            ("TranShk_inf", TranShk_inf),
            ("TranShk_sup", TranShk_sup),
        )
    }
    if IncShkExpectation == "continuous":
        for shock, tails in (("PermShk", PermShk_tails), ("TranShk", TranShk_tails)):
            for t in range(T_cycle):
                bounds[shock + "_inf"][t], bounds[shock + "_sup"][t] = _shock_bounds(
                    bounds[shock + "_inf"][t], bounds[shock + "_sup"][t], tails
                )
    if all(bound is None for period in bounds.values() for bound in period):
        return {}
    bounds["PermShk_tails"] = [PermShk_tails] * T_cycle
    bounds["TranShk_tails"] = [TranShk_tails] * T_cycle
    return bounds


def _shock_tails(tails, IncShkExpectation="atoms"):
    """
    The treatment of a bounded income shock's tails: tails, or where it is None
    the default for the expectation the model takes over the shocks. Where it
    sums over their atoms the default is "truncated". Where it integrates
    against their continuous laws (IncShkExpectation "continuous") the default
    is "jumpless": a truncated law's density jumps at its bound, and the
    solution inherits the jump, as a jump in the second derivative of the
    consumption function where next period's kink is reached through the
    bound; the jumpless law's density is zero there.
    """
    if tails is None:
        tails = "jumpless" if IncShkExpectation == "continuous" else "truncated"
    _check_tails(tails)
    return tails


def _expectation_sets_the_shocks(
    T_cycle,
    PermShk_inf,
    PermShk_sup,
    TranShk_inf,
    TranShk_sup,
    PermShk_tails,
    TranShk_tails,
):
    """
    Whether an income constructor's shocks depend on IncShkExpectation: whether
    the bounds and tails as given, with their defaults for each expectation
    (_shock_tails, _income_shock_bounds), differ where the model sums over the
    atoms from where it integrates against the continuous distributions, or are
    refused under one of them. Bounds and tails given in full do not depend on it.
    """
    built = []
    for expectation in ("atoms", "continuous"):
        try:
            perm = _shock_tails(PermShk_tails, expectation)
            tran = _shock_tails(TranShk_tails, expectation)
            built.append(
                _income_shock_bounds(
                    T_cycle,
                    PermShk_inf,
                    PermShk_sup,
                    TranShk_inf,
                    TranShk_sup,
                    perm,
                    tran,
                    expectation,
                )
            )
        except ValueError:
            return True
    return built[0] != built[1]


def _discretize_mean_one_shock(
    sigma, n_approx, bot=None, top=None, tails="truncated", infimum_prb=None
):
    """
    The law of a mean-one lognormal shock whose log has standard deviation
    sigma, and its equiprobable discretization with n_approx atoms.

    With bot or top given, in standard deviations of the underlying normal
    (None, or an infinite bound, leaves the lognormal's tail on that side), the
    tails are treated at those bounds as tails says:

    - "truncated", the default: each tail is cut off at its bound, which is the
      law's infimum or supremum, and the law rescaled to mean one
      (LogNormalTruncatedMeanOne.from_sd_log);
    - "jumpless": the lower tail is cut off at its bound, which is the law's
      infimum, and the density brought to zero there by subtracting its
      reflection in the bound, so that it has no jump; with an upper bound as
      well, the density is zero at both, which are the distribution's infimum and
      supremum (LogNormalTruncatedJumplessMeanOne.from_sd_log).

    The mean is one and sigma stays the log's standard deviation, and
    the discretization records the law's own bounds as its infimum and
    supremum. Without bounds, or with sigma = 0, the law is LogNormalMeanOne.

    Parameters
    ----------
    sigma : float
        Standard deviation of the log-shock.
    n_approx : int
        Number of points to use in the discrete approximation.
    bot : float or None, optional
        Lower bound of the log-shock, in standard deviations. The default is None.
    top : float or None, optional
        Upper bound of the log-shock, in standard deviations. The default is None.
    tails : str, optional
        How the tails are treated at the bounds: "truncated" (the default) or
        "jumpless".
    infimum_prb : float or None, optional
        The probability of the shock's infimum: with it, the law is the bounded
        law with a point mass at its infimum (PointMassAtInfimum), so that its
        lowest value has positive probability whatever n_approx is. None or
        zero, the default, adds no point mass. It needs a lower bound, except
        with sigma = 0, where the shock's single value already has probability
        one.

    Returns
    -------
    law : Distribution
        The law of the shock.
    approx : DiscreteDistribution
        Its equiprobable discretization.
    """
    _check_tails(tails)
    _check_bound("bot", bot)
    _check_bound("top", top)
    # An infinite bound is no bound
    if bot is not None and np.isneginf(bot):
        bot = None
    if top is not None and np.isposinf(top):
        top = None
    # A shock's bounds lie either side of the underlying normal's mean, with
    # sigma = 0 too
    if bot is not None and bot >= 0.0:
        raise ValueError(
            "The lower bound of an income shock's log is below the mean of the "
            f"underlying normal, a negative number of its standard deviations, not {bot}."
        )
    if top is not None and top <= 0.0:
        raise ValueError(
            "The upper bound of an income shock's log is above the mean of the "
            f"underlying normal, a positive number of its standard deviations, not {top}."
        )
    if (bot is None and top is None) or sigma == 0.0:
        if infimum_prb and sigma > 0.0:
            raise ValueError(
                "A point mass at the shock's infimum needs a lower bound: an "
                "unbounded lognormal's infimum is zero."
            )
        law = LogNormalMeanOne(sigma)
        approx = law.discretize(
            n_approx if sigma > 0.0 else 1, method="equiprobable", tail_N=0
        )
        return law, approx
    # The distribution refuses bounds it cannot have
    law = _SHOCK_TAILS[tails].from_sd_log(sigma, bot=bot, top=top)
    if infimum_prb:
        if bot is None:
            raise ValueError(
                "A point mass at the shock's infimum needs a lower bound: an "
                "unbounded lognormal's infimum is zero."
            )
        law = PointMassAtInfimum(law, infimum_prb)
    approx = law.discretize(n_approx, method="equiprobable")
    approx.limit["infimum"] = law.infimum
    approx.limit["supremum"] = law.supremum
    return law, approx


class LognormPermIncShk(DiscreteDistribution):
    """
    A one-period distribution of a multiplicative lognormal permanent income shock.

    Parameters
    ----------
    sigma : float
        Standard deviation of the log-shock.
    n_approx : int
        Number of points to use in the discrete approximation.
    neutral_measure : Bool, optional
        Whether to use Harmenberg's permanent-income-neutral measure. The default is False.
    seed : int, optional
        Random seed. The default is 0.
    bot : float or None, optional
        Lower bound of the log-shock, in standard deviations of the underlying
        normal; None, the default, or -np.inf is no bound. With a bound, the lognormal's
        tail on that side is treated as tails says, the mean stays one, and
        sigma stays the log's standard deviation.
    top : float or None, optional
        Upper bound of the log-shock, as bot (np.inf is no bound). The default is None.
    tails : str, optional
        How the tails are treated at the bounds: "truncated" (the default),
        cut off at each bound (LogNormalTruncatedMeanOne); or "jumpless", cut
        off with the density zero at each bound it has
        (LogNormalTruncatedJumplessMeanOne).
    infimum_prb : float or None, optional
        The probability of the shock's infimum, which needs a lower bound: the
        law is then the bounded law with a point mass at its infimum
        (PointMassAtInfimum), an atom of the discretization whatever n_approx
        is. None, the default, adds no point mass.

    Returns
    -------
    PermShkDstn : DiscreteDistribution
        Permanent income shock distribution.

    """

    def __init__(
        self,
        sigma,
        n_approx,
        neutral_measure=False,
        seed=0,
        bot=None,
        top=None,
        tails="truncated",
        infimum_prb=None,
    ):
        # Construct an auxiliary discretized normal
        lognormal_dstn, logn_approx = _discretize_mean_one_shock(
            sigma, n_approx, bot, top, tails, infimum_prb
        )

        limit = {
            "dist": lognormal_dstn,
            "method": "equiprobable",
            "N": n_approx,
            "endpoints": False,
            "infimum": logn_approx.limit["infimum"],
            "supremum": logn_approx.limit["supremum"],
        }

        # Change the pmv if necessary
        if neutral_measure:
            logn_approx.pmv = (logn_approx.atoms * logn_approx.pmv).flatten()

        super().__init__(
            pmv=logn_approx.pmv, atoms=logn_approx.atoms, limit=limit, seed=seed
        )


class MixtureTranIncShk(DiscreteDistribution):
    """
    A one-period distribution for transitory income shocks that are a mixture
    between a log-normal and a single-value unemployment shock.

    Parameters
    ----------
    sigma : float
        Standard deviation of the log-shock.
    UnempPrb : float
        Probability of the "unemployment" shock.
    IncUnemp : float
        Income shock in the "unemployment" state.
    n_approx : int
        Number of points to use in the discrete approximation.
    seed : int, optional
        Random seed. The default is 0.
    bot : float or None, optional
        Lower bound of the lognormal part's log, in standard deviations of the
        underlying normal; None, the default, or -np.inf is no bound. With a bound, the
        lognormal's tail on that side is treated as tails says, keeping its
        mean at one before the unemployment shock is added, and sigma stays the
        log's standard deviation.
    top : float or None, optional
        Upper bound of the lognormal part's log, as bot. The default is None.
    tails : str, optional
        How the lognormal part's tails are treated at the bounds: "truncated"
        (the default) or "jumpless", as in LognormPermIncShk.

    Returns
    -------
    TranShkDstn : DiscreteDistribution
        Transitory income shock distribution.

    """

    def __init__(
        self,
        sigma,
        UnempPrb,
        IncUnemp,
        n_approx,
        seed=0,
        bot=None,
        top=None,
        tails="truncated",
    ):
        dstn_approx = _discretize_mean_one_shock(sigma, n_approx, bot, top, tails)[1]

        if UnempPrb > 0.0:
            dstn_approx = add_discrete_outcome_constant_mean(
                dstn_approx, p=UnempPrb, x=IncUnemp
            )

        super().__init__(
            pmv=dstn_approx.pmv,
            atoms=dstn_approx.atoms,
            limit=dstn_approx.limit,
            seed=seed,
        )


class MixtureTranIncShk_HANK(DiscreteDistribution):
    """
    A one-period distribution for transitory income shocks that are a mixture
    between a log-normal and a single-value unemployment shock. This version
    has additional parameters that makes it useful for HANK models.

    Parameters
    ----------
    sigma : float
        Standard deviation of the log-shock.
    UnempPrb : float
        Probability of the "unemployment" shock.
    IncUnemp : float
        Income shock in the "unemployment" state.
    n_approx : int
        Number of points to use in the discrete approximation.
    tax_rate : float
        Flat tax rate on labor income.
    labor : float
        Intensive margin labor supply.
    wage : float
        Wage rate scaling factor.
    seed : int, optional
        Random seed. The default is 0.
    bot, top, tails : optional
        The bounds of the lognormal part's log and the treatment of its tails,
        as in MixtureTranIncShk: by default None, no bound.
    Returns
    -------
    TranShkDstn : DiscreteDistribution
        Transitory income shock distribution.
    """

    def __init__(
        self,
        sigma,
        UnempPrb,
        IncUnemp,
        n_approx,
        wage,
        labor,
        tax_rate,
        seed=0,
        bot=None,
        top=None,
        tails="truncated",
    ):
        dstn_approx = _discretize_mean_one_shock(sigma, n_approx, bot, top, tails)[1]

        if UnempPrb > 0.0:
            dstn_approx = add_discrete_outcome_constant_mean(
                dstn_approx, p=UnempPrb, x=IncUnemp
            )
        # Rescale the transitory shock values, and their bounds, to account for new features
        TranShkMean_temp = (1.0 - tax_rate) * labor * wage
        dstn_approx.atoms *= TranShkMean_temp
        for key in ("infimum", "supremum"):
            dstn_approx.limit[key] = dstn_approx.limit[key] * TranShkMean_temp
        super().__init__(
            pmv=dstn_approx.pmv,
            atoms=dstn_approx.atoms,
            limit=dstn_approx.limit,
            seed=seed,
        )


class BufferStockIncShkDstn(DiscreteDistributionLabeled):
    """
    A one-period distribution object for the joint distribution of income
    shocks (permanent and transitory), as modeled in the Buffer Stock Theory
    paper:
    - Lognormal, discretized permanent income shocks.
    - Transitory shocks that are a mixture of:
    - A lognormal distribution in normal times.
    - An "unemployment" shock.

    Parameters
    ----------
    sigma_Perm : float
        Standard deviation of the log- permanent shock.
    sigma_Tran : float
        Standard deviation of the log- transitory shock.
    n_approx_Perm : int
        Number of points to use in the discrete approximation of the permanent shock.
    n_approx_Tran : int
        Number of points to use in the discrete approximation of the transitory shock.
    UnempPrb : float
        Probability of the "unemployment" shock.
    IncUnemp : float
        Income shock in the "unemployment" state.
    neutral_measure : Bool, optional
        Whether to use Hamenberg's permanent-income-neutral measure. The default is False.
    seed : int, optional
        Random seed. The default is 0.
    PermShk_inf : float or None, optional
        Lower bound of the log permanent shock, in standard deviations of the
        underlying normal; None, the default, or -np.inf is no bound. See
        LognormPermIncShk.
    PermShk_sup : float or None, optional
        Upper bound of the log permanent shock, as PermShk_inf (np.inf is no bound).
    TranShk_inf : float or None, optional
        Lower bound of the log transitory shock's lognormal part, in standard
        deviations of the underlying normal; None, the default, or -np.inf is no
        bound. See MixtureTranIncShk.
    TranShk_sup : float or None, optional
        Upper bound of the log transitory shock's lognormal part, as TranShk_inf.
    PermShk_tails : str, optional
        How the permanent shock's tails are treated at its bounds: "truncated"
        (the default) or "jumpless". See LognormPermIncShk.
    TranShk_tails : str, optional
        How the tails of the transitory shock's lognormal part are treated at
        its bounds, as PermShk_tails.
    PermShkMinPrb : float or None, optional
        The probability of the permanent shock's infimum, which needs a lower
        bound; None, the default, adds no point mass there. See
        LognormPermIncShk's infimum_prb.

    Returns
    -------
    IncShkDstn : DiscreteDistribution
        Income shock distribution.

    """

    def __init__(
        self,
        sigma_Perm,
        sigma_Tran,
        n_approx_Perm,
        n_approx_Tran,
        UnempPrb,
        IncUnemp,
        neutral_measure=False,
        seed=0,
        PermShk_inf=None,
        PermShk_sup=None,
        TranShk_inf=None,
        TranShk_sup=None,
        PermShk_tails="truncated",
        TranShk_tails="truncated",
        PermShkMinPrb=None,
    ):
        perm_dstn = LognormPermIncShk(
            sigma=sigma_Perm,
            n_approx=n_approx_Perm,
            neutral_measure=neutral_measure,
            bot=PermShk_inf,
            top=PermShk_sup,
            tails=PermShk_tails,
            infimum_prb=PermShkMinPrb,
        )
        tran_dstn = MixtureTranIncShk(
            sigma=sigma_Tran,
            UnempPrb=UnempPrb,
            IncUnemp=IncUnemp,
            n_approx=n_approx_Tran,
            bot=TranShk_inf,
            top=TranShk_sup,
            tails=TranShk_tails,
        )
        joint_dstn = combine_indep_dstns(perm_dstn, tran_dstn)

        super().__init__(
            name="Joint distribution of permanent and transitory shocks to income",
            var_names=["PermShk", "TranShk"],
            pmv=joint_dstn.pmv,
            atoms=joint_dstn.atoms,
            limit=joint_dstn.limit,
            seed=seed,
        )


class IncShkDstn_HANK(DiscreteDistributionLabeled):
    """
    A one-period distribution object for the joint distribution of income
    shocks (permanent and transitory), as modeled in the Buffer Stock Theory
    paper:
    - Lognormal, discretized permanent income shocks.
    - Transitory shocks that are a mixture of:
    - A lognormal distribution in normal times.
    - An "unemployment" shock.

    This version has additional features that make it particularly useful for HANK models.

    Parameters
    ----------
    sigma_Perm : float
        Standard deviation of the log- permanent shock.
    sigma_Tran : float
        Standard deviation of the log- transitory shock.
    n_approx_Perm : int
        Number of points to use in the discrete approximation of the permanent shock.
    n_approx_Tran : int
        Number of points to use in the discrete approximation of the transitory shock.
    UnempPrb : float
        Probability of the "unemployment" shock.
    IncUnemp : float
        Income shock in the "unemployment" state.
    tax_rate : float
        Flat tax rate on labor income.
    labor : float
        Intensive margin labor supply.
    wage : float
        Wage rate scaling factor.
    neutral_measure : Bool, optional
        Whether to use Harmenberg's permanent-income-neutral measure. The default is False.
    seed : int, optional
        Random seed. The default is 0.
    PermShk_inf, PermShk_sup, TranShk_inf, TranShk_sup, PermShk_tails, TranShk_tails : optional
        The bounds of each shock's log and the treatment of its tails, as in
        BufferStockIncShkDstn: by default None, no bound.
    Returns
    -------
    IncShkDstn : DiscreteDistribution
        Income shock distribution.
    """

    def __init__(
        self,
        sigma_Perm,
        sigma_Tran,
        n_approx_Perm,
        n_approx_Tran,
        UnempPrb,
        IncUnemp,
        tax_rate,
        labor,
        wage,
        neutral_measure=False,
        seed=0,
        PermShk_inf=None,
        PermShk_sup=None,
        TranShk_inf=None,
        TranShk_sup=None,
        PermShk_tails="truncated",
        TranShk_tails="truncated",
    ):
        perm_dstn = LognormPermIncShk(
            sigma=sigma_Perm,
            n_approx=n_approx_Perm,
            neutral_measure=neutral_measure,
            bot=PermShk_inf,
            top=PermShk_sup,
            tails=PermShk_tails,
        )
        tran_dstn = MixtureTranIncShk_HANK(
            sigma=sigma_Tran,
            UnempPrb=UnempPrb,
            IncUnemp=IncUnemp,
            n_approx=n_approx_Tran,
            wage=wage,
            labor=labor,
            tax_rate=tax_rate,
            bot=TranShk_inf,
            top=TranShk_sup,
            tails=TranShk_tails,
        )
        joint_dstn = combine_indep_dstns(perm_dstn, tran_dstn)

        super().__init__(
            name="HANK",
            var_names=["PermShk", "TranShk"],
            pmv=joint_dstn.pmv,
            atoms=joint_dstn.atoms,
            limit=joint_dstn.limit,
            seed=seed,
        )


###############################################################################


def construct_lognormal_wage_dstn(
    T_cycle, WageRteMean, WageRteStd, WageRteCount, IncUnemp, UnempPrb, RNG
):
    """
    Constructor for an age-dependent wage rate distribution. The distribution
    at each age is (equiprobably discretized) lognormal with a point mass to
    represent unemployment. This is effectively a "transitory only" income process.

    Parameters
    ----------
    T_cycle : int
        Number of periods in the agent's cycle or sequence.
    WageRteMean : [float]
        Age-varying list (or array) of mean wage rates.
    WageRteStd : [float]
        Age-varying standard deviations of (log) wage rates.
    WageRteCount : int
        Number of equiprobable nodes in the lognormal approximation.
    UnempPrb : [float] or float
        Age-varying probability of unemployment; can be specified to be constant.
    IncUnemp : [float] or float
        Age-varying "wage" rate when unemployed, maybe representing benefits.
        Can be specified to be constant.
    RNG : np.random.RandomState
        Agent's internal random number generator.

    Returns
    -------
    WageRteDstn : [DiscreteDistribution]
        Age-varying list of discrete approximations to the lognormal wage distribution.
    """
    if len(WageRteMean) != T_cycle:
        raise ValueError("WageRteMean must be a list of length T_cycle!")
    if len(WageRteStd) != T_cycle:
        raise ValueError("WageRteStd must be a list of length T_cycle!")
    if not (isinstance(UnempPrb, float) or len(UnempPrb) == T_cycle):
        raise ValueError("UnempPrb must be a single value or list of length T_cycle!")
    if not (isinstance(IncUnemp, float) or len(IncUnemp) == T_cycle):
        raise ValueError("IncUnemp must be a single value or list of length T_cycle!")

    WageRteDstn = []
    N = WageRteCount  # lazy typing
    for t in range(T_cycle):
        # Get current period values
        W_sig = WageRteStd[t]
        W_mu = np.log(WageRteMean[t]) - 0.5 * W_sig**2
        B = IncUnemp if isinstance(IncUnemp, float) else IncUnemp[t]
        U = UnempPrb if isinstance(UnempPrb, float) else UnempPrb[t]
        temp_dstn = LogNormal(mu=W_mu, sigma=W_sig, seed=RNG.integers(0, 2**31 - 1))
        temp_dstn_alt = add_discrete_outcome(temp_dstn.discretize(N), B, U)
        WageRteDstn.append(temp_dstn_alt)
    return WageRteDstn


def construct_lognormal_income_process_unemployment(
    T_cycle,
    PermShkStd,
    PermShkCount,
    TranShkStd,
    TranShkCount,
    T_retire,
    UnempPrb,
    IncUnemp,
    UnempPrbRet,
    IncUnempRet,
    RNG,
    neutral_measure=False,
    PermShk_inf=None,
    PermShk_sup=None,
    TranShk_inf=None,
    TranShk_sup=None,
    PermShk_tails=None,
    TranShk_tails=None,
    PermShkMinPrb=None,
    IncShkExpectation="atoms",
):
    r"""
    Generates a list of discrete approximations to the income process for each
    life period, from end of life to beginning of life.  Permanent shocks (:math:`\psi`) are mean
    one lognormally distributed with standard deviation PermShkStd[t] during the
    working life, and degenerate at 1 in the retirement period. Transitory shocks (:math:`\theta`)
    are mean one lognormally distributed with a point mass at IncUnemp with
    probability UnempPrb while working; they are mean one with a point mass at
    IncUnempRet with probability UnempPrbRet.  Retirement occurs
    after t=T_retire periods of working.

    The lognormals can be bounded in the log: PermShk_inf and PermShk_sup bound
    the log of :math:`\psi`, and TranShk_inf and TranShk_sup the log of the
    lognormal part of :math:`\theta`, in standard deviations of the underlying
    normal. PermShk_tails and TranShk_tails say how each shock's tails are
    treated at its bounds: "truncated", the default where the model sums over
    the shocks' atoms, cuts each tail off at its bound, which is the shock's
    infimum or supremum; "jumpless", the default where it integrates against
    their continuous laws (IncShkExpectation "continuous"), cuts the lower
    tail off at its bound and brings the density to zero there, so that it has
    no jump, and does the same at an upper bound if one is given. In each case a bounded shock keeps its mean at one, and
    PermShkStd[t] or TranShkStd[t] stays the standard deviation of its log.
    None, the default, or an infinite bound is no bound on that side; with no
    bounds the income process is as described below. With IncShkExpectation
    "continuous" a bound left None takes the default for its tails, three
    standard deviations (none above for jumpless ones unless given), since that expectation
    needs laws bounded below.
    Each bound is one number for every period, or a list with one for each
    period, as PermShkStd and TranShkStd are given.

    .. math::
        \begin{align*}
        \psi_t &\sim \begin{cases}
        \exp(\mathcal{N}(-\textbf{PermShkStd}_{t}^{2}/2,\textbf{PermShkStd}_{t}^{2})) & \text{if } t \leq t_{\text{retire}}\\
        1 & \text{if } t > t_{\text{retire}}
        \end{cases}\\
        p_{\text{unemp}} & = \begin{cases}
        \textbf{UnempPrb} & \text{if } t \leq t_{\text{retire}} \\
        \textbf{UnempPrbRet} & \text{if } t > t_{\text{retire}} \\
        \end{cases}\\
        &\text{if } p > p_{\text{unemp}} \\
        \theta_t &\sim\begin{cases}
        \exp(\mathcal{N}(-\textbf{PermShkStd}_{t}^{2}/2-\ln(\frac{1-\textbf{IncUnemp }\textbf{UnempPrb}}{1-\textbf{UnempPrb}}),\textbf{PermShkStd}_{t}^{2})) & \text{if } t\leq t_{\text{retire}}\\
        \frac{1-\textbf{UnempPrbRet }\textbf{IncUnempRet}}{1-\textbf{UnempPrbRet}} & \text{if } t > t_{\text{retire}} \\
        \end{cases}\\
        &\text{otherwise}\\
        \theta_t &\sim\begin{cases}
        \textbf{IncUnemp} & \text{if } t\leq t_{\text{retire}}\\
        \textbf{IncUnempRet} & \text{if } t\leq t_{\text{retire}}\\
        \end{cases}\\
        \mathbb{E}[\psi]&=\mathbb{E}[\theta] = 1.\\
        \end{align*}

    All time in this function runs forward, from t=0 to t=T

    Parameters
    ----------
    PermShkStd : [float]
        List of standard deviations in log permanent income uncertainty during
        the agent's life.
    PermShkCount : int
        The number of approximation points to be used in the discrete approximation
        to the permanent income shock distribution.
    TranShkStd : [float]
        List of standard deviations in log transitory income uncertainty during
        the agent's life.
    TranShkCount : int
        The number of approximation points to be used in the discrete approximation
        to the permanent income shock distribution.
    UnempPrb : float or [float]
        The probability of becoming unemployed during the working period.
    UnempPrbRet : float or None
        The probability of not receiving typical retirement income when retired.
    T_retire : int
        The index value for the final working period in the agent's life.
        If T_retire <= 0 then there is no retirement.
    IncUnemp : float or [float]
        Transitory income received when unemployed.
    IncUnempRet : float or None
        Transitory income received while "unemployed" when retired.
    T_cycle :  int
        Total number of non-terminal periods in the consumer's sequence of periods.
    RNG : np.random.RandomState
        Random number generator for this type.
    neutral_measure : bool
        Indicator for whether the permanent-income-neutral measure should be used.
    PermShk_inf : float, [float] or None
        Lower bound of the log permanent shock, in standard deviations of the
        underlying normal; None, the default, or -np.inf is no bound, except
        that with IncShkExpectation "continuous" None takes the default for the
        tails (SHOCK_BOUND_DEFAULT: -3). One number for every period, or a list
        with one for each of the T_cycle periods.
    PermShk_sup : float, [float] or None
        Upper bound of the log permanent shock, as PermShk_inf (np.inf is no
        bound).
    TranShk_inf : float, [float] or None
        Lower bound of the log of the transitory shock's lognormal part, in
        standard deviations of the underlying normal; None, the default, or
        -np.inf is no bound; by period as PermShk_inf.
    TranShk_sup : float, [float] or None
        Upper bound of the log of the transitory shock's lognormal part, as
        TranShk_inf.
    PermShk_tails : str or None
        How the permanent shock's tails are treated at its bounds: "truncated"
        or "jumpless". None, the default, is "truncated", or "jumpless" with
        IncShkExpectation "continuous".
    TranShk_tails : str or None
        How the tails of the transitory shock's lognormal part are treated at
        its bounds, as PermShk_tails.
    PermShkMinPrb : float or None
        The probability of the permanent shock's infimum in each period whose
        permanent shock has a lower bound: the law is then the bounded law with
        a point mass at its infimum (PointMassAtInfimum), so that the shock's
        lowest value has positive probability at every PermShkCount. None, the
        default, adds no point mass.
    IncShkExpectation : str
        Whether the model sums over the shocks' atoms ("atoms", the default) or
        integrates against their continuous laws ("continuous"): it sets the
        default treatment of the tails, and the default bounds.

    Returns
    -------
    IncShkDstn :  [distribution.Distribution]
        A list with T_cycle elements, each of which is a
        discrete approximation to the income process in a period. Its attribute
        IncShkExpectation is the expectation it was built for where its bounds
        or tails take that expectation's defaults, and None where they are
        given in full, so that an agent can refuse distributions built for the
        other expectation.
    """
    conditional = _build_lifecycle_conditional(
        T_cycle,
        T_retire,
        UnempPrb,
        IncUnemp,
        UnempPrbRet,
        IncUnempRet,
        PermShkStd,
        TranShkStd,
        PermShkCount,
        TranShkCount,
        neutral_measure,
    )
    depends = _expectation_sets_the_shocks(
        T_cycle,
        PermShk_inf,
        PermShk_sup,
        TranShk_inf,
        TranShk_sup,
        PermShk_tails,
        TranShk_tails,
    )
    PermShk_tails = _shock_tails(PermShk_tails, IncShkExpectation)
    TranShk_tails = _shock_tails(TranShk_tails, IncShkExpectation)
    conditional.update(
        _income_shock_bounds(
            T_cycle,
            PermShk_inf,
            PermShk_sup,
            TranShk_inf,
            TranShk_sup,
            PermShk_tails,
            TranShk_tails,
            IncShkExpectation,
        )
    )
    if PermShkMinPrb:
        conditional["PermShkMinPrb"] = [PermShkMinPrb] * T_cycle
    IncShkDstn = IndexDistribution(
        engine=BufferStockIncShkDstn,
        conditional=conditional,
        RNG=RNG,
        seed=RNG.integers(0, 2**31 - 1),
    )
    IncShkDstn.IncShkExpectation = IncShkExpectation if depends else None
    return IncShkDstn


def _validate_markov_state_dims(PermShkStd, TranShkStd, UnempPrb, IncUnemp):
    """Check that all four inputs agree on K, the number of discrete states.

    Returns ``K``, taken from ``PermShkStd.shape[1]``. Raises if any input is
    not array-like or disagrees on that dimension.
    """
    try:
        K = PermShkStd.shape[1]
        TranShkStd_K = TranShkStd.shape[1]
        UnempPrb_K = UnempPrb.shape[-1]
        IncUnemp_K = IncUnemp.shape[-1]
        assert K == TranShkStd_K
        assert K == UnempPrb_K
        assert K == IncUnemp_K
    except (AttributeError, AssertionError, IndexError) as exc:
        raise Exception(
            "The last dimension of PermShkStd, TranShkStd, IncUnemp,"
            " and UnempPrb must all be K, the number of discrete states."
        ) from exc
    return K


def _validate_markov_retirement(T_retire, K, UnempPrbRet, IncUnempRet):
    """Check the retirement unemployment inputs against the state count ``K``.

    A no-op when ``T_retire <= 0``, since the retirement arrays are unused in
    that case. Otherwise raises unless both have size ``K``.
    """
    if T_retire <= 0:
        return
    try:
        assert K == UnempPrbRet.size
        assert K == IncUnempRet.size
    except (AttributeError, AssertionError) as exc:
        raise Exception(
            "When T_retire is not zero, UnempPrbRet and IncUnempRet"
            " must be specified as arrays of size K, the number of "
            "discrete Markov states."
        ) from exc


def _validate_markov_unemployment_ndim(
    UnempPrb, IncUnemp, T_retire, UnempPrbRet, IncUnempRet
):
    """Check that the unemployment inputs share one dimensionality.

    Returns their common ``ndim`` (1 or 2). The retirement arrays participate
    only when ``T_retire > 0``. Raises if the inputs disagree, or if the
    shared dimensionality is neither 1 nor 2.
    """
    try:
        D = UnempPrb.ndim
        assert D == IncUnemp.ndim
        if T_retire > 0:
            assert D == UnempPrbRet.ndim
            assert D == IncUnempRet.ndim
    except (AttributeError, AssertionError) as exc:
        raise Exception(
            "If any of UnempPrb, IncUnemp, or UnempPrbRet, or IncUnempRet "
            "are 2D arrays, then they must *all* be 2D arrays."
        ) from exc
    if D not in (1, 2):
        raise Exception(
            "UnempPrb, IncUnemp, or UnempPrbRet, or IncUnempRet must "
            "all be 1D or 2D arrays."
        )
    return D


def _markov_unemployment_lists(
    D,
    k,
    T_retire,
    normal_length,
    retire_length,
    UnempPrb,
    IncUnemp,
    UnempPrbRet,
    IncUnempRet,
):
    """Build per-period unemployment probability and income lists for state ``k``.

    When ``D == 2`` the inputs already carry an age profile per state, so
    column ``k`` is used directly. When ``D == 1`` the scalar for state ``k``
    is repeated across ``normal_length`` working periods, followed by the
    retirement value across ``retire_length`` periods when ``T_retire > 0``.

    Returns ``(UnempPrb_list, IncUnemp_list)``.
    """
    if D == 2:
        return UnempPrb[:, k].tolist(), IncUnemp[:, k].tolist()
    if T_retire > 0:
        UnempPrb_list = [UnempPrb[k]] * normal_length + [UnempPrbRet[k]] * retire_length
        IncUnemp_list = [IncUnemp[k]] * normal_length + [IncUnempRet[k]] * retire_length
    else:
        UnempPrb_list = [UnempPrb[k]] * normal_length
        IncUnemp_list = [IncUnemp[k]] * normal_length
    return UnempPrb_list, IncUnemp_list


def construct_markov_lognormal_income_process_unemployment(
    T_cycle,
    PermShkStd,
    PermShkCount,
    TranShkStd,
    TranShkCount,
    T_retire,
    UnempPrb,
    IncUnemp,
    UnempPrbRet,
    IncUnempRet,
    RNG,
    neutral_measure=False,
    PermShk_inf=None,
    PermShk_sup=None,
    TranShk_inf=None,
    TranShk_sup=None,
    PermShk_tails=None,
    TranShk_tails=None,
):
    """
    Generates a nested list of discrete approximations to the income process for each
    life period, from end of life to beginning of life, for each discrete Markov
    state in the problem. This function calls construct_lognormal_income_process_unemployment
    for each Markov state, then rearranges the output. Permanent shocks are mean
    one lognormally distributed with standard deviation PermShkStd[t] during the
    working life, and degenerate at 1 in the retirement period.  Transitory shocks
    are mean one lognormally distributed with a point mass at IncUnemp with
    probability UnempPrb while working; they are mean one with a point mass at
    IncUnempRet with probability UnempPrbRet.  Retirement occurs after t=T_retire
    periods of working. The problem is specified as having T=T_cycle periods and
    K discrete Markov states.

    Parameters
    ----------
    PermShkStd : np.array
        2D array of shape (T,K) of standard deviations of log permanent income
        uncertainty during the agent's life.
    PermShkCount : int
        The number of approximation points to be used in the discrete approxima-
        tion to the permanent income shock distribution.
    TranShkStd : np.array
        2D array of shape (T,K) standard deviations in log transitory income
        uncertainty during the agent's life.
    TranShkCount : int
        The number of approximation points to be used in the discrete approxima-
        tion to the permanent income shock distribution.
    UnempPrb : np.array
        1D or 2D array of the probability of becoming unemployed during the working
        portion of the agent's life. If 1D, it should be size K, providing one
        unemployment probability per discrete Markov state. If 2D, it should be
        shape (T,K).
    UnempPrbRet : np.array or None
        The probability of not receiving typical retirement income when retired.
        If not None, should be size K. Can be set to None when T_retire is 0.
    T_retire : int
        The index value for the final working period in the agent's life.
        If T_retire <= 0 then there is no retirement.
    IncUnemp : np.array
        1D or 2D array of transitory income received when unemployed during the
        working portion of the agent's life. If 1D, it should be size K, providing
        one unemployment probability per discrete Markov state. If 2D, it should be
        shape (T,K).
    IncUnempRet : np.array or None
        Transitory income received while "unemployed" when retired. If provided,
        should be size K. Can be None when T_retire is 0.
    T_cycle :  int
        Total number of non-terminal periods in the consumer's sequence of periods.
    RNG : np.random.RandomState
        Random number generator for this type.
    neutral_measure : bool
        Indicator for whether the permanent-income-neutral measure should be used.
    PermShk_inf, PermShk_sup, TranShk_inf, TranShk_sup : float or None
        The bounds of each shock's log, in standard deviations, in every state, as
        in construct_lognormal_income_process_unemployment: None, the default, or
        an infinite bound is no bound.
    PermShk_tails, TranShk_tails : str or None
        How each shock's tails are treated at its bounds: "truncated" (the
        default, and what None means) or "jumpless".

    Returns
    -------
    IncShkDstn : [[distribution.Distribution]]
        A list with T_cycle elements, each of which is a discrete approximation
        to the income process in a period.
    """
    normal_length, retire_length = _split_lifecycle_lengths(T_cycle, T_retire)

    K = _validate_markov_state_dims(PermShkStd, TranShkStd, UnempPrb, IncUnemp)
    # the Markov solver sums over the shocks' atoms
    PermShk_tails = _shock_tails(PermShk_tails)
    TranShk_tails = _shock_tails(TranShk_tails)
    bounds = _income_shock_bounds(
        T_cycle,
        PermShk_inf,
        PermShk_sup,
        TranShk_inf,
        TranShk_sup,
        PermShk_tails,
        TranShk_tails,
    )
    _validate_markov_retirement(T_retire, K, UnempPrbRet, IncUnempRet)
    D = _validate_markov_unemployment_ndim(
        UnempPrb, IncUnemp, T_retire, UnempPrbRet, IncUnempRet
    )

    PermShkCount_list, TranShkCount_list, neutral_measure_list = (
        _build_lifecycle_shock_count_lists(
            normal_length, retire_length, PermShkCount, TranShkCount, neutral_measure
        )
    )

    IncShkDstn_by_Mrkv = []
    for k in range(K):
        UnempPrb_list, IncUnemp_list = _markov_unemployment_lists(
            D,
            k,
            T_retire,
            normal_length,
            retire_length,
            UnempPrb,
            IncUnemp,
            UnempPrbRet,
            IncUnempRet,
        )
        PermShkStd_k = PermShkStd[:, k].tolist()
        TranShkStd_k = TranShkStd[:, k].tolist()

        conditional = {
            "sigma_Perm": PermShkStd_k,
            "sigma_Tran": TranShkStd_k,
            "n_approx_Perm": PermShkCount_list,
            "n_approx_Tran": TranShkCount_list,
            "neutral_measure": neutral_measure_list,
            "UnempPrb": UnempPrb_list,
            "IncUnemp": IncUnemp_list,
        }
        # the bounds by period, as IndShock's constructor sets them
        conditional.update(bounds)
        IncShkDstn_k = IndexDistribution(
            engine=BufferStockIncShkDstn,
            conditional=conditional,
            RNG=RNG,
            seed=RNG.integers(0, 2**31 - 1),
        )
        IncShkDstn_by_Mrkv.append(IncShkDstn_k)

    # Rearrange the list that was just constructed, so that element [t][k] represents
    # the income shock distribution in period t, Markov state k.
    IncShkDstn = []
    for t in range(T_cycle):
        IncShkDstn_t = [IncShkDstn_by_Mrkv[k][t] for k in range(K)]
        IncShkDstn.append(IncShkDstn_t)

    return IncShkDstn


def construct_HANK_lognormal_income_process_unemployment(
    T_cycle,
    PermShkStd,
    PermShkCount,
    TranShkStd,
    TranShkCount,
    T_retire,
    UnempPrb,
    IncUnemp,
    UnempPrbRet,
    IncUnempRet,
    tax_rate,
    labor,
    wage,
    RNG,
    neutral_measure=False,
    PermShk_inf=None,
    PermShk_sup=None,
    TranShk_inf=None,
    TranShk_sup=None,
    PermShk_tails=None,
    TranShk_tails=None,
):
    """
    Generates a list of discrete approximations to the income process for each
    life period, from end of life to beginning of life.  Permanent shocks are mean
    one lognormally distributed with standard deviation PermShkStd[t] during the
    working life, and degenerate at 1 in the retirement period.  Transitory shocks
    are mean one lognormally distributed with a point mass at IncUnemp with
    probability UnempPrb while working; they are mean one with a point mass at
    IncUnempRet with probability UnempPrbRet.  Retirement occurs after t=T_retire
    periods of working.

    This version of the function incorporates additional flexibility with respect
    to transitory income (continuous labor supply, wage rate, tax rate) and thus
    is useful in HANK models (hence the name!).

    The lognormals can be bounded in the log as in
    construct_lognormal_income_process_unemployment: PermShk_inf, PermShk_sup,
    TranShk_inf and TranShk_sup in standard deviations of the underlying normal
    (None, the default, or an infinite bound is no bound), and PermShk_tails and
    TranShk_tails the treatment of the tails ("truncated", the default and what
    None means, or "jumpless").

    Note 1: All time in this function runs forward, from t=0 to t=T

    Note 2: All parameters are passed as attributes of the input parameters.

    Parameters (passed as attributes of the input parameters)
    ---------------------------------------------------------
    PermShkStd : [float]
        List of standard deviations in log permanent income uncertainty during
        the agent's life.
    PermShkCount : int
        The number of approximation points to be used in the discrete approxima-
        tion to the permanent income shock distribution.
    TranShkStd : [float]
        List of standard deviations in log transitory income uncertainty during
        the agent's life.
    TranShkCount : int
        The number of approximation points to be used in the discrete approxima-
        tion to the permanent income shock distribution.
    UnempPrb : float or [float]
        The probability of becoming unemployed during the working period.
    UnempPrbRet : float or None
        The probability of not receiving typical retirement income when retired.
    T_retire : int
        The index value for the final working period in the agent's life.
        If T_retire <= 0 then there is no retirement.
    IncUnemp : float or [float]
        Transitory income received when unemployed.
    IncUnempRet : float or None
        Transitory income received while "unemployed" when retired.
    tax_rate : [float]
        List of flat tax rates on labor income, age-varying.
    labor : [float]
        List of intensive margin labor supply, age-varying.
    wage : [float]
        List of wage rate scaling factors, age-varying.
    T_cycle :  int
        Total number of non-terminal periods in the consumer's sequence of periods.

    Returns
    -------
    IncShkDstn :  [distribution.Distribution]
        A list with T_cycle elements, each of which is a
        discrete approximation to the income process in a period.
    PermShkDstn : [[distribution.Distributiony]]
        A list with T_cycle elements, each of which
        a discrete approximation to the permanent income shocks.
    TranShkDstn : [[distribution.Distribution]]
        A list with T_cycle elements, each of which
        a discrete approximation to the transitory income shocks.
    """
    # the New Keynesian solver sums over the shocks' atoms
    PermShk_tails = _shock_tails(PermShk_tails)
    TranShk_tails = _shock_tails(TranShk_tails)
    bounds = _income_shock_bounds(
        T_cycle,
        PermShk_inf,
        PermShk_sup,
        TranShk_inf,
        TranShk_sup,
        PermShk_tails,
        TranShk_tails,
    )
    IncShkDstn = IndexDistribution(
        engine=IncShkDstn_HANK,
        conditional={
            **_build_lifecycle_conditional(
                T_cycle,
                T_retire,
                UnempPrb,
                IncUnemp,
                UnempPrbRet,
                IncUnempRet,
                PermShkStd,
                TranShkStd,
                PermShkCount,
                TranShkCount,
                neutral_measure,
            ),
            "wage": wage,
            "tax_rate": tax_rate,
            "labor": labor,
            **bounds,
        },
        RNG=RNG,
    )

    return IncShkDstn


def construct_lognormal_income_process_with_mvg_medical_expenses(
    T_cycle,
    PermShkStd,
    PermShkCount,
    TranShkStd,
    TranShkCount,
    T_retire,
    UnempPrb,
    IncUnemp,
    UnempPrbRet,
    IncUnempRet,
    age_min,
    RNG,
    CollegeBool=True,
):
    """
    Extension of the standard permanent-transitory income process that adds medical
    expense shocks, modeled as *negative* transitory income shocks. That is,
    TranShk = 1.0 - ExpShk. The expense shock calibration is "hardwired" based on
    table 12 of Mateo Velasquez-Giraldo's "Life-Cycle Portfolio Choices and Heterogeneous
    Stock Market Expectations" (https://www.federalreserve.gov/econres/feds/files/2024097pap.pdf).

    Expense shocks are only active after age 50, and are specified as seven equi-
    probable point masses for each five-year age range. Because the expense shocks
    are simply "negative transitory income shocks", they are homothetic with respect
    to permanent income. This is not a particularly justified assumption, as income
    elasticity of demand for medical care is around 0.15, but it's workable for a
    representation of medical expenses that can be used with HARK's workhorse models.
    This function assumes an annual frequency. If net income would ever be negative,
    it is truncated to zero instead.

    For microeconomic models that incorporate medical expenses that are not homothetic
    in income, see ConsMedModel.

    Relative to the standard construct_lognormal_income_process_unemployment, this
    function takes two additional parameters: age_min and CollegeBool (default True).
    This function assumes that the calibration does not include ages above 120 years.

    Parameters
    ----------
    T_cycle :  int
        Total number of non-terminal periods in the consumer's sequence of periods.
    PermShkStd : [float]
        List of standard deviations in log permanent income uncertainty during
        the agent's life.
    PermShkCount : int
        The number of approximation points to be used in the discrete approximation
        to the permanent income shock distribution.
    TranShkStd : [float]
        List of standard deviations in log transitory income uncertainty during
        the agent's life.
    TranShkCount : int
        The number of approximation points to be used in the discrete approximation
        to the permanent income shock distribution.
    UnempPrb : float or [float]
        The probability of becoming unemployed during the working period.
    UnempPrbRet : float or None
        The probability of not receiving typical retirement income when retired.
    T_retire : int
        The index value for the final working period in the agent's life.
        If T_retire <= 0 then there is no retirement.
    IncUnemp : float or [float]
        Transitory income received when unemployed.
    IncUnempRet : float or None
        Transitory income received while "unemployed" when retired.
    age_min : int
        Age (in years) of agents at model birth.
    RNG : np.random.RandomState
        Random number generator for this type.
    CollegeBool : bool
        Indicator for whether to use the college (True, default) or high school
        (False) calibration.

    Returns
    -------
    IncShkDstn :  [distribution.Distribution]
        A list with T_cycle elements, each of which is a
        discrete approximation to the income process in a period.
    """
    # First, make the standard income process
    IncShkDstnBase = construct_lognormal_income_process_unemployment(
        T_cycle,
        PermShkStd,
        PermShkCount,
        TranShkStd,
        TranShkCount,
        T_retire,
        UnempPrb,
        IncUnemp,
        UnempPrbRet,
        IncUnempRet,
        RNG,
    )
    PermShkDstnBase = get_PermShkDstn_from_IncShkDstn(IncShkDstnBase, RNG)
    TranShkDstnBase = get_TranShkDstn_from_IncShkDstn(IncShkDstnBase, RNG)

    equiprobable_one_seventh = np.ones(7) / 7.0
    if CollegeBool:
        # Copy Mateo's college-educated expense shock distribution
        exp_shks_all = _expand_expense_shock_schedule(
            [
                [0.000, 0.003, 0.007, 0.012, 0.021, 0.039, 0.121],  # 51-55
                [0.001, 0.005, 0.010, 0.016, 0.027, 0.049, 0.163],  # 56-60
                [0.002, 0.007, 0.014, 0.023, 0.040, 0.078, 0.227],  # 61-65
                [0.003, 0.010, 0.019, 0.031, 0.050, 0.089, 0.227],  # 66-70
                [0.004, 0.013, 0.024, 0.039, 0.060, 0.103, 0.262],  # 71-75
                [0.004, 0.015, 0.028, 0.047, 0.074, 0.123, 0.294],  # 76-80
                [0.004, 0.017, 0.033, 0.054, 0.089, 0.155, 0.410],  # 81-85
                [0.002, 0.015, 0.033, 0.057, 0.100, 0.191, 0.719],  # 86-90
                [0.000, 0.015, 0.039, 0.075, 0.160, 0.389, 1.485],  # 91+
            ]
        )
    else:
        # Copy Mateo's high school-educated expense shock distribution
        exp_shks_all = _expand_expense_shock_schedule(
            [
                [0.000, 0.004, 0.010, 0.019, 0.033, 0.064, 0.205],  # 51-55
                [0.000, 0.005, 0.013, 0.023, 0.040, 0.077, 0.245],  # 56-60
                [0.000, 0.008, 0.018, 0.032, 0.055, 0.104, 0.290],  # 61-65
                [0.001, 0.011, 0.023, 0.038, 0.064, 0.111, 0.264],  # 66-70
                [0.002, 0.014, 0.028, 0.046, 0.074, 0.126, 0.293],  # 71-75
                [0.001, 0.015, 0.031, 0.053, 0.084, 0.143, 0.346],  # 76-80
                [0.001, 0.016, 0.033, 0.059, 0.096, 0.168, 0.433],  # 81-85
                [0.000, 0.016, 0.036, 0.066, 0.110, 0.229, 0.849],  # 86-90
                [0.000, 0.011, 0.034, 0.069, 0.131, 0.301, 1.479],  # 91+
            ]
        )

    # Incorporate the expense shock distribution into the transitory income shock distribution
    IncShkDstn = []
    for t in range(T_cycle):
        age = age_min + t
        if age >= len(exp_shks_all):
            raise ValueError(
                f"Age {age} is outside the supported calibration range for expense shocks "
                f"(maximum supported index is {len(exp_shks_all) - 1})."
            )
        exp_shks_t = exp_shks_all[age]

        # If age <= 50, just use the baseline income shock distribution
        if exp_shks_t is None:
            IncShkDstn.append(IncShkDstnBase[t])
            continue

        # Otherwise, make a distribution of net transitory income as the difference
        # between the transitory income shock and the medical expense shock
        seed_t = RNG.integers(0, 2**31 - 1)
        PermShkDstn_t = PermShkDstnBase[t]
        ExpShkDstn_t = DiscreteDistribution(
            pmv=equiprobable_one_seventh,
            atoms=exp_shks_t,
        )

        # Prepare these for multiplication with broadcasting
        TranAtomsBase = TranShkDstnBase[t].atoms[0][:, np.newaxis]
        TranProbsBase = TranShkDstnBase[t].pmv[:, np.newaxis]
        ExpAtoms = ExpShkDstn_t.atoms[0][np.newaxis, :]
        ExpProbs = ExpShkDstn_t.pmv[np.newaxis, :]

        # Calculate net income and joint probability
        TranAtoms = np.maximum(TranAtomsBase - ExpAtoms, 0.0).flatten()
        TranProbs = (TranProbsBase * ExpProbs).flatten()

        # Make this period's joint income distribution
        TranShkDstn_t = DiscreteDistribution(pmv=TranProbs, atoms=TranAtoms)
        IncShkDstn_t = DiscreteDistributionLabeled.from_unlabeled(
            combine_indep_dstns(PermShkDstn_t, TranShkDstn_t, seed=seed_t),
            name="Income shocks with medical expenses",
            var_names=["PermShk", "TranShk"],
        )
        IncShkDstn.append(IncShkDstn_t)

    return IncShkDstn


###############################################################################


def _recorded_laws(IncShkDstn_t):
    """
    The laws behind one period's joint distribution of permanent and
    transitory income shocks, read from the limit that IndShock's income
    constructor records: the permanent shock's law, and the transitory shock's
    law while employed, before the unemployment event is added.
    """
    limit = getattr(IncShkDstn_t, "limit", None) or {}
    dists = limit.get("dist")
    if limit.get("method") != "combine_indep_dstns" or len(dists) != 2:
        raise ValueError(
            "This income distribution does not record the laws its atoms come "
            "from: build it with IndShock's income constructor."
        )
    perm, tran = dists
    if tran.limit.get("method") == "add_discrete_outcome_constant_mean":
        tran = tran.limit["dist"]
    return perm.limit["dist"], tran.limit["dist"]


def get_PermShkLaw_from_IncShkDstn(IncShkDstn):
    """
    The law of the permanent income shock in each period, read from the income
    distribution that IndShock's income constructor builds: a list with one
    law per period.
    """
    return [_recorded_laws(IncShkDstn_t)[0] for IncShkDstn_t in IncShkDstn]


def get_TranShkLaw_from_IncShkDstn(IncShkDstn):
    """
    The law of the transitory income shock while employed in each period, with
    mean one, before the unemployment event is added, read from the income
    distribution that IndShock's income constructor builds: a list with one
    law per period.
    """
    return [_recorded_laws(IncShkDstn_t)[1] for IncShkDstn_t in IncShkDstn]


def get_PermShkDstn_from_IncShkDstn(IncShkDstn, RNG):
    PermShkDstn = [
        this.make_univariate(0, seed=RNG.integers(0, 2**31 - 1)) for this in IncShkDstn
    ]
    return IndexDistribution(distributions=PermShkDstn, seed=RNG.integers(0, 2**31 - 1))


def get_TranShkDstn_from_IncShkDstn(IncShkDstn, RNG):
    TranShkDstn = [
        this.make_univariate(1, seed=RNG.integers(0, 2**31 - 1)) for this in IncShkDstn
    ]
    return IndexDistribution(distributions=TranShkDstn, seed=RNG.integers(0, 2**31 - 1))


def get_PermShkDstn_from_IncShkDstn_markov(IncShkDstn, RNG):
    PermShkDstn = [
        [
            this.make_univariate(0, seed=RNG.integers(0, 2**31 - 1))
            for this in IncShkDstn_t
        ]
        for IncShkDstn_t in IncShkDstn
    ]
    return PermShkDstn


def get_TranShkDstn_from_IncShkDstn_markov(IncShkDstn, RNG):
    TranShkDstn = [
        [
            this.make_univariate(1, seed=RNG.integers(0, 2**31 - 1))
            for this in IncShkDstn_t
        ]
        for IncShkDstn_t in IncShkDstn
    ]
    return TranShkDstn


def get_TranShkGrid_from_TranShkDstn(T_cycle, TranShkDstn):
    TranShkGrid = [TranShkDstn[t].atoms.flatten() for t in range(T_cycle)]
    return TranShkGrid


def make_polynomial_PermGroFac(T_cycle, PermGroFac_coeffs, age_0=0.0, age_step=1.0):
    """
    Construct the profile of permanent growth factors by age using polynomial coefficients.

    Parameters
    ----------
    T_cycle : int
        Number of non-terminal period's in this agent's cycle.
    PermGroFac_coeffs : [float]
        Arbitrary length list or 1D vector of polynomial coefficients of age on
        permanent income growth factor.
    age_0 : float, optional
        Initial age of agents (when t_age=0), with respect to the polynomial coefficients.
        The default is 0.
    age_step : float, optional
        Age increment in the model, with respect to the polynomial coefficients.
        The default is 1.

    Returns
    -------
    PermGroFac : [float]
        List of permanent income growth factors, one per period.
    """
    PermGroFac = make_polynomial_params(
        PermGroFac_coeffs, T_cycle, offset=0.0, step=1.0
    )
    return PermGroFac.tolist()


def make_polynomial_PermShkStd(T_cycle, PermShkStd_coeffs, age_0=0.0, age_step=1.0):
    """
    Construct the profile of (log) permanent income shock standard deviations by
    age using polynomial coefficients.

    Parameters
    ----------
    T_cycle : int
        Number of non-terminal period's in this agent's cycle.
    PermGroFac_coeffs : [float]
        Arbitrary length list or 1D vector of polynomial coefficients of age on
        (log) permanent income shock standard deviation.
    age_0 : float, optional
        Initial age of agents (when t_age=0), with respect to the polynomial coefficients.
        The default is 0.
    age_step : float, optional
        Age increment in the model, with respect to the polynomial coefficients.
        The default is 1.

    Returns
    -------
    PermShkStd : [float]
        List of (log) permanent income shock standard deviations, one per period.
    """
    PermShkStd = make_polynomial_params(
        PermShkStd_coeffs, T_cycle, offset=0.0, step=1.0
    )
    return PermShkStd.tolist()


def make_polynomial_TranShkStd(T_cycle, TranShkStd_coeffs, age_0=0.0, age_step=1.0):
    """
    Construct the profile of (log) transitory income shock standard deviations by
    age using polynomial coefficients.

    Parameters
    ----------
    T_cycle : int
        Number of non-terminal period's in this agent's cycle.
    PermGroFac_coeffs : [float]
        Arbitrary length list or 1D vector of polynomial coefficients of age on
        (log) transitory income shock standard deviation.
    age_0 : float, optional
        Initial age of agents (when t_age=0), with respect to the polynomial coefficients.
        The default is 0.
    age_step : float, optional
        Age increment in the model, with respect to the polynomial coefficients.
        The default is 1.

    Returns
    -------
    TranShkStd : [float]
        List of (log) permanent income shock standard deviations, one per period.
    """
    TranShkStd = make_polynomial_params(
        TranShkStd_coeffs, T_cycle, offset=0.0, step=1.0
    )
    return TranShkStd.tolist()


class pLvlFuncAR1(MetricObject):
    """
    A class for representing AR1-style persistent income growth functions.

    Parameters
    ----------
    pLogMean : float
        Log persistent income level toward which we are drawn.
    PermGroFac : float
        Autonomous (e.g. life cycle) pLvl growth (does not AR1 decay).
    Corr : float
        Correlation coefficient on log income.
    """

    def __init__(self, pLogMean, PermGroFac, Corr):
        self.pLogMean = pLogMean
        self.LogGroFac = np.log(PermGroFac)
        self.Corr = Corr

    def __call__(self, pLvlNow):
        """
        Returns expected persistent income level next period as a function of
        this period's persistent income level.

        Parameters
        ----------
        pLvlNow : np.array
            Array of current persistent income levels.

        Returns
        -------
        pLvlNext : np.array
            Identically shaped array of next period persistent income levels.
        """
        pLvlNext = np.exp(
            self.Corr * np.log(pLvlNow)
            + (1.0 - self.Corr) * self.pLogMean
            + self.LogGroFac
        )
        return pLvlNext


def make_PermGroFac_from_ind_and_agg(PermGroFacInd, PermGroFacAgg):
    """
    A very simple function that constructs *overall* permanent income growth over
    the lifecycle as the sum of idiosyncratic productivity growth PermGroFacInd and
    aggregate productivity growth PermGroFacAgg. In most HARK models, PermGroFac
    is treated as the overall permanent income growth factor, regardless of source.
    In applications in which the user has estimated permanent income growth from
    *cross sectional* data, or wants to investigate how a change in aggregate
    productivity growth affects behavior or outcomes, this function can be used
    as the constructor for PermGroFac.

    To use this function, specify idiosyncratic productivity growth in the attribute
    PermGroFacInd (or construct it), and put this function as the entry for PermGroFac
    in the constructors dictionary of your AgentType subclass instances.

    Parameters
    ----------
    PermGroFacInd : [float] or np.array
        Lifecycle sequence of idiosyncratic permanent productivity growth factors.
        These represent individual-based productivity factors, like experience.
    PermGroFacAgg : float
        Constant aggregate permanent growth factor, representing (e.g.) TFP.

    Returns
    -------
    PermGroFac : [float] or np.array
        Lifecycle sequence of overall permanent productivity growth factors.
        Returns same type as PermGroFacInd.
    """
    PermGroFac = [PermGroFacAgg * G for G in PermGroFacInd]
    if type(PermGroFacInd) is np.array:
        PermGroFac = np.array(PermGroFac)
    return PermGroFac


###############################################################################

# Define income processes that can be used in the ConsGenIncProcess model


def make_trivial_pLvlNextFunc(T_cycle):
    r"""
    A dummy function that creates default trivial permanent income dynamics:
    none at all! Simply returns a list of IdentityFunctions, one for each period.

    .. math::
        G_{t}(x) = x

    Parameters
    ----------
    T_cycle : int
        Number of non-terminal periods in the agent's problem.

    Returns
    -------
    pLvlNextFunc : [IdentityFunction]
        List of trivial permanent income dynamic functions.
    """
    pLvlNextFunc_basic = IdentityFunction()
    pLvlNextFunc = T_cycle * [pLvlNextFunc_basic]
    return pLvlNextFunc


def make_explicit_perminc_pLvlNextFunc(T_cycle, PermGroFac):
    r"""
    A function that creates permanent income dynamics as a sequence of linear
    functions, indicating constant expected permanent income growth across
    permanent income levels.

    .. math::
        G_{t+1} (x) = \Gamma_{t+1} x

    Parameters
    ----------
    T_cycle : int
        Number of non-terminal periods in the agent's problem.
    PermGroFac : [float]
        List of permanent income growth factors over the agent's problem.

    Returns
    -------
    pLvlNextFunc : [LinearInterp]
        List of linear functions representing constant permanent income growth
        rate, regardless of current permanent income level.
    """
    pLvlNextFunc = []
    for t in range(T_cycle):
        pLvlNextFunc.append(
            LinearInterp(np.array([0.0, 1.0]), np.array([0.0, PermGroFac[t]]))
        )
    return pLvlNextFunc


def make_AR1_style_pLvlNextFunc(T_cycle, pLogInitMean, PermGroFac, PrstIncCorr):
    r"""
    A function that creates permanent income dynamics as a sequence of AR1-style
    functions. If cycles=0, the product of PermGroFac across all periods must be
    1.0, otherwise this method is invalid.

    .. math::
        \begin{align}
        log(G_{t+1} (x)) &=\varphi log(x) + (1-\varphi) log(\overline{P}_{t})+log(\Gamma_{t+1}) + log(\psi_{t+1}), \\
        \overline{P}_{t+1} &= \overline{P}_{t} \Gamma_{t+1} \\
        \end{align}

    Parameters
    ----------
    T_cycle : int
        Number of non-terminal periods in the agent's problem.
    pLogInitMean : float
        Mean of log permanent income at initialization.
    PermGroFac : [float]
        List of permanent income growth factors over the agent's problem.
    PrstIncCorr : float
        Correlation coefficient on log permanent income today on log permanent
        income in the succeeding period.

    Returns
    -------
    pLvlNextFunc : [pLvlFuncAR1]
        List of AR1-style persistent income dynamics functions
    """
    pLvlNextFunc = []
    pLogMean = pLogInitMean  # Initial mean (log) persistent income
    for t in range(T_cycle):
        pLvlNextFunc.append(pLvlFuncAR1(pLogMean, PermGroFac[t], PrstIncCorr))
        pLogMean += np.log(PermGroFac[t])
    return pLvlNextFunc


###############################################################################


def make_basic_pLvlPctiles(
    pLvlPctiles_count,
    pLvlPctiles_bound=[0.001, 0.999],
    pLvlPctiles_tail_count=0,
    pLvlPctiles_tail_order=np.e,
):
    """
    Make a relatively basic specification for pLvlPctiles by choosing the number
    of uniformly spaced nodes in the "body", the percentile boundaries for the
    body, the number of nodes in each tail, and the order/factor by which the
    tail percentiles approach 0 and 1 respectively.

    Parameters
    ----------
    pLvlPctile_count : int
        Number of nodes in the "body" of the percentile set.
    pLvlPctile_bound : [float,float], optional
        Percentile bounds for the "body" of the set. The default is [0.0, 1.0].
    pLvlPctile_tail_count : int, optional
       Number of nodes in each extant tail of the set. The default is 0.
    pLvlPctile_tail_order : float, optional
        Factor by which tail percentiles shrink toward 0 and 1. The default is np.e.

    Returns
    -------
    pLvlPctiles : np.array
        Array of percentiles of pLvl, usually used to construct pLvlGrid using
        the function below.
    """
    bound = pLvlPctiles_bound
    fac = 1.0 / pLvlPctiles_tail_order
    body = np.linspace(bound[0], bound[1], num=pLvlPctiles_count)

    if bound[0] > 0.0:
        lower = []
        val = bound[0]
        for i in range(pLvlPctiles_tail_count):
            val *= fac
            lower.append(val)
        lower.reverse()
        lower = np.array(lower)
    else:
        lower = np.array([])

    if bound[1] < 1.0:
        upper = []
        val = 1.0 - bound[1]
        for i in range(pLvlPctiles_tail_count):
            val *= fac
            upper.append(val)
        upper = 1.0 - np.array(upper)
    else:
        upper = np.array([])

    pLvlPctiles = np.concatenate((lower, body, upper))
    return pLvlPctiles


def make_pLvlGrid_by_simulation(
    cycles,
    T_cycle,
    PermShkDstn,
    pLvlNextFunc,
    LivPrb,
    pLogInitMean,
    pLogInitStd,
    pLvlPctiles,
    pLvlExtra=None,
):
    """
    Construct the permanent income grid for each period of the problem by simulation.
    If the model is infinite horizon (cycles=0), an approximation of the long run
    steady state distribution of permanent income is used (by simulating many periods).
    If the model is lifecycle (cycles=1), explicit simulation is used. In either
    case, the input pLvlPctiles is used to choose percentiles from the distribution.

    If the problem is neither infinite horizon nor life-cycle, this method will fail.
    If the problem is infinite horizon, cumprod(PermGroFac) must equal one.

    Parameters
    ----------
    cycles : int
        Number of times the sequence of periods happens for the agent; must be 0 or 1.
    T_cycle : int
        Number of non-terminal periods in the agent's problem.
    PermShkDstn : [distribution]
        List of permanent shock distributions in each period of the problem.
    pLvlNextFunc : [function]
        List of permanent income dynamic functions.
    LivPrb : [float]
        List of survival probabilities by period of the cycle. Only used in infinite
        horizon specifications.
    pLogInitMean : float
        Mean of log permanent income at initialization.
    pLogInitStd : float
        Standard deviaition of log permanent income at initialization.
    pLvlPctiles : [float]
        List or array of percentiles (between 0 and 1) of permanent income to
        use for the pLvlGrid.
    pLvlExtra : None or [float], optional
        Additional pLvl values to automatically include in pLvlGrid.

    Returns
    -------
    pLvlGrid : [np.array]
        List of permanent income grids for each period, constructed by simulating
        the permanent income process and extracting specified percentiles.
    """
    LivPrbAll = np.array(LivPrb)
    Agent_N = 100000

    # Simulate the distribution of persistent income levels by t_cycle in a lifecycle model
    if cycles == 1:
        pLvlNow = LogNormal(pLogInitMean, sigma=pLogInitStd, seed=31382).draw(Agent_N)
        pLvlGrid = []  # empty list of time-varying persistent income grids
        # Calculate distribution of persistent income in each period of lifecycle
        for t in range(T_cycle):
            if t > 0:
                PermShkNow = PermShkDstn[t - 1].draw(N=Agent_N)
                pLvlNow = pLvlNextFunc[t - 1](pLvlNow) * PermShkNow
            pLvlGrid.append(get_percentiles(pLvlNow, percentiles=pLvlPctiles))

    # Calculate "stationary" distribution in infinite horizon (might vary across periods of cycle)
    elif cycles == 0:
        T_long = (
            1000  # Number of periods to simulate to get to "stationary" distribution
        )
        pLvlNow = LogNormal(mu=pLogInitMean, sigma=pLogInitStd, seed=31382).draw(
            Agent_N
        )
        t_cycle = np.zeros(Agent_N, dtype=int)
        for t in range(T_long):
            # Determine who dies and replace them with newborns
            LivPrb = LivPrbAll[t_cycle]
            draws = Uniform(seed=t).draw(Agent_N)
            who_dies = draws > LivPrb
            pLvlNow[who_dies] = LogNormal(
                pLogInitMean, pLogInitStd, seed=t + 92615
            ).draw(np.sum(who_dies))
            t_cycle[who_dies] = 0

            for j in range(T_cycle):  # Update persistent income
                these = t_cycle == j
                PermShkTemp = PermShkDstn[j].draw(N=np.sum(these))
                pLvlNow[these] = pLvlNextFunc[j](pLvlNow[these]) * PermShkTemp
            t_cycle = t_cycle + 1
            t_cycle[t_cycle == T_cycle] = 0

        # We now have a "long run stationary distribution", extract percentiles
        pLvlGrid = []  # empty list of time-varying persistent income grids
        for t in range(T_cycle):
            these = t_cycle == t
            pLvlGrid.append(get_percentiles(pLvlNow[these], percentiles=pLvlPctiles))

    # Throw an error if cycles>1
    else:
        assert False, "Can only handle cycles=0 or cycles=1!"

    # Insert any additional requested points into the pLvlGrid
    if pLvlExtra is not None:
        pLvlExtra_alt = np.array(pLvlExtra)
        for t in range(T_cycle):
            pLvlGrid_t = pLvlGrid[t]
            pLvlGrid[t] = np.unique(np.concatenate((pLvlGrid_t, pLvlExtra_alt)))

    return pLvlGrid


###############################################################################


def make_persistent_income_process_dict(
    cycles,
    T_cycle,
    PermShkStd,
    PermShkCount,
    pLogInitMean,
    pLogInitStd,
    PermGroFac,
    PrstIncCorr,
    pLogCount,
    pLogRange,
):
    """
    Constructs a dictionary with several elements that characterize the income
    process for an agent with AR(1) persistent income process and lognormal transitory
    shocks (with unemployment). The produced dictionary includes permanent income
    grids and transition matrices and a mean permanent income lifecycle sequence.

    This function only works with cycles>0 or T_cycle=1.

    Parameters
    ----------
    cycles : int
        Number of times the agent's sequence of periods repeats.
    T_cycle : int
        Number of periods in the sequence.
    PermShkStd : [float]
        Standard deviation of mean one permanent income shocks in each period,
        assumed to be lognormally distributed.
    PermShkCount : int
        Number of discrete nodes in the permanent income shock distribution (can
        be used during simulation).
    pLogInitMean : float
        Mean of log permanent income at model entry.
    pLogInitStd : float
        Standard deviation of log permanent income at model entry.
    PermGroFac : [float]
        Lifecycle sequence of permanent income growth factors, *not* offset by
        one period as in most other HARK models.
    PrstIncCorr : float
        Correlation coefficient of the persistent component of income.
    pLogCount : int
        Number of gridpoints in the grid of (log) persistent income deviations.
    pLogRange : float
        Upper bound of log persistent income grid, in standard deviations from
        the mean; grid has symmetric lower bound.

    Returns
    -------
    IncomeProcessDict : dict
        Dictionary with the following entries.

    pLogGrid : [np.array]
        Age-dependent grids of log persistent income, in deviations from mean.
    pLvlMean : [float]
        Mean persistent income level by age.
    pLogMrkvArray : [np.array]
        Age-dependent Markov transition arrays among pLog levels at the start of
        each period in the sequence.
    """
    if cycles == 0:
        if T_cycle > 1:
            raise ValueError(
                "Can't handle infinite horizon models with more than one period!"
            )
        if PermGroFac[0] != 1.0:
            raise ValueError(
                "Can't handle permanent income growth in infinite horizon!"
            )

        # The single pLogGrid and transition matrix can be generated by the basic
        # Tauchen AR(1) method from HARK.distributions.
        pLogGrid, pLogMrkvArray = make_tauchen_ar1(
            pLogCount,
            sigma=PermShkStd[0],
            ar_1=PrstIncCorr,
            bound=pLogRange,
        )
        pLogGrid = [pLogGrid]
        pLogMrkvArray = [pLogMrkvArray]
        pLvlMean = [np.exp(pLogInitMean + 0.5 * pLogInitStd**2)]

    else:
        # Start with the pLog distribution at model entry
        pLvlMeanNow = np.exp(pLogInitMean + 0.5 * pLogInitStd**2)
        pLogStdNow = pLogInitStd
        pLogGridPrev = np.linspace(
            -pLogRange * pLogStdNow, pLogRange * pLogStdNow, pLogCount
        )

        # Initialize empty lists to hold output
        pLogGrid = []
        pLogMrkvArray = []
        pLvlMean = []

        for c in range(cycles):
            for t in range(T_cycle):
                # Update the distribution of persistent income deviations from mean
                pLvlMeanNow *= PermGroFac[t]
                pLogStdNow = np.sqrt(
                    (PrstIncCorr * pLogStdNow) ** 2 + PermShkStd[t] ** 2
                )
                pLogGridNow = np.linspace(
                    -pLogRange * pLogStdNow, pLogRange * pLogStdNow, pLogCount
                )

                # Compute transition distances from prior grid to this one
                pLogCuts = (pLogGridNow[1:] + pLogGridNow[:-1]) / 2.0
                pLogCuts = np.concatenate(([-np.inf], pLogCuts, [np.inf]))
                distances = np.reshape(pLogCuts, (1, pLogCount + 1)) - np.reshape(
                    PrstIncCorr * pLogGridPrev, (pLogCount, 1)
                )
                distances /= PermShkStd

                # Compute transition probabilities, ensuring that very small
                # probabilities are treated identically in both directions
                cdf_array = norm.cdf(distances)
                sf_array = norm.sf(distances)
                pLogMrkvNow = cdf_array[:, 1:] - cdf_array[:, :-1]
                pLogMrkvNowAlt = sf_array[:, :-1] - sf_array[:, 1:]
                pLogMrkvNow = np.maximum(pLogMrkvNow, pLogMrkvNowAlt)
                pLogMrkvNow /= np.sum(pLogMrkvNow, axis=1, keepdims=True)

                # Add this period's output to the lists
                pLogGrid.append(pLogGridNow)
                pLogMrkvArray.append(pLogMrkvNow)
                pLvlMean.append(pLvlMeanNow)
                pLogGridPrev = pLogGridNow

    # Gather and return the output
    IncomeProcessDict = {
        "pLogGrid": pLogGrid,
        "pLogMrkvArray": pLogMrkvArray,
        "pLvlMean": pLvlMean,
    }
    return IncomeProcessDict


###############################################################################


def combine_ind_and_agg_income_shocks(IncShkDstnInd, AggShkDstn, RNG, T_cycle):
    """
    Updates attribute IncShkDstn by combining idiosyncratic shocks with aggregate shocks.

    Parameters
    ----------
    IncShkDstnInd : [DiscreteDistribution]
        Age-varying list of idiosyncratic income shock distributions.
    AggShkDstn : DiscreteDistribution
        Aggregate productivity shock distribution.
    RNG : RandomState
        Internal random number generator.
    T_cycle : int
        Number of periods in the agent's sequence of problems.

    Returns
    -------
    IncShkDstn : [DiscreteDistribution]
        Combined idiosyncratic and aggregate income shocks, discretized, by age.
    """
    IncShkDstn = [
        combine_indep_dstns(
            IncShkDstnInd[t], AggShkDstn, seed=RNG.integers(0, 2**31 - 1)
        )
        for t in range(T_cycle)
    ]
    return IncShkDstn


def combine_markov_ind_and_agg_income_shocks(
    IncShkDstnInd, AggShkDstn, MrkvArray, RNG, T_cycle
):
    """
    Updates attribute IncShkDstn by combining idiosyncratic shocks with aggregate shocks,
    for a model with an aggregate Markov discrete state.

    Parameters
    ----------
    IncShkDstnInd : [DiscreteDistribution]
        Age-varying list of idiosyncratic income shock distributions.
    AggShkDstn : DiscreteDistribution
        Aggregate productivity shock distribution.
    MrkvArray : np.array
        Markov transition matrix among discrete macroeconomic states.
    RNG : RandomState
        Internal random number generator.
    T_cycle : int
        Number of periods in the agent's sequence of problems.

    Returns
    -------
    IncShkDstn : [[DiscreteDistribution]]
        Combined idiosyncratic and aggregate income shocks, discretized, by age
        and Markov state.
    """
    IncShkDstn = []
    N = MrkvArray.shape[0]
    for t in range(T_cycle):
        IncShkDstn.append(
            [
                combine_indep_dstns(
                    IncShkDstnInd[t][n],
                    AggShkDstn[n],
                    seed=RNG.integers(0, 2**31 - 1),
                )
                for n in range(N)
            ]
        )
    return IncShkDstn
