"""
The consumption problem of Carroll's "Theoretical Foundations of Buffer Stock
Saving", as the paper states it.

:class:`BufferStockConsumerType` solves the paper's model and refuses anything
outside it. A consumer with CRRA utility (relative risk aversion above one)
lives forever, earns a constant interest factor on its assets, and receives
labor income subject to independent and identically distributed shocks:

- a permanent shock with mean one, on a bounded interval inside the positive
  reals;
- with probability ``UnempPrb``, the zero-income event, in which income is
  ``IncUnemp`` times permanent income (zero in the paper);
- otherwise a transitory draw with mean one, on a bounded interval inside the
  positive reals, scaled so that mean transitory income is one.

The class also admits a shock whose law is bounded below but not above, such as
the lognormal truncated below only. The paper's results assume bounded shocks
(ass:shocks, and ass:shocksPositiveMinimum in its appendix), so for such a law
the record reports them as not established, with that reason. Under the
continuous expectation (IncShkExpectation "continuous") such laws are the
default: HARK's income constructor then gives both shocks the jumpless truncated
lognormal, cut off three standard deviations below, where its density is zero,
and not above.

The conditions on the parameters are computed from the true laws of the shocks,
never from their discretization, and are reported with what the paper's
theorems conclude from them. The theorems are sufficiency results, and the
report says so where it matters. The paper's text proves them for zero income
in the zero-income event; its appendix on a positive minimum of income
(sec:ApndxPositiveMinimumIncome) proves their counterparts for positive income
there. When the permanent shock takes its lowest value with positive
probability, the consumer stays away from the borrowing limit and the MPC at
the bottom is below one; without that point mass the limit can be reached and
the MPC there is one (subsec:PositiveMinimumNoWorstEvent). With a positive
``IncUnemp`` the class by default asks for a law of the first kind: the
truncated lognormal with a point mass at its infimum
(:class:`HARK.distributions.PointMassAtInfimum`). The lowest value is then the
law's infimum at every number of points of the discretization, as the lowest
transitory income is the zero-income event's.

The class builds no law of its own. Its shocks are HARK's, from
``IndShockConsumerType``'s income constructor,
:func:`HARK.Calibration.Income.IncomeProcesses.construct_lognormal_income_process_unemployment`,
which it asks for the paper's truncated lognormals by name; the laws it checks
and reads, ``PermShkLaw`` and ``TranShkLaw``, are those the constructor
records.

The grid of end-of-period assets comes from the parameters as well. The number
of its points is the one choice; :func:`make_buffer_stock_aXtraGrid` takes their
spacing and the top from the parameters of the model.

Two borrowing constraints are distinguished, and everything that depends on
which one is in force is written per scenario:

- ``"natural"``: no artificial constraint, or one at or below the natural
  borrowing constraint, so that it cannot bind. This is the paper's problem.
- ``"artificial"``: an artificial constraint above the natural one, so that it
  binds: end-of-period assets may not fall below ``BoroCnstArt``, which is at
  most zero. The worst income is then positive: either the zero-income event
  has probability zero, the paper's "liquidity constrained problem", or income
  in it is positive. For this scenario the paper's results are for the
  constraint at zero: under perfect foresight (prop:PFCExist), and under
  uncertainty for the liquidity constrained consumer and for a consumer who may
  not borrow while income in the zero-income event is positive
  (thm:existenceNoWorst, prop:NoWorstTargets). For a constraint below zero the
  report claims nothing on the paper's authority.

The labels in the report and in this module (thm:target, eq:WRICWorst, ...)
are the paper's. :func:`paper_url` gives the place of each in the paper's web
edition.

References
----------
Carroll, Christopher D. "Theoretical Foundations of Buffer Stock Saving."
https://llorracc.github.io/BufferStockTheory/ ; its appendix "Positive Minimum
Income": https://llorracc.github.io/BufferStockTheory/#sec-apndxpositiveminimumincome
"""

import warnings
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from typing import NamedTuple

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import norm

from HARK import _log, set_verbosity_level
from HARK.ConsumptionSaving.ConsIndShockModel import (
    IndShockConsumerType,
    calc_boro_const_nat,
    calc_boro_const_nat_inf_horizon,
    calc_human_wealth_closed_form,
    calc_patience_factor,
    get_income_shock_laws,
    calc_v_next,
    solve_one_period_ConsIndShock,
    solve_one_period_ConsIndShock_continuous,
    IndShockConsumerType_constructors_default,
    IndShockConsumerType_kNrmInitDstn_default,
    IndShockConsumerType_pLvlInitDstn_default,
    IndShockConsumerType_simulation_default,
)
from HARK.interpolation import (
    CubicHermiteInterp,
    HARKinterpolator1D,
    LinearInterp,
    LowerEnvelope,
    MargMargValueFuncCRRA,
    MargValueFuncCRRA,
    ValueFuncCRRA,
)
from HARK.Calibration.Income.IncomeProcesses import (
    _shock_bounds,
    _shock_tails,
    construct_lognormal_income_process_unemployment,
    get_PermShkLaw_from_IncShkDstn,
    get_TranShkLaw_from_IncShkDstn,
)
from HARK.distributions import (
    DiscreteDistribution,
    PointMassAtInfimum,
    expected,
    expected_continuous,
)
from HARK.distributions.continuous import _quantile_expectation
from HARK.rewards import UtilityFuncCRRA
from HARK.utilities import make_grid_exp_mult

__all__ = [
    "paper_url",
    "BufferStockConsumerType",
    "BufferStockConditions",
    "calc_buffer_stock_conditions",
    "calc_natural_borrowing_constraint",
    "constraint_scenario",
    "init_buffer_stock",
    "make_buffer_stock_aXtraGrid",
]


PAPER_URL = "https://llorracc.github.io/BufferStockTheory/"

# The two statements the web edition anchors otherwise than by their labels
_PAPER_ANCHORS = {
    "thm:convgtobellman": "sufficient-conditions-for-non-degenerate-solution",
    "ass:shocksPositiveMinimum": "subsec-positiveminimumsetup",
}


def paper_url(label):
    """
    The place of one of the paper's labels in its web edition: for example,
    paper_url("thm:existencePositiveMinimum") is
    https://llorracc.github.io/BufferStockTheory/#thm-existencepositiveminimum.
    The web edition makes each label an anchor, in lower case with a hyphen for
    the colon, but for two statements: the existence theorem
    (thm:convgtobellman) is at the anchor of its heading, and the appendix's
    assumption on the shocks (ass:shocksPositiveMinimum) at the start of the
    subsection it opens (subsec:PositiveMinimumSetup). A label it does not show
    as an anchor leads to the top of the page.

    Parameters
    ----------
    label : str
        A label of the paper, as this module cites it.

    Returns
    -------
    url : str
    """
    anchor = _PAPER_ANCHORS.get(label, label.lower().replace(":", "-"))
    return PAPER_URL + "#" + anchor


###############################################################################
# The shock laws, read only through their generic interface
###############################################################################


def _law_bounds(law):
    """The infimum and supremum of a shock law."""
    if isinstance(law, DiscreteDistribution):
        atoms = np.ravel(law.atoms)
        return float(atoms.min()), float(atoms.max())
    return float(np.ravel(law.infimum)[0]), float(np.ravel(law.supremum)[0])


def _law_expect(law, func):
    """
    The expectation of func under a shock law: a sum over a discrete law's
    atoms, the value at the point of a law whose infimum is its supremum (as
    HARK records a lognormal with no variance), and otherwise by quadrature of
    the law's quantile function.
    """
    if isinstance(law, DiscreteDistribution):
        return float(np.dot(law.pmv, func(np.ravel(law.atoms))))
    inf, sup = _law_bounds(law)
    if inf == sup:
        return float(np.ravel(func(np.array([inf])))[0])
    if isinstance(law, PointMassAtInfimum):
        return law.expect(func)
    return _quantile_expectation(law, func)


def _law_mass_at_infimum(law):
    """
    The probability that a shock law puts on its infimum: read from the atoms
    of a discrete law, one for a law whose infimum is its supremum, from
    infimum_prb where a law records one, and zero for a continuous law.
    """
    if isinstance(law, DiscreteDistribution):
        atoms = np.ravel(law.atoms)
        return float(np.sum(np.asarray(law.pmv)[atoms == atoms.min()]))
    inf, sup = _law_bounds(law)
    if inf == sup:
        return 1.0
    return float(getattr(law, "infimum_prb", 0.0))


def _worst_income(UnempPrb, IncUnemp, TranShkLaw):
    """
    The worst transitory income under the laws, and its probability: IncUnemp
    with probability UnempPrb when the zero-income event can happen; otherwise
    the infimum of the transitory draw, with the mass its law puts there.
    """
    if UnempPrb > 0.0:
        return float(IncUnemp), float(UnempPrb)
    return _law_bounds(TranShkLaw)[0], _law_mass_at_infimum(TranShkLaw)


def _is_point_at_one(law):
    return _law_bounds(law) == (1.0, 1.0)


###############################################################################
# Constructors
###############################################################################


def _bounds_in_force(inf, sup, tails):
    """
    A shock's bounds as the class takes them: a bound left None is the default
    for its tails (_shock_bounds), and no bound is an infinite one, so that the
    income constructor reads it as none under either expectation.
    """
    inf, sup = _shock_bounds(inf, sup, tails)
    return (-np.inf if inf is None else inf), (np.inf if sup is None else sup)


def make_buffer_stock_IncShkDstn(
    PermShkStd,
    PermShkCount,
    PermShk_inf,
    PermShk_sup,
    PermShk_tails,
    PermShkMinPrb,
    TranShkStd,
    TranShkCount,
    TranShk_inf,
    TranShk_sup,
    TranShk_tails,
    UnempPrb,
    IncUnemp,
    RNG,
    IncShkExpectation="atoms",
):
    """
    The discretized joint distribution of the permanent shock and the transitory
    shock, the latter including the zero-income event with probability UnempPrb
    and income IncUnemp, as HARK's income constructor builds it
    (construct_lognormal_income_process_unemployment) for the one period that
    repeats. The employed draws are scaled by (1 - UnempPrb * IncUnemp) /
    (1 - UnempPrb), so mean transitory income is one; when UnempPrb is zero there
    is no such event. The laws are those PermShk_tails and TranShk_tails name,
    at the bounds PermShk_inf and PermShk_sup (TranShk_inf and TranShk_sup) in
    standard deviations of their logs, whose logs have standard deviation
    PermShkStd (TranShkStd). Left None, they are the defaults for the
    expectation IncShkExpectation (SHOCK_BOUND_DEFAULT): over the atoms the
    paper's laws, mean-one lognormals truncated at three standard deviations;
    under the continuous expectation the jumpless truncated lognormal, cut off
    three standard deviations below and not above. The class applies them
    itself, so its laws are bounded whatever HARK's own default laws are.

    With positive income in the zero-income event the permanent shock's law has
    a point mass at its infimum, so that its lowest value has positive
    probability (ass:shocksPositiveMinimum), of probability PermShkMinPrb; when
    that is None and the law is truncated, the probability that a lognormal
    which is not truncated puts below the lower bound, norm.cdf of it, so that
    the mass the truncation removes at the bottom sits on the bound. The
    jumpless law, whose density is zero at its bound, gets no point mass unless
    PermShkMinPrb gives one. PermShkMinPrb of zero gives the law with no point
    mass, with which the borrowing limit can be reached (item:NoPointMass).
    """
    # The tails and bounds in force: left None, the defaults for the expectation
    # the class takes over the shocks (_shock_tails, _shock_bounds), so that its
    # laws are bounded whatever HARK's own defaults are; an infinite bound is no
    # bound, and is passed on as one
    PermShk_tails = _shock_tails(PermShk_tails, IncShkExpectation)
    TranShk_tails = _shock_tails(TranShk_tails, IncShkExpectation)
    PermShk_inf, PermShk_sup = _bounds_in_force(PermShk_inf, PermShk_sup, PermShk_tails)
    TranShk_inf, TranShk_sup = _bounds_in_force(TranShk_inf, TranShk_sup, TranShk_tails)
    prb = None
    if UnempPrb > 0.0 and IncUnemp > 0.0:
        if PermShkMinPrb is not None:
            prb = PermShkMinPrb
        elif PermShk_tails == "truncated" and np.isfinite(PermShk_inf):
            prb = norm.cdf(PermShk_inf)
        # Zero is no point mass; anything else outside (0, 1) is reported by
        # check_restrictions
        if prb is not None and not 0.0 < prb < 1.0:
            prb = None
    # An inadmissible UnempPrb is reported by check_restrictions, not here
    with np.errstate(divide="ignore", invalid="ignore"):
        return construct_lognormal_income_process_unemployment(
            T_cycle=1,
            PermShkStd=[PermShkStd],
            PermShkCount=PermShkCount,
            TranShkStd=[TranShkStd],
            TranShkCount=TranShkCount,
            T_retire=0,
            UnempPrb=UnempPrb,
            IncUnemp=IncUnemp,
            UnempPrbRet=0.0,
            IncUnempRet=0.0,
            RNG=RNG,
            PermShk_inf=PermShk_inf,
            PermShk_sup=PermShk_sup,
            TranShk_inf=TranShk_inf,
            TranShk_sup=TranShk_sup,
            PermShk_tails=PermShk_tails,
            TranShk_tails=TranShk_tails,
            PermShkMinPrb=prb,
            IncShkExpectation=IncShkExpectation,
        )


def get_PermShkLaw(IncShkDstn):
    """The law of the permanent shock, as HARK's income constructor records it."""
    return get_PermShkLaw_from_IncShkDstn(IncShkDstn)[0]


def get_TranShkLaw(IncShkDstn):
    """
    The law of the transitory draw when income is not zero, with mean one, as
    HARK's income constructor records it.
    """
    return get_TranShkLaw_from_IncShkDstn(IncShkDstn)[0]


def get_PermShkLawInf(PermShkLaw):
    """The infimum of the permanent shock's law."""
    return _law_bounds(PermShkLaw)[0]


def get_WorstInc(UnempPrb, IncUnemp, TranShkLaw):
    """
    The worst transitory income under the laws: IncUnemp when the zero-income
    event can happen, otherwise the infimum of the transitory draw.
    """
    return _worst_income(UnempPrb, IncUnemp, TranShkLaw)[0]


def make_buffer_stock_aXtraGrid(
    aXtraCount,
    CRRA,
    DiscFac,
    Rfree,
    PermGroFac,
    UnempPrb,
    IncUnemp,
    PermShkLaw,
    TranShkLaw,
    BoroCnstArt=None,
    aXtraMax=None,
    aXtraMin=None,
    aXtraNestFac=None,
    aXtraExtra=None,
):
    r"""
    The grid of end-of-period assets above the borrowing limit, from the number
    of its points and the parameters of the model. It needs nothing from the
    solution, and no other number is chosen.

    With N points, a scale s and a top A, the points are

    .. math::
        a_i = s \left[(1 + A/s)^{i/N} - 1\right], \quad i = 1, \dots, N,

    equal steps in log(a + s): close to even below s, a constant ratio far above
    it. The relative error of interpolating consumption linearly is then of the
    same order everywhere on the grid, that of the step squared over eight. Above
    the top consumption is extrapolated.

    *The scale* is the shortest of three lengths over which the MPC changes near
    the borrowing limit: the transitory draw's standard deviation, the worst
    income where it is positive and, where the natural limit binds, the weak
    return patience factor :math:`\wp^{1/\rho}Þ/R`, by which the MPC there falls
    short of one. Here :math:`Þ = (R\beta)^{1/\rho}` is the absolute
    patience factor and :math:`\wp` the worst event's probability.

    *The top* comes from a consumer who holds the highest gridpoint's assets and
    consumes the perfect foresight amount, :math:`(1 - Þ/R)(m + h)`. Human
    wealth, :math:`h = G/(R - G)` less what may be borrowed, is the one length in
    that rule. From there wealth grows by the factor :math:`(Þ/G)/\psi` a period,
    and the chance that wealth of h ever reaches A, discounted at G/R, falls with
    A like :math:`(A/h)^{-\lambda}`, where :math:`\lambda` is the larger root of

    .. math::
        \frac{G}{R} E\left[\psi \left(\frac{Þ/G}{\psi}\right)^{\lambda}\right] = 1,

    with the expectation over the permanent shock's own distribution. What
    happens above the top reaches the solution below it with that weight. Where
    consumption is smooth, linear interpolation's error falls like
    :math:`N^{-2}`, so the top is where the weight is :math:`N^{-2}`,

    .. math::
        A = h N^{2/\lambda}.

    Where human wealth is finite, :math:`\lambda` is above one exactly where the
    RIC holds, and above :math:`\rho` exactly where the FVAC does. Where it would
    be below one it is taken as one. Where the lowest :math:`\psi` is at or above
    :math:`Þ/G`, wealth far above the limit cannot grow: :math:`\lambda` is
    infinite, and the top is h.

    Where the FHWC fails, human wealth is infinite and there is no perfect
    foresight rule to consume by: h is then replaced by 1/(1 - Þ/G), where the
    market resources of a consumer who spends the share :math:`1 - Þ/R` of them
    settle. Where the GICRaw fails too, neither is finite, and aXtraMax must be
    given.

    The shocks enter only through their distributions: the worst income and the
    borrowing limit through the infima, the rest through exact moments. The
    discretized values are not used, so the grid is the same for any number of
    them, and the same under the continuous expectation, as long as the
    distributions are.

    Parameters
    ----------
    aXtraCount : int
        The number of points, N.
    CRRA, DiscFac, Rfree, PermGroFac, UnempPrb, IncUnemp, BoroCnstArt :
        Parameters of the model, as :class:`BufferStockConsumerType` takes them.
    PermShkLaw, TranShkLaw : distribution
        The distributions of the permanent shock and of the transitory draw.
    aXtraMax : float or None
        The top; None, the default, for the one the parameters give.
    aXtraMin, aXtraNestFac, aXtraExtra : None
        Parameters of HARK's nested grid, :func:`HARK.utilities.make_assets_grid`,
        which this grid does not take; anything but None is refused.

    Returns
    -------
    aXtraGrid : np.ndarray or None
        None where the parameters give no grid: those
        :meth:`BufferStockConsumerType.check_restrictions` refuses, and those
        with which aXtraMax must be given, as it then says.
    """
    nested = {
        "aXtraMin": aXtraMin,
        "aXtraNestFac": aXtraNestFac,
        "aXtraExtra": aXtraExtra,
    }
    nested = [name for name, value in nested.items() if value is not None]
    if nested:
        raise ValueError(
            f"BufferStockConsumerType's asset grid does not take {', '.join(nested)}: it "
            "comes from aXtraCount, the model's parameters and, if given, aXtraMax. For "
            'HARK\'s nested grid, pass constructors={"aXtraGrid": make_assets_grid} with '
            "all of make_assets_grid's parameters."
        )
    R, G, DiscFac, CRRA = (
        float(np.ravel(value)[0]) for value in (Rfree, PermGroFac, DiscFac, CRRA)
    )
    if not min(R, G, DiscFac, CRRA) > 0.0:
        return None  # check_restrictions says why
    RPFac = calc_patience_factor(R, DiscFac, CRRA)
    WorstInc, WorstPrb = _worst_income(float(UnempPrb), IncUnemp, TranShkLaw)
    BoroCnst = calc_natural_borrowing_constraint(
        R, G, WorstInc, _law_bounds(PermShkLaw)[0]
    )

    lengths = [_dist_std(TranShkLaw), WorstInc]
    if constraint_scenario(BoroCnstArt, BoroCnst) == NATURAL:
        if WorstInc > 0.0:
            WorstPrb *= _law_mass_at_infimum(PermShkLaw)
        lengths.append(WorstPrb ** (1.0 / CRRA) * RPFac)
    else:
        BoroCnst = BoroCnstArt
    scale = min((length for length in lengths if length > 0.0), default=np.nan)

    if aXtraMax is None:
        GPFac = RPFac * R / G
        wealth = calc_human_wealth_closed_form(G, R)
        if wealth < np.inf:
            wealth += BoroCnst
        else:
            wealth = 1.0 / (1.0 - GPFac) if GPFac < 1.0 else np.inf
        exponent = _wealth_tail_exponent(GPFac, G / R, PermShkLaw)
        aXtraMax = wealth * aXtraCount ** (2.0 / exponent)
    if not (0.0 < scale < np.inf and 0.0 < aXtraMax < np.inf):
        return None  # check_restrictions says why
    return scale * make_grid_exp_mult(0.0, aXtraMax / scale, aXtraCount + 1, 1)[1:]


def _dist_std(dist):
    """The standard deviation of a shock's distribution; zero for a point mass."""
    lowest, highest = _law_bounds(dist)
    if lowest == highest:
        return 0.0  # exactly, where a sum over quadrature nodes may round
    mean = expected_continuous(dstns=dist)
    return np.sqrt(expected_continuous(lambda x: (x - mean) ** 2, dist)).item()


def _wealth_tail_exponent(GPFac, FHWFac, PermShkLaw):
    """
    The larger root x of FHWFac E[psi (GPFac / psi)^x] = 1, with the expectation
    over the permanent shock's own distribution, or one if the root is below one.
    It is infinite where the lowest psi is at or above GPFac, since the left side
    then only falls as x rises. Where there is no root, which needs the FHWC and
    the FVAC to fail, it is where the left side is lowest.
    """
    lowest = _law_bounds(PermShkLaw)[0]
    if not lowest > 0.0:
        return np.nan  # check_restrictions refuses the distribution
    if lowest >= GPFac:
        return np.inf
    limit = np.log(GPFac / lowest)

    def log_left_side(y):
        """y times the log of the left side at x = 1/y, for y from zero to one."""
        if y == 0.0:
            return limit
        mean = expected_continuous(
            lambda psi: psi * (lowest / psi) ** (1.0 / y), PermShkLaw
        ).item()
        if mean == 0.0:  # underflow: y is as good as zero
            return limit
        return limit + y * np.log(FHWFac * mean)

    # log_left_side is convex and starts above zero, so its first root, the larger
    # x, lies before any y at which it is negative
    y = 1.0
    if FHWFac >= 1.0:
        y = minimize_scalar(
            lambda y: log_left_side(y) / y, bounds=(0.0, 1.0), method="bounded"
        ).x
    if log_left_side(y) < 0.0:
        y = brentq(log_left_side, 0.0, y)
    return 1.0 / y


###############################################################################
# The one-period solver
###############################################################################


def solve_one_period_ConsBufferStock(
    solution_next,
    IncShkDstn,
    LivPrb,
    DiscFac,
    CRRA,
    Rfree,
    PermGroFac,
    BoroCnstArt,
    aXtraGrid,
    vFuncBool,
    CubicBool,
    WorstInc,
    PermShkLawInf,
    cFuncSlopeAboveGrid,
):
    """
    IndShockConsumerType's one-period solver, with the natural borrowing
    constraint taken from the true laws, and, where the perfect foresight limit
    is not finite, a different extrapolation above the grid.

    That solver imposes the natural constraint from the infima the income
    distribution records, which for this class's distribution are its laws'
    (a discrete law's are its atoms' least and greatest). The class imposes the
    laws' constraint itself too, as it reads the laws, in which a discrete law's
    atoms are its support; the two are then the same number, and where they
    ever differ the tighter binds. When the worst income under the laws,
    WorstInc, is positive, the lowest atoms lie above the laws' infima, so the
    atoms' own limit is looser than the laws', and repayment would not be
    certain under the true laws. The laws' constraint,
    (mNrmMin next period - WorstInc) G PermShkLawInf / R, is then imposed as an
    artificial constraint is, unless the artificial constraint is tighter. With
    zero income in the zero-income event both natural constraints are zero, and
    nothing changes. Nor does anything change when the laws' infima are atoms
    of the discretization, as for a discrete law: the two constraints are then
    the same number, and that solver's MPC at the bottom is the laws'.

    Where a constraint binds as an artificial one, the user's or the laws',
    that solver starts its asset grid at the constraint, with the constraint
    itself as a gridpoint, so the kink where it stops binding is a node of the
    solution and no gridpoints are spent below it, where the solution takes
    the constraint line. The solution records the kink, as that solver's does:
    mNrmKink, cNrmKink and MPCaboveKink, NaN where the natural constraint binds.

    Above its grid, that solver's consumption function approaches the perfect
    foresight solution of the current horizon. In the infinite horizon with the
    RIC or the FHWC failing, that solution does not converge as the horizon
    extends, and an extrapolation toward it would feed back into the grid. The
    class then sets cFuncSlopeAboveGrid to the limiting MPC (zero when the RIC
    fails), and the consumption function is extended above the grid along the
    line through its top gridpoint with that slope: since c is concave and its
    MPC is never below that limit, this is a lower bound on the true function.
    When cFuncSlopeAboveGrid is None, the solver's extrapolation is kept.
    """
    return _solve_one_period_ConsBufferStock(
        solve_one_period_ConsIndShock,
        {},  # no options: the laws' constraint is imposed in the body
        solution_next,
        IncShkDstn,
        LivPrb,
        DiscFac,
        CRRA,
        Rfree,
        PermGroFac,
        BoroCnstArt,
        aXtraGrid,
        vFuncBool,
        CubicBool,
        WorstInc,
        PermShkLawInf,
        cFuncSlopeAboveGrid,
    )


def solve_one_period_ConsBufferStock_continuous(
    solution_next,
    IncShkDstn,
    LivPrb,
    DiscFac,
    CRRA,
    Rfree,
    PermGroFac,
    BoroCnstArt,
    aXtraGrid,
    vFuncBool,
    CubicBool,
    WorstInc,
    PermShkLawInf,
    cFuncSlopeAboveGrid,
    PermShkQuadCount=4,
    TranShkQuadCount=4,
):
    """
    solve_one_period_ConsBufferStock with IndShock's continuous expectation
    (IncShkExpectation "continuous"): the expectations over the income shocks
    are taken against the laws IncShkDstn records, with PermShkQuadCount and
    TranShkQuadCount Gauss-Legendre nodes a piece, instead of over its atoms.
    The laws must be continuous: a law with an atom, such as
    :class:`PointMassAtInfimum` or a discrete law, is refused. That solver
    takes the natural constraint from the laws' infima, which are those the
    class reads, and finds whether the consumption function has a kink there.
    """
    for law in get_income_shock_laws(IncShkDstn)[:2]:
        base = getattr(law, "law", law)  # a rescaled law's own
        if isinstance(base, (PointMassAtInfimum, DiscreteDistribution)):
            raise ValueError(
                'IncShkExpectation "continuous" needs continuous laws of the '
                f"shocks, not {type(base).__name__}; with positive IncUnemp, "
                "PermShkMinPrb=0 gives the permanent shock's law without its "
                "point mass."
            )
    return _solve_one_period_ConsBufferStock(
        solve_one_period_ConsIndShock_continuous,
        dict(PermShkQuadCount=PermShkQuadCount, TranShkQuadCount=TranShkQuadCount),
        solution_next,
        IncShkDstn,
        LivPrb,
        DiscFac,
        CRRA,
        Rfree,
        PermGroFac,
        BoroCnstArt,
        aXtraGrid,
        vFuncBool,
        CubicBool,
        WorstInc,
        PermShkLawInf,
        cFuncSlopeAboveGrid,
    )


def _solve_one_period_ConsBufferStock(
    solver,
    options,
    solution_next,
    IncShkDstn,
    LivPrb,
    DiscFac,
    CRRA,
    Rfree,
    PermGroFac,
    BoroCnstArt,
    aXtraGrid,
    vFuncBool,
    CubicBool,
    WorstInc,
    PermShkLawInf,
    cFuncSlopeAboveGrid,
):
    """The body of both solvers: solver is IndShock's, called with options."""
    if WorstInc > 0.0:
        # In the arithmetic of calc_boro_const_nat, so that equal constraints
        # are equal numbers
        BoroCnstNatLaw = (solution_next.mNrmMin - WorstInc) * (
            (PermGroFac * PermShkLawInf) / Rfree
        )
        BoroCnstNatAtoms = calc_boro_const_nat(
            solution_next.mNrmMin, IncShkDstn, Rfree, PermGroFac, use_infimum=False
        )
        if BoroCnstNatLaw > BoroCnstNatAtoms and (
            BoroCnstArt is None or BoroCnstArt < BoroCnstNatLaw
        ):
            BoroCnstArt = BoroCnstNatLaw
    solution = solver(
        solution_next,
        IncShkDstn,
        LivPrb,
        DiscFac,
        CRRA,
        Rfree,
        PermGroFac,
        BoroCnstArt,
        aXtraGrid,
        vFuncBool,
        CubicBool,
        **options,
    )
    if vFuncBool and np.isnan(solution.mNrmKink):  # the natural limit binds

        def value(m, c):
            """Value at gridpoints of the consumption function."""
            if solver is solve_one_period_ConsIndShock_continuous:
                return solution.vFunc(m)  # exact at these points
            return UtilityFuncCRRA(CRRA)(c) + DiscFac * LivPrb * expected(
                calc_v_next,
                IncShkDstn,
                args=(m - c, Rfree, CRRA, PermGroFac, solution_next.vFunc),
            )

        solution.vFunc = _make_vFunc_to_the_natural_limit(
            solution, value, aXtraGrid[0], CRRA
        )
    elif vFuncBool:
        solution.vFunc = _extend_vFunc_to_the_constraint(solution, aXtraGrid, CRRA)
    if cFuncSlopeAboveGrid is not None:
        _extend_along_a_line(solution, cFuncSlopeAboveGrid, CRRA, CubicBool)
    return solution


class InverseValueFuncToBorrowingLimit(HARKinterpolator1D):
    """
    The inverse value function u^(-1)(v(m)) down to the borrowing limit, where
    consumption is zero, value minus infinity and its inverse zero. From the
    gridpoint mNrm[-1] up it is the interpolated function above. Below, where
    interpolating it would take gridpoints very close to the limit, it is the
    inverse of value at mNrm[-1] less the integral of value's derivative, the
    marginal utility of consumption, along the line segments between the
    consumption function's gridpoints. Below the limit it is nan.

    Parameters
    ----------
    above : HARKinterpolator1D
        The inverse value function from mNrm[-1] up.
    CRRA : float
        Relative risk aversion.
    mNrm, cNrm : np.ndarray
        The consumption function's gridpoints from the limit, where consumption
        is zero, to the lowest one that above interpolates.
    """

    distance_criteria = ["above"]

    def __init__(self, above, CRRA, mNrm, cNrm):
        self.above, self.CRRA, self.mNrm, self.cNrm = above, CRRA, mNrm, cNrm
        self.MPC = np.diff(cNrm) / np.diff(mNrm)

    def _evaluate(self, m):
        vNvrs = np.asarray(self.above(m), dtype=float)
        below = (m >= self.mNrm[0]) & (m < self.mNrm[-1])
        u = UtilityFuncCRRA(self.CRRA)
        with np.errstate(divide="ignore"):  # value is minus infinity at the limit
            v = u(self.above(self.mNrm[-1])) + np.zeros(below.sum())
            for i, MPC in enumerate(self.MPC):
                c = self.cNrm[i] + MPC * (m[below] - self.mNrm[i])
                top = self.cNrm[i + 1]
                v -= (u(top) - u(np.clip(c, self.cNrm[i], top))) / MPC
            vNvrs[below] = u.inv(v)
        return vNvrs

    def _der(self, m):
        dydm = np.asarray(self.above.derivative(m), dtype=float)
        below = (m >= self.mNrm[0]) & (m < self.mNrm[-1])
        c = np.interp(m[below], self.mNrm, self.cNrm)
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = (self._evaluate(m[below]) / c) ** self.CRRA  # u'(c) / u'(vNvrs)
        limit = self.MPC[0] ** (-self.CRRA / (1.0 - self.CRRA))
        dydm[below] = np.where(c > 0.0, slope, limit)
        return dydm


def _make_vFunc_to_the_natural_limit(solution, value, aXtraMin, CRRA):
    """
    The value function where the natural limit binds. It interpolates value at
    the consumption function's own gridpoints, whose end-of-period value is an
    expectation of next period's value, from the lowest gridpoint of the asset
    grid up; below, InverseValueFuncToBorrowingLimit takes it from consumption.

    IndShockConsumerType's solver interpolates value down to the limit. Just
    above it almost all resources are consumed, so end-of-period assets stay
    below the lowest asset gridpoint over many gridpoints of market resources,
    and value there is right only if that asset gridpoint is within about 1e-8
    of the limit.

    Parameters
    ----------
    solution : ConsumerSolution
        This period's, from IndShockConsumerType's solver.
    value : function
        Value at gridpoints (m, c) of the consumption function.
    aXtraMin : float
        The asset grid's lowest gridpoint, measured from the limit.
    CRRA : float
        Relative risk aversion.
    """
    u = UtilityFuncCRRA(CRRA)
    m = np.asarray(solution.cFunc.functions[0].x_list)
    c = np.asarray(solution.cFunc.functions[0].y_list)
    # The continuous expectation's solver adds gridpoints below the grid's lowest
    first = np.searchsorted(m - c, solution.mNrmMin + aXtraMin * (1.0 - 1e-6))
    v = value(m[first:], c[first:])
    MPCminNvrs = solution.MPCmin ** (-CRRA / (1.0 - CRRA))
    vNvrsFunc = CubicHermiteInterp(
        m[first:],
        u.inv(v),
        u.der(c[first:]) * u.derinv(v, order=(0, 1)),
        MPCminNvrs * solution.hNrm,
        MPCminNvrs,
    )
    vNvrsFunc = InverseValueFuncToBorrowingLimit(
        vNvrsFunc, CRRA, m[: first + 1], c[: first + 1]
    )
    return ValueFuncCRRA(vNvrsFunc, CRRA)


def _extend_vFunc_to_the_constraint(solution, aXtraGrid, CRRA):
    """
    The value function where a constraint above the natural limit binds. Up to the
    kink end-of-period assets stay at the constraint, and value is the utility of
    consumption plus a constant. IndShockConsumerType's solver interpolates value
    from the constraint to the first gridpoint above it as if the constant were
    negligible, which it is only very close to the constraint when CRRA is near
    one. So its value function is kept from the last of its gridpoints below the
    kink up (the first, if the kink is below them all), and
    InverseValueFuncToBorrowingLimit takes value from consumption below.

    Parameters
    ----------
    solution : ConsumerSolution
        This period's, from IndShockConsumerType's solver.
    aXtraGrid : np.ndarray
        The asset grid, measured from the constraint; the value function's
        gridpoints lie as far above it.
    CRRA : float
        Relative risk aversion.
    """
    gridpoints = solution.mNrmMin + aXtraGrid
    top = gridpoints[max(np.searchsorted(gridpoints, solution.mNrmKink) - 1, 0)]
    own = np.asarray(solution.cFunc.functions[0].x_list)  # from the kink up
    own = own[(own > solution.mNrmMin) & (own < top)]
    m = np.concatenate(([solution.mNrmMin], own, [top]))
    c = np.insert(solution.cFunc(m[1:]), 0, 0.0)
    vNvrsFunc = InverseValueFuncToBorrowingLimit(solution.vFunc.vFuncNvrs, CRRA, m, c)
    return ValueFuncCRRA(vNvrsFunc, CRRA)


def _extend_along_a_line(solution, slope, CRRA, CubicBool):
    """
    Replace the consumption function's extrapolation above the grid by the line
    through the top gridpoint with the given slope, and rebuild the marginal
    value functions from it.
    """
    unconstrained, constrained = solution.cFunc.functions
    x = np.asarray(unconstrained.x_list)
    y = np.asarray(unconstrained.y_list)
    slope = float(slope)
    if CubicBool:
        unconstrained = CubicHermiteInterp(
            x,
            y,
            np.asarray(unconstrained.dydx_list),
            y[-1] - slope * x[-1],
            slope,
        )
        if getattr(solution, "mNrmLinearEnd", None) is not None:
            # the continuous expectation's linear first segment, from the limit
            unconstrained.set_linear_segment(0)
        for segment in getattr(solution.cFunc.functions[0], "power_segments", {}):
            # and its power segment above a kink at the natural limit
            unconstrained.set_power_segment(segment)
    else:
        # A point on the line makes the last segment's slope the limiting MPC
        unconstrained = LinearInterp(
            np.append(x, x[-1] + 1.0), np.append(y, y[-1] + slope)
        )
    solution.cFunc = LowerEnvelope(unconstrained, constrained, nan_bool=False)
    solution.vPfunc = MargValueFuncCRRA(solution.cFunc, CRRA)
    if CubicBool:
        solution.vPPfunc = MargMargValueFuncCRRA(solution.cFunc, CRRA)


###############################################################################
# The conditions
###############################################################################


@dataclass(frozen=True)
class BufferStockCondition:
    """
    The result of one condition of the paper.

    Attributes
    ----------
    name : str
        The condition's name, as a key of an agent's ``conditions``.
    factor_name : str
        The name of its factor, as a key of an agent's ``bilt``.
    factor : float
        The factor, which the condition compares with one.
    holds : bool
        Whether the condition holds.
    meaning : str
        What the paper concludes from the result or, where its theorems are not
        proved for the parameters, which of them the condition is a hypothesis of.
    """

    name: str
    factor_name: str
    factor: float
    holds: bool
    meaning: str


@dataclass(frozen=True)
class BufferStockConditions:
    """
    The paper's conditions for one set of parameters, and what its theorems
    conclude from them. See :func:`calc_buffer_stock_conditions`.

    Attributes
    ----------
    conditions : dict
        A :class:`BufferStockCondition` for each of AIC, RIC, WRIC, GICRaw,
        GICMod, GICSdl, GICHrm, FHWC, PFFVAC and FVAC.
    WorstInc : float
        The worst transitory income under the laws: IncUnemp when the
        zero-income event can happen, otherwise the infimum of the transitory
        draw.
    WorstPrb : float
        The probability of the worst income event: UnempPrb when income in the
        zero-income event is zero, as in the paper; otherwise the probability
        that the transitory income and the permanent shock are both at their
        worst.
    MPCmin : float
        The limiting MPC as market resources go to infinity.
    MPCmax : float
        The limiting MPC as market resources go to their minimum.
    hNrm : float
        Human wealth as a ratio to permanent income, excluding this period's
        income, as in a solution's ``hNrm`` (the paper's h counts it, and is one
        larger).
    BoroCnstNat : float
        The natural borrowing constraint on end-of-period assets: zero when the
        worst income is zero, as in the paper.
    BoroCnstArt : float or None
        The artificial borrowing constraint, if any.
    scenario : str
        "natural" or "artificial": see :func:`constraint_scenario`.
    existence : str
        What the paper establishes about a limiting solution. "established"
        when an existence theorem of the paper applies and its hypotheses hold,
        so a non-degenerate limiting solution exists (thm:convgtobellman, under
        the WRIC and the FVAC); "fails" when the paper shows that the limiting
        solution is degenerate, as when the WRIC fails, so that consumption goes
        to zero everywhere as the horizon extends; "not established" where the
        paper proves nothing, as when the FVAC fails with the WRIC holding, or
        when a shock's law has no upper bound, which every result of the paper
        assumes (ass:shocks, ass:shocksPositiveMinimum). With
        positive income in the zero-income event the theorems are the
        appendix's, and need minimum human wealth to be finite: when the
        permanent shock takes its lowest value with positive probability,
        thm:existencePositiveMinimum; when it does not, the borrowing limit can
        be reached and thm:existenceNoWorst needs only the FVAC. Where minimum
        human wealth is not finite, prop:InfiniteMinHumanWealth. Where an
        artificial constraint binds, the paper's results are for the constraint
        at zero: prop:PFCExist under perfect foresight; under uncertainty,
        thm:existenceNoWorst, under the FVAC, for the liquidity constrained
        consumer with no zero-income event (item:Restrained) and for a consumer
        who may not borrow while income in that event is positive
        (item:Artificial). Otherwise "not established".
    existence_basis : str
        The statement of the paper on which ``existence`` rests, or why the
        paper establishes nothing.
    target_guaranteed : bool
        Whether a theorem of the paper guarantees a unique buffer stock target:
        a limiting solution is established under uncertainty, and the GICMod
        holds (thm:target; with positive income in the zero-income event,
        thm:targetPositiveMinimum; where the borrowing limit can be reached,
        prop:NoWorstTargets).
    pseudo_target_guaranteed : bool
        Whether a theorem of the paper guarantees a unique pseudo-target: a
        limiting solution is established under uncertainty, and the GICRaw
        holds (thm:MSSBalExists; with positive income in the zero-income event,
        thm:pseudoTargetPositiveMinimum; where the borrowing limit can be
        reached, prop:NoWorstTargets).
    notes : tuple
        Further statements: about the solution above the asset grid, and about
        what the class computes where the paper states nothing.
    indshock : dict or None
        What IndShockConsumerType's own condition check found for the agent:
        "conditions" (each condition's name and whether it holds), "factors"
        (its factors and limiting values, as in its bilt), "degenerate", and
        "report", the text of its report. Filled in by
        :meth:`BufferStockConsumerType.check_conditions`; None from
        :func:`calc_buffer_stock_conditions`, which needs no agent.
    """

    conditions: dict
    WorstInc: float
    WorstPrb: float
    MPCmin: float
    MPCmax: float
    hNrm: float
    BoroCnstNat: float
    BoroCnstArt: object
    scenario: str
    existence: str
    existence_basis: str
    target_guaranteed: bool
    pseudo_target_guaranteed: bool
    notes: tuple
    indshock: object = None

    def to_dict(self):
        """Return the results as nested dictionaries of plain values."""
        return asdict(self)


# name: factor name, factor's title, condition's title, inequality, meaning if
# it holds, meaning if it fails
_CONDITIONS = {
    "AIC": (
        "APFac",
        "Absolute Patience Factor",
        "Absolute Impatience Condition",
        "Þ < 1",
        "Under the RIC, expected consumption growth as m goes to infinity tends to Þ, below one.",
        "Under the RIC, expected consumption growth as m goes to infinity tends to Þ, not below one. No result requires the AIC.",
    ),
    "RIC": (
        "RPFac",
        "Return Patience Factor",
        "Return Impatience Condition",
        "Þ/R < 1",
        "The limiting MPC as m goes to infinity is 1 - Þ/R, which is positive.",
        "The limiting MPC as m goes to infinity is zero, and human wealth is infinite given the FVAC.",
    ),
    "WRIC": (
        "WRPFac",
        "Weak Return Patience Factor",
        "Weak Return Impatience Condition",
        "WorstPrb^(1/ρ) Þ/R < 1",
        "With the FVAC, a non-degenerate limiting solution exists.",
        "Consumption goes to zero at every m as the horizon extends: the limiting solution is degenerate.",
    ),
    "GICRaw": (
        "GPFacRaw",
        "Growth Patience Factor",
        "Growth Impatience Condition",
        "Þ/G < 1",
        "With the WRIC and the FVAC, a unique pseudo-target exists.",
        "No pseudo-target is guaranteed.",
    ),
    "GICMod": (
        "GPFacMod",
        "Modified Growth Patience Factor",
        "Strong Growth Impatience Condition",
        "Þ E[1/ψ]/G < 1",
        "With the WRIC and the FVAC, a unique buffer stock target exists.",
        "No target is guaranteed: there may be none, or two.",
    ),
    "GICSdl": (
        "GPFacSdl",
        "Szeidl Growth Patience Factor",
        "Szeidl's Growth Impatience Condition",
        "log(Þ/G) < E[log ψ]",
        "Invariant distributions of m, c and a exist across a population (Szeidl).",
        "Szeidl's sufficient condition for invariant distributions does not hold.",
    ),
    "GICHrm": (
        "GPFacHrm",
        "Harmenberg Growth Patience Factor",
        "Harmenberg's Growth Impatience Condition",
        "log(Þ/G) < E[ψ log ψ]",
        "An invariant permanent-income-weighted distribution exists (Harmenberg).",
        "Harmenberg's sufficient condition does not hold.",
    ),
    "FHWC": (
        "FHWFac",
        "Finite Human Wealth Factor",
        "Finite Human Wealth Condition",
        "G/R < 1",
        "Human wealth is finite, and the perfect foresight solution bounds consumption from above.",
        "Human wealth is infinite.",
    ),
    "PFFVAC": (
        "PFVAFac",
        "Perfect Foresight Value of Autarky Factor",
        "Perfect Foresight Finite Value of Autarky Condition",
        "β G^(1-ρ) < 1",
        "The value of autarky without risk is finite.",
        "The value of autarky without risk is not finite.",
    ),
    "FVAC": (
        "VAFac",
        "Value of Autarky Factor",
        "Finite Value of Autarky Condition",
        "β G^(1-ρ) E[ψ^(1-ρ)] < 1",
        "With the WRIC, a non-degenerate limiting solution exists.",
        "The paper proves nothing about the limiting solution.",
    ),
}

# Where the paper's theorems are not proved, a condition they need is reported
# as their hypothesis, not as what they conclude:
# name -> (the meaning when the condition holds, the meaning when it fails), with
# None for the paper's own
_NOT_FOR_THIS_PROCESS = "which is not proved for this income process."
_MEANINGS_UNPROVED = {
    "WRIC": (
        "With the FVAC, a hypothesis of the paper's existence theorem, "
        + _NOT_FOR_THIS_PROCESS,
        None,
    ),
    "FVAC": (
        "With the WRIC, a hypothesis of the paper's existence theorem, "
        + _NOT_FOR_THIS_PROCESS,
        None,
    ),
    "GICRaw": (
        "With the WRIC and the FVAC, a hypothesis of the paper's theorem on the "
        "pseudo-target, " + _NOT_FOR_THIS_PROCESS,
        None,
    ),
    "GICMod": (
        "With the WRIC and the FVAC, a hypothesis of the paper's theorem on the "
        "buffer stock target, " + _NOT_FOR_THIS_PROCESS,
        None,
    ),
}

_NOT_WHERE_IT_BINDS = (
    "which is not proved where an artificial borrowing constraint binds."
)
_WRIC_WHERE_IT_BINDS = (
    "Not needed where an artificial borrowing constraint binds: the MPC at the bottom is "
    "then one."
)
_MEANINGS_ARTIFICIAL = {
    "WRIC": (_WRIC_WHERE_IT_BINDS, _WRIC_WHERE_IT_BINDS),
    "FVAC": (
        "The value of autarky is finite. It is a hypothesis of the paper's existence "
        "theorem, " + _NOT_WHERE_IT_BINDS,
        "The value of autarky is not finite.",
    ),
    "GICRaw": (
        "A hypothesis of the paper's theorem on the pseudo-target, "
        + _NOT_WHERE_IT_BINDS,
        None,
    ),
    "GICMod": (
        "A hypothesis of the paper's theorem on the buffer stock target, "
        + _NOT_WHERE_IT_BINDS,
        None,
    ),
}
# With positive income in the zero-income event and a point mass at the
# permanent shock's lowest value, the FVAC and finite minimum human wealth
# imply the WRIC
_MEANINGS_POSITIVE_MINIMUM = {
    "WRIC": (
        (
            "With the FVAC, a non-degenerate limiting solution exists. With IncUnemp above "
            "zero, the FVAC and finite minimum human wealth imply it "
            "(remark:WRICWorstImplied)."
        ),
        (
            "Consumption goes to zero at every m as the horizon extends: the limiting "
            "solution is degenerate. With IncUnemp above zero this happens only when the "
            "FVAC fails (remark:WRICWorstImplied)."
        ),
    ),
}
# Where the borrowing limit can be reached: no point mass at the permanent
# shock's lowest value (item:NoPointMass), or a constraint at zero that binds
# (item:Restrained, item:Artificial)
_WRIC_LIMIT_REACHABLE = (
    "Not needed: the borrowing limit can be reached, and the MPC at the bottom is one "
    "(subsec:PositiveMinimumNoWorstEvent)."
)
_MEANINGS_LIMIT_REACHABLE = {
    "WRIC": (_WRIC_LIMIT_REACHABLE, _WRIC_LIMIT_REACHABLE),
    "FVAC": ("A non-degenerate limiting solution exists (thm:existenceNoWorst).", None),
    "GICRaw": (
        "With the FVAC, a unique pseudo-target exists (prop:NoWorstTargets).",
        None,
    ),
    "GICMod": (
        "With the FVAC, a unique buffer stock target exists (prop:NoWorstTargets).",
        None,
    ),
}
_MEANINGS_ARTIFICIAL_PROVED = dict(_MEANINGS_LIMIT_REACHABLE)
_MEANINGS_ARTIFICIAL_PROVED["WRIC"] = (_WRIC_WHERE_IT_BINDS, _WRIC_WHERE_IT_BINDS)
# Where minimum human wealth is not finite (prop:InfiniteMinHumanWealth)
_NEEDS_FINITE_MIN_HUMAN_WEALTH = (
    "which also needs minimum human wealth to be finite (eq:FiniteMinHumanWealth)."
)
_MEANINGS_INFINITE_MIN_HUMAN_WEALTH = {
    "WRIC": (
        "A hypothesis of the paper's existence theorem, "
        + _NEEDS_FINITE_MIN_HUMAN_WEALTH,
        (
            "With minimum human wealth not finite the paper's conclusion from its failure "
            "does not apply; prop:InfiniteMinHumanWealth says where consumption goes."
        ),
    ),
    "FVAC": (
        (
            "With minimum human wealth not finite, the problem has no non-degenerate "
            "limiting solution (prop:InfiniteMinHumanWealth)."
        ),
        (
            "With minimum human wealth not finite, the paper says where consumption goes "
            "only in some cases (prop:InfiniteMinHumanWealth)."
        ),
    ),
    "GICRaw": (
        "A hypothesis of the paper's theorem on the pseudo-target, "
        + _NEEDS_FINITE_MIN_HUMAN_WEALTH,
        None,
    ),
    "GICMod": (
        "A hypothesis of the paper's theorem on the buffer stock target, "
        + _NEEDS_FINITE_MIN_HUMAN_WEALTH,
        None,
    ),
}
# Under perfect foresight the paper says when the liquidity constraint matters
_MEANINGS_ARTIFICIAL_PERFECT_FORESIGHT = dict(_MEANINGS_ARTIFICIAL)
_MEANINGS_ARTIFICIAL_PERFECT_FORESIGHT["GICRaw"] = (
    "Under perfect foresight the liquidity constraint is relevant (eq:LiqConstrBinds).",
    (
        "Under perfect foresight the liquidity constraint is not relevant "
        "(eq:LiqConstrBinds)."
    ),
)
_MEANINGS_ARTIFICIAL_PERFECT_FORESIGHT["PFFVAC"] = (
    (
        "The value of autarky without risk is finite: where the RIC fails, the "
        "limiting solution is then non-degenerate."
    ),
    (
        "The value of autarky without risk is not finite: where the RIC fails, the "
        "limiting solution is then degenerate."
    ),
)


class _Model(NamedTuple):
    """What a verdict needs to know of the model besides its conditions."""

    UnempPrb: float
    IncUnemp: float
    BoroCnstArt: object
    PerfectForesight: bool  # no zero-income event, and both shocks always one
    PermShkMinPrb: float  # the probability of the permanent shock's lowest value
    BoroCnstNat: float  # the natural borrowing constraint
    WorstGroFac: float  # PermGroFac times the permanent shock's lowest value


class _Verdict(NamedTuple):
    """What the paper establishes for one set of parameters under one scenario."""

    existence: str
    existence_basis: str
    target_guaranteed: bool
    pseudo_target_guaranteed: bool
    MPCmax: float
    meanings: dict  # the conditions' meanings where they are not the paper's


NATURAL = "natural"
ARTIFICIAL = "artificial"


def calc_natural_borrowing_constraint(Rfree, PermGroFac, WorstInc, PermShkMin):
    """
    The natural borrowing constraint on end-of-period assets in the infinite
    horizon: repayment must be certain on the worst path, with the permanent
    shock at its infimum and transitory income at its worst, WorstInc, every
    period. It is zero when WorstInc is zero, as in the paper, and minus
    infinity when the worst path's human wealth is infinite. It is
    calc_boro_const_nat_inf_horizon, with this module's order of arguments;
    where WorstInc is zero it returns before dividing by Rfree, as the checks
    that refuse a nonpositive Rfree come after it.
    """
    if WorstInc == 0.0:
        return 0.0
    return calc_boro_const_nat_inf_horizon(WorstInc, PermShkMin, PermGroFac / Rfree)


def constraint_scenario(BoroCnstArt, BoroCnstNat):
    """
    Which borrowing constraint is in force: "natural" when there is no
    artificial constraint, or it is at or below the natural one and so cannot
    bind; "artificial" when it is above the natural one, so that it binds.
    """
    if BoroCnstArt is None or BoroCnstArt <= BoroCnstNat:
        return NATURAL
    return ARTIFICIAL


def _verdict_infinite_min_human_wealth(factors, holds, model):
    """
    prop:InfiniteMinHumanWealth, for positive income in the zero-income event
    with PermGroFac times the permanent shock's lowest value not below Rfree.
    Under the FVAC the problem has no non-degenerate limiting solution.
    Consumption goes to infinity at every m if Þ is below PermGroFac times that
    lowest value (part i); with a point mass there, it goes to zero if
    WorstPrb^(1/ρ) Þ is above that product or Þ is above PermGroFac (part ii).
    Without the point mass the paper states only the first statement and part
    (i). Elsewhere, with the FVAC failing, it does not say where consumption
    goes.

    Returns
    -------
    existence, basis : str
    """
    APFac = factors["AIC"]
    WorstAPFac = factors["WRIC"] * APFac / factors["RIC"]  # WorstPrb^(1/ρ) Þ
    lead = (
        "Because PermGroFac times the permanent shock's lowest value is not below "
        "Rfree, minimum human wealth is not finite (eq:FiniteMinHumanWealth)"
    )
    where = "(prop:InfiniteMinHumanWealth)"
    if APFac < model.WorstGroFac:
        direction = (
            "consumption grows without bound at every m as the horizon extends, because "
            "Þ is below PermGroFac times that lowest value"
        )
    elif model.PermShkMinPrb > 0.0 and WorstAPFac > model.WorstGroFac:
        direction = (
            "consumption goes to zero at every m as the horizon extends, because "
            "WorstPrb^(1/ρ) Þ is above PermGroFac times that lowest value"
        )
    elif model.PermShkMinPrb > 0.0 and factors["GICRaw"] > 1.0:
        direction = (
            "consumption goes to zero at every m as the horizon extends, because Þ is "
            "above PermGroFac"
        )
    else:
        direction = None
    if direction is not None:
        return (
            "fails",
            f"{lead}, and {direction}: the limiting solution is degenerate {where}.",
        )
    if holds["FVAC"]:
        return "fails", (
            f"{lead}, and under the FVAC the problem has no non-degenerate limiting "
            f"solution {where}."
        )
    return "not established", (
        f"{lead}. The FVAC fails, and the paper does not say whether consumption at a "
        f"given m goes to zero, goes to infinity or fails to converge {where}."
    )


def _verdict_natural(factors, holds, model):
    """
    What the paper's theorems establish under the natural constraint, and
    nothing beyond them.

    With zero income in the zero-income event, the paper's text: a limiting
    solution exists under the WRIC and the FVAC (thm:convgtobellman), and
    nothing is proved when the FVAC fails; a target is guaranteed by the GICMod
    as well (thm:target), a pseudo-target by the GICRaw (thm:MSSBalExists).

    With positive income there, its appendix on a positive minimum of income.
    When the permanent shock takes its lowest value with positive probability
    (ass:shocksPositiveMinimum): the same conclusions, with the WRIC using the
    probability of the worst event (eq:WRICWorst) and minimum human wealth
    finite (eq:FiniteMinHumanWealth), from thm:existencePositiveMinimum,
    thm:targetPositiveMinimum and thm:pseudoTargetPositiveMinimum; the FVAC and
    finite minimum human wealth imply that WRIC (remark:WRICWorstImplied). When
    it does not (item:NoPointMass), the borrowing limit can be reached and the
    MPC at the bottom is one: a limiting solution exists under the FVAC and
    finite minimum human wealth (thm:existenceNoWorst), with the target and the
    pseudo-target as before (prop:NoWorstTargets). When minimum human wealth is
    not finite, the problem has no non-degenerate limiting solution under the
    FVAC, and the patience factors say in some cases where consumption goes
    (prop:InfiniteMinHumanWealth).

    When the WRIC fails the limiting solution is degenerate.

    Parameters
    ----------
    factors : dict
        Each condition's factor.
    holds : dict
        Whether each condition holds.
    model : _Model
        The zero-income event, the artificial constraint, and what the verdict
        needs of the laws.

    Returns
    -------
    verdict : _Verdict
    """
    WRIC, FVAC = holds["WRIC"], holds["FVAC"]
    meanings = {}
    if model.UnempPrb == 0.0:
        # Not admitted by the class, which requires an artificial constraint
        # that binds when there is no zero-income event
        existence = "not established"
        basis = (
            "The paper's theorems for the model with uncertainty assume a zero-income "
            "event of positive probability (ass:shocks). Without one, and with no "
            "artificial borrowing constraint that binds, they establish nothing."
        )
        meanings = _MEANINGS_UNPROVED
    elif model.IncUnemp == 0.0:
        # The paper's own model
        if not WRIC:
            existence = "fails"
            basis = (
                "Because the WRIC fails, consumption goes to zero at every m as the "
                "horizon extends: the limiting solution is degenerate."
            )
        elif not FVAC:
            existence = "not established"
            basis = (
                "Because the FVAC fails, the paper does not establish a limiting solution, "
                "though the WRIC holds; its existence theorem is sufficiency only."
            )
        else:
            existence = "established"
            basis = (
                "Because the WRIC and the FVAC hold, a non-degenerate limiting solution "
                "exists (thm:convgtobellman)."
            )
    elif not np.isfinite(model.BoroCnstNat):
        # Not admitted by the class under the natural constraint
        existence, basis = _verdict_infinite_min_human_wealth(factors, holds, model)
        meanings = _MEANINGS_INFINITE_MIN_HUMAN_WEALTH
    elif model.PermShkMinPrb == 0.0:
        # The borrowing limit can be reached (item:NoPointMass)
        meanings = _MEANINGS_LIMIT_REACHABLE
        reachable = (
            "With no point mass at the permanent shock's lowest value, the borrowing "
            "limit can be reached and the MPC at the bottom is one (item:NoPointMass)."
        )
        if FVAC:
            existence = "established"
            basis = (
                f"{reachable} Because the FVAC holds and minimum human wealth is finite "
                "(eq:FiniteMinHumanWealth), a non-degenerate limiting solution exists "
                "(thm:existenceNoWorst)."
            )
        else:
            existence = "not established"
            basis = (
                f"{reachable} Because the FVAC fails, the paper does not establish a "
                "limiting solution; its existence theorem for this case is sufficiency "
                "only (thm:existenceNoWorst)."
            )
    elif not WRIC:
        existence = "fails"
        basis = (
            "Because the WRIC fails with the probability of the worst event "
            "(eq:WRICWorst) while minimum human wealth is finite "
            "(eq:FiniteMinHumanWealth), the upper bound on consumption goes to zero at "
            "every m as the horizon extends (lemma:MPCPositiveMinimum): the limiting "
            "solution is degenerate (subsec:PositiveMinimumFailures). With IncUnemp above "
            "zero this happens only when the FVAC fails (remark:WRICWorstImplied)."
        )
        meanings = _MEANINGS_POSITIVE_MINIMUM
    elif not FVAC:
        existence = "not established"
        basis = (
            "Because the FVAC fails, the paper does not establish a limiting solution, "
            "though the WRIC holds with the probability of the worst event "
            "(eq:WRICWorst); its existence theorem for positive income in the "
            "zero-income event is sufficiency only (thm:existencePositiveMinimum)."
        )
        meanings = _MEANINGS_POSITIVE_MINIMUM
    else:
        existence = "established"
        basis = (
            "Because the FVAC holds and minimum human wealth is finite "
            "(eq:FiniteMinHumanWealth), which imply the WRIC with the probability of the "
            "worst event (eq:WRICWorst, remark:WRICWorstImplied), a non-degenerate "
            "limiting solution exists (thm:existencePositiveMinimum)."
        )
        meanings = _MEANINGS_POSITIVE_MINIMUM
    established = existence == "established"
    return _Verdict(
        existence=existence,
        existence_basis=basis,
        target_guaranteed=established and holds["GICMod"],
        pseudo_target_guaranteed=established and holds["GICRaw"],
        MPCmax=1.0 - factors["WRIC"] if WRIC else 0.0,
        meanings=meanings,
    )


def _verdict_artificial(factors, holds, model):
    """
    What the paper establishes where an artificial constraint binds, and nothing
    beyond it. Its results are for the constraint that assets not be negative.

    Under perfect foresight: a non-degenerate limiting solution exists if the
    RIC holds (prop:PFCExist), and, if it fails, if and only if the PFFVAC
    holds, which then implies the GICRaw because CRRA is above one, as the model
    requires (with the RIC and the GICRaw holding, the PFFVAC follows for the same
    reason). Under the GICRaw the consumer runs
    market resources down to the constraint and consumes permanent income from
    then on, and the value of that path is finite only if the value of autarky
    is; so with the RIC and the PFFVAC failing the limiting solution is
    degenerate even where the GICRaw holds and the consumption function
    converges, as
    :func:`HARK.ConsumptionSaving.ConsIndShockModel.calc_perf_foresight_conditions`
    reports for PerfForesightConsumerType.

    Under uncertainty, its appendix on a positive minimum of income treats two
    such problems: the restrained consumer with no zero-income event, which
    with the constraint at zero is the text's liquidity constrained consumer
    (item:Restrained), and a consumer who may not borrow while income in the
    zero-income event is positive and the permanent shock takes its lowest
    value with positive probability (item:Artificial). In both a limiting
    solution exists under the FVAC (thm:existenceNoWorst), with a target under
    the GICMod and a pseudo-target under the GICRaw (prop:NoWorstTargets).

    The restrained consumer's borrowing limit below zero changes with the
    horizon, so a constant constraint below zero is not that problem. For it,
    and for any constraint below zero when the zero-income event can happen,
    the paper establishes nothing. The MPC at the bottom is one.

    Parameters and returns are those of :func:`_verdict_natural`.
    """
    at_zero = model.BoroCnstArt == 0.0
    meanings = _MEANINGS_ARTIFICIAL
    targets = False  # whether the theorems on the targets apply
    if model.PerfectForesight and at_zero:
        meanings = _MEANINGS_ARTIFICIAL_PERFECT_FORESIGHT
        problem = "the perfect foresight problem with a liquidity constraint"
        if holds["RIC"]:
            existence = "established"
            basis = (
                f"Because the RIC holds, a non-degenerate limiting solution of {problem} "
                "exists (prop:PFCExist)."
            )
        elif holds["PFFVAC"] and holds["GICRaw"]:
            # With the RIC failing and CRRA above one, as the model requires, the
            # PFFVAC implies the GICRaw; both are tested, as
            # calc_perf_foresight_conditions tests them
            existence = "established"
            basis = (
                f"Because the PFFVAC holds, a non-degenerate limiting solution of {problem} "
                "exists, though the RIC fails: the GICRaw then holds, the consumer runs "
                "market resources down to the constraint and consumes permanent income from "
                "then on, and the value of that path is finite."
            )
        elif holds["GICRaw"]:
            existence = "fails"
            basis = (
                f"Because the RIC and the PFFVAC both fail, the limiting solution of {problem} "
                "is degenerate, though the GICRaw holds: the consumer runs market resources "
                "down to the constraint and consumes permanent income from then on, so the "
                "consumption function converges, but the value of that path is not finite."
            )
        else:
            existence = "fails"
            basis = (
                f"Because the RIC and the GICRaw both fail, the limiting solution of "
                f"{problem} is degenerate (prop:PFCExist)."
            )
    elif at_zero and (model.UnempPrb == 0.0 or model.PermShkMinPrb > 0.0):
        # With a zero-income event, a constraint at zero binds only when income
        # in the event is positive
        meanings = _MEANINGS_ARTIFICIAL_PROVED
        targets = True
        if model.UnempPrb == 0.0:
            problem = (
                "the liquidity constrained problem, with no zero-income event and no "
                "borrowing (item:Restrained with zero minimum income"
            )
        else:
            problem = (
                "the problem of a consumer who may not borrow, with positive income in the "
                "zero-income event (item:Artificial"
            )
        if holds["FVAC"]:
            existence = "established"
            basis = (
                f"Because the FVAC holds, a non-degenerate limiting solution exists for "
                f"{problem}; thm:existenceNoWorst)."
            )
        else:
            existence = "not established"
            basis = (
                f"Because the FVAC fails, the paper does not establish a limiting solution "
                f"for {problem}): its existence theorem is sufficiency only "
                "(thm:existenceNoWorst)."
            )
    else:
        existence = "not established"
        if at_zero:
            basis = (
                "With positive income in the zero-income event, the paper's result for a "
                "consumer who may not borrow assumes that the permanent shock takes its "
                "lowest value with positive probability (item:Artificial, "
                "ass:shocksPositiveMinimum). For a law without that point mass it "
                "establishes neither a limiting solution nor a target or pseudo-target."
            )
        elif model.UnempPrb == 0.0 and not model.PerfectForesight:
            basis = (
                "The paper's restrained consumer may borrow up to the minimum human wealth "
                "that an income in a zero-income event would support, a limit that changes "
                "with the horizon (item:Restrained). A constant artificial borrowing "
                "constraint below zero is not that problem, and for it the paper "
                "establishes neither a limiting solution nor a target or pseudo-target."
            )
        else:
            basis = (
                "The paper treats no artificial borrowing limit other than zero here. For "
                "an artificial borrowing constraint elsewhere it establishes neither a "
                "limiting solution nor a target or pseudo-target."
            )
        if not holds["FVAC"]:
            basis += " The FVAC fails: the value of autarky is not finite."
    established = targets and existence == "established"
    return _Verdict(
        existence=existence,
        existence_basis=basis,
        target_guaranteed=established and holds["GICMod"],
        pseudo_target_guaranteed=established and holds["GICRaw"],
        MPCmax=1.0,
        meanings=meanings,
    )


_VERDICTS = {NATURAL: _verdict_natural, ARTIFICIAL: _verdict_artificial}


def calc_buffer_stock_conditions(
    Rfree,
    DiscFac,
    CRRA,
    PermGroFac,
    UnempPrb,
    IncUnemp,
    PermShkLaw,
    TranShkLaw,
    BoroCnstArt=None,
):
    r"""
    Calculate the paper's conditions from the true laws of the shocks, and what
    its theorems conclude from them. It needs no agent and changes nothing;
    :meth:`BufferStockConsumerType.get_buffer_stock_conditions` calls it with an
    agent's parameters. It does not check that the parameters are admissible:
    see :meth:`BufferStockConsumerType.check_restrictions`.

    Parameters
    ----------
    Rfree : float
        Interest factor R.
    DiscFac : float
        Discount factor :math:`\beta`.
    CRRA : float
        Relative risk aversion :math:`\rho`.
    PermGroFac : float
        Growth factor of permanent income G.
    UnempPrb : float
        Probability of the zero-income event.
    IncUnemp : float
        Income in that event, as a ratio to permanent income.
    PermShkLaw : distribution
        The law of the permanent shock.
    TranShkLaw : distribution
        The law of the transitory draw when the zero-income event does not happen.
    BoroCnstArt : float or None, optional
        The artificial borrowing constraint, if any. Default None.

    Returns
    -------
    results : BufferStockConditions
    """
    R, beta, rho, G = float(Rfree), float(DiscFac), float(CRRA), float(PermGroFac)
    PermShkMin, _ = _law_bounds(PermShkLaw)

    # The worst income event: in the paper, the zero-income event, whatever the
    # permanent shock; when the worst transitory income is positive, that income
    # together with the permanent shock at its infimum.
    WorstInc, WorstPrb = _worst_income(float(UnempPrb), IncUnemp, TranShkLaw)
    PermShkMinPrb = _law_mass_at_infimum(PermShkLaw)
    if WorstInc > 0.0:
        WorstPrb *= PermShkMinPrb
    PerfectForesight = (
        float(UnempPrb) == 0.0
        and _is_point_at_one(PermShkLaw)
        and _is_point_at_one(TranShkLaw)
    )

    Ex_PermShkInv = _law_expect(PermShkLaw, lambda x: 1.0 / x)
    Ex_PermShkUtil = _law_expect(PermShkLaw, lambda x: x ** (1.0 - rho))
    Ex_LogPermShk = _law_expect(PermShkLaw, np.log)
    Ex_PermShkLogPermShk = _law_expect(PermShkLaw, lambda x: x * np.log(x))

    APFac = (R * beta) ** (1.0 / rho)
    RPFac = APFac / R
    GPFacRaw = APFac / G
    factors = {
        "AIC": APFac,
        "RIC": RPFac,
        "WRIC": WorstPrb ** (1.0 / rho) * RPFac,
        "GICRaw": GPFacRaw,
        "GICMod": GPFacRaw * Ex_PermShkInv,
        "GICSdl": GPFacRaw / np.exp(Ex_LogPermShk),
        "GICHrm": GPFacRaw / np.exp(Ex_PermShkLogPermShk),
        "FHWC": G / R,
        "PFFVAC": beta * G ** (1.0 - rho),
        "FVAC": beta * G ** (1.0 - rho) * Ex_PermShkUtil,
    }
    holds = {name: bool(factor < 1.0) for name, factor in factors.items()}

    RIC, FHWC = holds["RIC"], holds["FHWC"]
    FHWFac = factors["FHWC"]
    hNrm = FHWFac / (1.0 - FHWFac) if FHWC else np.inf

    BoroCnstNat = calc_natural_borrowing_constraint(R, G, WorstInc, PermShkMin)
    scenario = constraint_scenario(BoroCnstArt, BoroCnstNat)
    model = _Model(
        float(UnempPrb),
        float(IncUnemp),
        BoroCnstArt,
        PerfectForesight,
        PermShkMinPrb,
        float(BoroCnstNat),
        G * float(PermShkMin),
    )
    verdict = _VERDICTS[scenario](factors, holds, model)
    unbounded = [
        name
        for name, law in (
            ("permanent shock", PermShkLaw),
            ("transitory draw", TranShkLaw),
        )
        if not np.isfinite(_law_bounds(law)[1])
    ]
    if unbounded:
        # Every result of the paper assumes bounded shocks: none applies as
        # written to a law with no upper bound
        verdict = verdict._replace(
            existence="not established",
            existence_basis=(
                "The law of the "
                + " and the law of the ".join(unbounded)
                + " "
                + ("have" if len(unbounded) > 1 else "has")
                + " no upper bound, and every result of the paper assumes "
                "bounded shocks (ass:shocks; with positive income in the "
                "zero-income event, ass:shocksPositiveMinimum), so no theorem "
                "of the paper applies as written. For bounded shocks the paper "
                "would conclude: " + verdict.existence_basis
            ),
            target_guaranteed=False,
            pseudo_target_guaranteed=False,
        )
    existence = verdict.existence

    conditions = {}
    for name, factor in factors.items():
        factor_name, _, _, _, if_holds, if_fails = _CONDITIONS[name]
        other_if_holds, other_if_fails = verdict.meanings.get(name, (None, None))
        if holds[name]:
            meaning = other_if_holds or if_holds
        else:
            meaning = other_if_fails or if_fails
        conditions[name] = BufferStockCondition(
            name=name,
            factor_name=factor_name,
            factor=float(factor),
            holds=holds[name],
            meaning=meaning,
        )

    notes = []
    if existence != "fails" and not (RIC and FHWC):
        failing = " and ".join(k for k in ("RIC", "FHWC") if not holds[k])
        notes.append(
            f"With the {failing} failing, the perfect foresight limit of consumption is not "
            "finite. Above the asset grid the consumption function is extended along the "
            "line through its top gridpoint with slope equal to the limiting MPC, a lower "
            "bound on the true function; raise aXtraMax to see more of it."
        )
    if scenario == ARTIFICIAL:
        notes.append(
            "The artificial borrowing constraint binds. Below a kink in the consumption "
            "function the consumer ends the period with assets of exactly BoroCnstArt, and "
            "the MPC there is one; the Euler equation holds with inequality there."
        )
    elif float(UnempPrb) > 0.0 and IncUnemp > 0.0:
        if PermShkMinPrb > 0.0:
            notes.append(
                "With IncUnemp > 0 the consumer may borrow, up to minimum human wealth, "
                "-BoroCnstNat (lemma:NaturalBorrowingLimit). The worst event is the "
                "zero-income event together with the permanent shock at its lowest value, "
                "of probability WorstPrb (eq:pWorst). The target and the pseudo-target "
                "can be negative, and the target lies below the pseudo-target where the "
                "consumer borrows at them (lemma:orderingPositiveMinimum)."
            )
        else:
            notes.append(
                "With IncUnemp > 0 and no point mass at the permanent shock's lowest value, "
                "the worst event has probability zero (WorstPrb). The consumer may borrow up "
                "to minimum human wealth, -BoroCnstNat, and can reach that limit: the MPC at "
                "the bottom is one (subsec:PositiveMinimumNoWorstEvent). The consumer "
                "chooses the limit itself at low enough resources if E[(ψ - ψ_min)^(-ρ)] is "
                "finite, and otherwise approaches it with a slope that tends to one; the "
                "solver's discretized law, whose lowest point lies above the infimum, has a "
                "segment at the limit, which narrows as the number of points grows. The "
                "target and the pseudo-target can be negative (prop:NoWorstTargets)."
            )

    return BufferStockConditions(
        conditions=conditions,
        WorstInc=float(WorstInc),
        WorstPrb=float(WorstPrb),
        MPCmin=max(0.0, 1.0 - RPFac) if RIC else 0.0,
        MPCmax=verdict.MPCmax,
        hNrm=float(hNrm),
        BoroCnstNat=float(BoroCnstNat),
        BoroCnstArt=BoroCnstArt,
        scenario=scenario,
        existence=existence,
        existence_basis=verdict.existence_basis,
        target_guaranteed=verdict.target_guaranteed,
        pseudo_target_guaranteed=verdict.pseudo_target_guaranteed,
        notes=tuple(notes),
    )


###############################################################################
# The agent type
###############################################################################

BufferStockConsumerType_constructors_default = dict(
    IndShockConsumerType_constructors_default
)
BufferStockConsumerType_constructors_default.update(
    {
        "PermShkLaw": get_PermShkLaw,
        "TranShkLaw": get_TranShkLaw,
        "PermShkLawInf": get_PermShkLawInf,
        "WorstInc": get_WorstInc,
        "IncShkDstn": make_buffer_stock_IncShkDstn,
        "aXtraGrid": make_buffer_stock_aXtraGrid,
    }
)

# The paper's calibration (its table of parameters)
BufferStockConsumerType_IncShkDstn_default = {
    "UnempPrb": 0.005,  # Probability of the zero-income event
    "IncUnemp": 0.0,  # Income in that event, zero in the paper
    "PermShkStd": 0.1,  # Standard deviation of log permanent shocks, after truncation
    # The bounds of the logs, in their standard deviations, and the treatment of
    # the tails: None for HARK's defaults, the paper's laws truncated at -3 and 3
    # over the atoms, the jumpless law cut off at -3 under the continuous expectation
    "PermShk_inf": None,  # Lower bound of log permanent shocks
    "PermShk_sup": None,  # Upper bound of log permanent shocks
    "PermShkCount": 7,  # Points in the discretization of the permanent shock
    "PermShk_tails": None,
    # With IncUnemp above zero, the probability of the permanent shock's lowest
    # value, its law's infimum; None for the mass the truncation removes there
    "PermShkMinPrb": None,
    "TranShkStd": 0.1,  # Standard deviation of log transitory draws, after truncation
    "TranShk_inf": None,  # Lower bound of log transitory draws
    "TranShk_sup": None,  # Upper bound of log transitory draws
    "TranShkCount": 7,  # Points in the discretization of the transitory draw
    "TranShk_tails": None,
}

# The grid of end-of-period assets, from the model's parameters
BufferStockConsumerType_aXtraGrid_default = {
    "aXtraCount": 360,  # Number of points
    "aXtraMax": None,  # The top point above the borrowing limit; None for the parameters' own
}

BufferStockConsumerType_solving_default = {
    "cycles": 0,  # Infinite horizon
    "T_cycle": 1,  # One period, repeated
    "pseudo_terminal": False,
    "constructors": BufferStockConsumerType_constructors_default,
    "CRRA": 2.0,  # Relative risk aversion, above one
    "Rfree": [1.04],  # Interest factor
    "DiscFac": 0.96,  # Discount factor
    "LivPrb": [1.0],  # No mortality in the paper's problem
    "PermGroFac": [1.03],  # Growth factor of permanent income
    "BoroCnstArt": None,  # No artificial constraint: the natural one is in force
    "vFuncBool": False,
    "CubicBool": False,
    "IncShkExpectation": "atoms",  # Expectation over the shocks' atoms or "continuous" laws
    "PermShkQuadCount": 4,  # Gauss-Legendre nodes a piece of the continuous permanent shock
    "TranShkQuadCount": 4,  # Gauss-Legendre nodes a piece of the continuous transitory shock
}

BufferStockConsumerType_defaults = {}
BufferStockConsumerType_defaults.update(BufferStockConsumerType_IncShkDstn_default)
BufferStockConsumerType_defaults.update(IndShockConsumerType_kNrmInitDstn_default)
BufferStockConsumerType_defaults.update(IndShockConsumerType_pLvlInitDstn_default)
BufferStockConsumerType_defaults.update(BufferStockConsumerType_aXtraGrid_default)
BufferStockConsumerType_defaults.update(BufferStockConsumerType_solving_default)
BufferStockConsumerType_defaults.update(IndShockConsumerType_simulation_default)
init_buffer_stock = BufferStockConsumerType_defaults


class BufferStockConsumerType(IndShockConsumerType):
    r"""
    The consumer of "Theoretical Foundations of Buffer Stock Saving", as the
    paper states it.

    .. math::
        \begin{align*}
        v(m_t) &= \max_{c_t} u(c_t) + \beta \mathbb{E}_t[(G\psi_{t+1})^{1-\rho} v(m_{t+1})], \\
        a_t &= m_t - c_t, \\
        m_{t+1} &= a_t R/(G\psi_{t+1}) + \xi_{t+1}, \\
        u(c) &= \frac{c^{1-\rho}}{1-\rho}, \quad \rho > 1,
        \end{align*}

    with :math:`\xi = \mu` (``IncUnemp``, zero in the paper) in the zero-income
    event, of probability :math:`\wp` (``UnempPrb``), and
    :math:`\xi = \theta (1 - \wp\mu)/(1 - \wp)` otherwise. The permanent shock
    :math:`\psi` and the draw :math:`\theta` have mean one and bounded supports
    inside the positive reals.

    The class refuses parameters outside the paper's model, computes the
    paper's conditions from the true laws, warns when a condition of the paper's
    existence theorem fails, and records the target and pseudo-target where the
    paper's theorems guarantee them. With ``IncUnemp`` above zero the theorems
    are those of the paper's appendix on a positive minimum of income, which
    assume that the permanent shock takes its lowest value with positive
    probability; the consumer may then borrow, up to minimum human wealth, and
    the target and pseudo-target can be negative. Every stable point found is
    listed in ``bilt`` as ``mNrmTrg_roots`` and ``mNrmStE_roots``.

    Solving Parameters
    ------------------
    cycles : int
        0 (the default) for the infinite horizon; a positive number of
        repetitions of the period gives a finite horizon.
    CRRA : float, :math:`\rho`
        Relative risk aversion, above one.
    Rfree : list[float], :math:`R`
        The interest factor, positive, as a list of length one.
    DiscFac : float, :math:`\beta`
        The discount factor, positive.
    PermGroFac : list[float], :math:`G`
        The growth factor of permanent income, positive, as a list of length one.
    UnempPrb : float, :math:`\wp`
        The probability of the zero-income event: strictly between zero and one,
        or zero with an artificial borrowing constraint that binds.
    IncUnemp : float, :math:`\mu`
        Income in that event, zero in the paper's text; it must be at least
        zero and below the worst employed income. With a positive value and no
        artificial constraint that binds, PermGroFac times the permanent
        shock's lowest value must be below Rfree.
    PermShkLaw, TranShkLaw : distribution
        The laws of the permanent shock and of the transitory draw, as HARK's
        income constructor records them; the class builds no law of its own. By
        default, over the atoms, the paper's laws: mean-one lognormals truncated
        at three standard deviations of their logs, whose logs have standard
        deviation PermShkStd after the truncation, and their transitory
        counterparts; with IncUnemp above zero the permanent shock's law is that
        lognormal with a point mass at its infimum
        (:class:`HARK.distributions.PointMassAtInfimum`), unless PermShkMinPrb
        is zero. Under the continuous expectation, by default, the jumpless
        truncated lognormals, cut off three standard deviations below and not
        above, for which the paper's results are reported as not established.
    PermShk_tails, TranShk_tails : str or None
        How HARK's income constructor treats each law's tails at its bounds.
        None, the default, is "truncated", the paper's, over the atoms and
        "jumpless" under the continuous expectation; or another treatment the
        constructor offers.
    PermShk_inf, PermShk_sup, TranShk_inf, TranShk_sup : float or None
        The bounds of the logs, in their standard deviations: None, the default,
        for the default of the treatment of the tails (three standard
        deviations, and no upper bound for the jumpless law), an infinite bound
        for none.
    PermShkMinPrb : float or None
        With IncUnemp above zero, the probability of the permanent shock's
        lowest value in its default law: at least zero and below one. With a
        positive value the consumer stays away from the borrowing limit; zero
        gives the lognormal itself, with which the limit can be reached and the
        MPC at the bottom is one (item:NoPointMass). None (the default) for the
        probability that a lognormal which is not truncated puts below the
        truncated law's lower bound (norm.cdf(-3) at the default bound), and no
        point mass for the jumpless law.
    PermShkCount, TranShkCount : int
        The number of points in each law's equiprobable discretization. A point
        mass of a law is a point of its own, so the lowest values and their
        probabilities are the same at every number of points.
    BoroCnstArt : float or None
        An artificial borrowing constraint on end-of-period assets, at most
        zero. None (the default), or one at or below the natural constraint,
        cannot bind. One above the natural constraint binds; that needs the
        worst income to be positive: UnempPrb of zero, or IncUnemp above zero.
    aXtraCount : int
        The number of points in the grid of end-of-period assets. Their spacing
        and the top come from the parameters above, as
        :func:`make_buffer_stock_aXtraGrid` says, and follow them: solve makes
        the grid again, unless aXtraGrid was set by hand.
    aXtraMax : float or None
        The grid's top point, measured from the borrowing limit. None (the
        default) for the one the parameters give; it must be given where they
        give none, with the FHWC and the GICRaw both failing.
    on_no_solution : str
        "warn" (the default) or "raise": what solve does when the WRIC fails,
        so the limiting solution is degenerate. When the FVAC fails, solve
        warns. quiet=True silences warnings.

    Attributes
    ----------
    conditions : dict
        Whether each condition holds.
    bilt : dict
        The factors, the limiting MPCs, the probability of the worst event,
        the report in "conditions_report", the full record in
        "BufferStockConditions", and the stable points.
    """

    default_ = dict(IndShockConsumerType.default_)
    default_["params"] = BufferStockConsumerType_defaults
    default_["solver"] = solve_one_period_ConsBufferStock
    expectation_solvers = {
        "atoms": solve_one_period_ConsBufferStock,
        "continuous": solve_one_period_ConsBufferStock_continuous,
    }
    time_inv_ = IndShockConsumerType.time_inv_ + [
        "WorstInc",
        "PermShkLawInf",
        "cFuncSlopeAboveGrid",
    ]
    cFuncSlopeAboveGrid = None
    solving_defaults = BufferStockConsumerType_solving_default
    simulation_defaults = IndShockConsumerType_simulation_default
    on_no_solution = "warn"

    def get_buffer_stock_conditions(self):
        """
        Return the paper's conditions for this agent's parameters, from
        :func:`calc_buffer_stock_conditions`. Calling it changes nothing on the agent.
        """
        return calc_buffer_stock_conditions(
            self.Rfree[0],
            self.DiscFac,
            self.CRRA,
            self.PermGroFac[0],
            self.UnempPrb,
            self.IncUnemp,
            self.PermShkLaw,
            self.TranShkLaw,
            self.BoroCnstArt,
        )

    def constraint_scenario(self):
        """
        Which borrowing constraint is in force for this agent: see
        :func:`constraint_scenario`.
        """
        PermShkMin, _ = _law_bounds(self.PermShkLaw)
        WorstInc, _ = _worst_income(
            float(self.UnempPrb), float(self.IncUnemp), self.TranShkLaw
        )
        BoroCnstNat = calc_natural_borrowing_constraint(
            self.Rfree[0], self.PermGroFac[0], WorstInc, PermShkMin
        )
        return constraint_scenario(self.BoroCnstArt, BoroCnstNat)

    def check_restrictions(self):
        """
        Refuse parameters outside the paper's model, naming every violation. The
        restrictions that hold whatever the borrowing constraint are checked here;
        those that depend on it, in the method for the scenario in force.
        """
        problems = []

        def scalar(name):
            value = getattr(self, name)
            if isinstance(value, (list, tuple, np.ndarray)):
                if len(value) != 1:
                    problems.append(
                        f"{name} must have one value: the paper's parameters are constant."
                    )
                    return None
                value = value[0]
            return float(value)

        if self.T_cycle != 1:
            problems.append(
                "T_cycle must be 1: the paper's problem repeats one period (eq:veqnNrmRecBellman)."
            )
        CRRA = scalar("CRRA")
        if CRRA is not None and not CRRA > 1.0:
            problems.append(f"CRRA must exceed one (subsec:Setup), not {CRRA}.")
        DiscFac = scalar("DiscFac")
        if DiscFac is not None and not DiscFac > 0.0:
            problems.append(f"DiscFac must be positive (subsec:Setup), not {DiscFac}.")
        Rfree = scalar("Rfree")
        if Rfree is not None and not Rfree > 0.0:
            problems.append(f"Rfree must be positive, not {Rfree}.")
        PermGroFac = scalar("PermGroFac")
        if PermGroFac is not None and not PermGroFac > 0.0:
            problems.append(f"PermGroFac must be positive, not {PermGroFac}.")
        LivPrb = scalar("LivPrb")
        if LivPrb is not None and LivPrb != 1.0:
            problems.append(
                f"LivPrb must be 1: the paper's problem has no mortality, not {LivPrb}."
            )
        if self.on_no_solution not in ("warn", "raise"):
            problems.append(
                f'on_no_solution must be "warn" or "raise", not {self.on_no_solution!r}.'
            )

        # The laws: mean one, on an interval inside the positive reals that
        # contains one, bounded below (ass:shocks). A law with no upper bound is
        # admitted; the record then reports the paper's results, which assume
        # one, as not established
        for name in ("PermShkLaw", "TranShkLaw"):
            law = getattr(self, name)
            inf, sup = _law_bounds(law)
            mean = _law_expect(law, lambda x: x)
            if not inf > 0.0:
                problems.append(
                    f"{name}'s infimum must be positive (ass:shocks), not {inf}."
                )
            if not inf <= 1.0 <= sup:
                problems.append(
                    f"{name}'s support must contain one (ass:shocks), not [{inf}, {sup}]."
                )
            if not abs(mean - 1.0) < 1e-8:
                problems.append(f"{name}'s mean must be one (ass:shocks), not {mean}.")

        if float(self.IncUnemp) < 0.0:
            problems.append(
                f"IncUnemp must not be negative, not {float(self.IncUnemp)}."
            )
        PermShkMinPrb = getattr(self, "PermShkMinPrb", None)
        if PermShkMinPrb is not None and not 0.0 <= PermShkMinPrb < 1.0:
            problems.append(
                f"PermShkMinPrb, the probability of the permanent shock's lowest value, "
                f"must be at least zero and below one, or None, not {PermShkMinPrb}."
            )

        restrictions = {
            NATURAL: self._restrictions_natural,
            ARTIFICIAL: self._restrictions_artificial,
        }
        restrictions[self.constraint_scenario()](problems)

        if problems:
            raise ValueError(
                "These parameters are outside the model of 'Theoretical Foundations of "
                "Buffer Stock Saving':\n- " + "\n- ".join(problems)
            )
        if self.aXtraGrid is None:
            if not self.aXtraCount >= 1:
                raise ValueError(
                    f"aXtraCount must be at least one, not {self.aXtraCount}."
                )
            if self.aXtraMax is not None:
                raise ValueError(
                    f"aXtraMax must be positive and finite, not {self.aXtraMax}."
                )
            raise ValueError(
                "aXtraMax must be given: these parameters give no top for the asset "
                f"grid. Human wealth is infinite, with Rfree ({self.Rfree[0]}) at or "
                f"below PermGroFac ({self.PermGroFac[0]}), and the GICRaw fails too, "
                "with (Rfree DiscFac)^(1/CRRA) at or above PermGroFac."
            )

    def _restrict_income_in_the_event(self, problems):
        """
        Income in the zero-income event is strictly below the worst employed
        income, TranShkMin (1 - UnempPrb IncUnemp) / (1 - UnempPrb), so that the
        event is the worst outcome.
        """
        UnempPrb, IncUnemp = float(self.UnempPrb), float(self.IncUnemp)
        TranShkMin, _ = _law_bounds(self.TranShkLaw)
        bound = TranShkMin / (1.0 - UnempPrb * (1.0 - TranShkMin))
        if not IncUnemp < bound:
            problems.append(
                f"IncUnemp ({IncUnemp}) must be below the worst employed income, so the "
                f"zero-income event is the worst outcome: with these laws, below {bound:.6f}."
            )

    def _restrictions_natural(self, problems):
        """
        The restrictions under the natural constraint, the paper's problem: the
        zero-income event has a probability strictly between zero and one
        (eq:TranShkDef); income in it is strictly below the worst employed
        income; and, if that income is positive, the natural constraint has a
        finite value, which needs PermGroFac times the permanent shock's lowest
        value to be below Rfree (eq:FiniteMinHumanWealth). Without it, the
        problem has no non-degenerate limiting solution under the FVAC
        (prop:InfiniteMinHumanWealth). The permanent shock may or may not take
        its lowest value with positive probability (ass:shocksPositiveMinimum,
        item:NoPointMass).
        """
        UnempPrb, IncUnemp = float(self.UnempPrb), float(self.IncUnemp)
        if not 0.0 < UnempPrb < 1.0:
            problem = (
                f"UnempPrb, the probability of the zero-income event, must be strictly "
                f"between zero and one (eq:TranShkDef), not {UnempPrb}."
            )
            if UnempPrb == 0.0:
                problem += (
                    " Zero is admissible only with an artificial borrowing constraint "
                    "that binds (BoroCnstArt)."
                )
            problems.append(problem)
            return
        self._restrict_income_in_the_event(problems)
        if not IncUnemp > 0.0:
            return
        PermShkMin, _ = _law_bounds(self.PermShkLaw)
        if not self.PermGroFac[0] * PermShkMin < self.Rfree[0]:
            problems.append(
                f"With IncUnemp above zero, PermGroFac times the lowest value of the "
                f"permanent shock ({self.PermGroFac[0] * PermShkMin:.6f}) must be below "
                f"Rfree ({self.Rfree[0]}): otherwise minimum human wealth, and so the "
                f"natural borrowing constraint, has no finite value "
                f"(eq:FiniteMinHumanWealth), and under the FVAC there is no "
                f"non-degenerate limiting solution (prop:InfiniteMinHumanWealth). An "
                f"artificial constraint at or below zero is then needed (BoroCnstArt)."
            )

    def _restrictions_artificial(self, problems):
        """
        The restrictions where an artificial constraint binds: the constraint is
        at most zero, the paper's liquidity constraint being that assets not be
        negative (sec:LiqConstrAsLimit); the zero-income event has a probability
        of at least zero and below one, zero being the paper's "liquidity
        constrained problem"; and, if the event can happen, income in it is
        strictly below the worst employed income. That the worst income is
        positive follows from the constraint's binding.
        """
        UnempPrb = float(self.UnempPrb)
        if float(self.BoroCnstArt) > 0.0:
            problems.append(
                f"BoroCnstArt ({self.BoroCnstArt}) must not be above zero: the paper's "
                f"liquidity constraint is that assets not be negative (sec:LiqConstrAsLimit)."
            )
        if not 0.0 <= UnempPrb < 1.0:
            problems.append(
                f"UnempPrb, the probability of the zero-income event, must be at least zero "
                f"and below one, not {UnempPrb}."
            )
            return
        if UnempPrb > 0.0:
            self._restrict_income_in_the_event(problems)

    def check_conditions(self, verbose=None):
        """
        In the infinite horizon, with one period in the cycle: compute the
        paper's conditions from the true laws and record them in conditions,
        bilt and degenerate; run IndShockConsumerType's own condition check on
        this agent and keep what it found in the record's indshock; and return
        the record, a :class:`BufferStockConditions`, which is also
        bilt["BufferStockConditions"]. The report, bilt["conditions_report"],
        ends with IndShockConsumerType's. verbose of 2 or more logs it.

        The conditions concern the limit of the solution as the horizon
        extends, so in a finite horizon nothing is tested or reported: the
        agent has no conditions and no report, and None is returned.
        get_buffer_stock_conditions still gives them on request.
        """
        verbose = self.verbose if verbose is None else verbose
        self.cFuncSlopeAboveGrid = None
        if self.cycles != 0 or self.T_cycle != 1:
            self.conditions = {}
            self.degenerate = False
            self.bilt["conditions_report"] = ""
            self.bilt.pop("BufferStockConditions", None)
            return None
        indshock = self._indshock_conditions()
        results = replace(self.get_buffer_stock_conditions(), indshock=indshock)
        self.conditions = {
            name: condition.holds for name, condition in results.conditions.items()
        }
        for condition in results.conditions.values():
            self.bilt[condition.factor_name] = condition.factor
        self.bilt["WorstPrb"] = results.WorstPrb
        self.bilt["MPCmin"] = results.MPCmin
        self.bilt["MPCmax"] = results.MPCmax
        self.bilt["BufferStockConditions"] = results
        self.degenerate = results.existence == "fails"
        self.PFLimitFinite = results.conditions["RIC"].holds and (
            results.conditions["FHWC"].holds
        )
        # Without a finite perfect foresight limit, extend the consumption
        # function above the grid along the limiting MPC
        if not self.PFLimitFinite:
            self.cFuncSlopeAboveGrid = results.MPCmin

        lines = []
        for name, condition in results.conditions.items():
            _, factor_title, condition_title, inequality, _, _ = _CONDITIONS[name]
            verb = "satisfies" if condition.holds else "violates"
            lines.append(
                f"{condition.factor_name}={condition.factor:.5f} : The {factor_title} "
                f"{verb} the {condition_title} ({name}) {inequality}. {condition.meaning}"
            )
        lines.append("")
        lines.append(results.existence_basis)
        for note in results.notes:
            lines.append(note)
        lines.append(
            "The labels are the paper's: paper_url(label) gives each one's place in "
            f"its web edition, {PAPER_URL}"
        )
        lines.append("")
        lines.append(
            "IndShockConsumerType's own condition report for this agent, from its "
            "discretized income process:"
        )
        lines.append(indshock["report"].strip("\n"))
        self.bilt["conditions_report"] = "\n".join(lines) + "\n"
        if verbose >= 2 and not self.quiet:
            level = _log.level
            set_verbosity_level((4 - verbose) * 10)
            _log.info(self.bilt["conditions_report"])
            set_verbosity_level(level)
        return results

    # IndShockConsumerType's factors and limiting values that its condition
    # check computes, kept in the record's indshock
    _INDSHOCK_FACTORS = (
        "APFac",
        "RPFac",
        "WRPFac",
        "GPFacRaw",
        "GPFacMod",
        "GPFacLiv",
        "GPFacLivMod",
        "GPFacSdl",
        "GPFacHrm",
        "FHWFac",
        "PFVAFac",
        "VAFac",
        "MPCmin",
        "MPCmax",
        "hNrm",
        "WorstPrb",
        "WorstPrbAtoms",
    )

    def _indshock_conditions(self):
        """
        Run IndShockConsumerType's own condition check on this agent, silently,
        and return what it found: its conditions, factors, degeneracy and report.
        What the check writes on the agent (conditions, degenerate and bilt) is
        restored afterwards, and HARK's logger is left at its level.
        """
        saved_bilt = dict(self.bilt)
        saved_conditions = dict(getattr(self, "conditions", {}))
        saved_degenerate = getattr(self, "degenerate", False)
        saved_quiet, level = self.quiet, _log.level
        self.quiet = True
        try:
            # verbose 1 puts the explanations in the report, and its messages
            # are logged below the logger's level, so nothing is shown
            IndShockConsumerType.check_conditions(self, verbose=1)
            found = {
                "conditions": {
                    name: bool(holds) for name, holds in self.conditions.items()
                },
                "factors": {
                    name: float(self.bilt[name])
                    for name in self._INDSHOCK_FACTORS
                    if name in self.bilt
                },
                "degenerate": bool(self.degenerate),
                "report": self.bilt.get("conditions_report", ""),
            }
        finally:
            self.quiet = saved_quiet
            set_verbosity_level(level)
            self.bilt = saved_bilt
            self.conditions = saved_conditions
            self.degenerate = saved_degenerate
        return found

    def _respond_to_conditions(self):
        """
        In the infinite horizon, raise or warn when the limiting solution is
        degenerate, and warn when the FVAC fails. Where nothing fails and the
        paper simply proves no theorem for the parameters, the report says so
        and there is no warning.
        """
        if self.cycles != 0:
            return
        results = self.bilt["BufferStockConditions"]
        if results.existence == "established":
            return
        message = results.existence_basis
        if results.existence == "fails":
            if self.on_no_solution == "raise":
                raise ValueError(message)
        elif results.conditions["FVAC"].holds:
            return
        if not self.quiet:
            warnings.warn(message)

    def update_income_process(self):
        """
        Rebuild the discretized income process, and what the solver reads from
        the laws: the permanent shock's infimum and the worst income.
        """
        super().update_income_process()
        self.construct("PermShkLaw", "TranShkLaw", "PermShkLawInf", "WorstInc")

    def construct(self, *args, force=False):
        """
        Build the constructed inputs as every agent type does, and remember the
        asset grid this makes and its values, so that pre_solve can tell it from
        one assigned or edited by hand.
        """
        super().construct(*args, force=force)
        if not args or "aXtraGrid" in args:
            grid = getattr(self, "aXtraGrid", None)
            self._made_aXtraGrid = grid, deepcopy(grid)

    def pre_solve(self):
        self.check_income_process_expectation()
        # The asset grid follows the parameters, unless it was set by hand
        made, values = getattr(self, "_made_aXtraGrid", (None, None))
        grid = getattr(self, "aXtraGrid", None)
        if grid is made and np.array_equal(grid, values):
            self.construct("aXtraGrid")
        self.check_restrictions()
        # A law or a parameter of the zero-income event may have been assigned
        self.construct("PermShkLawInf", "WorstInc", "solution_terminal")
        self.check_conditions(verbose=self.verbose)
        self._respond_to_conditions()

    def post_solve(self):
        if self.cycles == 0 and self.T_cycle == 1:
            if "BufferStockConditions" not in self.bilt:
                self.check_conditions(verbose=0)
            self._restart_at_the_limits()
            self.calc_stable_points()

    def _restart_at_the_limits(self):
        """
        In the infinite horizon, once the solve has converged, solve again from
        its solution with human wealth and the limiting MPCs set to their limits.

        The solve stops when the consumption function converges on the grid,
        before the recursions for human wealth and the limiting MPCs converge, and
        above the grid the consumption function is built from them. Their limits
        are their fixed points, so started there they stay, and the consumption
        function above the grid is then the limit's. Done only where the limits
        are finite, under the FHWC and the RIC.
        """
        results = self.bilt["BufferStockConditions"]
        if not self.PFLimitFinite or results.existence == "fails":
            return
        start = deepcopy(self.solution[0])
        start.hNrm = results.hNrm
        start.MPCmin = results.MPCmin
        start.MPCmax = results.MPCmax
        cycles = self.completed_cycles
        self.solve(presolve=False, postsolve=False, from_solution=start)
        self.completed_cycles += cycles

    def calc_stable_points(self, force=False):
        """
        Find the buffer stock target and the pseudo-target of the solved model by
        a bracketed search, recording them in bilt as mNrmTrg and mNrmStE. Each is
        recorded where a theorem of the paper guarantees a unique one; otherwise
        it is nan. Every root found is listed in bilt as mNrmTrg_roots or
        mNrmStE_roots, whether or not the paper guarantees one.
        """
        if self.cycles != 0 or not hasattr(self, "solution"):
            return
        results = self.bilt["BufferStockConditions"]
        cFunc = self.solution[0].cFunc
        mNrmMin = self.solution[0].mNrmMin
        RNrm = self.Rfree[0] / self.PermGroFac[0]
        Ex_PermShkInv = self.expect_PermShk(lambda x: 1.0 / x)

        # E[m'] - m is R'(m - c(m)) + 1 - m, with R' = (R/G) E[1/psi] for the
        # target and R/G for the pseudo-target (eq:mTargImplicit, eq:balgrostable)
        m_grid = mNrmMin + np.geomspace(1e-6, 1e4, 4001)
        for key, factor, guaranteed in (
            ("mNrmTrg", RNrm * Ex_PermShkInv, results.target_guaranteed),
            ("mNrmStE", RNrm, results.pseudo_target_guaranteed),
        ):

            def gap(m):
                return factor * (m - cFunc(m)) + 1.0 - m

            signs = np.sign(gap(m_grid))
            # A point of the search grid may itself be a root: with a binding
            # constraint and no risk, m = 1 is
            roots = [float(m) for m in m_grid[signs == 0]]
            for i in np.nonzero(signs[:-1] * signs[1:] < 0)[0]:
                roots.append(
                    brentq(
                        lambda m: float(gap(m)), m_grid[i], m_grid[i + 1], xtol=1e-12
                    )
                )
            roots.sort()
            self.bilt[key + "_roots"] = roots
            value = roots[0] if (guaranteed and len(roots) == 1) else np.nan
            self.bilt[key] = value
            setattr(self.solution[0], key, value)
