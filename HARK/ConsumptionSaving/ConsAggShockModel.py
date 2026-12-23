"""
Consumption-saving models with aggregate productivity shocks as well as idiosyn-
cratic income shocks.  Currently only contains one microeconomic model with a
basic solver.  Also includes a subclass of Market called CobbDouglas economy,
used for solving "macroeconomic" models with aggregate shocks.
"""

from copy import deepcopy
from warnings import warn

import numpy as np
import scipy.stats as stats

from HARK import AgentType, Market

from HARK.Calibration.Income.IncomeProcesses import (
    construct_lognormal_income_process_unemployment,
    construct_markov_lognormal_income_process_unemployment,
    get_PermShkDstn_from_IncShkDstn,
    get_TranShkDstn_from_IncShkDstn,
    combine_ind_and_agg_income_shocks,
    combine_markov_ind_and_agg_income_shocks,
    get_PermShkDstn_from_IncShkDstn_markov,
    get_TranShkDstn_from_IncShkDstn_markov,
)
from HARK.ConsumptionSaving.ConsIndShockModel import (
    ConsumerSolution,
    IndShockConsumerType,
    make_lognormal_kNrm_init_dstn,
    make_lognormal_pLvl_init_dstn,
)
from HARK.ConsumptionSaving.ConsAggIndMarkovModel import (
    AggIndMrkvConsumerType,
    extract_cond_mrkv_arrays,
)
from HARK.distributions import (
    MarkovProcess,
    LogNormalMeanOne,
    Uniform,
    expected,
    combine_indep_dstns,
)
from HARK.interpolation import (
    BilinearInterp,
    ConstantFunction,
    IdentityFunction,
    LinearInterp,
    LinearInterpOnInterp1D,
    LowerEnvelope2D,
    MargValueFuncCRRA,
    UpperEnvelope,
    VariableLowerBoundFunc2D,
)
from HARK.metric import MetricObject
from HARK.rewards import (
    CRRAutility,
    CRRAutility_inv,
    CRRAutility_invP,
    CRRAutilityP,
    CRRAutilityP_inv,
    CRRAutilityPP,
)
from HARK.utilities import (
    make_assets_grid,
    get_it_from,
    get_gini,
    get_lorenz_shares,
    NullFunc,
)

__all__ = [
    "AggShockConsumerType",
    "AggShockMarkovConsumerType",
    "CobbDouglasEconomy",
    "SmallOpenEconomy",
    "CobbDouglasMarkovEconomy",
    "SmallOpenMarkovEconomy",
    "AggregateSavingRule",
    "AggShocksDynamicRule",
    "KrusellSmithType",
    "KrusellSmithEconomy",
    "init_agg_shocks",
    "init_agg_mrkv_shocks",
    "init_cobb_douglas",
    "init_mrkv_cobb_douglas",
    "init_KS_agents",
    "init_KS_economy",
]

utility = CRRAutility
utilityP = CRRAutilityP
utilityPP = CRRAutilityPP
utilityP_inv = CRRAutilityP_inv
utility_invP = CRRAutility_invP
utility_inv = CRRAutility_inv


def make_aggshock_solution_terminal(CRRA):
    """
    Creates the terminal period solution for an aggregate shock consumer.
    Only fills in the consumption function and marginal value function.

    Parameters
    ----------
    CRRA : float
        Coefficient of relative risk aversion.

    Returns
    -------
    solution_terminal : ConsumerSolution
        Solution to the terminal period problem.
    """
    cFunc_terminal = IdentityFunction(i_dim=0, n_dims=2)
    vPfunc_terminal = MargValueFuncCRRA(cFunc_terminal, CRRA)
    mNrmMin_terminal = ConstantFunction(0)
    solution_terminal = ConsumerSolution(
        cFunc=cFunc_terminal, vPfunc=vPfunc_terminal, mNrmMin=mNrmMin_terminal
    )
    return solution_terminal


def make_aggmrkv_solution_terminal(CRRA, MrkvArray):
    """
    Creates the terminal period solution for an aggregate shock consumer with
    discrete Markov state. Only fills in the consumption function and marginal
    value function.

    Parameters
    ----------
    CRRA : float
        Coefficient of relative risk aversion.
    MrkvArray : np.array
        Transition probability array.

    Returns
    -------
    solution_terminal : ConsumerSolution
        Solution to the terminal period problem.
    """
    solution_terminal = make_aggshock_solution_terminal(CRRA)

    # Make replicated terminal period solution
    StateCount = MrkvArray.shape[0]
    solution_terminal.cFunc = StateCount * [solution_terminal.cFunc]
    solution_terminal.vPfunc = StateCount * [solution_terminal.vPfunc]
    solution_terminal.mNrmMin = StateCount * [solution_terminal.mNrmMin]

    return solution_terminal


def make_exponential_MgridBase(MaggCount, MaggPerturb, MaggExpFac):
    """
    Constructor function for MgridBase, the grid of aggregate market resources
    relative to the steady state. This grid is always centered around 1.0.

    Parameters
    ----------
    MaggCount : int
        Number of gridpoints for aggregate market resources. Should be odd.
    MaggPerturb : float
        Small perturbation around the steady state; the grid will always include
        1+perturb and 1-perturb.
    MaggExpFac : float
        Log growth factor for gridpoints beyond the two adjacent to the steady state.

    Returns
    -------
    MgridBase : np.array
        Grid of aggregate market resources relative to the steady state.
    """
    N = int((MaggCount - 1) / 2)
    gridpoints = [1.0 - MaggPerturb, 1.0, 1.0 + MaggPerturb]
    fac = np.exp(MaggExpFac)
    for n in range(N - 1):
        new_hi = gridpoints[-1] * fac
        new_lo = gridpoints[0] / fac
        gridpoints.append(new_hi)
        gridpoints.insert(0, new_lo)
    MgridBase = np.array(gridpoints)
    return MgridBase


def make_Mgrid(MgridBase, MSS):
    """
    Make the grid of aggregate market resources as the steady state level times the base grid.
    """
    return MSS * MgridBase


###############################################################################


def solveConsAggShock(
    solution_next,
    IncShkDstn,
    LivPrb,
    DiscFac,
    CRRA,
    PermGroFac,
    PermGroFacAgg,
    aXtraGrid,
    BoroCnstArt,
    Mgrid,
    AFunc,
    Rfunc,
    wFunc,
):
    """
    Solve one period of a consumption-saving problem with idiosyncratic and
    aggregate shocks (transitory and permanent).  This is a basic solver that
    can't handle cubic splines, nor can it calculate a value function. This
    version uses the `expected` function to reduce code clutter.

    Parameters
    ----------
    solution_next : ConsumerSolution
        The solution to the succeeding one period problem.
    IncShkDstn : distribution.Distribution
        A discrete
        approximation to the income process between the period being solved
        and the one immediately following (in solution_next). Order:
        idiosyncratic permanent shocks, idiosyncratic transitory
        shocks, aggregate permanent shocks, aggregate transitory shocks.
    LivPrb : float
        Survival probability; likelihood of being alive at the beginning of
        the succeeding period.
    DiscFac : float
        Intertemporal discount factor for future utility.
    CRRA : float
        Coefficient of relative risk aversion.
    PermGroFac : float
        Expected permanent income growth factor at the end of this period.
    PermGroFacAgg : float
        Expected aggregate productivity growth factor.
    aXtraGrid : np.array
        Array of "extra" end-of-period asset values-- assets above the
        absolute minimum acceptable level.
    BoroCnstArt : float
        Artificial borrowing constraint; minimum allowable end-of-period asset-to-
        permanent-income ratio.  Unlike other models, this *can't* be None.
    Mgrid : np.array
        A grid of aggregate market resourses to permanent income in the economy.
    AFunc : function
        Aggregate savings as a function of aggregate market resources.
    Rfunc : function
        The net interest factor on assets as a function of capital ratio k.
    wFunc : function
        The wage rate for labor as a function of capital-to-labor ratio k.

    Returns
    -------
    solution_now : ConsumerSolution
        The solution to the single period consumption-saving problem.  Includes
        a consumption function cFunc (linear interpolation over linear interpola-
        tions) and marginal value function vPfunc.
    """
    # Unpack the income shocks and get grid sizes
    PermShkValsNext = IncShkDstn.atoms[0]
    TranShkValsNext = IncShkDstn.atoms[1]
    PermShkAggValsNext = IncShkDstn.atoms[2]
    TranShkAggValsNext = IncShkDstn.atoms[3]
    aCount = aXtraGrid.size
    Mcount = Mgrid.size

    # Define a function that calculates M_{t+1} from M_t and the aggregate shocks;
    # the function also returns the wage rate and effective interest factor
    def calcAggObjects(M, Psi, Theta):
        A = AFunc(M)  # End-of-period aggregate assets (normalized)
        # Next period's aggregate capital/labor ratio
        kNext = A / (PermGroFacAgg * Psi)
        kNextEff = kNext / Theta  # Same thing, but account for *transitory* shock
        R = Rfunc(kNextEff)  # Interest factor on aggregate assets
        wEff = (
            wFunc(kNextEff) * Theta
        )  # Effective wage rate (accounts for labor supply)
        Reff = R / LivPrb  # Account for redistribution of decedents' wealth
        Mnext = kNext * R + wEff  # Next period's aggregate market resources
        return Mnext, Reff, wEff

    # Define a function that evaluates R*v'(m_{t+1},M_{t+1}) from a_t, M_t, and the income shocks
    def vPnextFunc(S, a, M):
        psi = S[0]
        theta = S[1]
        Psi = S[2]
        Theta = S[3]

        Mnext, Reff, wEff = calcAggObjects(M, Psi, Theta)
        PermShkTotal = (
            PermGroFac * PermGroFacAgg * psi * Psi
        )  # Total / combined permanent shock
        mNext = Reff * a / PermShkTotal + theta * wEff  # Idiosyncratic market resources
        vPnext = Reff * PermShkTotal ** (-CRRA) * solution_next.vPfunc(mNext, Mnext)
        return vPnext

    # Make an array of a_t values at which to calculate end-of-period marginal value of assets
    # Natural borrowing constraint at each M_t
    BoroCnstNat_vec = np.zeros(Mcount)
    aNrmNow = np.zeros((aCount, Mcount))
    for j in range(Mcount):
        Mnext, Reff, wEff = calcAggObjects(
            Mgrid[j], PermShkAggValsNext, TranShkAggValsNext
        )
        aNrmMin_cand = (
            PermGroFac * PermGroFacAgg * PermShkValsNext * PermShkAggValsNext / Reff
        ) * (solution_next.mNrmMin(Mnext) - wEff * TranShkValsNext)
        aNrmMin = np.max(aNrmMin_cand)  # Lowest valid a_t value for this M_t
        aNrmNow[:, j] = aNrmMin + aXtraGrid
        BoroCnstNat_vec[j] = aNrmMin

    # Compute end-of-period marginal value of assets
    MaggNow = np.tile(np.reshape(Mgrid, (1, Mcount)), (aCount, 1))  # Tiled Mgrid
    EndOfPrdvP = DiscFac * LivPrb * expected(vPnextFunc, IncShkDstn, (aNrmNow, MaggNow))

    # Calculate optimal consumption from each asset gridpoint and endogenous m_t gridpoint
    cNrmNow = EndOfPrdvP ** (-1.0 / CRRA)
    mNrmNow = aNrmNow + cNrmNow

    # Loop through the values in Mgrid and make a linear consumption function for each
    cFuncBaseByM_list = []
    for j in range(Mcount):
        c_temp = np.insert(cNrmNow[:, j], 0, 0.0)  # Add point at bottom
        m_temp = np.insert(mNrmNow[:, j] - BoroCnstNat_vec[j], 0, 0.0)
        cFuncBaseByM_list.append(LinearInterp(m_temp, c_temp))

    # Construct the overall unconstrained consumption function by combining the M-specific functions
    BoroCnstNat = LinearInterp(
        np.insert(Mgrid, 0, 0.0), np.insert(BoroCnstNat_vec, 0, 0.0)
    )
    cFuncBase = LinearInterpOnInterp1D(cFuncBaseByM_list, Mgrid)
    cFuncUnc = VariableLowerBoundFunc2D(cFuncBase, BoroCnstNat)

    # Make the constrained consumption function and combine it with the unconstrained component
    cFuncCnst = BilinearInterp(
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        np.array([BoroCnstArt, BoroCnstArt + 1.0]),
        np.array([0.0, 1.0]),
    )
    cFuncNow = LowerEnvelope2D(cFuncUnc, cFuncCnst)

    # Make the minimum m function as the greater of the natural and artificial constraints
    mNrmMinNow = UpperEnvelope(BoroCnstNat, ConstantFunction(BoroCnstArt))

    # Construct the marginal value function using the envelope condition
    vPfuncNow = MargValueFuncCRRA(cFuncNow, CRRA)

    # Pack up and return the solution
    solution_now = ConsumerSolution(
        cFunc=cFuncNow, vPfunc=vPfuncNow, mNrmMin=mNrmMinNow
    )
    return solution_now


###############################################################################


def solve_ConsAggMarkov(
    solution_next,
    IncShkDstn,
    LivPrb,
    DiscFac,
    CRRA,
    MrkvArray,
    PermGroFac,
    PermGroFacAgg,
    aXtraGrid,
    BoroCnstArt,
    Mgrid,
    AFunc,
    Rfunc,
    wFunc,
):
    """
    Solve one period of a consumption-saving problem with idiosyncratic and
    aggregate shocks (transitory and permanent).  Moreover, the macroeconomic
    state follows a Markov process that determines the income distribution and
    aggregate permanent growth factor. This is a basic solver that can't handle
    cubic splines, nor can it calculate a value function.

    Parameters
    ----------
    solution_next : ConsumerSolution
        The solution to the succeeding one period problem.
    IncShkDstn : [distribution.Distribution]
        A list of
        discrete approximations to the income process between the period being
        solved and the one immediately following (in solution_next). Order:
        idisyncratic permanent shocks, idiosyncratic transitory
        shocks, aggregate permanent shocks, aggregate transitory shocks.
    LivPrb : float
        Survival probability; likelihood of being alive at the beginning of
        the succeeding period.
    DiscFac : float
        Intertemporal discount factor for future utility.
    CRRA : float
        Coefficient of relative risk aversion.
    MrkvArray : np.array
        Markov transition matrix between discrete macroeconomic states.
        MrkvArray[i,j] is probability of being in state j next period conditional
        on being in state i this period.
    PermGroFac : float
        Expected permanent income growth factor at the end of this period,
        for the *individual*'s productivity.
    PermGroFacAgg : [float]
        Expected aggregate productivity growth in each Markov macro state.
    aXtraGrid : np.array
        Array of "extra" end-of-period asset values-- assets above the
        absolute minimum acceptable level.
    BoroCnstArt : float
        Artificial borrowing constraint; minimum allowable end-of-period asset-to-
        permanent-income ratio.  Unlike other models, this *can't* be None.
    Mgrid : np.array
        A grid of aggregate market resourses to permanent income in the economy.
    AFunc : [function]
        Aggregate savings as a function of aggregate market resources, for each
        Markov macro state.
    Rfunc : function
        The net interest factor on assets as a function of capital ratio k.
    wFunc : function
        The wage rate for labor as a function of capital-to-labor ratio k.

    Returns
    -------
    solution_now : ConsumerSolution
        The solution to the single period consumption-saving problem.  Includes
        a consumption function cFunc (linear interpolation over linear interpola-
        tions) and marginal value function vPfunc.
    """
    # Get sizes of grids
    aCount = aXtraGrid.size
    Mcount = Mgrid.size
    StateCount = MrkvArray.shape[0]

    # Loop through next period's states, assuming we reach each one at a time.
    # Construct EndOfPrdvP_cond functions for each state.
    EndOfPrdvPfunc_cond = []
    BoroCnstNat_cond = []
    for j in range(StateCount):
        # Unpack next period's solution
        vPfuncNext = solution_next.vPfunc[j]
        mNrmMinNext = solution_next.mNrmMin[j]

        # Unpack the income shocks
        ShkPrbsNext = IncShkDstn[j].pmv
        PermShkValsNext = IncShkDstn[j].atoms[0]
        TranShkValsNext = IncShkDstn[j].atoms[1]
        PermShkAggValsNext = IncShkDstn[j].atoms[2]
        TranShkAggValsNext = IncShkDstn[j].atoms[3]
        ShkCount = ShkPrbsNext.size
        aXtra_tiled = np.tile(
            np.reshape(aXtraGrid, (1, aCount, 1)), (Mcount, 1, ShkCount)
        )

        # Make tiled versions of the income shocks
        # Dimension order: Mnow, aNow, Shk
        ShkPrbsNext_tiled = np.tile(
            np.reshape(ShkPrbsNext, (1, 1, ShkCount)), (Mcount, aCount, 1)
        )
        PermShkValsNext_tiled = np.tile(
            np.reshape(PermShkValsNext, (1, 1, ShkCount)), (Mcount, aCount, 1)
        )
        TranShkValsNext_tiled = np.tile(
            np.reshape(TranShkValsNext, (1, 1, ShkCount)), (Mcount, aCount, 1)
        )
        PermShkAggValsNext_tiled = np.tile(
            np.reshape(PermShkAggValsNext, (1, 1, ShkCount)), (Mcount, aCount, 1)
        )
        TranShkAggValsNext_tiled = np.tile(
            np.reshape(TranShkAggValsNext, (1, 1, ShkCount)), (Mcount, aCount, 1)
        )

        # Make a tiled grid of end-of-period aggregate assets.  These lines use
        # next prd state j's aggregate saving rule to get a relevant set of Aagg,
        # which will be used to make an interpolated EndOfPrdvP_cond function.
        # After constructing these functions, we will use the aggregate saving
        # rule for *current* state i to get values of Aagg at which to evaluate
        # these conditional marginal value functions.  In the strange, maybe even
        # impossible case where the aggregate saving rules differ wildly across
        # macro states *and* there is "anti-persistence", so that the macro state
        # is very likely to change each period, then this procedure will lead to
        # an inaccurate solution because the grid of Aagg values on which the
        # conditional marginal value functions are constructed is not relevant
        # to the values at which it will actually be evaluated.
        AaggGrid = AFunc[j](Mgrid)
        AaggNow_tiled = np.tile(
            np.reshape(AaggGrid, (Mcount, 1, 1)), (1, aCount, ShkCount)
        )

        # Calculate returns to capital and labor in the next period
        kNext_array = AaggNow_tiled / (
            PermGroFacAgg[j] * PermShkAggValsNext_tiled
        )  # Next period's aggregate capital to labor ratio
        kNextEff_array = (
            kNext_array / TranShkAggValsNext_tiled
        )  # Same thing, but account for *transitory* shock
        R_array = Rfunc(kNextEff_array)  # Interest factor on aggregate assets
        Reff_array = (
            R_array / LivPrb
        )  # Effective interest factor on individual assets *for survivors*
        wEff_array = (
            wFunc(kNextEff_array) * TranShkAggValsNext_tiled
        )  # Effective wage rate (accounts for labor supply)
        PermShkTotal_array = (
            PermGroFac
            * PermGroFacAgg[j]
            * PermShkValsNext_tiled
            * PermShkAggValsNext_tiled
        )  # total / combined permanent shock
        Mnext_array = (
            kNext_array * R_array + wEff_array
        )  # next period's aggregate market resources

        # Find the natural borrowing constraint for each value of M in the Mgrid.
        # There is likely a faster way to do this, but someone needs to do the math:
        # is aNrmMin determined by getting the worst shock of all four types?
        aNrmMin_candidates = (
            PermGroFac
            * PermGroFacAgg[j]
            * PermShkValsNext_tiled[:, 0, :]
            * PermShkAggValsNext_tiled[:, 0, :]
            / Reff_array[:, 0, :]
            * (
                mNrmMinNext(Mnext_array[:, 0, :])
                - wEff_array[:, 0, :] * TranShkValsNext_tiled[:, 0, :]
            )
        )
        aNrmMin_vec = np.max(aNrmMin_candidates, axis=1)
        BoroCnstNat_vec = aNrmMin_vec
        aNrmMin_tiled = np.tile(
            np.reshape(aNrmMin_vec, (Mcount, 1, 1)), (1, aCount, ShkCount)
        )
        aNrmNow_tiled = aNrmMin_tiled + aXtra_tiled

        # Calculate market resources next period (and a constant array of capital-to-labor ratio)
        mNrmNext_array = (
            Reff_array * aNrmNow_tiled / PermShkTotal_array
            + TranShkValsNext_tiled * wEff_array
        )

        # Find marginal value next period at every income shock
        # realization and every aggregate market resource gridpoint
        vPnext_array = (
            Reff_array
            * PermShkTotal_array ** (-CRRA)
            * vPfuncNext(mNrmNext_array, Mnext_array)
        )

        # Calculate expectated marginal value at the end of the period at every asset gridpoint
        EndOfPrdvP = DiscFac * LivPrb * np.sum(vPnext_array * ShkPrbsNext_tiled, axis=2)

        # Make the conditional end-of-period marginal value function
        BoroCnstNat = LinearInterp(
            np.insert(AaggGrid, 0, 0.0), np.insert(BoroCnstNat_vec, 0, 0.0)
        )
        EndOfPrdvPnvrs = np.concatenate(
            (np.zeros((Mcount, 1)), EndOfPrdvP ** (-1.0 / CRRA)), axis=1
        )
        EndOfPrdvPnvrsFunc_base = BilinearInterp(
            np.transpose(EndOfPrdvPnvrs), np.insert(aXtraGrid, 0, 0.0), AaggGrid
        )
        EndOfPrdvPnvrsFunc = VariableLowerBoundFunc2D(
            EndOfPrdvPnvrsFunc_base, BoroCnstNat
        )
        EndOfPrdvPfunc_cond.append(MargValueFuncCRRA(EndOfPrdvPnvrsFunc, CRRA))
        BoroCnstNat_cond.append(BoroCnstNat)

    # Prepare some objects that are the same across all current states
    aXtra_tiled = np.tile(np.reshape(aXtraGrid, (1, aCount)), (Mcount, 1))
    cFuncCnst = BilinearInterp(
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        np.array([BoroCnstArt, BoroCnstArt + 1.0]),
        np.array([0.0, 1.0]),
    )

    # Now loop through *this* period's discrete states, calculating end-of-period
    # marginal value (weighting across state transitions), then construct consumption
    # and marginal value function for each state.
    cFuncNow = []
    vPfuncNow = []
    mNrmMinNow = []
    for i in range(StateCount):
        # Find natural borrowing constraint for this state by Aagg
        AaggNow = AFunc[i](Mgrid)
        aNrmMin_candidates = np.zeros((StateCount, Mcount)) + np.nan
        for j in range(StateCount):
            if MrkvArray[i, j] > 0.0:  # Irrelevant if transition is impossible
                aNrmMin_candidates[j, :] = BoroCnstNat_cond[j](AaggNow)
        aNrmMin_vec = np.nanmax(aNrmMin_candidates, axis=0)
        BoroCnstNat_vec = aNrmMin_vec

        # Make tiled grids of aNrm and Aagg
        aNrmMin_tiled = np.tile(np.reshape(aNrmMin_vec, (Mcount, 1)), (1, aCount))
        aNrmNow_tiled = aNrmMin_tiled + aXtra_tiled
        AaggNow_tiled = np.tile(np.reshape(AaggNow, (Mcount, 1)), (1, aCount))

        # Loop through feasible transitions and calculate end-of-period marginal value
        EndOfPrdvP = np.zeros((Mcount, aCount))
        for j in range(StateCount):
            if MrkvArray[i, j] > 0.0:
                temp = EndOfPrdvPfunc_cond[j](aNrmNow_tiled, AaggNow_tiled)
                EndOfPrdvP += MrkvArray[i, j] * temp

        # Calculate consumption and the endogenous mNrm gridpoints for this state
        cNrmNow = EndOfPrdvP ** (-1.0 / CRRA)
        mNrmNow = aNrmNow_tiled + cNrmNow

        # Loop through the values in Mgrid and make a piecewise linear consumption function for each
        cFuncBaseByM_list = []
        for n in range(Mcount):
            c_temp = np.insert(cNrmNow[n, :], 0, 0.0)  # Add point at bottom
            m_temp = np.insert(mNrmNow[n, :] - BoroCnstNat_vec[n], 0, 0.0)
            cFuncBaseByM_list.append(LinearInterp(m_temp, c_temp))
            # Add the M-specific consumption function to the list

        # Construct the unconstrained consumption function by combining the M-specific functions
        BoroCnstNat = LinearInterp(
            np.insert(Mgrid, 0, 0.0), np.insert(BoroCnstNat_vec, 0, 0.0)
        )
        cFuncBase = LinearInterpOnInterp1D(cFuncBaseByM_list, Mgrid)
        cFuncUnc = VariableLowerBoundFunc2D(cFuncBase, BoroCnstNat)

        # Combine the constrained consumption function with unconstrained component
        cFuncNow.append(LowerEnvelope2D(cFuncUnc, cFuncCnst))

        # Make the minimum m function as the greater of the natural and artificial constraints
        mNrmMinNow.append(UpperEnvelope(BoroCnstNat, ConstantFunction(BoroCnstArt)))

        # Construct the marginal value function using the envelope condition
        vPfuncNow.append(MargValueFuncCRRA(cFuncNow[-1], CRRA))

    # Pack up and return the solution
    solution_now = ConsumerSolution(
        cFunc=cFuncNow, vPfunc=vPfuncNow, mNrmMin=mNrmMinNow
    )
    return solution_now


###############################################################################


def solve_KrusellSmith(
    solution_next,
    DiscFac,
    CRRA,
    aGrid,
    Mgrid,
    mNextArray,
    MnextArray,
    ProbArray,
    RnextArray,
):
    """
    Solve the one period problem of an agent in Krusell & Smith's canonical 1998 model.
    Because this model is so specialized and only intended to be used with a very narrow
    case, many arrays can be precomputed, making the code here very short.  See the
    default constructor functions for details.

    Parameters
    ----------
    solution_next : ConsumerSolution
        Representation of the solution to next period's problem, including the
        discrete-state-conditional consumption function and marginal value function.
    DiscFac : float
        Intertemporal discount factor.
    CRRA : float
        Coefficient of relative risk aversion.
    aGrid : np.array
        Array of end-of-period asset values.
    Mgrid : np.array
        A grid of aggregate market resources in the economy.
    mNextArray : np.array
        Precomputed array of next period's market resources attained from every
        end-of-period state in the exogenous grid crossed with every shock that
        might attain.  Has shape [aCount, Mcount, 4, 4] ~ [a, M, s, s'].
    MnextArray : np.array
        Precomputed array of next period's aggregate market resources attained
        from every end-of-period state in the exogenous grid crossed with every
        shock that might attain.  Corresponds to mNextArray.
    ProbArray : np.array
        Tiled array of transition probabilities among discrete states.  Every
        slice [i,j,:,:] is identical and translated from MrkvIndArray.
    RnextArray : np.array
        Tiled array of net interest factors next period, attained from every
        end-of-period state crossed with every shock that might attain.

    Returns
    -------
    solution_now : ConsumerSolution
        Representation of this period's solution to the Krusell-Smith model.
    """
    # Loop over next period's state realizations, computing marginal value of market resources
    vPnext = np.zeros_like(mNextArray)
    for j in range(4):
        vPnext[:, :, :, j] = solution_next.vPfunc[j](
            mNextArray[:, :, :, j], MnextArray[:, :, :, j]
        )

    # Compute end-of-period marginal value of assets
    EndOfPrdvP = DiscFac * np.sum(RnextArray * vPnext * ProbArray, axis=3)

    # Invert the first order condition to find optimal consumption
    cNow = EndOfPrdvP ** (-1.0 / CRRA)

    # Find the endogenous gridpoints
    aCount = aGrid.size
    Mcount = Mgrid.size
    aNow = np.tile(np.reshape(aGrid, [aCount, 1, 1]), [1, Mcount, 4])
    mNow = aNow + cNow

    # Insert zeros at the bottom of both cNow and mNow arrays (consume nothing)
    cNow = np.concatenate([np.zeros([1, Mcount, 4]), cNow], axis=0)
    mNow = np.concatenate([np.zeros([1, Mcount, 4]), mNow], axis=0)

    # Construct the consumption and marginal value function for each discrete state
    cFunc_by_state = []
    vPfunc_by_state = []
    for j in range(4):
        cFunc_by_M = [LinearInterp(mNow[:, k, j], cNow[:, k, j]) for k in range(Mcount)]
        cFunc_j = LinearInterpOnInterp1D(cFunc_by_M, Mgrid)
        vPfunc_j = MargValueFuncCRRA(cFunc_j, CRRA)
        cFunc_by_state.append(cFunc_j)
        vPfunc_by_state.append(vPfunc_j)

    # Package and return the solution
    solution_now = ConsumerSolution(cFunc=cFunc_by_state, vPfunc=vPfunc_by_state)
    return solution_now


###############################################################################

# Make a dictionary of constructors for the aggregate income shocks model
aggshock_constructor_dict = {
    "IncShkDstnInd": construct_lognormal_income_process_unemployment,
    "IncShkDstn": combine_ind_and_agg_income_shocks,
    "PermShkDstn": get_PermShkDstn_from_IncShkDstn,
    "TranShkDstn": get_TranShkDstn_from_IncShkDstn,
    "aXtraGrid": make_assets_grid,
    "MgridBase": make_exponential_MgridBase,
    "Mgrid": make_Mgrid,
    "kNrmInitDstn": make_lognormal_kNrm_init_dstn,
    "pLvlInitDstn": make_lognormal_pLvl_init_dstn,
    "solution_terminal": make_aggshock_solution_terminal,
    "T_sim": get_it_from("act_T"),
}

# Make a dictionary with parameters for the default constructor for kNrmInitDstn
default_kNrmInitDstn_params = {
    "kLogInitMean": 0.0,  # Mean of log initial capital
    "kLogInitStd": 0.0,  # Stdev of log initial capital
    "kNrmInitCount": 15,  # Number of points in initial capital discretization
}

# Make a dictionary with parameters for the default constructor for pLvlInitDstn
default_pLvlInitDstn_params = {
    "pLogInitMean": 0.0,  # Mean of log permanent income
    "pLogInitStd": 0.0,  # Stdev of log permanent income
    "pLvlInitCount": 15,  # Number of points in initial capital discretization
}


# Default parameters to make IncShkDstn using construct_lognormal_income_process_unemployment
default_IncShkDstn_params = {
    "PermShkStd": [0.1],  # Standard deviation of log permanent income shocks
    "PermShkCount": 7,  # Number of points in discrete approximation to permanent income shocks
    "TranShkStd": [0.1],  # Standard deviation of log transitory income shocks
    "TranShkCount": 7,  # Number of points in discrete approximation to transitory income shocks
    "UnempPrb": 0.05,  # Probability of unemployment while working
    "IncUnemp": 0.3,  # Unemployment benefits replacement rate while working
    "T_retire": 0,  # Period of retirement (0 --> no retirement)
    "UnempPrbRet": 0.005,  # Probability of "unemployment" while retired
    "IncUnempRet": 0.0,  # "Unemployment" benefits when retired
}

# Default parameters to make aXtraGrid using make_assets_grid
default_aXtraGrid_params = {
    "aXtraMin": 0.001,  # Minimum end-of-period "assets above minimum" value
    "aXtraMax": 20,  # Maximum end-of-period "assets above minimum" value
    "aXtraNestFac": 2,  # Exponential nesting factor for aXtraGrid
    "aXtraCount": 36,  # Number of points in the grid of "assets above minimum"
    "aXtraExtra": None,  # Additional other values to add in grid (optional)
}

# Default parameters to make MgridBase using make_exponential_MgridBase
default_MgridBase_params = {
    "MaggCount": 17,
    "MaggPerturb": 0.01,
    "MaggExpFac": 0.15,
}

# Make a dictionary to specify an aggregate income shocks consumer type
init_agg_shocks = {
    # BASIC HARK PARAMETERS REQUIRED TO SOLVE THE MODEL
    "cycles": 1,  # Finite, non-cyclic model
    "T_cycle": 1,  # Number of periods in the cycle for this agent type
    "constructors": aggshock_constructor_dict,  # See dictionary above
    "pseudo_terminal": False,  # Terminal period is real
    # PRIMITIVE RAW PARAMETERS REQUIRED TO SOLVE THE MODEL
    "CRRA": 2.0,  # Coefficient of relative risk aversion
    "DiscFac": 0.96,  # Intertemporal discount factor
    "LivPrb": [0.98],  # Survival probability after each period
    "PermGroFac": [1.00],  # Permanent income growth factor
    "BoroCnstArt": 0.0,  # Artificial borrowing constraint
    # PARAMETERS REQUIRED TO SIMULATE THE MODEL
    "AgentCount": 10000,  # Number of agents of this type
    "T_age": None,  # Age after which simulated agents are automatically killed
    "PermGroFacAgg": 1.0,  # Aggregate permanent income growth factor
    # (The portion of PermGroFac attributable to aggregate productivity growth)
    "NewbornTransShk": False,  # Whether Newborns have transitory shock
    # ADDITIONAL OPTIONAL PARAMETERS
    "PerfMITShk": False,  # Do Perfect Foresight MIT Shock
    # (Forces Newborns to follow solution path of the agent they replaced if True)
    "neutral_measure": False,  # Whether to use permanent income neutral measure (see Harmenberg 2021)
}
init_agg_shocks.update(default_kNrmInitDstn_params)
init_agg_shocks.update(default_pLvlInitDstn_params)
init_agg_shocks.update(default_IncShkDstn_params)
init_agg_shocks.update(default_aXtraGrid_params)
init_agg_shocks.update(default_MgridBase_params)


class AggShockConsumerType(IndShockConsumerType):
    """
    A class to represent consumers who face idiosyncratic (transitory and per-
    manent) shocks to their income and live in an economy that has aggregate
    (transitory and permanent) shocks to labor productivity.  As the capital-
    to-labor ratio varies in the economy, so does the wage rate and interest
    rate.  "Aggregate shock consumers" have beliefs about how the capital ratio
    evolves over time and take aggregate shocks into account when making their
    decision about how much to consume.

    NB: Unlike most AgentType subclasses, AggShockConsumerType does not automatically
    call its construct method as part of instantiation. In most cases, an instance of
    this class cannot be meaningfully solved without being associated with a Market
    instance, probably of the subclass CobbDouglasEconomy or SmallOpenEconomy.

    To be able to fully build and solve an instance of this class, assign it as an
    instance of the agents attribute of an appropriate Market, then run that Market's
    give_agent_params method. This will distribute market-level parameters and
    instruct the agents to run their construct method. You should then be able to
    run the solve method on the Market or its agents.
    """

    default_ = {
        "params": init_agg_shocks,
        "solver": solveConsAggShock,
        "track_vars": ["aNrm", "cNrm", "mNrm", "pLvl"],
    }
    time_inv_ = IndShockConsumerType.time_inv_.copy()
    time_inv_ += ["Mgrid", "AFunc", "Rfunc", "wFunc", "PermGroFacAgg"]
    try:
        time_inv_.remove("vFuncBool")
        time_inv_.remove("CubicBool")
    except:  # pragma: nocover
        pass
    market_vars = [
        "act_T",
        "kSS",
        "MSS",
        "AFunc",
        "Rfunc",
        "wFunc",
        "PermGroFacAgg",
        "AggShkDstn",
    ]

    def __init__(self, **kwds):
        AgentType.__init__(self, construct=False, **kwds)

    def reset(self):
        """
        Initialize this type for a new simulated history of K/L ratio.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        # Start simulation near SS
        self.initialize_sim()
        self.state_now["aLvlNow"] = self.kSS * np.ones(self.AgentCount)
        self.state_now["aNrm"] = self.state_now["aLvlNow"] / self.state_now["pLvl"]

    def pre_solve(self):
        self.construct("solution_terminal")

    def sim_birth(self, which_agents):
        """
        Makes new consumers for the given indices.  Initialized variables include
        aNrm and pLvl, as well as time variables t_age and t_cycle.

        Parameters
        ----------
        which_agents : np.array(Bool)
            Boolean array of size self.AgentCount indicating which agents should be "born".

        Returns
        -------
        None
        """
        IndShockConsumerType.sim_birth(self, which_agents)
        if "aLvl" in self.state_now and self.state_now["aLvl"] is not None:
            self.state_now["aLvl"][which_agents] = (
                self.state_now["aNrm"][which_agents]
                * self.state_now["pLvl"][which_agents]
            )
        else:
            self.state_now["aLvl"] = self.state_now["aNrm"] * self.state_now["pLvl"]

    def sim_death(self):
        """
        Randomly determine which consumers die, and distribute their wealth among the survivors.
        This method only works if there is only one period in the cycle.

        Parameters
        ----------
        None

        Returns
        -------
        who_dies : np.array(bool)
            Boolean array of size AgentCount indicating which agents die.
        """
        # Just select a random set of agents to die
        how_many_die = int(round(self.AgentCount * (1.0 - self.LivPrb[0])))
        base_bool = np.zeros(self.AgentCount, dtype=bool)
        base_bool[0:how_many_die] = True
        who_dies = self.RNG.permutation(base_bool)
        if self.T_age is not None:
            who_dies[self.t_age >= self.T_age] = True

        # Divide up the wealth of those who die, giving it to those who survive
        who_lives = np.logical_not(who_dies)
        wealth_living = np.sum(self.state_now["aLvl"][who_lives])
        wealth_dead = np.sum(self.state_now["aLvl"][who_dies])
        Ractuarial = 1.0 + wealth_dead / wealth_living
        self.state_now["aNrm"][who_lives] = (
            self.state_now["aNrm"][who_lives] * Ractuarial
        )
        self.state_now["aLvl"][who_lives] = (
            self.state_now["aLvl"][who_lives] * Ractuarial
        )
        return who_dies

    def get_Rport(self):
        """
        Returns an array of size self.AgentCount with self.RfreeNow in every entry.
        This is the risk-free portfolio return in this model.

        Parameters
        ----------
        None

        Returns
        -------
        RfreeNow : np.array
             Array of size self.AgentCount with risk free interest rate for each agent.
        """
        RfreeNow = self.RfreeNow * np.ones(self.AgentCount)
        return RfreeNow

    def get_shocks(self):
        """
        Finds the effective permanent and transitory shocks this period by combining the aggregate
        and idiosyncratic shocks of each type.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        IndShockConsumerType.get_shocks(self)  # Update idiosyncratic shocks
        self.shocks["TranShk"] *= self.TranShkAggNow * self.wRteNow
        self.shocks["PermShk"] *= self.PermShkAggNow

    def get_controls(self):
        """
        Calculates consumption for each consumer of this type using the consumption functions.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        cNrmNow = np.zeros(self.AgentCount) + np.nan
        MPCnow = np.zeros(self.AgentCount) + np.nan
        MaggNow = self.get_MaggNow()
        for t in range(self.T_cycle):
            these = t == self.t_cycle
            cNrmNow[these] = self.solution[t].cFunc(
                self.state_now["mNrm"][these], MaggNow[these]
            )
            MPCnow[these] = self.solution[t].cFunc.derivativeX(
                self.state_now["mNrm"][these], MaggNow[these]
            )  # Marginal propensity to consume

        self.controls["cNrm"] = cNrmNow
        self.MPCnow = MPCnow

    def get_MaggNow(self):  # This function exists to be overwritten in StickyE model
        return self.MaggNow * np.ones(self.AgentCount)

    def market_action(self):
        """
        In the aggregate shocks model, the "market action" is to simulate one
        period of receiving income and choosing how much to consume.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.simulate(1)

    def calc_bounding_values(self):  # pragma: nocover
        """
        NOT YET IMPLEMENTED FOR THIS CLASS
        """
        raise NotImplementedError()

    def make_euler_error_func(self, mMax=100, approx_inc_dstn=True):  # pragma: nocover
        """
        NOT YET IMPLEMENTED FOR THIS CLASS
        """
        raise NotImplementedError()

    def check_conditions(self, verbose=None):  # pragma: nocover
        raise NotImplementedError()

    def calc_limiting_values(self):  # pragma: nocover
        raise NotImplementedError()


###############################################################################


default_IncShkDstnInd_aggmrkv_params = {
    "PermShkStd": np.array(
        [[0.1, 0.1]]
    ),  # Standard deviation of log permanent income shocks
    "PermShkCount": 7,  # Number of points in discrete approximation to permanent income shocks
    "TranShkStd": np.array(
        [[0.1, 0.1]]
    ),  # Standard deviation of log transitory income shocks
    "TranShkCount": 7,  # Number of points in discrete approximation to transitory income shocks
    "UnempPrb": np.array([0.05, 0.05]),  # Probability of unemployment while working
    "IncUnemp": np.array(
        [0.3, 0.3]
    ),  # Unemployment benefits replacement rate while working
    "T_retire": 0,  # Period of retirement (0 --> no retirement)
    "UnempPrbRet": None,  # Probability of "unemployment" while retired
    "IncUnempRet": None,  # "Unemployment" benefits when retired
}

# Make a dictionary to specify a Markov aggregate shocks consumer
init_agg_mrkv_shocks = init_agg_shocks.copy()
init_agg_mrkv_shocks.update(default_IncShkDstnInd_aggmrkv_params)
aggmrkv_constructor_dict = aggshock_constructor_dict.copy()
aggmrkv_constructor_dict["solution_terminal"] = make_aggmrkv_solution_terminal
aggmrkv_constructor_dict["IncShkDstnInd"] = (
    construct_markov_lognormal_income_process_unemployment
)
aggmrkv_constructor_dict["IncShkDstn"] = combine_markov_ind_and_agg_income_shocks
aggmrkv_constructor_dict["PermShkDstn"] = get_PermShkDstn_from_IncShkDstn_markov
aggmrkv_constructor_dict["TranShkDstn"] = get_TranShkDstn_from_IncShkDstn_markov
init_agg_mrkv_shocks["constructors"] = aggmrkv_constructor_dict


class AggShockMarkovConsumerType(AggShockConsumerType):
    """
    A class for representing ex ante heterogeneous "types" of consumers who
    experience both aggregate and idiosyncratic shocks to productivity (both
    permanent and transitory), who lives in an environment where the macroeconomic
    state is subject to Markov-style discrete state evolution.

    NB: Unlike most AgentType subclasses, AggMarkovShockConsumerType does not automatically
    call its construct method as part of instantiation. In most cases, an instance of
    this class cannot be meaningfully solved without being associated with a Market
    instance, probably of the subclass CobbDouglasMarkovEconomy or SmallOpenMarkovEconomy.

    To be able to fully build and solve an instance of this class, assign it as an
    instance of the agents attribute of an appropriate Market, then run that Market's
    give_agent_params method. This will distribute market-level parameters and
    instruct the agents to run their construct method. You should then be able to
    run the solve method on the Market or its agents.
    """

    time_inv_ = AggShockConsumerType.time_inv_ + ["MrkvArray"]
    shock_vars_ = AggShockConsumerType.shock_vars_ + ["Mrkv"]
    market_vars = AggShockConsumerType.market_vars + ["MrkvArray"]
    default_ = {
        "params": init_agg_mrkv_shocks,
        "solver": solve_ConsAggMarkov,
        "track_vars": ["aNrm", "cNrm", "mNrm", "pLvl"],
    }

    def initialize_sim(self):
        self.shocks["Mrkv"] = 0
        AggShockConsumerType.initialize_sim(self)

    def get_shocks(self):
        """
        Gets permanent and transitory income shocks for this period.  Samples from IncShkDstn for
        each period in the cycle.  This is a copy-paste from IndShockConsumerType, with the
        addition of the Markov macroeconomic state.  Unfortunately, the get_shocks method for
        MarkovConsumerType cannot be used, as that method assumes that MrkvNow is a vector
        with a value for each agent, not just a single int.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        PermShkNow = np.zeros(self.AgentCount)  # Initialize shock arrays
        TranShkNow = np.zeros(self.AgentCount)
        newborn = self.t_age == 0
        Mrkv = self.shocks["Mrkv"]
        for t in range(self.T_cycle):
            these = t == self.t_cycle
            if np.any(these):
                N = np.sum(these)
                # set current income distribution and permanent growth factor
                IncShkDstnNow = self.IncShkDstn[t - 1][Mrkv]
                PermGroFacNow = self.get_PermShk_growth_factor(t - 1)

                # Get random draws of income shocks from the discrete distribution
                ShockDraws = IncShkDstnNow.draw(N, shuffle=True)
                # Permanent "shock" includes expected growth
                PermShkNow[these] = ShockDraws[0] * PermGroFacNow
                TranShkNow[these] = ShockDraws[1]

        # That procedure used the *last* period in the sequence for newborns, but that's not right
        # Redraw shocks for newborns, using the *first* period in the sequence.  Approximation.
        N = np.sum(newborn)
        if N > 0:
            these = newborn
            IncShkDstnNow = self.IncShkDstn[0][
                self.shocks["Mrkv"]
            ]  # set current income distribution
            PermGroFacNow = self.get_PermShk_growth_factor(0)

            # Get random draws of income shocks from the discrete distribution
            ShockDraws = IncShkDstnNow.draw(N, shuffle=True)

            # Permanent "shock" includes expected growth
            PermShkNow[these] = ShockDraws[0] * PermGroFacNow
            TranShkNow[these] = ShockDraws[1]

        # Store the shocks in self
        self.EmpNow = np.ones(self.AgentCount, dtype=bool)
        self.EmpNow[TranShkNow == self.IncUnemp[Mrkv]] = False
        self.shocks["TranShk"] = TranShkNow * self.TranShkAggNow * self.wRteNow
        self.shocks["PermShk"] = PermShkNow * self.PermShkAggNow

    def get_controls(self):
        """
        Calculates consumption for each consumer of this type using the consumption functions.
        For this AgentType class, MrkvNow is the same for all consumers.  However, in an
        extension with "macroeconomic inattention", consumers might misperceive the state
        and thus act as if they are in different states.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        cNrmNow = np.zeros(self.AgentCount) + np.nan
        MPCnow = np.zeros(self.AgentCount) + np.nan
        MaggNow = self.get_MaggNow()
        MrkvNow = self.getMrkvNow()

        StateCount = self.MrkvArray.shape[0]
        MrkvBoolArray = np.zeros((StateCount, self.AgentCount), dtype=bool)
        for i in range(StateCount):
            MrkvBoolArray[i, :] = i == MrkvNow

        for t in range(self.T_cycle):
            these = t == self.t_cycle
            for i in range(StateCount):
                those = np.logical_and(these, MrkvBoolArray[i, :])
                cNrmNow[those] = self.solution[t].cFunc[i](
                    self.state_now["mNrm"][those], MaggNow[those]
                )
                # Marginal propensity to consume
                MPCnow[those] = (
                    self.solution[t]
                    .cFunc[i]
                    .derivativeX(self.state_now["mNrm"][those], MaggNow[those])
                )
        self.controls["cNrm"] = cNrmNow
        self.MPCnow = MPCnow
        return None

    def getMrkvNow(self):  # This function exists to be overwritten in StickyE model
        return self.shocks["Mrkv"] * np.ones(self.AgentCount, dtype=int)


###############################################################################

# Define some constructor functions for the basic Krusell-Smith model


def make_solution_terminal_KS(CRRA):
    cFunc_terminal = 4 * [IdentityFunction(n_dims=2)]
    vPfunc_terminal = [MargValueFuncCRRA(cFunc_terminal[j], CRRA) for j in range(4)]
    solution_terminal = ConsumerSolution(cFunc=cFunc_terminal, vPfunc=vPfunc_terminal)
    return solution_terminal


def make_assets_grid_KS(aMin, aMax, aCount, aNestFac):
    return make_assets_grid(aMin, aMax, aCount, None, aNestFac)


def make_KS_transition_arrays(
    aGrid,
    Mgrid,
    AFunc,
    LbrInd,
    UrateB,
    UrateG,
    ProdB,
    ProdG,
    MrkvIndArray,
    CapShare,
    DeprRte,
):
    """
    Construct the attributes ProbArray, mNextArray, MnextArray, and RnextArray,
    which will be used by the one period solver. The information for this method
    is usually obtained by the get_economy_data method. Output is returned as a
    *list* of four arrays, which are later assigned to their appropriate attributes.

    Parameters
    ----------
    aGrid : np.array
        Grid of end-of-period individual assets.
    MGrid : np.array
        Grid of aggregate market resources.
    AFunc : function
        End-of-period aggregate assets as a function of aggregate market resources.
    LbrInd : float
        Individual labor supply measure.
    UrateB : float
        Unemployment rate in the "bad" aggregate state.
    UrateG : float
        Unemployment rate in the "good" aggregate state.
    ProdB : float
        TFP in the "bad" aggregate state.
    ProdG : float
        TFP in the "good" aggregate state.
    MrkvIndArray : np.array
        Markov transition probabilities from the perspective of the individual.
    CapShare : float
        Capital's share of production.
    DeprRte : float
        Capital depreciation rate.

    Returns
    -------
    ProbArray : np.array
        Array of discrete future outcome probabilities.
    mNextArray : np.array
        Array of discrete realizations of next-period idiosyncratic market resources.
    MnextArray : np.array
        Array of discrete realizations of next-period aggregate market resources.
    RnextArray : np.array
        Array of discrete realizations of next-period rate of return.
    """
    # Get array sizes
    aCount = aGrid.size
    Mcount = Mgrid.size

    # Make tiled array of end-of-period idiosyncratic assets (order: a, M, s, s')
    aNow_tiled = np.tile(np.reshape(aGrid, [aCount, 1, 1, 1]), [1, Mcount, 4, 4])

    # Make arrays of end-of-period aggregate assets (capital next period)
    AnowB = AFunc[0](Mgrid)
    AnowG = AFunc[1](Mgrid)
    KnextB = np.tile(np.reshape(AnowB, [1, Mcount, 1, 1]), [1, 1, 1, 4])
    KnextG = np.tile(np.reshape(AnowG, [1, Mcount, 1, 1]), [1, 1, 1, 4])
    Knext = np.concatenate((KnextB, KnextB, KnextG, KnextG), axis=2)

    # Make arrays of aggregate labor and TFP next period
    Lnext = np.zeros((1, Mcount, 4, 4))  # shape (1,Mcount,4,4)
    Lnext[0, :, :, 0:2] = (1.0 - UrateB) * LbrInd
    Lnext[0, :, :, 2:4] = (1.0 - UrateG) * LbrInd
    Znext = np.zeros((1, Mcount, 4, 4))
    Znext[0, :, :, 0:2] = ProdB
    Znext[0, :, :, 2:4] = ProdG

    # Calculate (net) interest factor and wage rate next period
    KtoLnext = Knext / Lnext
    Rnext = 1.0 + Znext * CapShare * KtoLnext ** (CapShare - 1.0) - DeprRte
    Wnext = Znext * (1.0 - CapShare) * KtoLnext**CapShare

    # Calculate aggregate market resources next period
    Ynext = Znext * Knext**CapShare * Lnext ** (1.0 - CapShare)
    Mnext = (1.0 - DeprRte) * Knext + Ynext

    # Tile the interest, wage, and aggregate market resources arrays
    Rnext_tiled = np.tile(Rnext, [aCount, 1, 1, 1])
    Wnext_tiled = np.tile(Wnext, [aCount, 1, 1, 1])
    Mnext_tiled = np.tile(Mnext, [aCount, 1, 1, 1])

    # Make an array of idiosyncratic labor supply next period
    lNext_tiled = np.zeros([aCount, Mcount, 4, 4])
    lNext_tiled[:, :, :, 1] = LbrInd
    lNext_tiled[:, :, :, 3] = LbrInd

    # Calculate idiosyncratic market resources next period
    mNext = Rnext_tiled * aNow_tiled + Wnext_tiled * lNext_tiled

    # Make a tiled array of transition probabilities
    Probs_tiled = np.tile(
        np.reshape(MrkvIndArray, [1, 1, 4, 4]), [aCount, Mcount, 1, 1]
    )

    # Return the attributes that will be used by the solver
    transition_arrays = {
        "ProbArray": Probs_tiled,
        "mNextArray": mNext,
        "MnextArray": Mnext_tiled,
        "RnextArray": Rnext_tiled,
    }
    return transition_arrays


def make_emp_idx_arrays(UrateB, UrateG, MrkvIndArray, MrkvAggArray, AgentCount):
    """
    Construct the attributes emp_permute and unemp_permute, each of which is
    a 2x2 nested list of boolean arrays.  The j,k-th element of emp_permute
    represents the employment states this period for agents who were employed
    last period when the macroeconomy is transitioning from state j to state k.
    Likewise, j,k-th element of unemp_permute represents the employment states
    this period for agents who were unemployed last period when the macro-
    economy is transitioning from state j to state k.  These attributes are
    referenced during simulation, when they are randomly permuted in order to
    maintain exact unemployment rates in each period.

    Parameters
    ----------
    UrateB : float
        Unemployment rate in bad economic state.
    UrateG : float
        Unemployment rate in good economic state.
    MrkvIndArray : np.array
        4x4 array of transition probabilities among discrete states from the
        perspective of an individual consumer.
    MrkvAggArray : np.array
        2x2 array of transition probabilities among aggregate discrete states.
    AgentCount : int
        Number of agents to simulate.

    Returns
    -------
    emp_idx_arrays : dict
        Dictionary with two entries: unemp_permute and emp_permute.
    """
    # Get counts of employed and unemployed agents in each macroeconomic state
    B_unemp_N = int(np.round(UrateB * AgentCount))
    B_emp_N = AgentCount - B_unemp_N
    G_unemp_N = int(np.round(UrateG * AgentCount))
    G_emp_N = AgentCount - G_unemp_N

    # Bad-bad transition indices
    BB_stay_unemp_N = int(np.round(B_unemp_N * MrkvIndArray[0, 0] / MrkvAggArray[0, 0]))
    BB_become_unemp_N = B_unemp_N - BB_stay_unemp_N
    BB_stay_emp_N = int(np.round(B_emp_N * MrkvIndArray[1, 1] / MrkvAggArray[0, 0]))
    BB_become_emp_N = B_emp_N - BB_stay_emp_N
    BB_unemp_permute = np.concatenate(
        [
            np.ones(BB_become_emp_N, dtype=bool),
            np.zeros(BB_stay_unemp_N, dtype=bool),
        ]
    )
    BB_emp_permute = np.concatenate(
        [
            np.ones(BB_stay_emp_N, dtype=bool),
            np.zeros(BB_become_unemp_N, dtype=bool),
        ]
    )

    # Bad-good transition indices
    BG_stay_unemp_N = int(np.round(B_unemp_N * MrkvIndArray[0, 2] / MrkvAggArray[0, 1]))
    BG_become_unemp_N = G_unemp_N - BG_stay_unemp_N
    BG_stay_emp_N = int(np.round(B_emp_N * MrkvIndArray[1, 3] / MrkvAggArray[0, 1]))
    BG_become_emp_N = G_emp_N - BG_stay_emp_N
    BG_unemp_permute = np.concatenate(
        [
            np.ones(BG_become_emp_N, dtype=bool),
            np.zeros(BG_stay_unemp_N, dtype=bool),
        ]
    )
    BG_emp_permute = np.concatenate(
        [
            np.ones(BG_stay_emp_N, dtype=bool),
            np.zeros(BG_become_unemp_N, dtype=bool),
        ]
    )

    # Good-bad transition indices
    GB_stay_unemp_N = int(np.round(G_unemp_N * MrkvIndArray[2, 0] / MrkvAggArray[1, 0]))
    GB_become_unemp_N = B_unemp_N - GB_stay_unemp_N
    GB_stay_emp_N = int(np.round(G_emp_N * MrkvIndArray[3, 1] / MrkvAggArray[1, 0]))
    GB_become_emp_N = B_emp_N - GB_stay_emp_N
    GB_unemp_permute = np.concatenate(
        [
            np.ones(GB_become_emp_N, dtype=bool),
            np.zeros(GB_stay_unemp_N, dtype=bool),
        ]
    )
    GB_emp_permute = np.concatenate(
        [
            np.ones(GB_stay_emp_N, dtype=bool),
            np.zeros(GB_become_unemp_N, dtype=bool),
        ]
    )

    # Good-good transition indices
    GG_stay_unemp_N = int(np.round(G_unemp_N * MrkvIndArray[2, 2] / MrkvAggArray[1, 1]))
    GG_become_unemp_N = G_unemp_N - GG_stay_unemp_N
    GG_stay_emp_N = int(np.round(G_emp_N * MrkvIndArray[3, 3] / MrkvAggArray[1, 1]))
    GG_become_emp_N = G_emp_N - GG_stay_emp_N
    GG_unemp_permute = np.concatenate(
        [
            np.ones(GG_become_emp_N, dtype=bool),
            np.zeros(GG_stay_unemp_N, dtype=bool),
        ]
    )
    GG_emp_permute = np.concatenate(
        [
            np.ones(GG_stay_emp_N, dtype=bool),
            np.zeros(GG_become_unemp_N, dtype=bool),
        ]
    )

    # Package transition indices as a dictionary
    unemp_permute = [
        [BB_unemp_permute, BG_unemp_permute],
        [GB_unemp_permute, GG_unemp_permute],
    ]
    emp_permute = [
        [BB_emp_permute, BG_emp_permute],
        [GB_emp_permute, GG_emp_permute],
    ]
    emp_idx_arrays = {
        "unemp_permute": unemp_permute,
        "emp_permute": emp_permute,
    }
    return emp_idx_arrays


###############################################################################

# Make a dictionary for Krusell-Smith agents
KS_constructor_dict = {
    "solution_terminal": make_solution_terminal_KS,
    "aGrid": make_assets_grid_KS,
    "transition_arrays": make_KS_transition_arrays,
    "ProbArray": get_it_from("transition_arrays"),
    "mNextArray": get_it_from("transition_arrays"),
    "MnextArray": get_it_from("transition_arrays"),
    "RnextArray": get_it_from("transition_arrays"),
    "emp_idx_arrays": make_emp_idx_arrays,
    "unemp_permute": get_it_from("emp_idx_arrays"),
    "emp_permute": get_it_from("emp_idx_arrays"),
    "MgridBase": make_exponential_MgridBase,
    "T_sim": get_it_from("act_T"),
    "Mgrid": make_Mgrid,
}

init_KS_agents = {
    "T_cycle": 1,
    "cycles": 0,
    "pseudo_terminal": False,
    "constructors": KS_constructor_dict,
    "DiscFac": 0.99,
    "CRRA": 1.0,
    "aMin": 0.001,
    # The asset grid's resolution shapes the simulated wealth distribution: with
    # 128 points its Gini coefficient is about 0.24, where Krusell and Smith (1998)
    # report 0.25. Coarser grids make it more equal (about 0.22 with 32 points),
    # and finer ones change it little. aMax covers the richest agent's holding:
    # about 43 in a typical period of the simulated history, and at most about 54.
    "aMax": 100.0,
    "aCount": 128,
    "aNestFac": 2,
    "MaggCount": 25,
    "MaggPerturb": 0.01,
    "MaggExpFac": 0.12,
    "AgentCount": 10000,
}


class KrusellSmithType(AggIndMrkvConsumerType):
    """
    A class for representing agents in the seminal Krusell-Smith (1998) model from
    the paper "Income and Wealth Heterogeneity in the Macroeconomy".  All default
    parameters have been set to match those in the paper, but the equilibrium object
    is perceptions of aggregate assets as a function of aggregate market resources
    in each macroeconomic state (bad=0, good=1), rather than aggregate capital as
    a function of previous aggregate capital.  This choice was made so that some
    of the code from HARK's other HA-macro models can be used.

    This class inherits from AggIndMrkvConsumerType, which provides the
    generic two-level hierarchical Markov state machinery: 2 macro states,
    bad (0) and good (1); 2 micro states, unemployed (0) and employed (1);
    combined index 0=BU, 1=BE, 2=GU, 3=GE.

    The micro-state transitions use exact-match permutation arrays to maintain
    precise unemployment rates each period (overrides the default stochastic
    draw in the base class).

    NB: Unlike most AgentType subclasses, KrusellSmithType does not automatically
    call its construct method as part of instantiation. In most cases, an instance of
    this class cannot be meaningfully solved without being associated with a Market
    instance, probably of the subclass KrusellSmithEconomy.

    To be able to fully build and solve an instance of this class, assign it as an
    instance of the agents attribute of an appropriate Market, then run that Market's
    give_agent_params method. This will distribute market-level parameters and
    instruct the agents to run their construct method. You should then be able to
    run the solve method on the Market or its agents.
    """

    time_inv_ = [
        "DiscFac",
        "CRRA",
        "aGrid",
        "ProbArray",
        "mNextArray",
        "MnextArray",
        "RnextArray",
        "Mgrid",
    ]
    time_vary_ = []
    shock_vars_ = ["MrkvAgg"]
    state_vars = ["aNow", "mNow", "EmpNow"]
    market_vars = [
        "act_T",
        "KSS",
        "MSS",
        "AFunc",
        "CapShare",
        "DeprRte",
        "LbrInd",
        "UrateB",
        "UrateG",
        "ProdB",
        "ProdG",
        "MrkvIndArray",
        "MrkvAggArray",
        "MacroMrkvArray",
        "CondMrkvArrays",
        "MrkvInit",
    ]
    default_ = {
        "params": init_KS_agents,
        "solver": solve_KrusellSmith,
        "track_vars": ["aNow", "cNow", "mNow", "EmpNow"],
    }

    def __init__(self, **kwds):
        temp = kwds.copy()
        temp["construct"] = False
        AggIndMrkvConsumerType.__init__(
            self, num_macro_states=2, num_micro_states=2, **temp
        )
        self.global_markov = True
        self.start_solution = None  # where solve() starts, if not solution_terminal
        self.construct("MgridBase")

        # Special case: this type *must* be initialized with construct=False
        # because the data required to make its solution attributes is obtained
        # from the associated economy, not passed as part of its parameters.
        # To make it work properly, instantiate both this class and assign it
        # as an element of agents to a KrusellSmithEconomy instance, then call
        # that economy's give_agent_params method.

    def pre_solve(self):
        # The solver never reads AFunc: it reads the transition arrays that
        # make_KS_transition_arrays builds from it. KrusellSmithEconomy.solve()
        # hands the agents a new AFunc on each loop, so rebuild the arrays
        # from it before solving.
        self.construct(
            "transition_arrays",
            "ProbArray",
            "mNextArray",
            "MnextArray",
            "RnextArray",
            "solution_terminal",
        )
        if self.start_solution is not None and self.cycles == 0:
            self.solution_terminal = self.start_solution

    def reset(self):
        self.initialize_sim()

    def market_action(self):
        self.simulate(1)

    def sim_death(self):
        """KS has no death - bypass MarkovConsumerType.sim_death."""
        return np.zeros(self.AgentCount, dtype=bool)

    def initialize_sim(self):
        self.shocks["MrkvAgg"] = self.MrkvInit
        self.MacroMrkvNow = self.MrkvInit
        AgentType.initialize_sim(self)
        self.state_now["EmpNow"] = self.state_now["EmpNow"].astype(bool)
        self.MicroMrkvNow = self.state_now["EmpNow"].astype(int)

    def sim_birth(self, which):
        """
        Create newborn agents with randomly drawn employment states.  This will
        only ever be called by initialize_sim() at the start of a new simulation
        history, as the Krusell-Smith model does not have death and replacement.
        """
        N = np.sum(which)
        if N == 0:
            return

        MacroNow = int(self.shocks["MrkvAgg"])
        if MacroNow == 0:
            unemp_N = int(np.round(self.UrateB * N))
        elif MacroNow == 1:
            unemp_N = int(np.round(self.UrateG * N))
        else:
            raise ValueError("Illegal macroeconomic state")
        emp_N = self.AgentCount - unemp_N
        EmpNew = np.concatenate(
            [np.zeros(unemp_N, dtype=bool), np.ones(emp_N, dtype=bool)]
        )

        self.state_now["EmpNow"][which] = self.RNG.permutation(EmpNew)
        self.state_now["aNow"][which] = self.KSS
        self.MicroMrkvNow = self.state_now["EmpNow"].astype(int)

    def get_shocks(self):
        """
        Two-step hierarchical Markov draw, then sync employment states.

        Uses AggIndMrkvConsumerType machinery:
        1. Read macro state from economy (via self.shocks["MrkvAgg"])
        2. Draw micro states via exact-match permutations
        3. Compute combined state index
        """
        self.get_markov_states()
        self.state_now["EmpNow"] = self.MicroMrkvNow.astype(bool)

    def get_macro_markov_states(self):
        """KS macro state is a single scalar shared by all agents."""
        self.MacroMrkvNow = int(self.shocks["MrkvAgg"])

    def get_micro_markov_states(self):
        """
        Exact-match permutation logic for idiosyncratic employment transitions.

        Instead of drawing stochastically from conditional probabilities, this
        method shuffles boolean arrays to maintain the exact unemployment rate
        implied by the macro state transition, matching Krusell & Smith (1998).
        """
        employed = self.state_prev["EmpNow"].copy().astype(bool)
        unemployed = np.logical_not(employed)

        mrkv_prev = int((unemployed.sum() / float(self.AgentCount)) != self.UrateB)
        MacroNow = self.MacroMrkvNow

        emp_permute = self.emp_permute[mrkv_prev][MacroNow]
        unemp_permute = self.unemp_permute[mrkv_prev][MacroNow]

        EmpNow = self.state_now["EmpNow"].copy()
        EmpNow[employed] = self.RNG.permutation(emp_permute)
        EmpNow[unemployed] = self.RNG.permutation(unemp_permute)

        self.state_now["EmpNow"] = EmpNow
        self.MicroMrkvNow = EmpNow.astype(int)

    def get_states(self):
        """
        Get each agent's idiosyncratic state, their household market resources.
        """
        self.state_now["mNow"] = (
            self.Rnow * self.state_prev["aNow"]
            + self.Wnow * self.LbrInd * self.state_now["EmpNow"]
        )

    def get_controls(self):
        """
        Get each agent's consumption using the combined Markov state index
        to look up the appropriate 2D consumption function.
        """
        employed = self.state_now["EmpNow"].copy().astype(bool)
        unemployed = np.logical_not(employed)

        N = self.num_micro_states
        unemp_idx = N * self.MacroMrkvNow + 0
        emp_idx = N * self.MacroMrkvNow + 1

        cNow = np.zeros(self.AgentCount)
        Mnow = self.Mnow * np.ones(self.AgentCount)
        cNow[unemployed] = self.solution[0].cFunc[unemp_idx](
            self.state_now["mNow"][unemployed], Mnow[unemployed]
        )
        cNow[employed] = self.solution[0].cFunc[emp_idx](
            self.state_now["mNow"][employed], Mnow[employed]
        )
        self.controls["cNow"] = cNow

    def get_poststates(self):
        """
        Gets each agent's retained assets after consumption.
        """
        self.state_now["aNow"] = self.state_now["mNow"] - self.controls["cNow"]


###############################################################################


# Make a dictionary to specify a Cobb-Douglas economy
init_cobb_douglas = {
    "PermShkAggCount": 3,  # Number of points in discrete approximation to aggregate permanent shock dist
    "TranShkAggCount": 3,  # Number of points in discrete approximation to aggregate transitory shock dist
    "PermShkAggStd": 0.0063,  # Standard deviation of log aggregate permanent shocks
    "TranShkAggStd": 0.0031,  # Standard deviation of log aggregate transitory shocks
    "DeprRte": 0.025,  # Capital depreciation rate
    "CapShare": 0.36,  # Capital's share of income
    "DiscFac": 0.96,  # Discount factor of perfect foresight calibration
    "CRRA": 2.0,  # Coefficient of relative risk aversion of perfect foresight calibration
    "PermGroFacAgg": 1.0,  # Aggregate permanent income growth factor
    "intercept_prev": 0.0,  # Intercept of aggregate savings function
    "slope_prev": 1.0,  # Slope of aggregate savings function,
    "verbose": False,  # Whether to print solution progress to screen while solving
    "T_discard": 200,  # Number of simulated "burn in" periods to discard when updating AFunc
    "DampingFac": 0.1,  # Damping factor when updating AFunc
    "max_loops": 20,  # Maximum number of AFunc updating loops to allow
}


class CobbDouglasEconomy(Market):
    """
    A class to represent an economy with a Cobb-Douglas aggregate production
    function over labor and capital, extending HARK.Market.  The "aggregate
    market process" for this market combines all individuals' asset holdings
    into aggregate capital, yielding the interest factor on assets and the wage
    rate for the upcoming period.

    Note: The current implementation assumes a constant labor supply, but
    this will be generalized in the future.

    Parameters
    ----------
    agents : [ConsumerType]
        List of types of consumers that live in this economy.
    tolerance: float
        Minimum acceptable distance between "dynamic rules" to consider the
        solution process converged.  Distance depends on intercept and slope
        of the log-linear "next capital ratio" function.
    act_T : int
        Number of periods to simulate when making a history of of the market.
    """

    def __init__(self, agents=None, tolerance=0.0001, act_T=1200, **kwds):
        agents = agents if agents is not None else list()
        params = init_cobb_douglas.copy()
        params["sow_vars"] = [
            "MaggNow",
            "AaggNow",
            "RfreeNow",
            "wRteNow",
            "PermShkAggNow",
            "TranShkAggNow",
            "KtoLnow",
        ]
        params["reap_vars"] = ["aLvl", "pLvl"]
        params["track_vars"] = ["MaggNow", "AaggNow"]
        params["dyn_vars"] = ["AFunc"]
        params["distributions"] = ["PermShkAggDstn", "TranShkAggDstn", "AggShkDstn"]
        params.update(kwds)

        Market.__init__(self, agents=agents, tolerance=tolerance, act_T=act_T, **params)
        self.update()

    def mill_rule(self, aLvl, pLvl):
        """
        Function to calculate the capital to labor ratio, interest factor, and
        wage rate based on each agent's current state.  Just calls calc_R_and_W().

        See documentation for calc_R_and_W for more information.
        """
        return self.calc_R_and_W(aLvl, pLvl)

    def calc_dynamics(self, MaggNow, AaggNow):
        """
        Calculates a new dynamic rule for the economy: end of period savings as
        a function of aggregate market resources.  Just calls calc_AFunc().

        See documentation for calc_AFunc for more information.
        """
        return self.calc_AFunc(MaggNow, AaggNow)

    def update(self):
        """
        Use primitive parameters (and perfect foresight calibrations) to make
        interest factor and wage rate functions (of capital to labor ratio),
        as well as discrete approximations to the aggregate shock distributions.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.kSS = (
            (
                self.get_PermGroFacAggLR() ** (self.CRRA) / self.DiscFac
                - (1.0 - self.DeprRte)
            )
            / self.CapShare
        ) ** (1.0 / (self.CapShare - 1.0))
        self.KtoYSS = self.kSS ** (1.0 - self.CapShare)
        self.wRteSS = (1.0 - self.CapShare) * self.kSS ** (self.CapShare)
        self.RfreeSS = (
            1.0 + self.CapShare * self.kSS ** (self.CapShare - 1.0) - self.DeprRte
        )
        self.MSS = self.kSS * self.RfreeSS + self.wRteSS
        self.convertKtoY = lambda KtoY: (
            KtoY ** (1.0 / (1.0 - self.CapShare))
        )  # converts K/Y to K/L
        self.Rfunc = lambda k: (
            1.0 + self.CapShare * k ** (self.CapShare - 1.0) - self.DeprRte
        )
        self.wFunc = lambda k: (1.0 - self.CapShare) * k ** (self.CapShare)

        self.sow_init["KtoLnow"] = self.kSS
        self.sow_init["MaggNow"] = self.kSS
        self.sow_init["AaggNow"] = self.kSS
        self.sow_init["RfreeNow"] = self.Rfunc(self.kSS)
        self.sow_init["wRteNow"] = self.wFunc(self.kSS)
        self.sow_init["PermShkAggNow"] = 1.0
        self.sow_init["TranShkAggNow"] = 1.0
        self.make_AggShkDstn()
        self.AFunc = AggregateSavingRule(self.intercept_prev, self.slope_prev)

    def get_PermGroFacAggLR(self):
        """
        A trivial function that returns self.PermGroFacAgg.  Exists to be overwritten
        and extended by ConsAggShockMarkov model.

        Parameters
        ----------
        None

        Returns
        -------
        PermGroFacAggLR : float
            Long run aggregate permanent income growth, which is the same thing
            as aggregate permanent income growth.
        """
        return self.PermGroFacAgg

    def make_AggShkDstn(self):
        """
        Creates the attributes TranShkAggDstn, PermShkAggDstn, and AggShkDstn.
        Draws on attributes TranShkAggStd, PermShkAddStd, TranShkAggCount, PermShkAggCount.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        RNG = self.RNG
        TranShkAggDstn = LogNormalMeanOne(
            sigma=self.TranShkAggStd, seed=RNG.integers(0, 2**31 - 1)
        )
        self.TranShkAggDstn = TranShkAggDstn.discretize(N=self.TranShkAggCount)
        PermShkAggDstn = LogNormalMeanOne(
            sigma=self.PermShkAggStd, seed=RNG.integers(0, 2**31 - 1)
        )
        self.PermShkAggDstn = PermShkAggDstn.discretize(N=self.PermShkAggCount)
        self.AggShkDstn = combine_indep_dstns(
            self.PermShkAggDstn, self.TranShkAggDstn, seed=RNG.integers(0, 2**31 - 1)
        )

    def reset(self):
        """
        Reset the economy to prepare for a new simulation.  Sets the time index
        of aggregate shocks to zero and runs Market.reset().

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.Shk_idx = 0
        Market.reset(self)

    def make_AggShkHist(self):
        """
        Make simulated histories of aggregate transitory and permanent shocks.
        Histories are of length self.act_T, for use in the general equilibrium
        simulation.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        sim_periods = self.act_T
        Events = np.arange(self.AggShkDstn.pmv.size)  # just a list of integers
        EventDraws = self.AggShkDstn.draw(N=sim_periods, atoms=Events)
        PermShkAggHist = self.AggShkDstn.atoms[0][EventDraws]
        TranShkAggHist = self.AggShkDstn.atoms[1][EventDraws]

        # Store the histories
        self.PermShkAggHist = PermShkAggHist * self.PermGroFacAgg
        self.TranShkAggHist = TranShkAggHist

    def calc_R_and_W(self, aLvlNow, pLvlNow):
        """
        Calculates the interest factor and wage rate this period using each agent's
        capital stock to get the aggregate capital ratio.

        Parameters
        ----------
        aLvlNow : [np.array]
            Agents' current end-of-period assets.  Elements of the list correspond
            to types in the economy, entries within arrays to agents of that type.

        Returns
        -------
        MaggNow : float
            Aggregate market resources for this period normalized by mean permanent income
        AaggNow : float
            Aggregate savings for this period normalized by mean permanent income
        RfreeNow : float
            Interest factor on assets in the economy this period.
        wRteNow : float
            Wage rate for labor in the economy this period.
        PermShkAggNow : float
            Permanent shock to aggregate labor productivity this period.
        TranShkAggNow : float
            Transitory shock to aggregate labor productivity this period.
        KtoLnow : float
            Capital-to-labor ratio in the economy this period.
        """
        # Calculate aggregate savings
        AaggPrev = np.mean(np.array(aLvlNow)) / np.mean(
            pLvlNow
        )  # End-of-period savings from last period
        # Calculate aggregate capital this period
        AggregateK = np.mean(np.array(aLvlNow))  # ...becomes capital today
        # This version uses end-of-period assets and
        # permanent income to calculate aggregate capital, unlike the Mathematica
        # version, which first applies the idiosyncratic permanent income shocks
        # and then aggregates.  Obviously this is mathematically equivalent.

        # Get this period's aggregate shocks
        PermShkAggNow = self.PermShkAggHist[self.Shk_idx]
        TranShkAggNow = self.TranShkAggHist[self.Shk_idx]
        self.Shk_idx += 1

        AggregateL = np.mean(pLvlNow) * PermShkAggNow

        # Calculate the interest factor and wage rate this period
        KtoLnow = AggregateK / AggregateL
        self.KtoYnow = KtoLnow ** (1.0 - self.CapShare)
        RfreeNow = self.Rfunc(KtoLnow / TranShkAggNow)
        wRteNow = self.wFunc(KtoLnow / TranShkAggNow)
        MaggNow = KtoLnow * RfreeNow + wRteNow * TranShkAggNow
        self.KtoLnow = KtoLnow  # Need to store this as it is a sow variable

        # Package the results into an object and return it
        return (
            MaggNow,
            AaggPrev,
            RfreeNow,
            wRteNow,
            PermShkAggNow,
            TranShkAggNow,
            KtoLnow,
        )

    def calc_AFunc(self, MaggNow, AaggNow):
        """
        Calculate a new aggregate savings rule based on the history
        of the aggregate savings and aggregate market resources from a simulation.

        Parameters
        ----------
        MaggNow : [float]
            List of the history of the simulated aggregate market resources for an economy.
        AaggNow : [float]
            List of the history of the simulated aggregate savings for an economy.

        Returns
        -------
        (unnamed) : CapDynamicRule
            Object containing a new savings rule
        """
        verbose = self.verbose
        discard_periods = (
            self.T_discard
        )  # Throw out the first T periods to allow the simulation to approach the SS
        update_weight = (
            1.0 - self.DampingFac
        )  # Proportional weight to put on new function vs old function parameters
        total_periods = len(MaggNow)

        # Regress the log savings against log market resources
        logAagg = np.log(AaggNow[discard_periods:total_periods])
        logMagg = np.log(MaggNow[discard_periods - 1 : total_periods - 1])
        slope, intercept, r_value, p_value, std_err = stats.linregress(logMagg, logAagg)

        # Make a new aggregate savings rule by combining the new regression parameters
        # with the previous guess
        intercept = (
            update_weight * intercept + (1.0 - update_weight) * self.intercept_prev
        )
        slope = update_weight * slope + (1.0 - update_weight) * self.slope_prev
        AFunc = AggregateSavingRule(
            intercept, slope
        )  # Make a new next-period capital function

        # Save the new values as "previous" values for the next iteration
        self.intercept_prev = intercept
        self.slope_prev = slope

        # Print the new parameters
        if verbose:
            print(
                "intercept="
                + str(intercept)
                + ", slope="
                + str(slope)
                + ", r-sq="
                + str(r_value**2)
            )

        return AggShocksDynamicRule(AFunc)


# Make a dictionary to specify a small open economy
init_small_open_economy = {
    "PermShkAggCount": 3,  # Number of points in discrete approximation to aggregate permanent shock dist
    "TranShkAggCount": 3,  # Number of points in discrete approximation to aggregate transitory shock dist
    "PermShkAggStd": 0.0063,  # Standard deviation of log aggregate permanent shocks
    "TranShkAggStd": 0.0031,  # Standard deviation of log aggregate transitory shocks
    "Rfree": 1.02,  # exogenous and fixed return factor on assets
    "wRte": 1.0,  # exogenous and fixed wage rate
    "PermGroFacAgg": 1.0,  # Aggregate permanent income growth factor
    "intercept_prev": 0.0,  # Intercept of aggregate savings function
    "slope_prev": 1.0,  # Slope of aggregate savings function,
    "verbose": False,  # Whether to print solution progress to screen while solving
    "max_loops": 1,  # Maximum number of AFunc updating loops to allow, should always be 1
}


class SmallOpenEconomy(Market):
    """
    A class for representing a small open economy, where the wage rate and interest rate are
    exogenously determined by some "global" rate.  However, the economy is still subject to
    aggregate productivity shocks.

    Parameters
    ----------
    agents : [ConsumerType]
        List of types of consumers that live in this economy.
    tolerance: float
        Minimum acceptable distance between "dynamic rules" to consider the
        solution process converged.  Distance depends on intercept and slope
        of the log-linear "next capital ratio" function.
    act_T : int
        Number of periods to simulate when making a history of of the market.
    """

    def __init__(self, agents=None, tolerance=0.0001, act_T=1000, **kwds):
        agents = agents if agents is not None else list()
        params = init_small_open_economy.copy()
        params.update(**kwds)
        Market.__init__(
            self,
            agents=agents,
            sow_vars=[
                "MaggNow",
                "AaggNow",
                "RfreeNow",
                "wRteNow",
                "PermShkAggNow",
                "TranShkAggNow",
                "KtoLnow",
            ],
            reap_vars=[],
            track_vars=["MaggNow", "AaggNow", "KtoLnow"],
            dyn_vars=[],
            distributions=["PermShkAggDstn", "TranShkAggDstn", "AggShkDstn"],
            tolerance=tolerance,
            act_T=act_T,
            **params,
        )
        self.assign_parameters(**kwds)
        self.update()

    def update(self):
        """
        Use primitive parameters to set basic objects.
        This is an extremely stripped-down version
        of update for CobbDouglasEconomy.

        Parameters
        ----------
        none

        Returns
        -------
        none
        """
        self.kSS = 1.0
        self.MSS = 1.0
        self.sow_init["KtoLnow_init"] = self.kSS
        self.Rfunc = ConstantFunction(self.Rfree)
        self.wFunc = ConstantFunction(self.wRte)
        self.sow_init["RfreeNow"] = self.Rfunc(self.kSS)
        self.sow_init["wRteNow"] = self.wFunc(self.kSS)
        self.sow_init["MaggNow"] = self.kSS
        self.sow_init["AaggNow"] = self.kSS
        self.sow_init["PermShkAggNow"] = 1.0
        self.sow_init["TranShkAggNow"] = 1.0
        self.make_AggShkDstn()
        self.AFunc = ConstantFunction(1.0)

    def make_AggShkDstn(self):
        """
        Creates the attributes TranShkAggDstn, PermShkAggDstn, and AggShkDstn.
        Draws on attributes TranShkAggStd, PermShkAddStd, TranShkAggCount, PermShkAggCount.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        RNG = self.RNG
        TranShkAggDstn = LogNormalMeanOne(
            sigma=self.TranShkAggStd, seed=RNG.integers(0, 2**31 - 1)
        )
        self.TranShkAggDstn = TranShkAggDstn.discretize(N=self.TranShkAggCount)
        PermShkAggDstn = LogNormalMeanOne(
            sigma=self.PermShkAggStd, seed=RNG.integers(0, 2**31 - 1)
        )
        self.PermShkAggDstn = PermShkAggDstn.discretize(N=self.PermShkAggCount)
        self.AggShkDstn = combine_indep_dstns(
            self.PermShkAggDstn, self.TranShkAggDstn, seed=RNG.integers(0, 2**31 - 1)
        )

    def mill_rule(self):
        """
        No aggregation occurs for a small open economy, because the wage and interest rates are
        exogenously determined.  However, aggregate shocks may occur.

        See documentation for get_AggShocks() for more information.
        """
        return self.get_AggShocks()

    def calc_dynamics(self, KtoLnow):
        """
        Calculates a new dynamic rule for the economy, which is just an empty object.
        There is no "dynamic rule" for a small open economy, because K/L does not generate w and R.
        """
        return MetricObject()

    def reset(self):
        """
        Reset the economy to prepare for a new simulation.  Sets the time index of aggregate shocks
        to zero and runs Market.reset().  This replicates the reset method for CobbDouglasEconomy;
        future version should create parent class of that class and this one.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.Shk_idx = 0
        Market.reset(self)

    def make_AggShkHist(self):
        """
        Make simulated histories of aggregate transitory and permanent shocks. Histories are of
        length self.act_T, for use in the general equilibrium simulation.  This replicates the same
        method for CobbDouglasEconomy; future version should create parent class.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        sim_periods = self.act_T
        Events = np.arange(self.AggShkDstn.pmv.size)  # just a list of integers
        EventDraws = self.AggShkDstn.draw(N=sim_periods, atoms=Events)
        PermShkAggHist = self.AggShkDstn.atoms[0][EventDraws]
        TranShkAggHist = self.AggShkDstn.atoms[1][EventDraws]

        # Store the histories
        self.PermShkAggHist = PermShkAggHist
        self.TranShkAggHist = TranShkAggHist

    def get_AggShocks(self):
        """
        Returns aggregate state variables and shocks for this period.  The capital-to-labor ratio
        is irrelevant and thus treated as constant, and the wage and interest rates are also
        constant.  However, aggregate shocks are assigned from a prespecified history.

        Parameters
        ----------
        None

        Returns
        -------
        MaggNow : float
            Aggregate market resources for this period normalized by mean permanent income
        AaggNow : float
            Aggregate savings for this period normalized by mean permanent income
        RfreeNow : float
            Interest factor on assets in the economy this period.
        wRteNow : float
            Wage rate for labor in the economy this period.
        PermShkAggNow : float
            Permanent shock to aggregate labor productivity this period.
        TranShkAggNow : float
            Transitory shock to aggregate labor productivity this period.
        KtoLnow : float
            Capital-to-labor ratio in the economy this period.

        """
        # Get this period's aggregate shocks
        PermShkAggNow = self.PermShkAggHist[self.Shk_idx]
        TranShkAggNow = self.TranShkAggHist[self.Shk_idx]
        self.Shk_idx += 1

        # Factor prices are constant
        RfreeNow = self.Rfunc(1.0 / TranShkAggNow)
        wRteNow = self.wFunc(1.0 / TranShkAggNow)

        # Aggregates are irrelavent
        AaggNow = 1.0
        MaggNow = 1.0
        KtoLnow = 1.0 / PermShkAggNow

        return (
            MaggNow,
            AaggNow,
            RfreeNow,
            wRteNow,
            PermShkAggNow,
            TranShkAggNow,
            KtoLnow,
        )


# This example makes a high risk, low growth state and a low risk, high growth state
MrkvArray = np.array([[0.90, 0.10], [0.04, 0.96]])

# Make a dictionary to specify a Markov Cobb-Douglas economy
init_mrkv_cobb_douglas = init_cobb_douglas.copy()
init_mrkv_cobb_douglas["PermShkAggStd"] = [0.012, 0.006]
init_mrkv_cobb_douglas["TranShkAggStd"] = [0.006, 0.003]
init_mrkv_cobb_douglas["PermGroFacAgg"] = [0.98, 1.02]
init_mrkv_cobb_douglas["MrkvArray"] = MrkvArray
init_mrkv_cobb_douglas["MrkvInit"] = 0
init_mrkv_cobb_douglas["slope_prev"] = 2 * [1.0]
init_mrkv_cobb_douglas["intercept_prev"] = 2 * [0.0]


class CobbDouglasMarkovEconomy(CobbDouglasEconomy):
    """
    A class to represent an economy with a Cobb-Douglas aggregate production
    function over labor and capital, extending HARK.Market.  The "aggregate
    market process" for this market combines all individuals' asset holdings
    into aggregate capital, yielding the interest factor on assets and the wage
    rate for the upcoming period.  This small extension incorporates a Markov
    state for the "macroeconomy", so that the shock distribution and aggregate
    productivity growth factor can vary over time.

    Parameters
    ----------
    agents : [ConsumerType]
        List of types of consumers that live in this economy.
    tolerance: float
        Minimum acceptable distance between "dynamic rules" to consider the
        solution process converged.  Distance depends on intercept and slope
        of the log-linear "next capital ratio" function.
    act_T : int
        Number of periods to simulate when making a history of of the market.
    """

    def __init__(
        self,
        agents=None,
        tolerance=0.0001,
        act_T=1200,
        **kwds,
    ):
        agents = agents if agents is not None else list()
        params = init_mrkv_cobb_douglas.copy()
        params.update(kwds)

        CobbDouglasEconomy.__init__(
            self,
            agents=agents,
            tolerance=tolerance,
            act_T=act_T,
            sow_vars=[
                "MaggNow",
                "AaggNow",
                "RfreeNow",
                "wRteNow",
                "PermShkAggNow",
                "TranShkAggNow",
                "KtoLnow",
                "Mrkv",  # This one is new
            ],
            **params,
        )

        self.sow_init["Mrkv"] = params["MrkvInit"]

    def update(self):
        """
        Use primitive parameters (and perfect foresight calibrations) to make
        interest factor and wage rate functions (of capital to labor ratio),
        as well as discrete approximations to the aggregate shock distributions.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        CobbDouglasEconomy.update(self)
        StateCount = self.MrkvArray.shape[0]
        AFunc_all = []
        for i in range(StateCount):
            AFunc_all.append(
                AggregateSavingRule(self.intercept_prev[i], self.slope_prev[i])
            )
        self.AFunc = AFunc_all

    def get_PermGroFacAggLR(self):
        """
        Calculates and returns the long run permanent income growth factor.  This
        is the average growth factor in self.PermGroFacAgg, weighted by the long
        run distribution of Markov states (as determined by self.MrkvArray).

        Parameters
        ----------
        None

        Returns
        -------
        PermGroFacAggLR : float
            Long run aggregate permanent income growth factor
        """
        # Find the long run distribution of Markov states
        w, v = np.linalg.eig(np.transpose(self.MrkvArray))
        idx = (np.abs(w - 1.0)).argmin()
        x = v[:, idx].astype(float)
        LR_dstn = x / np.sum(x)

        # Return the weighted average of aggregate permanent income growth factors
        PermGroFacAggLR = np.dot(LR_dstn, np.array(self.PermGroFacAgg))
        return PermGroFacAggLR

    def make_AggShkDstn(self):
        """
        Creates the attributes TranShkAggDstn, PermShkAggDstn, and AggShkDstn.
        Draws on attributes TranShkAggStd, PermShkAddStd, TranShkAggCount, PermShkAggCount.
        This version accounts for the Markov macroeconomic state.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        TranShkAggDstn = []
        PermShkAggDstn = []
        AggShkDstn = []
        StateCount = self.MrkvArray.shape[0]
        RNG = self.RNG

        for i in range(StateCount):
            TranShkAggDstn.append(
                LogNormalMeanOne(
                    sigma=self.TranShkAggStd[i], seed=RNG.integers(0, 2**31 - 1)
                ).discretize(
                    N=self.TranShkAggCount,
                )
            )
            PermShkAggDstn.append(
                LogNormalMeanOne(
                    sigma=self.PermShkAggStd[i], seed=RNG.integers(0, 2**31 - 1)
                ).discretize(
                    N=self.PermShkAggCount,
                )
            )
            AggShkDstn.append(
                combine_indep_dstns(
                    PermShkAggDstn[-1],
                    TranShkAggDstn[-1],
                    seed=RNG.integers(0, 2**31 - 1),
                )
            )

        self.TranShkAggDstn = TranShkAggDstn
        self.PermShkAggDstn = PermShkAggDstn
        self.AggShkDstn = AggShkDstn

    def make_AggShkHist(self):
        """
        Make simulated histories of aggregate transitory and permanent shocks.
        Histories are of length self.act_T, for use in the general equilibrium
        simulation.  Draws on history of aggregate Markov states generated by
        internal call to make_Mrkv_history().

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.make_Mrkv_history()  # Make a (pseudo)random sequence of Markov states
        sim_periods = self.act_T

        # For each Markov state in each simulated period, draw the aggregate shocks
        # that would occur in that state in that period
        StateCount = self.MrkvArray.shape[0]
        PermShkAggHistAll = np.zeros((StateCount, sim_periods))
        TranShkAggHistAll = np.zeros((StateCount, sim_periods))
        for i in range(StateCount):
            AggShockDraws = self.AggShkDstn[i].draw(N=sim_periods)
            PermShkAggHistAll[i, :] = AggShockDraws[0, :]
            TranShkAggHistAll[i, :] = AggShockDraws[1, :]

        # Select the actual history of aggregate shocks based on the sequence
        # of Markov states that the economy experiences
        PermShkAggHist = np.zeros(sim_periods)
        TranShkAggHist = np.zeros(sim_periods)
        for i in range(StateCount):
            these = i == self.MrkvNow_hist
            PermShkAggHist[these] = PermShkAggHistAll[i, these] * self.PermGroFacAgg[i]
            TranShkAggHist[these] = TranShkAggHistAll[i, these]

        # Store the histories
        self.PermShkAggHist = PermShkAggHist
        self.TranShkAggHist = TranShkAggHist

    def make_Mrkv_history(self):
        """
        Makes a history of macroeconomic Markov states, stored in the attribute
        MrkvNow_hist.  This version ensures that each state is reached a sufficient
        number of times to have a valid sample for calc_dynamics to produce a good
        dynamic rule.  It will sometimes cause act_T to be increased beyond its
        initially specified level.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        loops_max = getattr(self, "loops_max", 10)
        state_T_min = 50  # Choose minimum number of periods in each state for a valid Markov sequence
        logit_scale = (
            0.2  # Scaling factor on logit choice shocks when jumping to a new state
        )
        # Values close to zero make the most underrepresented states very likely to visit, while
        # large values of logit_scale make any state very likely to be jumped to.

        # Reset act_T to the level actually specified by the user
        if hasattr(self, "act_T_orig"):
            act_T = self.act_T_orig
        else:  # Or store it for the first time
            self.act_T_orig = self.act_T
            act_T = self.act_T

        # Find the long run distribution of Markov states
        w, v = np.linalg.eig(np.transpose(self.MrkvArray))
        idx = (np.abs(w - 1.0)).argmin()
        x = v[:, idx].astype(float)
        LR_dstn = x / np.sum(x)

        # Initialize the Markov history and set up transitions
        MrkvNow_hist = np.zeros(self.act_T_orig, dtype=int)
        loops = 0
        go = True
        MrkvNow = self.sow_init["Mrkv"]
        t = 0
        StateCount = self.MrkvArray.shape[0]

        # Add histories until each state has been visited at least state_T_min times
        rare_dstn = Uniform(seed=0)
        while go:
            markov_process = MarkovProcess(self.MrkvArray, seed=loops)
            for s in range(self.act_T_orig):  # Add act_T_orig more periods
                MrkvNow_hist[t] = MrkvNow
                MrkvNow = markov_process.draw(MrkvNow)
                t += 1

            # Calculate the empirical distribution
            state_T = np.zeros(StateCount)
            for i in range(StateCount):
                state_T[i] = np.sum(MrkvNow_hist == i)

            # Check whether each state has been visited state_T_min times
            if np.all(state_T >= state_T_min):
                go = False  # If so, terminate the loop
                continue

            # Choose an underrepresented state to "jump" to
            if np.any(
                state_T == 0
            ):  # If any states have *never* been visited, randomly choose one of those
                never_visited = np.where(np.array(state_T == 0))[0]
                MrkvNow = np.random.choice(never_visited)
            else:  # Otherwise, use logit choice probabilities to visit an underrepresented state
                emp_dstn = state_T / act_T
                ratios = LR_dstn / emp_dstn
                ratios_adj = ratios - np.max(ratios)
                ratios_exp = np.exp(ratios_adj / logit_scale)
                ratios_sum = np.sum(ratios_exp)
                jump_probs = ratios_exp / ratios_sum
                cum_probs = np.cumsum(jump_probs)
                MrkvNow = np.searchsorted(cum_probs, rare_dstn.draw(1)[0])

            loops += 1
            # Make the Markov state history longer by act_T_orig periods
            if loops >= loops_max:
                go = False
                raise (
                    ValueError(
                        "make_Mrkv_history reached maximum number of loops without generating a valid sequence!"
                    )
                )
            else:
                MrkvNow_new = np.zeros(self.act_T_orig, dtype=int)
                MrkvNow_hist = np.concatenate((MrkvNow_hist, MrkvNow_new))
                act_T += self.act_T_orig

        # Store the results as attributes of self
        self.MrkvNow_hist = MrkvNow_hist
        self.act_T = act_T

    def mill_rule(self, aLvl, pLvl):
        """
        Function to calculate the capital to labor ratio, interest factor, and
        wage rate based on each agent's current state.  Just calls calc_R_and_W()
        and adds the Markov state index.

        See documentation for calc_R_and_W for more information.

        Params
        -------
        aLvl : float
        pLvl : float

        Returns
        -------
        Mnow : float
            Aggregate market resources for this period.
        Aprev : float
            Aggregate savings for the prior period.
        KtoLnow : float
            Capital-to-labor ratio in the economy this period.
        Rnow : float
            Interest factor on assets in the economy this period.
        Wnow : float
            Wage rate for labor in the economy this period.
        MrkvNow : int
            Binary indicator for bad (0) or good (1) macroeconomic state.
        """
        MrkvNow = self.MrkvNow_hist[self.Shk_idx]
        temp = self.calc_R_and_W(aLvl, pLvl)

        return temp + (MrkvNow,)

    def calc_AFunc(self, MaggNow, AaggNow):
        """
        Calculate a new aggregate savings rule based on the history of the
        aggregate savings and aggregate market resources from a simulation.
        Calculates an aggregate saving rule for each macroeconomic Markov state.

        Parameters
        ----------
        MaggNow : [float]
            List of the history of the simulated  aggregate market resources for an economy.
        AaggNow : [float]
            List of the history of the simulated  aggregate savings for an economy.

        Returns
        -------
        (unnamed) : CapDynamicRule
            Object containing new saving rules for each Markov state.
        """
        verbose = self.verbose
        discard_periods = (
            self.T_discard
        )  # Throw out the first T periods to allow the simulation to approach the SS
        update_weight = (
            1.0 - self.DampingFac
        )  # Proportional weight to put on new function vs old function parameters
        total_periods = len(MaggNow)

        # Trim the histories of M_t and A_t and convert them to logs
        logAagg = np.log(AaggNow[discard_periods:total_periods])
        logMagg = np.log(MaggNow[discard_periods - 1 : total_periods - 1])
        MrkvHist = self.MrkvNow_hist[discard_periods - 1 : total_periods - 1]

        # For each Markov state, regress A_t on M_t and update the saving rule
        AFunc_list = []
        rSq_list = []
        for i in range(self.MrkvArray.shape[0]):
            these = i == MrkvHist
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                logMagg[these], logAagg[these]
            )

            # Make a new aggregate savings rule by combining the new regression parameters
            # with the previous guess
            intercept = (
                update_weight * intercept
                + (1.0 - update_weight) * self.intercept_prev[i]
            )
            slope = update_weight * slope + (1.0 - update_weight) * self.slope_prev[i]
            AFunc_list.append(
                AggregateSavingRule(intercept, slope)
            )  # Make a new next-period capital function
            rSq_list.append(r_value**2)

            # Save the new values as "previous" values for the next iteration
            self.intercept_prev[i] = intercept
            self.slope_prev[i] = slope

        # Print the new parameters
        if verbose:  # pragma: nocover
            print(
                "intercept="
                + str(self.intercept_prev)
                + ", slope="
                + str(self.slope_prev)
                + ", r-sq="
                + str(rSq_list)
            )

        return AggShocksDynamicRule(AFunc_list)


# Make a dictionary to specify a small open Markov economy
init_mrkv_small_open_economy = init_small_open_economy.copy()
init_mrkv_small_open_economy["PermShkAggStd"] = [0.012, 0.006]
init_mrkv_small_open_economy["TranShkAggStd"] = [0.006, 0.003]
init_mrkv_small_open_economy["PermGroFacAgg"] = [0.98, 1.02]
init_mrkv_small_open_economy["MrkvArray"] = MrkvArray
init_mrkv_small_open_economy["MrkvInit"] = 0
init_mrkv_small_open_economy["slope_prev"] = 2 * [1.0]
init_mrkv_small_open_economy["intercept_prev"] = 2 * [0.0]
init_mrkv_small_open_economy["Rfree"] = 1.02
init_mrkv_small_open_economy["wRte"] = 1.0


class SmallOpenMarkovEconomy(CobbDouglasMarkovEconomy, SmallOpenEconomy):
    """
    A class for representing a small open economy, where the wage rate and interest rate are
    exogenously determined by some "global" rate.  However, the economy is still subject to
    aggregate productivity shocks.  This version supports a discrete Markov state.  All
    methods in this class inherit from the two parent classes.
    """

    def __init__(self, agents=None, tolerance=0.0001, act_T=1000, **kwds):
        agents = agents if agents is not None else list()
        temp_dict = init_mrkv_small_open_economy.copy()
        temp_dict.update(kwds)
        CobbDouglasMarkovEconomy.__init__(
            self,
            agents=agents,
            tolerance=tolerance,
            act_T=act_T,
            reap_vars=[],
            dyn_vars=[],
            **temp_dict,
        )

    def update(self):
        SmallOpenEconomy.update(self)
        StateCount = self.MrkvArray.shape[0]
        self.AFunc = StateCount * [IdentityFunction()]

    def make_AggShkDstn(self):
        CobbDouglasMarkovEconomy.make_AggShkDstn(self)

    def mill_rule(self):
        MrkvNow = self.MrkvNow_hist[self.Shk_idx]
        temp = SmallOpenEconomy.get_AggShocks(self)
        temp += (MrkvNow,)
        return temp

    def calc_dynamics(self):
        return NullFunc()

    def make_AggShkHist(self):
        CobbDouglasMarkovEconomy.make_AggShkHist(self)


init_KS_economy = {
    "verbose": False,
    "act_T": 11000,
    "T_discard": 1000,
    # Weight on the previous saving rule when updating it. At 0.1 the updates
    # alternate between two rules and never converge.
    "DampingFac": 0.7,
    # The most updates of the saving rule that solve() makes. At the defaults it
    # converges in 10; Market.solve warns if it stops here unconverged.
    "max_loops": 50,
    # None starts at the rule that keeps the steady state where it is
    "intercept_prev": None,
    "slope_prev": [1.0, 1.0],
    "DiscFac": 0.99,
    "CRRA": 1.0,
    # Not listed in KS (1998), but Alan Lujan got this number indirectly from KS
    "LbrInd": 0.3271,
    "ProdB": 0.99,
    "ProdG": 1.01,
    "CapShare": 0.36,
    "DeprRte": 0.025,
    "DurMeanB": 8.0,
    "DurMeanG": 8.0,
    "SpellMeanB": 2.5,
    "SpellMeanG": 1.5,
    "UrateB": 0.10,
    "UrateG": 0.04,
    "RelProbBG": 0.75,
    "RelProbGB": 1.25,
    "MrkvInit": 0,
}


class KrusellSmithEconomy(Market):
    """
    A class to represent an economy in the special Krusell-Smith (1998) model.
    This model replicates the one presented in the JPE article "Income and Wealth
    Heterogeneity in the Macroeconomy", with its default parameters set to match
    those in the paper.

    Parameters
    ----------
    agents : [KrusellSmithType]
        List of types of consumers that live in this economy.
    tolerance: float
        Minimum acceptable distance between "dynamic rules" to consider the
        solution process converged.  Distance depends on intercept and slope
        of the log-linear "next capital ratio" function.
    act_T : int
        Number of periods to simulate when making a history of of the market.
    max_loops : int
        The most updates of the saving rule that solve() makes (default 50).
    """

    def __init__(self, agents=None, tolerance=0.0001, **kwds):
        agents = agents if agents is not None else list()
        params = deepcopy(init_KS_economy)
        params.update(kwds)

        Market.__init__(
            self,
            agents=agents,
            tolerance=tolerance,
            sow_vars=["Mnow", "Aprev", "MrkvAgg", "Rnow", "Wnow"],
            reap_vars=["aNow", "EmpNow"],
            track_vars=["MrkvAgg", "Aprev", "Mnow", "Urate"],
            dyn_vars=["AFunc"],
            **params,
        )
        self.update()

    def update(self):
        """
        Construct trivial initial guesses of the aggregate saving rules, as well
        as the perfect foresight steady state and associated objects.
        """
        self.KtoLSS = (
            (1.0**self.CRRA / self.DiscFac - (1.0 - self.DeprRte)) / self.CapShare
        ) ** (1.0 / (self.CapShare - 1.0))
        self.KSS = self.KtoLSS * self.LbrInd
        self.KtoYSS = self.KtoLSS ** (1.0 - self.CapShare)
        self.WSS = (1.0 - self.CapShare) * self.KtoLSS ** (self.CapShare)
        self.RSS = (
            1.0 + self.CapShare * self.KtoLSS ** (self.CapShare - 1.0) - self.DeprRte
        )
        self.MSS = self.KSS * self.RSS + self.WSS * self.LbrInd
        StateCount = 2
        if self.intercept_prev is None:
            self.intercept_prev = [
                float(np.log(self.KSS) - slope * np.log(self.MSS))
                for slope in self.slope_prev
            ]
        self.AFunc = [
            AggregateSavingRule(self.intercept_prev[j], self.slope_prev[j])
            for j in range(StateCount)
        ]
        self.convertKtoY = lambda KtoY: (
            KtoY ** (1.0 / (1.0 - self.CapShare))
        )  # converts K/Y to K/L
        self.rFunc = lambda k: self.CapShare * k ** (self.CapShare - 1.0)
        self.Wfunc = lambda k: (1.0 - self.CapShare) * k ** (self.CapShare)
        self.sow_init["KtoLnow"] = self.KtoLSS
        self.sow_init["Mnow"] = self.MSS
        self.sow_init["Aprev"] = self.KSS
        self.sow_init["Rnow"] = self.RSS
        self.sow_init["Wnow"] = self.WSS
        self.PermShkAggNow_init = 1.0
        self.TranShkAggNow_init = 1.0
        self.sow_init["MrkvAgg"] = 0
        self.make_MrkvArray()

    def solve(self):
        """
        Solve the economy as Market.solve does. Beliefs move little between loops,
        so each loop starts the agents' problem at the solution of the loop before.
        """
        try:
            super().solve()
        finally:
            for agent in self.agents:
                agent.start_solution = None

    def solve_agents(self):
        super().solve_agents()
        for agent in self.agents:
            agent.start_solution = agent.solution[0]

    def reset(self):
        """
        Reset the economy to prepare for a new simulation.  Sets the time index
        of aggregate shocks to zero and runs Market.reset().
        """
        self.Shk_idx = 0
        Market.reset(self)

    def make_MrkvArray(self):
        """
        Construct the attributes MrkvAggArray, MrkvIndArray, MacroMrkvArray
        (an alias of MrkvAggArray) and CondMrkvArrays (the block decomposition
        of MrkvIndArray) from the primitive attributes DurMeanB, DurMeanG,
        SpellMeanB, SpellMeanG, UrateB, UrateG, RelProbGB, and RelProbBG.

        MacroMrkvArray and CondMrkvArrays exist for interface parity with
        AggIndMrkvConsumerType and are distributed to agents through
        market_vars. KrusellSmithType itself does not read them: it overrides
        get_macro_markov_states and get_micro_markov_states with its own
        exact-match permutation logic.
        """
        # Construct aggregate Markov transition probabilities
        ProbBG = 1.0 / self.DurMeanB
        ProbGB = 1.0 / self.DurMeanG
        ProbBB = 1.0 - ProbBG
        ProbGG = 1.0 - ProbGB
        MrkvAggArray = np.array([[ProbBB, ProbBG], [ProbGB, ProbGG]])

        # Construct idiosyncratic Markov transition probabilities
        # ORDER: BU, BE, GU, GE
        MrkvIndArray = np.zeros((4, 4))

        # BAD-BAD QUADRANT
        MrkvIndArray[0, 1] = ProbBB / self.SpellMeanB
        MrkvIndArray[0, 0] = ProbBB * (1 - 1.0 / self.SpellMeanB)
        MrkvIndArray[1, 0] = self.UrateB / (1.0 - self.UrateB) * MrkvIndArray[0, 1]
        MrkvIndArray[1, 1] = ProbBB - MrkvIndArray[1, 0]

        # GOOD-GOOD QUADRANT
        MrkvIndArray[2, 3] = ProbGG / self.SpellMeanG
        MrkvIndArray[2, 2] = ProbGG * (1 - 1.0 / self.SpellMeanG)
        MrkvIndArray[3, 2] = self.UrateG / (1.0 - self.UrateG) * MrkvIndArray[2, 3]
        MrkvIndArray[3, 3] = ProbGG - MrkvIndArray[3, 2]

        # BAD-GOOD QUADRANT
        MrkvIndArray[0, 2] = self.RelProbBG * MrkvIndArray[2, 2] / ProbGG * ProbBG
        MrkvIndArray[0, 3] = ProbBG - MrkvIndArray[0, 2]
        MrkvIndArray[1, 2] = (
            ProbBG * self.UrateG - self.UrateB * MrkvIndArray[0, 2]
        ) / (1.0 - self.UrateB)
        MrkvIndArray[1, 3] = ProbBG - MrkvIndArray[1, 2]

        # GOOD-BAD QUADRANT
        MrkvIndArray[2, 0] = self.RelProbGB * MrkvIndArray[0, 0] / ProbBB * ProbGB
        MrkvIndArray[2, 1] = ProbGB - MrkvIndArray[2, 0]
        MrkvIndArray[3, 0] = (
            ProbGB * self.UrateB - self.UrateG * MrkvIndArray[2, 0]
        ) / (1.0 - self.UrateG)
        MrkvIndArray[3, 1] = ProbGB - MrkvIndArray[3, 0]

        # Test for valid idiosyncratic transition probabilities
        assert np.all(MrkvIndArray >= 0.0), (
            "Invalid idiosyncratic transition probabilities!"
        )
        self.MrkvAggArray = MrkvAggArray
        self.MacroMrkvArray = MrkvAggArray
        self.MrkvIndArray = MrkvIndArray
        self.CondMrkvArrays = extract_cond_mrkv_arrays(MrkvIndArray, MrkvAggArray, 2)

    def make_Mrkv_history(self):
        """
        Makes a history of macroeconomic Markov states, stored in the attribute
        MrkvNow_hist.  This variable is binary (0 bad, 1 good) in the KS model.
        """
        # Initialize the Markov history and set up transitions
        self.MrkvNow_hist = np.zeros(self.act_T, dtype=int)
        MrkvNow = self.MrkvInit

        markov_process = MarkovProcess(self.MrkvAggArray, seed=0)
        for s in range(self.act_T):  # Add act_T_orig more periods
            self.MrkvNow_hist[s] = MrkvNow
            MrkvNow = markov_process.draw(MrkvNow)

    def mill_rule(self, aNow, EmpNow):
        """
        Method to calculate the capital to labor ratio, interest factor, and
        wage rate based on each agent's current state.  Just calls calc_R_and_W().

        See documentation for calc_R_and_W for more information.

        Returns
        -------
        Mnow : float
            Aggregate market resources for this period.
        Aprev : float
            Aggregate savings for the prior period.
        MrkvNow : int
            Binary indicator for bad (0) or good (1) macroeconomic state.
        Rnow : float
            Interest factor on assets in the economy this period.
        Wnow : float
            Wage rate for labor in the economy this period.
        """
        return self.calc_R_and_W(aNow, EmpNow)

    def calc_dynamics(self, Mnow, Aprev):
        """
        Method to update perceptions of the aggregate saving rule in each
        macroeconomic state; just calls calc_AFunc.
        """
        return self.calc_AFunc(Mnow, Aprev)

    def calc_R_and_W(self, aNow, EmpNow):
        """
        Calculates the interest factor and wage rate this period using each agent's
        capital stock to get the aggregate capital ratio.

        Parameters
        ----------
        aNow : [np.array]
            Agents' current end-of-period assets.  Elements of the list correspond
            to types in the economy, entries within arrays to agents of that type.
        EmpNow [np.array]
            Agents' binary employment states.  Not actually used in computation of
            interest and wage rates, but stored in the history to verify that the
            idiosyncratic unemployment probabilities are behaving as expected.

        Returns
        -------
        Mnow : float
            Aggregate market resources for this period.
        Aprev : float
            Aggregate savings for the prior period.
        MrkvNow : int
            Binary indicator for bad (0) or good (1) macroeconomic state.
        Rnow : float
            Interest factor on assets in the economy this period.
        Wnow : float
            Wage rate for labor in the economy this period.
        """
        # Calculate aggregate savings
        # End-of-period savings from last period
        Aprev = np.mean(np.array(aNow))
        # Calculate aggregate capital this period
        AggK = Aprev  # ...becomes capital today

        # Calculate unemployment rate
        Urate = 1.0 - np.mean(np.array(EmpNow))
        self.Urate = Urate  # This is the unemployment rate for the *prior* period

        # Get this period's aggregate state, and its prices and market resources
        MrkvNow = self.MrkvNow_hist[self.Shk_idx]
        self.Shk_idx += 1
        Rnow, Wnow, Mnow, KtoLnow = self.calc_prices_from_K(AggK, MrkvNow)
        self.KtoLnow = KtoLnow  # Need to store this as it is a sow variable

        # Returns a tuple of these values
        return Mnow, Aprev, MrkvNow, Rnow, Wnow

    def calc_AFunc(self, Mnow, Aprev):
        """
        Calculate a new aggregate savings rule based on the history of the
        aggregate savings and aggregate market resources from a simulation.
        Calculates an aggregate saving rule for each macroeconomic Markov state.

        Parameters
        ----------
        Mnow : [float]
            List of the history of the simulated aggregate market resources for an economy.
        Anow : [float]
            List of the history of the simulated aggregate savings for an economy.

        Returns
        -------
        (unnamed) : AggShocksDynamicRule
            Object containing new saving rules for each Markov state.
        """
        verbose = self.verbose
        # Throw out the first T periods to allow the simulation to approach the SS
        discard_periods = self.T_discard
        # Proportional weight to put on new function vs old function parameters
        update_weight = 1.0 - self.DampingFac
        total_periods = len(Mnow)

        # Trim the histories of M_t and A_t and convert them to logs
        logAagg = np.log(Aprev[discard_periods:total_periods])
        logMagg = np.log(Mnow[discard_periods - 1 : total_periods - 1])
        MrkvHist = self.MrkvNow_hist[discard_periods - 1 : total_periods - 1]

        # For each Markov state, regress A_t on M_t and update the saving rule
        AFunc_list = []
        rSq_list = []
        for i in range(self.MrkvAggArray.shape[0]):
            these = i == MrkvHist
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                logMagg[these], logAagg[these]
            )

            # Make a new aggregate savings rule by combining the new regression parameters
            # with the previous guess
            intercept = (
                update_weight * intercept
                + (1.0 - update_weight) * self.intercept_prev[i]
            )
            slope = update_weight * slope + (1.0 - update_weight) * self.slope_prev[i]
            AFunc_list.append(
                AggregateSavingRule(intercept, slope)
            )  # Make a new next-period capital function
            rSq_list.append(r_value**2)

            # Save the new values as "previous" values for the next iteration
            self.intercept_prev[i] = intercept
            self.slope_prev[i] = slope

        # Print the new parameters as plain floats, without numpy's np.float64()
        if verbose:  # pragma: nocover
            print(
                "intercept="
                + str([float(x) for x in self.intercept_prev])
                + ", slope="
                + str([float(x) for x in self.slope_prev])
                + ", r-sq="
                + str([float(x) for x in rSq_list])
            )

        return AggShocksDynamicRule(AFunc_list)

    def calc_prices_from_K(self, AggK, MrkvNow):
        """
        The factor prices and aggregate market resources in a period, from its
        aggregate capital and its aggregate Markov state.

        Parameters
        ----------
        AggK : float
            Aggregate capital this period: last period's aggregate saving.
        MrkvNow : int
            Binary indicator for bad (0) or good (1) macroeconomic state.

        Returns
        -------
        Rnow : float
            Interest factor on assets in the economy this period.
        Wnow : float
            Wage rate for labor in the economy this period.
        Mnow : float
            Aggregate market resources this period.
        KtoLnow : float
            Capital-to-labor ratio this period.
        """
        if MrkvNow == 0:
            Prod = self.ProdB
            AggL = (1.0 - self.UrateB) * self.LbrInd
        elif MrkvNow == 1:
            Prod = self.ProdG
            AggL = (1.0 - self.UrateG) * self.LbrInd
        else:
            raise ValueError(f"MrkvNow must be 0 (bad) or 1 (good), not {MrkvNow}.")
        KtoLnow = AggK / AggL
        Rnow = 1.0 + Prod * self.rFunc(KtoLnow) - self.DeprRte
        Wnow = Prod * self.Wfunc(KtoLnow)
        Mnow = Rnow * AggK + Wnow * AggL
        return Rnow, Wnow, Mnow, KtoLnow

    def calc_M_from_K(self, AggK, MrkvNow):
        """
        Aggregate market resources in a period, from its aggregate capital and its
        aggregate Markov state. See calc_prices_from_K.

        Parameters
        ----------
        AggK : float
            Aggregate capital this period: last period's aggregate saving.
        MrkvNow : int
            Binary indicator for bad (0) or good (1) macroeconomic state.

        Returns
        -------
        Mnow : float
            Aggregate market resources this period.
        """
        return self.calc_prices_from_K(AggK, MrkvNow)[2]

    def calc_AFunc_accuracy(self, tests=("r_squared", "den_haan")):
        """
        Measures how well the aggregate saving rule describes the economy's
        simulated history after T_discard, by two tests, both by default.

        "r_squared" gives the measures of fit Krusell and Smith (1998) report: by
        aggregate state, the R^2 and the standard error of a regression fitted to
        the history. It fits two forms: HARK's, log A_t on log M_t, and theirs, log
        K_{t+1} on log K_t, whose coefficients can be set beside those in the paper.
        Each prediction starts from that period's simulated value, so one period's
        error never carries into the next, and an R^2 near one does not show that
        the rule is accurate (Den Haan 2010).

        "den_haan" is the dynamic test of Den Haan (2010), the more modern and the
        more demanding of the two. It iterates the economy's saving rule from the
        start of the kept history, with only the history of aggregate states as
        input: each period's M comes from the rule's own prediction of the last
        period's saving, not from the simulation. Its errors against the simulated
        saving can build up over the whole history. It reports the largest and the
        mean.

        The history is the one the last loop of solve() simulated, under the rule
        before the last update; once solve() has converged, the two rules differ
        by less than tolerance. Where solve() stopped without converging, the
        dynamic test warns that they differ by more.

        T_discard must be at least one: the first prediction starts from the
        period before the kept history.

        Parameters
        ----------
        tests : tuple of str, or str
            The tests to run: "r_squared", "den_haan", or both (the default).

        Returns
        -------
        accuracy : dict
            Keyed by test. accuracy["r_squared"] holds "A_on_M" and "K_on_K", one
            for each form, each a dict of lists indexed by aggregate state (as
            intercept_prev is): "intercept", "slope", "r_squared" and "std_error"
            (in percent). accuracy["den_haan"] holds "max_error" and "mean_error",
            the absolute errors of the rule's predictions of aggregate saving, in
            percent.
        """
        if isinstance(tests, str):
            tests = (tests,)
        known = ("r_squared", "den_haan")
        unknown = [test for test in tests if test not in known]
        if unknown:
            raise ValueError(
                f"Unknown accuracy test(s) {unknown}; the tests are {list(known)}."
            )
        history = getattr(self, "history", {})
        T = len(history.get("Mnow", []))
        T0 = self.T_discard
        if T0 < 1:
            raise ValueError(
                "calc_AFunc_accuracy needs a T_discard of at least 1, not "
                f"{T0}: its first prediction starts from the period before the "
                "kept history."
            )
        if T < T0 + 3:
            raise ValueError(
                "calc_AFunc_accuracy needs a simulated history longer than "
                "T_discard: call solve() first."
            )

        # The pairs that calc_AFunc regresses: saving at the end of period t,
        # recorded as Aprev[t+1], on market resources Mnow[t] in state Mrkv[t]
        Mnow = np.asarray(history["Mnow"], dtype=float)
        Aprev = np.asarray(history["Aprev"], dtype=float)
        Mrkv = np.asarray(self.MrkvNow_hist[:T], dtype=int)
        logM = np.log(Mnow[T0 - 1 : T - 1])
        logK = np.log(Aprev[T0 - 1 : T - 1])
        logA = np.log(Aprev[T0:T])
        state = Mrkv[T0 - 1 : T - 1]
        StateCount = len(self.intercept_prev)

        accuracy = {}
        if "r_squared" in tests:
            for form, x in (("A_on_M", logM), ("K_on_K", logK)):
                stats_by_state = {
                    "intercept": [],
                    "slope": [],
                    "r_squared": [],
                    "std_error": [],
                }
                for i in range(StateCount):
                    these = state == i
                    fit = stats.linregress(x[these], logA[these])
                    resid = logA[these] - (fit.intercept + fit.slope * x[these])
                    std_error = np.sqrt(np.sum(resid**2) / (resid.size - 2))
                    stats_by_state["intercept"].append(float(fit.intercept))
                    stats_by_state["slope"].append(float(fit.slope))
                    stats_by_state["r_squared"].append(float(fit.rvalue**2))
                    stats_by_state["std_error"].append(float(100.0 * std_error))
                accuracy.setdefault("r_squared", {})[form] = stats_by_state

        if "den_haan" in tests:
            # NaN after a single loop, whose one update is not converged either
            distance = getattr(self, "dynamics_distance", 0.0)
            if not distance < self.tolerance:
                warn(
                    "solve() stopped before the saving rule converged (its "
                    f"dynamics_distance is {distance}, and the tolerance "
                    f"{self.tolerance}), so the dynamic test compares the last "
                    "rule with a history simulated under the rule before it."
                )
            rule = [
                AggregateSavingRule(self.intercept_prev[i], self.slope_prev[i])
                for i in range(StateCount)
            ]
            errors = np.empty(T - T0)
            Mhat = Mnow[T0 - 1]
            for j, t in enumerate(range(T0 - 1, T - 1)):
                Ahat = rule[Mrkv[t]](Mhat)
                errors[j] = np.log(Ahat) - logA[j]
                Mhat = self.calc_M_from_K(Ahat, Mrkv[t + 1])
            errors = 100.0 * np.abs(errors)
            accuracy["den_haan"] = {
                "max_error": float(np.max(errors)),
                "mean_error": float(np.mean(errors)),
            }

        if self.verbose:
            lines = [
                f"The aggregate saving rule against the {T - T0} simulated "
                "periods after T_discard:"
            ]
            if "r_squared" in accuracy:
                lines.append(
                    "  Regressions, with the fit Krusell and Smith (1998) report:"
                )
                for form, y, x in (("A_on_M", "A", "M"), ("K_on_K", "K'", "K")):
                    f = accuracy["r_squared"][form]
                    for i in range(StateCount):
                        name = ("bad", "good")[i] if StateCount == 2 else str(i)
                        lines.append(
                            f"    {name} state: log {y} = {f['intercept'][i]:.5f} + "
                            f"{f['slope'][i]:.5f} log {x}, R^2 = "
                            f"{f['r_squared'][i]:.7f}, standard error "
                            f"{f['std_error'][i]:.4f}%"
                        )
            if "den_haan" in accuracy:
                dh = accuracy["den_haan"]
                lines.append(
                    "  Dynamic test of Den Haan (2010), the more demanding: the "
                    f"largest error is {dh['max_error']:.4f}%, the mean "
                    f"{dh['mean_error']:.4f}%"
                )
            print("\n".join(lines))

        return accuracy

    def calc_wealth_distribution(self, interval=10):
        """
        Summarizes the distribution of wealth across agents in the economy's last
        simulated history: the one the last loop of solve() made, or a later call
        to make_history(). It takes the cross-section of the agents' assets every
        interval periods after T_discard, from the history of aNow that each agent
        type records. The shares and the Gini coefficient are averages over those
        cross-sections, which is how the table of the wealth distribution in
        Krusell and Smith (1998) gives its shape.

        Parameters
        ----------
        interval : int
            The number of periods between cross-sections, 10 by default.

        Returns
        -------
        wealth : dict
            "top1", "top5", "top10", "top20" and "top30": the shares of total
            wealth held by the richest 1, 5, 10, 20 and 30 percent of agents, the
            columns of Krusell and Smith's table; "bottom20": the share of the
            poorest 20 percent; "gini": the Gini coefficient; each averaged over
            the cross-sections. "richest_median" and "richest_max": the largest
            holding in a period, in the median period after T_discard and at
            most. "cross_sections": how many were averaged.
        """
        T = len(getattr(self, "history", {}).get("Mnow", []))
        T0 = self.T_discard
        if T <= T0:
            raise ValueError(
                "calc_wealth_distribution needs a simulated history longer than "
                "T_discard: call solve() first."
            )
        if any("aNow" not in agent.history for agent in self.agents):
            raise ValueError(
                "calc_wealth_distribution needs the agents' history of aNow: keep "
                '"aNow" in the track_vars of each agent type.'
            )
        # Each agent type's assets, by period after T_discard and agent
        panels = [agent.history["aNow"][T0:T] for agent in self.agents]
        richest = np.max([np.max(panel, axis=1) for panel in panels], axis=0)

        lorenz_at = [0.20, 0.70, 0.80, 0.90, 0.95, 0.99]
        sections = []
        for these in zip(*[panel[::interval] for panel in panels]):
            aNow = np.concatenate(these)
            lorenz = get_lorenz_shares(aNow, percentiles=lorenz_at)
            sections.append(
                [
                    1.0 - lorenz[5],
                    1.0 - lorenz[4],
                    1.0 - lorenz[3],
                    1.0 - lorenz[2],
                    1.0 - lorenz[1],
                    lorenz[0],
                    get_gini(aNow),
                ]
            )
        means = np.mean(np.array(sections), axis=0)
        keys = ["top1", "top5", "top10", "top20", "top30", "bottom20", "gini"]
        wealth = {key: float(value) for key, value in zip(keys, means)}
        wealth["richest_median"] = float(np.median(richest))
        wealth["richest_max"] = float(np.max(richest))
        wealth["cross_sections"] = len(sections)

        if self.verbose:
            tops = ", ".join(
                f"{100.0 * wealth[key]:.2f}%"
                for key in ("top1", "top5", "top10", "top20", "top30")
            )
            lines = [
                f"The wealth distribution, averaged over {len(sections)} "
                "cross-sections after T_discard:",
                f"  share held by the richest 1, 5, 10, 20 and 30 percent: {tops}",
                "  share held by the poorest 20 percent: "
                f"{100.0 * wealth['bottom20']:.2f}%",
                f"  Gini coefficient: {wealth['gini']:.4f}",
                "  the richest agent's holding: "
                f"{wealth['richest_median']:.1f} in the median period, "
                f"{wealth['richest_max']:.1f} at most",
            ]
            print("\n".join(lines))

        return wealth


class AggregateSavingRule(MetricObject):
    """
    A class to represent agent beliefs about aggregate saving at the end of this period (AaggNow) as
    a function of (normalized) aggregate market resources at the beginning of the period (MaggNow).

    Parameters
    ----------
    intercept : float
        Intercept of the log-linear capital evolution rule.
    slope : float
        Slope of the log-linear capital evolution rule.
    """

    def __init__(self, intercept, slope):
        self.intercept = intercept
        self.slope = slope
        self.distance_criteria = ["slope", "intercept"]

    def __call__(self, Mnow):
        """
        Evaluates aggregate savings as a function of the aggregate market resources this period.

        Parameters
        ----------
        Mnow : float
            Aggregate market resources this period.

        Returns
        -------
        Aagg : Expected aggregate savings this period.
        """
        Aagg = np.exp(self.intercept + self.slope * np.log(Mnow))
        return Aagg


class AggShocksDynamicRule(MetricObject):
    """
    Just a container class for passing the dynamic rule in the aggregate shocks model to agents.

    Parameters
    ----------
    AFunc : CapitalEvoRule
        Aggregate savings as a function of aggregate market resources.
    """

    def __init__(self, AFunc):
        self.AFunc = AFunc
        self.distance_criteria = ["AFunc"]
