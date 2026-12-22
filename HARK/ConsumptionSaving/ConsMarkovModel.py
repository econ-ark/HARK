"""
Classes to solve and simulate consumption-savings model with a discrete, exogenous,
stochastic Markov state.  The only solver here extends ConsIndShockModel to
include a Markov state; the interest factor, permanent growth factor, and income
distribution can vary with the discrete state.
"""

import warnings

import numpy as np

from HARK import AgentType, NullFunc
from HARK.Calibration.Income.IncomeProcesses import (
    construct_markov_lognormal_income_process_unemployment,
    get_PermShkDstn_from_IncShkDstn_markov,
    get_TranShkDstn_from_IncShkDstn_markov,
)
from HARK.ConsumptionSaving.ConsIndShockModel import (
    ConsumerSolution,
    IndShockConsumerType,
    calc_aNrm_grid,
    calc_boro_const_nat_from_infima,
    check_employed_floor,
    find_kink,
    make_basic_CRRA_solution_terminal,
    make_lognormal_kNrm_init_dstn,
    make_lognormal_pLvl_init_dstn,
    warn_if_shuffle_voids_base_draw_cache,
)
from HARK.distributions import (
    cdf_invert,
    MarkovProcess,
    Uniform,
    expected,
    DiscreteDistribution,
    employed_atoms,
    restrict_to_atoms,
)
from HARK.interpolation import (
    CubicInterp,
    LinearInterp,
    LowerEnvelope,
    IndexedInterp,
    MargMargValueFuncCRRA,
    MargValueFuncCRRA,
    ValueFuncCRRA,
)
from HARK.rewards import (
    UtilityFuncCRRA,
    CRRAutility,
    CRRAutility_inv,
    CRRAutility_invP,
    CRRAutilityP,
    CRRAutilityP_inv,
    CRRAutilityP_invP,
    CRRAutilityPP,
)
from HARK.stationary import KnotProblem
from HARK.utilities import make_assets_grid

__all__ = ["MarkovConsumerType"]

utility = CRRAutility
utilityP = CRRAutilityP
utilityPP = CRRAutilityPP
utilityP_inv = CRRAutilityP_inv
utility_invP = CRRAutility_invP
utility_inv = CRRAutility_inv
utilityP_invP = CRRAutilityP_invP


def resolve_balanced_sort_key(agent):
    """The pLvl array to systematically sample Markov transitions by, or None.

    ``None`` means draw unbalanced, and covers two cases: ``balanced_transitions``
    is off, or it is on but the agent has no ``pLvl`` to sort by.  The second
    warns rather than raising.  Falling back to an unbalanced shuffle still
    simulates the right model, it just keeps the sampling noise that
    ``balanced_transitions`` exists to remove, so refusing to run would be a
    harsher response than the situation calls for.

    Reads ``state_prev``, never ``state_now``.  Every caller runs inside
    ``get_shocks``, which ``_sim_period_prologue`` invokes *after* blanking
    each ndarray in ``state_now``.  Sorting on ``state_now["pLvl"]`` there
    sorts by a blank, so finding the key present in ``state_now`` is not
    evidence that its contents mean anything.

    The blank is ``nan`` since issue #1809; it was ``np.empty`` before, and
    the earlier wording of this note leaned on that -- uninitialized memory
    neither raises nor produces NaN, so the mistake was invisible.  A ``nan``
    blank does propagate, which makes this easier to catch but no less wrong,
    so the rule is unchanged.

    Do not substitute ``aNrm`` or wealth for ``pLvl`` here.  That creates a
    feedback loop in which low-wealth agents are repeatedly selected for
    adverse transitions and get trapped there.

    Parameters
    ----------
    agent : AgentType
        The agent whose ``balanced_transitions`` flag and ``state_prev`` are
        consulted.

    Returns
    -------
    np.ndarray or None
        The full per-agent ``pLvl`` array; callers index it with their own
        cell mask.  ``None`` to draw unbalanced.
    """
    if not getattr(agent, "balanced_transitions", False):
        return None
    pLvl_prev = getattr(agent, "state_prev", {}).get("pLvl")
    if pLvl_prev is None:
        warnings.warn(
            "balanced_transitions=True, but state_prev has no 'pLvl' to sort "
            f"on for {type(agent).__name__}; Markov transitions fall back to "
            "unbalanced shuffling. Set balanced_transitions=False to silence "
            "this, or use an agent type that tracks pLvl.",
            RuntimeWarning,
            stacklevel=3,
        )
    return pLvl_prev


###############################################################################

# Define some functions that can be used as constructors for MrkvArray


def make_simple_binary_markov(T_cycle, Mrkv_p11, Mrkv_p22):
    """
    Make a list of very simple Markov arrays between two binary states by specifying
    diagonal elements in each period (probability of remaining in that state).

    Parameters
    ----------
    T_cycle : int
        Number of non-terminal periods in this instance's sequential problem.
    Mrkv_p11 : [float]
        List or array of probabilities of remaining in the first state between periods.
    Mrkv_p22 : [float]
        List or array of probabilities of remaining in the second state between periods.

    Returns
    -------
    MrkvArray : [np.array]
        List of 2x2 Markov transition arrays, one for each non-terminal period.
    """
    p11 = np.array(Mrkv_p11)
    p22 = np.array(Mrkv_p22)

    if len(p11) != T_cycle or len(p22) != T_cycle:
        raise ValueError("Length of p11 and p22 probabilities must equal T_cycle!")
    if np.any(p11 > 1.0) or np.any(p22 > 1.0):
        raise ValueError("The p11 and p22 probabilities must not exceed 1!")
    if np.any(p11 < 0.0) or np.any(p22 < 0.0):
        raise ValueError("The p11 and p22 probabilities must not be less than 0!")

    MrkvArray = [
        np.array([[p11[t], 1.0 - p11[t]], [1.0 - p22[t], p22[t]]])
        for t in range(T_cycle)
    ]
    return MrkvArray


def make_ratchet_markov(T_cycle, Mrkv_ratchet_probs):
    """
    Make a list of "ratchet-style" Markov transition arrays, in which transitions
    are strictly *one way* and only by one step. Each element of the ratchet_probs
    list is a size-N vector giving the probability of progressing from state i to
    state to state i+1 in that period; progress from the topmost state reverts the
    agent to the 0th state. Set ratchet_probs[t][-1] to zero to make absorbing state.

    Parameters
    ----------
    T_cycle : int
        Number of non-terminal periods in this instance's sequential problem.
    Mrkv_ratchet_probs : [np.array]
        List of vectors of "ratchet probabilities" for each period.

    Returns
    -------
    MrkvArray : [np.array]
        List of NxN Markov transition arrays, one for each non-terminal period.
    """
    if len(Mrkv_ratchet_probs) != T_cycle:
        raise ValueError("Length of Mrkv_ratchet_probs must equal T_cycle!")

    N = Mrkv_ratchet_probs[0].size  # number of discrete states
    StateCount = np.array([Mrkv_ratchet_probs[t].size for t in range(T_cycle)])
    if np.any(StateCount != N):
        raise ValueError(
            "All periods of the problem must have the same number of discrete states!"
        )

    MrkvArray = []
    for t in range(T_cycle):
        if np.any(Mrkv_ratchet_probs[t] > 1.0):
            raise ValueError("Ratchet probabilities cannot exceed 1!")
        if np.any(Mrkv_ratchet_probs[t] < 0.0):
            raise ValueError("Ratchet probabilities cannot be below 0!")

        MrkvArray_t = np.zeros((N, N))
        for i in range(N):
            p_go = Mrkv_ratchet_probs[t][i]
            p_stay = 1.0 - p_go
            if i < (N - 1):
                i_next = i + 1
            else:
                i_next = 0
            MrkvArray_t[i, i] = p_stay
            MrkvArray_t[i, i_next] = p_go

        MrkvArray.append(MrkvArray_t)

    return MrkvArray


def make_MrkvInitDstn(MrkvPrbsInit, RNG):
    """
    The constructor function for MrkvInitDstn, the distribution of Markov states
    at model birth.

    Parameters
    ----------
    MrkvPrbsInit : np.array
        Stochastic vector specifying the distribution of initial discrete states.
    RNG : np.random.RandomState
        Agent's internal random number generator.

    Returns
    -------
    MrkvInitDstn : DiscreteDistribution
        Distribution from which discrete states at birth can be drawn.
    """
    seed = RNG.integers(0, 2**31 - 1)
    vals = np.arange(MrkvPrbsInit.size, dtype=int)
    MrkvInitDstn = DiscreteDistribution(pmv=MrkvPrbsInit, atoms=vals, seed=seed)
    return MrkvInitDstn


###############################################################################


def make_markov_solution_terminal(CRRA, MrkvArray):
    """
    Make the terminal period solution for a consumption-saving model with a discrete
    Markov state. Simply makes a basic terminal solution for IndShockConsumerType
    and then replicates the attributes N times for the N states in the terminal period.

    Parameters
    ----------
    CRRA : float
        Coefficient of relative risk aversion.
    MrkvArray : [np.array]
        List of Markov transition probabilities arrays. Only used to find the
        number of discrete states in the terminal period.

    Returns
    -------
    solution_terminal : ConsumerSolution
        Terminal period solution to the Markov consumption-saving problem.
    """
    solution_terminal_basic = make_basic_CRRA_solution_terminal(CRRA)
    StateCount_T = MrkvArray[-1].shape[1]
    N = StateCount_T  # for shorter typing

    # Make replicated terminal period solution: consume all resources, no human wealth, minimum m is 0
    solution_terminal = ConsumerSolution(
        cFunc=N * [solution_terminal_basic.cFunc],
        vFunc=N * [solution_terminal_basic.vFunc],
        vPfunc=N * [solution_terminal_basic.vPfunc],
        vPPfunc=N * [solution_terminal_basic.vPPfunc],
        mNrmMin=np.zeros(N),
        hNrm=np.zeros(N),
        MPCmin=np.ones(N),
        MPCmax=np.ones(N),
    )
    solution_terminal.cFuncX = IndexedInterp(solution_terminal.cFunc)
    return solution_terminal


def solve_one_period_ConsMarkov(
    solution_next,
    IncShkDstn,
    LivPrb,
    DiscFac,
    CRRA,
    Rfree,
    PermGroFac,
    MrkvArray,
    BoroCnstArt,
    aXtraGrid,
    vFuncBool,
    CubicBool,
):
    """
    Solves a single period consumption-saving problem with risky income and
    stochastic transitions between discrete states, in a Markov fashion.  Has
    identical inputs as the ConsIndShock, except for a discrete Markov transition
    rule MrkvArray.  Markov states can differ in their interest factor, permanent
    growth factor, and income distribution, so the inputs Rfree, PermGroFac, and
    IncShkDstn are lists specifying those values in each (succeeding) Markov state.

    Parameters
    ----------
    solution_next : ConsumerSolution
        The solution to next period's one period problem.
    IncShkDstn : [distribution.Distribution]
        A length N list of income distributions in each succeeding Markov state.
        Each income distribution is a discrete approximation to the income process
        at the beginning of the succeeding period.
    LivPrb : [float]
        Survival probability; likelihood of being alive at the beginning of the
        succeeding period conditional on the current state.
    DiscFac : float
        Intertemporal discount factor for future utility.
    CRRA : float
        Coefficient of relative risk aversion.
    Rfree : [float]
        Risk free interest factor on end-of-period assets for each Markov
        state in the succeeding period.
    PermGroGac : [float]
        Expected permanent income growth factor at the end of this period
        for each Markov state in the succeeding period.
    MrkvArray : numpy.array
        An NxN array representing a Markov transition matrix between discrete
        states.  The i,j-th element of MrkvArray is the probability of
        moving from state i in period t to state j in period t+1.
    BoroCnstArt: float or None
        Borrowing constraint for the minimum allowable assets to end the
        period with.  If it is less than the natural borrowing constraint,
        then it is irrelevant; BoroCnstArt=None indicates no artificial bor-
        rowing constraint.
    aXtraGrid: np.array
        Array of "extra" end-of-period asset values-- assets above the
        absolute minimum acceptable level.
    vFuncBool: boolean
        An indicator for whether the value function should be computed and
        included in the reported solution.
    CubicBool: boolean
        An indicator for whether the solver should use cubic or linear inter-
        polation.

    Returns
    -------
    solution : ConsumerSolution
        The solution to the single period consumption-saving problem. Includes
        a consumption function cFunc (using cubic or linear splines), a marg-
        inal value function vPfunc, a minimum acceptable level of normalized
        market resources mNrmMin, normalized human wealth hNrm, and bounding
        MPCs MPCmin and MPCmax.  It might also have a value function vFunc
        and marginal marginal value function vPPfunc.  All of these attributes
        are lists or arrays, with elements corresponding to the current
        Markov state.  E.g. solution.cFunc[0] is the consumption function
        when in the i=0 Markov state this period.
    """
    # Relabel the inputs that vary across Markov states
    IncShkDstn_list = IncShkDstn
    Rfree_list = np.array(Rfree)
    LivPrb_list = np.array(LivPrb)
    PermGroFac_list = np.array(PermGroFac)
    StateCountNow = MrkvArray.shape[0]
    StateCountNext = MrkvArray.shape[1]

    # Define the utility function
    uFunc = UtilityFuncCRRA(CRRA)

    # Initialize the natural borrowing constraint when entering each succeeding state
    BoroCnstNat_temp = np.zeros(StateCountNext) + np.nan
    BoroCnstInf_temp = np.zeros(StateCountNext) + np.nan

    # Find the natural borrowing constraint conditional on next period's state:
    # the atoms' own limit, and the limit from the shock laws' infima
    # (calc_boro_const_nat_from_infima), which is never below it and allows no
    # borrowing where an infimum is zero. Where a distribution records no infima
    # the atoms' limit stands.
    for j in range(StateCountNext):
        PermShkMinNext = np.min(IncShkDstn_list[j].atoms[0])
        TranShkMinNext = np.min(IncShkDstn_list[j].atoms[1])
        BoroCnstNat_temp[j] = (
            (solution_next.mNrmMin[j] - TranShkMinNext)
            * (PermGroFac_list[j] * PermShkMinNext)
            / Rfree_list[j]
        )
        BoroCnstInf_j = calc_boro_const_nat_from_infima(
            solution_next.mNrmMin[j],
            IncShkDstn_list[j],
            Rfree_list[j],
            PermGroFac_list[j],
        )
        BoroCnstInf_temp[j] = (
            BoroCnstNat_temp[j] if BoroCnstInf_j is None else BoroCnstInf_j
        )

    # Initialize the natural borrowing constraint and minimum value of mNrm for
    # *this* period's Markov states, as well as a "dependency table"
    BoroCnstNat_list = np.zeros(StateCountNow) + np.nan
    mNrmMin_list = np.zeros(StateCountNow) + np.nan
    BoroCnstDependency = np.zeros((StateCountNow, StateCountNext)) + np.nan

    # The natural borrowing constraint in each current state is the *highest*
    # among next-state-conditional natural borrowing constraints that could
    # occur from this current state.
    for i in range(StateCountNow):
        possible_next_states = MrkvArray[i, :] > 0
        BoroCnstNat_list[i] = np.max(BoroCnstNat_temp[possible_next_states])

        # Explicitly handle the "None" case:
        if BoroCnstArt is None:
            mNrmMin_list[i] = BoroCnstNat_list[i]
        else:
            mNrmMin_list[i] = np.max([BoroCnstNat_list[i], BoroCnstArt])
        # The infima's limit, where it is above the atoms', is imposed as an
        # artificial constraint is, as in IndShock's solver: the atoms' limit
        # still anchors the unconstrained consumption function, where marginal
        # value is infinite.
        BoroCnstInf_i = np.max(BoroCnstInf_temp[possible_next_states])
        mNrmMin_list[i] = max(mNrmMin_list[i], BoroCnstInf_i)
        # Where this state's limit from the infima can bind, unemployment must be
        # the lowest income in the next states that set it. At that limit the
        # worst draw of any other leaves the consumer above its minimum.
        sets_limit = possible_next_states & (BoroCnstInf_temp == BoroCnstInf_i)
        for j in np.flatnonzero(sets_limit):
            check_employed_floor(IncShkDstn_list[j], BoroCnstArt, BoroCnstInf_i)
        BoroCnstDependency[i, :] = BoroCnstNat_list[i] == BoroCnstNat_temp
    # Also creates a Boolean array indicating whether the natural borrowing
    # constraint *could* be hit when transitioning from i to j.

    # Record expected income conditional on the next state, and probability of
    # getting the worst income shock in each succeeding period state
    Ex_IncNextAll = np.zeros(StateCountNext) + np.nan
    WorstIncPrbAll = np.zeros(StateCountNext) + np.nan
    for j in range(StateCountNext):
        ShkPrbsNext = IncShkDstn_list[j].pmv
        PermShkValsNext = IncShkDstn_list[j].atoms[0]
        TranShkValsNext = IncShkDstn_list[j].atoms[1]

        # Calculate the probability that we get the worst possible income draw
        IncNext = PermShkValsNext * TranShkValsNext
        WorstIncNext = np.min(PermShkValsNext) * np.min(TranShkValsNext)
        WorstIncPrbAll[j] = np.sum(ShkPrbsNext[IncNext == WorstIncNext])
        # WorstIncPrb is the "Weierstrass p" concept: the odds we get the WORST thing

        # Compute expected income next period
        Ex_IncNextAll[j] = np.dot(ShkPrbsNext, IncNext)

    def calc_BegOfPrd_next(j, aNrm):
        """
        Beginning-of-period marginal value of assets in next period's state j,
        and its marginal marginal value and value when they are needed, at each
        end-of-period asset value in aNrm. These are evaluated at the current
        states' own asset gridpoints rather than interpolated from a grid for
        state j, so the expectation over Markov states is exact at the gridpoints.
        """
        Rfree = Rfree_list[j]
        PermGroFac = PermGroFac_list[j]
        IncShkDstn = IncShkDstn_list[j]
        DiscFacEff = DiscFac  # survival probability LivPrb represents probability
        # from *current* state, so DiscFacEff is just DiscFac for now

        # Unpack next period's (marginal) value function
        vFuncNext = solution_next.vFunc[j]  # This is None when vFuncBool is False
        vPfuncNext = solution_next.vPfunc[j]
        vPPfuncNext = solution_next.vPPfunc[j]  # This is None when CubicBool is False

        # Define local functions for taking future expectations
        def calc_mNrmNext(S, a, R):
            return R / (PermGroFac * S["PermShk"]) * a + S["TranShk"]

        def calc_vNext(S, a, R):
            return (
                S["PermShk"] ** (1.0 - CRRA) * PermGroFac ** (1.0 - CRRA)
            ) * vFuncNext(calc_mNrmNext(S, a, R))

        def calc_vPnext(S, a, R):
            return S["PermShk"] ** (-CRRA) * vPfuncNext(calc_mNrmNext(S, a, R))

        def calc_vPPnext(S, a, R):
            return S["PermShk"] ** (-CRRA - 1.0) * vPPfuncNext(calc_mNrmNext(S, a, R))

        # Calculate beginning-of-period marginal value of assets at each gridpoint
        vPfacEff = DiscFacEff * Rfree * PermGroFac ** (-CRRA)
        BegOfPrd_vP = vPfacEff * expected(calc_vPnext, IncShkDstn, args=(aNrm, Rfree))

        # Calculate beginning-of-period marginal marginal value of assets, if needed
        BegOfPrd_vPP = None
        if CubicBool:
            vPPfacEff = DiscFacEff * Rfree * Rfree * PermGroFac ** (-CRRA - 1.0)
            BegOfPrd_vPP = vPPfacEff * expected(
                calc_vPPnext, IncShkDstn, args=(aNrm, Rfree)
            )

        # Calculate beginning-of-period value, if needed
        BegOfPrd_v = None
        if vFuncBool:
            BegOfPrd_v = DiscFacEff * expected(
                calc_vNext, IncShkDstn, args=(aNrm, Rfree)
            )
        return BegOfPrd_vP, BegOfPrd_vPP, BegOfPrd_v

    # Each current state's end-of-period assets grid, as IndShock's solvers build
    # it: from a binding artificial constraint, the constraint itself the first
    # point, or else above the natural one (calc_aNrm_grid gives the reasons)
    ArtCnstBinds = BoroCnstNat_list < mNrmMin_list
    aNrmGrid_list = [
        calc_aNrm_grid(aXtraGrid, BoroCnstNat_list[i], mNrmMin_list[i])
        for i in range(StateCountNow)
    ]

    # Take expectations over Markov transitions to get end-of-period marginal
    # value (and marginal marginal value, and value) conditional on *this*
    # period's Markov state, at its own gridpoints. Current states whose grids
    # are the same share one pass.
    possible_transitions = MrkvArray > 0
    grid_keys = [
        (aNrmGrid_list[i][0], bool(ArtCnstBinds[i])) for i in range(StateCountNow)
    ]
    EndOfPrd_vP = [None] * StateCountNow
    EndOfPrd_vPP = [None] * StateCountNow
    EndOfPrd_v = [None] * StateCountNow
    for key in dict.fromkeys(grid_keys):
        # Get the states for which this grid applies, and the grid
        which_states = np.array([grid_key == key for grid_key in grid_keys])
        aNrmNow = aNrmGrid_list[int(np.argmax(which_states))]

        # Make arrays to hold successor period's beginning-of-period (marginal)
        # marginal value, and value, if we transition to it
        BegOfPrd_vPnext = np.zeros((StateCountNext, aNrmNow.size))
        BegOfPrd_vPPnext = np.zeros((StateCountNext, aNrmNow.size))
        BegOfPrd_vnext = np.zeros((StateCountNext, aNrmNow.size))

        # Loop through future Markov states and fill in those values, but only
        # look at future states that can actually be reached from our current
        # set of states (for this grid)
        for j in range(StateCountNext):
            if not np.any(np.logical_and(possible_transitions[:, j], which_states)):
                continue
            vP_j, vPP_j, v_j = calc_BegOfPrd_next(j, aNrmNow)
            BegOfPrd_vPnext[j, :] = vP_j
            if CubicBool:
                BegOfPrd_vPPnext[j, :] = vPP_j
            if vFuncBool:
                BegOfPrd_vnext[j, :] = v_j

        # Weight conditional marginal values by transition probabilities to get
        # unconditional marginal (marginal) value at each gridpoint, and scale
        # by survival probability from each current state
        EndOfPrd_vP_temp = np.dot(MrkvArray, BegOfPrd_vPnext)
        if CubicBool:
            EndOfPrd_vPP_temp = np.dot(MrkvArray, BegOfPrd_vPPnext)
        if vFuncBool:
            EndOfPrd_v_temp = np.dot(MrkvArray, BegOfPrd_vnext)
        for i in np.flatnonzero(which_states):
            EndOfPrd_vP[i] = LivPrb_list[i] * EndOfPrd_vP_temp[i, :]
            if CubicBool:
                EndOfPrd_vPP[i] = LivPrb_list[i] * EndOfPrd_vPP_temp[i, :]
            if vFuncBool:
                EndOfPrd_v[i] = LivPrb_list[i] * EndOfPrd_v_temp[i, :]

    # Calculate the bounding MPCs and PDV of human wealth for each state

    # Calculate probability of getting the "worst" income shock and transition
    # from each current state
    WorstIncPrb_array = BoroCnstDependency * np.tile(
        np.reshape(WorstIncPrbAll, (1, StateCountNext)), (StateCountNow, 1)
    )
    temp_array = MrkvArray * WorstIncPrb_array
    WorstIncPrbNow = np.sum(temp_array, axis=1)

    # Calculate expectation of upper bound of next period's MPC
    Ex_MPCmaxNext = (
        np.dot(temp_array, Rfree_list ** (1.0 - CRRA) * solution_next.MPCmax ** (-CRRA))
        / WorstIncPrbNow
    ) ** (-1.0 / CRRA)

    # Calculate limiting upper bound of MPC this period for each Markov state
    DiscFacEff_temp = DiscFac * LivPrb_list
    MPCmaxNow = 1.0 / (
        1.0 + ((DiscFacEff_temp * WorstIncPrbNow) ** (1.0 / CRRA)) / Ex_MPCmaxNext
    )
    MPCmaxEff = MPCmaxNow
    MPCmaxEff[BoroCnstNat_list < mNrmMin_list] = 1.0

    # Calculate the current Markov-state-conditional PDV of human wealth, accounting
    # for risky returns and risk aversion. Each future state is weighted by
    # MPCmin**(-CRRA), as in the MPCmin recursion below.
    hNrmPlusIncNext = Ex_IncNextAll + solution_next.hNrm
    MPCminWeight = solution_next.MPCmin ** (-CRRA)
    R_adj = np.dot(MrkvArray, MPCminWeight * Rfree_list ** (1.0 - CRRA))
    hNrmNow = (
        np.dot(
            MrkvArray,
            MPCminWeight * (PermGroFac_list / Rfree_list**CRRA) * hNrmPlusIncNext,
        )
        / R_adj
    )

    # Calculate the lower bound on MPC as m gets arbitrarily large
    temp = (
        DiscFacEff_temp
        * np.dot(
            MrkvArray, solution_next.MPCmin ** (-CRRA) * Rfree_list ** (1.0 - CRRA)
        )
    ) ** (1.0 / CRRA)
    MPCminNow = 1.0 / (1.0 + temp)

    # Find consumption and market resources corresponding to each end-of-period
    # assets point for each state (and add an additional point at the lower bound)
    cNrmNow = []
    mNrmNow = []
    MPCnow = []
    for i in range(StateCountNow):
        cNrm_i = uFunc.derinv(EndOfPrd_vP[i], order=(1, 0))
        mNrm_i = cNrm_i + aNrmGrid_list[i]  # Endogenous mNrm gridpoints
        # The unconstrained consumption function starts at the natural borrowing
        # constraint, below the first endogenous gridpoint, whether or not an
        # artificial constraint binds; the lower envelope below applies the
        # latter. Where the grid starts at the artificial constraint, the kink is
        # a node of this function, which is smooth there with a single slope, so
        # no cubic Hermite node has to carry the kink's two slopes.
        cNrmNow.append(np.insert(cNrm_i, 0, 0.0))
        mNrmNow.append(np.insert(mNrm_i, 0, BoroCnstNat_list[i]))

        # Calculate the MPC at each market resource gridpoint (if desired)
        if CubicBool:
            dcda = EndOfPrd_vPP[i] / uFunc.der(cNrm_i, order=2)
            MPCnow.append(np.insert(dcda / (dcda + 1.0), 0, MPCmaxNow[i]))

    # Initialize an empty solution to which we'll add state-conditional solutions
    solution = ConsumerSolution()

    # Loop through each current period state and add its solution to the overall solution
    for i in range(StateCountNow):
        # Set current-Markov-state-conditional human wealth and MPC bounds
        hNrmNow_i = hNrmNow[i]
        MPCminNow_i = MPCminNow[i]
        mNrmMin_i = mNrmMin_list[i]

        # Construct the consumption function by combining the constrained and unconstrained portions
        cFuncNowCnst = LinearInterp(
            np.array([mNrmMin_list[i], mNrmMin_list[i] + 1.0]), np.array([0.0, 1.0])
        )
        if CubicBool:
            cFuncNowUnc = CubicInterp(
                mNrmNow[i],
                cNrmNow[i],
                MPCnow[i],
                MPCminNow_i * hNrmNow_i,
                MPCminNow_i,
            )
        else:
            cFuncNowUnc = LinearInterp(
                mNrmNow[i], cNrmNow[i], MPCminNow_i * hNrmNow_i, MPCminNow_i
            )
        # NaN below mNrmMin, as in IndShockConsumerType, rather than the
        # unconstrained function's value there
        cFuncNow = LowerEnvelope(cFuncNowUnc, cFuncNowCnst, nan_bool=False)

        # Make the marginal (marginal) value function
        vPfuncNow = MargValueFuncCRRA(cFuncNow, CRRA)
        if CubicBool:
            vPPfuncNow = MargMargValueFuncCRRA(cFuncNow, CRRA)
        else:
            vPPfuncNow = NullFunc()

        # Make the value function for this state if requested
        if vFuncBool:
            # Make state-conditional grids of market resources and consumption
            mNrm_for_vFunc = mNrmMin_i + aXtraGrid
            cNrm_for_vFunc = cFuncNow(mNrm_for_vFunc)
            aNrm_for_vFunc = mNrm_for_vFunc - cNrm_for_vFunc

            # Make the end-of-period value function from its values at this state's
            # end-of-period asset gridpoints, which are exact there, adding the
            # natural borrowing constraint as the lower bound
            EndOfPrd_vNvrs = uFunc.inv(EndOfPrd_v[i])
            EndOfPrd_vNvrsP = EndOfPrd_vP[i] * uFunc.derinv(EndOfPrd_v[i], order=(0, 1))
            EndOfPrd_vNvrs = np.insert(EndOfPrd_vNvrs, 0, 0.0)
            EndOfPrd_vNvrsP = np.insert(EndOfPrd_vNvrsP, 0, EndOfPrd_vNvrsP[0])
            aNrm_temp = np.insert(aNrmGrid_list[i], 0, BoroCnstNat_list[i])
            EndOfPrd_vFunc = ValueFuncCRRA(
                CubicInterp(aNrm_temp, EndOfPrd_vNvrs, EndOfPrd_vNvrsP), CRRA
            )

            # Calculate (normalized) value and marginal value at each gridpoint
            v_now = uFunc(cNrm_for_vFunc) + EndOfPrd_vFunc(aNrm_for_vFunc)
            vP_now = uFunc.der(cNrm_for_vFunc)

            # Make a "decurved" value function with the inverse utility function
            # value transformed through inverse utility
            vNvrs_now = uFunc.inv(v_now)
            vNvrsP_now = vP_now * uFunc.derinv(v_now, order=(0, 1))
            mNrm_temp = np.insert(mNrm_for_vFunc, 0, mNrmMin_i)  # add the lower bound
            vNvrs_now = np.insert(vNvrs_now, 0, 0.0)
            vNvrsP_now = np.insert(
                vNvrsP_now, 0, MPCmaxEff[i] ** (-CRRA / (1.0 - CRRA))
            )
            # Pseudo-inverse value approaches its limiting linear function above
            # the grid, as in solve_one_period_ConsIndShock
            MPCminNvrs = MPCminNow[i] ** (-CRRA / (1.0 - CRRA))
            vNvrsFuncNow = CubicInterp(
                mNrm_temp, vNvrs_now, vNvrsP_now, MPCminNvrs * hNrmNow_i, MPCminNvrs
            )

            # "Recurve" the decurved value function and add it to the list
            vFuncNow = ValueFuncCRRA(vNvrsFuncNow, CRRA)

        else:
            vFuncNow = NullFunc()

        # Make the current-Markov-state-conditional solution
        solution_cond = ConsumerSolution(
            cFunc=cFuncNow,
            vFunc=vFuncNow,
            vPfunc=vPfuncNow,
            vPPfunc=vPPfuncNow,
            mNrmMin=mNrmMin_i,
        )

        # Add the current-state-conditional solution to the overall period solution
        solution.append_solution(solution_cond)

    # Add the lower bounds of market resources, MPC limits, human resources,
    # and the value functions to the overall solution, then return it
    solution.mNrmMin = mNrmMin_list
    solution.hNrm = hNrmNow
    solution.MPCmin = MPCminNow
    solution.MPCmax = MPCmaxNow

    # Each state's kink, as IndShock's solvers read it (find_kink): where the
    # artificial constraint binds, the endogenous gridpoint of end-of-period assets
    # at the constraint, the consumption there and the MPC just above it; NaN in a
    # state where the natural constraint binds
    mNrmKink = np.full(StateCountNow, np.nan)
    cNrmKink = np.full(StateCountNow, np.nan)
    MPCaboveKink = np.full(StateCountNow, np.nan)
    for i in range(StateCountNow):
        mNrmKink[i], cNrmKink[i], MPCaboveKink[i] = find_kink(
            mNrmNow[i],
            cNrmNow[i],
            MPCnow[i] if CubicBool else None,
            BoroCnstNat_list[i],
            mNrmMin_list[i],
        )
    solution.mNrmKink = mNrmKink
    solution.cNrmKink = cNrmKink
    solution.MPCaboveKink = MPCaboveKink
    solution.cFuncX = IndexedInterp(solution.cFunc)
    return solution


solve_one_period_ConsMarkov.imposes_infimum_limit = True


####################################################################################################
####################################################################################################

# Make a dictionary of constructors for the markov consumption-saving model
markov_constructor_dict = {
    "IncShkDstn": construct_markov_lognormal_income_process_unemployment,
    "PermShkDstn": get_PermShkDstn_from_IncShkDstn_markov,
    "TranShkDstn": get_TranShkDstn_from_IncShkDstn_markov,
    "aXtraGrid": make_assets_grid,
    "MrkvArray": make_simple_binary_markov,
    "solution_terminal": make_markov_solution_terminal,
    "kNrmInitDstn": make_lognormal_kNrm_init_dstn,
    "pLvlInitDstn": make_lognormal_pLvl_init_dstn,
    "MrkvInitDstn": make_MrkvInitDstn,
}

# Make a dictionary with parameters for the default constructor for kNrmInitDstn
default_kNrmInitDstn_params = {
    "kLogInitMean": -12.0,  # Mean of log initial capital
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

# Default parameters to make aXtraGrid using make_assets_grid
default_aXtraGrid_params = {
    "aXtraMin": 0.001,  # Minimum end-of-period "assets above minimum" value
    "aXtraMax": 20,  # Maximum end-of-period "assets above minimum" value
    "aXtraNestFac": 3,  # Exponential nesting factor for aXtraGrid
    "aXtraCount": 48,  # Number of points in the grid of "assets above minimum"
    "aXtraExtra": None,  # Additional other values to add in grid (optional)
}

# Default parameters to make MrkvArray using make_simple_binary_markov
default_MrkvArray_params = {
    "Mrkv_p11": [0.9],  # Probability of remaining in binary state 1
    "Mrkv_p22": [0.4],  # Probability of remaining in binary state 2
}

# Make a dictionary to specify an idiosyncratic income shocks consumer type
init_indshk_markov = {
    # BASIC HARK PARAMETERS REQUIRED TO SOLVE THE MODEL
    "cycles": 1,  # Finite, non-cyclic model
    "T_cycle": 1,  # Number of periods in the cycle for this agent type
    "constructors": markov_constructor_dict,  # See dictionary above
    "markov_shuffle": False,  # Quota-exact Markov transitions when True (see get_markov_states)
    "balanced_transitions": False,  # With markov_shuffle: systematic sampling by pLvl
    "pseudo_terminal": False,  # Terminal period really does exist
    "global_markov": False,  # Whether the Markov state is shared across agents
    # PRIMITIVE RAW PARAMETERS REQUIRED TO SOLVE THE MODEL
    "CRRA": 2.0,  # Coefficient of relative risk aversion
    "Rfree": [np.array([1.03, 1.03])],  # Interest factor on retained assets
    "DiscFac": 0.96,  # Intertemporal discount factor
    "LivPrb": [np.array([0.98, 0.98])],  # Survival probability after each period
    "PermGroFac": [np.array([0.99, 1.03])],  # Permanent income growth factor
    "BoroCnstArt": 0.0,  # Artificial borrowing constraint
    "vFuncBool": False,  # Whether to calculate the value function during solution
    "CubicBool": False,  # Whether to use cubic spline interpolation when True
    "stationary_method": "iterate",  # How to solve when cycles=0: "iterate" (backward induction) or "anderson" (accelerated stationary solve)
    "stationary_options": {},  # Options of the stationary solve method (see HARK.stationary)
    # (Uses linear spline interpolation for cFunc when False)
    # PARAMETERS REQUIRED TO SIMULATE THE MODEL
    "AgentCount": 10000,  # Number of agents of this type
    "T_age": None,  # Age after which simulated agents are automatically killed
    "PermGroFacAgg": 1.0,  # Aggregate permanent income growth factor
    "MrkvPrbsInit": np.array([1.0, 0.0]),  # Initial distribution of discrete state
    # (The portion of PermGroFac attributable to aggregate productivity growth)
    "NewbornTransShk": False,  # Whether Newborns have transitory shock
    "NewbornPermShk": True,  # Whether newborns have a permanent shock (and growth)
    # ADDITIONAL OPTIONAL PARAMETERS
    "PerfMITShk": False,  # Do Perfect Foresight MIT Shock
    # (Forces Newborns to follow solution path of the agent they replaced if True)
    "neutral_measure": False,  # Whether to use permanent income neutral measure (see Harmenberg 2021)
    "init_shuffle": False,  # Exact-marginal initial-state draws when True (see sim_birth)
    "death_shuffle": False,  # Deterministic death counts when True (see sim_death)
    "income_shuffle": False,  # Exact per-period shock frequencies when True (see get_shocks)
}
init_indshk_markov.update(default_IncShkDstn_params)
init_indshk_markov.update(default_aXtraGrid_params)
init_indshk_markov.update(default_MrkvArray_params)
init_indshk_markov.update(default_kNrmInitDstn_params)
init_indshk_markov.update(default_pLvlInitDstn_params)


class ConsMarkovStationaryProblem(KnotProblem):
    """The stationary ConsMarkov policy as a fixed point of ``solve_one_period_ConsMarkov``.

    See :class:`HARK.stationary.KnotProblem`.  The iterate holds every
    discrete state's consumption at the asset nodes; the scalars are arrays
    over states, as the solver carries them.
    """

    def __init__(
        self,
        IncShkDstn,
        LivPrb,
        DiscFac,
        CRRA,
        Rfree,
        PermGroFac,
        MrkvArray,
        BoroCnstArt,
        aXtraGrid,
        CubicBool,
        seed_solution,
    ):
        self.args = (
            IncShkDstn,
            LivPrb,
            DiscFac,
            CRRA,
            Rfree,
            PermGroFac,
            MrkvArray,
            BoroCnstArt,
        )
        self.CRRA = CRRA
        super().__init__(aXtraGrid, CubicBool, seed_solution)

    def solve_one_period(self, solution_next, aXtraGrid, vFuncBool=False, cubic=None):
        cubic = self.cubic if cubic is None else cubic
        return solve_one_period_ConsMarkov(
            solution_next, *self.args, aXtraGrid, vFuncBool, cubic
        )

    def cFuncs(self, solution):
        return list(solution.cFunc)

    def vFuncs(self, solution):
        return list(solution.vFunc)

    def make_cFunc(self, m, c, mpc, state):
        MPCmin = self.scalars["MPCmin"][state]
        hNrm = self.scalars["hNrm"][state]
        mNrmMin = self.scalars["mNrmMin"][state]
        if mpc is None:
            cFuncUnc = LinearInterp(m, c, MPCmin * hNrm, MPCmin)
        else:
            cFuncUnc = CubicInterp(m, c, mpc, MPCmin * hNrm, MPCmin)
        cFuncCnst = LinearInterp(
            np.array([mNrmMin, mNrmMin + 1.0]), np.array([0.0, 1.0])
        )
        return LowerEnvelope(cFuncUnc, cFuncCnst)

    def make_vFunc(self, m, vNvrs, c_on_m, state):
        # As the solver builds it, which is as IndShockConsumerType's does: the
        # slope of the inverse value at the knots follows from the envelope
        # condition v'(m) = u'(c(m)) and the chain rule, and the inverse value
        # approaches its limiting linear function above the grid.
        uFunc = UtilityFuncCRRA(self.CRRA)
        vNvrsP = uFunc.der(c_on_m) * uFunc.derinv(uFunc(vNvrs), order=(0, 1))
        power = -self.CRRA / (1.0 - self.CRRA)
        MPCminNvrs = self.scalars["MPCmin"][state] ** power
        MPCmaxNvrs = self.scalars["MPCmax"][state] ** power
        vNvrsFunc = CubicInterp(
            np.insert(m, 0, self.scalars["mNrmMin"][state]),
            np.insert(vNvrs, 0, 0.0),
            np.insert(vNvrsP, 0, MPCmaxNvrs),
            MPCminNvrs * self.scalars["hNrm"][state],
            MPCminNvrs,
        )
        return ValueFuncCRRA(vNvrsFunc, self.CRRA)

    def make_continuation(self, cFuncs, vFuncs=None):
        return ConsumerSolution(
            cFunc=list(cFuncs),
            vFunc=[NullFunc() for _ in cFuncs] if vFuncs is None else list(vFuncs),
            vPfunc=[MargValueFuncCRRA(f, self.CRRA) for f in cFuncs],
            vPPfunc=[
                MargMargValueFuncCRRA(f, self.CRRA) if self.cubic else NullFunc()
                for f in cFuncs
            ],
        )


class MarkovConsumerType(IndShockConsumerType):
    """
    An agent in the Markov consumption-saving model.  His problem is defined by a sequence
    of income distributions, survival probabilities, discount factors, and permanent
    income growth rates, as well as time invariant values for risk aversion, the
    interest rate, the grid of end-of-period assets, and how he is borrowing constrained.
    """

    time_vary_ = IndShockConsumerType.time_vary_ + ["MrkvArray"]

    # Mrkv is both a shock and a state
    shock_vars_ = IndShockConsumerType.shock_vars_ + ["Mrkv"]
    state_vars = IndShockConsumerType.state_vars + ["Mrkv"]
    default_ = {
        "params": init_indshk_markov,
        "solver": solve_one_period_ConsMarkov,
        "model": "ConsMarkov.yaml",
        "track_vars": ["aNrm", "cNrm", "mNrm", "pLvl", "Mrkv"],
    }
    distributions = [
        "IncShkDstn",
        "PermShkDstn",
        "TranShkDstn",
        "kNrmInitDstn",
        "pLvlInitDstn",
        "MrkvInitDstn",
    ]

    def solve_stationary(self, verbose=False):
        """Solve the infinite-horizon problem for its stationary solution directly.

        As :meth:`IndShockConsumerType.solve_stationary`, with the problem posed
        as :class:`ConsMarkovStationaryProblem`, whose map is this model's own
        per-period solver.
        """
        if self.solve_one_period is not solve_one_period_ConsMarkov:
            solver = getattr(
                self.solve_one_period, "__name__", repr(self.solve_one_period)
            )
            raise NotImplementedError(
                "The stationary solve is implemented for the ConsMarkov problem; "
                f"{type(self).__name__} solves its periods with {solver}."
            )
        if self.T_cycle != 1:
            raise NotImplementedError(
                "The stationary solve requires a one-period cycle (T_cycle=1)."
            )
        problem = ConsMarkovStationaryProblem(
            self._first("IncShkDstn"),
            self._first("LivPrb"),
            self._first("DiscFac"),
            self.CRRA,
            self._first("Rfree"),
            self._first("PermGroFac"),
            self._first("MrkvArray"),
            self.BoroCnstArt,
            self.aXtraGrid,
            self.CubicBool,
            self.solution_terminal,
        )
        return self._solve_stationary_problem(problem, verbose)

    def check_markov_inputs(self):
        """
        Many parameters used by MarkovConsumerType are arrays.  Make sure those arrays are the
        right shape.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        StateCount = self.MrkvArray[0].shape[0]

        # Check that arrays are the right shape
        for t in range(self.T_cycle):
            if not isinstance(self.Rfree[t], np.ndarray) or self.Rfree[t].shape != (
                StateCount,
            ):
                raise ValueError(
                    "Rfree[t] not the right shape, it should be an array of Rfree of all the states."
                )

        # Check that arrays in lists are the right shape
        for MrkvArray_t in self.MrkvArray:
            if not isinstance(MrkvArray_t, np.ndarray) or MrkvArray_t.shape != (
                StateCount,
                StateCount,
            ):
                raise ValueError(
                    "MrkvArray not the right shape, it should be of the size states*states."
                )
        for LivPrb_t in self.LivPrb:
            if not isinstance(LivPrb_t, np.ndarray) or LivPrb_t.shape != (StateCount,):
                raise ValueError(
                    "Array in LivPrb is not the right shape, it should be an array of length equal to number of states"
                )
        for PermGroFac_t in self.PermGroFac:
            if not isinstance(PermGroFac_t, np.ndarray) or PermGroFac_t.shape != (
                StateCount,
            ):
                raise ValueError(
                    "Array in PermGroFac is not the right shape, it should be an array of length equal to number of states"
                )

        # Now check the income distribution.
        # Note IncShkDstn is (potentially) time-varying, so it is in time_vary.
        # Therefore it is a list, and each element of that list responds to the income distribution
        # at a particular point in time.
        for IncShkDstn_t in self.IncShkDstn:
            if not isinstance(IncShkDstn_t, list):
                raise TypeError(
                    "self.IncShkDstn is time varying and so must be a list"
                    + "of lists of Distributions, one per Markov State. Found "
                    + f"{self.IncShkDstn} instead"
                )
            elif len(IncShkDstn_t) != StateCount:
                raise ValueError(
                    "List in IncShkDstn is not the right length, it should be length equal to number of states"
                )

    def pre_solve(self):
        """
        Check to make sure that the inputs that are specific to MarkovConsumerType
        are of the right shape (if arrays) or length (if lists).

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        AgentType.pre_solve(self)
        self.check_markov_inputs()
        self.construct("solution_terminal")

    def initialize_sim(self):
        self.shocks["Mrkv"] = np.zeros(self.AgentCount, dtype=int)
        IndShockConsumerType.initialize_sim(self)

        # Need to initialize markov state to be the same for all agents
        if self.global_markov:
            base_draw = Uniform(seed=self.RNG.integers(0, 2**31 - 1)).draw(1)
            Cutoffs = np.cumsum(np.array(self.MrkvPrbsInit))
            self.shocks["Mrkv"] = np.ones(self.AgentCount) * np.searchsorted(
                Cutoffs, base_draw
            ).astype(int)
        self.shocks["Mrkv"] = self.shocks["Mrkv"].astype(int)

    def sim_death(self):
        """
        Determines which agents die this period and must be replaced.  Uses the sequence in LivPrb
        to determine survival probabilities for each agent.

        Parameters
        ----------
        None

        Returns
        -------
        which_agents : np.array(bool)
            Boolean array of size AgentCount indicating which agents die.
        """
        # Determine who dies
        LivPrb = np.array(self.LivPrb)[
            self.t_cycle - 1, self.shocks["Mrkv"]
        ]  # Time has already advanced, so look back one
        DiePrb = 1.0 - LivPrb
        if getattr(self, "death_shuffle", False):
            which_agents = self._sim_death_shuffled(DiePrb)
        else:
            DeathShks = Uniform(seed=self.RNG.integers(0, 2**31 - 1)).draw(
                N=self.AgentCount
            )
            which_agents = DeathShks < DiePrb
        if self.T_age is not None:  # Kill agents that have lived for too many periods
            too_old = self.t_age >= self.T_age
            which_agents = np.logical_or(which_agents, too_old)
        return which_agents

    def sim_birth(self, which_agents):
        """
        Makes new Markov consumer by drawing initial normalized assets, permanent income levels, and
        discrete states. Calls IndShockConsumerType.sim_birth, then draws from initial Markov distribution.

        Parameters
        ----------
        which_agents : np.array(Bool)
            Boolean array of size self.AgentCount indicating which agents should be "born".

        Returns
        -------
        None
        """
        # Get initial assets and permanent income
        IndShockConsumerType.sim_birth(self, which_agents)

        # Markov state is not changed if it is set at the global level
        if not self.global_markov:
            N = np.sum(which_agents)
            _kw = {"shuffle": True} if getattr(self, "init_shuffle", False) else {}
            MrkvInit = self.MrkvInitDstn.draw(N, **_kw)
            self.state_now["Mrkv"][which_agents] = MrkvInit
            # get_markov_states keeps newborns at their shocks["Mrkv"] value, so
            # the draw is written there too or MrkvPrbsInit never takes effect.
            self.shocks["Mrkv"][which_agents] = MrkvInit

    def get_markov_states(self):
        """
        Draw new Markov states for each agent in the simulated population, using
        the attribute MrkvArray to determine transition probabilities.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        # Don't change Markov state for those who were just born (unless global_markov)
        dont_change = self.t_age == 0
        if self.t_sim == 0:  # Respect initial distribution of Markov states
            dont_change[:] = True

        # Determine which agents are in which states right now
        MrkvPrev = self.shocks["Mrkv"]
        MrkvNow = np.zeros(self.AgentCount, dtype=int)

        # Resolved once rather than per period: the answer cannot change
        # inside the loop, and asking per period would emit one identical
        # warning per element of T_cycle when pLvl is missing.
        pLvl_prev = resolve_balanced_sort_key(self)

        # Agents with t_cycle == t are entering period t, so they move by
        # MrkvArray[t - 1], the matrix the solver used for t - 1 -> t (as
        # get_shocks reads IncShkDstn[t - 1]). At t == 0 the index wraps.
        for t in range(self.T_cycle):
            markov_process = MarkovProcess(
                self.MrkvArray[t - 1], seed=self.RNG.integers(0, 2**31 - 1)
            )
            right_age = self.t_cycle == t
            # Sorting by pLvl systematically samples the agents chosen for
            # each transition across the permanent income distribution
            # instead of clumping them.  See resolve_balanced_sort_key for
            # why the key is pLvl, and why it is read from state_prev.
            sort_key = None if pLvl_prev is None else pLvl_prev[right_age]
            MrkvNow[right_age] = markov_process.draw(
                MrkvPrev[right_age],
                shuffle=getattr(self, "markov_shuffle", False),
                sort_key=sort_key,
            )
        if not self.global_markov:
            MrkvNow[dont_change] = MrkvPrev[dont_change]

        self.shocks["Mrkv"] = MrkvNow.astype(int)

    def get_shocks(self):
        """
        Gets new Markov states and permanent and transitory income shocks for this period.  Samples
        from IncShkDstn for each period-state in the cycle.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        self.get_markov_states()
        MrkvNow = self.shocks["Mrkv"]

        # Now get income shocks for each consumer, by cycle-time and discrete state
        PermShkNow = np.zeros(self.AgentCount)  # Initialize shock arrays
        TranShkNow = np.zeros(self.AgentCount)
        _cache = getattr(self, "_cache_base_shock_draws", False)
        warn_if_shuffle_voids_base_draw_cache(self)
        base_draws_dict = {}
        for t in range(self.T_cycle):
            for j in range(self.MrkvArray[t].shape[0]):
                these = np.logical_and(t == self.t_cycle, j == MrkvNow)
                N = np.sum(these)
                if N > 0:
                    IncShkDstnNow = self.IncShkDstn[t - 1][
                        j
                    ]  # set current income distribution
                    PermGroFacNow = self.PermGroFac[t - 1][
                        j
                    ]  # and permanent growth factor

                    # Draw income shocks from the discrete distribution
                    if getattr(self, "income_shuffle", False):
                        ShockDraws = IncShkDstnNow.draw(N, shuffle=True)
                        PermShkNow[these] = ShockDraws[0] * PermGroFacNow
                        TranShkNow[these] = ShockDraws[1]
                    elif _cache:
                        # Same uniforms and inversion as draw_events:
                        # P-stream unchanged; draws recorded for the
                        # dual-measure Q-CDF inversion, keyed (t, j).
                        base_draws = IncShkDstnNow._rng.uniform(size=N)
                        base_draws_dict[(t, j)] = base_draws
                        EventDraws = cdf_invert(base_draws, IncShkDstnNow.pmv)
                        PermShkNow[these] = (
                            IncShkDstnNow.atoms[0][EventDraws] * PermGroFacNow
                        )
                        TranShkNow[these] = IncShkDstnNow.atoms[1][EventDraws]
                    else:
                        # Original RNG path, preserved bit-for-bit.
                        EventDraws = IncShkDstnNow.draw_events(N)
                        PermShkNow[these] = (
                            IncShkDstnNow.atoms[0][EventDraws] * PermGroFacNow
                        )  # permanent "shock" includes expected growth
                        TranShkNow[these] = IncShkDstnNow.atoms[1][EventDraws]

        # Fix shocks for newborns
        newborn = self.t_age == 0
        if np.any(newborn):
            for j in range(self.MrkvArray[0].shape[0]):
                idx = np.logical_and(j == MrkvNow, newborn)
                if not np.any(idx):
                    continue
                N = np.sum(idx)

                # set current income distribution
                IncShkDstnNow = self.IncShkDstn[0][j]
                PermGroFacNow = self.PermGroFac[0][j]  # and permanent growth factor
                # Born employed (the default): a newborn that draws a
                # transitory shock draws it with the unemployment event left out
                if self.NewbornTransShk and getattr(self, "NewbornEmployed", True):
                    keep = employed_atoms(IncShkDstnNow)
                    if keep is not None:
                        IncShkDstnNow = restrict_to_atoms(IncShkDstnNow, keep)

                # Draw income shocks from the discrete distribution
                if getattr(self, "income_shuffle", False):
                    ShockDraws = IncShkDstnNow.draw(N, shuffle=True)
                    PermShkNow[idx] = ShockDraws[0] * PermGroFacNow
                    TranShkNow[idx] = ShockDraws[1]
                elif _cache:
                    # Same uniforms and inversion as draw_events:
                    # P-stream unchanged; draws recorded for the
                    # dual-measure Q-CDF inversion, keyed ("newborn", j)
                    # to match the (t, j) convention of the main loop.
                    base_draws = IncShkDstnNow._rng.uniform(size=N)
                    base_draws_dict[("newborn", j)] = base_draws
                    EventDraws = cdf_invert(base_draws, IncShkDstnNow.pmv)
                    PermShkNow[idx] = IncShkDstnNow.atoms[0][EventDraws] * PermGroFacNow
                    TranShkNow[idx] = IncShkDstnNow.atoms[1][EventDraws]
                else:
                    # Original RNG path, preserved bit-for-bit.
                    EventDraws = IncShkDstnNow.draw_events(N)
                    PermShkNow[idx] = (
                        IncShkDstnNow.atoms[0][EventDraws] * PermGroFacNow
                    )  # permanent "shock" includes expected growth
                    TranShkNow[idx] = IncShkDstnNow.atoms[1][EventDraws]
        if _cache:
            self._base_shock_draws = base_draws_dict

        if not self.NewbornTransShk:
            TranShkNow[newborn] = 1.0
        if not getattr(self, "NewbornPermShk", True):
            PermShkNow[newborn] = 1.0

        self.shocks["PermShk"] = PermShkNow
        self.shocks["TranShk"] = TranShkNow

    def read_shocks_from_history(self):
        """
        A slight modification of AgentType.read_shocks that makes sure that MrkvNow is int, not float.

        Parameters
        ----------
        None

        Returns
        -------
        None
        """
        IndShockConsumerType.read_shocks_from_history(self)
        self.shocks["Mrkv"] = self.shocks["Mrkv"].astype(int)

    def get_Rport(self):
        """
        Returns an array of size self.AgentCount with interest factor that varies with discrete state.
        This represents the portfolio return in this model.

        Parameters
        ----------
        None

        Returns
        -------
        RfreeNow : np.array
             Array of size self.AgentCount with risk free interest rate for each agent.
        """
        RfreeNow = np.zeros(self.AgentCount)
        for t in range(self.T_cycle):
            these = self.t_cycle == t
            # Rfree[t - 1] is the return the solver applied to assets saved in
            # period t - 1, which agents with t_cycle == t now receive.
            RfreeNow[these] = self.Rfree[t - 1][self.shocks["Mrkv"][these]]
        return RfreeNow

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
        J = self.MrkvArray[0].shape[0]

        MrkvBoolArray = np.zeros((J, self.AgentCount), dtype=bool)
        for j in range(J):
            MrkvBoolArray[j, :] = j == self.shocks["Mrkv"]

        for t in range(self.T_cycle):
            right_t = t == self.t_cycle
            for j in range(J):
                these = np.logical_and(right_t, MrkvBoolArray[j, :])
                cNrmNow[these], MPCnow[these] = (
                    self.solution[t]
                    .cFunc[j]
                    .eval_with_derivative(self.state_now["mNrm"][these])
                )
        self.controls["cNrm"] = cNrmNow
        self.MPCnow = MPCnow

    def get_poststates(self):
        super().get_poststates()
        self.state_now["Mrkv"] = self.shocks["Mrkv"].copy()

    def calc_bounding_values(self):  # pragma: nocover
        raise NotImplementedError()

    def make_euler_error_func(self, mMax=100, approx_inc_dstn=True):  # pragma: nocover
        raise NotImplementedError()

    def check_conditions(self, verbose=None):  # pragma: nocover
        raise NotImplementedError()

    def calc_limiting_values(self):  # pragma: nocover
        raise NotImplementedError()
