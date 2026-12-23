import unittest
from copy import deepcopy
from unittest import mock

import numpy as np

from HARK.Calibration.Income.IncomeProcesses import LognormPermIncShk
from HARK.ConsumptionSaving.ConsIndShockModel import IndShockConsumerType
from HARK.ConsumptionSaving.ConsMarkovModel import (
    MarkovConsumerType,
    init_indshk_markov,
    make_simple_binary_markov,
    make_ratchet_markov,
)
from HARK.distributions import (
    DiscreteDistribution,
    DiscreteDistributionLabeled,
    LogNormalMeanOne,
    combine_indep_dstns,
)


class test_ConsMarkovSolver(unittest.TestCase):
    # The solve is deterministic and draws no random numbers, so the tests that
    # simulate start from one solved copy instead of each solving again.
    @classmethod
    def setUpClass(cls):
        cls.solved_model = cls._make_model()
        cls.solved_model.solve()

    def setUp(self):
        self.model = self._make_model()

    @staticmethod
    def _make_model():
        # Define the Markov transition matrix for serially correlated unemployment
        unemp_length = 5  # Averange length of unemployment spell
        urate_good = 0.05  # Unemployment rate when economy is in good state
        urate_bad = 0.12  # Unemployment rate when economy is in bad state
        bust_prob = 0.01  # Probability of economy switching from good to bad
        recession_length = 20  # Averange length of bad state
        p_reemploy = 1.0 / unemp_length
        p_unemploy_good = p_reemploy * urate_good / (1 - urate_good)
        p_unemploy_bad = p_reemploy * urate_bad / (1 - urate_bad)
        boom_prob = 1.0 / recession_length
        MrkvArray = np.array(
            [
                [
                    (1 - p_unemploy_good) * (1 - bust_prob),
                    p_unemploy_good * (1 - bust_prob),
                    (1 - p_unemploy_good) * bust_prob,
                    p_unemploy_good * bust_prob,
                ],
                [
                    p_reemploy * (1 - bust_prob),
                    (1 - p_reemploy) * (1 - bust_prob),
                    p_reemploy * bust_prob,
                    (1 - p_reemploy) * bust_prob,
                ],
                [
                    (1 - p_unemploy_bad) * boom_prob,
                    p_unemploy_bad * boom_prob,
                    (1 - p_unemploy_bad) * (1 - boom_prob),
                    p_unemploy_bad * (1 - boom_prob),
                ],
                [
                    p_reemploy * boom_prob,
                    (1 - p_reemploy) * boom_prob,
                    p_reemploy * (1 - boom_prob),
                    (1 - p_reemploy) * (1 - boom_prob),
                ],
            ]
        )

        init_serial_unemployment = deepcopy(init_indshk_markov)
        init_serial_unemployment["MrkvArray"] = [MrkvArray]
        init_serial_unemployment["UnempPrb"] = np.zeros(2)
        # Income process is overwritten below to make income distribution when employed
        init_serial_unemployment["global_markov"] = False
        init_serial_unemployment["Rfree"] = [np.array([1.03, 1.03, 1.03, 1.03])]
        init_serial_unemployment["LivPrb"] = [np.array([0.98, 0.98, 0.98, 0.98])]
        init_serial_unemployment["PermGroFac"] = [np.array([1.01, 1.01, 1.01, 1.01])]
        init_serial_unemployment["constructors"]["MrkvArray"] = None

        model = MarkovConsumerType(**init_serial_unemployment)
        model.cycles = 0
        model.vFuncBool = False  # for easy toggling here

        # Replace the default (lognormal) income distribution with a custom one
        employed_income_dist = DiscreteDistributionLabeled(
            pmv=np.ones(1),
            atoms=np.array([[1.0], [1.0]]),
            var_names=["PermShk", "TranShk"],
        )  # Definitely get income
        unemployed_income_dist = DiscreteDistributionLabeled(
            pmv=np.ones(1),
            atoms=np.array([[1.0], [0.0]]),
            var_names=["PermShk", "TranShk"],
        )  # Definitely don't
        model.IncShkDstn = [
            [
                employed_income_dist,
                unemployed_income_dist,
                employed_income_dist,
                unemployed_income_dist,
            ]
        ]
        return model

    def test_check_markov_inputs(self):
        # check Rfree
        self.model.Rfree = [1.03]
        self.assertRaises(ValueError, self.model.check_markov_inputs)
        # fix Rfree
        self.model.Rfree = [np.array(4 * self.model.Rfree)]
        # check MrkvArray, first mess up the setup
        self.MrkvArray = self.model.MrkvArray
        self.model.MrkvArray = np.random.rand(3, 3)
        self.assertRaises(ValueError, self.model.check_markov_inputs)
        # then fix it back
        self.model.MrkvArray = self.MrkvArray
        # check LivPrb
        self.model.LivPrb = [0.98]
        self.assertRaises(ValueError, self.model.check_markov_inputs)
        # fix LivPrb
        self.model.LivPrb = [np.array(4 * self.model.LivPrb)]
        # check PermGroFac
        self.model.PermGroFac = [1.01]
        self.assertRaises(ValueError, self.model.check_markov_inputs)
        # fix PermGroFac
        self.model.PermGroFac = [np.array(4 * self.model.PermGroFac)]

    def test_solve(self):
        self.model.solve()

    def test_simulation(self):
        self.model = deepcopy(self.solved_model)
        self.model.T_sim = 120
        self.model.T_age = 100
        self.model.MrkvPrbsInit = [0.25, 0.25, 0.25, 0.25]
        self.model.track_vars = ["mNrm", "cNrm"]
        self.model.make_shock_history()  # This is optional
        self.model.initialize_sim()
        self.model.simulate()

    def test_global_markov(self):
        self.model = deepcopy(self.solved_model)
        self.model.assign_parameters(
            T_sim=120, global_markov=True, MrkvPrbsInit=[0.25, 0.25, 0.25, 0.25]
        )
        self.model.track_vars = ["mNrm", "cNrm"]
        self.model.initialize_sim()
        self.model.simulate()


Markov_Dict = {
    # Parameters shared with the perfect foresight model
    # Coefficient of relative risk aversion
    "CRRA": 2,
    "Rfree": [np.array([1.05**0.25] * 2)],  # Interest factor on assets
    "DiscFac": 0.985,  # Intertemporal discount factor
    "LivPrb": [np.array([0.99375] * 2)],  # Survival probability
    # Permanent income growth factor
    "PermGroFac": [np.array([1.00] * 2)],
    # Parameters that specify the income distribution over the lifecycle
    # Standard deviation of log permanent shocks to income
    "PermShkStd": [0.06],
    # Number of points in discrete approximation to permanent income shocks
    "PermShkCount": 7,
    # Standard deviation of log transitory shocks to income
    "TranShkStd": [0.3],
    # Number of points in discrete approximation to transitory income shocks
    "TranShkCount": 7,
    "UnempPrb": 0.00,  # .08                        # Probability of unemployment while working
    # Unemployment benefits replacement rate
    "IncUnemp": 0.0,
    # Probability of "unemployment" while retired
    "UnempPrbRet": 0.0005,
    # "Unemployment" benefits when retired
    "IncUnempRet": 0.0,
    # Period of retirement (0 --> no retirement)
    "T_retire": 0.0,
    # Flat income tax rate (legacy parameter, will be removed in future)
    "tax_rate": 0.0,
    # Parameters for constructing the "assets above minimum" grid
    # Minimum end-of-period "assets above minimum" value
    "aXtraMin": 0.001,
    # Maximum end-of-period "assets above minimum" value
    "aXtraMax": 60,
    # Number of points in the base grid of "assets above minimum"
    "aXtraCount": 60,
    # Exponential nesting factor when constructing "assets above minimum" grid
    "aXtraNestFac": 4,
    # Additional values to add to aXtraGrid
    "aXtraExtra": [None],
    # A few other parameters
    # Artificial borrowing constraint; imposed minimum level of end-of period assets
    "BoroCnstArt": 0.0,
    # Whether to calculate the value function during solution
    "vFuncBool": True,
    # Preference shocks currently only compatible with linear cFunc
    "CubicBool": False,
    # Number of periods in the cycle for this agent type
    "T_cycle": 1,
    # Parameters only used in simulation
    "AgentCount": 100000,  # Number of agents of this type
    "T_sim": 200,  # Number of periods to simulate
    # Mean of log initial assets
    "aNrmInitMean": np.log(0.8) - (0.5**2) / 2,
    # Standard deviation of log initial assets
    "aNrmInitStd": 0.5,
    # Mean of log initial permanent income
    "pLvlInitMean": 0.0,
    # Standard deviation of log initial permanent income
    "pLvlInitStd": 0.0,
    # Aggregate permanent income growth factor
    "PermGroFacAgg": 1.0,
    # Age after which simulated agents are automatically killed
    "T_age": None,
    # markov array
    "MrkvArray": [np.array([[0.984, 0.856], [0.0152, 0.14328]]).T],
}


class test_make_EndOfPrdvFuncCond(unittest.TestCase):
    def main_test(self):
        Markov_vFuncBool_example = MarkovConsumerType(**Markov_Dict)

        TranShkDstn_e = LogNormalMeanOne(
            Markov_vFuncBool_example.TranShkStd[0], 123
        ).discretize(Markov_vFuncBool_example.TranShkCount, method="equiprobable")
        TranShkDstn_u = DiscreteDistribution(np.ones(1), np.ones(1) * 0.2)
        PermShkDstn = LogNormalMeanOne(
            Markov_vFuncBool_example.PermShkStd[0], 123
        ).discretize(Markov_vFuncBool_example.PermShkCount, method="equiprobable")

        # employed Income shock distribution
        employed_IncShkDstn = combine_indep_dstns(PermShkDstn, TranShkDstn_e)

        # unemployed Income shock distribution
        unemployed_IncShkDstn = combine_indep_dstns(PermShkDstn, TranShkDstn_u)

        # Specify list of IncShkDstns for each state
        Markov_vFuncBool_example.IncShkDstn = [
            [employed_IncShkDstn, unemployed_IncShkDstn]
        ]

        # solve the consumer's problem
        Markov_vFuncBool_example.solve()

        self.assertAlmostEqual(
            Markov_vFuncBool_example.solution[0].vFunc[1](0.4), -4.12794
        )


class testMarkovValueFunc(unittest.TestCase):
    def test_value_discounts_by_survival(self):
        """
        Value one period before the end matches the Bellman equation, survival included.

        With terminal value u(m), value in state i is u(c) + DiscFac * LivPrb[i]
        * sum_j MrkvArray[i, j] * E[(PermGroFac[j] * psi)**(1 - CRRA) * u(m'_j)],
        where LivPrb[i] is the survival probability from the current state.
        """
        params = deepcopy(init_indshk_markov)
        params["MrkvArray"] = [np.array([[0.9, 0.1], [0.3, 0.7]])]
        params["constructors"] = dict(params["constructors"])
        params["constructors"]["MrkvArray"] = None
        params.update(
            cycles=1,
            vFuncBool=True,
            LivPrb=[np.array([0.90, 0.95])],
            Rfree=[np.array([1.03, 1.03])],
            PermGroFac=[np.array([1.01, 0.99])],
        )
        agent = MarkovConsumerType(**params)
        agent.solve()
        solution = agent.solution[0]
        CRRA = agent.CRRA
        for i in range(2):
            m = solution.mNrmMin[i] + np.array([0.5, 2.0, 10.0])
            c = solution.cFunc[i](m)
            vNext = np.zeros_like(m)
            for j in range(2):
                PermShk, TranShk = agent.IncShkDstn[0][j].atoms
                growth = agent.PermGroFac[0][j] * PermShk
                mNext = agent.Rfree[0][j] * (m - c)[:, None] / growth + TranShk
                uNext = growth ** (1.0 - CRRA) * mNext ** (1.0 - CRRA) / (1.0 - CRRA)
                vNext += agent.MrkvArray[0][i, j] * uNext @ agent.IncShkDstn[0][j].pmv
            v = (
                c ** (1.0 - CRRA) / (1.0 - CRRA)
                + agent.DiscFac * agent.LivPrb[0][i] * vNext
            )
            np.testing.assert_allclose(solution.vFunc[i](m), v, rtol=0, atol=1e-2)

    def test_vFunc(self):
        # With 1600 asset gridpoints these values are -18.14258 and -17.90647. The
        # grid starts at the binding artificial constraint, so its top is
        # aXtraMax above that constraint; with the top raised to 300 they are
        # -18.14323 and -17.90711, the same to 1e-7 as when the grid started at the
        # natural borrowing constraint. On the default grid they were -18.14233 and
        # -17.90622 when it started there, and -18.15152 and -17.91514 before
        # expectations over Markov states were exact at the gridpoints.
        agent = MarkovConsumerType(cycles=0, vFuncBool=True)
        agent.solve()
        self.assertAlmostEqual(agent.solution[0].vFunc[0](5.0), -18.14245, places=4)
        self.assertAlmostEqual(agent.solution[0].vFunc[1](5.0), -17.90635, places=4)


class testMarkovMatchesIndShock(unittest.TestCase):
    """
    Unemployment stated as a Markov state, employed or unemployed, entered with
    the same probability whatever the current state, is the IndShockConsumerType
    problem with unemployment folded into the transitory shock. The two solutions
    must agree to rounding error.
    """

    UnempPrb = 0.05

    def solve_both(self, IncUnemp, BoroCnstArt, CubicBool):
        common = dict(
            cycles=0,
            CRRA=2.0,
            DiscFac=0.96,
            BoroCnstArt=BoroCnstArt,
            CubicBool=CubicBool,
            vFuncBool=True,
        )
        R, LivPrb, G, std, count = 1.03, 0.98, 1.01, 0.1, 7
        p = self.UnempPrb
        ind = IndShockConsumerType(
            Rfree=[R],
            LivPrb=[LivPrb],
            PermGroFac=[G],
            PermShkStd=[std],
            TranShkStd=[std],
            PermShkCount=count,
            TranShkCount=count,
            UnempPrb=p,
            IncUnemp=IncUnemp,
            **common,
        )
        mrkv = MarkovConsumerType(
            Rfree=[np.array([R, R])],
            LivPrb=[np.array([LivPrb, LivPrb])],
            PermGroFac=[np.array([G, G])],
            **common,
        )

        # Employed: permanent shock times the scaled transitory shock; unemployed:
        # permanent shock times unemployment income
        perm = LognormPermIncShk(sigma=std, n_approx=count)
        tran = LogNormalMeanOne(std).discretize(count, method="equiprobable", tail_N=0)
        scale = (1.0 - p * IncUnemp) / (1.0 - p)
        employed = combine_indep_dstns(
            perm, DiscreteDistribution(tran.pmv, tran.atoms * scale)
        )
        unemployed = combine_indep_dstns(
            perm, DiscreteDistribution(np.ones(1), np.array([IncUnemp]))
        )
        mrkv.IncShkDstn = [
            [
                DiscreteDistributionLabeled(
                    pmv=d.pmv, atoms=d.atoms, var_names=["PermShk", "TranShk"]
                )
                for d in (employed, unemployed)
            ]
        ]
        mrkv.MrkvArray = [np.array([[1.0 - p, p], [1.0 - p, p]])]

        ind.solve()
        mrkv.solve()
        return ind.solution[0], mrkv.solution[0], ind.aXtraGrid

    def check(self, IncUnemp, BoroCnstArt, CubicBool):
        sol_ind, sol_mrkv, aXtraGrid = self.solve_both(IncUnemp, BoroCnstArt, CubicBool)
        m = np.linspace(sol_ind.mNrmMin + 1e-3, 20.0, 2001)
        for i in range(2):
            self.assertEqual(sol_mrkv.mNrmMin[i], sol_ind.mNrmMin)
            np.testing.assert_allclose(
                sol_mrkv.cFunc[i](m), sol_ind.cFunc(m), rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                sol_mrkv.vFunc[i](m), sol_ind.vFunc(m), rtol=1e-12, atol=0
            )

    # The cubic halves of the tests below exercise the solvers' cubic branches,
    # which the pairing rule makes unreachable over atoms, so they solve with the
    # check disabled
    @mock.patch(
        "HARK.ConsumptionSaving.ConsMarkovModel.check_cubic_pairing",
        lambda *args, **kwargs: None,
    )
    @mock.patch(
        "HARK.ConsumptionSaving.ConsIndShockModel.check_cubic_pairing",
        lambda *args, **kwargs: None,
    )
    def test_artificial_constraint(self):
        # HARK's defaults: unemployment insurance, borrowing limited to zero
        for CubicBool in (False, True):
            self.check(IncUnemp=0.3, BoroCnstArt=0.0, CubicBool=CubicBool)

    @mock.patch(
        "HARK.ConsumptionSaving.ConsMarkovModel.check_cubic_pairing",
        lambda *args, **kwargs: None,
    )
    @mock.patch(
        "HARK.ConsumptionSaving.ConsIndShockModel.check_cubic_pairing",
        lambda *args, **kwargs: None,
    )
    def test_natural_constraint_zero_income(self):
        # Buffer stock theory: a zero-income event and no artificial constraint
        for CubicBool in (False, True):
            self.check(IncUnemp=0.0, BoroCnstArt=None, CubicBool=CubicBool)

    def test_unconstrained_grid_increasing(self):
        # Where the artificial constraint binds, the unconstrained consumption
        # function still starts at the natural borrowing constraint
        agent = MarkovConsumerType(cycles=1)
        agent.solve()
        for cFunc in agent.solution[0].cFunc:
            self.assertTrue(np.all(np.diff(cFunc.functions[0].x_list) > 0))


class testRatchet(unittest.TestCase):
    def test_ratchet_markov(self):
        some_probs = [np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.4, 0.3, 0.2, 0.1])]
        MrkvArray = make_ratchet_markov(2, some_probs)
        self.assertAlmostEqual(MrkvArray[0][0, 1], 0.1)
        self.assertAlmostEqual(MrkvArray[0][3, 3], 0.6)
        self.assertAlmostEqual(MrkvArray[1][0, 1], 0.4)
        self.assertAlmostEqual(MrkvArray[1][3, 3], 0.9)

    def test_errors(self):
        some_probs = [np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.4, 0.3, 0.2, 0.1])]
        self.assertRaises(ValueError, make_ratchet_markov, 3, some_probs)

        weird_probs = [np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.4, 0.3, 0.3])]
        self.assertRaises(ValueError, make_ratchet_markov, 2, weird_probs)

        some_probs = [np.array([1.1, 0.2, 0.3, 0.4]), np.array([0.4, 0.3, 0.2, 0.1])]
        self.assertRaises(ValueError, make_ratchet_markov, 2, some_probs)

        some_probs = [np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.4, -0.3, 0.2, 0.1])]
        self.assertRaises(ValueError, make_ratchet_markov, 2, some_probs)


class testInvalid(unittest.TestCase):
    def test_binary_markov(self):
        self.assertRaises(ValueError, make_simple_binary_markov, 2, [0.95], [0.9])
        self.assertRaises(ValueError, make_simple_binary_markov, 1, [0.95], [1.1])
        self.assertRaises(ValueError, make_simple_binary_markov, 1, [-0.5], [0.9])

    def test_custom_mrkv(self):
        ThisType = MarkovConsumerType()
        ThisType.MrkvArray = np.ones((2, 3)) / 3
        self.assertRaises(ValueError, ThisType.check_markov_inputs)

    def test_inc_shk_dstn(self):
        ThisType = MarkovConsumerType()
        ThisType.IncShkDstn = ThisType.IncShkDstn[0]
        self.assertRaises(TypeError, ThisType.check_markov_inputs)

        ThisType = MarkovConsumerType()
        ThisType.IncShkDstn[0] = 2 * ThisType.IncShkDstn[0]
        self.assertRaises(ValueError, ThisType.check_markov_inputs)


class testDeathShuffleMarkov(unittest.TestCase):
    """Tests for the death_shuffle parameter on MarkovConsumerType.

    MarkovConsumerType overrides sim_death, so it needs its own coverage: these
    exercise sim_death() rather than _sim_death_shuffled() directly, which pins
    the dispatch as well as the draw.
    """

    @staticmethod
    def _make_agent(LivPrb, death_shuffle, seed, AgentCount=4000, T_sim=25):
        params = deepcopy(init_indshk_markov)
        params["MrkvArray"] = [np.array([[0.9, 0.1], [0.2, 0.8]])]
        params["constructors"] = dict(params["constructors"])
        params["constructors"]["MrkvArray"] = None
        params["LivPrb"] = [np.array(LivPrb)]
        params.update(
            AgentCount=AgentCount,
            T_sim=T_sim,
            seed=seed,
            death_shuffle=death_shuffle,
            T_age=None,  # no old-age deaths, so mortality is the only killer
        )
        agent = MarkovConsumerType(**params)
        agent.cycles = 0
        agent.IncShkDstn = [[agent.IncShkDstn[0][0]] * 2]
        agent.solve()
        return agent

    def test_deaths_constant_over_simulation(self):
        """With one DiePrb shared by both states, every period kills the same number."""
        agent = self._make_agent([0.98, 0.98], True, seed=4321)
        agent.track_vars = ["who_dies"]
        agent.initialize_sim()
        agent.simulate()

        expected_deaths = round(agent.AgentCount * 0.02)
        history = np.asarray(agent.history["who_dies"], dtype=float)
        # The final row is never written by simulate(), so drop unfilled rows.
        recorded = history[~np.isnan(history).all(axis=1)]
        self.assertGreater(recorded.shape[0], 1)
        counts = recorded.sum(axis=1)
        self.assertEqual(set(counts.tolist()), {float(expected_deaths)})

    def test_deaths_grouped_by_markov_state(self):
        """Mortality is de-noised within each state when DiePrb varies by state."""
        agent = self._make_agent([0.99, 0.90], True, seed=808)
        agent.initialize_sim()
        # Pin an even split so each state's group size, and hence its death
        # count, is fixed across the repeated draws below.
        Mrkv = np.zeros(agent.AgentCount, dtype=int)
        Mrkv[agent.AgentCount // 2 :] = 1
        agent.shocks["Mrkv"] = Mrkv
        in_state = [Mrkv == 0, Mrkv == 1]
        DiePrb = [0.01, 0.10]

        reps = 200
        deaths_by_agent = np.zeros(agent.AgentCount)
        counts = set()
        for _ in range(reps):
            who_dies = agent.sim_death()
            deaths_by_agent += who_dies
            counts.add(int(who_dies.sum()))

        # Both groups have an integral N*DiePrb here, so the total is exact.
        expected = sum(
            round(mask.sum() * p) for mask, p in zip(in_state, DiePrb, strict=True)
        )
        self.assertEqual(counts, {expected})
        # And each state's agents die at that state's rate, not a pooled one.
        for mask, p in zip(in_state, DiePrb, strict=True):
            self.assertAlmostEqual(
                deaths_by_agent[mask].sum() / (reps * mask.sum()), p, places=6
            )

    def test_death_shuffle_default_false(self):
        self.assertFalse(MarkovConsumerType().death_shuffle)


class testTimeVaryingSimulationTiming(unittest.TestCase):
    """The simulator must use the period-(t - 1) MrkvArray and Rfree that the
    solver used for the move from t - 1 to t, as it already does for
    IncShkDstn and PermGroFac. Both are invisible when they are constant."""

    T = 4

    def _make_agent(self, MrkvArray, Rfree, cycles=1):
        atom = DiscreteDistributionLabeled(
            pmv=np.array([1.0]),
            atoms=np.array([[1.0], [1.0]]),
            var_names=["PermShk", "TranShk"],
        )
        params = deepcopy(init_indshk_markov)
        params["constructors"] = dict(params["constructors"])
        params["constructors"]["IncShkDstn"] = None
        params["constructors"]["MrkvArray"] = None
        T_cycle = len(MrkvArray)
        params.update(
            cycles=cycles,
            T_cycle=T_cycle,
            MrkvArray=MrkvArray,
            IncShkDstn=[[atom, atom] for _ in range(T_cycle)],
            Rfree=[np.array([R, R]) for R in Rfree],
            LivPrb=[np.ones(2) for _ in range(T_cycle)],
            PermGroFac=[np.ones(2) for _ in range(T_cycle)],
            MrkvPrbsInit=np.array([1.0, 0.0]),
            kLogInitMean=np.log(5.0),
            AgentCount=3,
            T_sim=self.T,
            T_age=None,
        )
        agent = MarkovConsumerType(**params)
        agent.solve()
        return agent

    def test_markov_transition_timing(self):
        # Only MrkvArray[2] moves state 0 to state 1: the solver applies it
        # between periods 2 and 3, so agents must switch entering period 3.
        MrkvArray = [np.eye(2) for _ in range(self.T)]
        MrkvArray[2] = np.array([[0.0, 1.0], [0.0, 1.0]])
        agent = self._make_agent(MrkvArray, [1.02] * self.T)
        agent.track_vars = ["Mrkv"]
        agent.initialize_sim()
        agent.simulate()
        np.testing.assert_array_equal(agent.history["Mrkv"][:, 0], [0, 0, 0, 1])

    def test_markov_transition_timing_cyclical(self):
        # Infinite horizon with T_cycle = 2: MrkvArray[1] governs the move from
        # period 1 back to period 0, so agents switch entering period 0 (t = 2).
        MrkvArray = [np.eye(2), np.array([[0.0, 1.0], [0.0, 1.0]])]
        agent = self._make_agent(MrkvArray, [1.02, 1.02], cycles=0)
        agent.track_vars = ["Mrkv"]
        agent.initialize_sim()
        agent.simulate()
        np.testing.assert_array_equal(agent.history["Mrkv"][:, 0], [0, 0, 1, 1])

    def test_rfree_timing(self):
        Rfree = [1.01 + 0.01 * t for t in range(self.T)]
        agent = self._make_agent([np.eye(2) for _ in range(self.T)], Rfree)
        agent.track_vars = ["aNrm", "mNrm", "TranShk", "PermShk"]
        agent.initialize_sim()
        agent.simulate()
        h = agent.history
        for s in range(1, self.T):
            implied = (h["mNrm"][s] - h["TranShk"][s]) * h["PermShk"][s]
            implied /= h["aNrm"][s - 1]
            np.testing.assert_allclose(implied, Rfree[s - 1], rtol=1e-12)


class testNewbornMarkovStates(unittest.TestCase):
    """Newborns must start the simulation in the state drawn from MrkvInitDstn."""

    def test_initial_states_follow_MrkvPrbsInit(self):
        # No deaths, so every agent in period 0 is one born by initialize_sim.
        agent = MarkovConsumerType(
            AgentCount=10_000,
            T_sim=2,
            MrkvPrbsInit=np.array([0.3, 0.7]),
            LivPrb=[np.array([1.0, 1.0])],
            seed=0,
        )
        agent.solve()
        agent.track_vars = ["Mrkv"]
        agent.initialize_sim()
        drawn = agent.state_now["Mrkv"].astype(int)
        agent.simulate()
        first = agent.history["Mrkv"][0].astype(int)
        np.testing.assert_array_equal(first, drawn)
        shares = np.bincount(first, minlength=2) / agent.AgentCount
        np.testing.assert_allclose(shares, [0.3, 0.7], atol=0.02)

    def test_newborn_after_death_keeps_drawn_state(self):
        # Everyone is born in state 1 and moves to state 0 the next period, so
        # in every period the newborns, and only they, are in state 1.
        params = deepcopy(init_indshk_markov)
        params["constructors"] = dict(params["constructors"])
        params["constructors"]["MrkvArray"] = None
        params.update(
            cycles=0,
            MrkvArray=[np.array([[1.0, 0.0], [1.0, 0.0]])],
            MrkvPrbsInit=np.array([0.0, 1.0]),
            LivPrb=[np.array([0.8, 0.8])],
            AgentCount=500,
            T_sim=10,
            T_age=None,
            seed=1,
        )
        agent = MarkovConsumerType(**params)
        agent.solve()
        agent.track_vars = ["Mrkv", "t_age"]
        agent.initialize_sim()
        agent.simulate()
        Mrkv = agent.history["Mrkv"].astype(int)
        newborn = agent.history["t_age"] == 1  # t_age is recorded after the increment
        self.assertTrue(newborn[1:].any())
        np.testing.assert_array_equal(Mrkv, newborn.astype(int))


class testMarkovConstraintDomain(unittest.TestCase):
    """
    The consumption function is undefined below mNrmMin. The lower envelope
    returns NaN there, as IndShockConsumerType's does, rather than the
    unconstrained function's value.
    """

    def test_nan_below_mNrmMin(self):
        agent = MarkovConsumerType(cycles=1, BoroCnstArt=0.2)
        agent.solve()
        for s in range(2):
            cFunc = agent.solution[0].cFunc[s]
            mNrmMin = agent.solution[0].mNrmMin[s]
            self.assertEqual(mNrmMin, 0.2)
            self.assertTrue(np.isnan(cFunc(mNrmMin - 1e-6)))
            self.assertEqual(cFunc(mNrmMin), 0.0)
            self.assertAlmostEqual(cFunc(mNrmMin + 1e-6), 1e-6, places=12)


class testMarkovKink(unittest.TestCase):
    """Where the artificial constraint binds in a state, the solution records
    that state's kink, consumption there and the MPC just above it."""

    # The cubic half exercises the solver's cubic branch, which the pairing rule
    # makes unreachable over atoms, so the test solves with the check disabled
    @mock.patch(
        "HARK.ConsumptionSaving.ConsMarkovModel.check_cubic_pairing",
        lambda *args, **kwargs: None,
    )
    @mock.patch(
        "HARK.ConsumptionSaving.ConsIndShockModel.check_cubic_pairing",
        lambda *args, **kwargs: None,
    )
    def test_kink_in_each_state(self):
        for CubicBool in (False, True):
            with self.subTest(CubicBool=CubicBool):
                agent = MarkovConsumerType(cycles=0, CubicBool=CubicBool)
                agent.solve()
                solution = agent.solution[0]
                for s in range(2):
                    mNrmKink = solution.mNrmKink[s]
                    cNrmKink = solution.cNrmKink[s]
                    cFunc = solution.cFunc[s]
                    self.assertAlmostEqual(
                        cNrmKink, mNrmKink - solution.mNrmMin[s], places=12
                    )
                    self.assertAlmostEqual(float(cFunc(mNrmKink)), cNrmKink, places=12)
                    h = 1e-7
                    self.assertAlmostEqual(
                        float(cFunc.derivative(mNrmKink - h)), 1.0, places=12
                    )
                    self.assertAlmostEqual(
                        float(cFunc.derivative(mNrmKink + h)),
                        solution.MPCaboveKink[s],
                        places=5,
                    )
        # The default model's kinks with the linear rule
        agent = MarkovConsumerType(cycles=0)
        agent.solve()
        np.testing.assert_allclose(
            agent.solution[0].mNrmKink, [0.7253586953, 0.7351661883], atol=1e-9
        )

    def test_no_kink_where_the_natural_constraint_binds(self):
        agent = MarkovConsumerType(cycles=0, BoroCnstArt=None)
        agent.solve()
        for name in ("mNrmKink", "cNrmKink", "MPCaboveKink"):
            self.assertTrue(np.all(np.isnan(getattr(agent.solution[0], name))))


class testMarkovNaturalLimitFromTheInfima(unittest.TestCase):
    """
    The Markov model's natural borrowing constraint in each state comes from the
    infima of the true shock distributions where they are bounded below away
    from zero, as IndShock's does, and binds on the atoms as an artificial
    constraint does. In each state it is the highest of the limits that the
    states reachable next period imply.
    """

    # HARK's lognormals bounded at three standard deviations of their logs,
    # whatever HARK's default is
    BOUNDED = dict(PermShk_inf=-3.0, PermShk_sup=3.0, TranShk_inf=-3.0, TranShk_sup=3.0)

    @staticmethod
    def limit(agent, lowest):
        # The stationary limit, every state reachable from every state: the
        # highest of the next states' limits, from the lowest kappa
        kappa = min(
            agent.PermGroFac[0][j]
            * lowest(agent.IncShkDstn[0][j])[0]
            / agent.Rfree[0][j]
            for j in range(len(agent.IncShkDstn[0]))
        )
        tran = lowest(agent.IncShkDstn[0][0])[1]
        return -tran * kappa / (1.0 - kappa)

    @staticmethod
    def infima(dstn):
        return np.ravel(dstn.limit["infimum"])

    @staticmethod
    def atoms(dstn):
        return np.min(dstn.atoms, axis=1)

    def test_the_limit_from_the_infima(self):
        agent = MarkovConsumerType(cycles=0, BoroCnstArt=None, **self.BOUNDED)
        agent.solve()
        self.assertTrue(np.all(agent.MrkvArray[0] > 0))
        np.testing.assert_allclose(
            agent.solution[0].mNrmMin, self.limit(agent, self.infima), rtol=1e-10
        )
        np.testing.assert_array_equal(agent.solution[0].MPCmax, 1.0)
        # The atoms' own limit allows more borrowing than a draw from the true
        # laws could repay
        self.assertLess(
            self.limit(agent, self.atoms), np.min(agent.solution[0].mNrmMin) - 0.2
        )

    def test_laws_unbounded_below_keep_the_atoms_limit(self):
        # A law unbounded below records an infimum of zero, where the infima would
        # allow no borrowing at all; the atoms' limit stands
        agent = MarkovConsumerType(
            cycles=0,
            BoroCnstArt=None,
            PermShk_inf=-np.inf,
            PermShk_sup=np.inf,
            TranShk_inf=-np.inf,
            TranShk_sup=np.inf,
        )
        agent.solve()
        self.assertTrue(np.all(agent.solution[0].mNrmMin < 0.0))
        np.testing.assert_allclose(
            agent.solution[0].mNrmMin, self.limit(agent, self.atoms), rtol=1e-10
        )


class testMarkovHumanWealth(unittest.TestCase):
    def test_limiting_intercept(self):
        # With Rfree differing across persistent states, MPCmin differs too, and
        # c(m) - MPCmin * m must approach MPCmin * hNrm deep inside the grid.
        agent = MarkovConsumerType(
            cycles=0,
            CRRA=3.0,
            Rfree=[np.array([1.01, 1.07])],
            LivPrb=[np.array([1.0, 1.0])],
            PermGroFac=[np.array([1.0, 1.0])],
            Mrkv_p11=[0.95],
            Mrkv_p22=[0.95],
            PermShkStd=np.array([[0.1, 0.1]]),
            TranShkStd=np.array([[0.1, 0.1]]),
            UnempPrb=np.array([0.05, 0.05]),
            IncUnemp=np.array([0.0, 0.0]),
            aXtraMax=1.0e5,
            aXtraCount=300,
        )
        agent.solve()
        sol = agent.solution[0]
        m = 5.0e4
        for s in range(2):
            gap = sol.cFunc[s](m) - sol.MPCmin[s] * m
            self.assertAlmostEqual(gap, sol.MPCmin[s] * sol.hNrm[s], delta=0.05)
