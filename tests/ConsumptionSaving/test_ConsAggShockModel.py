import unittest
import warnings

import numpy as np

from HARK import distribute_params
from HARK.ConsumptionSaving.ConsAggShockModel import (
    AggShockConsumerType,
    AggShockMarkovConsumerType,
    CobbDouglasEconomy,
    CobbDouglasMarkovEconomy,
    SmallOpenMarkovEconomy,
    KrusellSmithEconomy,
    KrusellSmithType,
    AggregateSavingRule,
)
from HARK.distributions import Uniform
from HARK.utilities import get_gini
from tests import HARK_PRECISION


class testAggShockConsumerType(unittest.TestCase):
    def setUp(self):
        agent = AggShockConsumerType(seed=0, AgentCount=900, cycles=0)

        # Make agents heterogeneous in their discount factor
        self.agents = distribute_params(
            agent,
            "DiscFac",
            3,
            Uniform(bot=0.90, top=0.94),  # Impatient agents
        )

        # Make an economy with those agents living in it
        # Short simulation history; give up quickly for the sake of time
        self.economy = CobbDouglasEconomy(
            agents=self.agents, seed=0, act_T=400, max_loops=3
        )
        self.economy.give_agent_params()

    def test_distribute_params(self):
        self.assertEqual(self.agents[1].AgentCount, 300)

    def test_agent(self):
        # Have one consumer type inherit relevant objects from the economy,
        # then solve their microeconomic problem
        self.agents[0].solve()
        self.assertAlmostEqual(
            self.agents[0].solution[0].cFunc(10.0, self.economy.MSS),
            3.24364,
            places=HARK_PRECISION,
        )

    def test_macro(self):
        self.economy.make_AggShkHist()  # Simulate a history of aggregate shocks
        self.economy.verbose = True  # Turn on printed messages
        # Solve for the general equilibrium of the economy, giving up after the
        # setup's three loops
        with self.assertWarnsRegex(UserWarning, "max_loops of 3"):
            self.economy.solve()

        self.economy.AFunc = self.economy.dynamics.AFunc
        self.assertAlmostEqual(self.economy.AFunc.slope, 1.05855, places=HARK_PRECISION)


class testAggShockMarkovConsumerType(unittest.TestCase):
    def setUp(self):
        # Make one agent type and an economy for it to live in
        self.agent = AggShockMarkovConsumerType(cycles=0, AgentCount=1000, seed=0)
        self.economy = CobbDouglasMarkovEconomy(agents=[self.agent], seed=0)
        self.economy.give_agent_params()

    def test_agent(self):
        # Have one consumer type inherit relevant objects from the economy,
        # then solve their microeconomic problem
        self.agent.solve()
        self.assertAlmostEqual(
            self.agent.solution[0].cFunc[0](10.0, self.economy.MSS),
            2.57365,
            places=HARK_PRECISION,
        )

    def test_economy(self):
        # Adjust the economy so that it (fake) solves quickly
        self.economy.act_T = 500  # Short simulation history
        self.economy.max_loops = 3  # Just quit solving early
        self.economy.verbose = False  # Turn off printed messages

        self.economy.make_AggShkHist()  # Make a simulated history of aggregate shocks
        # Solve for the general equilibrium of the economy, quitting after three loops
        with self.assertWarnsRegex(UserWarning, "max_loops of 3"):
            self.economy.solve()

        self.economy.AFunc = self.economy.dynamics.AFunc
        # Moved from 1.05654 when draw(shuffle=True) stopped biasing its
        # remainder allocation; the simulated economy changes with it.
        self.assertAlmostEqual(
            self.economy.AFunc[0].slope, 1.06030, places=HARK_PRECISION
        )

    def test_small_open_economy(self):
        SOE = SmallOpenMarkovEconomy(agents=[self.agent], Rfree=1.02, wRte=1.0)
        SOE.give_agent_params()
        SOE.make_AggShkHist()  # Make a simulated history of aggregate shocks
        SOE.max_loops = 3
        SOE.solve()


class KrusellSmithTestCase(unittest.TestCase):
    def setUp(self):
        # Make one agent type and an economy for it to live in
        self.agent = KrusellSmithType()
        self.agent.cycles = 0
        self.agent.AgentCount = 1000  # Low number of simulated agents
        self.economy = KrusellSmithEconomy(
            agents=[self.agent],
            act_T=1100,
            T_discard=100,
            verbose=False,
            max_loops=2,
            intercept_prev=[0.0, 0.0],  # the stored values are from two loops on
        )
        self.economy.give_agent_params()

    def teardown(self):
        self.agent = None
        self.economy = None


class KrusellSmithAgentTestCase(KrusellSmithTestCase):
    def test_agent(self):
        self.agent.solve()
        self.assertAlmostEqual(
            self.agent.solution[0].cFunc[0](10.0, self.economy.MSS),
            1.24930,
            places=HARK_PRECISION,
        )


class KrusellSmithMethodsTestCase(KrusellSmithTestCase):
    def test_methods(self):
        self.agent.get_market_params(self.economy)

        self.agent.construct()

        self.assertAlmostEqual(self.agent.AFunc[0].slope, 1.0)

        self.assertAlmostEqual(self.agent.AFunc[1].slope, 1.0)

        self.agent.reset()
        self.economy.reset()

        self.agent.track_vars += ["EmpNow"]

        self.assertEqual(
            np.sum(self.agent.state_now["EmpNow"] & self.agent.state_now["EmpNow"][-1]),
            900,
        )

        self.assertEqual(
            np.sum(
                self.agent.state_now["EmpNow"][:-1] & self.agent.state_now["EmpNow"][1:]
            ),
            810,
        )

        self.economy.make_Mrkv_history()  # Make a simulated history of aggregate shocks

        # object attributes that are conditions
        # for precompute_arrays
        self.assertEqual(self.agent.aGrid.size, 128)
        self.assertAlmostEqual(self.agent.aGrid[5], 0.07392, places=HARK_PRECISION)

        self.economy.solve_agents()

        # testing precompute_arrays()
        self.assertAlmostEqual(
            self.agent.mNextArray[5, 2, 3, 0], 0.07669, places=HARK_PRECISION
        )

        # testing make_grid()
        self.assertAlmostEqual(self.agent.aGrid[1], 0.01479, places=HARK_PRECISION)

        self.assertAlmostEqual(self.economy.MSS, 13.32723, places=HARK_PRECISION)

        # testing update_solution_terminal()
        self.assertEqual(
            self.agent.solution_terminal.cFunc[0](10, self.economy.MSS), 10
        )

        self.assertAlmostEqual(
            self.economy.agents[0].solution[0].cFunc[0](10, self.economy.MSS).tolist(),
            1.24930,
            places=4,
        )

        self.assertAlmostEqual(self.agent.AFunc[1].slope, 1.0)

        self.economy.make_history()

        np.sum(self.agent.history["EmpNow"], axis=0)

        new_dynamics = self.economy.update_dynamics()

        self.assertAlmostEqual(
            new_dynamics.AFunc[0].slope, 1.03218, places=HARK_PRECISION
        )

        self.assertAlmostEqual(
            new_dynamics.AFunc[1].slope, 1.03278, places=HARK_PRECISION
        )


class KrusellSmithEconomyTestCase(KrusellSmithTestCase):
    def test_first_beliefs(self):
        # The first saving rule keeps the steady state where it is
        for slope in (1.0, 1.02):
            economy = KrusellSmithEconomy(slope_prev=[slope, slope])
            for rule in economy.AFunc:
                self.assertAlmostEqual(rule(economy.MSS), economy.KSS)
        given = KrusellSmithEconomy(intercept_prev=[-0.1, -0.2])
        self.assertEqual([rule.intercept for rule in given.AFunc], [-0.1, -0.2])

    def test_start_at_another_solution(self):
        # The solution does not depend on where the backward iteration starts, and
        # the economy leaves its agents starting from solution_terminal
        agent = self.agent
        agent.solve()
        other = agent.solution[0]
        agent.AFunc = [AggregateSavingRule(-0.12, 1.02) for _ in range(2)]
        agent.solve()
        expected = agent.solution[0]
        agent.start_solution = other
        agent.solve()
        self.assertIs(agent.solution_terminal, other)
        m = np.linspace(0.5, 40.0, 50)
        M = np.full_like(m, self.economy.MSS)
        for j in range(4):
            np.testing.assert_allclose(
                agent.solution[0].cFunc[j](m, M), expected.cFunc[j](m, M), rtol=1e-3
            )

        self.economy.make_Mrkv_history()
        with self.assertWarnsRegex(UserWarning, "max_loops of 2"):
            self.economy.solve()
        self.assertIsNone(agent.start_solution)
        self.assertIsNot(agent.solution_terminal, other)

    def test_economy(self):
        self.assertAlmostEqual(self.economy.AFunc[0].slope, 1.0)

        self.assertAlmostEqual(self.economy.AFunc[1].slope, 1.0)

        self.economy.make_Mrkv_history()  # Make a simulated history of aggregate shocks
        # Solve for the general equilibrium of the economy, stopping after the
        # setup's two loops, before it converges
        with self.assertWarnsRegex(UserWarning, "max_loops of 2"):
            self.economy.solve()
        self.assertEqual(self.economy.completed_loops, 2)

        self.economy.AFunc = self.economy.dynamics.AFunc
        self.assertAlmostEqual(
            self.economy.AFunc[0].slope, 1.05410, places=HARK_PRECISION
        )


class KrusellSmithAccuracyTestCase(unittest.TestCase):
    """
    calc_AFunc_accuracy on a history made by a known saving rule, without solving:
    the regression recovers the rule, and the rule's dynamic path is the history.
    """

    def setUp(self):
        self.economy = KrusellSmithEconomy(act_T=400, T_discard=100)
        self.economy.make_Mrkv_history()
        self.intercept = [-0.12, -0.13]
        self.slope = [1.02, 1.023]
        # Saving at the end of period t is recorded as Aprev[t+1]
        Mrkv = self.economy.MrkvNow_hist
        Aprev = [self.economy.KSS]
        Mnow = []
        for t in range(self.economy.act_T):
            Mnow.append(self.economy.calc_M_from_K(Aprev[t], Mrkv[t]))
            s = Mrkv[t]
            Aprev.append(np.exp(self.intercept[s] + self.slope[s] * np.log(Mnow[t])))
        self.economy.history = {"Mnow": Mnow, "Aprev": Aprev[:-1]}
        self.economy.intercept_prev = list(self.intercept)
        self.economy.slope_prev = list(self.slope)

    def test_the_rule_that_made_the_history(self):
        accuracy = self.economy.calc_AFunc_accuracy()
        fit = accuracy["r_squared"]["A_on_M"]
        for i in range(2):
            self.assertAlmostEqual(fit["intercept"][i], self.intercept[i], places=8)
            self.assertAlmostEqual(fit["slope"][i], self.slope[i], places=8)
            self.assertAlmostEqual(fit["r_squared"][i], 1.0, places=10)
            self.assertAlmostEqual(fit["std_error"][i], 0.0, places=8)
        # Krusell and Smith's form, log K' on log K, fits it closely too
        for value in accuracy["r_squared"]["K_on_K"]["r_squared"]:
            self.assertGreater(value, 0.9999)
        self.assertLess(accuracy["den_haan"]["max_error"], 1e-9)

    def test_a_rule_moved_by_a_known_amount(self):
        # Its first prediction misses by exactly 0.1 percent, and the misses after
        # it build on each other; the regression's fit does not depend on the rule
        self.economy.intercept_prev = [b + 0.001 for b in self.intercept]
        accuracy = self.economy.calc_AFunc_accuracy()
        self.assertGreater(accuracy["den_haan"]["max_error"], 0.1 - 1e-9)
        self.assertGreater(accuracy["den_haan"]["mean_error"], 0.0)
        fit = accuracy["r_squared"]["A_on_M"]
        self.assertAlmostEqual(fit["intercept"][0], self.intercept[0], places=8)

    def test_one_test_and_bad_requests(self):
        accuracy = self.economy.calc_AFunc_accuracy(tests=("den_haan",))
        self.assertEqual(list(accuracy), ["den_haan"])
        with self.assertRaisesRegex(ValueError, "Unknown accuracy test"):
            self.economy.calc_AFunc_accuracy(tests=("r2",))
        self.economy.history = {}
        with self.assertRaisesRegex(ValueError, "call solve"):
            self.economy.calc_AFunc_accuracy()

    def test_a_kept_history_with_no_period_before_it(self):
        self.economy.T_discard = 0
        with self.assertRaisesRegex(ValueError, "T_discard of at least 1"):
            self.economy.calc_AFunc_accuracy()
        # One period before it is enough
        self.economy.T_discard = 1
        accuracy = self.economy.calc_AFunc_accuracy()
        self.assertLess(accuracy["den_haan"]["max_error"], 1e-9)

    def test_warns_where_solve_stopped_unconverged(self):
        # At max_loops, and NaN after a single loop
        for distance in (0.5, np.nan):
            self.economy.dynamics_distance = distance
            with self.assertWarnsRegex(UserWarning, "before the saving rule converged"):
                self.economy.calc_AFunc_accuracy()
        # The regressions do not use the rule; nor is there a warning once converged
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.economy.calc_AFunc_accuracy(tests="r_squared")
            self.economy.dynamics_distance = 0.5 * self.economy.tolerance
            self.economy.calc_AFunc_accuracy()


class KrusellSmithWealthTestCase(KrusellSmithTestCase):
    def test_wealth_distribution(self):
        self.economy.make_Mrkv_history()
        self.economy.solve_agents()
        self.economy.make_history()
        history = {k: np.array(v) for k, v in self.economy.history.items()}
        # Market resources follow from capital and the aggregate state each period
        Mrkv = self.economy.MrkvNow_hist
        for t in range(self.economy.act_T):
            self.assertEqual(
                self.economy.calc_M_from_K(history["Aprev"][t], Mrkv[t]),
                history["Mnow"][t],
            )
        # The agents' recorded assets end where the economy last collected them
        panel = self.agent.history["aNow"]
        np.testing.assert_array_equal(panel[-1], self.economy.reap_state["aNow"][0])
        wealth = self.economy.calc_wealth_distribution()
        # It reads the history, and leaves it alone
        self.assertIs(self.agent.history["aNow"], panel)
        for key, value in history.items():
            np.testing.assert_array_equal(np.array(self.economy.history[key]), value)
        # T_discard 100 of act_T 1100, a cross-section every tenth period
        self.assertEqual(wealth["cross_sections"], 100)
        tops = [wealth[key] for key in ("top1", "top5", "top10", "top20", "top30")]
        self.assertTrue(
            0.0 < tops[0] and np.all(np.diff(tops) > 0.0) and tops[-1] < 1.0
        )
        self.assertTrue(0.0 < wealth["bottom20"] < 0.2)
        self.assertTrue(0.0 < wealth["gini"] < 1.0)
        self.assertLessEqual(wealth["richest_median"], wealth["richest_max"])

    def test_wealth_across_agent_types(self):
        # Two types' recorded assets, over four periods of which one is discarded:
        # each cross-section pools the types
        others = KrusellSmithType()
        self.economy.agents = [self.agent, others]
        self.economy.T_discard = 1
        self.economy.history = {"Mnow": [1.0] * 4}
        self.agent.history = {"aNow": np.array([[9.0], [3.0], [9.0], [1.0]])}
        others.history = {
            "aNow": np.array([[9.0] * 3, [1.0] * 3, [9.0] * 3, [5.0, 0.0, 0.0]])
        }
        wealth = self.economy.calc_wealth_distribution(interval=2)
        self.assertEqual(wealth["cross_sections"], 2)
        ginis = [
            get_gini(np.array(a)) for a in ([3.0, 1.0, 1.0, 1.0], [1.0, 5.0, 0, 0])
        ]
        self.assertAlmostEqual(wealth["gini"], np.mean(ginis))
        # The richest holding is over every period kept, not only the cross-sections
        self.assertEqual(wealth["richest_max"], 9.0)
        self.assertEqual(wealth["richest_median"], 5.0)

    def test_wealth_needs_a_recorded_history(self):
        with self.assertRaisesRegex(ValueError, "call solve"):
            self.economy.calc_wealth_distribution()
        self.economy.history = {"Mnow": [1.0] * self.economy.act_T}
        self.agent.history = {}
        with self.assertRaisesRegex(ValueError, "track_vars"):
            self.economy.calc_wealth_distribution()


class KrusellSmithBeliefsTestCase(unittest.TestCase):
    def test_pre_solve_uses_the_current_beliefs(self):
        # Each loop of KrusellSmithEconomy.solve() hands the agents a new AFunc,
        # as Market.update_dynamics does here. The solver reads the transition
        # arrays built from AFunc, so pre_solve must rebuild them from it.
        agent = KrusellSmithType(seed=0)
        economy = KrusellSmithEconomy(agents=[agent])
        economy.give_agent_params()
        arrays = ("mNextArray", "MnextArray", "RnextArray")
        initial = {name: getattr(agent, name).copy() for name in arrays}

        new_rule = [AggregateSavingRule(-0.2, 1.05), AggregateSavingRule(-0.2, 1.05)]
        agent.AFunc = new_rule
        agent.pre_solve()
        used = {name: getattr(agent, name).copy() for name in arrays}

        agent.construct("transition_arrays", *arrays)
        for name in arrays:
            self.assertFalse(np.allclose(used[name], initial[name]), name)
            np.testing.assert_allclose(used[name], getattr(agent, name), err_msg=name)


class StateJumperTest(unittest.TestCase):
    def test_partitioned_jumper(self):
        # Test a "partitioned" state space, which needs to be doubled to work
        agent = AggShockMarkovConsumerType(cycles=0, AgentCount=1000, seed=0)
        economy = CobbDouglasMarkovEconomy(agents=[agent], seed=0)
        new_mrkv_array = np.array(
            [
                [0.95, 0.05, 0.0, 0.0],
                [0.05, 0.95, 0.0, 0.0],
                [0.0, 0.0, 0.95, 0.05],
                [0.0, 0.0, 0.05, 0.95],
            ]
        )
        economy.MrkvArray = new_mrkv_array

        economy.make_Mrkv_history()
        self.assertEqual(economy.act_T, economy.act_T_orig * 2)
        self.assertEqual(economy.act_T, len(economy.MrkvNow_hist))

    def test_rare_jumper(self):
        # Test a state space with a "rare" state that is hard to visit
        agent = AggShockMarkovConsumerType(cycles=0, AgentCount=1000, seed=0)
        economy = CobbDouglasMarkovEconomy(agents=[agent], seed=0)
        new_mrkv_array = np.array(
            [
                [0.95, 0.04, 0.01],
                [0.04, 0.95, 0.01],
                [0.5, 0.5, 0.0],
            ]
        )
        economy.MrkvArray = new_mrkv_array

        economy.make_Mrkv_history()
        self.assertTrue(economy.act_T > economy.act_T_orig * 2)
        # Should take more than one additional pass
