"""
This file implements unit tests for simulation methods, including a basic failure
test for simulating with no solution present and more extensive tests for the new
simulator structure. Simulation tests for various HARK models are in the model tests.
"""

# Bring in modules we need
import tracemalloc
import unittest
import warnings
import numpy as np
from copy import deepcopy
from HARK.simulator import (
    aggregate_blobs_onto_custom_grid,
    aggregate_blobs_onto_discrete_grid,
    aggregate_blobs_onto_exponential_grid,
    aggregate_blobs_onto_polynomial_grid,
    calc_overall_trans_probs,
)
from HARK.utilities import make_grid_exp_mult, make_polynomial_grid, plot_SSJ
from HARK.Calibration.Income.IncomeTools import (
    Cagetti_income,
    parse_income_spec,
    parse_time_params,
)
from HARK.Calibration.life_tables.us_ssa.SSATools import parse_ssa_life_table
from HARK.ConsumptionSaving.ConsIndShockModel import (
    IndShockConsumerType,
    init_lifecycle,
)
from HARK.ConsumptionSaving.ConsRiskyAssetModel import RiskyAssetConsumerType
from HARK.ConsumptionSaving.ConsGenIncProcessModel import PersistentShockConsumerType
from HARK.ConsumptionSaving.ConsMarkovModel import MarkovConsumerType
from HARK.SSJutils import (
    _lc_cohort_dstns,
    aggregate_SSJs,
    check_flow_budget,
    flow_budget_residuals,
)
from HARK.ConsumptionSaving.ConsIndShockModel import (
    IndShockConsumerType_constructors_default,
)
from HARK.Calibration.Income.IncomeProcesses import (
    construct_HANK_lognormal_income_process_unemployment,
)


class testsForIndShk(unittest.TestCase):
    def setUp(self):
        self.model = IndShockConsumerType(**init_lifecycle)

    def test_no_solve(self):
        model = self.model
        # Correctly assign time variables
        model.T_sim = 4
        model.t_cycle = 0
        # But forget to solve, and go straight to simulate
        with self.assertRaises(Exception):
            model.initialize_sim()
            model.simulate()


class testReproducibleSim(unittest.TestCase):
    def setUp(self):
        temp_dict = {
            "T_sim": 100,
            "AgentCount": 1000,
            "track_vars": ["cNrm"],
        }
        self.agentA = IndShockConsumerType(seed=12345, **temp_dict)
        self.agentB = IndShockConsumerType(seed=12345, **temp_dict)
        self.agentC = IndShockConsumerType(seed=54321, **temp_dict)
        self.agentA.solve()
        self.agentB.solve()
        self.agentC.solve()

    def test_sim_match(self):
        self.agentA.initialize_sim()
        self.agentA.simulate()
        self.agentB.initialize_sim()
        self.agentB.simulate()
        c_A = self.agentA.history["cNrm"][93, 138]
        c_B = self.agentB.history["cNrm"][93, 138]
        self.assertEqual(c_A, c_B)

    def test_sim_mismatch(self):
        self.agentA.initialize_sim()
        self.agentA.simulate()
        self.agentC.initialize_sim()
        self.agentC.simulate()
        c_A = self.agentA.history["cNrm"][97, 420]
        c_C = self.agentC.history["cNrm"][97, 420]
        self.assertNotAlmostEqual(c_A, c_C)


class testSimulatorClass(unittest.TestCase):
    def setUp(self):
        self.agent = IndShockConsumerType(
            cycles=0,
            T_sim=100,
            AgentCount=10000,
            tolerance=1e-12,
        )
        self.agent.NewbornTranShk = True
        self.agent.solve()
        self.agent.track_vars = ["cNrm", "aNrm", "pLvl"]

        kNrm_grid = {
            "min": 0.0,
            "max": 60.0,
            "N": 401,
            "order": 2.5,
        }
        kNrm_grid_alt = {
            "min": 0.0,
            "max": 60.0,
            "N": 401,
            "nest": 2,
        }
        kNrm_grid_ult = {"custom": make_grid_exp_mult(0.0, 60.0, 401, timestonest=2)}
        cNrm_grid = {
            "min": 0.0,
            "max": 5.0,
            "N": 151,
        }
        self.grid_specs = {"kNrm": kNrm_grid, "cNrm": cNrm_grid}
        self.grid_specs_alt = {"kNrm": kNrm_grid_alt, "cNrm": cNrm_grid}
        self.grid_specs_ult = {"kNrm": kNrm_grid_ult, "cNrm": cNrm_grid}

    def test_sim_match(self):
        self.agent.initialize_sim()
        self.agent.simulate()
        self.agent.initialize_sym()
        self.agent.symulate()

        C0 = np.mean(self.agent.history["cNrm"], axis=1)
        C1 = np.mean(self.agent.hystory["cNrm"], axis=1)
        A0 = np.mean(self.agent.history["aNrm"], axis=1)
        A1 = np.mean(self.agent.hystory["aNrm"], axis=1)
        P0 = np.mean(self.agent.history["pLvl"], axis=1)
        P1 = np.mean(self.agent.hystory["pLvl"], axis=1)

        C_pct_diff = (C1 - C0) / C0
        A_pct_diff = (A1 - A0) / A0
        P_pct_diff = (P1 - P0) / P0

        # Check whether means are similar after 100 periods
        self.assertTrue(np.abs(C_pct_diff[-1]) < 0.01)
        self.assertTrue(np.abs(A_pct_diff[-1]) < 0.01)
        self.assertTrue(np.abs(P_pct_diff[-1]) < 0.01)

    def test_make_transition_matrices(self):
        self.agent.initialize_sym()
        self.agent._simulator.make_transition_matrices(self.grid_specs, norm="PermShk")
        trans_array = self.agent._simulator.trans_arrays[0]

        # Verify that it's a Markov matrix
        self.assertTrue(np.all(np.isclose(np.sum(trans_array, axis=1), 1.0)))

        # Find the steady state distribution and long run average consumption
        self.agent._simulator.find_steady_state()
        cNrm_avg = self.agent._simulator.get_long_run_average("cNrm")
        self.assertTrue(np.isreal(cNrm_avg))

    def test_make_basic_SSJ(self):
        self.agent.initialize_sym()  # trigger storing backup

        # Make SSJs w.r.t. interest factor
        dC_dR, dA_dR = self.agent.make_basic_SSJ(
            "Rfree",
            ["cNrm", "aNrm"],
            self.grid_specs,
            norm="G",
            offset=True,
            verbose=True,
        )

        # Test the plotting tool
        plot_SSJ(dC_dR, [0, 10, 30, 50, 80], "consumption", "interest rate")

        # Verify that all of the SSJs return near zero (for shocks < 100 periods ahead)
        self.assertTrue(np.all(np.isclose(dC_dR[-1, :100], 0.0)))
        self.assertTrue(np.all(np.isclose(dA_dR[-1, :100], 0.0)))

        # Calculate the shock responses "manually" and make sure they match
        resp_C, resp_A = self.agent.calc_impulse_response_manually(
            "Rfree",
            ["cNrm", "aNrm"],
            self.grid_specs,
            s=50,
            norm="G",
            offset=True,
            verbose=True,
        )
        # The two methods agree to about 1.2e-5 on consumption and 1e-4 on assets,
        # the same under every weighting (norm None, 'G', and 'PermShk' as the
        # trend convention); the old atol of 1e-5 sat at that edge.
        self.assertTrue(np.all(np.isclose(resp_C, dC_dR[:, 50], atol=2e-5)))
        self.assertTrue(np.all(np.isclose(resp_A, dA_dR[:, 50], atol=5e-4)))

    def test_make_LC_SSJ(self):
        agent = IndShockConsumerType(**init_lifecycle)

        # Define grid specifications
        wealth_grid = {"min": 0.0, "max": 30.0, "N": 150, "order": 2.0}
        con_grid = {"min": 0.0, "max": 10.0, "N": 201}
        my_grid_specs = {"kNrm": wealth_grid, "cNrm": con_grid}

        # Make a life-cycle SSJ
        J_A_R, J_C_R = agent.make_basic_SSJ(
            "Rfree",
            ["aNrm", "cNrm"],
            my_grid_specs,
            offset=True,
            norm="PermShk",
            trend="PermGroFac",
            newborn_growth=agent.PermGroFacAgg,  # the growing economy it simulates
            verbose=True,
        )

        self.assertTrue(np.all(np.isreal(J_A_R)))
        self.assertTrue(np.all(np.isreal(J_C_R)))

    def test_grid_formats(self):
        # Check that we get the same results for similar grids
        SSJ_base = self.agent.make_basic_SSJ(
            "Rfree",
            "cNrm",
            self.grid_specs,
            norm="G",
            offset=True,
        )

        SSJ_alt = self.agent.make_basic_SSJ(
            "Rfree",
            "cNrm",
            self.grid_specs_alt,
            norm="G",
            offset=True,
        )

        SSJ_ult = self.agent.make_basic_SSJ(
            "Rfree",
            "cNrm",
            self.grid_specs_ult,
            norm="G",
            offset=True,
        )

        self.assertTrue(np.all(np.isclose(SSJ_base, SSJ_alt, atol=1e-4)))
        self.assertTrue(np.all(np.isclose(SSJ_base, SSJ_ult, atol=1e-4)))

    def test_SSJ_no_list(self):
        self.agent.make_basic_SSJ(
            "BoroCnstArt",
            "cNrm",
            self.grid_specs,
            norm="G",
            offset=True,
            eps=-0.001,
        )

        self.agent.make_basic_SSJ(
            "PermShkStd",
            "cNrm",
            self.grid_specs,
            norm="G",
            offset=True,
            eps=-0.001,
            construct=["IncShkDstn", "PermShkDstn", "TranShkDstn"],
        )

    def test_describe_model(self):
        self.agent.describe_model()  # check that it doesn't crash

    def test_SSJ_errors(self):
        # No grid provided
        MyType = IndShockConsumerType(cycles=0)
        self.assertRaises(
            ValueError,
            MyType.make_basic_SSJ,
            "Rfree",
            "cNrm",
            {"kNrm": self.grid_specs["kNrm"]},
        )

        # Non-existent shock
        self.assertRaises(
            ValueError, MyType.make_basic_SSJ, "Rboro", "cNrm", self.grid_specs
        )

        # Invalid shock
        self.assertRaises(
            TypeError, MyType.make_basic_SSJ, "IncShkDstn", "cNrm", self.grid_specs
        )

    def test_MSR_errors(self):
        # Not infinite horizon
        MyType = IndShockConsumerType()
        self.assertRaises(
            ValueError, MyType.calc_impulse_response_manually, "Rfree", "cNrm", None
        )

        # No grid provided
        MyType = IndShockConsumerType(cycles=0)
        self.assertRaises(
            ValueError,
            MyType.calc_impulse_response_manually,
            "Rfree",
            "cNrm",
            {"kNrm": self.grid_specs["kNrm"]},
        )

        # Non-existent shock
        self.assertRaises(
            ValueError,
            MyType.calc_impulse_response_manually,
            "Rboro",
            "cNrm",
            self.grid_specs,
        )

        # Invalid shock
        self.assertRaises(
            TypeError,
            MyType.calc_impulse_response_manually,
            "IncShkDstn",
            "cNrm",
            self.grid_specs,
        )

    def test_simulate_shock_by_grids(self):
        MyType = IndShockConsumerType(cycles=0)
        MyType.solve()
        MyType.initialize_sym()
        T = 200
        my_grids = {
            "kNrm": {"min": 0.0, "max": 30.0, "N": 501, "order": 2.5},
            "cNrm": {"min": 0.0, "max": 3.0, "N": 301},
        }

        MyType._simulator.make_transition_matrices(my_grids, norm="PermShk")
        MyType._simulator.simulate_shock_by_grids(
            "aNrm", T, "aNrm * 1.1", calc_dstn=True
        )
        A_avg = MyType._simulator.history_avg["aNrm"]
        A_dstn = MyType._simulator.history_dstn["aNrm"]
        A_LR = MyType._simulator.get_long_run_average("aNrm")
        self.assertEqual(A_avg.size, T)
        self.assertEqual(A_dstn.shape[0], 501)
        self.assertEqual(A_dstn.shape[1], T)
        self.assertTrue(np.all(np.isreal(A_avg)))
        self.assertTrue(np.all(np.isreal(A_dstn)))
        self.assertTrue(np.all(np.isclose(np.sum(A_dstn, axis=0), 1.0)))
        self.assertAlmostEqual(A_avg[-1], A_LR)

    def test_simulate_shock_custom_dstn(self):
        MyType = IndShockConsumerType(cycles=0)
        MyType.solve()
        MyType.initialize_sym()
        T = 200
        my_grids = {
            "kNrm": {"min": 0.0, "max": 30.0, "N": 501, "order": 2.5},
            "cNrm": {"min": 0.0, "max": 3.0, "N": 301},
        }

        # Make a rather extreme custom distribution
        my_dstn = np.zeros(501)
        my_dstn[0] = 0.5
        my_dstn[-1] = 0.5

        MyType._simulator.make_transition_matrices(my_grids, norm="PermShk")
        MyType._simulator.find_steady_state()
        MyType._simulator.simulate_shock_by_grids("aNrm", T, from_dstn=my_dstn)
        A_avg = MyType._simulator.history_avg["aNrm"]
        A_LR = MyType._simulator.get_long_run_average("aNrm")
        self.assertEqual(A_avg.size, T)
        self.assertTrue(np.all(np.isreal(A_avg)))
        self.assertAlmostEqual(A_avg[-1], A_LR)

    def test_SSbyG_errors(self):
        MyType = IndShockConsumerType(cycles=0)
        MyType.solve()
        MyType.initialize_sym()
        T = 200
        my_grids = {
            "kNrm": {"min": 0.0, "max": 30.0, "N": 501, "order": 2.5},
            "cNrm": {"min": 0.0, "max": 3.0, "N": 301},
        }

        self.assertRaises(  # run before transition matrices exist
            KeyError,
            MyType._simulator.simulate_shock_by_grids,
            ["aNrm"],
            T,
            "aNrm * 1.1",
        )
        MyType._simulator.make_transition_matrices(my_grids, norm="PermShk")
        self.assertRaises(  # run without any shock
            ValueError, MyType._simulator.simulate_shock_by_grids, ["aNrm"], T
        )
        self.assertRaises(  # run with no output
            ValueError,
            MyType._simulator.simulate_shock_by_grids,
            ["aNrm"],
            T,
            "aNrm * 1.1",
            calc_avg=False,
        )
        self.assertRaises(  # run with invalid operator
            ValueError,
            MyType._simulator.simulate_shock_by_grids,
            ["aNrm"],
            T,
            "aNrm / 1.1",
        )
        self.assertRaises(  # try to use non-continuation state
            KeyError,
            MyType._simulator.simulate_shock_by_grids,
            ["aNrm"],
            T,
            "mNrm * 1.1",
        )
        self.assertRaises(  # try to use invalid number
            ValueError,
            MyType._simulator.simulate_shock_by_grids,
            ["aNrm"],
            T,
            "aNrm * 1.ae1",
        )
        bad_grid = np.zeros(501)
        bad_grid[0] = 0.5
        self.assertRaises(  # grid doesn't sum to 1
            ValueError,
            MyType._simulator.simulate_shock_by_grids,
            ["aNrm"],
            T,
            from_dstn=bad_grid,
        )
        bad_grid = np.zeros(502)
        bad_grid[0] = 0.5
        bad_grid[-1] = 0.5
        self.assertRaises(  # grid has wrong size
            ValueError,
            MyType._simulator.simulate_shock_by_grids,
            ["aNrm"],
            T,
            from_dstn=bad_grid,
        )


class testsForGridDiagnostics(unittest.TestCase):
    """
    The grid diagnostics of the model-file simulator: the closed-class count of the
    transition chain, the mass at the ends of each continuous arrival grid, and the
    warnings find_steady_state() and simulate_shock_by_grids() raise from them.
    """

    def _simulator(self, agent, kmax, N=201, norm="G"):
        agent.initialize_sym()
        X = agent._simulator
        grids = {
            "kNrm": {"min": 0.0, "max": kmax, "N": N, "nest": 3},
            "cNrm": {"min": 0.0, "max": 5.0, "N": 201},
        }
        if "zPrev" in X.periods[0].arrival:
            grids["zPrev"] = {"N": agent.MrkvArray[0].shape[0]}
        X.make_transition_matrices(grids, norm=norm)
        return X

    def test_covering_grid_is_quiet(self):
        agent = IndShockConsumerType(cycles=0, tolerance=1e-10)
        agent.solve()
        X = self._simulator(agent, kmax=40.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            X.find_steady_state()
        coverage = X.get_grid_coverage()
        self.assertIn("kNrm", coverage)
        self.assertLess(coverage["kNrm"]["top"], 1e-8)
        self.assertLess(X.steady_state_residual, 1e-10)
        n_closed, n_components, labels = X.check_irreducibility()
        self.assertEqual(n_closed, 1)
        self.assertEqual(labels.size, X.steady_state_dstn.size)

    def test_binding_grid_top_warns(self):
        agent = IndShockConsumerType(cycles=0, tolerance=1e-10)
        agent.solve()
        X = self._simulator(agent, kmax=1.0)
        with self.assertWarns(UserWarning):
            X.find_steady_state()
        self.assertGreater(X.get_grid_coverage()["kNrm"]["top"], 1e-2)
        # and the check can be switched off
        X = self._simulator(agent, kmax=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            X.find_steady_state(grid_mass_tol=None)

    def test_shock_past_the_grid_top_warns(self):
        agent = IndShockConsumerType(cycles=0, tolerance=1e-10)
        agent.solve()
        X = self._simulator(agent, kmax=40.0)
        X.find_steady_state()
        with self.assertWarns(UserWarning):
            X.simulate_shock_by_grids("cNrm", 5, shock="aNrm + 100")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            X.simulate_shock_by_grids("cNrm", 5, shock="aNrm + 0.01")

    def test_reducible_chain_is_detected(self):
        # two absorbing discrete states with no mortality: two closed classes
        agent = MarkovConsumerType(
            cycles=0,
            Mrkv_p11=[1.0],
            Mrkv_p22=[1.0],
            LivPrb=[np.array([1.0, 1.0])],
            PermGroFac=[np.array([1.0, 1.0])],
            tolerance=1e-8,
        )
        agent.solve()
        X = self._simulator(agent, kmax=40.0, N=101, norm=None)
        with self.assertWarns(UserWarning):
            X.find_steady_state()
        n_closed, n_components, labels = X.check_irreducibility()
        self.assertEqual(n_closed, 2)
        # a mixing chain on the same grid has one
        mixing = MarkovConsumerType(
            cycles=0,
            LivPrb=[np.array([1.0, 1.0])],
            PermGroFac=[np.array([1.0, 1.0])],
            tolerance=1e-8,
        )
        mixing.solve()
        Y = self._simulator(mixing, kmax=40.0, N=101, norm=None)
        Y.find_steady_state()
        self.assertEqual(Y.check_irreducibility()[0], 1)


class testFindTarget(unittest.TestCase):
    def setUp(self):
        ThisType = IndShockConsumerType(cycles=0)
        ThisType.solve()
        ThisType.unpack("cFunc")
        self.agent = ThisType

    def test_match_handcrafted(self):
        ThisType = self.agent
        m_targ_old = ThisType.bilt["mNrmTrg"]
        m_targ_new = ThisType.find_target("mNrm")
        self.assertAlmostEqual(m_targ_old, m_targ_new, places=6)

    def test_risky_asset_type(self):
        RiskyType = RiskyAssetConsumerType(
            cycles=0, RiskyShareFixed=False, CRRA=5.0, Rfree=[1.02], RiskyAvg=1.04
        )
        RiskyType.solve()
        m_targ = RiskyType.find_target("mNrm")
        self.assertFalse(np.isnan(m_targ))  # did it succeed?

    def test_persistent_type(self):
        PersistentType = PersistentShockConsumerType(cycles=0)
        PersistentType.solve()
        m_targ = PersistentType.find_target("mLvl", pLvl=1.0)
        self.assertFalse(np.isnan(m_targ))  # did it succeed?

    def test_invalid(self):
        # Must be infinite horizon
        FiniteType = IndShockConsumerType(cycles=10)
        FiniteType.solve()
        self.assertRaises(ValueError, FiniteType.find_target, "mNrm")

        # Non-existent target variable
        MyType = self.agent
        self.assertRaises(ValueError, MyType.find_target, "mLvl")

        # Non-existent fixed variable
        self.assertRaises(ValueError, MyType.find_target, "mLvl", blorpity=5.0)

        # Unsolved type
        ThisType = IndShockConsumerType(cycles=0, DiscFac=1.0)
        self.assertRaises(AttributeError, ThisType.find_target, "mNrm")

        # Non-existent target
        ThisType.solve()
        m_targ = ThisType.find_target("mNrm")
        self.assertTrue(np.isnan(m_targ))  # too patient for target to exist


class testGridSimulation(unittest.TestCase):
    def setUp(self):
        # Specify some choices
        birth_age = 25
        death_age = 110
        adjust_infl_to = 1992
        income_calib = Cagetti_income
        education = "College"

        # Income specification
        income_params = parse_income_spec(
            age_min=birth_age,
            age_max=death_age,
            adjust_infl_to=adjust_infl_to,
            **income_calib[education],
            SabelhausSong=True,
        )

        LivPrb = parse_ssa_life_table(
            female=True,
            cross_sec=True,
            year=2004,
            age_min=birth_age,
            age_max=death_age,
        )

        # Parameters related to the number of periods implied by the calibration
        time_params = parse_time_params(age_birth=birth_age, age_death=death_age)

        # Make a dictionary for our lifecycle agent
        lifecycle_dict = {}
        lifecycle_dict.update(income_params)
        lifecycle_dict["LivPrb"] = LivPrb
        lifecycle_dict.update(time_params)
        lifecycle_dict["Rfree"] = lifecycle_dict["T_cycle"] * [1.02]
        # The income specification carries its yearly trend as PermGroFacAgg; the
        # model-file simulator places newborns at a fixed level, so choose the
        # stationary economy explicitly (see HARK.SSJutils, Two economies)
        lifecycle_dict["PermGroFacAgg"] = 1.0

        kNrm_grid = {
            "min": 0.0,
            "max": 200.0,
            "N": 801,
        }
        cNrm_grid = {
            "min": 0.0,
            "max": 15.0,
            "N": 251,
        }
        self.grid_specs = {"kNrm": kNrm_grid, "cNrm": cNrm_grid}

        # Make and solve a lifecycle agent type
        self.agent = IndShockConsumerType(**lifecycle_dict, T_sim=85)
        self.agent.solve()
        self.agent.track_vars = ["aNrm", "cNrm", "pLvl"]

    def test_LC_grid_simulation(self):
        self.agent.initialize_sym(stop_dead=False)

        # Make mean trajectories of normalized assets and consumption by grid method
        self.agent._simulator.make_transition_matrices(self.grid_specs)
        self.agent._simulator.simulate_cohort_by_grids(["cNrm", "aNrm"])
        grid_sim_C = self.agent._simulator.history_avg["cNrm"]
        grid_sim_A = self.agent._simulator.history_avg["aNrm"]

        # Make mean trajectories of normalized assets and consumption by Monte Carlo
        self.agent.symulate()
        MC_sim_C = np.mean(self.agent.hystory["cNrm"], axis=1)
        MC_sim_A = np.mean(self.agent.hystory["aNrm"], axis=1)

        # Verify that they're close together at all ages
        self.assertTrue(np.all(np.abs(grid_sim_A[:-1] - MC_sim_A) < 0.03))
        self.assertTrue(np.all(np.abs(grid_sim_C[:-1] - MC_sim_C) < 0.005))

    def test_LC_grid_dstn_generation(self):
        self.agent.initialize_sym(stop_dead=False)

        # Make mean trajectories of normalized assets and consumption by grid method
        self.agent._simulator.make_transition_matrices(self.grid_specs)
        self.agent._simulator.simulate_cohort_by_grids(["cNrm", "aNrm"], calc_dstn=True)


class testMarkovEvents(unittest.TestCase):
    # This runs some simple tests to cover parts of the simulator that are only
    # reached by the "Markov"-type models

    def setUp(self):
        self.agent = MarkovConsumerType(
            cycles=0,
            T_sim=100,
            PermShkCount=3,
            TranShkCount=3,
        )
        self.agent.solve()
        kNrm_grid = {
            "min": 0.0,
            "max": 100.0,
            "N": 301,
        }
        cNrm_grid = {
            "min": 0.0,
            "max": 15.0,
            "N": 201,
        }
        Mrkv_grid = {"N": 2}
        self.grid_specs = {"kNrm": kNrm_grid, "cNrm": cNrm_grid, "zPrev": Mrkv_grid}

    def test_simulation(self):
        self.agent.track_vars = ["aNrm", "cNrm", "Mrkv"]
        self.agent.initialize_sym()
        self.agent.symulate()

    def test_markov_SSJ(self):
        dC_dp1, dA_dp1 = self.agent.make_basic_SSJ(
            "Mrkv_p11",
            ["cNrm", "aNrm"],
            self.grid_specs,
            norm="G",
            offset=True,
            T_max=100,
        )

    def test_common(self):
        self.agent.track_vars = ["aNrm", "cNrm", "Mrkv"]
        self.agent.initialize_sym(common="Mrkv")
        self.agent.symulate()

        Mrkv_hist = self.agent.hystory["Mrkv"]
        for t in range(self.agent.T_sim):
            self.assertTrue(np.all(Mrkv_hist[t, :] == Mrkv_hist[t, 0]))

    def test_discrete_grid_from_the_data(self):
        # An outcome with no grid size gets one value for each state, so its
        # matrix is the one with the size given.
        self.agent.initialize_sym()
        sim = self.agent._simulator
        matrices = []
        for spec in ({"N": 2}, {}):
            sim.make_transition_matrices({**self.grid_specs, "Mrkv": spec})
            matrices.append(sim.periods[0].matrices["Mrkv"])
        np.testing.assert_array_equal(matrices[1], matrices[0])


class testsForMassOnGrids(unittest.TestCase):
    """
    Probability mass cast onto a grid keeps its total and its mean by arrival state.
    """

    def setUp(self):
        rng = np.random.default_rng(0)
        self.J = 4
        self.vals = rng.uniform(1.0, 9.0, 500)
        self.pmv = rng.random(500)
        self.origins = rng.integers(0, self.J, 500)

    def sum_by_origin(self, x):
        return np.array([np.sum(x[self.origins == j]) for j in range(self.J)])

    def check_grid(self, func, grid, *extra):
        # values at the gridpoints are the ones where an index formula can round
        self.vals[: grid.size] = grid
        probs, idx, alpha = func(
            self.vals, self.pmv, self.origins, grid, self.J, *extra
        )
        mass = self.sum_by_origin(self.pmv)
        mean = self.sum_by_origin(self.pmv * self.vals)
        np.testing.assert_allclose(probs.sum(axis=1), mass, rtol=1e-12)
        np.testing.assert_allclose(probs @ grid, mean, rtol=1e-12)
        on_grid = (1.0 - alpha) * grid[idx] + alpha * grid[idx + 1]
        np.testing.assert_allclose(on_grid, self.vals, rtol=1e-12)

    def test_polynomial_grid(self):
        grid = make_polynomial_grid(0.0, 10.0, 30, 3)
        self.check_grid(aggregate_blobs_onto_polynomial_grid, grid, 3)

    def test_exponential_grid(self):
        grid = make_grid_exp_mult(0.0, 10.0, 30, 2)
        self.check_grid(aggregate_blobs_onto_exponential_grid, grid, 2)

    def test_custom_grid(self):
        grid = np.append(np.linspace(0.0, 2.0, 20), [3.0, 7.0, 10.0])
        self.check_grid(aggregate_blobs_onto_custom_grid, grid)

    def test_values_outside_the_grid(self):
        grid = np.array([0.0, 1.0, 2.0])
        probs, idx, alpha = aggregate_blobs_onto_custom_grid(
            np.array([-5.0, 5.0]), np.array([0.3, 0.7]), np.array([0, 1]), grid, 2
        )
        np.testing.assert_array_equal(probs, [[0.3, 0.0, 0.0], [0.0, 0.0, 0.7]])
        np.testing.assert_array_equal(idx, [0, 1])
        np.testing.assert_array_equal(alpha, [0.0, 1.0])

    def test_discrete_value_outside_the_grid(self):
        with self.assertRaisesRegex(ValueError, "outside its grid of 2 values"):
            aggregate_blobs_onto_discrete_grid(
                np.array([0, 2]), np.array([0.5, 0.5]), np.array([0, 0]), 2, 1
            )


class testsForIncomeWeightedMeasure(unittest.TestCase):
    """
    The Harmenberg (income-weighted) measure under mortality with permanent income
    growth: weighting by the growth of the normalized level (norm='G') with newborns
    entering at the complement of the surviving mass. Closed-form, identity, option,
    Monte Carlo and error-path tests.
    """

    @classmethod
    def setUpClass(cls):
        cls.solved_agent = IndShockConsumerType(cycles=0, tolerance=1e-12)
        cls.solved_agent.solve()

    def setUp(self):
        self.agent = deepcopy(self.solved_agent)
        self.grid_specs = {
            "kNrm": {"min": 0.0, "max": 40.0, "N": 301, "order": 2.5},
            "cNrm": {"min": 0.0, "max": 3.0, "N": 201},
        }

    def _matrices(self, agent, **kwargs):
        agent.initialize_sym()
        X = agent._simulator
        X.make_transition_matrices(self.grid_specs, **kwargs)
        X.find_steady_state()
        return X

    def test_newborn_share_matches_closed_form(self):
        # With survival L and growth G, the newborns' share of the stationary
        # income-weighted mass is 1 - L*G, whatever the grid.
        X = self._matrices(self.agent, norm="G")
        share = np.dot(X.steady_state_dstn, X.newborn_shares[0])
        L = float(self.agent.LivPrb[0])
        G = float(self.agent.PermGroFac[0])
        self.assertAlmostEqual(share, 1.0 - L * G, places=10)
        self.assertTrue(np.all(np.isclose(np.sum(X.trans_arrays[0], axis=1), 1.0)))

    def test_long_run_dstn_is_stochastic_under_norm(self):
        X = self._matrices(self.agent, norm="G")
        self.assertAlmostEqual(np.sum(X.get_long_run_dstn("cNrm")), 1.0, places=12)

    def test_norm_G_equals_PermShk_without_growth(self):
        agent = IndShockConsumerType(cycles=0, tolerance=1e-12, PermGroFac=[1.0])
        agent.solve()
        X0 = self._matrices(deepcopy(agent), norm="PermShk")
        X1 = self._matrices(deepcopy(agent), norm="G")
        self.assertTrue(np.allclose(X0.trans_arrays[0], X1.trans_arrays[0], atol=1e-14))
        self.assertAlmostEqual(
            X0.get_long_run_average("cNrm"), X1.get_long_run_average("cNrm"), places=12
        )

    def test_trend_option_reproduces_shock_only_weighting(self):
        # When newborns inherit all of the growth, weighting by the shock alone is
        # exact and newborn_growth=PermGroFac must reproduce it.
        G = float(self.agent.PermGroFac[0])
        X0 = self._matrices(deepcopy(self.agent), norm="PermShk")
        X1 = self._matrices(deepcopy(self.agent), norm="G", newborn_growth=G)
        self.assertTrue(np.allclose(X0.trans_arrays[0], X1.trans_arrays[0], atol=1e-14))
        self.assertAlmostEqual(
            X0.get_long_run_average("aNrm"), X1.get_long_run_average("aNrm"), places=10
        )

    def test_income_weighted_mean_matches_monte_carlo(self):
        # Ground truth: simulate the population, weight each agent by its permanent
        # income. The fixed measure matches; weighting by the shock alone is biased.
        X_fix = self._matrices(deepcopy(self.agent), norm="G")
        X_old = self._matrices(deepcopy(self.agent), norm="PermShk")
        a_fix = X_fix.get_long_run_average("aNrm")
        a_old = X_old.get_long_run_average("aNrm")
        sim = deepcopy(self.agent)
        sim.AgentCount = 10000
        sim.T_sim = 300
        sim.seed = 31415
        sim.track_vars = ["pLvl", "aNrm"]
        sim.initialize_sim()
        sim.simulate()
        P = sim.history["pLvl"][-100:]
        A = sim.history["aNrm"][-100:]
        a_mc = np.sum(P * A) / np.sum(P)
        self.assertLess(abs(a_fix - a_mc) / a_mc, 0.015)
        self.assertLess(abs(a_fix - a_mc), abs(a_old - a_mc))

    def test_no_mortality_with_growth_uses_the_trend(self):
        # without deaths there are no newborns; the cross-section is stationary
        # relative to the growth trend, so norm='G' must reproduce the shock-only
        # weighting (exact in that case) rather than raise
        agent = IndShockConsumerType(
            cycles=0, tolerance=1e-12, LivPrb=[1.0], PermGroFac=[1.01]
        )
        agent.solve()
        X0 = self._matrices(deepcopy(agent), norm="PermShk")
        X1 = self._matrices(deepcopy(agent), norm="G")
        self.assertTrue(np.allclose(X0.trans_arrays[0], X1.trans_arrays[0], atol=1e-13))
        self.assertAlmostEqual(
            X0.get_long_run_average("cNrm"), X1.get_long_run_average("cNrm"), places=10
        )
        self.assertEqual(float(np.sum(X1.newborn_shares[0])), 0.0)

    def test_raises_when_growth_outpaces_mortality(self):
        agent = IndShockConsumerType(
            cycles=0, tolerance=1e-8, LivPrb=[0.995], PermGroFac=[1.01]
        )
        agent.solve()
        agent.initialize_sym()
        with self.assertRaises(ValueError):
            agent._simulator.make_transition_matrices(self.grid_specs, norm="G")

    def test_basic_SSJ_under_norm_G(self):
        agent = IndShockConsumerType(cycles=0, tolerance=1e-12, PermGroFac=[1.0])
        agent.solve()
        J0 = deepcopy(agent).make_basic_SSJ(
            "Rfree",
            "cNrm",
            self.grid_specs,
            T_max=40,
            norm="PermShk",
            offset=True,
            solved=True,
        )
        J1 = deepcopy(agent).make_basic_SSJ(
            "Rfree",
            "cNrm",
            self.grid_specs,
            T_max=40,
            norm="G",
            offset=True,
            solved=True,
        )
        self.assertTrue(np.allclose(J0, J1, atol=1e-10))
        J2 = deepcopy(self.agent).make_basic_SSJ(
            "Rfree",
            "cNrm",
            self.grid_specs,
            T_max=40,
            norm="G",
            offset=True,
            solved=True,
        )
        self.assertEqual(J2.shape, (40, 40))
        self.assertTrue(np.all(np.isfinite(J2)))


class testsForLifeCycleWeightedMeasure(unittest.TestCase):
    """
    The income-weighted measure in the life-cycle Jacobian helper: a birth
    cohort's weighted mass carries the deterministic growth by age, so norm='G'
    with no trend adjustment agrees with norm='PermShk' plus trend='PermGroFac'
    for shocks that leave the income process alone, the masses match their
    closed form, and a shock to the growth factor moves the masses.
    """

    T = 10

    @classmethod
    def setUpClass(cls):
        params = deepcopy(init_lifecycle)
        for key in ["PermShkStd", "TranShkStd", "Rfree", "LivPrb", "PermGroFac"]:
            params[key] = list(params[key][: cls.T])
        params["T_cycle"] = cls.T
        params["T_age"] = cls.T
        # The calibration carries a yearly trend as PermGroFacAgg (1.016): the
        # stationary economy (every cohort born at the same level) is the base
        # case here, the secular one (each cohort born 1.6 percent richer) is the
        # same solved agent with the switch set back; the solution does not
        # depend on it.
        cls.trend = float(params["PermGroFacAgg"])
        params["PermGroFacAgg"] = 1.0
        cls.solved_agent = IndShockConsumerType(**params)
        cls.solved_agent.solve()
        cls.secular_agent = deepcopy(cls.solved_agent)
        cls.secular_agent.PermGroFacAgg = cls.trend
        cls.grid_specs = {
            "kNrm": {"min": 0.0, "max": 30.0, "N": 100, "order": 2.0},
            "cNrm": {"min": 0.0, "max": 10.0, "N": 101},
        }

    def _cohort_masses(self, norm):
        agent = deepcopy(self.solved_agent)
        agent.initialize_sym()
        X = agent._simulator
        X.make_transition_matrices(self.grid_specs, norm, for_t=range(self.T))
        dstns = _lc_cohort_dstns(X.newborn_dstn, X.trans_arrays, X.surviving_mass)
        return X, np.array([np.sum(d) for d in dstns])

    def test_blocks_expose_the_masses(self):
        # Each block reports the mass behind its arrival states: what its outcomes
        # carry (the row sum of every outcome matrix; one without norm) and what
        # its survivors carry, read from the "dead" matrix in that one place.
        for norm in [None, "PermShk", "G"]:
            agent = deepcopy(self.solved_agent)
            agent.initialize_sym()
            X = agent._simulator
            X.make_transition_matrices(self.grid_specs, norm, for_t=range(self.T))
            self.assertEqual(len(X.surviving_mass), self.T)
            self.assertEqual(len(X.outcome_mass), self.T)
            for t in range(self.T):
                dead = X.periods[t].matrices["dead"]
                expected = 1.0 - dead[:, 1] if norm is None else dead[:, 0]
                self.assertTrue(np.array_equal(X.surviving_mass[t], expected))
                for var in ["cNrm", "aNrm", "dead"]:
                    row_sums = np.sum(X.periods[t].matrices[var], axis=1)
                    self.assertTrue(
                        np.allclose(X.outcome_mass[t], row_sums, rtol=1e-12, atol=0.0)
                    )
                if norm is None:
                    self.assertTrue(
                        np.allclose(X.outcome_mass[t], 1.0, rtol=1e-12, atol=0.0)
                    )
                else:
                    self.assertTrue(np.all(X.surviving_mass[t] < X.outcome_mass[t]))

    def test_outcome_mass_is_the_age_zero_normalizer(self):
        # Under norm the life-cycle Jacobians are expressed per unit of the newborn
        # cohort's first-period level: the cohort's mass after the first period's
        # growth, which is the same number whichever outcome's matrix is summed
        # and is read from the block's outcome mass.
        agent = deepcopy(self.solved_agent)
        agent.initialize_sym()
        X = agent._simulator
        X.make_transition_matrices(self.grid_specs, "G", for_t=range(self.T))
        d0 = X.newborn_dstn
        from_mass = float(np.dot(d0, X.outcome_mass[0]))
        self.assertGreater(from_mass, 1.0)
        for var in ["cNrm", "aNrm", "dead"]:
            from_matrix = float(np.sum(np.dot(d0, X.periods[0].matrices[var])))
            self.assertAlmostEqual(from_mass, from_matrix, delta=1e-12 * from_mass)

    def test_the_choice_of_economy_is_explicit(self):
        # PermGroFacAgg is the switch between the stationary economy (every cohort
        # born at the same level) and the secular one (each cohort born a factor
        # richer, init_lifecycle's calibrated 1.6 percent per year). The Jacobians
        # follow the agent's choice and refuse to describe another economy.
        self.assertNotEqual(self.trend, 1.0)
        grids = self.grid_specs
        kwargs = dict(T_max=20, norm="G", offset=True, solved=True)
        # stationary agent: None means one, and one is accepted explicitly
        J_none = deepcopy(self.solved_agent).make_basic_SSJ(
            "Rfree", "cNrm", grids, **kwargs
        )
        J_one = deepcopy(self.solved_agent).make_basic_SSJ(
            "Rfree", "cNrm", grids, newborn_growth=1.0, **kwargs
        )
        self.assertTrue(np.array_equal(J_none, J_one))
        # the secular agent must be told which economy is meant
        with self.assertRaisesRegex(ValueError, "PermGroFacAgg is 1.01613"):
            deepcopy(self.secular_agent).make_basic_SSJ(
                "Rfree", "cNrm", grids, **kwargs
            )
        # and neither agent accepts the other economy's placement
        with self.assertRaisesRegex(ValueError, "does not match"):
            deepcopy(self.secular_agent).make_basic_SSJ(
                "Rfree", "cNrm", grids, newborn_growth=1.0, **kwargs
            )
        with self.assertRaisesRegex(ValueError, "does not match"):
            deepcopy(self.solved_agent).make_basic_SSJ(
                "Rfree", "cNrm", grids, newborn_growth=self.trend, **kwargs
            )
        # the secular economy, chosen: a different Jacobian, smaller in the
        # helper's units because older cohorts are relatively poorer
        J_sec = deepcopy(self.secular_agent).make_basic_SSJ(
            "Rfree", "cNrm", grids, newborn_growth=self.trend, **kwargs
        )
        self.assertTrue(np.all(np.isfinite(J_sec)))
        self.assertFalse(np.allclose(J_sec, J_one, rtol=1e-3, atol=0.0))
        self.assertLess(np.sum(J_sec[:, 0]), np.sum(J_one[:, 0]))

    def test_secular_economy_is_the_same_under_both_weightings(self):
        # Under the secular choice, weighting by the growth of the level agrees
        # with the shock weighting plus the trend factor, as under the stationary
        # choice (test below): the newborn trend enters both the same way.
        kw = dict(T_max=20, offset=True, solved=True, newborn_growth=self.trend)
        J_G = deepcopy(self.secular_agent).make_basic_SSJ(
            "Rfree", ["aNrm", "cNrm"], self.grid_specs, norm="G", **kw
        )
        J_P = deepcopy(self.secular_agent).make_basic_SSJ(
            "Rfree",
            ["aNrm", "cNrm"],
            self.grid_specs,
            norm="PermShk",
            trend="PermGroFac",
            **kw,
        )
        for a, b in zip(J_G, J_P):
            self.assertTrue(np.all(np.isfinite(a)))
            self.assertTrue(np.allclose(a, b, rtol=1e-8, atol=1e-10))

    def test_unweighted_trend_path_discounts_older_cohorts(self):
        # Without income weighting the cohort levels come from the trend factor
        # alone, so the newborn trend enters as a discount by age: a cohort born
        # a periods ago started trend**a below today's newborns. By age, the
        # secular Jacobian is the stationary one times that factor, exactly.
        kw = dict(
            T_max=20,
            offset=True,
            solved=True,
            norm=None,
            trend="PermGroFac",
            age_agg=False,
        )
        J_flat = deepcopy(self.solved_agent).make_basic_SSJ(
            "Rfree", "cNrm", self.grid_specs, **kw
        )
        J_sec = deepcopy(self.secular_agent).make_basic_SSJ(
            "Rfree", "cNrm", self.grid_specs, newborn_growth=self.trend, **kw
        )
        for a in range(self.T):
            self.assertTrue(
                np.allclose(J_sec[a], J_flat[a] / self.trend**a, rtol=1e-12, atol=0.0)
            )

    def test_symulate_refuses_only_population_style_runs(self):
        # The model-file simulator places newborns at a fixed level. A cohort-style
        # run of the secular agent follows one birth cohort and places no later
        # ones, so it proceeds; a population-style run would silently simulate
        # the stationary economy, so it is refused.
        agent = deepcopy(self.secular_agent)
        agent.AgentCount = 50
        agent.T_sim = 4
        agent.track_vars = ["cNrm"]
        agent.initialize_sym(stop_dead=False)
        agent.symulate()
        self.assertEqual(agent.hystory["cNrm"].shape, (4, 50))
        agent.initialize_sym()
        with self.assertRaisesRegex(ValueError, "growing economy"):
            agent.symulate()
        flat = deepcopy(self.solved_agent)
        flat.AgentCount = 50
        flat.T_sim = 4
        flat.track_vars = ["cNrm"]
        flat.initialize_sym()
        flat.symulate()
        self.assertEqual(flat.hystory["cNrm"].shape, (4, 50))

    def test_shock_only_weighting_needs_the_matching_trend(self):
        # norm='PermShk' without the trend factor treats the deterministic growth
        # as a trend that newborns inherit; the default infinite-horizon agent
        # (PermGroFac 1.01, PermGroFacAgg 1) does not simulate that economy, so
        # it is refused. Setting the switch to the deterministic growth makes it
        # that economy, in which the shock-only weighting is exact.
        agent = IndShockConsumerType(cycles=0, tolerance=1e-8)
        agent.solve()
        grids = {
            "kNrm": {"min": 0.0, "max": 30.0, "N": 60, "order": 2.0},
            "cNrm": {"min": 0.0, "max": 8.0, "N": 61},
        }
        kw = dict(T_max=10, offset=True, solved=True)
        with self.assertRaisesRegex(ValueError, "implied PermGroFacAgg of 1.01"):
            deepcopy(agent).make_basic_SSJ("Rfree", "cNrm", grids, norm="PermShk", **kw)
        agent.PermGroFacAgg = float(agent.PermGroFac[0])
        J_P = deepcopy(agent).make_basic_SSJ(
            "Rfree", "cNrm", grids, norm="PermShk", newborn_growth=1.0, **kw
        )
        J_G = deepcopy(agent).make_basic_SSJ(
            "Rfree",
            "cNrm",
            grids,
            norm="G",
            newborn_growth=agent.PermGroFacAgg,
            **kw,
        )
        self.assertTrue(np.allclose(J_P, J_G, rtol=1e-8, atol=1e-10))

    def test_cohort_masses_match_closed_form(self):
        # Under norm='G' the mass alive at age a, per unit of newborn arrival
        # mass, is the product over earlier ages of survival times the growth
        # factor (the shocks have mean one); under norm='PermShk', survival alone.
        X, masses_G = self._cohort_masses("G")
        liv = np.array([X.periods[t].content["LivPrb"] for t in range(self.T)])
        gro = np.array([X.periods[t].content["PermGroFac"] for t in range(self.T)])
        closed_G = np.concatenate(([1.0], np.cumprod(liv * gro)[:-1]))
        self.assertTrue(np.allclose(masses_G, closed_G, rtol=1e-10, atol=0.0))
        X, masses_P = self._cohort_masses("PermShk")
        closed_P = np.concatenate(([1.0], np.cumprod(liv)[:-1]))
        self.assertTrue(np.allclose(masses_P, closed_P, rtol=1e-10, atol=0.0))

    def test_growth_weighting_matches_shock_weighting_with_trend(self):
        # A shock that leaves the income process alone: the deterministic growth
        # is carried by the weighted masses (norm='G') or applied afterwards by
        # the trend factor (norm='PermShk', trend='PermGroFac'); same Jacobians.
        J_G_A, J_G_C = deepcopy(self.solved_agent).make_basic_SSJ(
            "Rfree",
            ["aNrm", "cNrm"],
            self.grid_specs,
            T_max=20,
            norm="G",
            offset=True,
            solved=True,
        )
        J_P_A, J_P_C = deepcopy(self.solved_agent).make_basic_SSJ(
            "Rfree",
            ["aNrm", "cNrm"],
            self.grid_specs,
            T_max=20,
            norm="PermShk",
            trend="PermGroFac",
            offset=True,
            solved=True,
        )
        self.assertTrue(np.all(np.isfinite(J_G_C)))
        self.assertTrue(np.allclose(J_G_C, J_P_C, rtol=1e-8, atol=1e-10))
        self.assertTrue(np.allclose(J_G_A, J_P_A, rtol=1e-8, atol=1e-10))

    def test_growth_shock_moves_the_weighted_mass(self):
        # A shock to the growth factor raises the income-weighted mass of every
        # later age (a level response). The growth weighting carries it; the
        # shock-only weighting with a fixed trend adjustment cannot, so its
        # Jacobian omits the level term and the summed response is smaller.
        J_G = deepcopy(self.solved_agent).make_basic_SSJ(
            "PermGroFac",
            "cNrm",
            self.grid_specs,
            T_max=20,
            norm="G",
            offset=True,
            solved=True,
        )
        J_P = deepcopy(self.solved_agent).make_basic_SSJ(
            "PermGroFac",
            "cNrm",
            self.grid_specs,
            T_max=20,
            norm="PermShk",
            trend="PermGroFac",
            offset=True,
            solved=True,
        )
        self.assertTrue(np.all(np.isfinite(J_G)))
        self.assertFalse(np.allclose(J_G, J_P, rtol=1e-6, atol=1e-8))
        self.assertGreater(np.sum(J_G), np.sum(J_P))


class testsForGhostRun(unittest.TestCase):
    """
    The ghost option of make_basic_SSJ: differencing the perturbed finite-horizon
    chain against an unperturbed chain of the same length instead of against the
    long run solution, which removes the long run solve's residual from the SSJ.
    """

    def setUp(self):
        self.grid_specs = {
            "kNrm": {"min": 0.0, "max": 60.0, "N": 201, "nest": 3},
            "cNrm": {"min": 0.0, "max": 4.0, "N": 201},
        }
        # a patient household (growth-patience factor 0.9997): the long run solve
        # at the default tolerance leaves a residual that the backward chain keeps
        # converging away from
        self.patient = dict(cycles=0, DiscFac=0.99, LivPrb=[0.98], PermGroFac=[1.0])

    def _ssj(self, agent, ghost, T_max=100):
        return deepcopy(agent).make_basic_SSJ(
            "Rfree",
            "cNrm",
            self.grid_specs,
            T_max=T_max,
            norm="G",
            offset=True,
            solved=True,
            ghost=ghost,
        )

    def test_ghost_is_identity_when_long_run_is_converged(self):
        agent = IndShockConsumerType(cycles=0, tolerance=1e-12)
        agent.solve()
        J0 = self._ssj(agent, False)
        J1 = self._ssj(agent, True)
        self.assertLess(np.max(np.abs(J1 - J0)) / np.max(np.abs(J0)), 1e-8)

    def test_ghost_removes_the_long_run_residual(self):
        loose = IndShockConsumerType(tolerance=1e-6, **self.patient)
        loose.solve()
        tight = IndShockConsumerType(tolerance=1e-10, **self.patient)
        tight.solve()
        J_ref = self._ssj(tight, False)
        J_naive = self._ssj(loose, False)
        J_ghost = self._ssj(loose, True)
        scale = np.max(np.abs(J_ref))
        # without the ghost the residual, divided by eps, dominates the far-horizon columns
        self.assertGreater(np.max(np.abs(J_naive - J_ref)) / scale, 0.1)
        # with it the loosely converged long run gives the tightly converged answer
        self.assertLess(np.max(np.abs(J_ghost - J_ref)) / scale, 1e-3)

    def test_manual_response_with_ghost(self):
        # the manual (one-column) path with a ghost: a loosely converged long run
        # reproduces the tightly converged manual path, and matches the ghost SSJ
        # at date 0, the hardest date for the two constructions to agree on
        loose = IndShockConsumerType(tolerance=1e-6, **self.patient)
        loose.solve()
        tight = IndShockConsumerType(tolerance=1e-10, **self.patient)
        tight.solve()
        kw = dict(s=0, T_max=100, norm="G", offset=True, solved=True)
        ref = deepcopy(tight).calc_impulse_response_manually(
            "Rfree", "cNrm", self.grid_specs, ghost=False, **kw
        )
        naive = deepcopy(loose).calc_impulse_response_manually(
            "Rfree", "cNrm", self.grid_specs, ghost=False, **kw
        )
        ghost = deepcopy(loose).calc_impulse_response_manually(
            "Rfree", "cNrm", self.grid_specs, ghost=True, **kw
        )
        scale = np.max(np.abs(ref))
        self.assertGreater(np.max(np.abs(naive - ref)) / scale, 0.1)
        self.assertLess(np.max(np.abs(ghost - ref)) / scale, 1e-3)
        # and it is consistent with the fake-news column
        J_ghost = self._ssj(loose, True)
        self.assertLess(np.max(np.abs(ghost - J_ghost[:, 0])) / scale, 1e-3)

    def test_lifecycle_builder_refuses_ghost(self):
        agent = IndShockConsumerType(**init_lifecycle)
        agent.solve()
        with self.assertRaises(NotImplementedError):
            agent.make_basic_SSJ(
                "Rfree", "cNrm", self.grid_specs, T_max=20, norm="G", ghost=True
            )


class testsForManualResponseDating(unittest.TestCase):
    """
    calc_impulse_response_manually reproduces the columns of make_basic_SSJ at
    the early shock dates, offset and non-offset alike, and accepts scalar shocks.
    """

    def setUp(self):
        self.agent = IndShockConsumerType(cycles=0, tolerance=1e-12)
        self.agent.solve()
        self.grid_specs = {
            "kNrm": {"min": 0.0, "max": 60.0, "N": 201, "nest": 3},
            "cNrm": {"min": 0.0, "max": 4.0, "N": 201},
        }

    def _compare(self, shock, offset, dates, construct=None, tol=1e-4):
        kw = dict(T_max=100, norm="G", offset=offset, solved=True)
        J = deepcopy(self.agent).make_basic_SSJ(shock, "cNrm", self.grid_specs, **kw)
        for s in dates:
            col = deepcopy(self.agent).calc_impulse_response_manually(
                shock,
                "cNrm",
                self.grid_specs,
                s=s,
                construct=[] if construct is None else construct,
                **kw,
            )
            gap = np.max(np.abs(col - J[:, s])) / np.max(np.abs(J[:, s]))
            self.assertLess(gap, tol, msg=f"{shock} s={s}: {gap:.2e}")

    def test_offset_shock_at_early_dates(self):
        self._compare("Rfree", True, (0, 1, 2, 20))

    def test_constructed_offset_shock_at_early_dates(self):
        self._compare("PermShkStd", True, (0, 1), construct=["IncShkDstn"])

    def test_non_offset_shock_at_early_dates(self):
        self._compare("LivPrb", False, (0, 1, 20))

    def test_scalar_shock(self):
        # a scalar parameter (not a singleton list) used to raise TypeError
        self._compare("CRRA", False, (0, 5))

    def test_parameter_the_model_cannot_vary_raises_clearly(self):
        # IndShockConsumerType keeps DiscFac a scalar (check_restrictions compares
        # it to zero), so the per-period sequence the manual path needs is rejected
        with self.assertRaises(ValueError):
            deepcopy(self.agent).calc_impulse_response_manually(
                "DiscFac", "cNrm", self.grid_specs, s=0, T_max=20, norm="G", solved=True
            )


class testsForIncomeMassRecurrence(unittest.TestCase):
    """
    Under norm with mortality, the SSJ carries the response of the total income
    mass: a shock to survival, to growth, or to transitions among states that
    differ in either moves the level of the normalizing variable, and the
    distribution is renormalized rather than topped up with newborns.
    """

    def setUp(self):
        self.grid_specs = {
            "kNrm": {"min": 0.0, "max": 60.0, "N": 201, "nest": 3},
            "cNrm": {"min": 0.0, "max": 4.0, "N": 201},
        }

    def test_mass_response_has_the_closed_form_with_one_state(self):
        # one state: a growth shock realized at date s raises the surviving income
        # mass at date s+1 by LivPrb (per unit shock) and the excess then decays
        # at m_bar = LivPrb * PermGroFac per period, as the affected cohorts die
        # and are replaced by newborns at the fixed level
        agent = IndShockConsumerType(cycles=0, tolerance=1e-10)
        agent.solve()
        L = float(agent.LivPrb[0])
        G = float(agent.PermGroFac[0])
        T = 60
        J, dPhi = deepcopy(agent).make_basic_SSJ(
            "PermGroFac",
            "cNrm",
            self.grid_specs,
            T_max=T,
            norm="G",
            offset=True,
            solved=True,
            return_mass_response=True,
        )
        self.assertEqual(dPhi.shape, (T, T))
        for s in (0, 10):
            self.assertTrue(np.all(np.abs(dPhi[: s + 1, s]) < 1e-9))
            expected = L * (L * G) ** np.arange(T - s - 1)
            np.testing.assert_allclose(dPhi[s + 1 :, s], expected, rtol=1e-6, atol=1e-9)

    def test_no_change_when_income_mass_growth_is_unaffected(self):
        # state-dependent growth, but a discount-factor shock leaves the
        # income-weighted mass growth alone: the recurrence changes nothing
        agent = MarkovConsumerType(cycles=0, tolerance=1e-8)
        agent.solve()
        grids = dict(self.grid_specs, zPrev={"N": 2})
        kw = dict(T_max=40, norm="G", offset=False, solved=True)
        J1 = deepcopy(agent).make_basic_SSJ(
            "DiscFac", "cNrm", grids, income_mass=True, **kw
        )
        J0 = deepcopy(agent).make_basic_SSJ(
            "DiscFac", "cNrm", grids, income_mass=False, **kw
        )
        self.assertLess(np.max(np.abs(J1 - J0)) / np.max(np.abs(J0)), 1e-9)

    def test_manual_path_agrees_for_growth_and_survival_shocks(self):
        agent = IndShockConsumerType(cycles=0, tolerance=1e-10)
        agent.solve()
        for shock, offset in (("PermGroFac", True), ("LivPrb", False)):
            kw = dict(T_max=60, norm="G", offset=offset, solved=True)
            J = deepcopy(agent).make_basic_SSJ(shock, "cNrm", self.grid_specs, **kw)
            for s in (0, 5):
                col = deepcopy(agent).calc_impulse_response_manually(
                    shock, "cNrm", self.grid_specs, s=s, **kw
                )
                gap = np.max(np.abs(col - J[:, s])) / np.max(np.abs(J[:, s]))
                self.assertLess(gap, 1e-3, msg=f"{shock} s={s}: {gap:.2e}")

    def test_chain_shock_with_state_dependent_growth(self):
        # a transition-probability shock moves income mass between states with
        # different growth: the recurrence matters, and the fake-news column
        # agrees with the manual path that forwards the exact recurrence (both
        # ghosted, so that the long run residual -- see testsForGhostRun -- does
        # not enter the comparison at this tolerance)
        agent = MarkovConsumerType(cycles=0, tolerance=1e-8)
        agent.solve()
        grids = dict(self.grid_specs, zPrev={"N": 2})
        kw = dict(T_max=40, norm="G", offset=True, solved=True, ghost=True)
        J1 = deepcopy(agent).make_basic_SSJ(
            "Mrkv_p11", "cNrm", grids, income_mass=True, **kw
        )
        J0 = deepcopy(agent).make_basic_SSJ(
            "Mrkv_p11", "cNrm", grids, income_mass=False, **kw
        )
        self.assertGreater(np.max(np.abs(J1 - J0)) / np.max(np.abs(J1)), 1e-4)
        col = deepcopy(agent).calc_impulse_response_manually(
            "Mrkv_p11", "cNrm", grids, s=0, construct=["MrkvArray"], **kw
        )
        gap = np.max(np.abs(col - J1[:, 0])) / np.max(np.abs(J1[:, 0]))
        self.assertLess(gap, 1e-4, msg=f"Mrkv_p11 s=0: {gap:.2e}")


# Grids for the flow-budget tests: labor income yNrm is an outcome, so the
# identity can be checked exactly rather than by the pattern of the delivery.
_FB_GRIDS = {
    "kNrm": {"min": 0.0, "max": 60.0, "N": 201, "nest": 3},
    "cNrm": {"min": 0.0, "max": 4.0, "N": 201},
    "aNrm": {"min": 0.0, "max": 60.0, "N": 201},
    "yNrm": {"min": 0.0, "max": 4.0, "N": 201},
}
_FB_T = 60


def _fb_agent(**kwargs):
    # the HANK income process, so that the wage is a parameter that can be perturbed
    constructors = IndShockConsumerType_constructors_default.copy()
    constructors["IncShkDstn"] = construct_HANK_lognormal_income_process_unemployment
    params = dict(
        cycles=0,
        tolerance=1e-10,
        tax_rate=[0.0],
        labor=[1.0],
        wage=[1.0],
        Rfree=[1.03],
        LivPrb=[0.98],
        PermGroFac=[1.0],
        DiscFac=0.96,
        constructors=constructors,
    )
    params.update(kwargs)
    agent = IndShockConsumerType(**params)
    agent.solve()
    return agent


def _fb_ssjs(agent, shock, **kwargs):
    kw = dict(T_max=_FB_T, norm="G", offset=True, solved=True, ghost=True)
    kw.update(kwargs)
    return deepcopy(agent).make_basic_SSJ(
        shock, ["cNrm", "aNrm", "yNrm"], _FB_GRIDS, **kw
    )


def _fb_A_ss(agent, newborn_growth=1.0):
    # steady state assets per unit of the period's level, as the notebook computes them
    a = deepcopy(agent)
    a.initialize_sym()
    X = a._simulator
    X.make_transition_matrices(_FB_GRIDS, "G", newborn_growth=newborn_growth)
    X.find_steady_state()
    return float(X.get_long_run_average("aNrm"))


class testsForFlowBudgetAndAggregation(unittest.TestCase):
    """
    The household flow-budget identity as a check on SSJs (flow_budget_residuals,
    check_flow_budget) and the aggregation of SSJs over types (aggregate_SSJs).
    """

    @classmethod
    def setUpClass(cls):
        cls.agent = _fb_agent()
        cls.A_ss = _fb_A_ss(cls.agent)

    def test_residuals_on_constructed_matrices(self):
        # matrices built to satisfy the identity exactly, with growth and a trend
        rng = np.random.default_rng(0)
        T = 8
        rho = 1.02 * 0.99 / 1.005
        A = rng.normal(size=(T, T))
        Y = 0.4 * np.eye(T)
        C = Y + rho * np.vstack([np.zeros((1, T)), A[:-1]]) - A
        res = flow_budget_residuals(C, A, 1.02, [0.99], Y, newborn_growth=1.005)
        self.assertLess(np.max(np.abs(res)), 1e-13)
        self.assertLess(
            check_flow_budget(C, A, 1.02, [0.99], Y, newborn_growth=1.005), 1e-13
        )
        # parameters must be scalars of a one-period model; shapes must agree
        with self.assertRaises(ValueError):
            flow_budget_residuals(C, A, [1.02, 1.03], 0.99, Y)
        with self.assertRaises(ValueError):
            flow_budget_residuals(C, A[:4, :4], 1.02, 0.99)
        with self.assertRaises(ValueError):
            flow_budget_residuals(C, A, 1.02, 0.99, Y[:4, :4])

    def test_income_perturbation_closes_the_budget(self):
        agent = self.agent
        C, A, Y = _fb_ssjs(agent, "wage")
        self.assertLess(
            check_flow_budget(C, A, agent.Rfree, agent.LivPrb, SSJ_Y=Y), 1e-8
        )
        # the income Jacobian is the delivery itself: one unit of income per unit
        # of wage (labor one, no tax), on the date of the perturbation
        self.assertTrue(np.allclose(Y, np.eye(_FB_T), atol=1e-8))
        # without the income Jacobian, the same cash on every column's own date
        self.assertLess(check_flow_budget(C, A, agent.Rfree, agent.LivPrb), 1e-8)
        res = flow_budget_residuals(C, A, agent.Rfree, agent.LivPrb)
        self.assertTrue(np.allclose(res, np.eye(_FB_T), atol=1e-8))
        # an accounting identity holds without the ghost run as well
        C0, A0, Y0 = _fb_ssjs(agent, "wage", ghost=False)
        self.assertLess(
            check_flow_budget(C0, A0, agent.Rfree, agent.LivPrb, SSJ_Y=Y0), 1e-8
        )

    def test_return_perturbation_delivers_the_assets_brought_in(self):
        agent = self.agent
        C, A, Y = _fb_ssjs(agent, "Rfree")
        # labor income does not respond to the return factor
        self.assertLess(np.max(np.abs(Y)), 1e-8)
        # the residual is LivPrb * A_ss on the diagonal: the return on the assets
        # brought into the period, paid at the date of the perturbation (offset=True)
        # (LivPrb * A_ss equals the assets brought in up to the discretization of the
        # assets-to-capital transition: 1.5e-7 here, against 1e-11 on the identity itself)
        res = flow_budget_residuals(C, A, agent.Rfree, agent.LivPrb, SSJ_Y=Y)
        expected = 0.98 * self.A_ss * np.eye(_FB_T)
        self.assertLess(np.max(np.abs(res - expected)) / self.A_ss, 1e-6)
        self.assertLess(
            check_flow_budget(C, A, agent.Rfree, agent.LivPrb, SSJ_Y=Y, A_ss=self.A_ss),
            1e-6,
        )
        # the exact check without the return term does not accept it
        with self.assertRaises(ValueError):
            check_flow_budget(C, A, agent.Rfree, agent.LivPrb, SSJ_Y=Y)
        # the pattern check needs no income Jacobian and no A_ss
        self.assertLess(check_flow_budget(C, A, agent.Rfree, agent.LivPrb), 1e-8)

    def test_survivor_factor_carries_growth_and_trend(self):
        # with permanent income growth, survivors' assets are carried at Rfree * LivPrb
        # per unit of a level that newborns do not share (newborn_growth 1.0), and at
        # Rfree * LivPrb / PermGroFac per unit of a trend they do inherit
        agent = _fb_agent(PermGroFac=[1.01])
        for newborn_growth, wrong in ((1.0, 1.01), (1.01, 1.0)):
            # the economy is chosen on the agent (HARK.SSJutils, Two economies)
            agent.PermGroFacAgg = newborn_growth
            C, A, Y = _fb_ssjs(agent, "wage", newborn_growth=newborn_growth)
            self.assertLess(
                check_flow_budget(
                    C,
                    A,
                    agent.Rfree,
                    agent.LivPrb,
                    SSJ_Y=Y,
                    newborn_growth=newborn_growth,
                ),
                1e-8,
            )
            with self.assertRaises(ValueError):
                check_flow_budget(
                    C,
                    A,
                    agent.Rfree,
                    agent.LivPrb,
                    SSJ_Y=Y,
                    newborn_growth=wrong,
                    tol=1e-4,
                )

    def test_check_locates_a_broken_column(self):
        agent = self.agent
        C, A, Y = _fb_ssjs(agent, "wage")
        A_bad = A.copy()
        A_bad[:, 7] *= 1.01
        with self.assertRaises(ValueError) as cm:
            check_flow_budget(C, A_bad, agent.Rfree, agent.LivPrb, SSJ_Y=Y)
        self.assertIn("s=7", str(cm.exception))
        with self.assertRaises(ValueError):
            check_flow_budget(C, A_bad, agent.Rfree, agent.LivPrb)

    def test_aggregate_over_types(self):
        patient = _fb_agent(DiscFac=0.97)
        impatient = _fb_agent(DiscFac=0.93)
        weights = (0.3, 0.7)
        J_p = _fb_ssjs(patient, "wage")
        J_i = _fb_ssjs(impatient, "wage")
        J = aggregate_SSJs([J_p, J_i], weights)
        self.assertEqual(len(J), 3)
        for j in range(3):
            self.assertTrue(np.allclose(J[j], 0.3 * J_p[j] + 0.7 * J_i[j]))
        # the identity is linear, so the aggregate satisfies it with the same factor
        # (to the fake-news assembly's own linearization error at the finite-difference
        # step: 2e-7 for the patient type at the far end of column 0, 1e-11 for the other)
        self.assertLess(
            check_flow_budget(J[0], J[1], patient.Rfree, patient.LivPrb, SSJ_Y=J[2]),
            1e-6,
        )
        # for the return factor, with the steady state aggregated by the same weights
        R_p = _fb_ssjs(patient, "Rfree")
        R_i = _fb_ssjs(impatient, "Rfree")
        R = aggregate_SSJs([R_p, R_i], weights)
        A_ss = 0.3 * _fb_A_ss(patient) + 0.7 * _fb_A_ss(impatient)
        self.assertLess(
            check_flow_budget(
                R[0],
                R[1],
                patient.Rfree,
                patient.LivPrb,
                SSJ_Y=R[2],
                A_ss=A_ss,
                tol=1e-5,
            ),
            1e-5,
        )
        # dict and single-array structures give the same numbers
        D = aggregate_SSJs([dict(zip("CAY", J_p)), dict(zip("CAY", J_i))], weights)
        self.assertTrue(np.array_equal(D["A"], J[1]))
        self.assertTrue(np.array_equal(aggregate_SSJs([J_p[0], J_i[0]], weights), J[0]))
        # one weight per type, the same structure and shape for every type
        with self.assertRaises(ValueError):
            aggregate_SSJs([J_p, J_i], [1.0])
        with self.assertRaises(ValueError):
            aggregate_SSJs([J_p, J_i[:2]], weights)
        with self.assertRaises(ValueError):
            aggregate_SSJs([J_p[0], J_i[0][:30, :30]], weights)
        with self.assertRaises(ValueError):
            aggregate_SSJs([dict(zip("CAY", J_p)), dict(zip("CAX", J_i))], weights)


class testOverallTransProbs(unittest.TestCase):
    def test_adds_in_place(self):
        # A full-size temporary per corner of the grid cell once used up the memory
        # of a CI machine
        out = np.zeros((2000, 1000))
        out[0, 0] = 1.0
        idx, origins = np.array([0, 0, 501]), np.array([0, 0, 1999])
        alpha = np.array([[[0.25, 0.75]], [[1.0, 0.0]], [[0.5, 0.5]]])
        binary, offset = np.array([[0], [1]]), np.array([0, 1])
        pmv = np.array([0.4, 0.6, 1.0])

        tracemalloc.start()
        probs = calc_overall_trans_probs(out, idx, alpha, binary, offset, pmv, origins)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()

        self.assertLess(peak, out.nbytes / 100)
        np.testing.assert_allclose(probs[0, :2], [1.0 + 0.4 * 0.25 + 0.6, 0.4 * 0.75])
        np.testing.assert_allclose(probs[1999, 501:503], [0.5, 0.5])
        self.assertAlmostEqual(probs.sum(), 3.0)

        with self.assertRaisesRegex(ValueError, "C-contiguous"):
            calc_overall_trans_probs(out.T, idx, alpha, binary, offset, pmv, origins)
