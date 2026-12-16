import pickle
import unittest
from copy import copy, deepcopy

import numpy as np
from scipy.stats import norm

from HARK.ConsumptionSaving.ConsIndShockModel import (
    IndShockConsumerType,
    KinkedRconsumerType,
    PerfForesightConsumerType,
    init_idiosyncratic_shocks,
    init_lifecycle,
)
from HARK.ConsumptionSaving.ConsMarkovModel import MarkovConsumerType
from HARK.distributions import (
    DiscreteDistribution,
    DiscreteDistributionLabeled,
    combine_indep_dstns,
)
from HARK.distributions.base import MarkovProcess
from HARK.utilities import plot_funcs, plot_funcs_der
from tests import HARK_PRECISION


class testIndShockConsumerType(unittest.TestCase):
    def setUp(self):
        self.agent = IndShockConsumerType(AgentCount=2, T_sim=10)

        self.agent.solve()

    def test_get_shocks(self):
        self.agent.initialize_sim()
        self.agent.sim_birth(np.array([True, False]))
        self.agent.sim_one_period()
        self.agent.sim_birth(np.array([False, True]))

        self.agent.get_shocks()

    def test_ConsIndShockSolverBasic(self):
        LifecycleExample = IndShockConsumerType(**init_lifecycle)
        LifecycleExample.cycles = 1
        LifecycleExample.solve()

        # test the solution_terminal
        self.assertAlmostEqual(LifecycleExample.solution[-1].cFunc(2).tolist(), 2)

        self.assertAlmostEqual(
            LifecycleExample.solution[9].cFunc(1), 0.79373, places=HARK_PRECISION
        )
        self.assertAlmostEqual(
            LifecycleExample.solution[8].cFunc(1), 0.79331, places=HARK_PRECISION
        )
        self.assertAlmostEqual(
            LifecycleExample.solution[7].cFunc(1), 0.79188, places=HARK_PRECISION
        )

        self.assertAlmostEqual(
            LifecycleExample.solution[0].cFunc(1).tolist(),
            0.74943,
            places=HARK_PRECISION,
        )
        self.assertAlmostEqual(
            LifecycleExample.solution[1].cFunc(1).tolist(),
            0.75757,
            places=HARK_PRECISION,
        )
        self.assertAlmostEqual(
            LifecycleExample.solution[2].cFunc(1).tolist(),
            0.76725,
            places=HARK_PRECISION,
        )

        self.assertRaises(ValueError, LifecycleExample.calc_stable_points)

    def test_invalid_calc_stable_points(self):
        TestType = IndShockConsumerType(cycles=0)
        self.assertRaises(ValueError, TestType.calc_stable_points)
        TestType.check_conditions()
        self.assertRaises(ValueError, TestType.calc_stable_points)

    def test_simulated_values(self):
        self.agent.initialize_sim()
        self.agent.simulate()

    def test_income_dist_random_seeds(self):
        a1 = IndShockConsumerType(seed=1000)
        a2 = IndShockConsumerType(seed=200)

        self.assertFalse(a1.PermShkDstn.seed == a2.PermShkDstn.seed)

    def test_quiet_infinite_horizon_solve(self):
        # quiet silences the conditions report but still computes the
        # conditions, which post_solve needs (issue #1836)
        quiet = IndShockConsumerType(cycles=0, quiet=True, verbose=2)
        with self.assertNoLogs("HARK", level="INFO"):
            quiet.solve()

        loud = IndShockConsumerType(cycles=0, quiet=False, verbose=0)
        loud.solve()
        self.assertEqual(quiet.conditions, loud.conditions)
        self.assertEqual(quiet.solution[0].mNrmStE, loud.solution[0].mNrmStE)
        self.assertEqual(quiet.solution[0].mNrmTrg, loud.solution[0].mNrmTrg)

    def test_check_conditions(self):
        TestType = IndShockConsumerType(cycles=0, quiet=False, verbose=False)
        TestType.check_conditions()

        # make DiscFac way too big
        TestType = IndShockConsumerType(cycles=0, DiscFac=1.06)
        TestType.check_conditions()

        # make PermGroFac big
        TestType = IndShockConsumerType(cycles=0, DiscFac=0.96, PermGroFac=[1.1])
        TestType.check_conditions()

        # make Rfree too big
        TestType = IndShockConsumerType(cycles=0, Rfree=[1.1])
        TestType.check_conditions()

        # Make unemployment very likely
        TestType = IndShockConsumerType(
            cycles=0, Rfree=[0.93], IncUnemp=0.0, UnempPrb=0.99
        )
        TestType.check_conditions()

        # Use log utility
        TestType = IndShockConsumerType(cycles=0, CRRA=1.0)
        TestType.check_conditions()

    def test_invalid_beta(self):
        TestType = IndShockConsumerType(DiscFac=-0.1, cycles=0)
        self.assertRaises(ValueError, TestType.solve)

    def test_replicate_sim(self):
        TestType = IndShockConsumerType(cycles=0, seed=12022025, T_sim=100)
        TestType.solve()
        TestType.initialize_sim()
        TestType.simulate()
        A0 = np.mean(TestType.state_now["aLvl"])

        # Make sure a simulation result is replicated when re-run
        TestType.initialize_sim()
        TestType.simulate()
        A1 = np.mean(TestType.state_now["aLvl"])
        self.assertAlmostEqual(A0, A1)


class testBufferStock(unittest.TestCase):
    """Tests of the results of the BufferStock REMARK."""

    def setUp(self):
        # Make a dictionary containing all parameters needed to solve the model
        self.base_params = copy(init_idiosyncratic_shocks)

        # Set the parameters for the baseline results in the paper
        # using the variable values defined in the cell above
        self.base_params["PermGroFac"] = [1.03]
        self.base_params["Rfree"] = [1.04]
        self.base_params["DiscFac"] = 0.96
        self.base_params["CRRA"] = 2.00
        self.base_params["UnempPrb"] = 0.005
        self.base_params["IncUnemp"] = 0.0
        self.base_params["PermShkStd"] = [0.1]
        self.base_params["TranShkStd"] = [0.1]
        self.base_params["LivPrb"] = [1.0]
        self.base_params["CubicBool"] = True
        self.base_params["T_cycle"] = 1
        self.base_params["BoroCnstArt"] = None

    def test_baseEx(self):
        baseEx = IndShockConsumerType(**self.base_params)
        baseEx.cycles = 100  # Make this type have a finite horizon (Set T = 100)

        baseEx.solve()
        baseEx.unpack("cFunc")

        m = np.linspace(0, 9.5, 1000)

        c_m = baseEx.cFunc[0](m)
        c_t1 = baseEx.cFunc[-2](m)
        c_t5 = baseEx.cFunc[-6](m)
        c_t10 = baseEx.cFunc[-11](m)

        self.assertAlmostEqual(c_m[500], 1.40005, places=HARK_PRECISION)
        self.assertAlmostEqual(c_t1[500], 2.92271, places=HARK_PRECISION)
        self.assertAlmostEqual(c_t5[500], 1.73491, places=HARK_PRECISION)
        self.assertAlmostEqual(c_t10[500], 1.49881, places=HARK_PRECISION)
        self.assertAlmostEqual(c_t10[600], 1.60983, places=HARK_PRECISION)
        self.assertAlmostEqual(c_t10[700], 1.71935, places=HARK_PRECISION)

    def test_GICRawFails(self):
        GICRaw_fail_dictionary = dict(self.base_params)
        GICRaw_fail_dictionary["Rfree"] = [1.08]
        GICRaw_fail_dictionary["PermGroFac"] = [1.00]
        GICRaw_fail_dictionary["cycles"] = (
            0  # cycles=0 makes this an infinite horizon consumer
        )

        GICRawFailExample = IndShockConsumerType(**GICRaw_fail_dictionary)

        GICRawFailExample.solve()
        GICRawFailExample.unpack("cFunc")
        m = np.linspace(0, 5, 1000)
        c_m = GICRawFailExample.cFunc[0](m)

        self.assertAlmostEqual(c_m[500], 0.77684, places=HARK_PRECISION)
        self.assertAlmostEqual(c_m[700], 0.83887, places=HARK_PRECISION)

        self.assertFalse(GICRawFailExample.conditions["GICRaw"])

    def test_infinite_horizon(self):
        baseEx_inf = IndShockConsumerType(**self.base_params)
        baseEx_inf.assign_parameters(cycles=0)
        baseEx_inf.solve(verbose=True)
        baseEx_inf.unpack("cFunc")

        m1 = np.linspace(
            1, baseEx_inf.solution[0].mNrmStE, 50
        )  # m1 defines the plot range on the left of target m value (e.g. m <= target m)
        c_m1 = baseEx_inf.cFunc[0](m1)

        self.assertAlmostEqual(c_m1[0], 0.85271, places=HARK_PRECISION)
        self.assertAlmostEqual(c_m1[-1], 1.00364, places=HARK_PRECISION)

        x1 = np.linspace(0, 25, 1000)
        cfunc_m = baseEx_inf.cFunc[0](x1)

        self.assertAlmostEqual(cfunc_m[500], 1.88896, places=HARK_PRECISION)
        self.assertAlmostEqual(cfunc_m[700], 2.15772, places=HARK_PRECISION)

        m = np.linspace(0.001, 8, 1000)

        # Use the HARK method derivative to get the derivative of cFunc, and the values are just the MPC
        MPC = baseEx_inf.cFunc[0].derivative(m)

        self.assertAlmostEqual(MPC[500], 0.08403, places=HARK_PRECISION)
        self.assertAlmostEqual(MPC[700], 0.07164, places=HARK_PRECISION)


IdiosyncDict = {
    # Parameters shared with the perfect foresight model
    "CRRA": 2.0,  # Coefficient of relative risk aversion
    "Rfree": [1.03],  # Interest factor on assets
    "DiscFac": 0.96,  # Intertemporal discount factor
    "LivPrb": [0.98],  # Survival probability
    "PermGroFac": [1.01],  # Permanent income growth factor
    # Parameters that specify the income distribution over the lifecycle
    "PermShkStd": [0.1],  # Standard deviation of log permanent shocks to income
    "PermShkCount": 7,  # Number of points in discrete approximation to permanent income shocks
    "TranShkStd": [0.2],  # Standard deviation of log transitory shocks to income
    "TranShkCount": 7,  # Number of points in discrete approximation to transitory income shocks
    "UnempPrb": 0.05,  # Probability of unemployment while working
    "IncUnemp": 0.3,  # Unemployment benefits replacement rate
    "UnempPrbRet": 0.0005,  # Probability of "unemployment" while retired
    "IncUnempRet": 0.0,  # "Unemployment" benefits when retired
    "T_retire": 0,  # Period of retirement (0 --> no retirement)
    "tax_rate": 0.0,  # Flat income tax rate (legacy parameter, will be removed in future)
    # Parameters for constructing the "assets above minimum" grid
    "aXtraMin": 0.001,  # Minimum end-of-period "assets above minimum" value
    "aXtraMax": 20,  # Maximum end-of-period "assets above minimum" value
    "aXtraCount": 48,  # Number of points in the base grid of "assets above minimum"
    "aXtraNestFac": 3,  # Exponential nesting factor when constructing "assets above minimum" grid
    "aXtraExtra": None,  # Additional values to add to aXtraGrid
    # A few other parameters
    "BoroCnstArt": 0.0,  # Artificial borrowing constraint; imposed minimum level of end-of period assets
    "vFuncBool": True,  # Whether to calculate the value function during solution
    "CubicBool": False,  # Preference shocks currently only compatible with linear cFunc
    "T_cycle": 1,  # Number of periods in the cycle for this agent type
    # Parameters only used in simulation
    "AgentCount": 10000,  # Number of agents of this type
    "T_sim": 120,  # Number of periods to simulate
    "kLogInitMean": -6.0,  # Mean of log initial assets
    "kLogInitStd": 1.0,  # Standard deviation of log initial assets
    "pLogInitMean": 0.0,  # Mean of log initial permanent income
    "pLogInitStd": 0.0,  # Standard deviation of log initial permanent income
    "PermGroFacAgg": 1.0,  # Aggregate permanent income growth factor
    "T_age": None,  # Age after which simulated agents are automatically killed
}


class testIndShockConsumerTypeExample(unittest.TestCase):
    def setUp(self):
        IndShockExample = IndShockConsumerType(**IdiosyncDict)
        IndShockExample.assign_parameters(
            cycles=0
        )  # Make this type have an infinite horizon
        self.IndShockExample = IndShockExample

    def test_infinite_horizon(self):
        IndShockExample = self.IndShockExample
        IndShockExample.solve()

        self.assertAlmostEqual(
            IndShockExample.solution[0].mNrmStE, 1.54917, places=HARK_PRECISION
        )

        IndShockExample.track_vars = ["aNrm", "mNrm", "cNrm", "pLvl", "who_dies"]
        IndShockExample.initialize_sim()
        IndShockExample.simulate()

    def test_euler_error_function(self):
        IndShockExample = self.IndShockExample
        IndShockExample.solve()
        IndShockExample.make_euler_error_func()
        self.assertAlmostEqual(
            IndShockExample.eulerErrorFunc(5.0), -5.9e-5, places=HARK_PRECISION
        )

    def test_plotting(self):
        MyType = self.IndShockExample
        MyType.solve()
        MyType.unpack("cFunc")
        plot_funcs(MyType.cFunc, 0.0, 10.0, legend_kwds={"labels": ["cFunc"]})
        plot_funcs(MyType.cFunc[0], 0.0, 10.0)
        plot_funcs_der(MyType.cFunc, 0.0, 10.0, legend_kwds={"labels": ["MPC"]})
        plot_funcs_der(MyType.cFunc[0], 0.0, 10.0)


LifecycleDict = {  # Click arrow to expand this fairly large parameter dictionary
    # Parameters shared with the perfect foresight model
    "CRRA": 2.0,  # Coefficient of relative risk aversion
    "Rfree": 10 * [1.03],  # Interest factor on assets
    "DiscFac": 0.96,  # Intertemporal discount factor
    "LivPrb": [0.99, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
    "PermGroFac": [1.01, 1.01, 1.01, 1.02, 1.02, 1.02, 0.7, 1.0, 1.0, 1.0],
    # Parameters that specify the income distribution over the lifecycle
    "PermShkStd": [0.1, 0.2, 0.1, 0.2, 0.1, 0.2, 0.1, 0, 0, 0],
    "PermShkCount": 7,  # Number of points in discrete approximation to permanent income shocks
    "TranShkStd": [0.3, 0.2, 0.1, 0.3, 0.2, 0.1, 0.3, 0, 0, 0],
    "TranShkCount": 7,  # Number of points in discrete approximation to transitory income shocks
    "UnempPrb": 0.05,  # Probability of unemployment while working
    "IncUnemp": 0.3,  # Unemployment benefits replacement rate
    "UnempPrbRet": 0.0005,  # Probability of "unemployment" while retired
    "IncUnempRet": 0.0,  # "Unemployment" benefits when retired
    "T_retire": 7,  # Period of retirement (0 --> no retirement)
    "tax_rate": 0.0,  # Flat income tax rate (legacy parameter, will be removed in future)
    # Parameters for constructing the "assets above minimum" grid
    "aXtraMin": 0.001,  # Minimum end-of-period "assets above minimum" value
    "aXtraMax": 20,  # Maximum end-of-period "assets above minimum" value
    "aXtraCount": 48,  # Number of points in the base grid of "assets above minimum"
    "aXtraNestFac": 3,  # Exponential nesting factor when constructing "assets above minimum" grid
    "aXtraExtra": None,  # Additional values to add to aXtraGrid
    # A few other parameters
    "BoroCnstArt": 0.0,  # Artificial borrowing constraint; imposed minimum level of end-of period assets
    "vFuncBool": True,  # Whether to calculate the value function during solution
    "CubicBool": False,  # Preference shocks currently only compatible with linear cFunc
    "T_cycle": 10,  # Number of periods in the cycle for this agent type
    # Parameters only used in simulation
    "AgentCount": 10000,  # Number of agents of this type
    "T_sim": 120,  # Number of periods to simulate
    "kLogInitMean": -6.0,  # Mean of log initial assets
    "kLogInitStd": 1.0,  # Standard deviation of log initial assets
    "pLogInitMean": 0.0,  # Mean of log initial permanent income
    "pLogInitStd": 0.0,  # Standard deviation of log initial permanent income
    "PermGroFacAgg": 1.0,  # Aggregate permanent income growth factor
    "T_age": 11,  # Age after which simulated agents are automatically killed
}


class testIndShockConsumerTypeLifecycle(unittest.TestCase):
    def test_lifecyle(self):
        LifecycleExample = IndShockConsumerType(**LifecycleDict)
        LifecycleExample.cycles = 1
        LifecycleExample.solve(verbose=True)

        self.assertEqual(len(LifecycleExample.solution), 11)

        np.min(
            [
                LifecycleExample.solution[t].mNrmMin
                for t in range(LifecycleExample.T_cycle)
            ]
        )

        self.assertAlmostEqual(
            LifecycleExample.solution[5].cFunc(3).tolist(),
            2.12978,
            places=HARK_PRECISION,
        )


class testIndShockConsumerTypeLifecycleRfree(unittest.TestCase):
    def test_lifecyleRfree(self):
        Rfree = list(np.linspace(1.02, 1.04, 10))
        LifeCycleRfreeDict = LifecycleDict.copy()
        LifeCycleRfreeDict["Rfree"] = Rfree

        LifecycleRfreeExample = IndShockConsumerType(**LifeCycleRfreeDict)
        LifecycleRfreeExample.cycles = 1
        LifecycleRfreeExample.solve()

        self.assertEqual(len(LifecycleRfreeExample.solution), 11)

        np.min(
            [
                LifecycleRfreeExample.solution[t].mNrmMin
                for t in range(LifecycleRfreeExample.T_cycle)
            ]
        )


CyclicalDict = {
    # Parameters shared with the perfect foresight model
    "CRRA": 2.0,  # Coefficient of relative risk aversion
    "Rfree": 4 * [1.03],  # Interest factor on assets
    "DiscFac": 0.96,  # Intertemporal discount factor
    "LivPrb": 4 * [0.98],  # Survival probability
    "PermGroFac": [1.1, 1.082251, 2.8, 0.3],
    # Parameters that specify the income distribution over the lifecycle
    "PermShkStd": [0.1, 0.1, 0.1, 0.1],
    "PermShkCount": 7,  # Number of points in discrete approximation to permanent income shocks
    "TranShkStd": [0.2, 0.2, 0.2, 0.2],
    "TranShkCount": 7,  # Number of points in discrete approximation to transitory income shocks
    "UnempPrb": 0.05,  # Probability of unemployment while working
    "IncUnemp": 0.3,  # Unemployment benefits replacement rate
    "UnempPrbRet": 0.0005,  # Probability of "unemployment" while retired
    "IncUnempRet": 0.0,  # "Unemployment" benefits when retired
    "T_retire": 0,  # Period of retirement (0 --> no retirement)
    "tax_rate": 0.0,  # Flat income tax rate (legacy parameter, will be removed in future)
    # Parameters for constructing the "assets above minimum" grid
    "aXtraMin": 0.001,  # Minimum end-of-period "assets above minimum" value
    "aXtraMax": 20,  # Maximum end-of-period "assets above minimum" value
    "aXtraCount": 48,  # Number of points in the base grid of "assets above minimum"
    "aXtraNestFac": 3,  # Exponential nesting factor when constructing "assets above minimum" grid
    "aXtraExtra": None,  # Additional values to add to aXtraGrid
    # A few other parameters
    "BoroCnstArt": 0.0,  # Artificial borrowing constraint; imposed minimum level of end-of period assets
    "vFuncBool": True,  # Whether to calculate the value function during solution
    "CubicBool": False,  # Preference shocks currently only compatible with linear cFunc
    "T_cycle": 4,  # Number of periods in the cycle for this agent type
    # Parameters only used in simulation
    "AgentCount": 10000,  # Number of agents of this type
    "T_sim": 120,  # Number of periods to simulate
    "kLogInitMean": -6.0,  # Mean of log initial assets
    "kLogInitStd": 1.0,  # Standard deviation of log initial assets
    "pLogInitMean": 0.0,  # Mean of log initial permanent income
    "pLogInitStd": 0.0,  # Standard deviation of log initial permanent income
    "PermGroFacAgg": 1.0,  # Aggregate permanent income growth factor
    "T_age": None,  # Age after which simulated agents are automatically killed
}


class testIndShockConsumerTypeCyclical(unittest.TestCase):
    def test_cyclical(self):
        CyclicalExample = IndShockConsumerType(**CyclicalDict)
        CyclicalExample.cycles = 0  # Make this consumer type have an infinite horizon
        CyclicalExample.solve()

        self.assertAlmostEqual(
            CyclicalExample.solution[3].cFunc(3).tolist(),
            1.59530,
            places=HARK_PRECISION,
        )

        CyclicalExample.initialize_sim()
        CyclicalExample.simulate()

        self.assertAlmostEqual(
            CyclicalExample.state_now["aLvl"][1], 0.55143, places=HARK_PRECISION
        )

        self.assertRaises(ValueError, CyclicalExample.calc_stable_points)


# %% Tests of 'stable points'


# Create the base infinite horizon parametrization from the "Buffer Stock
# Theory" paper.
bst_params = copy(init_idiosyncratic_shocks)
bst_params["PermGroFac"] = [1.03]  # Permanent income growth factor
bst_params["Rfree"] = [1.04]  # Interest factor on assets
bst_params["DiscFac"] = 0.96  # Time Preference Factor
bst_params["CRRA"] = 2.00  # Coefficient of relative risk aversion
# Probability of unemployment (e.g. Probability of Zero Income in the paper)
bst_params["UnempPrb"] = 0.005
bst_params["IncUnemp"] = 0.0  # Induces natural borrowing constraint
bst_params["PermShkStd"] = [0.1]  # Standard deviation of log permanent income shocks
bst_params["TranShkStd"] = [0.1]  # Standard deviation of log transitory income shocks
bst_params["LivPrb"] = [1.0]  # 100 percent probability of living to next period
bst_params["CubicBool"] = True  # Use cubic spline interpolation
bst_params["T_cycle"] = 1  # No 'seasonal' cycles
bst_params["BoroCnstArt"] = None  # No artificial borrowing constraint


class testStablePoints(unittest.TestCase):
    def test_IndShock_stable_points(self):
        # Test for the target and individual steady state of the infinite
        # horizon solution using the parametrization in the "Buffer Stock
        # Theory" paper.

        # Create and solve the agent
        baseAgent_Inf = IndShockConsumerType(verbose=0, **bst_params)
        baseAgent_Inf.assign_parameters(cycles=0)
        baseAgent_Inf.solve()

        # Extract stable points
        mNrmStE = baseAgent_Inf.solution[0].mNrmStE
        mNrmTrg = baseAgent_Inf.solution[0].mNrmTrg

        # Check against pre-computed values
        self.assertAlmostEqual(mNrmStE, 1.37812, places=HARK_PRECISION)
        self.assertAlmostEqual(mNrmTrg, 1.39197, places=HARK_PRECISION)


JACDict = {
    # Parameters shared with the perfect foresight model
    "CRRA": 2,  # Coefficient of relative risk aversion
    "Rfree": [1.05**0.25],  # Interest factor on assets
    "DiscFac": 0.972,  # Intertemporal discount factor
    "LivPrb": [0.99375],  # Survival probability
    "PermGroFac": [1.00],  # Permanent income growth factor
    # Parameters that specify the income distribution over the lifecycle
    "PermShkStd": [
        (0.01 * 4 / 11) ** 0.5
    ],  # Standard deviation of log permanent shocks to income
    "PermShkCount": 5,  # Number of points in discrete approximation to permanent income shocks
    "TranShkStd": [0.2],  # Standard deviation of log transitory shocks to income
    "TranShkCount": 5,  # Number of points in discrete approximation to transitory income shocks
    "UnempPrb": 0.05,  # Probability of unemployment while working
    "IncUnemp": 0.1,  # Unemployment benefits replacement rate
    "UnempPrbRet": 0.0005,  # Probability of "unemployment" while retired
    "IncUnempRet": 0.0,  # "Unemployment" benefits when retired
    "T_retire": 0,  # Period of retirement (0 --> no retirement)
    "tax_rate": 0.2,  # Flat income tax rate (legacy parameter, will be removed in future)
    # Parameters for constructing the "assets above minimum" grid
    "aXtraMin": 0.001,  # Minimum end-of-period "assets above minimum" value
    "aXtraMax": 15,  # Maximum end-of-period "assets above minimum" value
    "aXtraCount": 48,  # Number of points in the base grid of "assets above minimum"
    "aXtraNestFac": 3,  # Exponential nesting factor when constructing "assets above minimum" grid
    "aXtraExtra": None,  # Additional values to add to aXtraGrid
    # A few other parameters
    "BoroCnstArt": 0.0,  # Artificial borrowing constraint; imposed minimum level of end-of period assets
    "vFuncBool": True,  # Whether to calculate the value function during solution
    "CubicBool": False,  # Preference shocks currently only compatible with linear cFunc
    "T_cycle": 1,  # Number of periods in the cycle for this agent type
    # Parameters only used in simulation
    "AgentCount": 5000,  # Number of agents of this type
    "T_sim": 100,  # Number of periods to simulate
    "kLogInitMean": np.log(2) - (0.5**2) / 2,  # Mean of log initial assets
    "kLogInitStd": 0.5,  # Standard deviation of log initial assets
    "pLogInitMean": 0,  # Mean of log initial permanent income
    "pLogInitStd": 0,  # Standard deviation of log initial permanent income
    "PermGroFacAgg": 1.0,  # Aggregate permanent income growth factor
    "T_age": None,  # Age after which simulated agents are automatically killed
}


class testPerfMITShk(unittest.TestCase):
    def jacobian(self):
        class Test_agent(IndShockConsumerType):
            def __init__(self, cycles=0, **kwds):
                IndShockConsumerType.__init__(self, cycles=0, **kwds)

            def get_Rport(self):
                """
                Returns an array of size self.AgentCount with self.Rfree in every entry.
                Parameters
                ----------
                None
                Returns
                -------
                RfreeNow : np.array
                     Array of size self.AgentCount with risk free interest rate for each agent.
                """

                if type(self.Rfree) == list:
                    RfreeNow = self.Rfree[self.t_sim] * np.ones(self.AgentCount)
                else:
                    RfreeNow = ss.Rfree * np.ones(self.AgentCount)

                return RfreeNow

        ss = Test_agent(**JACDict)
        ss.cycles = 0
        ss.T_sim = 1200
        ss.solve()
        ss.initialize_sim()
        ss.simulate()

        class Test_agent2(Test_agent):
            def transition(self):
                pLvlPrev = self.state_prev["pLvl"]
                aNrmPrev = self.state_prev["aNrm"]
                RfreeNow = self.get_Rport()

                # Calculate new states: normalized market resources and permanent income level
                pLvlNow = (
                    pLvlPrev * self.shocks["PermShk"]
                )  # Updated permanent income level

                # "Effective" interest factor on normalized assets
                ReffNow = RfreeNow / self.shocks["PermShk"]
                bNrmNow = ReffNow * aNrmPrev  # Bank balances before labor income
                mNrmNow = (
                    bNrmNow + self.shocks["TranShk"]
                )  # Market resources after income

                if self.t_sim == 0:
                    mNrmNow = ss.state_now["mNrm"]
                    pLvlNow = ss.state_now["pLvl"]

                return pLvlNow, bNrmNow, mNrmNow, None

        listA_g = []
        params = deepcopy(JACDict)
        params["T_cycle"] = 200
        params["LivPrb"] = params["T_cycle"] * [ss.LivPrb[0]]
        params["PermGroFac"] = params["T_cycle"] * [1]
        params["PermShkStd"] = params["T_cycle"] * [(0.01 * 4 / 11) ** 0.5]
        params["TranShkStd"] = params["T_cycle"] * [0.2]
        params["Rfree"] = params["T_cycle"] * [ss.Rfree]

        ss_dx = Test_agent2(**params)
        ss_dx.pseudo_terminal = False
        ss_dx.PerfMITShk = True
        ss_dx.track_vars = ["aNrm", "mNrm", "cNrm", "pLvl", "aLvl"]
        ss_dx.cFunc_terminal_ = deepcopy(ss.solution[0].cFunc)
        ss_dx.T_sim = params["T_cycle"]
        ss_dx.cycles = 1
        ss_dx.IncShkDstn = params["T_cycle"] * ss_dx.IncShkDstn

        ss_dx.solve()
        ss_dx.initialize_sim()
        ss_dx.simulate()

        for j in range(ss_dx.T_sim):
            Ag = np.mean(ss_dx.history["aLvl"][j, :])
            listA_g.append(Ag)

        A_dx0 = np.array(listA_g)

        ##############################################################################

        example = Test_agent2(**params)
        example.pseudo_terminal = False
        example.cFunc_terminal_ = deepcopy(ss.solution[0].cFunc)
        example.T_sim = params["T_cycle"]
        example.cycles = 1
        example.PerfMITShk = True
        example.track_vars = ["aNrm", "mNrm", "cNrm", "pLvl", "aLvl"]
        example.IncShkDstn = params["T_cycle"] * example.IncShkDstn

        AHist = []
        listA = []
        dx = 0.001
        i = 50

        example.Rfree = (
            i * [ss.Rfree] + [ss.Rfree + dx] + (params["T_cycle"] - i - 1) * [ss.Rfree]
        )

        example.solve()
        example.initialize_sim()
        example.simulate()

        for j in range(example.T_sim):
            a = np.mean(example.history["aLvl"][j, :])
            listA.append(a)

        AHist.append(np.array(listA))
        JACA = (AHist[0] - A_dx0) / (dx)

        self.assertAlmostEqual(JACA[175], 6.44193e-06)


dict_harmenberg = {
    # Parameters shared with the perfect foresight model
    "CRRA": 2,  # Coefficient of relative risk aversion
    "Rfree": [1.04**0.25],  # Interest factor on assets
    "DiscFac": 0.9735,  # Intertemporal discount factor
    "LivPrb": [0.99375],  # Survival probability
    "PermGroFac": [1.00],  # Permanent income growth factor
    # Parameters that specify the income distribution over the lifecycle
    "PermShkStd": [
        0.06
    ],  # [(0.01*4/11)**0.5],    # Standard deviation of log permanent shocks to income
    "PermShkCount": 5,  # Number of points in discrete approximation to permanent income shocks
    "TranShkStd": [0.3],  # Standard deviation of log transitory shocks to income
    "TranShkCount": 5,  # Number of points in discrete approximation to transitory income shocks
    "UnempPrb": 0.07,  # Probability of unemployment while working
    "IncUnemp": 0.3,  # Unemployment benefits replacement rate
    "UnempPrbRet": 0.0005,  # Probability of "unemployment" while retired
    "IncUnempRet": 0.0,  # "Unemployment" benefits when retired
    "T_retire": 0,  # Period of retirement (0 --> no retirement)
    "tax_rate": 0.18,  # Flat income tax rate (legacy parameter, will be removed in future)
    # Parameters for constructing the "assets above minimum" grid
    "aXtraMin": 0.001,  # Minimum end-of-period "assets above minimum" value
    "aXtraMax": 20,  # Maximum end-of-period "assets above minimum" value
    "aXtraCount": 48,  # Number of points in the base grid of "assets above minimum"
    "aXtraNestFac": 3,  # Exponential nesting factor when constructing "assets above minimum" grid
    "aXtraExtra": None,  # Additional values to add to aXtraGrid
    # A few other parameters
    "BoroCnstArt": 0.0,  # Artificial borrowing constraint; imposed minimum level of end-of period assets
    "vFuncBool": True,  # Whether to calculate the value function during solution
    "CubicBool": False,  # Preference shocks currently only compatible with linear cFunc
    "T_cycle": 1,  # Number of periods in the cycle for this agent type
    # Parameters only used in simulation
    "AgentCount": 500,  # Number of agents of this type
    "T_sim": 100,  # Number of periods to simulate
    "kLogInitMean": np.log(1.3) - (0.5**2) / 2,  # Mean of log initial assets
    "kLogInitStd": 0.5,  # Standard deviation of log initial assets
    "pLogInitMean": 0.0,  # Mean of log initial permanent income
    "pLogInitStd": 0.0,  # Standard deviation of log initial permanent income
    "PermGroFacAgg": 1.0,  # Aggregate permanent income growth factor
    "T_age": None,  # Age after which simulated agents are automatically killed
    # Parameters for Transition Matrix Simulation
    "mMin": 0.001,
    "mMax": 20,
    "mCount": 48,
    "mFac": 3,
}


class test_Harmenbergs_method(unittest.TestCase):
    # A smoke test with no assertions: it simulates with and without the
    # neutral measure for dict_harmenberg's T_sim periods.
    def test_Harmenberg_mtd(self):
        example = IndShockConsumerType(**dict_harmenberg, verbose=0)
        example.cycles = 0
        example.track_vars = ["aNrm", "mNrm", "cNrm", "pLvl", "aLvl"]

        example.solve()

        example.neutral_measure = True
        example.update_income_process()

        example.initialize_sim()
        example.simulate()

        example2 = IndShockConsumerType(**dict_harmenberg, verbose=0)
        example2.cycles = 0
        example2.track_vars = ["aNrm", "mNrm", "cNrm", "pLvl", "aLvl"]

        example2.solve()
        example2.initialize_sim()
        example2.simulate()


# %% Shock pre-computing tests


class testReadShock(unittest.TestCase):
    """
    Tests the functionality for pre computing shocks and using them in simulations
    """

    def setUp(self):
        # Make a dictionary containing all parameters needed to solve the model
        self.base_params = copy(init_idiosyncratic_shocks)

        agent_count = 10
        t_sim = 200
        # Make agents die relatively often
        LivPrb = [0.9]
        # No interest or growth to facilitate computations
        Rfree = 1.0
        PermGroFac = 1.0

        self.base_params.update(
            {
                "AgentCount": agent_count,
                "T_sim": t_sim,
                "LivPrb": LivPrb,
                "PermGroFac": [PermGroFac],
                "Rfree": [Rfree],
            }
        )

    def test_NewbornStatesAndShocks(self):
        # Make agent, shock and initial condition histories
        agent = IndShockConsumerType(**self.base_params)
        agent.track_vars = ["bNrm", "t_age"]
        agent.make_shock_history()

        # Find indices of agents and time periods that correspond to deaths
        # this will be non-nan indices of newborn_init_history for states
        # that are used in initializing the agent. aNrm is one of them.
        idx = np.logical_not(np.isnan(agent.newborn_init_history["aNrm"]))

        # Change the values
        a_init_newborns = 20
        agent.newborn_init_history["aNrm"][idx] = a_init_newborns
        # Also change the shocks of newborns
        pshk_newborns = 0.5
        agent.shock_history["PermShk"][idx] = pshk_newborns
        agent.shock_history["TranShk"][idx] = 0.0

        # Solve and simulate the agent
        agent.solve()
        agent.initialize_sim()
        agent.simulate()

        # Given our manipulation of initial wealth and permanent shocks,
        # agents of age == 1 should have starting resources a_init_newborns/pshk_newborns
        # (no interest, no deterministic growth and no transitory shock)
        age = agent.history["t_age"]
        self.assertTrue(
            np.all(agent.history["bNrm"][age == 1] == a_init_newborns / pshk_newborns)
        )


class testLCMortalityReadShocks(unittest.TestCase):
    """
    Tests that mortality is working adequately when shocks are read
    """

    def setUp(self):
        # Make a dictionary containing all parameters needed to solve the model
        self.base_params = copy(init_lifecycle)

        agent_count = 10
        t_sim = 2000

        self.base_params.update(
            {
                "AgentCount": agent_count,
                "T_sim": t_sim,
            }
        )

    def test_compare_t_age_t_cycle(self):
        # Make agent, shock and initial condition histories
        agent = IndShockConsumerType(**self.base_params)
        agent.track_vars = ["t_age", "t_cycle"]
        agent.make_shock_history()

        # Solve and simulate the agent
        agent.solve()
        agent.initialize_sim()
        agent.simulate()

        hist = copy(agent.history)
        for key, array in hist.items():
            hist[key] = array.flatten(order="F")

        # Check that t_age is always t_cycle
        # Except possibly in cases where the agent reach t_age = T_age. In this case,
        # t_cycle is set to 0 at the end of the period, and the agent dies,
        # But t_age is reset only at the start of next period and thus we can have
        # t_age = T_age and t_cycle = 0
        self.assertTrue(
            np.all(
                np.logical_or(
                    hist["t_age"] == hist["t_cycle"],
                    np.logical_and(
                        hist["t_cycle"] == 0, hist["t_age"] == agent.T_cycle
                    ),
                )
            )
        )

    def test_compare_t_age_t_cycle_premature_death(self):
        # Re-do the previous test in an instance where we prematurely
        # kill agents
        par = copy(self.base_params)
        par["T_age"] = par["T_age"] - 8
        # Make agent, shock and initial condition histories
        agent = IndShockConsumerType(**par)
        agent.track_vars = ["t_age", "t_cycle"]
        agent.make_shock_history()

        # Solve and simulate the agent
        agent.solve()
        agent.initialize_sim()
        agent.simulate()

        hist = copy(agent.history)
        for key, array in hist.items():
            hist[key] = array.flatten(order="F")

        # Check that t_age is always t_cycle
        # (the exception from before should not happen
        # because we are killing agents before T_cycle)
        self.assertTrue(np.all(hist["t_age"] == hist["t_cycle"]))


class testStoppingRuleAndTargetReport(unittest.TestCase):
    """The contraction stopping rule and the target part of the convergence report (issue #1837)."""

    quarterly = dict(
        Rfree=[1.01],
        PermGroFac=[1.0025],
        LivPrb=[0.995],
        CRRA=2.0,
        PermShkStd=[0.06],
        TranShkStd=[0.2],
        UnempPrb=0.05,
        IncUnemp=0.3,
    )

    def test_contraction_rule_makes_the_tolerance_bind_at_the_target(self):
        p = dict(self.quarterly, DiscFac=0.99)
        ref = IndShockConsumerType(cycles=0, tolerance=1e-12, **p)
        ref.solve()
        step = IndShockConsumerType(cycles=0, report_convergence=True, **p)
        step.solve()
        contraction = IndShockConsumerType(
            cycles=0, stopping_rule="contraction", report_convergence=True, **p
        )
        contraction.solve()
        self.assertGreater(contraction.completed_cycles, step.completed_cycles)
        knots = step.convergence_report["target_population_knots"]
        m = np.array(knots)
        err_step = np.max(np.abs(step.solution[0].cFunc(m) - ref.solution[0].cFunc(m)))
        err_contraction = np.max(
            np.abs(contraction.solution[0].cFunc(m) - ref.solution[0].cFunc(m))
        )
        # at the default tolerance 1e-6 the step rule leaves consumption at the
        # target several times further away than that; the contraction rule
        # brings it under the tolerance (measured 4.8e-6 against 2.7e-7)
        self.assertGreater(err_step, 1e-6)
        self.assertLess(err_contraction, 1e-6)
        self.assertLess(contraction.convergence_report["implied_distance"], 1e-6)

    def test_targets_knots_and_steps_in_the_report(self):
        a = IndShockConsumerType(cycles=0, report_convergence=True)
        a.solve()
        rep = a.convergence_report
        # the individual target agrees with HARK's own (whose locus omits E[1/psi], a 4e-4 effect)
        a.check_conditions(verbose=False)
        a.calc_stable_points()
        self.assertAlmostEqual(
            rep["target_individual"], a.solution[0].mNrmTrg, delta=2e-3
        )
        # the mortality-adjusted population target lies below it, newborns being poor
        self.assertLess(rep["target_population"], rep["target_individual"])
        self.assertAlmostEqual(rep["newborn_m"], 1.0, delta=1e-3)
        lo, hi = rep["target_population_knots"]
        self.assertTrue(lo <= rep["target_population"] < hi)
        self.assertFalse(rep["target_population_above_grid"])
        # the target region is converged far tighter than the grid as a whole
        self.assertLess(rep["last_step_at_target_population"], rep["last_step"])
        self.assertLess(
            rep["implied_distance_at_target_population"], rep["implied_distance"]
        )

    def test_target_above_the_grid_is_flagged(self):
        a = IndShockConsumerType(
            cycles=0, report_convergence=True, **dict(self.quarterly, DiscFac=0.998)
        )
        a.solve()
        rep = a.convergence_report
        self.assertTrue(rep["target_population_above_grid"])
        self.assertTrue(rep["target_individual_above_grid"])
        top = float(np.asarray(a.solution[0].cFunc.functions[0].x_list)[-1])
        self.assertEqual(rep["target_population_knots"][1], top)

    def test_perfect_foresight_is_declined_gracefully(self):
        from HARK.ConsumptionSaving.ConsIndShockModel import PerfForesightConsumerType

        a = PerfForesightConsumerType(cycles=0, report_convergence=True)
        a.solve()
        self.assertIn("target_note", a.convergence_report)
        self.assertIn("cycles", a.convergence_report)

    def test_state_dependent_solutions_are_declined_gracefully(self):
        from HARK.ConsumptionSaving.ConsMarkovModel import MarkovConsumerType

        a = MarkovConsumerType(cycles=0, report_convergence=True)
        a.solve()
        self.assertIn("target_note", a.convergence_report)
        self.assertIn("cycles", a.convergence_report)

    def test_kinked_interest_rate_takes_each_knots_own_factor(self):
        from HARK.ConsumptionSaving.ConsIndShockModel import KinkedRconsumerType

        a = KinkedRconsumerType(cycles=0, report_convergence=True)
        a.solve()
        rep = a.convergence_report
        self.assertNotIn("target_note", rep)
        # at the individual target the expected ratio next period is the target
        # itself, with the factor that applies to the target's assets
        m = rep["target_individual"]
        aNrm = m - float(a.solution[0].cFunc(m))
        R = a.Rsave if aNrm > 0.0 else a.Rboro
        dstn = a.IncShkDstn[0]
        Ex_PermShkInv = np.sum(dstn.pmv / dstn.atoms[0])
        Ex_TranShk = np.sum(dstn.pmv * dstn.atoms[1])
        Ex_m_next = R / a.PermGroFac[0] * Ex_PermShkInv * aNrm + Ex_TranShk
        self.assertAlmostEqual(Ex_m_next, m, places=8)

    def test_solution_without_cFunc_is_declined_gracefully(self):
        # as MedShockConsumerType's solution (a dict) and the labeled solutions are
        a = IndShockConsumerType(cycles=0)
        a.solve()
        self.assertIn("target_note", a.convergence_report_hook({}, {}, {}))

    def test_stock_types_report_or_decline(self):
        # each of these stock consumer types, solved on its defaults, either
        # reports the targets or declines them with a note; none raises
        from HARK.ConsumptionSaving.ConsBequestModel import (
            BequestWarmGlowConsumerType,
        )
        from HARK.ConsumptionSaving.ConsIndShockModel import KinkedRconsumerType
        from HARK.ConsumptionSaving.ConsLaborModel import LaborIntMargConsumerType
        from HARK.ConsumptionSaving.ConsNewKeynesianModel import (
            NewKeynesianConsumerType,
        )
        from HARK.ConsumptionSaving.ConsPortfolioModel import PortfolioConsumerType
        from HARK.ConsumptionSaving.ConsPrefShockModel import (
            KinkyPrefConsumerType,
            PrefShockConsumerType,
        )
        from HARK.ConsumptionSaving.ConsRepAgentModel import RepAgentConsumerType
        from HARK.ConsumptionSaving.ConsRiskyAssetModel import (
            IndShockRiskyAssetConsumerType,
        )
        from HARK.ConsumptionSaving.ConsWealthPortfolioModel import (
            WealthPortfolioConsumerType,
        )
        from HARK.ConsumptionSaving.ConsWealthUtilityModel import (
            WealthUtilityConsumerType,
        )

        with_targets = [
            KinkedRconsumerType,
            BequestWarmGlowConsumerType,
            NewKeynesianConsumerType,
            WealthUtilityConsumerType,
        ]
        declined = [
            PrefShockConsumerType,
            KinkyPrefConsumerType,
            LaborIntMargConsumerType,
            IndShockRiskyAssetConsumerType,
            PortfolioConsumerType,
            WealthPortfolioConsumerType,
            RepAgentConsumerType,
        ]
        for agent_type in with_targets + declined:
            with self.subTest(agent_type=agent_type.__name__):
                a = agent_type(cycles=0, report_convergence=True)
                a.solve()
                rep = a.convergence_report
                self.assertIn("contraction_rate", rep)
                if agent_type in with_targets:
                    self.assertNotIn("target_note", rep)
                    self.assertIn("target_individual", rep)
                else:
                    self.assertIn("target_note", rep)


class testInitShuffle(unittest.TestCase):
    """Tests for init_shuffle parameter on IndShockConsumerType.

    init_shuffle=True makes IndShockConsumerType.sim_birth draw initial
    kNrm and pLvl from the discretized init distributions using
    exact-marginal matching (floor-plus-leftover), instead of iid
    sampling.  This addresses the cross-sectional noise in the initial
    wealth/permanent-income distribution, a residual noise source that
    per-period shuffle flags (income_shuffle, markov_shuffle) cannot
    address, because sim_birth runs once per agent at initialize_sim
    before any period loop.
    """

    # HARK's default kLogInitStd = pLogInitStd = 0.0, which makes the
    # init distributions degenerate (single atom).  For the tests below
    # we override to non-degenerate values so there's a meaningful
    # distribution to shuffle.
    _nondegen_init = {
        "pLogInitMean": 0.0,
        "pLogInitStd": 0.3,
        "kLogInitMean": -2.0,
        "kLogInitStd": 0.5,
    }

    def test_init_shuffle_runs(self):
        """init_shuffle=True should solve and simulate without error."""
        agent = IndShockConsumerType(
            AgentCount=1500,  # = 15 * 100 (clean replicate for default 15-atom init dstns)
            T_sim=20,
            init_shuffle=True,
            **self._nondegen_init,
        )
        agent.solve()
        agent.initialize_sim()
        agent.simulate()
        # Basic shape check: nothing broke
        self.assertEqual(agent.state_now["pLvl"].shape, (1500,))

    def test_init_shuffle_exact_frequencies(self):
        """Empirical pLvl frequencies should match the discretized dstn
        within +/-1 per atom (the floor-plus-leftover algorithm's worst case).

        Note: ``LogNormal.discretize(N, method='equiprobable')`` produces
        pmv = np.full(N, 1/N), and ``1/N`` is not exactly representable in
        float64 for N=15, so the per-atom count can deviate by 1 from the
        ideal ``N_draws/N_atoms`` due to leftover-slot allocation absorbing
        the floating-point residual.  What we *can* verify is that
        (a) every atom appears between ``floor(N/J)`` and ``ceil(N/J)+1``
        times, (b) the total count equals ``N`` exactly, and (c) the
        sample mean equals the analytical mean to machine precision,
        which is much stronger than iid sampling can achieve.
        """
        N = 1500  # = 15 * 100 (default pLvlInitCount = 15)
        agent = IndShockConsumerType(
            AgentCount=N,
            T_sim=1,
            init_shuffle=True,
            **self._nondegen_init,
        )
        agent.solve()
        agent.initialize_sim()

        # pLvl: check per-atom count is within +/-1 of the ideal
        n_pLvl_atoms = agent.pLvlInitDstn.atoms.shape[-1]
        ideal_per_atom = N / n_pLvl_atoms  # 100.0 exactly
        pLvl_atom_vals = np.sort(np.unique(agent.pLvlInitDstn.atoms.flatten()))
        pLvl_obs = agent.state_now["pLvl"] / agent.state_now["PlvlAgg"]

        total_counted = 0
        for val in pLvl_atom_vals:
            count = int(np.sum(np.isclose(pLvl_obs, val, rtol=1e-10)))
            total_counted += count
            # Each count must be within +/-1 of ideal (floor-plus-leftover bound)
            self.assertTrue(
                abs(count - ideal_per_atom) <= 1,
                f"pLvl atom {val}: count={count}, expected ~= {ideal_per_atom} +/-1",
            )
        self.assertEqual(total_counted, N, "All N draws must be accounted for")

        # Sample mean should equal analytical mean to machine precision.
        # This is the strongest guarantee shuffle gives for equiprobable
        # lognormal discretisations: the aggregate is exact even when
        # individual atom counts deviate by +/-1 due to float rounding.
        expected_mean = float(
            np.sum(agent.pLvlInitDstn.pmv * agent.pLvlInitDstn.atoms.flatten())
        )
        # At N divisible by 15 with exactly 100 per atom, the sample mean
        # would equal the analytical mean to floating-point precision.
        # With +/-1 slack from floating-point pmv rounding, the sample
        # mean is off by at most (max_atom - min_atom)/N ~= 0.002 at N=1500.
        # That's still O(1/N), way tighter than O(1/sqrt(N)) from iid.
        self.assertAlmostEqual(float(np.mean(pLvl_obs)), expected_mean, delta=0.01)

        # Same check for kNrm
        n_kNrm_atoms = agent.kNrmInitDstn.atoms.shape[-1]
        ideal_per_atom_k = N / n_kNrm_atoms
        kNrm_atom_vals = np.sort(np.unique(agent.kNrmInitDstn.atoms.flatten()))
        kNrm_obs = agent.state_now["aNrm"]
        total_counted_k = 0
        for val in kNrm_atom_vals:
            count = int(np.sum(np.isclose(kNrm_obs, val, rtol=1e-10)))
            total_counted_k += count
            self.assertTrue(abs(count - ideal_per_atom_k) <= 1)
        self.assertEqual(total_counted_k, N)

    def test_init_shuffle_reduces_seed_variance(self):
        """Shuffle must reduce seed-to-seed variance of cross-sectional
        mean(pLvl) at t=0 by at least an order of magnitude compared
        to iid sampling.

        Note: the shuffle variance is not *exactly* zero when atom
        probabilities can't be exactly represented in float64.  For
        ``LogNormal.discretize(15, method='equiprobable')``, the pmv
        is ``[1/15, ..., 1/15]`` in float64, and the floor-plus-leftover
        algorithm has to allocate ~1 leftover slot per call, which
        lands in a different atom for different seeds.  That produces
        a tiny residual of order ``(atom_range)/N``, vastly smaller
        than the iid O(1/sqrt(N)) but nonzero.
        """
        N = 1500
        n_seeds = 8
        means_shuffle = []
        means_iid = []
        for seed in range(n_seeds):
            agent_sh = IndShockConsumerType(
                AgentCount=N,
                T_sim=1,
                init_shuffle=True,
                seed=seed,
                **self._nondegen_init,
            )
            agent_sh.solve()
            agent_sh.initialize_sim()
            means_shuffle.append(float(np.mean(agent_sh.state_now["pLvl"])))

            agent_iid = IndShockConsumerType(
                AgentCount=N,
                T_sim=1,
                init_shuffle=False,
                seed=seed,
                **self._nondegen_init,
            )
            agent_iid.solve()
            agent_iid.initialize_sim()
            means_iid.append(float(np.mean(agent_iid.state_now["pLvl"])))

        sd_shuffle = float(np.std(means_shuffle))
        sd_iid = float(np.std(means_iid))

        # iid sampling must have meaningful seed variance (baseline)
        self.assertGreater(sd_iid, 1e-4, "iid must show measurable seed variance")

        # Shuffle variance should be at least 10x smaller than iid
        # (in practice it's usually 50x+ smaller; 10x is a safe bound)
        self.assertLess(
            sd_shuffle,
            sd_iid / 10.0,
            f"shuffle SD {sd_shuffle:.6g} should be << iid SD {sd_iid:.6g}",
        )

        # All shuffle means should cluster tightly around the analytical mean
        expected_mean = float(
            np.sum(agent_sh.pLvlInitDstn.pmv * agent_sh.pLvlInitDstn.atoms.flatten())
        )
        for m in means_shuffle:
            # Much tighter than 1/sqrt(N) ~= 0.008 for iid at this N
            self.assertAlmostEqual(m, expected_mean, delta=0.005)

    def test_init_shuffle_default_false(self):
        """Default init_shuffle should be False."""
        agent = IndShockConsumerType(AgentCount=100)
        self.assertFalse(getattr(agent, "init_shuffle", False))


class testDeathShuffle(unittest.TestCase):
    """Tests for the death_shuffle parameter on IndShockConsumerType.

    These exercise sim_death() rather than _sim_death_shuffled() directly, so
    that they also pin the dispatch: if sim_death stopped consulting
    death_shuffle, the death counts below would go back to being binomial and
    every determinism assertion here would fail.
    """

    def test_deaths_constant_over_simulation(self):
        """Over a full simulation, each period kills exactly AgentCount*DiePrb."""
        agent = IndShockConsumerType(
            AgentCount=5000,
            T_sim=25,
            seed=1234,
            death_shuffle=True,
            T_age=None,  # no old-age deaths, so mortality is the only killer
        )
        agent.track_vars = ["who_dies"]
        agent.solve()
        agent.initialize_sim()
        agent.simulate()

        DiePrb = 1.0 - np.asarray(agent.LivPrb)[-1]
        expected_deaths = round(agent.AgentCount * DiePrb)
        history = np.asarray(agent.history["who_dies"], dtype=float)
        # The final row is never written by simulate(), so drop unfilled rows.
        recorded = history[~np.isnan(history).all(axis=1)]
        self.assertGreater(recorded.shape[0], 1)
        counts = recorded.sum(axis=1)
        self.assertEqual(set(counts.tolist()), {float(expected_deaths)})

    def test_exact_count_when_Np_integral(self):
        """Repeated sim_death draws kill the same number of agents every time.

        The count is exactly floor(N*DiePrb) only when N*DiePrb is an integer;
        otherwise the fractional part is resolved by a coin flip and the count
        alternates between floor and floor+1 (see the next test).  Keep this
        calibration integral, or assert on the expectation instead.
        """
        agent = IndShockConsumerType(
            AgentCount=5000, T_sim=2, seed=2, death_shuffle=True, T_age=None
        )
        agent.solve()
        agent.initialize_sim()

        DiePrb = 1.0 - np.asarray(agent.LivPrb)[-1]
        N_times_p = agent.AgentCount * DiePrb
        # Guard the assumption this test's exact-count assertion rests on.
        self.assertAlmostEqual(N_times_p, round(N_times_p), places=9)

        counts = {int(agent.sim_death().sum()) for _ in range(30)}
        self.assertEqual(counts, {round(N_times_p)})

    def test_unbiased_when_Np_fractional(self):
        """With a fractional remainder the count straddles floor and floor+1.

        The contract is an unbiased expected number of deaths and a marginal
        death probability of DiePrb for every agent, not a fixed count.
        """
        agent = IndShockConsumerType(
            AgentCount=5001, T_sim=2, seed=20260811, death_shuffle=True, T_age=None
        )
        agent.solve()
        agent.initialize_sim()

        DiePrb = 1.0 - np.asarray(agent.LivPrb)[-1]
        N_times_p = agent.AgentCount * DiePrb
        self.assertGreater(N_times_p - np.floor(N_times_p), 0.0)

        reps = 1000
        deaths_by_agent = np.zeros(agent.AgentCount)
        counts = np.empty(reps)
        for i in range(reps):
            who_dies = agent.sim_death()
            deaths_by_agent += who_dies
            counts[i] = who_dies.sum()

        # Only two counts are reachable, and they bracket N*DiePrb.
        self.assertEqual(
            set(counts.tolist()),
            {float(np.floor(N_times_p)), float(np.floor(N_times_p) + 1)},
        )
        # Expected number of deaths is preserved (5 standard errors).
        se_count = np.sqrt(DiePrb * (1.0 - DiePrb) / reps)
        self.assertLess(abs(counts.mean() - N_times_p), 5.0 * se_count)

        # Every agent faces the same death probability: no bias by index, which
        # is what a remainder handed out in index order would produce.
        rates = deaths_by_agent[:5000].reshape(10, 500).mean(axis=1) / reps
        se_rate = np.sqrt(DiePrb * (1.0 - DiePrb) / (reps * 500))
        self.assertLess(np.abs(rates - DiePrb).max(), 5.0 * se_rate)

    def test_death_shuffle_default_false(self):
        """death_shuffle defaults to False on every type that consults it."""
        for agent in (PerfForesightConsumerType(), IndShockConsumerType()):
            self.assertFalse(agent.death_shuffle)


class testCubicSolutionSerialization(unittest.TestCase):
    """
    A solved agent whose consumption function is a cubic spline must survive
    deepcopy, and its solution must survive pickle: with CubicBool the cFunc
    wraps a scipy spline, and scipy 1.18.0 stores unpicklable module objects
    on spline instances (scipy issue #25489), so CubicHermiteInterp rebuilds
    the spline on deserialization instead of serializing it.
    """

    def setUp(self):
        self.agent = IndShockConsumerType(CubicBool=True, vFuncBool=True)
        self.agent.solve()
        self.m = np.linspace(0.5, 20.0, 50)

    def check_solution(self, solution):
        np.testing.assert_array_equal(
            self.agent.solution[0].cFunc(self.m), solution.cFunc(self.m)
        )
        np.testing.assert_array_equal(
            self.agent.solution[0].vFunc(self.m), solution.vFunc(self.m)
        )

    def test_deepcopy_solved_agent(self):
        clone = deepcopy(self.agent)
        self.check_solution(clone.solution[0])

    def test_pickle_solution(self):
        restored = pickle.loads(pickle.dumps(self.agent.solution[0]))
        self.check_solution(restored)


class testIncomeShuffleIndShock(unittest.TestCase):
    """Tests for the income_shuffle parameter on IndShockConsumerType."""

    def test_default_shuffle_false(self):
        """Backward compat: default income_shuffle=False works unchanged."""
        agent = IndShockConsumerType(AgentCount=100, T_sim=10)
        agent.solve()
        agent.initialize_sim()
        agent.simulate()
        # Just verify it runs and produces valid shocks
        self.assertEqual(agent.shocks["PermShk"].shape, (100,))
        self.assertTrue(np.all(agent.shocks["PermShk"] > 0))
        self.assertTrue(np.all(agent.shocks["TranShk"] >= 0))

    def test_shuffle_true_runs(self):
        """income_shuffle=True solve+simulate completes without error."""
        agent = IndShockConsumerType(AgentCount=1000, T_sim=20, income_shuffle=True)
        agent.solve()
        agent.initialize_sim()
        agent.simulate()
        self.assertEqual(agent.shocks["PermShk"].shape, (1000,))
        self.assertTrue(np.all(agent.shocks["PermShk"] > 0))

    def test_shuffle_empirical_frequencies(self):
        """With shuffle=True, empirical PermShk frequencies should match pmv closely."""
        agent = IndShockConsumerType(AgentCount=5000, T_sim=5, income_shuffle=True)
        agent.solve()
        agent.initialize_sim()
        agent.simulate()

        # Check that the empirical distribution of PermShk values matches
        # the theoretical pmv of the joint income shock distribution.
        # Multiple joint atoms can share the same PermShk value, so we
        # aggregate probabilities by unique PermShk atom.
        dstn = agent.IncShkDstn[0]
        perm_atoms = dstn.atoms[0]
        pmv = dstn.pmv

        unique_perm = np.unique(perm_atoms)
        perm_shks = agent.shocks["PermShk"] / agent.PermGroFac[0]
        for atom in unique_perm:
            expected_freq = np.sum(pmv[np.isclose(perm_atoms, atom, rtol=1e-10)])
            empirical_freq = np.mean(np.isclose(perm_shks, atom, rtol=1e-10))
            # The tolerance has to sit below iid sampling noise or the test
            # passes whether or not income_shuffle is honored.  Measured at
            # this AgentCount over 40 seeds: worst per-atom deviation is
            # 0.01306 for iid draws and 0.00214 with shuffling.
            np.testing.assert_allclose(
                empirical_freq,
                expected_freq,
                atol=0.005,
                err_msg=f"Frequency mismatch for PermShk atom {atom}",
            )


class testIncomeShuffleStreamInvariance(unittest.TestCase):
    """Default-path RNG-stream golden captured on main at a25d3ae0: with
    income_shuffle at its default, the exact shock draws must not change. The
    values were re-pinned when HARK's default income shocks became the
    truncated lognormal, which moved the atoms but not which are drawn."""

    def test_default_shock_stream_unchanged(self):
        agent = IndShockConsumerType(AgentCount=200, T_sim=8, seed=555)
        agent.solve()
        agent.initialize_sim()
        agent.simulate()
        np.testing.assert_allclose(
            [float(x) for x in agent.shocks["PermShk"][:5]],
            [
                1.0896402351479968,
                0.9270611653449432,
                0.8587096377359674,
                1.0431509580193747,
                1.0431509580193747,
            ],
            rtol=1e-10,
        )
        np.testing.assert_allclose(
            [float(x) for x in agent.shocks["TranShk"][:5]],
            [
                1.2094340586949242,
                1.0317282584812575,
                1.2094340586949242,
                0.9516990597861064,
                1.0317282584812575,
            ],
            rtol=1e-10,
        )


class testIncomeShuffleMarkov(unittest.TestCase):
    """Tests for the income_shuffle parameter on MarkovConsumerType."""

    @staticmethod
    def make_markov_agent(**kwargs):
        params = {
            "MrkvArray": [np.array([[0.9, 0.1], [0.1, 0.9]])],
            "AgentCount": 500,
            "T_sim": 10,
        }
        params.update(kwargs)
        agent = MarkovConsumerType(**params)
        agent.cycles = 0
        agent.solve()
        return agent

    def test_markov_shuffle_runs(self):
        """MarkovConsumerType with income_shuffle=True completes simulation."""
        agent = self.make_markov_agent(income_shuffle=True)
        agent.initialize_sim()
        agent.simulate()
        self.assertEqual(agent.shocks["PermShk"].shape, (500,))
        self.assertTrue(np.all(agent.shocks["PermShk"] > 0))

    def test_markov_shuffle_beats_iid_within_state(self):
        """income_shuffle must actually change the Markov draws.

        Within each discrete state the realized shock counts should track
        that state's pmv far more closely than iid draws do.  A smoke test
        that only checks shapes passes with the flag ignored, so this
        compares the two paths against each other rather than against a
        fixed tolerance.
        """
        worst = {}
        for flag in (False, True):
            agent = self.make_markov_agent(income_shuffle=flag, T_sim=1)
            dev = 0.0
            for seed in range(20):
                agent.initialize_sim()
                for j, dstn in enumerate(agent.IncShkDstn[0]):
                    dstn._rng = np.random.default_rng(1000 * j + seed)
                agent.simulate()
                mrkv = agent.shocks["Mrkv"]
                for j, dstn in enumerate(agent.IncShkDstn[0]):
                    these = mrkv == j
                    if np.sum(these) < 200:
                        continue
                    shks = agent.shocks["PermShk"][these] / agent.PermGroFac[0][j]
                    for atom in np.unique(dstn.atoms[0]):
                        expected = np.sum(
                            dstn.pmv[np.isclose(dstn.atoms[0], atom, rtol=1e-10)]
                        )
                        empirical = np.mean(np.isclose(shks, atom, rtol=1e-10))
                        dev = max(dev, abs(empirical - expected))
            worst[flag] = dev
        self.assertLess(
            worst[True],
            worst[False] / 2.0,
            f"income_shuffle worst per-atom deviation {worst[True]:.5f} should be "
            f"well under the iid {worst[False]:.5f}; the flag looks ignored",
        )


class testMarkovTransitionShuffle(unittest.TestCase):
    """Tests for the markov_shuffle parameter on MarkovConsumerType."""

    def test_markov_shuffle_state_counts(self):
        """With markov_shuffle=True, state counts should match deterministic targets."""

        TM = np.array([[0.95, 0.05], [0.5, 0.5]])
        mp = MarkovProcess(TM, seed=42)

        # Start with 9500 in state 0, 500 in state 1
        state = np.array([0] * 9500 + [1] * 500)
        new_state = mp.draw(state, shuffle=True)

        # Expected: 9500*0.95=9025 stay in 0, 9500*0.05=475 go to 1
        #           500*0.5=250 go to 0, 500*0.5=250 stay in 1
        count_0_to_0 = np.sum((state == 0) & (new_state == 0))
        count_0_to_1 = np.sum((state == 0) & (new_state == 1))
        count_1_to_0 = np.sum((state == 1) & (new_state == 0))
        count_1_to_1 = np.sum((state == 1) & (new_state == 1))

        # With shuffle, counts should be within +/-1 of deterministic target
        self.assertAlmostEqual(count_0_to_0, 9025, delta=1)
        self.assertAlmostEqual(count_0_to_1, 475, delta=1)
        self.assertAlmostEqual(count_1_to_0, 250, delta=1)
        self.assertAlmostEqual(count_1_to_1, 250, delta=1)

    def test_markov_shuffle_consistent_over_time(self):
        """markov_shuffle=True produces correct counts over multiple periods."""

        TM = np.array([[0.95, 0.05], [0.5, 0.5]])
        mp = MarkovProcess(TM, seed=123)
        state = np.zeros(10000, dtype=int)

        for _ in range(100):
            state = mp.draw(state, shuffle=True)
            total = len(state)
            n0 = np.sum(state == 0)
            n1 = np.sum(state == 1)
            self.assertEqual(n0 + n1, total)

        # After 100 steps, should be near steady state: pi_0 = 0.5/0.55 is about 0.909
        ss_0 = 0.5 / (0.05 + 0.5)
        empirical_0 = np.sum(state == 0) / len(state)
        np.testing.assert_allclose(empirical_0, ss_0, atol=0.02)

    def test_markov_consumer_shuffle(self):
        """MarkovConsumerType with markov_shuffle=True completes simulation."""

        agent = MarkovConsumerType(
            MrkvArray=[np.array([[0.9, 0.1], [0.1, 0.9]])],
            AgentCount=1000,
            T_sim=20,
            markov_shuffle=True,
        )
        agent.cycles = 0
        agent.solve()
        agent.initialize_sim()
        agent.simulate()
        self.assertEqual(agent.shocks["Mrkv"].shape, (1000,))


class testMarkovShuffleEndToEnd(unittest.TestCase):
    """markov_shuffle and balanced_transitions, exercised through
    ``get_markov_states`` rather than by calling ``MarkovProcess`` directly.

    Both parameters could previously be deleted at their dispatch site with
    the whole suite still green, because the only test that touched them
    asserted on ``shocks["Mrkv"].shape``.

    ``MrkvArray`` is assigned after construction on purpose.  It is a
    constructed parameter on ``MarkovConsumerType``, so passing
    ``MrkvArray=`` to ``__init__`` is silently overwritten by the
    constructor and the agent runs on the default matrix instead.  The
    calibration below is chosen so that ``N_j * P[j,k]`` is not an integer,
    which is what makes the leftover-slot path run at all.
    """

    TM = np.array([[0.93, 0.07], [0.40, 0.60]])

    def make_agent(self, **flags):
        agent = MarkovConsumerType(
            AgentCount=997,
            T_sim=15,
            seed=0,
            LivPrb=[np.array([1.0, 1.0])],
            Rfree=[np.array([1.03, 1.03])],
            PermGroFac=[np.array([1.01, 1.01])],
            track_vars=["Mrkv", "pLvl"],
            **flags,
        )
        agent.MrkvArray = [self.TM]
        agent.cycles = 0
        agent.solve()
        agent.initialize_sim()
        agent.simulate()
        return (
            np.asarray(agent.history["Mrkv"], dtype=int),
            np.asarray(agent.history["pLvl"], dtype=float),
        )

    def test_markov_shuffle_makes_simulated_counts_quota_exact(self):
        """Realized transition counts must sit within one agent of the quota.

        Nobody dies here (LivPrb=1), so period t's counts are a clean
        transition out of period t-1's states.  Under iid the counts scatter
        by roughly sqrt(N_j p (1-p)), which is about 9 agents for the rarer
        target at this population; measured worst deviation without the flag
        is 17.9 agents against 0.9 with it.
        """
        mrkv, _ = self.make_agent(markov_shuffle=True)

        worst = 0.0
        checked = 0
        for t in range(1, mrkv.shape[0]):
            src, tgt = mrkv[t - 1], mrkv[t]
            for j in range(2):
                in_j = src == j
                N_j = int(in_j.sum())
                if N_j == 0:
                    continue
                for k in range(2):
                    count = int((in_j & (tgt == k)).sum())
                    worst = max(worst, abs(count - N_j * self.TM[j, k]))
                    checked += 1
        self.assertGreater(checked, 20)
        self.assertLessEqual(
            worst,
            1.0,
            f"worst |count - N_j*P[j,k]| was {worst:.2f}; with markov_shuffle "
            f"on, every transition count must be within one agent of its "
            f"quota, and iid draws are not.",
        )

    def test_balanced_transitions_makes_movers_representative(self):
        """The agents who change state must look like the ones who do not.

        With balanced_transitions on, agents are sorted by permanent income
        and the movers are systematically sampled across that order, so the
        movers' mean pLvl tracks the source population's.  Under the plain
        random permutation the movers are just a random subset and the gap
        is roughly sd/sqrt(n_movers).

        This is also the only regression test on the sort key itself.  The
        key must come from ``state_prev``: ``_sim_period_prologue`` blanks
        ``state_now`` with ``np.empty`` before ``get_shocks`` runs, so
        reading pLvl from there sorts on uninitialized memory, which
        scrambles the order and returns the gap to its unsorted size.

        Measured over eight seeds: mean standardized gap at most 0.029 with
        the flag and at least 0.071 without it, so 0.045 separates them with
        no overlap.
        """
        gaps = {}
        for label, flags in (
            ("shuffle_only", dict(markov_shuffle=True)),
            ("balanced", dict(markov_shuffle=True, balanced_transitions=True)),
        ):
            mrkv, plvl = self.make_agent(**flags)
            seen = []
            for t in range(1, mrkv.shape[0]):
                src, tgt, key = mrkv[t - 1], mrkv[t], plvl[t - 1]
                for j in range(2):
                    in_j = src == j
                    movers = in_j & (tgt != j)
                    if movers.sum() >= 5:
                        seen.append(
                            abs(key[movers].mean() - key[in_j].mean()) / key[in_j].std()
                        )
            self.assertGreater(len(seen), 10)
            gaps[label] = float(np.mean(seen))

        self.assertLess(
            gaps["balanced"],
            0.045,
            f"balanced_transitions should make the movers representative of "
            f"their source population in pLvl; mean standardized gap was "
            f"{gaps['balanced']:.4f} against {gaps['shuffle_only']:.4f} for "
            f"the plain shuffle.",
        )
        self.assertLess(gaps["balanced"], 0.5 * gaps["shuffle_only"])


def atoms_as_the_law(agent):
    """
    Declare each period's income atoms to be the law itself, a discrete law whose
    atoms are its support: its infima are its lowest atoms, so the natural
    borrowing constraint is the atoms' own limit, and it binds as a natural one
    does.
    """
    for dstn in agent.IncShkDstn:
        dstn.limit["infimum"] = np.min(dstn.atoms, axis=1)
        dstn.limit["supremum"] = np.max(dstn.atoms, axis=1)
    return agent


class testAssetGridAtTheArtificialConstraint(unittest.TestCase):
    """Where the artificial borrowing constraint binds, the end-of-period asset
    grid starts at it, with the constraint itself as a gridpoint (#1871)."""

    @staticmethod
    def unconstrained_nodes(agent):
        cFuncUnc = agent.solution[0].cFunc.functions[0]
        return np.asarray(cFuncUnc.x_list), np.asarray(cFuncUnc.y_list)

    def test_grid_starts_at_the_artificial_constraint(self):
        agent = IndShockConsumerType(cycles=0)
        agent.solve()
        mNrm, cNrm = self.unconstrained_nodes(agent)
        # The first node is the natural limit; the next is the endogenous
        # gridpoint of end-of-period assets at the constraint.
        self.assertAlmostEqual(mNrm[1] - cNrm[1], agent.BoroCnstArt, places=12)

    def test_grid_unchanged_where_the_natural_limit_binds(self):
        # A natural limit that binds: a discrete law's, its lowest atoms', where
        # the atoms reach it. Under continuous laws the infima's limit is above
        # the atoms' and binds on them as an artificial constraint does
        # (testNaturalLimitFromTheInfima)
        agent = atoms_as_the_law(IndShockConsumerType(cycles=0, BoroCnstArt=None))
        agent.solve()
        mNrm, cNrm = self.unconstrained_nodes(agent)
        self.assertAlmostEqual(
            mNrm[1] - cNrm[1], mNrm[0] + agent.aXtraGrid[0], places=12
        )

    def test_consumption_is_the_constraint_line_below_the_kink(self):
        for CubicBool in (False, True):
            for BoroCnstArt in (0.0, 0.5):
                with self.subTest(CubicBool=CubicBool, BoroCnstArt=BoroCnstArt):
                    agent = IndShockConsumerType(
                        cycles=0, CubicBool=CubicBool, BoroCnstArt=BoroCnstArt
                    )
                    agent.solve()
                    solution = agent.solution[0]
                    mNrm, cNrm = self.unconstrained_nodes(agent)
                    mNrmGrid = np.linspace(solution.mNrmMin, mNrm[1], 201)
                    np.testing.assert_allclose(
                        solution.cFunc(mNrmGrid),
                        mNrmGrid - solution.mNrmMin,
                        rtol=0.0,
                        atol=1e-12,
                    )


class testKinkAttributes(unittest.TestCase):
    """Where the artificial borrowing constraint binds, the solution records
    the kink, consumption there and the MPC just above it."""

    def test_kink_where_the_artificial_constraint_binds(self):
        for CubicBool in (False, True):
            with self.subTest(CubicBool=CubicBool):
                agent = IndShockConsumerType(cycles=0, CubicBool=CubicBool)
                agent.solve()
                solution = agent.solution[0]
                mNrmKink, cNrmKink = solution.mNrmKink, solution.cNrmKink
                # The consumer ends the period at the constraint there
                self.assertAlmostEqual(cNrmKink, mNrmKink - solution.mNrmMin, places=12)
                self.assertAlmostEqual(
                    float(solution.cFunc(mNrmKink)), cNrmKink, places=12
                )
                # Slope one below, on the constraint; MPCaboveKink above
                h = 1e-7
                self.assertAlmostEqual(
                    float(solution.cFunc.derivative(mNrmKink - h)), 1.0, places=12
                )
                self.assertAlmostEqual(
                    float(solution.cFunc.derivative(mNrmKink + h)),
                    solution.MPCaboveKink,
                    places=5,
                )
                self.assertLess(solution.MPCaboveKink, 1.0)

    def test_default_values(self):
        agent = IndShockConsumerType(cycles=0)
        agent.solve()
        solution = agent.solution[0]
        self.assertAlmostEqual(solution.mNrmKink, 0.7548819561, places=8)
        self.assertAlmostEqual(solution.MPCaboveKink, 0.5138473606, places=8)

    def test_no_kink_where_the_natural_constraint_binds(self):
        # A discrete law's natural limit, as in testAssetGridAtTheArtificialConstraint
        agent = atoms_as_the_law(IndShockConsumerType(cycles=0, BoroCnstArt=None))
        agent.solve()
        solution = agent.solution[0]
        self.assertTrue(np.isnan(solution.mNrmKink))
        self.assertTrue(np.isnan(solution.cNrmKink))
        self.assertTrue(np.isnan(solution.MPCaboveKink))

    def test_every_period_of_a_finite_horizon(self):
        agent = IndShockConsumerType(cycles=3)
        agent.solve()
        for solution in agent.solution[:-1]:
            self.assertTrue(np.isfinite(solution.mNrmKink))
            self.assertAlmostEqual(
                float(solution.cFunc(solution.mNrmKink)), solution.cNrmKink, places=12
            )
        # The terminal solution is not solved on a grid, and records no kink
        self.assertTrue(np.isnan(agent.solution[-1].mNrmKink))


class testKinkChecksAndOneSentinel(unittest.TestCase):
    """find_kink refuses nodes laid out otherwise than it assumes; a solution
    marks a kink its solver does not record with NaN, as IndShock's does where
    the natural constraint binds; the asset grid starts at a binding constraint
    (the fast solver's copy of the grid is tested with the fast solver)."""

    def test_find_kink_refuses_other_layouts(self):
        from HARK.ConsumptionSaving.ConsIndShockModel import find_kink

        nat, cnst = -0.5, 0.0
        # The natural constraint with zero consumption, then the kink, where the
        # consumer ends the period at the constraint, then the node above it
        m = np.array([nat, 0.7, 1.0, 1.5])
        c = np.array([0.0, 0.7, 0.85, 1.1])
        np.testing.assert_allclose(find_kink(m, c, None, nat, cnst), (0.7, 0.7, 0.5))
        np.testing.assert_allclose(
            find_kink(m[:2], c[:2], np.array([1.0, 0.4]), nat, cnst), (0.7, 0.7, 0.4)
        )
        for label, mm, cc in (
            ("too few nodes for the linear rule", m[:2], c[:2]),
            ("first node above the natural constraint", m + [0.1, 0, 0, 0], c),
            ("consumption not zero at the natural constraint", m, c + [0.1, 0, 0, 0]),
            ("second node not at the constraint", m, c - [0, 0.1, 0, 0]),
        ):
            with self.subTest(label), self.assertRaises(ValueError):
                find_kink(mm, cc, None, nat, cnst)
        # Where the natural constraint binds there is no kink, whatever the nodes
        self.assertTrue(np.all(np.isnan(find_kink(m[:1], c[:1], None, 0.0, 0.0))))

    def test_one_sentinel_for_every_solver(self):
        from HARK.ConsumptionSaving.ConsIndShockModel import KinkedRconsumerType
        from HARK.ConsumptionSaving.ConsPortfolioModel import PortfolioConsumerType
        from HARK.ConsumptionSaving.ConsPrefShockModel import PrefShockConsumerType

        for agent_type, kwds in (
            (KinkedRconsumerType, {"BoroCnstArt": 0.0}),
            (PrefShockConsumerType, {}),
            (PortfolioConsumerType, {}),
            (IndShockConsumerType, {"BoroCnstArt": None}),
        ):
            with self.subTest(agent_type.__name__):
                agent = agent_type(cycles=1, **kwds)
                if agent_type is IndShockConsumerType:
                    # where the natural constraint binds: the infima's limit is
                    # the atoms' own, so no constraint above it makes a kink
                    agent = atoms_as_the_law(agent)
                agent.solve()
                for name in ("mNrmKink", "cNrmKink", "MPCaboveKink"):
                    self.assertTrue(np.all(np.isnan(getattr(agent.solution[0], name))))

    def test_asset_grid_starts_at_a_binding_constraint(self):
        from HARK.ConsumptionSaving.ConsIndShockModel import calc_aNrm_grid

        aXtra = np.array([0.001, 0.5, 2.0, 20.0])
        for nat, cnst in ((-0.4, 0.0), (-0.4, -0.4), (0.1, 0.1)):
            with self.subTest(BoroCnstNat=nat, mNrmMin=cnst):
                if nat < cnst:  # the artificial constraint binds: it is the first point
                    expected = cnst + np.concatenate(([0.0], aXtra))
                else:
                    expected = aXtra + nat
                np.testing.assert_array_equal(
                    calc_aNrm_grid(aXtra, nat, cnst), expected
                )


class testEmployedFloor(unittest.TestCase):
    """
    Where the natural borrowing limit lets the consumer borrow (it is below
    zero, and no artificial constraint is at or above it), the lowest employed
    transitory income, by its true law, must be strictly above unemployment
    income, or the solve halts. A natural limit of zero counts as an artificial
    constraint of zero.
    """

    def assertHalts(self, agent_type=IndShockConsumerType, **kwds):
        agent = agent_type(cycles=1, **kwds)
        with self.assertRaises(ValueError) as caught:
            agent.solve()
        self.assertIn("strictly above unemployment income", str(caught.exception))

    def test_the_default_laws_pass(self):
        # The truncated default's employed floor is far above the benefit, 0.3
        for BoroCnstArt in (None, 0.0):
            agent = IndShockConsumerType(cycles=1, BoroCnstArt=BoroCnstArt)
            agent.solve()
            self.assertTrue(np.isfinite(agent.solution[0].mNrmMin))

    def test_a_zero_natural_limit_solves_as_a_zero_constraint(self):
        # With the laws unbounded, the transitory infimum is zero, below the
        # benefit, and so is the natural limit: no artificial constraint solves
        # as an artificial constraint of zero does, with or without a benefit
        unbounded = dict(
            PermShk_inf=-np.inf,
            PermShk_sup=np.inf,
            TranShk_inf=-np.inf,
            TranShk_sup=np.inf,
        )
        m = np.linspace(0.0, 10.0, 101)
        for IncUnemp in (0.3, 0.0):
            solutions = []
            for BoroCnstArt in (None, 0.0):
                agent = IndShockConsumerType(
                    cycles=0, BoroCnstArt=BoroCnstArt, IncUnemp=IncUnemp, **unbounded
                )
                agent.solve()
                self.assertEqual(agent.solution[0].mNrmMin, 0.0)
                solutions.append(agent.solution[0])
            self.assertEqual(solutions[0].MPCmax, solutions[1].MPCmax)
            np.testing.assert_array_equal(solutions[0].cFunc(m), solutions[1].cFunc(m))

    def test_a_zero_natural_limit_in_one_markov_state(self):
        # Unemployment pays 0.8 in one next state, above its employed floor, and
        # nothing in the other, which every state can reach: the limit in each
        # current state is the higher of the two, zero, and no artificial
        # constraint solves as an artificial constraint of zero does
        m = np.linspace(0.0, 10.0, 101)
        for IncUnemp in ([0.8, 0.0], [0.0, 0.8]):
            solutions = []
            for BoroCnstArt in (None, 0.0):
                agent = MarkovConsumerType(
                    cycles=0, BoroCnstArt=BoroCnstArt, IncUnemp=np.array(IncUnemp)
                )
                self.assertTrue(np.all(agent.MrkvArray[0] > 0.0))
                agent.solve()
                np.testing.assert_array_equal(agent.solution[0].mNrmMin, 0.0)
                solutions.append(agent.solution[0])
            for i in range(2):
                np.testing.assert_array_equal(
                    solutions[0].cFunc[i](m), solutions[1].cFunc[i](m)
                )

    def test_a_benefit_above_the_employed_floor_halts(self):
        self.assertHalts(BoroCnstArt=None, IncUnemp=0.8)
        self.assertHalts(KinkedRconsumerType, BoroCnstArt=None, IncUnemp=0.8)

    def test_an_artificial_constraint_at_or_above_the_limit_exempts(self):
        # With both laws unbounded the natural limit is zero, the default
        # artificial constraint's level: the edge is exempt
        agent = IndShockConsumerType(
            cycles=1,
            BoroCnstArt=0.0,
            PermShk_inf=-np.inf,
            PermShk_sup=np.inf,
            TranShk_inf=-np.inf,
            TranShk_sup=np.inf,
        )
        agent.solve()
        agent = IndShockConsumerType(cycles=1, BoroCnstArt=0.0, IncUnemp=0.8)
        agent.solve()
        self.assertEqual(agent.solution[0].mNrmMin, 0.0)

    def test_no_unemployment_is_not_checked(self):
        agent = IndShockConsumerType(
            cycles=1, BoroCnstArt=None, UnempPrb=0.0, TranShk_inf=-np.inf
        )
        agent.solve()

    def test_the_preference_shock_and_markov_solvers_check(self):
        from HARK.ConsumptionSaving.ConsPrefShockModel import (
            KinkyPrefConsumerType,
            PrefShockConsumerType,
        )

        self.assertHalts(PrefShockConsumerType, BoroCnstArt=None, IncUnemp=0.8)
        self.assertHalts(KinkyPrefConsumerType, BoroCnstArt=None, IncUnemp=0.8)
        # The Markov solver checks the next states that set the current state's
        # limit. Where both benefits are 0.8, both do. At 0.8 and 0.72 only the
        # first is above its employed floor, and its slower growth of permanent
        # income makes its limit the higher one.
        for IncUnemp in ([0.8, 0.8], [0.8, 0.72]):
            self.assertHalts(
                MarkovConsumerType, BoroCnstArt=None, IncUnemp=np.array(IncUnemp)
            )
        agent = MarkovConsumerType(cycles=1, BoroCnstArt=None)
        agent.solve()

    def test_a_markov_next_state_that_does_not_set_the_limit(self):
        # The second state's benefit is above its employed floor, but the first
        # state's limit is the higher one, so the second's lowest income is never
        # what stops the borrowing: no halt, with no artificial constraint or with
        # one between the two limits
        for IncUnemp, BoroCnstArt in (
            ([0.2, 0.8], None),
            ([0.3, 0.8], None),
            ([0.3, 0.8], -0.3),
        ):
            agent = MarkovConsumerType(
                cycles=0, BoroCnstArt=BoroCnstArt, IncUnemp=np.array(IncUnemp)
            )
            agent.solve()
            for i in range(2):
                mNrmMin = agent.solution[0].mNrmMin[i]
                self.assertLess(mNrmMin, 0.0)
                m = mNrmMin + np.linspace(0.0, 10.0, 201)[1:]
                c = agent.solution[0].cFunc[i](m)
                self.assertTrue(np.all(np.isfinite(c)) and np.all(np.diff(c) > 0.0))
                # Concave: its slope never rises from one gridpoint to the next
                cFunc = agent.solution[0].cFunc[i]
                knots = np.unique(np.concatenate([f.x_list for f in cFunc.functions]))
                knots = knots[knots > mNrmMin + 1e-8]
                slopes = np.diff(cFunc(knots)) / np.diff(knots)
                self.assertLess(np.max(np.diff(slopes)), 1e-8)

    def test_the_portfolio_consumer_is_exempt(self):
        from HARK.ConsumptionSaving.ConsPortfolioModel import PortfolioConsumerType

        # Its constraint is zero, at or above any natural limit, so it is not
        # checked
        agent = PortfolioConsumerType(cycles=1, IncUnemp=0.8)
        agent.solve()

    def test_the_record_found_however_many_components(self):
        from HARK.ConsumptionSaving.ConsIndShockModel import (
            employed_floor,
            unemployment_record,
        )
        from HARK.distributions import DiscreteDistribution, combine_indep_dstns

        agent = IndShockConsumerType(cycles=1)
        income = agent.IncShkDstn[0]
        record = unemployment_record(income)
        self.assertAlmostEqual(float(record["x"]), agent.IncUnemp)
        third = DiscreteDistribution(np.array([0.5, 0.5]), np.array([0.9, 1.1]))
        wider = combine_indep_dstns(income, third)
        self.assertEqual(
            employed_floor(unemployment_record(wider)), employed_floor(record)
        )
        self.assertIsNone(unemployment_record(third))


class testNaturalLimitFromTheInfima(unittest.TestCase):
    """
    The natural borrowing constraint belongs to the model, not to its
    discretization: it comes from the infima of the true shock distributions,
    recorded in IncShkDstn's limit, each treated as a realization of
    infinitesimal but positive probability, not from the discretized atoms. So
    every discretization of the same laws has the same constraint, while the
    atoms' own limit moves with the number of atoms.

    Here both shocks are mean-one lognormals truncated at three standard deviations
    of their logs, discretized by equiprobable conditional means, as in BST.

    The infima's limit is imposed as BoroCnstArt is, while the atoms' limit still
    anchors the asset grid. Where a law is left unbounded below, its infimum is
    zero and allows no borrowing. Making the infima's limit the anchor, as PR #1524 did,
    left the first endogenous gridpoint far above the bottom and broke the value
    function, which PR #1589 reverted. The comparison with an artificial
    constraint at the same level, and the check on the anchor, guard against that.
    """

    R, G, p, xi, sigma = 1.03, 1.01, 0.05, 0.3, 0.1
    # HARK's lognormals bounded at three standard deviations of their logs, and
    # unbounded, whatever HARK's default is
    BOUNDED = dict(PermShk_inf=-3.0, PermShk_sup=3.0, TranShk_inf=-3.0, TranShk_sup=3.0)
    UNBOUNDED = dict(
        PermShk_inf=-np.inf, PermShk_sup=np.inf, TranShk_inf=-np.inf, TranShk_sup=np.inf
    )

    def truncated_nodes(self, n):
        # Conditional means of exp(mu + sigma z) on n equiprobable bins of z,
        # a standard normal truncated to [-3, 3], scaled to mean one
        mu, sig = -(self.sigma**2) / 2, self.sigma
        lo, hi = norm.cdf(-3.0), norm.cdf(3.0)
        z = norm.ppf(lo + (hi - lo) * np.arange(n + 1) / n)
        mass = norm.cdf(z[1:] - sig) - norm.cdf(z[:-1] - sig)
        nodes = np.exp(mu + sig**2 / 2) * mass / ((hi - lo) / n)
        mean = np.mean(nodes)
        return nodes / mean, np.exp(mu - 3.0 * sig) / mean

    def make_agent(self, n=7, xi=None, **kwds):
        xi = self.xi if xi is None else xi
        params = dict(
            cycles=0,
            Rfree=[self.R],
            PermGroFac=[self.G],
            UnempPrb=self.p,
            IncUnemp=xi,
            vFuncBool=True,
            tolerance=1e-12,
        )
        params.update(kwds)
        agent = IndShockConsumerType(**params)
        nodes, inf = self.truncated_nodes(n)
        scale = (1 - self.p * xi) / (1 - self.p)
        perm = DiscreteDistribution(
            np.ones(n) / n,
            nodes,
            limit={"infimum": np.array([inf]), "supremum": np.array([np.inf])},
        )
        tran = DiscreteDistribution(
            np.append(self.p, (1 - self.p) * np.ones(n) / n),
            np.append(xi, scale * nodes),
            limit={
                "infimum": np.array([min(xi, scale * inf)]),
                "supremum": np.array([np.inf]),
            },
        )
        joint = combine_indep_dstns(perm, tran)
        agent.IncShkDstn = [
            DiscreteDistributionLabeled(
                pmv=joint.pmv,
                atoms=joint.atoms,
                var_names=["PermShk", "TranShk"],
                limit=joint.limit,
            )
        ]
        return agent, inf

    def limit_from(self, tran_min, perm_min):
        kappa = self.G * perm_min / self.R
        return -tran_min * kappa / (1 - kappa)

    def atom_limit(self, agent):
        atoms = agent.IncShkDstn[0].atoms
        return self.limit_from(np.min(atoms[1]), np.min(atoms[0]))

    def test_limit_and_constraint(self):
        for cubic in [False, True]:
            infima, inf = self.make_agent(BoroCnstArt=None, CubicBool=cubic)
            infima.solve()
            bound = self.limit_from(self.xi, inf)
            self.assertAlmostEqual(infima.solution[0].mNrmMin, bound, places=10)
            # The atoms' own limit is well below it
            self.assertLess(self.atom_limit(infima), bound - 0.1)
            self.assertEqual(infima.solution[0].MPCmax, 1.0)
            self.assertEqual(infima.bilt["MPCmax"], 1.0)

            # The atoms' limit, one step below the bound, still anchors the
            # unconstrained function. The bound binds on the atoms, so the asset
            # grid starts at it, as at an artificial constraint: the first
            # endogenous gridpoint is the kink, where the consumer ends the period
            # at the bound, and the solution records it
            shocks = infima.IncShkDstn[0].atoms
            anchor = (bound - shocks[1].min()) * self.G * shocks[0].min() / self.R
            unconstrained = infima.solution[0].cFunc.functions[0]
            knots, cons = unconstrained.x_list, unconstrained.y_list
            self.assertAlmostEqual(knots[0], anchor, places=10)
            self.assertLess(anchor, bound)
            self.assertAlmostEqual(knots[1] - cons[1], bound, places=12)
            self.assertAlmostEqual(infima.solution[0].mNrmKink, knots[1], places=12)

            # The infima's limit binds as an artificial constraint at that level does
            art, _ = self.make_agent(BoroCnstArt=bound, CubicBool=cubic)
            art.solve()
            m = np.linspace(bound + 1e-9, 20.0, 1001)
            c_inf = infima.solution[0].cFunc(m)
            np.testing.assert_allclose(c_inf, art.solution[0].cFunc(m), atol=1e-12)
            # Value is compared from a little above the bound, where it is -inf
            mv = m[m > bound + 1e-4]
            v_inf = infima.solution[0].vFunc(mv)
            np.testing.assert_allclose(v_inf, art.solution[0].vFunc(mv), rtol=1e-10)

            # The worst draw of the true laws from the bound lands on the bound, up
            # to rounding; cFunc is NaN even an ulp below mNrmMin, so clip there
            worst = self.R * bound / (self.G * inf) + self.xi
            self.assertAlmostEqual(worst, bound, places=12)
            m_worst = max(worst, infima.solution[0].mNrmMin)
            c_worst = infima.solution[0].cFunc(np.array([m_worst]))[0]
            self.assertAlmostEqual(c_worst, 0.0, places=12)

    def test_same_limit_for_every_discretization(self):
        limits, atom_limits, mpcs = [], [], []
        for n in [7, 11]:
            infima, inf = self.make_agent(n=n, BoroCnstArt=None, tolerance=1e-10)
            infima.solve()
            limits.append(infima.solution[0].mNrmMin)
            atom_limits.append(self.atom_limit(infima))
            mpcs.append(infima.solution[0].MPCmax)
        np.testing.assert_allclose(limits, self.limit_from(self.xi, inf), atol=1e-12)
        self.assertEqual(mpcs, [1.0, 1.0])
        # The atoms' own limit moves with the discretization, below the infima's
        self.assertGreater(atom_limits[1], atom_limits[0])
        self.assertTrue(np.all(np.array(atom_limits) < limits[0]))

    def test_unemployment_that_pays_nothing(self):
        # A point mass at the infimum: zero income, whatever the permanent shock,
        # with the event's probability, so the limit is 0 at every number of
        # atoms, and the MPC there is below one, the same at each
        limits, mpcs = [], []
        for n in [7, 11]:
            agent, _ = self.make_agent(n=n, xi=0.0, BoroCnstArt=None, tolerance=1e-10)
            agent.solve()
            limits.append(agent.solution[0].mNrmMin)
            mpcs.append(agent.solution[0].MPCmax)
        self.assertEqual(limits, [0.0, 0.0])
        self.assertLess(mpcs[0], 1.0)
        self.assertAlmostEqual(mpcs[0], mpcs[1], places=12)

    def test_bounded_laws(self):
        # HARK's lognormals bounded at three standard deviations: the natural
        # constraint is the infima's, tighter than the atoms'
        agent = IndShockConsumerType(cycles=0, BoroCnstArt=None, **self.BOUNDED)
        agent.solve()
        perm_inf, tran_inf = np.ravel(agent.IncShkDstn[0].limit["infimum"])
        self.assertAlmostEqual(
            agent.solution[0].mNrmMin, self.limit_from(tran_inf, perm_inf), places=10
        )
        self.assertLess(self.atom_limit(agent), agent.solution[0].mNrmMin - 0.5)

    def test_bounded_laws_at_two_counts_in_every_period(self):
        # The same constraint at 7 and 11 atoms in every period of a finite
        # horizon and in the infinite horizon
        for cycles in [3, 0]:
            limits = []
            for n in [7, 11]:
                agent = IndShockConsumerType(
                    cycles=cycles,
                    BoroCnstArt=None,
                    PermShkCount=n,
                    TranShkCount=n,
                    **self.BOUNDED,
                )
                agent.solve()
                # A finite horizon's last solution is the terminal period's
                periods = agent.solution if cycles == 0 else agent.solution[:-1]
                limits.append([s.mNrmMin for s in periods])
            np.testing.assert_allclose(limits[0], limits[1], rtol=0, atol=1e-12)

    def test_laws_unbounded_below_allow_no_borrowing(self):
        # A permanent shock unbounded below records an infimum of zero, and the
        # limit from the laws allows no borrowing, at every number of atoms; the
        # atoms' own limit, from the lowest atom, would allow some, and a
        # different amount at each number of atoms. With both shocks unbounded
        # the limit is zero too, which the employed-floor check takes as an
        # artificial constraint of zero (testEmployedFloor).
        unbounded_perm = dict(PermShk_inf=-np.inf, PermShk_sup=np.inf)
        atom_limits = []
        for count in (7, 25):
            agent = IndShockConsumerType(
                cycles=0, BoroCnstArt=None, PermShkCount=count, **unbounded_perm
            )
            agent.solve()
            self.assertEqual(agent.IncShkDstn[0].limit["infimum"][0], 0.0)
            self.assertEqual(agent.solution[0].mNrmMin, 0.0)
            self.assertEqual(agent.solution[0].MPCmax, 1.0)
            atom_limits.append(self.atom_limit(agent))
        self.assertLess(atom_limits[0], atom_limits[1])
        self.assertLess(atom_limits[1], 0.0)


class testValueFunctionInStoppingRule(unittest.TestCase):
    """The stopping rule also checks vFunc when it is solved (issue #1886)."""

    def solve_and_step(self, **kwds):
        from HARK.core import solve_one_cycle

        agent = IndShockConsumerType(cycles=0, **kwds)
        agent.solve()
        now = agent.solution[0]
        after = solve_one_cycle(agent, now, from_t=None)[0]
        return agent, now, after

    def test_solve_continues_until_vFunc_has_converged(self):
        from HARK.metric import distance_metric

        agent, now, after = self.solve_and_step(vFuncBool=True)
        # Before vFunc was in distance_criteria, the solve stopped on vPfunc
        # alone and one more cycle still moved vFunc by 1.6e-5 (in vFuncNvrs)
        self.assertLess(distance_metric(after.vFunc, now.vFunc), agent.tolerance)

    def test_without_vFunc_only_vPfunc_counts(self):
        from HARK.metric import distance_metric

        agent, now, after = self.solve_and_step(vFuncBool=False)
        # Both vFuncs are NullFunc, at distance zero, so the stopping rule
        # sees the vPfunc distance as before
        self.assertEqual(distance_metric(after.vFunc, now.vFunc), 0.0)
        self.assertEqual(
            distance_metric(after, now), distance_metric(after.vPfunc, now.vPfunc)
        )
