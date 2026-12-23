import unittest

import numpy as np

import HARK.ConsumptionSaving.ConsPortfolioModel as cpm
from HARK.distributions import DiscreteDistributionLabeled
from tests import HARK_PRECISION


class PortfolioConsumerTypeTestCase(unittest.TestCase):
    def setUp(self):
        # Create portfolio choice consumer type
        self.pcct = cpm.PortfolioConsumerType(cycles=0)

        # Solve the model under the given parameters

        self.pcct.solve()


class TestPortfolioConsumerType(PortfolioConsumerTypeTestCase):
    def test_RiskyShareFunc(self):
        self.assertAlmostEqual(
            self.pcct.solution[0].ShareFuncAdj(8).tolist(),
            0.95074,
            places=HARK_PRECISION,
        )

        self.assertAlmostEqual(
            self.pcct.solution[0].ShareFuncAdj(16).tolist(),
            0.68159,
            places=HARK_PRECISION,
        )

    def test_solution(self):
        self.assertAlmostEqual(
            self.pcct.solution[0].cFuncAdj(10).tolist(), 1.69966, places=HARK_PRECISION
        )

        self.assertAlmostEqual(
            self.pcct.solution[0].ShareFuncAdj(10).tolist(),
            0.84985,
            places=HARK_PRECISION,
        )

    def test_null_solution(self):
        cpm.PortfolioSolution()

    def test_sim_one_period(self):
        self.pcct.T_sim = 30
        self.pcct.AgentCount = 10
        self.pcct.track_vars += ["aNrm", "mNrm", "bNrm", "TranShk", "cNrm"]
        self.pcct.initialize_sim()

        self.assertFalse(np.any(self.pcct.shocks["Adjust"]))

        self.pcct.sim_one_period()

        self.assertAlmostEqual(
            self.pcct.state_now["mNrm"][0],
            self.pcct.state_now["bNrm"][0] + self.pcct.shocks["TranShk"][0],
        )

        self.assertAlmostEqual(
            self.pcct.controls["cNrm"][0],
            self.pcct.solution[0].cFuncAdj(self.pcct.state_now["mNrm"][0]),
        )

        self.assertAlmostEqual(
            self.pcct.controls["Share"][0],
            self.pcct.solution[0].ShareFuncAdj(self.pcct.state_now["mNrm"][0]),
        )

        self.assertAlmostEqual(
            self.pcct.state_now["aNrm"][0],
            self.pcct.state_now["mNrm"][0] - self.pcct.controls["cNrm"][0],
        )


class SimulatePortfolioConsumerTypeTestCase(PortfolioConsumerTypeTestCase):
    def test_simulation(self):
        self.pcct.T_sim = 30
        self.pcct.AgentCount = 10
        self.pcct.track_vars += [
            "mNrm",
            "cNrm",
            "Share",
            "aNrm",
            "Risky",
            "Rport",
            "Adjust",
            "PermShk",
            "bNrm",
            "TranShk",
        ]
        self.pcct.initialize_sim()

        self.pcct.simulate()

        self.assertAlmostEqual(
            self.pcct.history["mNrm"][0][0],
            self.pcct.history["bNrm"][0][0] + self.pcct.history["TranShk"][0][0],
        )

        self.assertAlmostEqual(
            self.pcct.history["cNrm"][0][0],
            self.pcct.solution[0].cFuncAdj(self.pcct.history["mNrm"][0][0]),
        )

        self.assertAlmostEqual(
            self.pcct.history["Share"][0][0],
            self.pcct.solution[0].ShareFuncAdj(self.pcct.history["mNrm"][0][0]),
        )

        self.assertAlmostEqual(
            self.pcct.history["aNrm"][0][0],
            self.pcct.history["mNrm"][0][0] - self.pcct.history["cNrm"][0][0],
        )

        self.assertAlmostEqual(self.pcct.history["Adjust"][0][0], 1.0)

        # the next period

        self.assertAlmostEqual(
            self.pcct.history["mNrm"][1][0],
            self.pcct.history["bNrm"][1][0] + self.pcct.history["TranShk"][1][0],
        )

        self.assertAlmostEqual(
            self.pcct.history["cNrm"][1][0],
            self.pcct.solution[0].cFuncAdj(self.pcct.history["mNrm"][1][0]),
        )

        self.assertAlmostEqual(
            self.pcct.history["Share"][1][0],
            self.pcct.solution[0].ShareFuncAdj(self.pcct.history["mNrm"][1][0]),
        )

        self.assertAlmostEqual(
            self.pcct.history["aNrm"][1][0],
            self.pcct.history["mNrm"][1][0] - self.pcct.history["cNrm"][1][0],
        )

        self.assertAlmostEqual(
            self.pcct.history["aNrm"][15][0],
            self.pcct.history["mNrm"][15][0] - self.pcct.history["cNrm"][15][0],
        )


class testPortfolioConsumerTypeSticky(unittest.TestCase):
    # Both tests only read the deterministic solution, so solve once.
    @classmethod
    def setUpClass(cls):
        # Make another example type, but this one can only update their risky portfolio
        # share in any particular period with 15% probability.
        cls.sticky = cpm.PortfolioConsumerType(AdjustPrb=0.15, cycles=0)

        # Solve the model under the given parameters
        cls.sticky.solve()

    def test_cFunc(self):
        self.assertAlmostEqual(
            self.sticky.solution[0].cFuncAdj(10).tolist(),
            1.69911,
            places=HARK_PRECISION,
        )

    def test_ShareFunc(self):
        self.assertAlmostEqual(
            self.sticky.solution[0].ShareFuncAdj(10).tolist(),
            0.86173,
            places=HARK_PRECISION,
        )


class testPortfolioConsumerTypeDiscrete(unittest.TestCase):
    def test_discrete(self):
        # Make example type of agent who can only choose risky share along discrete grid
        init_discrete_share = cpm.init_portfolio.copy()
        # PortfolioConsumerType requires vFuncBool to be True when DiscreteShareBool is True
        init_discrete_share["DiscreteShareBool"] = True
        init_discrete_share["vFuncBool"] = True

        # Create portfolio choice consumer type
        self.discrete = cpm.PortfolioConsumerType(**init_discrete_share)

        # Solve model under given parameters
        self.discrete.solve()


class testPortfolioConsumerTypeJointDist(unittest.TestCase):
    def test_joint_dist(self):
        # Create portfolio choice consumer type
        self.joint_dist = cpm.PortfolioConsumerType()
        self.joint_dist.IndepDstnBool = False

        # Solve model under given parameters
        self.joint_dist.solve()


class testPortfolioConsumerTypeDiscreteAndJoint(unittest.TestCase):
    def test_discrete_and_joint(self):
        # Make example type of agent who can only choose risky share along
        # discrete grid and income dist is correlated with risky dist
        init_discrete_and_joint_share = cpm.init_portfolio.copy()
        # PortfolioConsumerType requires vFuncBool to be True when DiscreteShareBool is True
        init_discrete_and_joint_share["DiscreteShareBool"] = True
        init_discrete_and_joint_share["vFuncBool"] = True

        # Create portfolio choice consumer type
        self.discrete_and_joint = cpm.PortfolioConsumerType(
            **init_discrete_and_joint_share
        )
        self.discrete_and_joint.IndepDstnBool = False

        # Solve model under given parameters
        self.discrete_and_joint.solve()


class testPortfolioConsumerTypeDiscreteJointSticky(unittest.TestCase):
    def test_unusual(self):
        # Make example of an agent who choosese share on grid, can only change
        # portfolio sometimes, and treats income dstn as correlated with returns
        WeirdType = cpm.PortfolioConsumerType(
            DiscreteShareBool=True,
            vFuncBool=True,
            IndepDstnBool=False,
            AdjustPrb=0.3,
        )
        WeirdType.solve()


class testPortfolioConsumerTypeZeroIncShk(unittest.TestCase):
    def setUp(self):
        self.agent = cpm.PortfolioConsumerType(IncUnemp=0.0)
        self.agent.solve()
        self.agent.unpack("cFuncAdj")
        self.agent.unpack("ShareFuncAdj")

    def test_cFunc(self):
        self.assertAlmostEqual(
            self.agent.cFuncAdj[0](2.0), 1.29675, places=HARK_PRECISION
        )

    def test_ShareFunc(self):
        self.assertAlmostEqual(
            self.agent.ShareFuncAdj[0](2.0), 0.34962, places=HARK_PRECISION
        )


class testInvalidPortfolioConsumerType(unittest.TestCase):
    def setUp(self):
        self.agent = cpm.PortfolioConsumerType()

    def test_invalid(self):
        self.agent.BoroCnstArt = -1.0
        self.assertRaises(ValueError, self.agent.solve)

        self.agent.BoroConstArt = 0.0
        self.agent.DiscreteShareBool = True
        self.assertRaises(ValueError, self.agent.solve)


class testRiskyReturnDim(PortfolioConsumerTypeTestCase):
    def test_simulation(self):
        # Setup
        self.pcct.T_sim = 30
        self.pcct.AgentCount = 10
        self.pcct.track_vars += [
            "mNrm",
            "cNrm",
            "Risky",
        ]
        # Common (default) simulation
        self.pcct.initialize_sim()
        self.pcct.simulate()
        # Assety that all columns of Risky are the same
        self.assertTrue(
            np.all(
                self.pcct.history["Risky"]
                == self.pcct.history["Risky"][:, 0][:, np.newaxis]
            )
        )
        # Agent specific simulation
        self.pcct.sim_common_Rrisky = False
        self.pcct.initialize_sim()
        self.pcct.simulate()
        # Assety that all columns of Risky are not the same
        self.assertFalse(
            np.all(
                self.pcct.history["Risky"]
                == self.pcct.history["Risky"][:, 0][:, np.newaxis]
            )
        )


class test_time_varying_Risky_Rfree_and_Adj(unittest.TestCase):
    def setUp(self):
        # Create a parameter dictionary for a three period problem
        self.params = cpm.init_portfolio.copy()
        # Update time varying parameters
        self.params.update(
            {
                "cycles": 1,
                "T_cycle": 3,
                "T_age": 3,
                "Rfree": [1.0, 0.99, 0.98],
                "RiskyAvg": [1.01, 1.02, 1.03],
                "RiskyStd": [0.0, 0.0, 0.0],
                "RiskyCount": 1,
                "AdjustPrb": [0.0, 1.0, 0.0],
                "PermGroFac": [1.0, 1.0, 1.0],
                "LivPrb": [0.5, 0.5, 0.5],
                "PermShkStd": [0.0, 0.0, 0.0],
                "TranShkStd": [0.0, 0.0, 0.0],
                "T_sim": 50,
                "sim_common_Rrisky": False,
                "AgentCount": 10,
            }
        )

        # Create and solve agent
        self.agent = cpm.PortfolioConsumerType(**self.params)
        self.agent.solve()

    def test_draws(self):
        # Simulate the agent
        self.agent.track_vars = ["t_age", "t_cycle", "Adjust", "Risky"]
        self.agent.initialize_sim()
        self.agent.simulate()

        # Check that returns and adjustment draws are correct
        Rrisky_draws = self.agent.history["Risky"]
        Adjust_draws = self.agent.history["Adjust"]
        # t_age is increased before being recorded
        t_age = self.agent.history["t_age"] - 1

        # Check that the draws are correct
        self.assertTrue(np.all(Rrisky_draws[t_age == 1] == 1.01))
        self.assertTrue(np.all(Rrisky_draws[t_age == 2] == 1.02))
        # Adjust
        self.assertTrue(np.all(Adjust_draws[t_age == 1] == 0))
        self.assertTrue(np.all(Adjust_draws[t_age == 2] == 1))


class testPortfolioLimitsAndStablePoints(unittest.TestCase):
    """The limits of consumption and the target of an agent who chooses the share."""

    @classmethod
    def setUpClass(cls):
        cls.params = {"cycles": 0, "aXtraCount": 60, "quiet": True}
        cls.agent = cpm.PortfolioConsumerType(**cls.params)
        cls.agent.solve()

    def expected_changes(self, agent, m):
        """E[m'] - m and E[psi' m'] - m, one income and one return at a time."""
        a = m - float(agent.solution[0].cFuncAdj(m))
        share = float(agent.solution[0].ShareFuncAdj(m))
        income, risky = agent.IncShkDstn[0], agent.RiskyDstn
        ratio = level = 0.0
        for p, psi, theta in zip(income.pmv, *income.atoms):
            for q, ret in zip(risky.pmv, risky.atoms[0]):
                Rport = share * ret + (1.0 - share) * agent.Rfree[0]
                m_next = Rport * a / (agent.PermGroFac[0] * psi) + theta
                ratio += p * q * m_next
                level += p * q * m_next * psi
        return ratio - m, level - m

    def test_stable_points(self):
        target, pseudo = self.agent.bilt["mNrmTrg"], self.agent.bilt["mNrmStE"]
        self.assertAlmostEqual(self.expected_changes(self.agent, target)[0], 0.0, 9)
        self.assertAlmostEqual(self.expected_changes(self.agent, pseudo)[1], 0.0, 9)
        self.assertLess(pseudo, target)
        self.assertEqual(self.agent.solution[0].mNrmTrg, target)

    def test_consumption_above_the_grid(self):
        solution = self.agent.solution[0]
        m = 1e6
        limit = solution.MPCmin * (m + solution.hNrm)
        self.assertAlmostEqual(float(solution.cFuncAdj(m)), limit, 6)

    def test_discrete_share_limit(self):
        agent = cpm.PortfolioConsumerType(
            DiscreteShareBool=True, vFuncBool=True, **self.params
        )
        agent.solve()
        solution = agent.solution[0]
        m = 1e6
        limit = solution.MPCmin * (m + solution.hNrm)
        self.assertAlmostEqual(float(solution.cFuncAdj(m)), limit, 6)

    def test_MPCmax_with_zero_income(self):
        agent = cpm.PortfolioConsumerType(IncUnemp=0.0, **self.params)
        agent.solve()
        solution = agent.solution[0]
        self.assertLess(solution.MPCmax, 1.0)
        self.assertAlmostEqual(
            float(solution.cFuncAdj(1e-6)) / 1e-6, solution.MPCmax, 3
        )
        self.assertEqual(self.agent.solution[0].MPCmax, 1.0)

    def test_MPCmax_with_correlated_returns(self):
        # Zero income comes with the lower half of the returns
        small = {
            "aXtraCount": 20,
            "ShareCount": 11,
            "PermShkCount": 3,
            "TranShkCount": 3,
            "RiskyCount": 5,
            "tolerance": 1e-4,
        }
        for params in ({}, {"DiscreteShareBool": True, "vFuncBool": True}):
            agent = cpm.PortfolioConsumerType(
                cycles=0,
                quiet=True,
                IncUnemp=0.0,
                IndepDstnBool=False,
                **params,
                **small,
            )
            shocks = agent.ShockDstn[0]
            pmv, (_, tran, risky) = shocks.pmv.copy(), shocks.atoms
            zero, low = tran == 0.0, risky <= np.median(risky)
            pmv[zero & ~low] = 0.0
            pmv[zero] *= np.sum(shocks.pmv[zero]) / np.sum(pmv[zero])
            joint = DiscreteDistributionLabeled(
                pmv=pmv, atoms=shocks.atoms, var_names=["PermShk", "TranShk", "Risky"]
            )
            agent.ShockDstn = [joint]
            agent.solve()
            solution = agent.solution[0]
            with self.subTest(params):
                self.assertLess(solution.MPCmax, 1.0)
                self.assertAlmostEqual(
                    float(solution.cFuncAdj(1e-6)) / 1e-6, solution.MPCmax, 6
                )

    def test_AdjustPrb_as_a_list(self):
        agent = cpm.PortfolioConsumerType(AdjustPrb=[1.0], **self.params)
        agent.solve()
        self.assertAlmostEqual(agent.bilt["mNrmTrg"], self.agent.bilt["mNrmTrg"], 10)

    def test_sticky_share_has_no_target(self):
        agent = cpm.PortfolioConsumerType(AdjustPrb=0.5, **self.params)
        agent.solution = self.agent.solution
        agent.calc_stable_points()
        self.assertNotIn("mNrmTrg", agent.bilt)
