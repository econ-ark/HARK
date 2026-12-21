import unittest
import warnings
from copy import deepcopy

import numpy as np

from HARK.ConsumptionSaving.ConsIndShockModel import IndShockConsumerType
from HARK.ConsumptionSaving.ConsNewKeynesianModel import NewKeynesianConsumerType
from HARK.utilities import make_grid_exp_mult
from tests import HARK_PRECISION


# %% Test Transition Matrix Methods

# Uses class default values


class test_Transition_Matrix_Methods(unittest.TestCase):
    def test_calc_tran_matrix(self):
        example1 = NewKeynesianConsumerType()
        example1.cycles = 0
        example1.solve()

        example1.define_distribution_grid()
        p = example1.dist_pGrid  # Grid of permanent income levels

        example1.calc_transition_matrix()
        c = example1.cPol_Grid  # Normalized Consumption Policy Grid
        asset = example1.aPol_Grid  # Normalized Asset Policy Grid

        example1.calc_ergodic_dist()
        vecDstn = example1.vec_erg_dstn
        # Distribution of market resources and permanent income as a vector (m*p)x1 vector where

        # Compute Aggregate Consumption and Aggregate Assets
        gridc = np.zeros((len(c), len(p)))
        grida = np.zeros((len(asset), len(p)))

        for j in range(len(p)):
            gridc[:, j] = p[j] * c  # unnormalized Consumption policy grid
            grida[:, j] = p[j] * asset  # unnormalized Asset policy grid

        AggC = np.dot(gridc.flatten(), vecDstn)  # Aggregate Consumption
        AggA = np.dot(grida.flatten(), vecDstn)  # Aggregate Assets

        # values with newborns injected at their first income draw (2026-09) and
        # the asset grid starting at a binding artificial constraint (2026-11);
        # with newborns injected alone they were 0.83203 and 1.00782, and with
        # the earlier m = 1, p = 1 placement 0.82983 and 1.00780
        self.assertAlmostEqual(AggA[0], 0.83120, places=4)
        self.assertAlmostEqual(AggC[0], 1.00781, places=4)


# %% Test Heterogenous Agent Jacobian Methods


class test_Jacobian_methods(unittest.TestCase):
    def test_calc_jacobian(self):
        Agent = NewKeynesianConsumerType()
        Agent.compute_pe_steady_state()
        CJAC_Perm, AJAC_Perm = Agent.calc_jacobian("PermShkStd", 50)

        # values with newborns injected at their first income draw (2026-09) and
        # the asset grid starting at a binding artificial constraint (2026-11);
        # with newborns injected alone they were -0.10510, 0.10324, 0.09072, and
        # with the earlier m = 1 placement -0.10503, 0.10316, 0.09059
        self.assertAlmostEqual(CJAC_Perm.T[30][29], -0.10516, places=HARK_PRECISION)
        self.assertAlmostEqual(CJAC_Perm.T[30][30], 0.10336, places=HARK_PRECISION)
        self.assertAlmostEqual(CJAC_Perm.T[30][31], 0.09083, places=HARK_PRECISION)


class test_assign_dist_mGrid(unittest.TestCase):
    """Branches of _assign_dist_mGrid that the transition-matrix tests miss.

    Every existing caller invokes define_distribution_grid() with no
    arguments, so dist_mGrid is None and m_density is 0 -- the prespecified
    grid branch and the densification loop never run.
    """

    def setUp(self):
        self.agent = NewKeynesianConsumerType()
        self.agent.cycles = 0

    def test_prespecified_grid_is_used_directly(self):
        my_grid = np.array([0.1, 0.5, 1.0, 2.0])
        self.agent.define_distribution_grid(dist_mGrid=my_grid)
        np.testing.assert_array_equal(self.agent.dist_mGrid, my_grid)

    def test_m_density_inserts_midpoints(self):
        self.agent.define_distribution_grid(m_density=0)
        base = self.agent.dist_mGrid.copy()

        self.agent.define_distribution_grid(m_density=1)
        dense = self.agent.dist_mGrid

        # One densification pass adds a midpoint per existing gridpoint.
        self.assertEqual(len(dense), 2 * len(base))
        self.assertTrue(np.all(np.diff(dense) >= 0.0), "grid must stay sorted")
        # Every original point survives densification.
        self.assertTrue(np.all(np.isin(base, dense)))


class test_NeutralMeasureWithGrowth(unittest.TestCase):
    """
    The neutral measure under mortality with permanent income growth: growth enters
    the normalized transition, survivors carry mass LivPrb*PermGroFac/PermGroFacAgg,
    newborns the complement. Checked against the model-file Simulator on the same
    primitives.
    """

    @classmethod
    def setUpClass(cls):
        A = IndShockConsumerType(
            cycles=0, tolerance=1e-12
        )  # LivPrb 0.98, PermGroFac 1.01
        A.solve()
        params = dict(
            cycles=0,
            CRRA=A.CRRA,
            DiscFac=A.DiscFac,
            Rfree=[float(A.Rfree[0])],
            LivPrb=[float(A.LivPrb[0])],
            PermGroFac=[float(A.PermGroFac[0])],
            PermShkStd=list(A.PermShkStd),
            TranShkStd=list(A.TranShkStd),
            UnempPrb=A.UnempPrb,
            IncUnemp=A.IncUnemp,
            PermShkCount=A.PermShkCount,
            TranShkCount=A.TranShkCount,
            tolerance=1e-12,
            aXtraMax=A.aXtraMax,
            aXtraCount=A.aXtraCount,
        )
        N = NewKeynesianConsumerType(**params)
        N.solve()
        N.neutral_measure = True
        N.construct("IncShkDstn", "TranShkDstn", "PermShkDstn")
        cls.solved_agents = (A, N)

    def _agents(self):
        return deepcopy(self.solved_agents)

    def test_matches_simulator_with_growth(self):
        A, N = self._agents()
        N.define_distribution_grid(dist_mGrid=make_grid_exp_mult(1e-4, 100.0, 1000, 3))
        N.calc_transition_matrix()
        N.calc_ergodic_dist()
        D = np.asarray(N.vec_erg_dstn).ravel()
        c_nk = float(np.dot(D, np.asarray(N.cPol_Grid).ravel()))
        a_nk = float(np.dot(D, np.asarray(N.aPol_Grid).ravel()))
        A.initialize_sym()
        X = A._simulator
        X.make_transition_matrices(
            {
                "kNrm": {"min": 0.0, "max": 100.0, "N": 1001, "nest": 3},
                "cNrm": {"min": 0.0, "max": 6.0, "N": 601},
            },
            norm="G",
        )
        X.find_steady_state()
        c_sim = X.get_long_run_average("cNrm")
        a_sim = X.get_long_run_average("aNrm")
        # both place newborns at their first income draw; the residual is the grids
        self.assertLess(abs(c_nk / c_sim - 1.0), 5e-4)
        self.assertLess(abs(a_nk / a_sim - 1.0), 1e-3)

    def test_trend_option_and_error_path(self):
        A, N = self._agents()
        G = float(N.PermGroFac[0])
        N.define_distribution_grid()
        N.calc_transition_matrix()
        T_fix = np.array(N.tran_matrix)
        N.PermGroFacAgg = G  # all growth is a trend that newborns inherit
        N.calc_transition_matrix()
        T_trend = np.array(N.tran_matrix)
        self.assertFalse(np.allclose(T_fix, T_trend))
        self.assertTrue(np.all(np.isclose(np.sum(T_fix, axis=0), 1.0)))
        N.PermGroFacAgg = 1.0
        N.LivPrb = [0.995]
        with self.assertRaises(ValueError):
            N.calc_transition_matrix()


class test_continuous_expectation(unittest.TestCase):
    """NewKeynesianConsumerType takes the expectation over its shocks' atoms only."""

    def test_continuous_is_refused(self):
        # Its income shocks record no continuous laws: the option raises when
        # the agent is made, and, set later as an attribute, when it is solved
        with self.assertRaisesRegex(NotImplementedError, "continuous"):
            NewKeynesianConsumerType(IncShkExpectation="continuous")
        agent = NewKeynesianConsumerType()
        agent.IncShkExpectation = "continuous"
        with self.assertRaisesRegex(NotImplementedError, "continuous"):
            agent.solve()


class test_income_shock_bounds(unittest.TestCase):
    """NewKeynesianConsumerType's income shocks take IndShock's bounds."""

    def test_the_bounds_are_indshocks(self):
        # The permanent law's infimum is IndShock's at the same dispersion and
        # bounds: by default, with the shocks truncated at three standard
        # deviations, and with four infinite bounds, which are no bounds
        truncated = dict(PermShk_inf=-3.0, PermShk_sup=3.0)
        truncated.update(TranShk_inf=-3.0, TranShk_sup=3.0)
        unbounded = dict(PermShk_inf=-np.inf, PermShk_sup=np.inf)
        unbounded.update(TranShk_inf=-np.inf, TranShk_sup=np.inf)
        for kwds in ({}, truncated, unbounded):
            agent = IndShockConsumerType(PermShkStd=[0.06], TranShkStd=[0.2], **kwds)
            nk = NewKeynesianConsumerType(PermShkStd=[0.06], TranShkStd=[0.2], **kwds)
            self.assertAlmostEqual(
                agent.IncShkDstn[0].limit["infimum"][0],
                nk.IncShkDstn[0].limit["infimum"][0],
                places=12,
            )
        bounded = NewKeynesianConsumerType(**truncated).IncShkDstn[0]
        self.assertGreater(bounded.limit["infimum"][0], 0.0)
        self.assertGreater(bounded.limit["infimum"][1], 0.0)
        free = NewKeynesianConsumerType(**unbounded).IncShkDstn[0]
        self.assertEqual(free.limit["infimum"][0], 0.0)


class test_NeutralMeasureWithoutDeath(unittest.TestCase):
    """
    The neutral measure where no one dies: no one is born, so permanent income
    growth is a trend the whole population shares and survivors carry all of the
    mass, whatever PermGroFacAgg, as in the model-file simulator's transition
    matrices; the distribution needs no grid of permanent income.
    """

    @classmethod
    def setUpClass(cls):
        N = NewKeynesianConsumerType(cycles=0, LivPrb=[1.0], PermGroFac=[1.03])
        N.solve()
        N.neutral_measure = True
        N.construct("IncShkDstn", "TranShkDstn", "PermShkDstn")
        cls.solved_agent = N

    def _agent(self):
        return deepcopy(self.solved_agent)

    def test_no_newborns_whatever_the_trend(self):
        N = self._agent()
        N.define_distribution_grid()  # builds no grid of permanent income
        self.assertEqual(len(N.dist_pGrid), 1)
        matrices = []
        for agg in (1.0, 1.03, 0.98):
            N.PermGroFacAgg = agg
            N.calc_transition_matrix()
            matrices.append(np.array(N.tran_matrix))
        # each column is a distribution: survivors carry all of the mass
        self.assertTrue(np.allclose(np.sum(matrices[0], axis=0), 1.0))
        for T in matrices[1:]:
            np.testing.assert_array_equal(T, matrices[0])

    def test_growth_outpacing_mortality_names_the_trend(self):
        N = self._agent()
        N.define_distribution_grid()
        N.LivPrb = [0.99]
        N.PermGroFacAgg = 1.0
        with self.assertRaisesRegex(ValueError, "set PermGroFacAgg"):
            N.calc_transition_matrix()
        N.PermGroFacAgg = 1.03  # the growth as a trend that newborns inherit
        N.calc_transition_matrix()
        self.assertTrue(np.allclose(np.sum(N.tran_matrix, axis=0), 1.0))

    def test_grid_of_permanent_income_without_deaths(self):
        N = self._agent()
        N.neutral_measure = False
        with self.assertRaisesRegex(ValueError, "dist_pGrid"):
            N.define_distribution_grid()
        N.define_distribution_grid(dist_pGrid=np.array([0.5, 1.0, 2.0]))
        self.assertEqual(len(N.dist_pGrid), 3)

    def test_one_test_of_no_deaths(self):
        # Survival within 1e-12 of one counts as no deaths everywhere: the
        # default grid of permanent income refuses it, as at one, where it
        # divided by 1 - LivPrb, and under the neutral measure the survivors
        # carry all of the mass
        LivPrb = 1.0 - 1e-14
        N = NewKeynesianConsumerType(cycles=0, LivPrb=[LivPrb])
        N.neutral_measure = False
        with self.assertRaisesRegex(ValueError, "dist_pGrid"):
            N.define_distribution_grid()
        N.neutral_measure = True
        growth = N._neutral_measure_surv_growth(1.03, LivPrb)
        self.assertAlmostEqual(LivPrb * growth, 1.0, places=15)

    def test_mass_at_the_top_of_the_grid(self):
        # Without deaths nothing trims the top of the distribution. At G = 1.03
        # the top gridpoint of market resources holds no mass, and nothing warns
        N = self._agent()
        N.define_distribution_grid()
        N.calc_transition_matrix()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            N.calc_ergodic_dist()
        self.assertFalse([w for w in caught if "top gridpoint" in str(w.message)])
        # At G = 1 it holds some, and a warning says so
        M = NewKeynesianConsumerType(cycles=0, LivPrb=[1.0], PermGroFac=[1.0])
        M.solve()
        M.neutral_measure = True
        M.construct("IncShkDstn", "TranShkDstn", "PermShkDstn")
        M.define_distribution_grid()
        M.calc_transition_matrix()
        with self.assertWarnsRegex(UserWarning, "top gridpoint of market resources"):
            M.calc_ergodic_dist()

    def test_finite_horizon_grid_without_deaths(self):
        N = NewKeynesianConsumerType(cycles=1, LivPrb=[1.0])
        N.neutral_measure = True
        N.define_distribution_grid()
        self.assertEqual([len(g) for g in N.dist_pGrid], [1] * N.T_cycle)
        N.neutral_measure = False
        with self.assertRaisesRegex(ValueError, "in period 0"):
            N.define_distribution_grid()
