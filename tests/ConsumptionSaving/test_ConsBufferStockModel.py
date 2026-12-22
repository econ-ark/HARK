from copy import deepcopy
import json
import unittest
import warnings
from dataclasses import replace

import numpy as np

from HARK.ConsumptionSaving.ConsBufferStockModel import (
    _extend_along_a_line,
    BufferStockConsumerType,
    calc_buffer_stock_conditions,
    make_buffer_stock_aXtraGrid,
    paper_url,
    solve_one_period_ConsBufferStock,
    solve_one_period_ConsBufferStock_continuous,
)
from HARK import _log
from HARK.ConsumptionSaving.ConsIndShockModel import (
    IndShockConsumerType,
    calc_perf_foresight_conditions,
)
from HARK.distributions import (
    DiscreteDistribution,
    LogNormal,
    LogNormalTruncatedJumplessMeanOne,
    LogNormalTruncatedMeanOne,
    LogNormalMeanOne,
    PointMassAtInfimum,
    Uniform,
    expected,
)
from HARK.utilities import make_assets_grid


def make_agent(**kwds):
    params = {"verbose": 0}
    params.update(kwds)
    return BufferStockConsumerType(**params)


class testBufferStockConditions(unittest.TestCase):
    """The paper's conditions at its calibration, against closed forms."""

    def setUp(self):
        self.agent = make_agent()
        self.agent.check_conditions()

    def test_closed_forms(self):
        bilt = self.agent.bilt
        self.assertAlmostEqual(bilt["APFac"], 0.999200, places=6)
        self.assertAlmostEqual(bilt["RPFac"], 0.960769, places=6)
        self.assertAlmostEqual(bilt["GPFacRaw"], 0.970097, places=6)
        self.assertAlmostEqual(bilt["FHWFac"], 0.990385, places=6)
        self.assertAlmostEqual(bilt["PFVAFac"], 0.932039, places=6)
        self.assertAlmostEqual(bilt["WRPFac"], 0.067937, places=6)
        self.assertAlmostEqual(bilt["MPCmin"], 0.039231, places=6)
        self.assertAlmostEqual(bilt["MPCmax"], 0.932063, places=6)
        self.assertEqual(bilt["WorstPrb"], 0.005)
        results = bilt["BufferStockConditions"]
        self.assertAlmostEqual(results.hNrm, 103.0, places=9)
        self.assertEqual(results.BoroCnstNat, 0.0)

    def test_links_to_the_paper(self):
        # Each label is an anchor of the paper's web edition, in lower case with a
        # hyphen for the colon
        self.assertEqual(
            paper_url("thm:existencePositiveMinimum"),
            "https://llorracc.github.io/BufferStockTheory/#thm-existencepositiveminimum",
        )
        self.assertIn("paper_url", self.agent.bilt["conditions_report"])
        # but for the two statements the web edition anchors otherwise
        self.assertEqual(
            paper_url("thm:convgtobellman"),
            "https://llorracc.github.io/BufferStockTheory/"
            "#sufficient-conditions-for-non-degenerate-solution",
        )
        self.assertEqual(
            paper_url("ass:shocksPositiveMinimum"),
            "https://llorracc.github.io/BufferStockTheory/#subsec-positiveminimumsetup",
        )

    def test_verdicts_at_the_calibration(self):
        results = self.agent.bilt["BufferStockConditions"]
        self.assertEqual(results.existence, "established")
        self.assertIn("thm:convgtobellman", results.existence_basis)
        self.assertTrue(results.target_guaranteed)
        self.assertTrue(results.pseudo_target_guaranteed)
        self.assertFalse(self.agent.degenerate)
        self.assertTrue(all(self.agent.conditions.values()))

    def test_moments_come_from_the_law(self):
        # With the truncation far out, the moments are the lognormal's
        agent = make_agent(PermShk_inf=-12.0, PermShk_sup=12.0)
        agent.check_conditions()
        self.assertAlmostEqual(agent.bilt["GPFacMod"], 0.979846, places=6)
        self.assertAlmostEqual(agent.bilt["VAFac"], 0.941406, places=6)
        # They do not move with the number of points
        for count in (3, 7, 31):
            other = make_agent(PermShkCount=count, TranShkCount=count)
            other.check_conditions()
            self.assertEqual(other.bilt["GPFacMod"], self.agent.bilt["GPFacMod"])

    def test_function_matches_the_agent(self):
        a = self.agent
        results = calc_buffer_stock_conditions(
            a.Rfree[0],
            a.DiscFac,
            a.CRRA,
            a.PermGroFac[0],
            a.UnempPrb,
            a.IncUnemp,
            a.PermShkLaw,
            a.TranShkLaw,
        )
        # The agent's record adds what IndShockConsumerType's own check found
        recorded = a.bilt["BufferStockConditions"]
        self.assertIsNone(results.indshock)
        self.assertEqual(results, replace(recorded, indshock=None))
        json.dumps(results.to_dict())
        json.dumps(recorded.to_dict())


class testBufferStockRestrictions(unittest.TestCase):
    """The class refuses what is outside the paper's model."""

    def assertRefused(self, fragment, **kwds):
        with self.assertRaises(ValueError) as caught:
            make_agent(**kwds).check_restrictions()
        self.assertIn(fragment, str(caught.exception))

    def test_preferences_and_returns(self):
        self.assertRefused("CRRA must exceed one", CRRA=1.0)
        self.assertRefused("CRRA must exceed one", CRRA=0.5)
        self.assertRefused("DiscFac must be positive", DiscFac=0.0)
        self.assertRefused("Rfree must be positive", Rfree=[0.0])
        self.assertRefused("PermGroFac must be positive", PermGroFac=[0.0])

    def test_scope(self):
        self.assertRefused("no mortality", LivPrb=[0.98])
        self.assertRefused("on_no_solution", on_no_solution="ignore")

    def test_probability_of_the_zero_income_event(self):
        self.assertRefused("strictly between zero and one", UnempPrb=0.0)
        self.assertRefused("strictly between zero and one", UnempPrb=1.0)
        # Zero needs an artificial constraint that binds, and the message says so
        self.assertRefused("artificial borrowing constraint that binds", UnempPrb=0.0)
        make_agent(UnempPrb=0.0, BoroCnstArt=0.0).check_restrictions()

    def test_an_artificial_constraint_that_binds(self):
        # At most zero
        self.assertRefused("must not be above zero", BoroCnstArt=0.5)
        self.assertRefused("must not be above zero", UnempPrb=0.0, BoroCnstArt=0.5)
        # The zero-income event, if it can happen, is still the worst outcome
        self.assertRefused(
            "at least zero and below one", UnempPrb=1.0, IncUnemp=0.3, BoroCnstArt=0.0
        )
        self.assertRefused(
            "below the worst employed income", IncUnemp=0.95, BoroCnstArt=0.0
        )
        make_agent(IncUnemp=0.3, BoroCnstArt=0.0).check_restrictions()

    def test_a_natural_constraint_with_no_finite_value(self):
        # With positive income in the event and G times the permanent shock's
        # infimum at or above R, no borrowing is ruled out by the worst path
        params = {
            "IncUnemp": 0.3,
            "PermShkStd": 0.01,
            "Rfree": [0.98],
            "PermGroFac": [1.02],
            "DiscFac": 1.0,
        }
        self.assertRefused("no finite value", **params)
        # An artificial constraint is then the one in force
        agent = make_agent(BoroCnstArt=0.0, **params)
        agent.check_restrictions()
        agent.solve()
        self.assertEqual(agent.bilt["BufferStockConditions"].BoroCnstNat, -np.inf)
        self.assertEqual(agent.solution[0].mNrmMin, 0.0)

    def assertLawRefused(self, fragment, **laws):
        # The checks read the laws as they stand, so a law assigned by hand is
        # refused as one from HARK's income constructor would be
        agent = make_agent()
        for name, law in laws.items():
            setattr(agent, name, law)
        with self.assertRaises(ValueError) as caught:
            agent.check_restrictions()
        self.assertIn(fragment, str(caught.exception))

    def test_laws_from_the_parameters(self):
        # The laws come from HARK's income constructor, so a law outside the
        # model is reached through its parameters: no bounds at all (an infinite
        # bound is none), so that the infimum is zero
        with self.assertRaises(ValueError) as caught:
            make_agent(TranShk_inf=-np.inf, TranShk_sup=np.inf).check_restrictions()
        self.assertIn("TranShkLaw's infimum must be positive", str(caught.exception))

    def test_laws(self):
        self.assertLawRefused(
            "infimum must be positive", PermShkLaw=LogNormalMeanOne(0.1)
        )
        self.assertLawRefused(
            "infimum must be positive", TranShkLaw=LogNormalMeanOne(0.1)
        )
        self.assertLawRefused("mean must be one", TranShkLaw=LogNormal(0.0, 0.1))

    def test_a_bound_left_none_is_the_default_bound(self):
        # None is the default bound of the truncated law, three standard
        # deviations, the class's own default: the same law, with the same point
        # mass at the permanent shock's infimum where income in the event is positive
        given = make_agent(IncUnemp=0.3, PermShk_inf=-3.0)
        left = make_agent(IncUnemp=0.3, PermShk_inf=None)
        self.assertGreater(given.PermShkLaw.infimum_prb, 0.0)
        self.assertEqual(left.PermShkLaw.infimum_prb, given.PermShkLaw.infimum_prb)
        np.testing.assert_array_equal(
            left.IncShkDstn[0].atoms, given.IncShkDstn[0].atoms
        )
        np.testing.assert_array_equal(left.IncShkDstn[0].pmv, given.IncShkDstn[0].pmv)

    def test_a_law_with_no_upper_bound(self):
        # Admitted, but the paper's results, which assume bounded shocks, are
        # reported as not established
        agent = make_agent(PermShk_sup=np.inf)
        self.assertEqual(agent.PermShkLaw.supremum[0], np.inf)
        agent.check_restrictions()
        agent.check_conditions()
        results = agent.bilt["BufferStockConditions"]
        bounded = make_agent()
        bounded.check_conditions()
        self.assertEqual(bounded.bilt["BufferStockConditions"].existence, "established")
        self.assertEqual(results.existence, "not established")
        self.assertIn("no upper bound", results.existence_basis)
        self.assertIn("ass:shocks", results.existence_basis)
        self.assertFalse(results.target_guaranteed)
        self.assertFalse(results.pseudo_target_guaranteed)
        agent.solve()
        self.assertTrue(np.isfinite(agent.solution[0].cFunc(1.0)))

    def test_income_in_the_zero_income_event(self):
        agent = make_agent()
        inf = agent.TranShkLaw.infimum[0]
        bound = inf / (1.0 - agent.UnempPrb * (1.0 - inf))
        self.assertRefused("must not be negative", IncUnemp=-0.1)
        self.assertRefused("below the worst employed income", IncUnemp=bound)
        self.assertRefused("below the worst employed income", IncUnemp=0.95)
        make_agent(IncUnemp=0.99 * bound).check_restrictions()

    def test_every_violation_is_named(self):
        with self.assertRaises(ValueError) as caught:
            make_agent(CRRA=0.5, UnempPrb=0.0, LivPrb=[0.9]).check_restrictions()
        message = str(caught.exception)
        for fragment in ("CRRA", "UnempPrb", "LivPrb"):
            self.assertIn(fragment, message)

    def test_a_point_law_is_accepted(self):
        agent = make_agent(PermShkStd=0.0)
        agent.check_restrictions()
        agent.check_conditions()
        self.assertEqual(agent.bilt["GPFacMod"], agent.bilt["GPFacRaw"])


class testBufferStockSolution(unittest.TestCase):
    """The solution, its stable points, and its warnings."""

    def test_same_solution_as_IndShockConsumerType(self):
        # Before the restart at the limits, the solve is IndShockConsumerType's
        agent = make_agent()
        agent.solve(postsolve=False)
        other = IndShockConsumerType(
            cycles=0,
            CRRA=2.0,
            Rfree=[1.04],
            DiscFac=0.96,
            LivPrb=[1.0],
            PermGroFac=[1.03],
            BoroCnstArt=None,
            verbose=0,
        )
        other.IncShkDstn = agent.IncShkDstn
        other.PermShkDstn = agent.PermShkDstn
        other.TranShkDstn = agent.TranShkDstn
        other.aXtraGrid = agent.aXtraGrid
        other.solve(postsolve=False)
        m = np.linspace(0.01, 30.0, 500)
        np.testing.assert_array_equal(
            agent.solution[0].cFunc(m), other.solution[0].cFunc(m)
        )

    def test_stable_points_at_the_papers_calibration(self):
        # The paper's calibration with seven equiprobable points of untruncated
        # lognormals and cubic interpolation. The values were computed
        # independently with IndShockConsumerType. Truncating at 12 standard
        # deviations reproduces the untruncated discretization.
        agent = make_agent(
            PermShk_inf=-12.0,
            PermShk_sup=12.0,
            TranShk_inf=-12.0,
            TranShk_sup=12.0,
            CubicBool=True,
            tolerance=1e-10,
        )
        agent.solve()
        self.assertAlmostEqual(agent.bilt["mNrmStE"], 1.37732, places=5)
        self.assertAlmostEqual(agent.bilt["mNrmTrg"], 1.39103, places=5)

    def test_stable_points(self):
        agent = make_agent()
        agent.solve()
        cFunc, bilt = agent.solution[0].cFunc, agent.bilt
        m_trg, m_bal = bilt["mNrmTrg"], bilt["mNrmStE"]
        self.assertEqual(len(bilt["mNrmTrg_roots"]), 1)
        self.assertEqual(len(bilt["mNrmStE_roots"]), 1)
        self.assertLess(m_bal, m_trg)
        # Each solves its equation
        RNrm = agent.Rfree[0] / agent.PermGroFac[0]
        psi = agent.PermShkDstn[0]
        Ex_inv = np.dot(psi.pmv, 1.0 / np.ravel(psi.atoms))
        self.assertAlmostEqual(
            RNrm * Ex_inv * (m_trg - cFunc(m_trg)) + 1.0, m_trg, places=9
        )
        self.assertAlmostEqual(RNrm * (m_bal - cFunc(m_bal)) + 1.0, m_bal, places=9)
        self.assertEqual(agent.solution[0].mNrmTrg, m_trg)

    def test_value_near_the_borrowing_limit(self):
        # Between gridpoints value satisfies the Bellman equation, here in terms
        # of the consumption u^(-1)(v), and it is minus infinity at the limit:
        # the natural one, a constraint above it, or the distributions' own. The
        # grids take equal steps in log(a + scale), so none has a gridpoint
        # within 1e-8 of the limit
        for scale, params in (
            (2e-3, {}),
            (1e-4, {"IncUnemp": 0.3}),
            (2e-3, {"CRRA": 1.1}),
            (2e-3, {"CubicBool": True}),
            (0.1, {"UnempPrb": 0.0, "BoroCnstArt": 0.0}),
            (0.1, {"UnempPrb": 0.0, "BoroCnstArt": 0.0, "CRRA": 1.1}),
            (0.1, {"IncUnemp": 0.3, "BoroCnstArt": -0.2, "CRRA": 1.1}),
            (0.1, {"IncUnemp": 0.3, "PermShkMinPrb": 0.0, "CRRA": 1.1}),
        ):
            agent = make_agent(vFuncBool=True, cycles=20, **params)
            steps = np.linspace(0.0, np.log1p(300.0 / scale), 301)[1:]
            agent.aXtraGrid = scale * np.expm1(steps)
            agent.solve()
            (now, after), CRRA = agent.solution[:2], agent.CRRA
            m = now.mNrmMin + np.geomspace(1e-4, 1.0, 200)
            c = now.cFunc(m)

            def next_value(shock, a):
                growth = agent.PermGroFac[0] * shock["PermShk"]
                m_next = a * agent.Rfree[0] / growth + shock["TranShk"]
                return growth ** (1.0 - CRRA) * after.vFunc(m_next)

            v = c ** (1.0 - CRRA) / (1.0 - CRRA) + agent.DiscFac * expected(
                next_value, agent.IncShkDstn[0], args=(m - c,)
            )
            np.testing.assert_allclose(
                (now.vFunc(m) / v) ** (1.0 / (1.0 - CRRA)), 1.0, atol=1e-3
            )
            self.assertEqual(now.vFunc(now.mNrmMin), -np.inf)

            # Value is held through its inverse, whose slope follows it
            vNvrs = now.vFunc.vFuncNvrs
            x, step = m[m < now.mNrmMin + 0.5], 1e-6
            up, down = (
                now.mNrmMin + (x - now.mNrmMin) * k for k in (1 + step, 1 - step)
            )
            np.testing.assert_allclose(
                vNvrs.derivativeX(x), (vNvrs(up) - vNvrs(down)) / (up - down), rtol=0.01
            )
            self.assertEqual(vNvrs(now.mNrmMin), 0.0)
            self.assertTrue(np.isnan(vNvrs(now.mNrmMin - 0.1)))

    def test_value_near_the_natural_limit_with_the_continuous_expectation(self):
        # Value's derivative is the marginal utility of consumption
        agent = make_agent(
            IncShkExpectation="continuous", vFuncBool=True, cycles=5, aXtraCount=100
        )
        agent.solve()
        solution = agent.solution[0]
        x, step = np.geomspace(1e-4, 1.0, 200), 1e-4
        up, down = (
            solution.vFunc(solution.mNrmMin + x * k) for k in (1 + step, 1 - step)
        )
        np.testing.assert_allclose(
            (up - down) / (2.0 * step * x),
            solution.vPfunc(solution.mNrmMin + x),
            rtol=0.02,
        )
        self.assertEqual(solution.vFunc(solution.mNrmMin), -np.inf)

    def test_no_target_guaranteed(self):
        # The paper's example: four times the variance of the permanent shocks
        agent = make_agent(PermShkStd=0.2)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            agent.solve()
        results = agent.bilt["BufferStockConditions"]
        self.assertFalse(results.conditions["GICMod"].holds)
        self.assertTrue(results.conditions["GICRaw"].holds)
        self.assertTrue(np.isnan(agent.bilt["mNrmTrg"]))
        self.assertNotEqual(len(agent.bilt["mNrmTrg_roots"]), 1)
        self.assertFalse(np.isnan(agent.bilt["mNrmStE"]))

    def test_warns_when_the_wric_fails(self):
        params = {"Rfree": [1.04], "DiscFac": 1.5, "UnempPrb": 0.7}
        agent = make_agent(**params)
        agent.check_conditions()
        self.assertEqual(agent.bilt["BufferStockConditions"].existence, "fails")
        self.assertTrue(agent.degenerate)
        with self.assertWarns(UserWarning):
            agent._respond_to_conditions()
        with self.assertRaises(ValueError):
            make_agent(on_no_solution="raise", **params).solve()

    def test_warns_when_existence_is_not_established(self):
        agent = make_agent(PermGroFac=[0.95])
        agent.check_conditions()
        results = agent.bilt["BufferStockConditions"]
        self.assertTrue(results.conditions["WRIC"].holds)
        self.assertFalse(results.conditions["FVAC"].holds)
        self.assertEqual(results.existence, "not established")
        with self.assertWarns(UserWarning):
            agent._respond_to_conditions()
        # quiet silences it, and raise does not apply
        quiet = make_agent(PermGroFac=[0.95], quiet=True, on_no_solution="raise")
        quiet.check_conditions()
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            quiet._respond_to_conditions()

    def test_positive_income_in_the_zero_income_event(self):
        # The permanent shock's default law then has a point mass at its infimum,
        # so that its lowest value has positive probability
        # (ass:shocksPositiveMinimum)
        truncated = make_agent().PermShkLaw
        self.assertNotIsInstance(truncated, PointMassAtInfimum)
        agent = make_agent(IncUnemp=0.3)
        law = agent.PermShkLaw
        self.assertIsInstance(law, PointMassAtInfimum)
        # The lowest value is the truncated lognormal's infimum, with the mass
        # the truncation removes below it; the mean is still one
        self.assertEqual(law.infimum[0], truncated.infimum[0])
        self.assertAlmostEqual(law.infimum_prb, 0.0013498980316301, places=12)
        self.assertGreater(law.scale * truncated.infimum[0], law.infimum[0])
        agent.check_restrictions()
        agent.check_conditions()
        results = agent.bilt["BufferStockConditions"]
        self.assertEqual(results.WorstInc, 0.3)
        self.assertAlmostEqual(results.WorstPrb, 0.005 * law.infimum_prb, places=15)
        self.assertAlmostEqual(
            results.MPCmax,
            1.0 - (0.005 * law.infimum_prb) ** 0.5 * agent.bilt["RPFac"],
            places=12,
        )
        # Minimum human wealth (eq:FiniteMinHumanWealth)
        x = 1.03 * law.infimum[0] / 1.04
        self.assertAlmostEqual(results.BoroCnstNat, -0.3 * x / (1.0 - x), places=12)
        self.assertEqual(len(results.notes), 1)
        self.assertIn("lemma:NaturalBorrowingLimit", results.notes[0])

    def test_lowest_values_do_not_move_with_the_number_of_points(self):
        # What belongs to the laws (the lowest values, their probabilities, the
        # borrowing limit, the MPC at the bottom) is the same at every number of
        # points of the discretization
        records = []
        for count in (3, 7, 15):
            agent = make_agent(IncUnemp=0.3, PermShkCount=count, TranShkCount=count)
            agent.check_conditions()
            PermShkDstn = agent.PermShkDstn[0]
            self.assertEqual(PermShkDstn.atoms.size, count + 1)
            self.assertEqual(np.min(PermShkDstn.atoms), agent.PermShkLaw.infimum[0])
            self.assertAlmostEqual(np.dot(PermShkDstn.pmv, PermShkDstn.atoms[0]), 1.0)
            results = agent.bilt["BufferStockConditions"]
            records.append(
                (results.BoroCnstNat, results.WorstPrb, results.MPCmax, results.hNrm)
            )
        self.assertEqual(records[0], records[1])
        self.assertEqual(records[1], records[2])
        # The probability of the lowest value is a parameter
        agent = make_agent(IncUnemp=0.3, PermShkMinPrb=0.1)
        agent.check_restrictions()
        self.assertEqual(agent.PermShkLaw.infimum_prb, 0.1)
        self.assertAlmostEqual(agent.get_buffer_stock_conditions().WorstPrb, 0.0005)
        for prb in (-0.1, 1.0):
            with self.assertRaises(ValueError) as caught:
                make_agent(IncUnemp=0.3, PermShkMinPrb=prb).check_restrictions()
            self.assertIn("PermShkMinPrb", str(caught.exception))
        # Zero gives the lognormal itself, without a point mass
        agent = make_agent(IncUnemp=0.3, PermShkMinPrb=0.0)
        agent.check_restrictions()
        self.assertNotIsInstance(agent.PermShkLaw, PointMassAtInfimum)
        self.assertEqual(agent.get_buffer_stock_conditions().WorstPrb, 0.0)

    def test_the_appendix_on_a_positive_minimum_of_income(self):
        # With positive income in the zero-income event the verdicts rest on the
        # paper's appendix (sec:ApndxPositiveMinimumIncome)
        agent = make_agent(IncUnemp=0.3)
        agent.check_conditions()
        results = agent.bilt["BufferStockConditions"]
        self.assertTrue(all(agent.conditions.values()))
        self.assertEqual(results.existence, "established")
        self.assertIn("thm:existencePositiveMinimum", results.existence_basis)
        self.assertTrue(results.target_guaranteed)
        self.assertTrue(results.pseudo_target_guaranteed)
        self.assertFalse(agent.degenerate)
        self.assertIn(results.existence_basis, agent.bilt["conditions_report"])
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            agent._respond_to_conditions()
        # When the FVAC fails the theorem establishes nothing, and the class warns
        agent = make_agent(IncUnemp=0.3, PermGroFac=[0.95])
        agent.check_conditions()
        results = agent.bilt["BufferStockConditions"]
        self.assertFalse(results.conditions["FVAC"].holds)
        self.assertEqual(results.existence, "not established")
        self.assertIn("thm:existencePositiveMinimum", results.existence_basis)
        self.assertFalse(results.target_guaranteed)
        with self.assertWarns(UserWarning):
            agent._respond_to_conditions()

    def test_positive_income_when_the_hypotheses_fail(self):
        # subsec:PositiveMinimumFailures, at extreme parameters and a permanent
        # shock on two points
        PermShkLaw = DiscreteDistribution(np.array([0.5, 0.5]), np.array([0.9, 1.1]))
        TranShkLaw = DiscreteDistribution(np.array([1.0]), np.array([1.0]))

        def verdict(PermGroFac):
            return calc_buffer_stock_conditions(
                0.05, 0.99, 2.0, PermGroFac, 0.9, 0.3, PermShkLaw, TranShkLaw
            )

        # The WRIC fails with the probability of the worst event, and minimum
        # human wealth is finite: the limiting solution is degenerate, which
        # with IncUnemp above zero needs the FVAC to fail
        # (remark:WRICWorstImplied)
        results = verdict(0.04)
        self.assertAlmostEqual(results.WorstPrb, 0.45)
        self.assertFalse(results.conditions["WRIC"].holds)
        self.assertFalse(results.conditions["FVAC"].holds)
        self.assertTrue(np.isfinite(results.BoroCnstNat))
        self.assertEqual(results.existence, "fails")
        self.assertIn("subsec:PositiveMinimumFailures", results.existence_basis)
        self.assertIn("remark:WRICWorstImplied", results.existence_basis)
        self.assertEqual(results.MPCmax, 0.0)
        # Minimum human wealth not finite, and WorstPrb^(1/ρ) Þ above PermGroFac
        # times the lowest permanent shock: consumption goes to zero
        # (prop:InfiniteMinHumanWealth, part ii)
        results = verdict(0.06)
        self.assertEqual(results.BoroCnstNat, -np.inf)
        self.assertEqual(results.existence, "fails")
        self.assertIn("goes to zero", results.existence_basis)
        self.assertIn("prop:InfiniteMinHumanWealth", results.existence_basis)
        self.assertFalse(results.target_guaranteed)
        # Minimum human wealth not finite under the RIC: consumption grows
        # without bound (part i), so the limiting solution is degenerate
        results = calc_buffer_stock_conditions(
            1.04, 0.5, 2.0, 1.2, 0.005, 0.3, PermShkLaw, TranShkLaw
        )
        self.assertTrue(results.conditions["RIC"].holds)
        self.assertEqual(results.BoroCnstNat, -np.inf)
        self.assertEqual(results.existence, "fails")
        self.assertIn("grows without bound", results.existence_basis)

        # Neither part applies: with the FVAC, still no non-degenerate limiting
        # solution; without it, the paper does not say where consumption goes.
        # Here PermGroFac times the lowest permanent shock, 1.08, is between Þ
        # and PermGroFac, and above WorstPrb^(1/ρ) Þ.
        def middle(DiscFac):
            return calc_buffer_stock_conditions(
                1.04, DiscFac, 2.0, 1.2, 0.005, 0.3, PermShkLaw, TranShkLaw
            )

        results = middle(1.15)  # Þ = 1.09
        self.assertTrue(results.conditions["FVAC"].holds)
        self.assertEqual(results.existence, "fails")
        self.assertIn("under the FVAC", results.existence_basis)
        results = middle(1.25)  # Þ = 1.14, and the FVAC fails
        self.assertFalse(results.conditions["FVAC"].holds)
        self.assertEqual(results.existence, "not established")
        self.assertIn("does not say", results.existence_basis)

    def test_a_permanent_shock_without_a_point_mass_at_its_lowest_value(self):
        # The borrowing limit can then be reached and the MPC at the bottom is
        # one; a limiting solution exists under the FVAC and finite minimum
        # human wealth (item:NoPointMass, thm:existenceNoWorst), with the targets
        # as before (prop:NoWorstTargets)
        agent = make_agent(IncUnemp=0.3, PermShkMinPrb=0.0)
        agent.check_restrictions()
        results = agent.get_buffer_stock_conditions()
        self.assertEqual(results.WorstPrb, 0.0)
        self.assertEqual(results.MPCmax, 1.0)
        self.assertEqual(results.existence, "established")
        self.assertIn("thm:existenceNoWorst", results.existence_basis)
        self.assertTrue(results.target_guaranteed)
        self.assertTrue(results.pseudo_target_guaranteed)
        self.assertIn("Not needed", results.conditions["WRIC"].meaning)
        self.assertIn("prop:NoWorstTargets", results.conditions["GICMod"].meaning)
        self.assertIn("subsec:PositiveMinimumNoWorstEvent", results.notes[0])
        # The borrowing limit is the law's, as with the point mass
        x = 1.03 * agent.PermShkLaw.infimum[0] / 1.04
        self.assertAlmostEqual(results.BoroCnstNat, -0.3 * x / (1.0 - x), places=12)
        # The FVAC is the existence theorem's one condition besides finite
        # minimum human wealth
        agent = make_agent(IncUnemp=0.3, PermShkMinPrb=0.0, PermGroFac=[0.95])
        results = agent.get_buffer_stock_conditions()
        self.assertFalse(results.conditions["FVAC"].holds)
        self.assertEqual(results.existence, "not established")
        self.assertFalse(results.target_guaranteed)
        # With zero income in the event the paper's text needs no point mass
        paper = make_agent()
        paper.check_restrictions()
        paper.check_conditions()
        self.assertIn(
            "thm:convgtobellman", paper.bilt["BufferStockConditions"].existence_basis
        )

    def test_solution_without_a_point_mass_at_the_lowest_value(self):
        # The values of the check of the appendix's revision
        # (subsec:PositiveMinimumNoWorstEvent) at seven points: the solver's
        # lowest permanent shock is above the law's infimum, so the consumer
        # ends the period at the limit below a kink
        agent = make_agent(IncUnemp=0.3, PermShkMinPrb=0.0, tolerance=1e-10)
        agent.solve()
        solution, bilt = agent.solution[0], agent.bilt
        results = bilt["BufferStockConditions"]
        self.assertAlmostEqual(solution.mNrmMin, results.BoroCnstNat, places=8)
        self.assertAlmostEqual(float(solution.cFunc(1.0)), 1.1065, places=4)
        self.assertAlmostEqual(bilt["mNrmTrg"], 0.3741, places=4)
        self.assertAlmostEqual(bilt["mNrmStE"], 0.3975, delta=1e-4)
        span = np.array([1e-6, 0.5, 0.88])
        np.testing.assert_allclose(
            solution.cFunc(solution.mNrmMin + span), span, rtol=1e-9
        )
        self.assertLess(float(solution.cFunc(solution.mNrmMin + 0.89)), 0.89)

    def test_a_constraint_that_cannot_bind(self):
        base = make_agent()
        base.solve()
        m = np.linspace(0.01, 30.0, 500)
        for BoroCnstArt in (-1.0, 0.0):
            agent = make_agent(BoroCnstArt=BoroCnstArt)
            self.assertEqual(agent.constraint_scenario(), "natural")
            agent.solve()
            self.assertEqual(agent.bilt["BufferStockConditions"].scenario, "natural")
            np.testing.assert_allclose(
                agent.solution[0].cFunc(m), base.solution[0].cFunc(m), rtol=1e-12
            )
            self.assertEqual(agent.bilt["mNrmTrg"], base.bilt["mNrmTrg"])

    def test_limits_are_exact_above_the_grid(self):
        # Started at their limits, the limits do not move, so the consumption
        # function above the grid converges with the function on it
        agent = make_agent(tolerance=1e-8)
        agent.solve()
        results = agent.bilt["BufferStockConditions"]
        self.assertAlmostEqual(agent.solution[0].hNrm, results.hNrm, places=10)
        self.assertAlmostEqual(agent.solution[0].MPCmin, results.MPCmin, places=12)
        self.assertAlmostEqual(agent.solution[0].MPCmax, results.MPCmax, places=12)
        tight = make_agent(tolerance=1e-12)
        tight.solve()
        m = agent.aXtraGrid[-1] + np.linspace(25.0, 60.0, 100)  # above the grid
        np.testing.assert_allclose(
            agent.solution[0].cFunc(m), tight.solution[0].cFunc(m), atol=1e-6
        )

    def test_borrowing_against_minimum_income(self):
        # With positive income in the event the consumer may borrow up to
        # minimum human wealth, and here does so at the target and the
        # pseudo-target, which are then negative and in reversed order
        # (lemma:orderingPositiveMinimum)
        agent = make_agent(IncUnemp=0.3)
        agent.solve()
        results = agent.bilt["BufferStockConditions"]
        solution = agent.solution[0]
        cFunc, bilt = solution.cFunc, agent.bilt
        self.assertAlmostEqual(solution.mNrmMin, results.BoroCnstNat, places=8)
        self.assertLess(results.MPCmax, 1.0)
        self.assertAlmostEqual(solution.MPCmax, results.MPCmax, places=8)
        m_trg, m_bal = bilt["mNrmTrg"], bilt["mNrmStE"]
        self.assertEqual([m_trg], bilt["mNrmTrg_roots"])
        self.assertEqual([m_bal], bilt["mNrmStE_roots"])
        self.assertGreater(m_trg, results.BoroCnstNat)
        signs = {
            np.sign(1.0 - cFunc(1.0)),
            np.sign(m_bal - 1.0),
            np.sign(m_trg - 1.0),
            np.sign(m_bal - cFunc(m_bal)),
            np.sign(m_trg - cFunc(m_trg)),
            np.sign(m_trg - m_bal),
        }
        self.assertEqual(signs, {-1.0})
        # The bounds of lemma:MPCBoundsConvgPositiveMinimum
        m = results.BoroCnstNat + np.geomspace(1e-4, 100.0, 500)
        span = m - results.BoroCnstNat
        c = cFunc(m)
        self.assertTrue(np.all(c >= results.MPCmin * span - 1e-9))
        self.assertTrue(np.all(c <= results.MPCmax * span + 1e-9))

    def test_natural_constraint_of_the_laws(self):
        # A period's natural constraint comes from the laws' infima, not from the
        # discretization's lowest points. One period from the end, with a law
        # that has no point mass at its infimum and an artificial constraint
        # that does not yet bind:
        agent = make_agent(IncUnemp=0.3, PermShkMinPrb=0.0, BoroCnstArt=-0.3, cycles=1)
        self.assertNotIsInstance(agent.PermShkLaw, PointMassAtInfimum)
        agent.solve()
        infimum = agent.PermShkLaw.infimum[0]
        lowest_point = np.min(agent.PermShkDstn[0].atoms)
        self.assertLess(infimum, lowest_point)
        self.assertAlmostEqual(
            agent.solution[0].mNrmMin, -0.3 * 1.03 * infimum / 1.04, places=12
        )

    def test_a_point_mass_at_the_worst_income(self):
        # With positive income in the event and a permanent shock whose infimum
        # is an atom, here of probability 0.05, the worst event has positive
        # probability and the MPC at the bottom is below one, in the solution as
        # in the record
        agent = make_agent(IncUnemp=0.05, PermShkMinPrb=0.05)
        self.assertEqual(agent.PermShkLaw.infimum_prb, 0.05)
        agent.solve()
        results = agent.bilt["BufferStockConditions"]
        worst = 0.005 * agent.PermShkLaw.infimum_prb
        self.assertAlmostEqual(results.WorstPrb, worst, places=12)
        RPFac = agent.bilt["RPFac"]
        self.assertAlmostEqual(results.MPCmax, 1.0 - worst**0.5 * RPFac, places=12)
        self.assertLess(results.MPCmax, 1.0)
        self.assertAlmostEqual(agent.solution[0].MPCmax, results.MPCmax, places=8)
        self.assertAlmostEqual(
            agent.solution[0].mNrmMin, results.BoroCnstNat, places=10
        )
        self.assertEqual(results.existence, "established")

    def test_note_when_the_perfect_foresight_limit_is_not_finite(self):
        agent = make_agent(Rfree=[0.98], DiscFac=1.0, PermGroFac=[1.02])
        agent.check_conditions()
        results = agent.bilt["BufferStockConditions"]
        self.assertEqual(results.existence, "established")
        self.assertIn("RIC and FHWC failing", results.notes[0])

    def test_converges_when_the_perfect_foresight_limit_is_not_finite(self):
        # The RIC fails: the solve converges, on the grid and above it
        params = {"Rfree": [0.98], "DiscFac": 1.0, "PermGroFac": [1.02]}
        loose = make_agent(tolerance=1e-8, **params)
        loose.solve()
        tight = make_agent(tolerance=1e-12, **params)
        tight.solve()
        self.assertLess(tight.completed_cycles, 5000)
        m = np.linspace(0.01, 1.2 * loose.aXtraGrid[-1], 3000)
        c = loose.solution[0].cFunc(m)
        np.testing.assert_allclose(c, tight.solution[0].cFunc(m), atol=1e-6)
        self.assertTrue(np.all(np.diff(c, 2) <= 1e-12))

    def test_finite_horizon(self):
        agent = make_agent(cycles=10)
        agent.solve()
        self.assertEqual(len(agent.solution), 11)
        self.assertNotIn("mNrmTrg", agent.bilt)
        # The conditions concern the infinite horizon: none are tested or reported
        with self.assertNoLogs(_log, level="DEBUG"):
            self.assertIsNone(agent.check_conditions(verbose=3))
        self.assertEqual(agent.conditions, {})
        self.assertEqual(agent.bilt["conditions_report"], "")
        self.assertNotIn("BufferStockConditions", agent.bilt)
        # They are still available on request
        self.assertEqual(agent.get_buffer_stock_conditions().existence, "established")

    def test_conveys_IndShockConsumerTypes_conditions(self):
        # In the infinite horizon the class runs IndShockConsumerType's own
        # condition check on itself and returns what it found with the paper's
        agent = make_agent(IncUnemp=0.3)
        with self.assertNoLogs(_log, level="DEBUG"):
            results = agent.check_conditions(verbose=0)
        self.assertIs(results, agent.bilt["BufferStockConditions"])
        indshock = results.indshock
        # The same as IndShockConsumerType's check run directly on the agent
        direct = make_agent(IncUnemp=0.3, quiet=True)
        IndShockConsumerType.check_conditions(direct, verbose=1)
        self.assertEqual(indshock["conditions"], direct.conditions)
        self.assertEqual(indshock["report"], direct.bilt["conditions_report"])
        self.assertEqual(indshock["degenerate"], direct.degenerate)
        for name, value in indshock["factors"].items():
            self.assertEqual(value, direct.bilt[name])
        # The agent's own record is the paper's, not overwritten by the check
        self.assertIn("PFFVAC", agent.conditions)
        self.assertNotIn("GICLiv", agent.conditions)
        self.assertEqual(agent.bilt["WorstPrb"], results.WorstPrb)
        self.assertEqual(agent.bilt["MPCmax"], results.MPCmax)
        # The report ends with IndShockConsumerType's
        report = agent.bilt["conditions_report"]
        self.assertIn("IndShockConsumerType's own condition report", report)
        self.assertTrue(report.rstrip("\n").endswith(indshock["report"].strip("\n")))
        # solve records them too
        agent.solve()
        self.assertEqual(
            agent.bilt["BufferStockConditions"].indshock["conditions"],
            indshock["conditions"],
        )


class testBufferStockAssetGrid(unittest.TestCase):
    """The asset grid, from the number of its points and the parameters."""

    def scale(self, agent):
        """The scale s of a grid with equal steps in log(a + s)."""
        first, second = agent.aXtraGrid[:2]
        return first**2 / (second - 2.0 * first)

    def left_side(self, agent, wealth):
        """
        (G/R) E[psi (GPF/psi)^x] for the x at which the top is wealth N^(2/x), with
        the expectation over many quantiles of the permanent shock's distribution.
        """
        x = 2.0 * np.log(agent.aXtraCount) / np.log(agent.aXtraGrid[-1] / wealth)
        psi = agent.PermShkLaw.ppf((np.arange(200000) + 0.5) / 200000)
        growth = agent.bilt["GPFacRaw"] / psi
        return x, agent.bilt["FHWFac"] * np.mean(psi * growth**x)

    def test_the_rule_at_the_papers_calibration(self):
        agent = make_agent()
        agent.check_conditions()
        grid, N = agent.aXtraGrid, agent.aXtraCount
        self.assertEqual(grid.size, N)
        # Equal steps in log(a + s) from the limit, s the weak return patience
        # factor, which is below the transitory draw's standard deviation
        s = agent.bilt["WRPFac"]
        steps = np.diff(np.log(np.insert(grid, 0, 0.0) + s))
        np.testing.assert_allclose(steps, steps[0], rtol=1e-8)
        # The top is human wealth, 103, times N^(2/x), where x solves
        # (G/R) E[psi (GPF/psi)^x] = 1
        x, left = self.left_side(agent, 103.0)
        self.assertAlmostEqual(left, 1.0, places=6)
        self.assertGreater(x, agent.CRRA)  # as it is where the FVAC holds

    def test_the_power_comes_from_the_permanent_shocks_distribution(self):
        def power(PermShkLaw, GPFac, FHWFac):
            """The x at which the top is wealth times N^(2/x)."""
            R = 1.0 / FHWFac
            grid = make_buffer_stock_aXtraGrid(
                aXtraCount=100,
                CRRA=1.0,
                DiscFac=GPFac / R,
                Rfree=R,
                PermGroFac=1.0,
                UnempPrb=0.005,
                IncUnemp=0.0,
                PermShkLaw=PermShkLaw,
                TranShkLaw=LogNormalTruncatedMeanOne(sigma=0.1),
            )
            wealth = 1.0 / (R - 1.0) if R > 1.0 else 1.0 / (1.0 - GPFac)
            growth = np.log(grid[-1] / wealth)
            return 2.0 * np.log(100) / growth if growth > 1e-12 else np.inf

        # A lognormal has a closed form: here one cut off so far out that the rest
        # of the distribution does not matter
        v = 0.1**2
        lognormal = LogNormalTruncatedMeanOne(sigma=0.1, bot=-12.0, top=12.0)
        for GPFac, FHWFac in ((0.97, 0.99), (0.9, 0.95), (1.005, 0.98), (0.97, 1.02)):
            b = v / 2.0 - np.log(GPFac)
            x = (b + np.sqrt(b**2 - 2.0 * v * np.log(FHWFac))) / v
            self.assertAlmostEqual(power(lognormal, GPFac, FHWFac) / x, 1.0, places=6)
        # With no root, which needs the FHWC and the FVAC to fail, the left side is
        # lowest at b/v
        x = 0.5 - np.log(0.99) / v
        self.assertAlmostEqual(power(lognormal, 0.99, 1.03), x, places=3)
        # Distributions of other families, by their own expectations
        x = power(Uniform(0.8, 1.2), 0.97, 0.99)
        mean = (1.2 ** (2.0 - x) - 0.8 ** (2.0 - x)) / (0.4 * (2.0 - x))
        self.assertAlmostEqual(0.99 * 0.97**x * mean, 1.0, places=6)
        psi, prb = np.array([0.8, 1.05]), np.array([0.2, 0.8])
        x = power(DiscreteDistribution(prb, psi), 0.97, 0.99)
        mean = np.dot(prb, psi ** (1.0 - x))
        self.assertAlmostEqual(0.99 * 0.97**x * mean, 1.0, places=6)
        # Where wealth far up cannot grow, the top is human wealth itself
        self.assertEqual(power(Uniform(0.98, 1.02), 0.97, 0.99), np.inf)

    def test_the_count_and_the_top(self):
        tops = [make_agent(aXtraCount=N).aXtraGrid[-1] for N in (50, 100, 200)]
        self.assertTrue(103.0 < tops[0] < tops[1] < tops[2])
        agent = make_agent(aXtraCount=50, aXtraMax=20.0)
        self.assertEqual(agent.aXtraGrid.size, 50)
        self.assertAlmostEqual(agent.aXtraGrid[-1], 20.0, places=10)
        # Constant parameters may come as lists of length one
        np.testing.assert_array_equal(
            make_agent(DiscFac=[0.96], CRRA=[2.0], aXtraCount=50).aXtraGrid,
            make_agent(aXtraCount=50).aXtraGrid,
        )

    def test_the_scale_is_the_smallest_length(self):
        # Where a constraint binds, the transitory draw's standard deviation or
        # the worst income; at a natural limit, also the weak return patience
        # factor with the worst event's probability
        constrained = make_agent(UnempPrb=0.0, BoroCnstArt=0.0)
        draws = constrained.TranShkLaw.ppf((np.arange(20000) + 0.5) / 20000)
        self.assertAlmostEqual(self.scale(constrained), np.std(draws), places=5)
        low = make_agent(IncUnemp=0.05, BoroCnstArt=0.0)
        self.assertAlmostEqual(self.scale(low), 0.05, places=8)
        natural = make_agent(IncUnemp=0.3)
        natural.check_conditions()
        bilt = natural.bilt
        self.assertAlmostEqual(
            self.scale(natural),
            bilt["WorstPrb"] ** (1.0 / natural.CRRA) * bilt["RPFac"],
            places=8,
        )

    def test_where_human_wealth_is_infinite(self):
        # The FHWC fails: 1/(1 - GPF), where the resources of a consumer who
        # spends the share 1 - RPF of them settle, takes human wealth's place
        agent = make_agent(Rfree=[1.02], DiscFac=0.96, PermGroFac=[1.03])
        agent.check_conditions()
        self.assertFalse(agent.conditions["FHWC"])
        _, left = self.left_side(agent, 1.0 / (1.0 - agent.bilt["GPFacRaw"]))
        self.assertAlmostEqual(left, 1.0, places=6)
        # The GICRaw fails too: no finite length, and the top must be given
        params = {"Rfree": [1.02], "DiscFac": 1.1, "PermGroFac": [1.03]}
        agent = make_agent(**params)
        with self.assertRaises(ValueError) as caught:
            agent.solve()
        self.assertIn("aXtraMax must be given", str(caught.exception))
        agent.aXtraMax = 30.0
        agent.check_income_process_expectation()
        agent.construct("aXtraGrid")
        self.assertAlmostEqual(agent.aXtraGrid[-1], 30.0, places=10)
        agent.check_restrictions()
        for params, problem in (
            ({"aXtraMax": 0.0}, "aXtraMax must be positive"),
            ({"aXtraCount": 0}, "aXtraCount must be at least one"),
        ):
            with self.assertRaises(ValueError) as caught:
                make_agent(**params).solve()
            self.assertIn(problem, str(caught.exception))

    def test_the_grid_follows_the_parameters(self):
        agent = make_agent(cycles=1)
        agent.DiscFac = 0.94
        agent.assign_parameters(aXtraCount=50)
        agent.solve()
        fresh = make_agent(DiscFac=0.94, aXtraCount=50)
        np.testing.assert_array_equal(agent.aXtraGrid, fresh.aXtraGrid)
        # An edit in place is by hand too, and is kept
        agent.aXtraGrid[0] /= 2.0
        edited = agent.aXtraGrid.copy()
        agent.solve()
        np.testing.assert_array_equal(agent.aXtraGrid, edited)
        # So is a grid assigned by hand, also by a copy of the agent
        by_hand = np.geomspace(0.01, 30.0, 40)
        attribute, parameter = make_agent(cycles=1), make_agent(cycles=1)
        attribute.aXtraGrid = by_hand
        parameter.assign_parameters(aXtraGrid=by_hand)
        given = make_agent(
            cycles=1, constructors={"aXtraGrid": None}, aXtraGrid=by_hand
        )
        for agent in (attribute, parameter, given, deepcopy(attribute)):
            agent.DiscFac = 0.94
            agent.solve()
            np.testing.assert_array_equal(agent.aXtraGrid, by_hand)

    def test_the_grid_comes_from_the_distributions(self):
        # Not from the discretized values: with the same distributions the grid
        # is the same for any number of those and under the continuous expectation
        for params in (
            {},
            {"IncUnemp": 0.3},
            {"IncUnemp": 0.3, "BoroCnstArt": 0.0},
            {"UnempPrb": 0.0, "BoroCnstArt": 0.0},
        ):
            for tails in ("truncated", "jumpless"):
                params = {**params, "PermShk_tails": tails, "TranShk_tails": tails}
                grid = make_agent(**params).aXtraGrid
                for how in (
                    {"PermShkCount": 1, "TranShkCount": 1},
                    {"PermShkCount": 3, "TranShkCount": 20},
                    {"IncShkExpectation": "continuous"},
                ):
                    other = make_agent(**params, **how)
                    np.testing.assert_array_equal(other.aXtraGrid, grid)

    def test_the_nested_grid(self):
        # The nested grid's parameters are refused, not ignored; the nested grid
        # itself is one constructor away
        with self.assertRaises(ValueError) as caught:
            make_agent(aXtraNestFac=3, aXtraMin=0.001)
        self.assertIn("does not take aXtraMin, aXtraNestFac", str(caught.exception))
        nested = {
            "aXtraMin": 0.001,
            "aXtraMax": 20.0,
            "aXtraCount": 48,
            "aXtraNestFac": 3,
            "aXtraExtra": None,
        }
        agent = make_agent(constructors={"aXtraGrid": make_assets_grid}, **nested)
        np.testing.assert_array_equal(agent.aXtraGrid, make_assets_grid(**nested))

    def test_accuracy(self):
        # The error in consumption up to human wealth is small, and falls with
        # the square of the number of points, as linear interpolation's does
        m = np.geomspace(0.01, 100.0, 1000)
        c = {}
        for N in (60, 120, 240, 960):
            agent = make_agent(aXtraCount=N)
            agent.solve(postsolve=False)
            c[N] = agent.solution[0].cFunc(m)
        error = {N: np.max(np.abs(c[N] / c[960] - 1.0)) for N in (60, 120, 240)}
        self.assertLess(error[240], 3e-4)
        self.assertTrue(3.0 < error[60] / error[120] < 5.0)
        self.assertTrue(3.0 < error[120] / error[240] < 5.0)


class testBufferStockArtificialConstraint(unittest.TestCase):
    """An artificial borrowing constraint that binds."""

    def test_scenario(self):
        # With zero income in the zero-income event the natural constraint is
        # zero, and an artificial one at zero cannot bind
        self.assertEqual(make_agent(BoroCnstArt=0.0).constraint_scenario(), "natural")
        # It binds where the worst income is positive
        for kwds in ({"UnempPrb": 0.0}, {"IncUnemp": 0.3}):
            agent = make_agent(BoroCnstArt=0.0, **kwds)
            self.assertEqual(agent.constraint_scenario(), "artificial")
        # and only above the natural constraint
        agent = make_agent(IncUnemp=0.3)
        natural = agent.get_buffer_stock_conditions().BoroCnstNat
        self.assertLess(natural, 0.0)
        below = make_agent(IncUnemp=0.3, BoroCnstArt=natural - 0.1)
        self.assertEqual(below.constraint_scenario(), "natural")
        above = make_agent(IncUnemp=0.3, BoroCnstArt=natural + 0.1)
        self.assertEqual(above.constraint_scenario(), "artificial")

    def test_the_worst_income_follows_the_parameters(self):
        agent = make_agent()
        self.assertEqual(agent.WorstInc, 0.0)
        agent.IncUnemp = 0.3
        agent.update_income_process()
        self.assertEqual(agent.WorstInc, 0.3)
        agent.UnempPrb = 0.0
        agent.update_income_process()
        self.assertEqual(agent.WorstInc, agent.TranShkLaw.infimum[0])
        # With no zero-income event the discretization has no point for it
        IncShkDstn = agent.IncShkDstn[0]
        self.assertTrue(np.all(IncShkDstn.pmv > 0.0))
        self.assertGreater(np.min(IncShkDstn.atoms[1]), agent.WorstInc)
        self.assertAlmostEqual(np.dot(IncShkDstn.pmv, IncShkDstn.atoms[1]), 1.0)

    def test_the_constraint_at_zero_under_uncertainty(self):
        # The liquidity constrained consumer, with no zero-income event
        # (item:Restrained with zero minimum income), and a consumer who may not
        # borrow with positive income in the event (item:Artificial): a limiting
        # solution exists under the FVAC (thm:existenceNoWorst), with the targets
        # (prop:NoWorstTargets)
        for kwds, problem in (
            ({"UnempPrb": 0.0}, "item:Restrained"),
            ({"IncUnemp": 0.3}, "item:Artificial"),
        ):
            agent = make_agent(BoroCnstArt=0.0, **kwds)
            agent.check_conditions()
            results = agent.bilt["BufferStockConditions"]
            self.assertTrue(all(agent.conditions.values()))
            self.assertEqual(results.scenario, "artificial")
            self.assertEqual(results.existence, "established")
            self.assertIn("thm:existenceNoWorst", results.existence_basis)
            self.assertIn(problem, results.existence_basis)
            self.assertTrue(results.target_guaranteed)
            self.assertTrue(results.pseudo_target_guaranteed)
            self.assertEqual(results.MPCmax, 1.0)
            self.assertIn("prop:NoWorstTargets", results.conditions["GICMod"].meaning)
            self.assertIn("binds", results.notes[-1])
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                agent._respond_to_conditions()
        results = make_agent(
            UnempPrb=0.0, BoroCnstArt=0.0
        ).get_buffer_stock_conditions()
        self.assertEqual(results.WorstInc, make_agent().TranShkLaw.infimum[0])
        self.assertLess(results.BoroCnstNat, 0.0)
        # When the FVAC fails, nothing is established and the class warns
        agent = make_agent(UnempPrb=0.0, BoroCnstArt=0.0, PermGroFac=[0.95])
        agent.check_conditions()
        results = agent.bilt["BufferStockConditions"]
        self.assertFalse(agent.conditions["FVAC"])
        self.assertEqual(results.existence, "not established")
        self.assertFalse(results.target_guaranteed)
        with self.assertWarns(UserWarning):
            agent._respond_to_conditions()

    def test_what_is_not_claimed_under_uncertainty(self):
        # Without the point mass, the result for a consumer who may not borrow
        # does not apply (item:Artificial assumes ass:shocksPositiveMinimum)
        agent = make_agent(IncUnemp=0.3, PermShkMinPrb=0.0, BoroCnstArt=0.0)
        results = agent.get_buffer_stock_conditions()
        self.assertEqual(results.existence, "not established")
        self.assertIn("ass:shocksPositiveMinimum", results.existence_basis)
        self.assertFalse(results.target_guaranteed)
        for name in ("FVAC", "GICRaw", "GICMod"):
            self.assertIn(
                "not proved where an artificial", results.conditions[name].meaning
            )
        # A constant limit below zero is not the restrained consumer's, whose
        # limit changes with the horizon
        other = make_agent(UnempPrb=0.0, BoroCnstArt=-0.3)
        self.assertEqual(other.constraint_scenario(), "artificial")
        basis = other.get_buffer_stock_conditions().existence_basis
        self.assertIn("item:Restrained", basis)
        self.assertEqual(
            other.get_buffer_stock_conditions().existence, "not established"
        )
        # With a zero-income event the paper treats no limit other than zero
        other = make_agent(IncUnemp=0.3, BoroCnstArt=-0.3)
        basis = other.get_buffer_stock_conditions().existence_basis
        self.assertIn("no artificial borrowing limit other than zero", basis)

    def test_the_grid_starts_at_the_binding_constraint(self):
        # IndShockConsumerType's solver starts the asset grid at a binding
        # artificial constraint, with the constraint as a gridpoint, so the kink
        # where it stops binding is a node. For the liquidity constrained
        # consumer, located by bisection, the kink is then the value of the
        # check of the appendix's revision (item:Restrained), 0.9769
        agent = make_agent(UnempPrb=0.0, BoroCnstArt=0.0, tolerance=1e-10)
        agent.solve()
        cFunc = agent.solution[0].cFunc
        lo, hi = 0.9, 1.05
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if abs(float(cFunc(mid)) - mid) < 1e-12:
                lo = mid
            else:
                hi = mid
        self.assertAlmostEqual(lo, 0.9769, places=4)
        # The solution records that kink, on the constraint line
        solution = agent.solution[0]
        self.assertAlmostEqual(solution.mNrmKink, lo, places=9)
        self.assertAlmostEqual(
            solution.mNrmKink - solution.cNrmKink, solution.mNrmMin, places=12
        )

    def test_the_kink_where_the_laws_limit_binds(self):
        # Without a point mass at the permanent shock's lowest value, the laws'
        # limit binds as an artificial constraint at that level does, and the
        # solution records the kink there: 0.8840 above the limit at seven
        # points, as in the check of the appendix's revision (item:NoPointMass)
        agent = make_agent(IncUnemp=0.3, PermShkMinPrb=0.0, tolerance=1e-10)
        agent.solve()
        solution = agent.solution[0]
        self.assertAlmostEqual(solution.mNrmKink - solution.mNrmMin, 0.8840, delta=5e-4)
        self.assertAlmostEqual(
            solution.mNrmKink - solution.cNrmKink, solution.mNrmMin, places=12
        )
        self.assertLess(solution.MPCaboveKink, 1.0)
        # In the paper's own model the natural constraint binds: no kink
        paper = make_agent()
        paper.solve()
        self.assertTrue(np.isnan(paper.solution[0].mNrmKink))

    def test_no_borrowing_with_positive_income_in_the_event(self):
        # The values of the check of the appendix's revision (item:Artificial),
        # with the default laws: the constraint binds below a positive level of
        # m, and both targets are at least one
        expected = {
            0.05: (0.5604, 0.8860, 1.3179, 1.3068),
            0.3: (0.9459, 0.9677, 1.1001, 1.0967),
            0.5: (0.9688, 0.9814, 1.0523, 1.0509),
        }
        for IncUnemp, (kink, c_one, target, pseudo) in expected.items():
            agent = make_agent(IncUnemp=IncUnemp, BoroCnstArt=0.0, tolerance=1e-10)
            agent.solve()
            solution, bilt = agent.solution[0], agent.bilt
            self.assertEqual(solution.mNrmMin, 0.0)
            self.assertAlmostEqual(float(solution.cFunc(1.0)), c_one, places=4)
            self.assertAlmostEqual(bilt["mNrmTrg"], target, delta=2e-4)
            self.assertAlmostEqual(bilt["mNrmStE"], pseudo, delta=2e-4)
            self.assertGreaterEqual(bilt["mNrmStE"], 1.0)
            below, above = kink - 1e-3, kink + 1e-3
            self.assertAlmostEqual(float(solution.cFunc(below)), below, places=9)
            self.assertLess(float(solution.cFunc(above)), above - 1e-9)

    def test_same_solution_as_IndShockConsumerType(self):
        # Before the restart at the limits, the solve is IndShockConsumerType's
        # with the same constraint
        agent = make_agent(UnempPrb=0.0, BoroCnstArt=0.0)
        agent.solve(postsolve=False)
        other = IndShockConsumerType(
            cycles=0,
            CRRA=2.0,
            Rfree=[1.04],
            DiscFac=0.96,
            LivPrb=[1.0],
            PermGroFac=[1.03],
            BoroCnstArt=0.0,
            verbose=0,
        )
        other.IncShkDstn = agent.IncShkDstn
        other.PermShkDstn = agent.PermShkDstn
        other.TranShkDstn = agent.TranShkDstn
        other.aXtraGrid = agent.aXtraGrid
        other.solve(postsolve=False)
        m = np.linspace(0.01, 30.0, 500)
        np.testing.assert_array_equal(
            agent.solution[0].cFunc(m), other.solution[0].cFunc(m)
        )

    def test_the_constraint_binds(self):
        for kwds, floor in (
            ({"UnempPrb": 0.0, "BoroCnstArt": 0.0}, 0.0),
            ({"IncUnemp": 0.3, "BoroCnstArt": -0.3}, -0.3),
        ):
            agent = make_agent(**kwds)
            agent.solve()
            solution = agent.solution[0]
            cFunc = solution.cFunc
            self.assertEqual(solution.mNrmMin, floor)
            self.assertEqual(solution.MPCmax, 1.0)
            # Near the bottom the consumer ends the period at the constraint
            m = floor + np.linspace(0.01, 0.3, 30)
            np.testing.assert_allclose(cFunc(m), m - floor, rtol=1e-12)
            # and saves above it further up
            self.assertLess(cFunc(floor + 3.0), 3.0)
            m = np.linspace(floor + 0.01, 30.0, 3000)
            self.assertTrue(np.all(np.diff(cFunc(m), 2) <= 1e-12))
            # The stable points found are listed. At zero, without a zero-income
            # event, the paper guarantees them (prop:NoWorstTargets); below zero
            # no theorem does, and none is recorded as the target
            self.assertEqual(len(agent.bilt["mNrmTrg_roots"]), 1)
            self.assertEqual(len(agent.bilt["mNrmStE_roots"]), 1)
            if floor == 0.0:
                self.assertEqual([agent.bilt["mNrmTrg"]], agent.bilt["mNrmTrg_roots"])
                self.assertEqual([agent.bilt["mNrmStE"]], agent.bilt["mNrmStE_roots"])
            else:
                self.assertTrue(np.isnan(agent.bilt["mNrmTrg"]))
                self.assertTrue(np.isnan(agent.bilt["mNrmStE"]))

    def test_perfect_foresight_against_the_papers_solution(self):
        # prop:PFCExist, and the constrained solution of subsec:PFCon
        pf = {
            "PermShkStd": 0.0,
            "TranShkStd": 0.0,
            "UnempPrb": 0.0,
            "BoroCnstArt": 0.0,
        }

        def factors(agent):
            R, G = agent.Rfree[0], agent.PermGroFac[0]
            APFac = (R * agent.DiscFac) ** (1.0 / agent.CRRA)
            return R, G, APFac

        # The RIC and the GICRaw hold: c(m) = m up to m = 1, then a kink n
        # periods before the constraint binds, at the paper's points
        agent = make_agent(tolerance=1e-10, **pf)
        agent.solve()
        results = agent.bilt["BufferStockConditions"]
        self.assertEqual(results.existence, "established")
        self.assertIn("prop:PFCExist", results.existence_basis)
        self.assertFalse(results.target_guaranteed)
        R, G, APFac = factors(agent)
        RPFac, GPFac, RNrm = APFac / R, APFac / G, R / G
        cFunc = agent.solution[0].cFunc
        self.assertAlmostEqual(float(cFunc(0.5)), 0.5, places=12)
        for n in range(6):
            c_n = GPFac ** (-n)
            b_n = c_n * (1.0 - RPFac ** (n + 1)) / (1.0 - RPFac) - (
                1.0 - RNrm ** (-(n + 1))
            ) / (1.0 - 1.0 / RNrm)
            self.assertAlmostEqual(float(cFunc(b_n + 1.0)), c_n, delta=2e-3)
        # Market resources settle at one, where the constraint binds
        self.assertEqual(len(agent.bilt["mNrmTrg_roots"]), 1)
        self.assertAlmostEqual(agent.bilt["mNrmTrg_roots"][0], 1.0, places=9)

        # The GICRaw fails and the RIC holds: the unconstrained solution, cut
        # off by the constraint
        agent = make_agent(
            Rfree=[1.04], DiscFac=0.98, PermGroFac=[0.99], tolerance=1e-10, **pf
        )
        agent.solve()
        results = agent.bilt["BufferStockConditions"]
        self.assertEqual(results.existence, "established")
        self.assertFalse(results.conditions["GICRaw"].holds)
        R, G, APFac = factors(agent)
        MPCmin = 1.0 - APFac / R
        hNrm = 1.0 / (1.0 - G / R)  # the paper's h, which counts current income
        m = np.array([0.3, 0.59, 1.0, 2.0, 10.0])
        np.testing.assert_allclose(
            agent.solution[0].cFunc(m),
            np.minimum(m, (m - 1.0 + hNrm) * MPCmin),
            atol=1e-8,
        )
        self.assertEqual(agent.bilt["mNrmTrg_roots"], [])

        # The RIC fails and the PFFVAC holds, which implies the GICRaw: the
        # consumer runs market resources down to the constraint and consumes
        # permanent income from then on, and the value of that path is finite
        agent = make_agent(Rfree=[0.90], DiscFac=0.92, PermGroFac=[0.95], **pf)
        agent.check_conditions()
        results = agent.bilt["BufferStockConditions"]
        self.assertFalse(results.conditions["RIC"].holds)
        self.assertTrue(results.conditions["PFFVAC"].holds)
        self.assertTrue(results.conditions["GICRaw"].holds)
        self.assertEqual(results.existence, "established")
        self.assertIn("though the RIC fails", results.existence_basis)
        self.assertIn("non-degenerate", results.conditions["PFFVAC"].meaning)

        # The RIC and the PFFVAC fail while the GICRaw holds: the consumption
        # function converges, but the value of that path is not finite, so the
        # limiting solution is degenerate. Both fail with the GICRaw: degenerate
        for PermGroFac, fragment in (
            (0.99, "though the GICRaw holds"),
            (0.97, "both fail"),
        ):
            params = dict(Rfree=[0.98], DiscFac=1.0, PermGroFac=[PermGroFac], **pf)
            agent = make_agent(**params)
            agent.check_conditions()
            results = agent.bilt["BufferStockConditions"]
            self.assertFalse(results.conditions["RIC"].holds)
            self.assertFalse(results.conditions["PFFVAC"].holds)
            self.assertEqual(results.conditions["GICRaw"].holds, PermGroFac == 0.99)
            self.assertEqual(results.existence, "fails")
            self.assertIn(fragment, results.existence_basis)
            self.assertTrue(agent.degenerate)
            with self.assertWarns(UserWarning):
                agent._respond_to_conditions()
            with self.assertRaises(ValueError):
                make_agent(on_no_solution="raise", **params).solve()

        # In each case the verdict is that of HARK's report for the perfect
        # foresight problem with the same constraint
        for Rfree, DiscFac, PermGroFac in (
            (1.04, 0.96, 1.03),
            (1.04, 0.98, 0.99),
            (0.90, 0.92, 0.95),
            (0.98, 1.0, 0.99),
            (0.98, 1.0, 0.97),
        ):
            agent = make_agent(
                Rfree=[Rfree], DiscFac=DiscFac, PermGroFac=[PermGroFac], **pf
            )
            report = calc_perf_foresight_conditions(
                Rfree=Rfree,
                DiscFac=DiscFac,
                CRRA=agent.CRRA,
                PermGroFac=PermGroFac,
                LivPrb=1.0,
                BoroCnstArt=0.0,
            )
            self.assertEqual(
                agent.get_buffer_stock_conditions().existence == "established",
                report.solution_exists,
            )


class testBufferStockContinuousExpectation(unittest.TestCase):
    """IncShkExpectation "continuous": the class's solver, with IndShock's
    expectation against the laws in place of their atoms."""

    def test_the_solver(self):
        agent = make_agent(IncShkExpectation="continuous")
        self.assertIs(
            agent.solve_one_period, solve_one_period_ConsBufferStock_continuous
        )
        self.assertIn("PermShkQuadCount", agent.time_inv)
        agent.assign_parameters(IncShkExpectation="atoms")
        self.assertIs(agent.solve_one_period, solve_one_period_ConsBufferStock)

    def test_the_option_set_after_the_agent_is_made(self):
        # The distributions built for the atoms are refused under the continuous
        # expectation until update()
        agent = make_agent()
        self.assertEqual(agent.IncShkDstn.IncShkExpectation, "atoms")
        agent.assign_parameters(IncShkExpectation="continuous")
        with self.assertRaises(ValueError) as caught:
            agent.solve()
        self.assertIn("update()", str(caught.exception))
        agent.update()
        self.assertEqual(agent.IncShkDstn.IncShkExpectation, "continuous")
        fresh = make_agent(IncShkExpectation="continuous")
        np.testing.assert_array_equal(
            agent.IncShkDstn[0].atoms, fresh.IncShkDstn[0].atoms
        )
        # Tails given in full too, though the distributions are the same under
        # both expectations
        given = make_agent(
            cycles=3, PermShk_tails="truncated", TranShk_tails="truncated"
        )
        given.assign_parameters(IncShkExpectation="continuous")
        with self.assertRaises(ValueError):
            given.solve()
        given.update()
        given.solve()

    def test_the_cubic_keeps_its_linear_first_segment(self):
        # On the continuous path the cubic's first segment, from the limit to the
        # first gridpoint, is the chord between them; the line the class extends
        # the function along above the grid keeps it
        agent = make_agent(IncShkExpectation="continuous", CubicBool=True, cycles=3)
        agent.solve()
        unconstrained = agent.solution[0].cFunc.functions[0]
        x, y = unconstrained.x_list, unconstrained.y_list
        m = np.linspace(x[0], x[1], 11)[1:-1]
        np.testing.assert_allclose(
            unconstrained.derivative(m), (y[1] - y[0]) / (x[1] - x[0]), rtol=1e-10
        )

    def test_the_jumpless_law_by_default(self):
        # Under the continuous expectation the default laws are the jumpless
        # truncated lognormals, which have no upper bound, so the paper's results
        # are reported as not established; over the atoms they stay the paper's
        agent = make_agent(IncShkExpectation="continuous")
        for law in (agent.PermShkLaw, agent.TranShkLaw):
            self.assertIsInstance(law, LogNormalTruncatedJumplessMeanOne)
            self.assertEqual(law.supremum[0], np.inf)
        agent.check_conditions()
        results = agent.bilt["BufferStockConditions"]
        self.assertEqual(results.existence, "not established")
        self.assertIn("no upper bound", results.existence_basis)
        atoms = make_agent()
        self.assertIsInstance(atoms.PermShkLaw, LogNormalTruncatedMeanOne)
        # Asked for by name, the truncated law serves the continuous path too
        named = make_agent(
            IncShkExpectation="continuous",
            PermShk_tails="truncated",
            TranShk_tails="truncated",
        )
        np.testing.assert_array_equal(
            named.IncShkDstn[0].atoms, atoms.IncShkDstn[0].atoms
        )

    def test_a_law_with_an_atom_is_refused(self):
        # With positive income in the event the truncated permanent law has a
        # point mass at its infimum
        agent = make_agent(
            IncShkExpectation="continuous", IncUnemp=0.05, PermShk_tails="truncated"
        )
        with self.assertRaises(ValueError) as caught:
            agent.solve()
        self.assertIn("needs continuous laws", str(caught.exception))

    def test_power_segment_kept_along_a_line(self):
        # BufferStock's extension of the consumption function along a line above
        # the grid rebuilds the cubic, and keeps its power segment
        agent = IndShockConsumerType(
            cycles=1,
            T_cycle=1,
            CubicBool=True,
            BoroCnstArt=None,
            CRRA=1.5,
            IncShkExpectation="continuous",
            PermShk_tails="jumpless",
            TranShk_tails="jumpless",
        )
        agent.cycles = 3
        agent.solve()
        solution = deepcopy(agent.solution[0])
        before = solution.cFunc.functions[0]
        m = solution.mNrmKinks[0] + np.linspace(0.0, 1.0, 101) * (
            before.x_list[2] - before.x_list[1]
        )
        _extend_along_a_line(solution, 0.02, agent.CRRA, True)
        after = solution.cFunc.functions[0]
        self.assertIsNot(after, before)
        self.assertEqual(after.power_segments, before.power_segments)
        np.testing.assert_array_equal(after(m), before(m))
        np.testing.assert_array_equal(after.derivative(m), before.derivative(m))

    def test_the_target_under_the_law(self):
        # The target is the root under the law the model is solved with, whose
        # E[1/psi] is not the discretization's. A coarse grid, for speed: the
        # root is checked against the solution's own consumption function
        agent = make_agent(
            IncShkExpectation="continuous",
            PermShk_tails="truncated",
            TranShk_tails="truncated",
            aXtraCount=48,
            report_convergence=True,
        )
        agent.solve()
        # The report is made on the same consumption function
        report = agent.convergence_report["target_individual"]
        self.assertAlmostEqual(report, agent.bilt["mNrmTrg"], places=6)
        agent.check_conditions()
        agent.calc_stable_points()
        z = np.linspace(-3.0, 3.0, 20001)
        weights = np.exp(-(z**2) / 2)
        weights[[0, -1]] /= 2.0
        sigma = float(np.ravel(agent.PermShkLaw.sigma)[0])
        # the mean-one truncated lognormal is exp(sigma z) over its mean
        inverse = (
            np.dot(weights, np.exp(sigma * z))
            * np.dot(weights, np.exp(-sigma * z))
            / weights.sum() ** 2
        )
        m = agent.bilt["mNrmTrg"]
        R = agent.Rfree[0] / agent.PermGroFac[0]
        saved = m - agent.solution[0].cFunc(m)
        self.assertAlmostEqual(R * inverse * saved + 1.0 - m, 0.0, places=8)
        atoms = agent.PermShkDstn[0]
        over_atoms = np.dot(atoms.pmv, 1.0 / np.ravel(atoms.atoms))
        self.assertGreater(abs(R * over_atoms * saved + 1.0 - m), 1e-5)
