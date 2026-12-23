import unittest

import numpy as np

from HARK.ConsumptionSaving.ConsIndShockModel import IndShockConsumerType
from HARK.ConsumptionSaving.ConsPrefShockModel import (
    KinkyPrefConsumerType,
    PrefShockConsumerType,
)
from tests import HARK_PRECISION


class testPrefShockConsumerType(unittest.TestCase):
    def setUp(self):
        self.agent = PrefShockConsumerType(vFuncBool=True)
        self.agent.cycles = 0
        self.agent.solve()

    def test_solution(self):
        self.assertEqual(self.agent.solution[0].mNrmMin, 0)
        m = np.linspace(self.agent.solution[0].mNrmMin, 5, 200)

        self.assertAlmostEqual(
            self.agent.PrefShkDstn[0].atoms[0, 5], 0.69047, places=HARK_PRECISION
        )

        self.assertAlmostEqual(
            self.agent.solution[0].cFunc(m, np.ones_like(m))[35],
            0.81239,
            places=HARK_PRECISION,
        )

        self.assertAlmostEqual(
            self.agent.solution[0].cFunc.derivativeX(m, np.ones_like(m))[35],
            0.44974,
            places=HARK_PRECISION,
        )

        other = PrefShockConsumerType()
        other.solve()  # this covers the "no vFunc" case

    def test_vFunc(self):
        vFunc = self.agent.solution[0].vFunc
        mNrm = 5.0
        self.assertAlmostEqual(vFunc(mNrm), -13.94464, places=HARK_PRECISION)

    def test_invalid_cases(self):
        BrokenType = PrefShockConsumerType(CubicBool=True)
        self.assertRaises(ValueError, BrokenType.solve)

    def test_simulation(self):
        self.agent.T_sim = 10
        self.agent.track_vars = ["cNrm", "PrefShk"]
        self.agent.make_shock_history()  # This is optional
        self.agent.initialize_sim()
        self.agent.simulate()

        self.assertEqual(
            self.agent.shock_history["PrefShk"][0][5],
            self.agent.history["PrefShk"][0][5],
        )


class testKinkyPrefConsumerType(unittest.TestCase):
    def setUp(self):
        self.agent = KinkyPrefConsumerType(vFuncBool=True, cycles=0)
        self.agent.solve()

    def test_solution(self):
        self.assertAlmostEqual(
            self.agent.solution[0].mNrmMin, -0.75552, places=HARK_PRECISION
        )

        m = np.linspace(self.agent.solution[0].mNrmMin, 5, 200)

        self.assertAlmostEqual(
            self.agent.PrefShkDstn[0].atoms[0, 5], 0.69047, places=HARK_PRECISION
        )

        c = self.agent.solution[0].cFunc(m, np.ones_like(m))
        self.assertAlmostEqual(c[5], 0.13238, places=HARK_PRECISION)

        k = self.agent.solution[0].cFunc.derivativeX(m, np.ones_like(m))
        self.assertAlmostEqual(k[5], 0.91443, places=HARK_PRECISION)

        other = KinkyPrefConsumerType()
        other.solve()  # this covers the "no vFunc" case

    def test_vFunc(self):
        vFunc = self.agent.solution[0].vFunc
        mNrm = 5.0
        self.assertAlmostEqual(vFunc(mNrm), -14.08243, places=HARK_PRECISION)

    def test_simulation(self):
        self.agent.T_sim = 10
        self.agent.track_vars = ["cNrm", "PrefShk"]
        self.agent.initialize_sim()
        self.agent.simulate()

    def test_invalid_cases(self):
        EasyType = KinkyPrefConsumerType(Rboro=self.agent.Rsave, cycles=0)
        EasyType.solve()

        BrokenType = KinkyPrefConsumerType(CubicBool=True)
        self.assertRaises(ValueError, BrokenType.solve)


class testZeroIncomeInUnemployment(unittest.TestCase):
    """
    With no income in unemployment, next period's market resources can fall between
    mNrmMin and the first gridpoint of marginal value. It was undefined there, and
    the agents consumed all of market resources near mNrmMin.
    """

    def test_consumption_near_the_limit(self):
        # A preference shock that hardly varies gives IndShockConsumerType's problem
        plain = IndShockConsumerType(
            cycles=20, quiet=True, BoroCnstArt=None, IncUnemp=0.0, Rfree=[1.03]
        )
        plain.solve()
        m = np.array([0.0005, 0.05, 0.2])
        expected = plain.solution[0].cFunc(m)
        self.assertLess(expected[1], 0.04)
        for cls, rates in (
            (PrefShockConsumerType, {"Rfree": [1.03]}),
            (KinkyPrefConsumerType, {"Rboro": 1.03 + 1e-9, "Rsave": 1.03}),
        ):
            with self.subTest(cls.__name__):
                agent = cls(
                    cycles=20,
                    quiet=True,
                    BoroCnstArt=None,
                    IncUnemp=0.0,
                    PrefShkStd=[1e-6],
                    **rates,
                )
                for name in ("CRRA", "DiscFac", "LivPrb", "PermGroFac"):
                    setattr(agent, name, getattr(plain, name))
                agent.aXtraGrid = plain.aXtraGrid
                agent.IncShkDstn = plain.IncShkDstn
                agent.solve()
                solution = agent.solution[0]
                cFunc = solution.cFunc(m, np.ones_like(m))
                np.testing.assert_allclose(cFunc, expected, rtol=1e-3)
                self.assertTrue(np.all(np.isfinite(solution.vPfunc(m))))


class testPrefShockNaturalLimitFromTheInfima(unittest.TestCase):
    """
    The preference shock models' natural borrowing constraint comes from the
    infima of the true shock distributions where they are bounded below away
    from zero, as IndShock's does, at the borrowing rate in KinkyPref, and binds
    on the atoms as an artificial constraint does.
    """

    # HARK's lognormals bounded at three standard deviations of their logs,
    # whatever HARK's default is
    BOUNDED = dict(PermShk_inf=-3.0, PermShk_sup=3.0, TranShk_inf=-3.0, TranShk_sup=3.0)
    UNBOUNDED = dict(
        PermShk_inf=-np.inf, PermShk_sup=np.inf, TranShk_inf=-np.inf, TranShk_sup=np.inf
    )
    UNBOUNDED_PERM = dict(PermShk_inf=-np.inf, PermShk_sup=np.inf)

    @staticmethod
    def rate(agent):
        return (
            agent.Rboro if isinstance(agent, KinkyPrefConsumerType) else agent.Rfree[0]
        )

    def limit(self, agent, shocks):
        perm, tran = shocks
        kappa = agent.PermGroFac[0] * perm / self.rate(agent)
        return -tran * kappa / (1.0 - kappa)

    def test_the_limit_from_the_infima(self):
        for cls in (PrefShockConsumerType, KinkyPrefConsumerType):
            agent = cls(cycles=0, BoroCnstArt=None, **self.BOUNDED)
            agent.solve()
            infima = np.ravel(agent.IncShkDstn[0].limit["infimum"])
            self.assertAlmostEqual(
                agent.solution[0].mNrmMin, self.limit(agent, infima), places=10
            )
            self.assertEqual(agent.solution[0].MPCmax, 1.0)
            # The atoms' own limit allows more borrowing than a draw from the
            # true laws could repay
            atoms = np.min(agent.IncShkDstn[0].atoms, axis=1)
            self.assertLess(self.limit(agent, atoms), agent.solution[0].mNrmMin - 0.2)

    def test_laws_unbounded_below_keep_the_atoms_limit(self):
        # A law unbounded below records an infimum of zero, where the infima would
        # allow no borrowing at all; the atoms' limit stands, with both shocks
        # unbounded and with the permanent shock alone
        for cls in (PrefShockConsumerType, KinkyPrefConsumerType):
            for kwds in (self.UNBOUNDED, self.UNBOUNDED_PERM):
                agent = cls(cycles=0, BoroCnstArt=None, **kwds)
                agent.solve()
                atoms = np.min(agent.IncShkDstn[0].atoms, axis=1)
                self.assertLess(agent.solution[0].mNrmMin, 0.0)
                # The solve stops short of the stationary limit by the solver's
                # tolerance, which the atoms' slower convergence shows
                self.assertAlmostEqual(
                    agent.solution[0].mNrmMin, self.limit(agent, atoms), places=6
                )
