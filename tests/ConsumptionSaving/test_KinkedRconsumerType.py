import pickle
import unittest
from copy import deepcopy

import numpy as np

from HARK.ConsumptionSaving.ConsIndShockModel import (
    IndShockConsumerType,
    KinkedRconsumerType,
)
from tests import HARK_PRECISION


class testKinkedRConsumerType(unittest.TestCase):
    def test_liquidity_constraint(self):
        KinkyExample = KinkedRconsumerType(cycles=0)

        # The consumer cannot borrow more than 0.4
        # times their permanent income
        KinkyExample.BoroCnstArt = -0.4

        # Solve the consumer's problem
        KinkyExample.solve()

        self.assertAlmostEqual(
            KinkyExample.solution[0].cFunc(1).tolist(), 0.96135, places=HARK_PRECISION
        )

        self.assertAlmostEqual(
            KinkyExample.solution[0].cFunc(4).tolist(), 1.34204, places=HARK_PRECISION
        )

        KinkyExample.BoroCnstArt = -0.2
        KinkyExample.solve()

        self.assertAlmostEqual(
            KinkyExample.solution[0].cFunc(1).tolist(), 0.93424, places=HARK_PRECISION
        )

        self.assertAlmostEqual(
            KinkyExample.solution[0].cFunc(4).tolist(), 1.33858, places=HARK_PRECISION
        )

    def test_cubic_and_vFunc(self):
        CubicExample = KinkedRconsumerType(cycles=0, vFuncBool=True, CubicBool=True)
        CubicExample.solve()
        cFunc = CubicExample.solution[0].cFunc
        vFunc = CubicExample.solution[0].vFunc

        m = 3.0
        # 1.25551 until the natural constraint came from the shock laws' infima
        self.assertAlmostEqual(cFunc(m), 1.25420, places=HARK_PRECISION)
        # -15.3711 until the kink segment was fixed to lie on the 45-degree line (its
        # dip below cash-on-hand reached the fixed point), then -15.37090; -15.38487
        # since HARK's default income shocks are the truncated lognormal;
        # -15.38712 since the natural constraint comes from the laws' infima.
        self.assertAlmostEqual(vFunc(m), -15.39614, places=HARK_PRECISION)

    def test_cubic_kink_segment_is_the_45_degree_line(self):
        """Between the two zero-asset points the unconstrained consumption function is c = m
        (end-of-period assets stay at zero): slope one inside the segment, the borrowing- and
        saving-side MPCs just outside it; and the patch survives deepcopy and pickling."""
        for BoroCnstArt in (None, 0.0):
            agent = KinkedRconsumerType(cycles=0, CubicBool=True)
            if BoroCnstArt is not None:
                agent.BoroCnstArt = BoroCnstArt
            agent.solve()
            cFunc = agent.solution[0].cFunc
            unc = cFunc.functions[0]
            on_line = np.flatnonzero(np.abs(unc.y_list - unc.x_list) < 1e-9)
            self.assertEqual(on_line.size, 2)
            m_lo, m_hi = unc.x_list[on_line]
            m = np.linspace(m_lo, m_hi, 101)
            for f in (cFunc, deepcopy(cFunc), pickle.loads(pickle.dumps(cFunc))):
                np.testing.assert_allclose(f(m), m, rtol=0, atol=1e-12)
                np.testing.assert_allclose(
                    f.derivative(m[1:-1]), 1.0, rtol=0, atol=1e-10
                )
            eps = 1e-6 * (m_hi - m_lo)
            self.assertLess(
                unc.derivative(m_hi + eps), 0.99
            )  # the saving-side MPC above the kink
            self.assertLess(
                unc.derivative(m_lo - eps), 0.99
            )  # the borrowing-side MPC below it

    def test_calc_bounding_values(self):
        # Without an artificial constraint the natural one binds, so the
        # bounding MPC is the solver's limiting MPC at the natural limit: one,
        # with the default laws, whose worst event has no probability
        KinkyExample = KinkedRconsumerType(cycles=0, BoroCnstArt=None)
        KinkyExample.solve()
        KinkyExample.calc_bounding_values()
        self.assertEqual(KinkyExample.MPCmax, 1.0)
        self.assertAlmostEqual(
            KinkyExample.MPCmax,
            KinkyExample.solution[0].MPCmax,
            places=HARK_PRECISION,
        )

        # An artificial constraint above the natural one binds instead.
        KinkyExample.BoroCnstArt = 0.0
        KinkyExample.calc_bounding_values()
        self.assertEqual(KinkyExample.MPCmax, 1.0)

    def test_calc_bounding_values_closed_forms(self):
        # BufferStockTheory's limiting MPCs, written out for these parameters and
        # HARK's default laws, bounded at three standard deviations: the worst
        # event, unemployment with the permanent shock at its infimum, has no
        # probability, so MPCmax is one, at any number of nodes. MPCmin and hNrm
        # hold at any number of nodes that keeps the mean.
        params = {
            "cycles": 0,
            "CRRA": 2.0,
            "DiscFac": 0.96,
            "LivPrb": [0.98],
            "Rboro": 1.20,
            "Rsave": 1.02,
            "PermGroFac": [1.01],
            "UnempPrb": 0.05,
            "IncUnemp": 0.3,
            "PermShkCount": 7,
            "TranShkCount": 7,
            "BoroCnstArt": None,
        }
        thorn_save = (1.02 * 0.96 * 0.98) ** 0.5 / 1.02
        mpc_max = 1.0  # the worst event's probability is zero
        mpc_min = 1.0 - thorn_save  # 0.0396079
        h_nrm = (1.01 / 1.02) / (1.0 - 1.01 / 1.02)  # 101.0

        agent = KinkedRconsumerType(**params)
        agent.calc_bounding_values()
        self.assertAlmostEqual(agent.MPCmax, mpc_max, places=10)
        self.assertAlmostEqual(agent.MPCmin, mpc_min, places=10)
        self.assertAlmostEqual(agent.hNrm, h_nrm, places=8)

        # An artificial constraint below the natural limit never binds, so the
        # bound is the natural limit's MPCmax.
        agent.BoroCnstArt = -5.0
        agent.calc_bounding_values()
        self.assertAlmostEqual(agent.MPCmax, mpc_max, places=10)

    def test_default(self):
        BoopType = KinkedRconsumerType()
        BasicType = KinkedRconsumerType(Rboro=BoopType.Rsave)
        BasicType.solve()


class testKinkedRNaturalLimitFromTheInfima(unittest.TestCase):
    """
    KinkedR's natural borrowing constraint comes from the infima of the true
    shock distributions, at the borrowing rate, where they are bounded below away
    from zero, as IndShock's does, and binds on the atoms as an artificial
    constraint does.
    """

    # HARK's lognormals bounded at three standard deviations of their logs,
    # whatever HARK's default is
    BOUNDED = dict(PermShk_inf=-3.0, PermShk_sup=3.0, TranShk_inf=-3.0, TranShk_sup=3.0)

    def test_the_limit_at_the_borrowing_rate(self):
        agent = KinkedRconsumerType(cycles=0, BoroCnstArt=None, **self.BOUNDED)
        agent.solve()
        perm_inf, tran_inf = np.ravel(agent.IncShkDstn[0].limit["infimum"])
        kappa = agent.PermGroFac[0] * perm_inf / agent.Rboro
        self.assertAlmostEqual(
            agent.solution[0].mNrmMin, -tran_inf * kappa / (1.0 - kappa), places=10
        )
        self.assertEqual(agent.solution[0].MPCmax, 1.0)
        # The atoms' own limit allows more borrowing than a draw from the true
        # laws could repay
        perm_min, tran_min = np.min(agent.IncShkDstn[0].atoms, axis=1)
        kappa = agent.PermGroFac[0] * perm_min / agent.Rboro
        atoms_limit = -tran_min * kappa / (1.0 - kappa)
        self.assertLess(atoms_limit, agent.solution[0].mNrmMin - 0.2)

    def test_bounding_values_from_the_infima(self):
        # calc_bounding_values takes the worst income where the solver takes its
        # natural constraint: from the infima, where the distributions are
        # bounded below. Its MPCmax is then the solution's, and the same at every
        # number of permanent shocks: one where no point mass sits at the
        # infimum, so that the worst income has probability zero, and with a
        # point mass of PermShkMinPrb there, 1 - (UnempPrb PermShkMinPrb)**(1/CRRA)
        # times the return patience factor at Rboro
        for count in (7, 25):
            for prb in (None, 0.02):
                with self.subTest(PermShkCount=count, PermShkMinPrb=prb):
                    agent = KinkedRconsumerType(
                        cycles=0,
                        BoroCnstArt=None,
                        PermShkCount=count,
                        PermShkMinPrb=prb,
                        **self.BOUNDED,
                    )
                    agent.solve()
                    agent.calc_bounding_values()
                    if prb is None:
                        mpc_max = 1.0
                    else:
                        R = agent.Rboro
                        thorn = (R * agent.DiscFac * agent.LivPrb[0]) ** (
                            1.0 / agent.CRRA
                        ) / R
                        worst = agent.UnempPrb * prb
                        mpc_max = 1.0 - worst ** (1.0 / agent.CRRA) * thorn
                    self.assertAlmostEqual(agent.MPCmax, mpc_max, places=12)
                    self.assertAlmostEqual(agent.solution[0].MPCmax, mpc_max, places=6)

    def test_equal_rates_take_the_indshock_solver(self):
        m = np.linspace(0.0, 10.0, 201)
        kinky = KinkedRconsumerType(cycles=1, Rboro=1.03, Rsave=1.03, BoroCnstArt=None)
        kinky.solve()
        plain = IndShockConsumerType(cycles=1, Rfree=[1.03], BoroCnstArt=None)
        plain.solve()
        self.assertEqual(kinky.solution[0].mNrmMin, plain.solution[0].mNrmMin)
        np.testing.assert_allclose(
            kinky.solution[0].cFunc(m), plain.solution[0].cFunc(m), rtol=1e-12
        )

    def test_laws_unbounded_below_allow_no_borrowing(self):
        # A permanent shock unbounded below records an infimum of zero, and the
        # limit from the laws allows no borrowing, while the atoms' own limit, at
        # the borrowing rate, would allow some. With both shocks unbounded the
        # limit is zero too, which the employed-floor check takes as an artificial
        # constraint of zero (testEmployedFloor).
        unbounded_perm = dict(PermShk_inf=-np.inf, PermShk_sup=np.inf)
        agent = KinkedRconsumerType(cycles=0, BoroCnstArt=None, **unbounded_perm)
        agent.solve()
        self.assertEqual(agent.solution[0].mNrmMin, 0.0)
        self.assertEqual(agent.solution[0].MPCmax, 1.0)
        perm_min, tran_min = np.min(agent.IncShkDstn[0].atoms, axis=1)
        kappa = agent.PermGroFac[0] * perm_min / agent.Rboro
        self.assertLess(-tran_min * kappa / (1.0 - kappa), 0.0)
