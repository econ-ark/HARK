"""
The infinite horizon natural borrowing constraint where minimum human wealth is
infinite: where the lowest transitory income is positive and PermGroFac times
the permanent shock's lowest value is not below the interest factor. There is no
natural constraint there; the formula -theta k / (1 - k), with k that product
over the interest factor, gave a positive number, which the limiting values read
as a constraint. IndShockConsumerType's limiting values take the lowest values
from the distributions' infima where these are finite; with the laws unbounded
below, the transitory infimum is zero, and so is minimum human wealth.
"""

import unittest

import numpy as np

from HARK.ConsumptionSaving.ConsIndShockModel import (
    IndShockConsumerType,
    KinkedRconsumerType,
    calc_boro_const_nat_inf_horizon,
)

NO_LIMIT = "There is no natural borrowing constraint"


class testTheConstraint(unittest.TestCase):
    def test_cases(self):
        self.assertEqual(calc_boro_const_nat_inf_horizon(0.3, 0.97, 1.1), -np.inf)
        self.assertEqual(calc_boro_const_nat_inf_horizon(0.3, 1.0, 1.0), -np.inf)
        # Nothing to repay from where the worst income is zero
        self.assertEqual(calc_boro_const_nat_inf_horizon(0.0, 0.97, 1.1), 0.0)
        k = 0.9 / 1.03
        self.assertAlmostEqual(
            calc_boro_const_nat_inf_horizon(0.3, 0.9, 1.0 / 1.03),
            -0.3 * k / (1.0 - k),
            places=14,
        )


class testIndShock(unittest.TestCase):
    # Both shocks bounded at three standard deviations, so that their infima are
    # positive: k = 1.10 times the permanent infimum, 0.97, over Rfree = 1, is
    # 1.067, and minimum human wealth is infinite
    BOUNDED = dict(
        cycles=0,
        PermGroFac=[1.10],
        Rfree=[1.0],
        PermShkStd=[0.01],
        quiet=True,
        PermShk_inf=-3.0,
        PermShk_sup=3.0,
        TranShk_inf=-3.0,
        TranShk_sup=3.0,
    )

    def test_an_artificial_constraint_binds(self):
        agent = IndShockConsumerType(BoroCnstArt=0.0, **self.BOUNDED)
        agent.check_conditions()
        self.assertEqual(agent.bilt["MPCmax"], 1.0)
        self.assertEqual(agent.bilt["BoroCnstNat"], -np.inf)
        self.assertNotIn(NO_LIMIT, agent.bilt["conditions_report"])

    def test_no_constraint_at_all(self):
        agent = IndShockConsumerType(BoroCnstArt=None, **self.BOUNDED)
        agent.check_conditions()
        self.assertTrue(np.isnan(agent.bilt["MPCmax"]))
        self.assertEqual(agent.bilt["BoroCnstNat"], -np.inf)
        self.assertIn(NO_LIMIT, agent.bilt["conditions_report"])

    def test_zero_lowest_income(self):
        # Minimum human wealth is zero, not infinite, where the lowest income is
        # zero: where unemployment pays nothing, and where the transitory law is
        # unbounded below, with an infimum of zero
        unbounded = dict(self.BOUNDED, TranShk_inf=-np.inf, PermShk_inf=-np.inf)
        for kwds in (dict(self.BOUNDED, IncUnemp=0.0), unbounded):
            agent = IndShockConsumerType(BoroCnstArt=None, **kwds)
            agent.check_conditions()
            self.assertEqual(agent.bilt["BoroCnstNat"], 0.0)
            self.assertFalse(np.isnan(agent.bilt["MPCmax"]))
            self.assertNotIn(NO_LIMIT, agent.bilt["conditions_report"])

    def test_finite_minimum_human_wealth_unchanged(self):
        # The default parameters, with both shocks bounded below: k is below one
        agent = IndShockConsumerType(
            cycles=0,
            BoroCnstArt=None,
            quiet=True,
            PermShk_inf=-3.0,
            PermShk_sup=3.0,
            TranShk_inf=-3.0,
            TranShk_sup=3.0,
        )
        agent.check_conditions()
        perm, tran = np.ravel(agent.IncShkDstn[0].limit["infimum"])
        k = perm * agent.PermGroFac[0] / agent.Rfree[0]
        self.assertLess(k, 1.0)
        self.assertAlmostEqual(
            agent.bilt["BoroCnstNat"], -tran * k / (1.0 - k), places=14
        )
        self.assertFalse(np.isnan(agent.bilt["MPCmax"]))
        self.assertNotIn(NO_LIMIT, agent.bilt["conditions_report"])


class testKinkedR(unittest.TestCase):
    # PermGroFac times the permanent shock's lowest value is above Rboro
    KWDS = dict(
        cycles=0,
        PermGroFac=[1.10],
        Rboro=1.05,
        Rsave=1.0,
        PermShkStd=[0.01],
        quiet=True,
    )

    def test_an_artificial_constraint_binds(self):
        agent = KinkedRconsumerType(BoroCnstArt=0.0, **self.KWDS)
        perm = agent.IncShkDstn[0].atoms[0]
        self.assertGreaterEqual(agent.PermGroFac[0] * np.min(perm) / agent.Rboro, 1.0)
        agent.calc_bounding_values()
        self.assertEqual(agent.MPCmax, 1.0)

    def test_no_constraint_at_all(self):
        # With no artificial constraint either, market resources have no lower
        # limit for the MPC to approach
        agent = KinkedRconsumerType(BoroCnstArt=None, **self.KWDS)
        agent.calc_bounding_values()
        self.assertTrue(np.isnan(agent.MPCmax))
