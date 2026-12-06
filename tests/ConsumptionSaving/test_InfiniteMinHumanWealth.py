"""
The infinite horizon natural borrowing constraint where minimum human wealth is
infinite: where the lowest transitory income is positive and PermGroFac times
the permanent shock's lowest value is not below the interest factor. There is no
natural constraint there; the formula -theta k / (1 - k), with k that product
over the interest factor, gave a positive number, which the limiting values read
as a constraint.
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
    # k = 1.10 times the lowest permanent atom, about 0.98, over Rfree = 1
    BASE = dict(cycles=0, PermGroFac=[1.10], Rfree=[1.0], PermShkStd=[0.01], quiet=True)
    # The same, with both shocks bounded at three standard deviations, so that
    # the distributions' infima are bounded below too (k = 1.067 for the infima)
    BOUNDED = dict(
        BASE, PermShk_inf=-3.0, PermShk_sup=3.0, TranShk_inf=-3.0, TranShk_sup=3.0
    )

    def test_an_artificial_constraint_binds(self):
        for kwds in (self.BASE, self.BOUNDED):
            agent = IndShockConsumerType(BoroCnstArt=0.0, **kwds)
            agent.check_conditions()
            self.assertEqual(agent.bilt["MPCmax"], 1.0)
            self.assertEqual(agent.bilt["BoroCnstNat"], -np.inf)
            self.assertNotIn(NO_LIMIT, agent.bilt["conditions_report"])

    def test_no_constraint_at_all(self):
        for kwds in (self.BASE, self.BOUNDED):
            agent = IndShockConsumerType(BoroCnstArt=None, **kwds)
            agent.check_conditions()
            self.assertTrue(np.isnan(agent.bilt["MPCmax"]))
            self.assertEqual(agent.bilt["BoroCnstNat"], -np.inf)
            self.assertIn(NO_LIMIT, agent.bilt["conditions_report"])

    def test_zero_income_in_unemployment(self):
        # Minimum human wealth is zero, not infinite, where unemployment pays
        # nothing, so the natural constraint is zero
        agent = IndShockConsumerType(BoroCnstArt=None, IncUnemp=0.0, **self.BASE)
        agent.check_conditions()
        self.assertEqual(agent.bilt["BoroCnstNat"], 0.0)
        self.assertFalse(np.isnan(agent.bilt["MPCmax"]))

    def test_finite_minimum_human_wealth_unchanged(self):
        agent = IndShockConsumerType(cycles=0, BoroCnstArt=None, quiet=True)
        agent.check_conditions()
        perm, tran = agent.IncShkDstn[0].atoms
        k = np.min(perm) * agent.PermGroFac[0] / agent.Rfree[0]
        self.assertLess(k, 1.0)
        self.assertAlmostEqual(
            agent.bilt["BoroCnstNat"], -np.min(tran) * k / (1.0 - k), places=14
        )
        self.assertLess(agent.bilt["MPCmax"], 1.0)
        self.assertNotIn(NO_LIMIT, agent.bilt["conditions_report"])


class testKinkedR(unittest.TestCase):
    def test_an_artificial_constraint_binds(self):
        # PermGroFac times the permanent shock's lowest value is above Rboro
        agent = KinkedRconsumerType(
            cycles=0,
            PermGroFac=[1.10],
            Rboro=1.05,
            Rsave=1.0,
            PermShkStd=[0.01],
            BoroCnstArt=0.0,
            quiet=True,
        )
        perm = agent.IncShkDstn[0].atoms[0]
        self.assertGreaterEqual(agent.PermGroFac[0] * np.min(perm) / agent.Rboro, 1.0)
        agent.calc_bounding_values()
        self.assertEqual(agent.MPCmax, 1.0)
