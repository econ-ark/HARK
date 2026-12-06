"""
IndShockConsumerType's limiting values and conditions read one interest factor,
Rfree, and KinkedRconsumerType has two, Rboro and Rsave. It computes none, and
says so.
"""

import unittest

from HARK.ConsumptionSaving.ConsIndShockModel import KinkedRconsumerType


class testKinkedRConditions(unittest.TestCase):
    def test_no_limiting_values(self):
        agent = KinkedRconsumerType(cycles=0, quiet=True)
        with self.assertRaisesRegex(NotImplementedError, "Rboro and Rsave"):
            agent.calc_limiting_values()

    def test_the_report_says_why_there_are_no_conditions(self):
        agent = KinkedRconsumerType(cycles=0, quiet=True)
        agent.solve()
        self.assertEqual(agent.conditions, {})
        self.assertIn(
            "No conditions report was produced", agent.bilt["conditions_report"]
        )
        # verbose defaults to the agent's own, as for the other types
        agent.check_conditions()
        self.assertEqual(agent.conditions, {})
