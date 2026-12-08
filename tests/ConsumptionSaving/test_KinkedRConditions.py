"""
IndShockConsumerType's limiting values and conditions read one interest factor,
Rfree, and KinkedRconsumerType has two, Rboro and Rsave. It computes none, and
says so; so does KinkyPrefConsumerType, which has the same two.
"""

import unittest

from HARK.ConsumptionSaving.ConsIndShockModel import KinkedRconsumerType
from HARK.ConsumptionSaving.ConsPrefShockModel import KinkyPrefConsumerType


class testKinkedRConditions(unittest.TestCase):
    def test_no_limiting_values(self):
        for agent_type in (KinkedRconsumerType, KinkyPrefConsumerType):
            with self.subTest(agent_type.__name__):
                agent = agent_type(cycles=0, quiet=True)
                with self.assertRaisesRegex(
                    NotImplementedError, agent_type.__name__ + ".*Rboro and Rsave"
                ):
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

    def test_one_reason_in_both_messages(self):
        # calc_limiting_values and the report give the same reason, from one
        # statement of it, naming the type they are about
        for agent_type in (KinkedRconsumerType, KinkyPrefConsumerType):
            with self.subTest(agent_type.__name__):
                agent = agent_type(cycles=0, quiet=True)
                reason = agent.no_conditions_reason.format(name=agent_type.__name__)
                agent.check_conditions()
                self.assertEqual(agent.conditions, {})
                self.assertIn(reason, agent.bilt["conditions_report"])
                with self.assertRaises(NotImplementedError) as raised:
                    agent.calc_limiting_values()
                self.assertIn(reason, str(raised.exception))

    def test_no_report_in_a_finite_horizon(self):
        # As for the other types, a finite horizon model has no conditions and
        # no report, and logs nothing
        agent = KinkedRconsumerType(cycles=1, quiet=False, verbose=3)
        with self.assertNoLogs("HARK", level="DEBUG"):
            agent.check_conditions()
        self.assertEqual(agent.conditions, {})
        self.assertEqual(agent.bilt["conditions_report"], "")
        agent.solve()
        self.assertEqual(agent.bilt["conditions_report"], "")
