"""
This file implements unit tests for core HARK functionality.
"""

import unittest

# HARK exports a callable named `warnings`, which shadows the stdlib module
# at this module's scope, so the standard library is bound under an alias.
import warnings as std_warnings

import numpy as np
import pytest
from copy import deepcopy

from HARK.ConsumptionSaving.ConsIndShockModel import (
    IndShockConsumerType,
    init_idiosyncratic_shocks,
)
from HARK.ConsumptionSaving.TractableBufferStockModel import TractableConsumerType
from HARK.core import (
    AgentPopulation,
    AgentType,
    Market,
    Parameters,
    distribute_params,
)
from HARK import (
    disable_logging,
    enable_logging,
    warnings,
    quiet,
    verbose,
)
from HARK.distributions import Uniform
from HARK.metric import MetricObject, distance_metric
from xarray import DataArray


class test_logging(unittest.TestCase):
    def test_funcs(self):
        disable_logging()
        enable_logging()
        warnings()
        quiet()
        verbose()


class test_distance_metric(unittest.TestCase):
    def setUp(self):
        self.list_a = [1.0, 2.1, 3]
        self.list_b = [3.1, 4, -1.4]
        self.list_c = [8.6, 9]
        self.obj_a = MetricObject()
        self.obj_b = MetricObject()
        self.obj_c = MetricObject()
        self.dict_a = {"a": 1, "b": 2}
        self.dict_b = {"a": 3, "b": 4}
        self.dict_c = {"a": 5, "f": 6}

    def test_list(self):
        # same length
        self.assertEqual(distance_metric(self.list_a, self.list_b), 4.4)
        # different length
        self.assertEqual(distance_metric(self.list_b, self.list_c), 1.0)
        # sanity check, same objects
        self.assertEqual(distance_metric(self.list_b, self.list_b), 0.0)

    def test_array(self):
        # same length
        self.assertEqual(
            distance_metric(np.array(self.list_a), np.array(self.list_b)), 4.4
        )
        # different length
        self.assertEqual(
            distance_metric(np.array(self.list_a), np.array(self.list_c)),
            1.0,
        )
        # different dimensions
        self.assertEqual(
            distance_metric(np.array(self.list_a).reshape(1, 3), np.array(self.list_b)),
            10000.0,
        )
        # sanity check, same objects
        self.assertEqual(
            distance_metric(np.array(self.list_b), np.array(self.list_b)), 0.0
        )

    def test_dict(self):
        # Same keys (max of diffs across keys)
        self.assertEqual(distance_metric(self.dict_a, self.dict_b), 2.0)
        # Different keys
        self.assertEqual(distance_metric(self.dict_a, self.dict_c), 1000.0)

    def test_hark_object_distance(self):
        self.obj_a.distance_criteria = ["var_1", "var_2", "var_3"]
        self.obj_b.distance_criteria = ["var_1", "var_2", "var_3"]
        self.obj_c.distance_criteria = ["var_5"]
        # if attributes don't exist or don't match
        self.assertEqual(distance_metric(self.obj_a, self.obj_b), 1000.0)
        self.assertEqual(distance_metric(self.obj_a, self.obj_c), 1000.0)
        # add single numbers to attributes
        self.obj_a.var_1, self.obj_a.var_2, self.obj_a.var_3 = 0.1, 1, 2.1
        self.obj_b.var_1, self.obj_b.var_2, self.obj_b.var_3 = 1.8, -1, 0.1
        self.assertEqual(distance_metric(self.obj_a, self.obj_b), 2.0)

        # sanity check - same objects
        self.assertEqual(distance_metric(self.obj_a, self.obj_a), 0.0)

    def test_incompatible(self):
        f = lambda x: x + 5.0
        self.assertAlmostEqual(distance_metric(self.obj_a, f), 1000.0)
        A = AgentType()
        self.assertAlmostEqual(distance_metric(self.obj_a, A), 1000.0)


class test_MetricObject(unittest.TestCase):
    def setUp(self):
        # similar test to distance_metric
        self.obj_a = MetricObject()
        self.obj_b = MetricObject()
        self.obj_c = MetricObject()

    def test_distance(self):
        self.obj_a.distance_criteria = ["var_1", "var_2", "var_3"]
        self.obj_b.distance_criteria = ["var_1", "var_2", "var_3"]
        self.obj_c.distance_criteria = ["var_5"]
        self.obj_a.var_1, self.obj_a.var_2, self.obj_a.var_3 = [0.1], [1, 2], [2.1]
        self.obj_b.var_1, self.obj_b.var_2, self.obj_b.var_3 = [1.8], [0, 0.1], [1.1]
        self.assertEqual(self.obj_a.distance(self.obj_b), 1.9)
        # change the length of a attribute list
        self.obj_b.var_1, self.obj_b.var_2, self.obj_b.var_3 = [1.8], [0, 0, 0.1], [1.1]
        self.assertEqual(self.obj_a.distance(self.obj_b), 1.7)
        # sanity check
        self.assertEqual(self.obj_b.distance(self.obj_b), 0.0)


class test_AgentType(unittest.TestCase):
    def setUp(self):
        self.agent = AgentType(cycles=1)

    def test_solve(self):
        self.agent.time_vary = ["vary_1"]
        self.agent.time_inv = ["inv_1"]
        self.agent.vary_1 = [1.1, 1.2, 1.3, 1.4]
        self.agent.inv_1 = 1.05
        self.agent.T_cycle = 4
        # to test the superclass we create a dummy solve_one_period function
        # for our agent, which doesn't do anything, instead of using a NullFunc
        self.agent.solve_one_period = lambda vary_1: MetricObject()
        self.agent.solve()
        self.assertEqual(len(self.agent.solution), 4)
        self.assertTrue(isinstance(self.agent.solution[0], MetricObject))

    def test_describe(self):
        self.assertTrue("Parameters" in self.agent.describe())

    def test___eq__(self):
        agent2 = AgentType(cycles=1)
        agent3 = AgentType(cycels=2)

        self.assertEqual(self.agent, agent2)
        self.assertNotEqual(self.agent, agent3)

    def test_prologue_blanks_states_with_nan(self):
        # The prologue clears every ndarray state so the period's own code
        # must write it. Blanking with np.empty made a state nothing wrote
        # hold the freed buffer's contents -- usually the previous period's
        # values, so the gap read as plausible data. nan makes it visible.
        agent = IndShockConsumerType(AgentCount=50, T_sim=5)
        agent.solve()
        agent.initialize_sim()
        agent._sim_period_prologue()

        blanked = [
            var for var, val in agent.state_now.items() if isinstance(val, np.ndarray)
        ]
        self.assertTrue(blanked)
        for var in blanked:
            self.assertTrue(
                np.all(np.isnan(agent.state_now[var])),
                f"state_now[{var!r}] was not blanked to nan",
            )

    def test_del_from_X(self):
        MyType = IndShockConsumerType()
        MyType.del_from_time_inv("DiscFac")
        MyType.del_from_time_vary("Rfree")
        out = MyType.get_parameter("CRRA")
        self.assertAlmostEqual(out, MyType.CRRA)

    def test_sim_failures(self):
        MyType = IndShockConsumerType()
        MyType.solve()
        self.assertRaises(Exception, MyType.initialize_sim)
        MyType.T_sim = -10
        self.assertRaises(Exception, MyType.initialize_sim)
        self.assertRaises(Exception, MyType.simulate)

        MyType.assign_parameters(T_sim=10)
        MyType.initialize_sim()
        MyType.del_param("T_sim")
        self.assertRaises(Exception, MyType.simulate)

        MyType.assign_parameters(T_sim=10)
        MyType.initialize_sim()
        self.assertRaises(Exception, MyType.simulate, 20)


class test_distribute_params(unittest.TestCase):
    def setUp(self):
        self.agent = AgentType(cycles=1, AgentCount=3)

    def test_distribute_params(self):
        dist = Uniform(bot=0.9, top=0.94)

        self.agents = distribute_params(self.agent, "DiscFac", 3, dist)

        self.assertTrue(all(["DiscFac" in agent.parameters for agent in self.agents]))
        self.assertTrue(
            all(
                [
                    self.agents[i].parameters["DiscFac"]
                    == dist.discretize(3, method="equiprobable").atoms[0, i]
                    for i in range(3)
                ]
            )
        )
        self.assertEqual(self.agents[0].parameters["AgentCount"], 1)


class test_agent_population(unittest.TestCase):
    def setUp(self):
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = Uniform(2.0, 10)
        params["DiscFac"] = Uniform(0.9, 0.99)

        self.agent_pop = AgentPopulation(IndShockConsumerType, params)

    def test_distributed_params(self):
        self.assertTrue("CRRA" in self.agent_pop.distributed_params)
        self.assertTrue("DiscFac" in self.agent_pop.distributed_params)

    def test_approx_agents(self):
        self.agent_pop.approx_distributions(
            {
                "CRRA": {"N": 3, "method": "equiprobable"},
                "DiscFac": {"N": 4, "method": "equiprobable"},
            }
        )

        self.assertTrue("CRRA" in self.agent_pop.continuous_distributions)
        self.assertTrue("DiscFac" in self.agent_pop.continuous_distributions)
        self.assertTrue("CRRA" in self.agent_pop.discrete_distributions)
        self.assertTrue("DiscFac" in self.agent_pop.discrete_distributions)

        self.assertEqual(self.agent_pop.agent_type_count, 12)

    def test_create_agents(self):
        self.agent_pop.approx_distributions(
            {
                "CRRA": {"N": 3, "method": "equiprobable"},
                "DiscFac": {"N": 4, "method": "equiprobable"},
            }
        )
        self.agent_pop.create_distributed_agents()

        self.assertEqual(len(self.agent_pop.agents), 12)


class test_agent_population_comprehensive(unittest.TestCase):
    """Comprehensive tests for AgentPopulation class."""

    def setUp(self):
        """Set up test fixtures with various parameter configurations."""
        # Basic parameters with distributions
        self.params_with_dist = init_idiosyncratic_shocks.copy()
        self.params_with_dist["CRRA"] = Uniform(2.0, 10)
        self.params_with_dist["DiscFac"] = Uniform(0.9, 0.99)

        # Parameters with DataArray (ex-ante heterogeneous agents)
        # Use xarray.DataArray with 'agent' dimension for distributed parameters
        from xarray import DataArray

        self.params_with_lists = init_idiosyncratic_shocks.copy()
        self.params_with_lists["CRRA"] = DataArray([2.0, 4.0, 6.0], dims=("agent",))
        self.params_with_lists["DiscFac"] = DataArray(
            [0.95, 0.96, 0.97], dims=("agent",)
        )

        # Parameters with time-varying lists
        self.params_time_varying = init_idiosyncratic_shocks.copy()
        self.params_time_varying["LivPrb"] = [[0.95, 0.96, 0.97], [0.96, 0.97, 0.98]]

        # Homogeneous parameters (scalars only)
        self.params_homogeneous = init_idiosyncratic_shocks.copy()

    def test_initialization_with_distributions(self):
        """Test AgentPopulation initialization with Distribution parameters."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_with_dist)
        self.assertEqual(agent_pop.agent_type, IndShockConsumerType)
        self.assertEqual(agent_pop.seed, 0)
        self.assertIsNotNone(agent_pop.time_var)
        self.assertIsNotNone(agent_pop.time_inv)
        self.assertEqual(len(agent_pop.distributed_params), 2)

    def test_initialization_with_lists(self):
        """Test AgentPopulation initialization with list parameters."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_with_lists)
        self.assertEqual(agent_pop.agent_type_count, 3)
        self.assertIn("CRRA", agent_pop.distributed_params)
        self.assertIn("DiscFac", agent_pop.distributed_params)

    def test_initialization_homogeneous(self):
        """Test AgentPopulation with homogeneous (scalar) parameters."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_homogeneous)
        self.assertEqual(agent_pop.agent_type_count, 1)
        self.assertEqual(len(agent_pop.distributed_params), 0)

    def test_infer_counts_with_lists(self):
        """Test inference of agent_type_count from list parameters."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_with_lists)
        self.assertEqual(agent_pop.agent_type_count, 3)

    def test_infer_counts_time_varying(self):
        """Test inference of term_age from time-varying parameters."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_time_varying)
        self.assertEqual(agent_pop.agent_type_count, 2)
        self.assertEqual(agent_pop.term_age, 3)

    def test_approx_distributions_creates_discrete(self):
        """Test that approx_distributions creates discrete distributions."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_with_dist)
        agent_pop.approx_distributions(
            {
                "CRRA": {"N": 3, "method": "equiprobable"},
                "DiscFac": {"N": 4, "method": "equiprobable"},
            }
        )
        self.assertEqual(len(agent_pop.continuous_distributions), 2)
        self.assertEqual(len(agent_pop.discrete_distributions), 2)
        self.assertEqual(agent_pop.agent_type_count, 12)

    def test_approx_distributions_updates_parameters(self):
        """Test that approx_distributions updates the parameters dict."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_with_dist)
        agent_pop.approx_distributions(
            {
                "CRRA": {"N": 3, "method": "equiprobable"},
                "DiscFac": {"N": 4, "method": "equiprobable"},
            }
        )
        from xarray import DataArray

        self.assertIsInstance(agent_pop.parameters["CRRA"], DataArray)
        self.assertIsInstance(agent_pop.parameters["DiscFac"], DataArray)

    def test_parse_parameters(self):
        """Test parameter parsing for distributed agents."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_with_lists)
        agent_pop.create_distributed_agents()
        # After creating agents, check that they received correct CRRA values
        self.assertEqual(len(agent_pop.agents), 3)
        # Check that CRRA values are correctly assigned to each agent
        self.assertEqual(agent_pop.agents[0].CRRA, 2.0)
        self.assertEqual(agent_pop.agents[1].CRRA, 4.0)
        self.assertEqual(agent_pop.agents[2].CRRA, 6.0)

    def test_create_distributed_agents_count(self):
        """Test that create_distributed_agents creates correct number of agents."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_with_lists)
        agent_pop.create_distributed_agents()
        self.assertEqual(len(agent_pop.agents), 3)

    def test_create_distributed_agents_types(self):
        """Test that created agents are of correct type."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_with_lists)
        agent_pop.create_distributed_agents()
        for agent in agent_pop.agents:
            self.assertIsInstance(agent, IndShockConsumerType)

    def test_create_distributed_agents_parameters(self):
        """Test that agents receive correct parameters."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_with_lists)
        agent_pop.create_distributed_agents()
        self.assertEqual(agent_pop.agents[0].CRRA, 2.0)
        self.assertEqual(agent_pop.agents[1].CRRA, 4.0)
        self.assertEqual(agent_pop.agents[2].CRRA, 6.0)

    def test_create_distributed_agents_seeds(self):
        """Test that agents receive different random seeds."""
        agent_pop = AgentPopulation(
            IndShockConsumerType, self.params_with_lists, seed=42
        )
        agent_pop.create_distributed_agents()
        seeds = [agent.seed for agent in agent_pop.agents]
        # All seeds should be different
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_create_database(self):
        """Test creation of agent database."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_with_lists)
        agent_pop.create_distributed_agents()
        agent_pop.create_database()
        import pandas as pd

        self.assertIsInstance(agent_pop.agent_database, pd.DataFrame)
        self.assertEqual(len(agent_pop.agent_database), 3)
        self.assertIn("agents", agent_pop.agent_database.columns)
        self.assertIn("CRRA", agent_pop.agent_database.columns)

    def test_solve(self):
        """Test that solve method works on all agents."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_with_lists)
        agent_pop.create_distributed_agents()
        agent_pop.solve()
        # Check that all agents have solutions
        for agent in agent_pop.agents:
            self.assertTrue(hasattr(agent, "solution"))
            self.assertIsNotNone(agent.solution)

    def test_unpack_solutions(self):
        """Test unpacking solutions from agents."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_with_lists)
        agent_pop.create_distributed_agents()
        agent_pop.solve()
        agent_pop.unpack_solutions()
        self.assertEqual(len(agent_pop.solution), 3)
        for solution in agent_pop.solution:
            self.assertIsNotNone(solution)

    def test_initialize_sim(self):
        """Test initialization of simulation for all agents."""
        # Add simulation parameters
        params = self.params_with_lists.copy()
        params["T_sim"] = 100
        params["AgentCount"] = 10
        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()
        agent_pop.solve()
        agent_pop.initialize_sim()
        # Check that all agents have t_sim initialized
        for agent in agent_pop.agents:
            self.assertTrue(hasattr(agent, "t_sim"))
            self.assertEqual(agent.t_sim, 0)

    def test_simulate(self):
        """Test simulation of agent population."""
        # Add simulation parameters
        params = self.params_with_lists.copy()
        params["T_sim"] = 100
        params["AgentCount"] = 10
        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()
        agent_pop.solve()
        agent_pop.initialize_sim()
        agent_pop.simulate()
        # Check that simulation advanced time
        for agent in agent_pop.agents:
            self.assertTrue(agent.t_sim > 0)

    def test_iteration(self):
        """Test iteration over agents in population."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_with_lists)
        agent_pop.create_distributed_agents()
        count = 0
        for agent in agent_pop:
            self.assertIsInstance(agent, IndShockConsumerType)
            count += 1
        self.assertEqual(count, 3)

    def test_indexing(self):
        """Test indexing into agent population."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_with_lists)
        agent_pop.create_distributed_agents()
        first_agent = agent_pop[0]
        self.assertIsInstance(first_agent, IndShockConsumerType)
        self.assertEqual(first_agent.CRRA, 2.0)

    def test_negative_indexing(self):
        """Test negative indexing into agent population."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_with_lists)
        agent_pop.create_distributed_agents()
        last_agent = agent_pop[-1]
        self.assertIsInstance(last_agent, IndShockConsumerType)
        self.assertEqual(last_agent.CRRA, 6.0)

    def test_seed_reproducibility(self):
        """Test that same seed produces reproducible agent populations."""
        agent_pop1 = AgentPopulation(
            IndShockConsumerType, self.params_with_lists, seed=42
        )
        agent_pop1.create_distributed_agents()

        agent_pop2 = AgentPopulation(
            IndShockConsumerType, self.params_with_lists, seed=42
        )
        agent_pop2.create_distributed_agents()

        # Seeds should be the same for corresponding agents
        for i in range(3):
            self.assertEqual(agent_pop1.agents[i].seed, agent_pop2.agents[i].seed)

    def test_different_seeds(self):
        """Test that different seeds produce different agent populations."""
        agent_pop1 = AgentPopulation(
            IndShockConsumerType, self.params_with_lists, seed=42
        )
        agent_pop1.create_distributed_agents()

        agent_pop2 = AgentPopulation(
            IndShockConsumerType, self.params_with_lists, seed=24
        )
        agent_pop2.create_distributed_agents()

        # Seeds should be different for corresponding agents
        seeds_match = sum(
            agent_pop1.agents[i].seed == agent_pop2.agents[i].seed for i in range(3)
        )
        self.assertLess(seeds_match, 3)  # At most some might match by chance

    def test_time_vary_and_time_inv_preserved(self):
        """Test that time_vary and time_inv attributes are preserved."""
        agent_pop = AgentPopulation(IndShockConsumerType, self.params_with_lists)
        dummy_agent = IndShockConsumerType()
        self.assertEqual(agent_pop.time_var, dummy_agent.time_vary)
        self.assertEqual(agent_pop.time_inv, dummy_agent.time_inv)


@pytest.fixture
def sample_params():
    return Parameters(a=1, b=[2, 3, 4], c=5.0, d=[6.0, 7.0, 8.0], T_cycle=3)


class TestParameters:
    def test_initialization(self, sample_params):
        assert sample_params._length == 3
        assert sample_params._invariant_params == {"a", "c"}
        assert sample_params._varying_params == {"b", "d"}
        assert sample_params._parameters["T_cycle"] == 3

    def test_getitem(self, sample_params):
        assert sample_params["a"] == 1
        assert sample_params["b"] == [2, 3, 4]
        assert sample_params[0]["b"] == 2
        assert sample_params[1]["d"] == 7.0

    def test_setitem(self, sample_params):
        sample_params["e"] = 9
        assert sample_params["e"] == 9
        assert "e" in sample_params._invariant_params

        sample_params["f"] = [10, 11, 12]
        assert sample_params["f"] == [10, 11, 12]
        assert "f" in sample_params._varying_params

    def test_get(self, sample_params):
        assert sample_params.get("a") == 1
        assert sample_params.get("z", 100) == 100

    def test_set_many(self, sample_params):
        sample_params.set_many(g=13, h=[14, 15, 16])
        assert sample_params["g"] == 13
        assert sample_params["h"] == [14, 15, 16]

    def test_is_time_varying(self, sample_params):
        assert sample_params.is_time_varying("b") is True
        assert sample_params.is_time_varying("a") is False

    def test_to_dict(self, sample_params):
        params_dict = sample_params.to_dict()
        assert isinstance(params_dict, dict)
        assert params_dict["a"] == 1
        assert params_dict["b"] == [2, 3, 4]

    def test_update(self, sample_params):
        new_params = Parameters(a=100, e=200)
        sample_params.update(new_params)
        assert sample_params["a"] == 100
        assert sample_params["e"] == 200

    @pytest.mark.parametrize("invalid_key", [1, 2.0, None, []])
    def test_setitem_invalid_key(self, sample_params, invalid_key):
        with pytest.raises(ValueError):
            sample_params[invalid_key] = 42

    def test_setitem_invalid_value_length(self, sample_params):
        with pytest.raises(ValueError):
            sample_params["invalid"] = [1, 2]  # Should be length 1 or 3

    def test_iter(self, sample_params):
        """Test iteration over parameter names."""
        param_names = list(sample_params)
        assert "a" in param_names
        assert "b" in param_names
        assert "c" in param_names
        assert "d" in param_names
        assert "T_cycle" in param_names

    def test_len(self, sample_params):
        """Test length returns number of parameters."""
        assert len(sample_params) == 5  # a, b, c, d, T_cycle

    def test_keys(self, sample_params):
        """Test keys() method returns parameter names."""
        keys = list(sample_params.keys())
        assert "a" in keys
        assert "b" in keys
        assert "c" in keys
        assert "d" in keys
        assert "T_cycle" in keys

    def test_values(self, sample_params):
        """Test values() method returns parameter values."""
        values = list(sample_params.values())
        assert 1 in values
        assert [2, 3, 4] in values
        assert 5.0 in values
        assert [6.0, 7.0, 8.0] in values
        assert 3 in values

    def test_items(self, sample_params):
        """Test items() method returns (name, value) pairs."""
        items = dict(sample_params.items())
        assert items["a"] == 1
        assert items["b"] == [2, 3, 4]
        assert items["c"] == 5.0
        assert items["d"] == [6.0, 7.0, 8.0]
        assert items["T_cycle"] == 3

    def test_repr(self, sample_params):
        """Test __repr__ returns detailed string representation."""
        repr_str = repr(sample_params)
        assert "Parameters" in repr_str
        assert "_length=3" in repr_str
        assert "_invariant_params" in repr_str
        assert "_varying_params" in repr_str

    def test_str(self, sample_params):
        """Test __str__ returns simple string representation."""
        str_repr = str(sample_params)
        assert "Parameters" in str_repr

    def test_getattr(self, sample_params):
        """Test attribute-style access to parameters."""
        assert sample_params.a == 1
        assert sample_params.b == [2, 3, 4]
        assert sample_params.c == 5.0
        assert sample_params.d == [6.0, 7.0, 8.0]

    def test_getattr_nonexistent(self, sample_params):
        """Test attribute-style access raises AttributeError for non-existent parameters."""
        with pytest.raises(AttributeError):
            _ = sample_params.nonexistent_param

    def test_setattr(self, sample_params):
        """Test attribute-style setting of parameters."""
        sample_params.new_param = 42
        assert sample_params["new_param"] == 42
        assert "new_param" in sample_params._invariant_params

        sample_params.new_varying = [1, 2, 3]
        assert sample_params["new_varying"] == [1, 2, 3]
        assert "new_varying" in sample_params._varying_params

    def test_contains(self, sample_params):
        """Test membership testing with 'in' operator."""
        assert "a" in sample_params
        assert "b" in sample_params
        assert "nonexistent" not in sample_params

    def test_copy(self, sample_params):
        """Test deep copy functionality."""
        copied_params = sample_params.copy()

        # Check that it's a different object
        assert copied_params is not sample_params
        assert copied_params._parameters is not sample_params._parameters

        # Check that values are equal
        assert copied_params["a"] == sample_params["a"]
        assert copied_params["b"] == sample_params["b"]

        # Check that modifying copy doesn't affect original
        copied_params["a"] = 999
        assert sample_params["a"] == 1
        assert copied_params["a"] == 999

    def test_add_to_time_vary(self, sample_params):
        """Test adding parameters to time-varying set."""
        # Initially 'a' is time-invariant
        assert not sample_params.is_time_varying("a")

        # Add to time-varying
        sample_params.add_to_time_vary("a")
        assert sample_params.is_time_varying("a")
        assert "a" not in sample_params._invariant_params

    def test_add_to_time_vary_nonexistent(self, sample_params):
        """Test adding non-existent parameter to time-varying set issues warning."""
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            sample_params.add_to_time_vary("nonexistent")
            assert len(w) == 1
            assert "does not exist" in str(w[0].message)

    def test_add_to_time_inv(self, sample_params):
        """Test adding parameters to time-invariant set."""
        # Initially 'b' is time-varying
        assert sample_params.is_time_varying("b")

        # Add to time-invariant
        sample_params.add_to_time_inv("b")
        assert not sample_params.is_time_varying("b")
        assert "b" not in sample_params._varying_params

    def test_add_to_time_inv_nonexistent(self, sample_params):
        """Test adding non-existent parameter to time-invariant set issues warning."""
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            sample_params.add_to_time_inv("nonexistent")
            assert len(w) == 1
            assert "does not exist" in str(w[0].message)

    def test_del_from_time_vary(self, sample_params):
        """Test removing parameters from time-varying set."""
        assert "b" in sample_params._varying_params
        sample_params.del_from_time_vary("b")
        assert "b" not in sample_params._varying_params

    def test_del_from_time_inv(self, sample_params):
        """Test removing parameters from time-invariant set."""
        assert "a" in sample_params._invariant_params
        sample_params.del_from_time_inv("a")
        assert "a" not in sample_params._invariant_params

    def test_to_namedtuple(self, sample_params):
        """Test conversion to namedtuple."""
        nt = sample_params.to_namedtuple()
        assert nt.a == 1
        assert nt.b == [2, 3, 4]
        assert nt.c == 5.0
        assert nt.d == [6.0, 7.0, 8.0]
        assert nt.T_cycle == 3

    def test_getitem_out_of_bounds(self, sample_params):
        """Test accessing age index out of bounds raises ValueError."""
        with pytest.raises(ValueError, match="out of bounds"):
            _ = sample_params[3]  # Max index is 2 (T_cycle=3)

        with pytest.raises(ValueError, match="out of bounds"):
            _ = sample_params[10]

    def test_getitem_nonexistent_key(self, sample_params):
        """Test accessing non-existent parameter raises KeyError."""
        with pytest.raises(KeyError):
            _ = sample_params["nonexistent"]

    def test_getitem_wrong_type(self, sample_params):
        """Test accessing with wrong type raises TypeError."""
        with pytest.raises(TypeError, match="must be an integer"):
            _ = sample_params[3.14]

        with pytest.raises(TypeError, match="must be an integer"):
            _ = sample_params[[1, 2]]

    def test_update_from_dict(self, sample_params):
        """Test updating from a dictionary."""
        update_dict = {"a": 999, "new_param": 123}
        sample_params.update(update_dict)
        assert sample_params["a"] == 999
        assert sample_params["new_param"] == 123

    def test_update_invalid_type(self, sample_params):
        """Test updating with invalid type raises TypeError."""
        with pytest.raises(
            TypeError, match="must be a Parameters object or a dictionary"
        ):
            sample_params.update([1, 2, 3])

        with pytest.raises(
            TypeError, match="must be a Parameters object or a dictionary"
        ):
            sample_params.update("invalid")

    def test_setitem_numpy_array(self):
        """Test setting parameters with numpy arrays."""
        params = Parameters(T_cycle=3)
        arr = np.array([1.0, 2.0, 3.0])
        params["arr_param"] = arr
        assert np.array_equal(params["arr_param"], arr)
        assert "arr_param" in params._invariant_params

    def test_setitem_boolean(self):
        """Test setting parameters with boolean values."""
        params = Parameters(T_cycle=3)
        params["bool_param"] = True
        assert params["bool_param"] is True
        assert "bool_param" in params._invariant_params

    def test_setitem_callable(self):
        """Test setting parameters with callable values."""
        params = Parameters(T_cycle=3)

        def test_func():
            return 42

        params["func_param"] = test_func
        assert params["func_param"] == test_func
        assert "func_param" in params._invariant_params

    def test_setitem_none(self):
        """Test setting parameters with None value."""
        params = Parameters(T_cycle=3)
        params["none_param"] = None
        assert params["none_param"] is None
        assert "none_param" in params._invariant_params

    def test_setitem_distribution(self):
        """Test setting parameters with Distribution objects."""
        params = Parameters(T_cycle=3)
        dist = Uniform(0, 1)
        params["dist_param"] = dist
        assert params["dist_param"] == dist
        assert "dist_param" in params._invariant_params

    def test_setitem_tuple(self):
        """Test setting parameters with tuple values."""
        params = Parameters(T_cycle=3)
        params["tuple_param"] = (1, 2, 3)
        assert params["tuple_param"] == (1, 2, 3)
        assert "tuple_param" in params._varying_params

    def test_setitem_single_element_list(self):
        """Test setting parameters with single-element list."""
        params = Parameters(T_cycle=3)
        params["single_list"] = [42]
        assert params["single_list"] == 42  # Should be unwrapped
        assert "single_list" in params._invariant_params

    def test_initialization_no_t_cycle(self):
        """Test initialization without T_cycle defaults to 1."""
        params = Parameters(a=1, b=2)
        assert params._length == 1
        assert params["T_cycle"] == 1

    def test_initialization_t_cycle_inferred(self):
        """Test T_cycle is inferred from list length."""
        params = Parameters(a=[1, 2, 3, 4])
        assert params._length == 4
        # Note: T_cycle parameter is set during init, _length is inferred from lists
        assert (
            params["T_cycle"] == 1
        )  # Initial value since T_cycle not explicitly provided

    def test_getitem_age_with_numpy_array(self):
        """Test accessing by age when parameters include numpy arrays."""
        params = Parameters(a=np.array([1, 2, 3]), b=[4, 5, 6], c=7, T_cycle=3)
        age_params = params[1]
        # Numpy arrays are time-invariant, so the entire array is returned
        assert np.array_equal(age_params["a"], np.array([1, 2, 3]))
        assert age_params["b"] == 5
        assert age_params["c"] == 7

    def test_getitem_age_with_tuple(self):
        """Test accessing by age when parameters are tuples."""
        params = Parameters(a=(1, 2, 3), b=4, T_cycle=3)
        age_params = params[2]
        assert age_params["a"] == 3
        assert age_params["b"] == 4

    def test_setitem_unsupported_type(self):
        """Test setting parameter with unsupported type raises ValueError."""
        params = Parameters(T_cycle=3)
        with pytest.raises(ValueError, match="Unsupported type"):
            params["invalid"] = {"nested": "dict"}

    def test_empty_initialization(self):
        """Test initialization with no parameters except T_cycle."""
        params = Parameters(T_cycle=5)
        assert params._length == 5
        assert len(params) == 1  # Only T_cycle
        assert params["T_cycle"] == 5

    def test_t_cycle_validation(self):
        """Test that T_cycle must be >= 1."""
        with pytest.raises(ValueError, match="T_cycle must be >= 1"):
            Parameters(T_cycle=0)

        with pytest.raises(ValueError, match="T_cycle must be >= 1"):
            Parameters(T_cycle=-1)

        # T_cycle=1 should work
        params = Parameters(T_cycle=1)
        assert params._length == 1

    def test_explicit_time_inv_override(self):
        """Test explicitly marking parameters as time-invariant."""
        # Normally, a list would be time-varying
        params = Parameters(
            T_cycle=3, asset_list=["stocks", "bonds", "cash"], _time_inv=["asset_list"]
        )
        assert "asset_list" in params._invariant_params
        assert "asset_list" not in params._varying_params
        assert params["asset_list"] == ["stocks", "bonds", "cash"]

    def test_explicit_time_vary_override(self):
        """Test explicitly marking parameters as time-varying."""
        # Normally, a numpy array would be time-invariant
        params = Parameters(
            T_cycle=3, values=np.array([1, 2, 3]), _time_vary=["values"]
        )
        assert "values" in params._varying_params
        assert "values" not in params._invariant_params

    def test_frozen_mode(self):
        """Test that frozen Parameters cannot be modified."""
        params = Parameters(T_cycle=3, a=1, b=[2, 3, 4], frozen=True)

        # Attempt to modify should raise RuntimeError
        with pytest.raises(RuntimeError, match="Cannot modify frozen"):
            params["c"] = 5

        with pytest.raises(RuntimeError, match="Cannot modify frozen"):
            params["a"] = 10

        with pytest.raises(RuntimeError, match="Cannot modify frozen"):
            params.new_attr = 20

    def test_frozen_allows_read(self):
        """Test that frozen Parameters can still be read."""
        params = Parameters(T_cycle=3, a=1, b=[2, 3, 4], frozen=True)
        assert params["a"] == 1
        assert params.a == 1
        assert params["b"] == [2, 3, 4]

    def test_at_age_method(self):
        """Test the at_age() method."""
        params = Parameters(T_cycle=3, beta=[0.95, 0.96, 0.97], sigma=2.0)

        # Get parameters for age 0
        age_0 = params.at_age(0)
        assert age_0.beta == 0.95
        assert age_0.sigma == 2.0

        # Get parameters for age 1
        age_1 = params.at_age(1)
        assert age_1.beta == 0.96
        assert age_1.sigma == 2.0

        # Get parameters for age 2
        age_2 = params.at_age(2)
        assert age_2.beta == 0.97
        assert age_2.sigma == 2.0

    def test_at_age_out_of_bounds(self):
        """Test that at_age() raises ValueError for invalid age."""
        params = Parameters(T_cycle=3, beta=[0.95, 0.96, 0.97])

        with pytest.raises(ValueError, match="out of bounds"):
            params.at_age(3)

        with pytest.raises(ValueError, match="out of bounds"):
            params.at_age(-1)

    def test_validate_success(self):
        """Test validate() passes for valid parameters."""
        params = Parameters(T_cycle=3, beta=[0.95, 0.96, 0.97], sigma=2.0)
        params.validate()  # Should not raise

    def test_validate_failure_wrong_length(self):
        """Test validate() fails for mismatched lengths."""
        params = Parameters(T_cycle=3, beta=[0.95, 0.96, 0.97])
        # Manually add a time-varying parameter with wrong length
        params._parameters["gamma"] = [1.0, 2.0]  # Wrong length
        params._varying_params.add("gamma")

        with pytest.raises(ValueError, match="validation failed"):
            params.validate()

    def test_2d_array_time_varying(self):
        """Test that 2D numpy arrays with first dim = T_cycle are time-varying."""
        # 2D array with shape (3, 2) where first dim matches T_cycle
        arr_2d = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        params = Parameters(T_cycle=3, matrix=arr_2d)

        assert "matrix" in params._varying_params
        assert "matrix" not in params._invariant_params
        assert np.array_equal(params["matrix"], arr_2d)

    def test_2d_array_time_invariant(self):
        """Test that 2D numpy arrays with first dim != T_cycle are time-invariant."""
        # 2D array with shape (2, 3) where first dim doesn't match T_cycle
        arr_2d = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        params = Parameters(T_cycle=3, matrix=arr_2d)

        assert "matrix" in params._invariant_params
        assert "matrix" not in params._varying_params

    def test_namedtuple_caching(self):
        """Test that to_namedtuple() caches the namedtuple class."""
        params = Parameters(T_cycle=3, a=1, b=2)

        # First call should create cache
        nt1 = params.to_namedtuple()
        assert params._namedtuple_cache is not None

        # Second call should use cached class
        nt2 = params.to_namedtuple()
        assert type(nt1) is type(nt2)  # Same class

    def test_combined_explicit_overrides(self):
        """Test using both _time_inv and _time_vary together."""
        params = Parameters(
            T_cycle=3,
            list_param=[1, 2, 3],  # Would be time-varying
            array_param=np.array([4, 5, 6]),  # Would be time-invariant
            _time_inv=["list_param"],
            _time_vary=["array_param"],
        )

        assert "list_param" in params._invariant_params
        assert "array_param" in params._varying_params

    def test_2d_array_at_t_cycle_1(self):
        """Test that 2D array with shape (1, n) at T_cycle=1 is time-varying."""
        # Edge case: T_cycle=1 with 2D array shape (1, 5)
        arr_2d = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
        params = Parameters(T_cycle=1, matrix=arr_2d)

        # Should be time-varying since first dim matches T_cycle
        assert "matrix" in params._varying_params
        assert "matrix" not in params._invariant_params

    def test_validate_0d_array(self):
        """Test that validate() catches 0-dimensional arrays marked as time-varying."""
        params = Parameters(T_cycle=3, beta=0.95)

        # Manually add a 0-dimensional array as time-varying (invalid state)
        params._parameters["scalar_array"] = np.array(5.0)  # 0-dimensional
        params._varying_params.add("scalar_array")

        # Should fail validation
        with pytest.raises(ValueError, match="0-dimensional array"):
            params.validate()


class TestSolveWithParameters(unittest.TestCase):
    """Test solving an agent with Parameters object for params."""

    def test_solve_agent_with_parameters(self):
        """Test that an agent can be solved when its params are a Parameters object."""
        BaseType = TractableConsumerType()
        BaseType.solve()
        BaseType.unpack("cFunc")

        AltType = TractableConsumerType()
        temp = {
            key: AltType.parameters[key]
            if type(AltType.parameters[key]) is not dict
            else None
            for key in AltType.parameters
        }
        new_params = Parameters(**temp)
        AltType.parameters = new_params
        AltType.solve()
        AltType.unpack("cFunc")

        mNrm = 5.0
        cNrm_targ = BaseType.cFunc[0](mNrm)
        self.assertAlmostEqual(cNrm_targ, AltType.cFunc[0](mNrm))


class TestSolveFrom(unittest.TestCase):
    def shorten_params(self, params, length):
        par = deepcopy(params)
        for key in params.keys():
            if isinstance(params[key], list):
                par[key] = params[key][:length]
        par["T_cycle"] = length
        return par

    def setUp(self):
        # Create a 3-period parametrization of the IndShockConsumerType model
        self.params = init_idiosyncratic_shocks.copy()
        self.params.update(
            {
                "T_cycle": 3,
                "PermGroFac": [1.05, 1.10, 1.3],
                "LivPrb": [0.95, 0.9, 0.85],
                "TranShkStd": [0.1] * 3,
                "PermShkStd": [0.1] * 3,
                "Rfree": [1.02] * 3,
            }
        )

    def test_solve_from(self):
        # Create an IndShockConsumerType agent
        agent = IndShockConsumerType(**self.params)
        # Solve the model
        agent.solve()
        # Solution must have length 4 (includes terminal)
        assert len(agent.solution) == 4
        # Now create an agent with only the first 2 periods
        agent_2 = IndShockConsumerType(**self.shorten_params(self.params, 2))
        # Solve from the third solution of the previous agent
        agent_2.solve(from_solution=agent.solution[2])
        # The solutions (up to 2) must be the same
        for t, s2 in enumerate(agent_2.solution):
            self.assertEqual(s2.distance(agent.solution[t]), 0.0)


class PeriodMarker(MetricObject):
    """A stand-in solution that records its period and the period it was solved from."""

    distance_criteria = ["t"]

    def __init__(self, t, t_next=None):
        self.t = t
        self.t_next = t_next


class TestSolveTo(unittest.TestCase):
    """The to_t and pad_back options of solve() (issue #1780)."""

    @staticmethod
    def _marker_agent(T_cycle=4, pseudo_terminal=True, cycles=1):
        # A life-cycle agent whose solution for period t is PeriodMarker(t, t + 1)
        agent = AgentType(
            solution_terminal=PeriodMarker(T_cycle),
            pseudo_terminal=pseudo_terminal,
            cycles=cycles,
        )
        agent.T_cycle = T_cycle
        agent.t_index = list(range(T_cycle))
        agent.add_to_time_vary("t_index")
        agent.solve_one_period = lambda solution_next, t_index: PeriodMarker(
            t_index, solution_next.t
        )
        return agent

    def test_to_t_solves_back_to_t(self):
        agent = self._marker_agent()
        agent.solve()
        self.assertEqual([s.t for s in agent.solution], [0, 1, 2, 3])
        agent.solve(to_t=2)
        self.assertEqual([s.t for s in agent.solution], [2, 3])
        self.assertEqual([s.t_next for s in agent.solution], [3, 4])
        # to_t=0 is a complete solve
        agent.solve(to_t=0)
        self.assertEqual([s.t for s in agent.solution], [0, 1, 2, 3])

    def test_to_t_keeps_the_terminal_solution(self):
        agent = self._marker_agent(pseudo_terminal=False)
        agent.solve(to_t=3)
        self.assertEqual([s.t for s in agent.solution], [3, 4])

    def test_pad_back_fills_the_periods_before_to_t(self):
        pad = object()
        for pseudo_terminal in (True, False):
            agent = self._marker_agent(pseudo_terminal=pseudo_terminal)
            agent.solve(to_t=3, pad_back=pad)
            self.assertEqual(len(agent.solution), 4 if pseudo_terminal else 5)
            for t in range(3):
                self.assertIs(agent.solution[t], pad)
            self.assertEqual(agent.solution[3].t, 3)

    def test_pad_back_without_to_t_does_nothing(self):
        agent = self._marker_agent()
        agent.solve(pad_back=object())
        self.assertEqual([s.t for s in agent.solution], [0, 1, 2, 3])

    def test_to_t_with_from_t(self):
        agent = self._marker_agent()
        agent.solve(from_solution=PeriodMarker(3), from_t=3, to_t=1)
        self.assertEqual([s.t for s in agent.solution], [1, 2])
        self.assertEqual([s.t_next for s in agent.solution], [2, 3])
        pad = object()
        agent.solve(from_solution=PeriodMarker(3), from_t=3, to_t=1, pad_back=pad)
        self.assertIs(agent.solution[0], pad)
        self.assertEqual([s.t for s in agent.solution[1:]], [1, 2])

    def test_to_t_outside_the_periods_to_solve_is_refused(self):
        agent = self._marker_agent()
        for to_t in (-1, 4, 5):
            with self.assertRaisesRegex(ValueError, "0 <= to_t < 4"):
                agent.solve(to_t=to_t)
        # with from_t, the periods to solve end at from_t - 1
        for to_t in (2, 3):
            with self.assertRaisesRegex(ValueError, "0 <= to_t < 2, where 2 is from_t"):
                agent.solve(from_solution=PeriodMarker(2), from_t=2, to_t=to_t)

    def test_to_t_needs_cycles_equal_to_one(self):
        for cycles in (0, 2):
            agent = self._marker_agent(cycles=cycles)
            with self.assertRaisesRegex(ValueError, "cycles=1"):
                agent.solve(to_t=1)

    def test_solve_to_t_then_from_t_matches_a_complete_solve(self):
        # The "hot swap" workflow on a real model: solve back to period 1, then
        # continue from there with from_t
        params = init_idiosyncratic_shocks.copy()
        params.update(
            {
                "T_cycle": 3,
                "PermGroFac": [1.05, 1.10, 1.3],
                "LivPrb": [0.95, 0.9, 0.85],
                "TranShkStd": [0.1] * 3,
                "PermShkStd": [0.1] * 3,
                "Rfree": [1.02] * 3,
            }
        )
        agent = IndShockConsumerType(**params)
        agent.solve()
        full = agent.solution  # periods 0, 1, 2 and the terminal period

        agent.solve(to_t=1)
        tail = agent.solution  # periods 1, 2 and the terminal period
        self.assertEqual(len(tail), 3)
        for t, solution_t in enumerate(tail):
            self.assertEqual(solution_t.distance(full[t + 1]), 0.0)

        agent.solve(from_solution=tail[0], from_t=1)
        head = agent.solution  # period 0 and a copy of from_solution
        combined = head[:-1] + tail
        self.assertEqual(len(combined), len(full))
        for t, solution_t in enumerate(combined):
            self.assertEqual(solution_t.distance(full[t]), 0.0)

        # With pad_back, solution[t] is the solution for period t
        pad = object()
        agent.solve(to_t=2, pad_back=pad)
        self.assertEqual(len(agent.solution), len(full))
        self.assertIs(agent.solution[0], pad)
        self.assertIs(agent.solution[1], pad)
        for t in (2, 3):
            self.assertEqual(agent.solution[t].distance(full[t]), 0.0)


# Define a constructor that will definitely throw an error
def broken_constructor(IncShkDstn):
    np.linspace(0.0, 1.0, 21)
    raise ValueError("This is an intentional error from a broken constructor")


class ExtraConstructorTests(unittest.TestCase):
    def setUp(self):
        self.agent = IndShockConsumerType(cycles=0)

    def test_describe_constructors(self):
        self.agent.describe_constructors()
        self.agent.describe_constructors("blorppity")

    def test_missing_input(self):
        self.agent.del_param("PermShkCount")
        self.agent.describe_constructors("IncShkDstn")
        self.assertRaises(Exception, self.agent.construct)

    def test_missing_constructor(self):
        self.assertRaises(KeyError, self.agent.construct, "blorppity")

    def test_broken_constructor(self):
        self.agent.constructors["TranShkDstn"] = broken_constructor
        self.assertRaises(ValueError, self.agent.construct, "TranShkDstn")


class TestAgentPopulationParseParameters(unittest.TestCase):
    """Tests for AgentPopulation.__parse_parameters__ covering all code paths."""

    def test_time_var_scalar_parameter(self):
        """Test time-varying parameter with scalar value gets repeated."""
        params = init_idiosyncratic_shocks.copy()
        # CRRA is in time_inv, use a param that's in time_vary
        # Rfree is time-varying in IndShockConsumerType
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        params["Rfree"] = 1.03  # scalar for time-varying param

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()

        # Rfree should be repeated for each time period
        for agent in agent_pop.agents:
            self.assertIsNotNone(agent.Rfree)

    def test_time_var_list_of_lists_parameter(self):
        """Test time-varying parameter with list of lists (agent x time)."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        # Rfree varies by agent and time: 2 agents, each with their own time series
        params["Rfree"] = [[1.02], [1.03]]

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()

        self.assertEqual(len(agent_pop.agents), 2)
        self.assertEqual(agent_pop.agents[0].Rfree, [1.02])
        self.assertEqual(agent_pop.agents[1].Rfree, [1.03])

    def test_time_var_simple_list_parameter(self):
        """Test time-varying parameter with simple list (same for all agents)."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        params["Rfree"] = [1.03]  # simple list, same for all agents

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()

        self.assertEqual(len(agent_pop.agents), 2)
        for agent in agent_pop.agents:
            self.assertEqual(agent.Rfree, [1.03])

    def test_time_var_dataarray_agent_age_dims(self):
        """Test time-varying parameter with DataArray having (agent, age) dims."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        # Rfree with both agent and age dimensions (2 agents x 3 ages)
        params["Rfree"] = DataArray(
            [[1.01, 1.02, 1.03], [1.04, 1.05, 1.06]], dims=("agent", "age")
        )

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()

        self.assertEqual(len(agent_pop.agents), 2)
        self.assertEqual(agent_pop.agents[0].CRRA, 2.0)
        self.assertEqual(agent_pop.agents[1].CRRA, 3.0)
        # Each agent gets their own list of values across ages
        self.assertEqual(agent_pop.agents[0].Rfree, [1.01, 1.02, 1.03])
        self.assertEqual(agent_pop.agents[1].Rfree, [1.04, 1.05, 1.06])

    def test_time_var_dataarray_age_only_dim(self):
        """Test time-varying parameter with DataArray having only age dim."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        # Rfree with only age dimension (same across agents)
        params["Rfree"] = DataArray([1.03], dims=("age",))

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()

        self.assertEqual(len(agent_pop.agents), 2)
        self.assertEqual(agent_pop.agents[0].CRRA, 2.0)
        self.assertEqual(agent_pop.agents[1].CRRA, 3.0)
        # Time-varying params return lists (one value per age)
        self.assertEqual(agent_pop.agents[0].Rfree, [1.03])
        self.assertEqual(agent_pop.agents[1].Rfree, [1.03])

    def test_time_inv_scalar_parameter(self):
        """Test time-invariant parameter with scalar value."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        params["DiscFac"] = 0.96  # scalar time-invariant

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()

        for agent in agent_pop.agents:
            self.assertEqual(agent.DiscFac, 0.96)

    def test_time_inv_list_of_lists_parameter(self):
        """Test time-invariant parameter with list of lists (agent-varying)."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        # DiscFac varies by agent only (list of lists but each inner has 1 element)
        params["DiscFac"] = [[0.95], [0.97]]

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()

        self.assertEqual(len(agent_pop.agents), 2)
        self.assertEqual(agent_pop.agents[0].DiscFac, [0.95])
        self.assertEqual(agent_pop.agents[1].DiscFac, [0.97])

    def test_time_inv_simple_list_parameter(self):
        """Test time-invariant parameter with simple list."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        params["DiscFac"] = [0.96]  # simple list

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()

        for agent in agent_pop.agents:
            self.assertEqual(agent.DiscFac, [0.96])

    def test_time_inv_dataarray_agent_dim(self):
        """Test time-invariant parameter with DataArray having agent dim."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        params["DiscFac"] = DataArray([0.95, 0.97], dims=("agent",))

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()

        self.assertEqual(len(agent_pop.agents), 2)
        self.assertEqual(agent_pop.agents[0].DiscFac, 0.95)
        self.assertEqual(agent_pop.agents[1].DiscFac, 0.97)

    def test_unknown_param_scalar(self):
        """Test parameter not in time_var or time_inv with scalar value."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        params["CustomParam"] = 42  # not in time_var or time_inv

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()

        for agent in agent_pop.agents:
            self.assertEqual(agent.CustomParam, 42)

    def test_unknown_param_list_of_lists(self):
        """Test parameter not in time_var or time_inv with list of lists."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        params["CustomParam"] = [[1, 2], [3, 4]]  # agent-varying

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()

        self.assertEqual(agent_pop.agents[0].CustomParam, [1, 2])
        self.assertEqual(agent_pop.agents[1].CustomParam, [3, 4])

    def test_unknown_param_simple_list(self):
        """Test parameter not in time_var or time_inv with simple list."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        params["CustomParam"] = [1, 2, 3]  # assumed time-varying

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()

        for agent in agent_pop.agents:
            self.assertEqual(agent.CustomParam, [1, 2, 3])

    def test_time_var_dataarray_agent_only_dim(self):
        """Test time-varying parameter with DataArray having only agent dim."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        # Rfree with only agent dimension (no age)
        params["Rfree"] = DataArray([1.02, 1.03], dims=("agent",))

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()

        self.assertEqual(len(agent_pop.agents), 2)
        self.assertEqual(agent_pop.agents[0].Rfree, 1.02)
        self.assertEqual(agent_pop.agents[1].Rfree, 1.03)

    def test_unknown_param_dataarray_agent_age_dims(self):
        """Test unknown parameter with DataArray having (agent, age) dims."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        params["CustomParam"] = DataArray([[1, 2], [3, 4]], dims=("agent", "age"))

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()

        self.assertEqual(len(agent_pop.agents), 2)
        self.assertEqual(agent_pop.agents[0].CustomParam, [1, 2])
        self.assertEqual(agent_pop.agents[1].CustomParam, [3, 4])

    def test_unknown_param_dataarray_agent_only_dim(self):
        """Test unknown parameter with DataArray having only agent dim."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        params["CustomParam"] = DataArray([10, 20], dims=("agent",))

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()

        self.assertEqual(len(agent_pop.agents), 2)
        self.assertEqual(agent_pop.agents[0].CustomParam, 10)
        self.assertEqual(agent_pop.agents[1].CustomParam, 20)

    def test_unknown_param_dataarray_age_only_dim(self):
        """Test unknown parameter with DataArray having only age dim."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        params["CustomParam"] = DataArray([1, 2, 3], dims=("age",))

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.create_distributed_agents()

        self.assertEqual(len(agent_pop.agents), 2)
        # Both agents get the same age-varying list
        self.assertEqual(agent_pop.agents[0].CustomParam, [1, 2, 3])
        self.assertEqual(agent_pop.agents[1].CustomParam, [1, 2, 3])

    def test_approx_distributions_invalid_param(self):
        """Test approx_distributions raises error for non-distribution param."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = Uniform(2.0, 10)

        agent_pop = AgentPopulation(IndShockConsumerType, params)

        with self.assertRaises(ValueError):
            agent_pop.approx_distributions(
                {
                    "DiscFac": {"N": 3, "method": "equiprobable"}
                }  # DiscFac is not a Distribution
            )

    def test_approx_distributions_single_distribution(self):
        """Test approx_distributions with a single distribution."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = Uniform(2.0, 10)

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        agent_pop.approx_distributions({"CRRA": {"N": 5, "method": "equiprobable"}})

        self.assertEqual(agent_pop.agent_type_count, 5)
        self.assertIn("CRRA", agent_pop.discrete_distributions)

    def test_time_var_unhandled_type_is_omitted_with_warning(self):
        """A time_var value of an unsupported type is dropped, and says so.

        Before the helpers were extracted, the time_var branch assigned a
        shared local unconditionally after its if/elif chain, so this input
        raised UnboundLocalError or silently reused the previous key's value.
        Omitting the key is a deliberate change, so it must be announced.
        """
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        # ndarray falls past the int/float, list and DataArray branches.
        params["Rfree"] = np.array([1.02, 1.03])

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        with pytest.warns(UserWarning, match="Rfree.*declared time-varying"):
            agent_pop.__parse_parameters__()

        for agent_params in agent_pop.population_parameters:
            self.assertNotIn("Rfree", agent_params)

    def test_time_var_unhandled_dataarray_dims_is_omitted_with_warning(self):
        """A DataArray whose leading dim is neither agent nor age is dropped."""
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))
        params["Rfree"] = DataArray([1.02, 1.03], dims=("mrkv",))

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        with pytest.warns(UserWarning, match="Rfree.*declared time-varying"):
            agent_pop.__parse_parameters__()

        for agent_params in agent_pop.population_parameters:
            self.assertNotIn("Rfree", agent_params)

    def test_unclassified_unhandled_value_is_omitted_silently(self):
        """Unclassified keys fall through by design and must not warn.

        Ordinary parameters such as constructors (a dict) and unset options
        (None) hit this path on every run, so warning here would bury the
        time_var case in noise.
        """
        params = init_idiosyncratic_shocks.copy()
        params["CRRA"] = DataArray([2.0, 3.0], dims=("agent",))

        agent_pop = AgentPopulation(IndShockConsumerType, params)
        with std_warnings.catch_warnings(record=True) as caught:
            std_warnings.simplefilter("always")
            agent_pop.__parse_parameters__()

        omitted = [
            key
            for key in params
            if key not in agent_pop.population_parameters[0]
            and key not in agent_pop.time_var
        ]
        self.assertTrue(omitted, "expected at least one unclassified fall-through")
        self.assertEqual(
            [
                str(w.message)
                for w in caught
                if "omitted from every agent" in str(w.message)
            ],
            [],
        )

    def test_slice_dataarray_distinguishes_none_from_unhandled(self):
        """A legitimate None value must not be read as an unrecognized layout."""
        sentinel = AgentPopulation._UNHANDLED

        legitimate_none = DataArray(
            np.array([None, 5.0], dtype=object), dims=("agent",)
        )
        self.assertIsNone(AgentPopulation._slice_dataarray_param(legitimate_none, 0))

        unrecognized = DataArray(np.zeros((2, 3)), dims=("wrong", "dims"))
        self.assertIs(AgentPopulation._slice_dataarray_param(unrecognized, 0), sentinel)


class test_export_to_df(unittest.TestCase):
    def setUp(self):
        self.agent = IndShockConsumerType(
            cycles=0,
            seed=0,
            track_vars=["mNrm", "aNrm", "cNrm", "t_age"],
            AgentCount=1000,
            T_sim=100,
        )
        self.agent.solve()
        self.agent.initialize_sym()
        self.agent.symulate()

    def test_one_var_by_time(self):
        df = self.agent.export_to_df(var="aNrm", sym=True)
        self.assertEqual(df.shape[0], self.agent.AgentCount)
        self.assertEqual(df.shape[1], self.agent.T_sim)
        self.assertFalse(np.any(np.isnan(df.values)))  # no missing data

        df = self.agent.export_to_df(
            var="aNrm", t=np.array([5, 10, 15, 20, 25]), sym=True
        )
        self.assertEqual(df.shape[0], self.agent.AgentCount)
        self.assertEqual(df.shape[1], 5)
        self.assertFalse(np.any(np.isnan(df.values)))  # no missing data

    def test_one_var_by_age(self):
        df = self.agent.export_to_df(var="aNrm", by_age=True, sym=True)
        self.assertGreater(df.shape[0], self.agent.AgentCount)
        self.assertEqual(df.shape[1], np.max(self.agent.hystory["t_age"]) + 1)
        self.assertTrue(np.any(np.isnan(df.values)))  # should be missing data

        df = self.agent.export_to_df(
            var="aNrm", by_age=True, t=np.array([5, 10, 15, 20, 25]), sym=True
        )
        self.assertGreater(df.shape[0], self.agent.AgentCount)
        self.assertEqual(df.shape[1], 5)
        self.assertTrue(np.any(np.isnan(df.values)))  # should be missing data

    def test_one_t_by_time(self):
        df = self.agent.export_to_df(t=10, sym=True)
        self.assertEqual(df.shape[0], self.agent.AgentCount)
        self.assertEqual(df.shape[1], 4)  # 4 tracked variables
        self.assertFalse(np.any(np.isnan(df.values)))  # no missing data

        df = self.agent.export_to_df(var=["aNrm", "cNrm"], t=10, sym=True)
        self.assertEqual(df.shape[0], self.agent.AgentCount)
        self.assertEqual(df.shape[1], 2)  # 2 tracked variables
        self.assertFalse(np.any(np.isnan(df.values)))  # no missing data

    def test_one_t_by_age(self):
        df = self.agent.export_to_df(t=10, by_age=True, sym=True)
        self.assertGreater(df.shape[0], self.agent.AgentCount)
        self.assertEqual(df.shape[1], 4)  # 4 tracked variables
        self.assertFalse(np.any(np.isnan(df.values)))  # no missing data

        df = self.agent.export_to_df(var=["aNrm", "cNrm"], by_age=True, t=10, sym=True)
        self.assertGreater(df.shape[0], self.agent.AgentCount)
        self.assertEqual(df.shape[1], 2)  # 2 tracked variables
        self.assertFalse(np.any(np.isnan(df.values)))  # no missing data

    def test_invalid(self):
        self.assertRaises(ValueError, self.agent.export_to_df, sym=True)
        self.assertRaises(KeyError, self.agent.export_to_df, var="boop", sym=True)
        self.assertRaises(
            KeyError, self.agent.export_to_df, t=5, var=["boop"], sym=True
        )
        self.assertRaises(
            ValueError, self.agent.export_to_df, var="aNrm", t=10, sym=True
        )

        self.agent.track_vars = ["mNrm", "aNrm", "cNrm"]
        self.agent.initialize_sym()
        self.agent.symulate()
        self.assertRaises(
            KeyError, self.agent.export_to_df, var="aNrm", by_age=True, sym=True
        )


class test_post_state_hook(unittest.TestCase):
    """The sim_one_period extension point added between get_states() and
    get_controls(): default is a no-op; overrides fire at the right moment."""

    def test_default_behavior_unchanged_golden(self):
        # Behavior golden captured on main at a25d3ae0 (pre-hook), and captured
        # again when the asset grid began at a binding artificial constraint
        # (#1871): the default no-op hook must leave simulations bit-identical.
        agent = IndShockConsumerType(AgentCount=200, T_sim=8, seed=555)
        agent.track_vars = ["cNrm", "pLvl"]
        agent.solve()
        agent.initialize_sim()
        agent.simulate()
        np.testing.assert_allclose(
            [float(x) for x in agent.history["cNrm"][3, :4]],
            [
                1.1071468478015731,
                0.9085967043463976,
                1.1694110609073387,
                0.9579212228312941,
            ],
            rtol=1e-10,
        )
        self.assertAlmostEqual(
            float(np.nansum(agent.history["cNrm"])), 1582.22910302478, places=9
        )

    def test_override_fires_between_states_and_controls(self):
        calls = []

        class HookedAgent(IndShockConsumerType):
            def post_state_hook(self):
                # states for this period are already populated at call time
                assert isinstance(self.state_now["pLvl"], np.ndarray)
                assert np.isfinite(self.state_now["pLvl"]).all()
                calls.append(self.t_sim)

        agent = HookedAgent(AgentCount=25, T_sim=5, seed=7)
        agent.solve()
        agent.initialize_sim()
        agent.simulate()
        self.assertEqual(len(calls), 5)


class test_make_shock_history_shuffle_kwarg(unittest.TestCase):
    """make_shock_history(shuffle=) thin wrapper: default delegates to the
    unchanged original body; shuffle=True toggles the opt-in draw-mode
    flags for the pre-draw and restores them."""

    def test_default_history_stream_unchanged_golden(self):
        # Golden captured on main at a25d3ae0 (pre-kwarg).
        agent = IndShockConsumerType(AgentCount=50, T_sim=6, seed=99)
        agent.solve()
        agent.make_shock_history()
        np.testing.assert_allclose(
            [float(x) for x in agent.shock_history["PermShk"][2][:4]],
            [
                1.0887560662509859,
                0.9278094171517418,
                0.9278094171517418,
                1.1780702264015428,
            ],
            rtol=1e-10,
        )

    def test_shuffle_toggles_and_restores_flags(self):
        agent = IndShockConsumerType(AgentCount=50, T_sim=6, seed=99)
        agent.solve()
        agent.income_shuffle = False
        seen = {}
        orig = agent.get_shocks

        def spy():
            seen["flag"] = getattr(agent, "income_shuffle", None)
            return orig()

        agent.get_shocks = spy
        agent.make_shock_history(shuffle=True)
        self.assertTrue(seen["flag"])  # flag was on during the pre-draw
        self.assertFalse(agent.income_shuffle)  # and restored afterwards


class test_get_states_arity(unittest.TestCase):
    """get_states assigns by position, so arity mismatches matter."""

    def _agent(self, returns):
        agent = IndShockConsumerType(AgentCount=10, T_sim=2)
        agent.solve()
        agent.initialize_sim()
        agent.transition = lambda: returns
        return agent

    def test_too_many_returned_values_raises(self):
        # The loop iterates over state_now, so a transition() returning more
        # values than there are states drops the tail with no signal.
        n = len(self._agent(()).state_now) + 1
        agent = self._agent(tuple(np.zeros(10) for _ in range(n)))
        with self.assertRaises(ValueError) as cm:
            agent.get_states()
        self.assertIn("discarded", str(cm.exception))

    def test_short_return_is_still_allowed(self):
        # Deliberate and load-bearing: GenIncProcessConsumerType declares five
        # states and returns three, picking up the tail in get_poststates. An
        # equality assert here would break it.
        agent = self._agent((np.zeros(10),))
        agent.get_states()


class test_solve_agent_nonfinite_distance(unittest.TestCase):
    """A distance between iterates that is not finite is not convergence (issue #1864)."""

    @staticmethod
    def _scripted_agent(values):
        # an infinite-horizon agent whose iterates take the given values in turn,
        # then keep the last one
        class Iterate(MetricObject):
            distance_criteria = ["x"]

            def __init__(self, x):
                self.x = x

        values = list(values)
        it = iter(values)
        agent = AgentType(solution_terminal=Iterate(0.0), cycles=0)
        agent.T_cycle = 1
        agent.solve_one_period = lambda solution_next: Iterate(next(it, values[-1]))
        return agent

    def test_nan_distance_does_not_stop_the_solve(self):
        # the iterate is nan for one cycle: two nan distances, then a zero one
        agent = self._scripted_agent([1.0, np.nan, 1.0])
        with self.assertWarns(UserWarning):
            agent.solve()
        self.assertEqual(agent.completed_cycles, 3)
        self.assertEqual(agent.solution_distance, 0.0)

    def test_nan_distance_does_not_stop_the_contraction_rule(self):
        # under the contraction rule too: three finite distances, two nan ones
        # (the iterate is nan for one cycle), then a zero one
        agent = self._scripted_agent([1.0, 0.5, 0.25, np.nan, 0.25])
        agent.stopping_rule = "contraction"
        with self.assertWarns(UserWarning):
            agent.solve()
        self.assertEqual(agent.completed_cycles, 5)
        self.assertEqual(agent.solution_distance, 0.0)

    def test_finite_and_infinite_distances_do_not_warn(self):
        # an inf distance always kept the solve going, so it is not warned about
        for values, cycles in (([1.0, 0.5, 0.5], 2), ([1.0, np.inf, 1.0], 3)):
            agent = self._scripted_agent(values)
            with std_warnings.catch_warnings():
                std_warnings.simplefilter("error")
                agent.solve()
            self.assertEqual(agent.completed_cycles, cycles)
            self.assertEqual(agent.solution_distance, 0.0)


class test_stopping_rule_and_report(unittest.TestCase):
    """The infinite-horizon stopping rule option and the convergence report (issue #1837)."""

    def test_default_path_is_unchanged_and_silent(self):
        from HARK.ConsumptionSaving.ConsIndShockModel import IndShockConsumerType

        a = IndShockConsumerType(cycles=0)
        a.solve()
        b = IndShockConsumerType(cycles=0, stopping_rule="step")
        b.solve()
        self.assertEqual(a.completed_cycles, b.completed_cycles)
        self.assertEqual(a.solution[0].distance(b.solution[0]), 0.0)
        self.assertFalse(hasattr(a, "convergence_report"))
        self.assertFalse(hasattr(a.solution[0], "convergence_report"))

    def test_unknown_stopping_rule_is_refused(self):
        from HARK.ConsumptionSaving.ConsIndShockModel import IndShockConsumerType

        a = IndShockConsumerType(cycles=0, stopping_rule="nonsense")
        with self.assertRaises(ValueError):
            a.solve()

    def test_report_works_without_a_model_hook(self):
        # TractableConsumerType has no convergence_report_hook of its own, so
        # the report carries the global figures alone.
        a = TractableConsumerType(report_convergence=True)
        a.solve()
        for key in ("cycles", "last_step", "contraction_rate", "implied_distance"):
            self.assertIn(key, a.convergence_report)

    def test_report_is_attached_to_agent_and_solution(self):
        from HARK.ConsumptionSaving.ConsIndShockModel import IndShockConsumerType

        a = IndShockConsumerType(cycles=0, report_convergence=True)
        a.solve()
        rep = a.convergence_report
        self.assertIs(a.solution[0].convergence_report, rep)
        for key in (
            "cycles",
            "stopping_rule",
            "tolerance",
            "last_step",
            "contraction_rate",
            "implied_distance",
        ):
            self.assertIn(key, rep)
        self.assertEqual(rep["cycles"], a.completed_cycles)
        self.assertEqual(rep["last_step"], a.solution_distance)
        # the last step understates the implied distance whenever r is close to one
        self.assertGreater(rep["implied_distance"], rep["last_step"])

    @staticmethod
    def _stepping_agent(steps, **kwds):
        # an infinite-horizon agent whose iterate moves by the given steps in
        # turn, then stays put; powers of two keep the distances exact
        class Iterate(MetricObject):
            distance_criteria = ["x"]

            def __init__(self, x):
                self.x = x

        moves = iter(steps)
        agent = AgentType(solution_terminal=Iterate(0.0), cycles=0, **kwds)
        agent.T_cycle = 1
        agent.solve_one_period = lambda solution_next: Iterate(
            solution_next.x + next(moves, 0.0)
        )
        return agent

    def test_implied_distance_bound(self):
        from HARK.core import _implied_distance

        self.assertEqual(_implied_distance(1e-6, 0.5), 1e-6)
        # a zero step reaches the fixed point, whatever the rate
        self.assertEqual(_implied_distance(0.0, 1.0), 0.0)
        self.assertEqual(_implied_distance(0.0, np.nan), 0.0)
        # without a contraction the bound does not apply
        for rate in (1.0, 1.5, np.inf, np.nan):
            self.assertIsNone(_implied_distance(1e-6, rate))

    def test_zero_last_step_implies_zero_distance(self):
        # TractableConsumerType's distance counts grid points: its last step is
        # exactly zero and its contraction rate one
        a = TractableConsumerType(report_convergence=True)
        a.solve()
        rep = a.convergence_report
        self.assertEqual(rep["last_step"], 0)
        self.assertEqual(rep["contraction_rate"], 1.0)
        self.assertEqual(rep["implied_distance"], 0.0)
        self.assertNotIn("implied_distance_note", rep)

    def test_no_implied_distance_without_a_contraction(self):
        # steps that stop shrinking until the last one: no contraction observed
        a = self._stepping_agent(
            [0.5, 2.0**-19, 2.0**-19, 2.0**-19, 2.0**-21], report_convergence=True
        )
        a.solve()
        rep = a.convergence_report
        self.assertEqual(rep["last_step"], 2.0**-21)
        self.assertEqual(rep["contraction_rate"], 1.0)
        self.assertIsNone(rep["implied_distance"])
        self.assertIn("implied_distance_note", rep)

    def test_contraction_rule_falls_back_on_the_step_rule(self):
        # without a contraction the bound does not apply: the step rule stops
        # the solve at the first step under the tolerance, and the report says so
        steps = [0.5, 2.0**-19, 2.0**-19, 2.0**-19] + 20 * [2.0**-21]
        a = self._stepping_agent(
            steps, stopping_rule="contraction", report_convergence=True
        )
        a.solve()
        self.assertEqual(a.convergence_report["cycles"], 4)
        self.assertIn("stopping_note", a.convergence_report)
        # steps that halve each cycle contract, and the bound decides
        b = self._stepping_agent(
            [0.5] + [2.0**-k for k in range(10, 40)],
            stopping_rule="contraction",
            report_convergence=True,
        )
        b.solve()
        self.assertEqual(b.convergence_report["contraction_rate"], 0.5)
        self.assertNotIn("stopping_note", b.convergence_report)


class test_solve_agent_max_cycles(unittest.TestCase):
    """The cap on infinite-horizon cycles can be set, and warns when it binds (issue #1847)."""

    @staticmethod
    def _counting_agent(converges_after, **kwds):
        # an infinite-horizon agent whose iterate grows by one each cycle, until
        # it has been solved converges_after times
        class Iterate(MetricObject):
            distance_criteria = ["x"]

            def __init__(self, x):
                self.x = x

        agent = AgentType(solution_terminal=Iterate(0.0), cycles=0, **kwds)
        agent.T_cycle = 1
        agent.calls = 0

        def solve_one_period(solution_next):
            agent.calls += 1
            return Iterate(float(min(agent.calls, converges_after)))

        agent.solve_one_period = solve_one_period
        return agent

    def test_default_is_5000(self):
        self.assertEqual(AgentType().max_cycles, 5000)

    def test_warns_when_the_cap_binds(self):
        agent = self._counting_agent(converges_after=20, max_cycles=10)
        with self.assertWarnsRegex(UserWarning, "max_cycles of 10"):
            agent.solve()
        self.assertEqual(agent.completed_cycles, 10)
        self.assertEqual(agent.calls, 11)
        self.assertEqual(agent.solution_distance, 1.0)

    def test_a_larger_cap_lets_the_solve_converge(self):
        agent = self._counting_agent(converges_after=20, max_cycles=10)
        agent.max_cycles = 100
        with std_warnings.catch_warnings():
            std_warnings.simplefilter("error")
            agent.solve()
        self.assertEqual(agent.calls, 21)
        self.assertEqual(agent.solution_distance, 0.0)

    def test_converging_on_the_last_cycle_does_not_warn(self):
        agent = self._counting_agent(converges_after=20, max_cycles=20)
        with std_warnings.catch_warnings():
            std_warnings.simplefilter("error")
            agent.solve()
        self.assertEqual(agent.solution_distance, 0.0)

    def test_the_cap_binds_under_the_contraction_rule_too(self):
        agent = self._counting_agent(
            converges_after=20, max_cycles=10, stopping_rule="contraction"
        )
        with self.assertWarnsRegex(UserWarning, "max_cycles of 10"):
            agent.solve()
        self.assertEqual(agent.completed_cycles, 10)

    def test_the_warning_names_the_implied_distance(self):
        agent = self._counting_agent(
            converges_after=20, max_cycles=10, stopping_rule="contraction"
        )

        def solve_one_period(solution_next):
            agent.calls += 1
            return type(solution_next)(1.0 - 0.9**agent.calls)

        agent.solve_one_period = solve_one_period
        with self.assertWarnsRegex(UserWarning, "with an implied distance"):
            agent.solve()

    def test_an_agent_without_the_attribute_still_solves(self):
        agent = self._counting_agent(converges_after=3)
        del agent.max_cycles
        agent.solve()
        self.assertEqual(agent.solution_distance, 0.0)

    def test_a_bad_cap_raises_before_solving(self):
        for bad in (0, -1, np.nan, None, "10"):
            agent = self._counting_agent(converges_after=3, max_cycles=bad)
            with self.assertRaisesRegex(ValueError, "max_cycles must be"):
                agent.solve()
            self.assertEqual(agent.calls, 0)


class test_market_solve_max_loops(unittest.TestCase):
    """Market.solve records how it stopped, and warns when it stops unconverged."""

    @staticmethod
    def _market(rules, **kwds):
        # a market whose dynamic rule on each loop is the next of the given
        # numbers, with no agents to solve and no history to make
        class Rule(MetricObject):
            distance_criteria = ["x"]

            def __init__(self, x):
                self.x = x

        market = Market(**kwds)
        queue = iter(rules)
        market.solve_agents = lambda: None
        market.make_history = lambda: None
        market.update_dynamics = lambda: Rule(float(next(queue)))
        return market

    def test_default_is_1000(self):
        self.assertEqual(Market().max_loops, 1000)

    def test_warns_when_the_cap_binds(self):
        market = self._market([0, 1, 0, 1, 0, 1], max_loops=4)
        with self.assertWarnsRegex(UserWarning, "max_loops of 4"):
            market.solve()
        self.assertEqual(market.completed_loops, 4)
        self.assertEqual(market.dynamics_distance, 1.0)

    def test_warns_on_a_nan_distance(self):
        # a NaN in a rule makes the distance NaN, which no comparison with the
        # tolerance passes, so the loop stops there, short of max_loops
        market = self._market([0, np.nan, 0, 1], max_loops=10)
        with self.assertWarnsRegex(UserWarning, "NaN distance"):
            market.solve()
        self.assertEqual(market.completed_loops, 2)
        self.assertTrue(np.isnan(market.dynamics_distance))

    def test_converging_does_not_warn(self):
        market = self._market([0, 1, 1], max_loops=10)
        with std_warnings.catch_warnings():
            std_warnings.simplefilter("error")
            market.solve()
        self.assertEqual(market.completed_loops, 3)
        self.assertEqual(market.dynamics_distance, 0.0)

    def test_converging_on_the_last_loop_does_not_warn(self):
        market = self._market([0, 1, 1], max_loops=3)
        with std_warnings.catch_warnings():
            std_warnings.simplefilter("error")
            market.solve()
        self.assertEqual(market.dynamics_distance, 0.0)

    def test_a_single_loop_does_not_warn(self):
        # SmallOpenEconomy always makes one loop, which has no distance to measure
        market = self._market([0], max_loops=1)
        with std_warnings.catch_warnings():
            std_warnings.simplefilter("error")
            market.solve()
        self.assertEqual(market.completed_loops, 1)
        self.assertTrue(np.isnan(market.dynamics_distance))
