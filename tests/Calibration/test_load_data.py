import unittest

from HARK.Calibration import load_SCF_wealth_weights
from HARK.Calibration.cpi.us.CPITools import cpi_deflator
from HARK.Calibration.SCF.WealthIncomeDist.SCFDistTools import (
    income_wealth_dists_from_scf,
)
from HARK.Calibration.life_tables.us_ssa.SSATools import (
    get_ssa_life_tables,
    parse_ssa_life_table,
)


class test_load_SCF_wealth_weights(unittest.TestCase):
    def setUp(self):
        self.SCF_wealth, self.SCF_weights = load_SCF_wealth_weights()

    def test_shape(self):
        self.assertEqual(self.SCF_wealth.shape, (3553,))
        self.assertEqual(self.SCF_weights.shape, (3553,))


# %% US CPI tests
class test_cpi_deflators(unittest.TestCase):
    def test_month_deflators(self):
        # Same year test
        defl_same_year = cpi_deflator(2000, 2000, "SEP")
        self.assertEqual(defl_same_year[0], 1.0)

        # Different year test
        defl_diff_year = cpi_deflator(1998, 2019, "SEP")
        self.assertAlmostEqual(defl_diff_year[0], 1.57279534)

    def test_avg_deflators(self):
        # Same year test
        defl_same_year = cpi_deflator(2000, 2000)
        self.assertEqual(defl_same_year[0], 1.0)

        # Different year test
        defl_diff_year = cpi_deflator(1998, 2019)
        self.assertAlmostEqual(defl_diff_year[0], 1.57202505)

    def test_invalid_years(self):
        self.assertRaises(KeyError, cpi_deflator, 1756, 2058)


# %% Tests for Survey of Consumer finances initial distributions
class test_SCF_dists(unittest.TestCase):
    def setUp(self):
        self.BaseYear = 1992

    def test_at_21(self):
        # Get stats for various groups and test them
        NoHS = income_wealth_dists_from_scf(
            self.BaseYear, age=21, education="NoHS", wave=1995
        )
        self.assertAlmostEqual(NoHS["kLogInitMean"], -1.0611984728537684)
        self.assertAlmostEqual(NoHS["kLogInitStd"], 1.475816500147777)
        self.assertAlmostEqual(NoHS["pLogInitMean"], 2.5413398571226233)
        self.assertAlmostEqual(NoHS["pLogInitStd"], 0.7264931123240703)

        HS = income_wealth_dists_from_scf(
            self.BaseYear, age=21, education="HS", wave=2013
        )
        self.assertAlmostEqual(HS["kLogInitMean"], -1.0812342937817578)
        self.assertAlmostEqual(HS["kLogInitStd"], 1.7526704743231725)
        self.assertAlmostEqual(HS["pLogInitMean"], 2.806605268756435)
        self.assertAlmostEqual(HS["pLogInitStd"], 0.6736467457859727)

        Coll = income_wealth_dists_from_scf(
            self.BaseYear, age=21, education="College", wave=2019
        )
        self.assertAlmostEqual(Coll["kLogInitMean"], -0.6837248150760165)
        self.assertAlmostEqual(Coll["kLogInitStd"], 0.8813676761170798)
        self.assertAlmostEqual(Coll["pLogInitMean"], 3.2790838587291127)
        self.assertAlmostEqual(Coll["pLogInitStd"], 0.746362502979793)

    def test_at_60(self):
        # Get stats for various groups and test them
        NoHS = income_wealth_dists_from_scf(
            self.BaseYear, age=60, education="NoHS", wave=1995
        )
        self.assertAlmostEqual(NoHS["kLogInitMean"], 0.1931578281432479)
        self.assertAlmostEqual(NoHS["kLogInitStd"], 1.6593916577375334)
        self.assertAlmostEqual(NoHS["pLogInitMean"], 3.3763953392998705)
        self.assertAlmostEqual(NoHS["pLogInitStd"], 0.61810580085094993)

        HS = income_wealth_dists_from_scf(
            self.BaseYear, age=60, education="HS", wave=2013
        )
        self.assertAlmostEqual(HS["kLogInitMean"], 0.6300862955841334)
        self.assertAlmostEqual(HS["kLogInitStd"], 1.7253736778036055)
        self.assertAlmostEqual(HS["pLogInitMean"], 3.462790681398899)
        self.assertAlmostEqual(HS["pLogInitStd"], 0.8179188962937205)

        Coll = income_wealth_dists_from_scf(
            self.BaseYear, age=60, education="College", wave=2019
        )
        self.assertAlmostEqual(Coll["kLogInitMean"], 1.643936802283761)
        self.assertAlmostEqual(Coll["kLogInitStd"], 1.2685135110865389)
        self.assertAlmostEqual(Coll["pLogInitMean"], 4.278905678818748)
        self.assertAlmostEqual(Coll["pLogInitStd"], 1.0776403992280614)

    def test_lifecycle_newborns_use_scf(self):
        # The SCF moments must reach the distributions newborns are drawn from
        from HARK.ConsumptionSaving.ConsIndShockModel import (
            IndShockConsumerType,
            init_lifecycle,
        )

        scf = income_wealth_dists_from_scf(
            base_year=1992, age=25, education="HS", wave=1995
        )
        agent = IndShockConsumerType(**init_lifecycle)
        for name in ("kLogInitMean", "kLogInitStd", "pLogInitStd"):
            self.assertAlmostEqual(getattr(agent, name), scf[name])


class test_get_ssa_life_tables(unittest.TestCase):
    def test_func(self):
        get_ssa_life_tables()


class test_parse_ssa_life_table(unittest.TestCase):
    def setUp(self):
        basic_params = {
            "min_age": 25,
            "max_age": 90,
        }
        self.base = basic_params

    def test_failures(self):
        bad_cross_sec = {"cross_sec": True}
        bad_cross_sec.update(self.base)
        self.assertRaises(TypeError, parse_ssa_life_table, **bad_cross_sec)
        bad_non_cross = {"cross_sec": False}
        bad_non_cross.update(self.base)
        self.assertRaises(TypeError, parse_ssa_life_table, **bad_non_cross)
