"""
This file implements unit tests for various functions in HARK.utilities
"""

import unittest
import numpy as np
import matplotlib.pyplot as plt
from HARK.models import PrefShockConsumerType

from HARK.utilities import (
    anderson_accelerate,
    make_assets_grid,
    get_gini,
    get_lorenz_shares,
    make_grid_exp_mult,
    calc_subpop_avg,
    kernel_regression,
    determine_platform,
    in_ipynb,
    find_gui,
    make_figs,
    files_in_dir,
    get_percentiles,
    NullFunc,
    apply_fun_to_vals,
    plot_func_slices,
)


class testMakeGridExpMult(unittest.TestCase):
    bot = 0.001
    top = 10.0
    N = 50

    def test_posititive_nesting(self):
        grid = make_grid_exp_mult(self.bot, self.top, self.N, timestonest=3)
        self.assertAlmostEqual(grid.size, self.N)
        self.assertAlmostEqual(grid[0], self.bot)
        self.assertAlmostEqual(grid[-1], self.top)

    def test_no_nesting(self):
        grid = make_grid_exp_mult(self.bot, self.top, self.N, timestonest=-1)
        self.assertAlmostEqual(grid.size, self.N)
        self.assertAlmostEqual(grid[0], self.bot)
        self.assertAlmostEqual(grid[-1], self.top)
        self.assertAlmostEqual(grid[1], (self.top - self.bot) / (self.N - 1) + self.bot)

    def test_log_nesting(self):
        grid = make_grid_exp_mult(self.bot, self.top, self.N, timestonest=0)
        self.assertAlmostEqual(grid.size, self.N)
        self.assertAlmostEqual(grid[0], self.bot)
        self.assertAlmostEqual(grid[-1], self.top)


class testGetLorenzShares(unittest.TestCase):
    data = 100.0 * np.random.rand(1000)

    def test_lorenz_default(self):
        out = get_lorenz_shares(self.data)
        self.assertAlmostEqual(out.size, 1)

    def test_lorenz_pctiles(self):
        out = get_lorenz_shares(self.data, percentiles=[0.2, 0.4, 0.6, 0.8])
        self.assertAlmostEqual(out.size, 4)
        self.assertTrue(np.all(out[1:] >= out[:-1]))

        self.assertRaises(
            ValueError, get_lorenz_shares, self.data, percentiles=[0.2, 1.1]
        )

    def test_lorenz_sorteds(self):
        out = get_lorenz_shares(
            np.sort(self.data), percentiles=[0.2, 0.4], presorted=True
        )
        self.assertAlmostEqual(out.size, 2)
        self.assertTrue(np.all(out[1:] >= out[:-1]))


class testGetGini(unittest.TestCase):
    def test_gini_known_values(self):
        # Every value the same, and one of four values holding the whole total
        self.assertAlmostEqual(get_gini(np.full(7, 3.0)), 0.0)
        self.assertAlmostEqual(get_gini(np.array([0.0, 0.0, 0.0, 5.0])), 0.75)

    def test_gini_is_the_mean_difference(self):
        # Half the mean absolute difference between two draws, over the mean
        data = np.array([1.0, 2.0, 2.0, 4.0, 11.0])
        pairs = np.abs(data[:, None] - data[None, :]).mean()
        self.assertAlmostEqual(get_gini(data), pairs / (2.0 * data.mean()))

    def test_gini_weights(self):
        # Integer weights count each value that many times
        weighted = get_gini(
            np.array([5.0, 1.0, 2.0]), weights=np.array([3.0, 2.0, 1.0])
        )
        repeated = get_gini(np.array([1.0, 1.0, 2.0, 5.0, 5.0, 5.0]))
        self.assertAlmostEqual(weighted, repeated)

    def test_gini_presorted(self):
        data = np.array([4.0, 1.0, 3.0, 9.0])
        self.assertAlmostEqual(get_gini(np.sort(data), presorted=True), get_gini(data))


class testSubpopAvg(unittest.TestCase):
    def test_calc_subpop(self):
        my_data = 200 * np.random.rand(1000)
        my_ref = 5 * np.random.rand(1000)
        my_cuts = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
        cond_avgs = calc_subpop_avg(my_data, my_ref, my_cuts)
        self.assertEqual(len(cond_avgs), len(my_cuts))

    def test_values(self):
        data = np.arange(1.0, 11.0)
        ref = data[::-1]  # reverses the order of the data
        avgs = calc_subpop_avg(data, ref, [(0.0, 1.0), (0.0, 0.2), (0.8, 1.0)])
        self.assertTrue(np.allclose(avgs, [5.5, 9.5, 1.5]))

    def test_weights(self):
        # An integer weight is equivalent to repeating the observation
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        weights = np.array([1, 1, 1, 1, 6])
        cuts = [(0.0, 1.0), (0.3, 0.5), (0.5, 1.0)]
        repeated = np.repeat(data, weights)
        avgs = calc_subpop_avg(data, data, cuts, weights=weights)
        self.assertTrue(np.allclose(avgs, calc_subpop_avg(repeated, repeated, cuts)))
        self.assertTrue(np.allclose(avgs, [4.0, 4.5, 5.0]))


class testGetPercentiles(unittest.TestCase):
    def test_default(self):
        X = np.array([5.0])
        out = get_percentiles(X)
        self.assertTrue(np.isnan(out))

        Y = np.sort(np.random.rand(100))
        out = get_percentiles(Y, percentiles=[0.2, 0.5, 0.8], presorted=True)
        self.assertTrue(out.size == 3)

        self.assertRaises(ValueError, get_percentiles, Y, percentiles=[0.5, 1.1])


class testKernelRegression(unittest.TestCase):
    def setUp(self):
        f = np.sqrt
        X = 10.0 * np.random.rand(1000)
        err = 0.3 * np.random.rand(1000) - 0.15
        Y = f(X) + err
        self.X = X
        self.Y = Y

    def test_regression(self):
        g = kernel_regression(self.X, self.Y, h=0.25)
        Q = 10 * np.random.rand(100)
        out = g(Q)
        self.assertTrue(np.all(np.isreal(out)))

    def test_triangle(self):
        g = kernel_regression(self.X, self.Y, kernel="hat")
        Q = 10 * np.random.rand(100)
        out = g(Q)
        self.assertTrue(np.all(np.isreal(out)))

    def test_inextant(self):
        self.assertRaises(
            ValueError, kernel_regression, self.X, self.Y, h=0.25, kernel="hate"
        )


class testEnvironmentStuff(unittest.TestCase):
    def setUp(self):
        self.pf = determine_platform()

    def testInPyNB(self):
        in_ipynb()

    def testFindGUI(self):
        find_gui()


class testEtc(unittest.TestCase):
    def test_asset_grid(self):
        # Test linear asset grid
        params = {
            "aXtraMin": 0.0,
            "aXtraMax": 1.0,
            "aXtraCount": 5,
            "aXtraExtra": None,
            "aXtraNestFac": -1,
        }

        aXtraGrid = make_assets_grid(**params)
        test = np.unique(np.diff(aXtraGrid).round(decimals=3))
        self.assertEqual(test.size, 1)

        params["aXtraNestFac"] = 2.5  # invalid
        self.assertRaises(ValueError, make_assets_grid, **params)

    def test_make_figs(self):
        # Test the make_figs() function with a trivial output
        plt.figure()
        plt.plot(np.linspace(1, 5, 40), np.linspace(4, 8, 40))
        make_figs("test", True, False, target_dir="")
        plt.clf()

    def test_files_in_dir(self):
        files_in_dir(".")

    def test_NullFunc(self):
        f = NullFunc()
        self.assertTrue(f() is None)
        self.assertTrue(np.isnan(f(5.0)))
        self.assertAlmostEqual(f.distance(f), 0.0)
        self.assertAlmostEqual(f.distance(np), 1000.0)
        self.assertAlmostEqual(f.distance(5), 1000.0)

    def test_apply_func_to_vals(self):
        def temp_func(x, y, z):
            return 3 * x + 4 * y + 2 * z

        W = np.random.rand(100)
        X = np.random.rand(100)
        Y = np.random.rand(100)
        Z = np.random.rand(100)

        my_dict = {
            "w": W,
            "x": X,
            "y": Y,
            "z": Z,
        }

        vals = temp_func(X, Y, Z)
        out = apply_fun_to_vals(temp_func, my_dict)
        self.assertTrue(np.all(vals == out))


class testPlotSlices(unittest.TestCase):
    def setUp(self):
        self.agent = PrefShockConsumerType(cycles=0)
        self.agent.solve()
        self.agent.unpack("cFunc")

    def test_basic(self):
        MyType = self.agent
        plot_func_slices(
            MyType.cFunc[0],
            -1.0,
            5.0,
            zmin=0.35,
            zmax=2.7,
            zn=31,
            xlabel=r"Normalized market resources $m_t$",
            ylabel=r"Normalized consumption $c_t$",
        )

    def test_Z_list(self):
        MyType = self.agent
        plot_func_slices(
            MyType.cFunc[0],
            0.35,
            2.7,
            Z=MyType.PrefShkDstn[0].atoms[0],
            xlabel=r"Normalized market resources $m_t$",
            ylabel=r"Normalized consumption $c_t$",
        )

    def test_axis_change(self):
        MyType = self.agent
        plot_func_slices(
            MyType.cFunc[0],
            0.35,
            2.7,
            xdim=1,
            zdim=0,
            zmin=0.1,
            zmax=3.0,
            zn=31,
            xlabel=r"Preference shock $\eta_t$",
            ylabel=r"Normalized consumption $c_t$",
        )

    def test_invalid(self):
        MyType = self.agent
        self.assertRaises(
            ValueError,
            plot_func_slices,
            MyType.cFunc[0],
            -1.0,
            5.0,
            xlabel=r"Normalized market resources $m_t$",
            ylabel=r"Normalized consumption $c_t$",
        )
        self.assertRaises(
            ValueError,
            plot_func_slices,
            MyType.cFunc[0],
            -1.0,
            5.0,
            zmin=3.35,
            zmax=2.7,
            zn=31,
            xlabel=r"Normalized market resources $m_t$",
            ylabel=r"Normalized consumption $c_t$",
        )
        self.assertRaises(
            ValueError,
            plot_func_slices,
            MyType.cFunc[0],
            -1.0,
            5.0,
            xdim=1,
            zmin=0.35,
            zmax=2.7,
            zn=31,
            xlabel=r"Normalized market resources $m_t$",
            ylabel=r"Normalized consumption $c_t$",
        )
        self.assertRaises(
            ValueError,
            plot_func_slices,
            MyType.cFunc[0],
            -1.0,
            5.0,
            zmin=0.35,
            zmax=2.7,
            zn=31,
            Z=MyType.PrefShkDstn[0].atoms[0],
            xlabel=r"Normalized market resources $m_t$",
            ylabel=r"Normalized consumption $c_t$",
        )


class testAndersonAccelerate(unittest.TestCase):
    def setUp(self):
        self.rates = np.array([0.99, 0.9, 0.5])
        self.shift = np.array([1.0, 2.0, 3.0])
        self.fixed_point = self.shift / (1.0 - self.rates)

    def sweep(self, x):
        return self.rates * x + self.shift

    def test_converges_a_slow_contraction_in_few_sweeps(self):
        x, info = anderson_accelerate(self.sweep, np.zeros(3), tol=1e-11)
        self.assertTrue(info["converged"])
        self.assertLess(info["sweeps"], 20)
        np.testing.assert_allclose(x, self.fixed_point, rtol=1e-8)

    def test_plain_iteration_is_much_slower(self):
        """With no memory the driver is plain iteration, which needs about
        2,500 sweeps at rate 0.99; the mixing must beat that by far."""
        _, plain = anderson_accelerate(self.sweep, np.zeros(3), depth=0, tol=1e-11)
        _, mixed = anderson_accelerate(self.sweep, np.zeros(3), tol=1e-11)
        self.assertTrue(plain["converged"])
        self.assertGreater(plain["sweeps"], 50 * mixed["sweeps"])

    def test_respects_bounds(self):
        lo = np.zeros(3)
        hi = self.fixed_point + 0.5
        x, info = anderson_accelerate(self.sweep, np.zeros(3), tol=1e-11, lo=lo, hi=hi)
        self.assertTrue(info["converged"])
        self.assertTrue(np.all(x >= lo) and np.all(x <= hi))

    def test_reports_failure_when_the_map_is_not_finite(self):
        x, info = anderson_accelerate(lambda v: v * np.nan, np.ones(2), tol=1e-11)
        self.assertFalse(info["converged"])
        self.assertEqual(info["sweeps"], 1)
        self.assertTrue(np.all(np.isfinite(x)))
