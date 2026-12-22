"""
This file implements unit tests for interpolation methods
"""

from HARK.interpolation import (
    _iter_unique_pairs,
    IdentityFunction,
    LinearInterp,
    CubicInterp,
    CubicHermiteInterp,
    LowerEnvelope,
    UpperEnvelope,
    BilinearInterp,
    TrilinearInterp,
    QuadlinearInterp,
    LinearInterpOnInterp1D,
    Curvilinear2DInterp,
    LowerEnvelope2D,
    VariableLowerBoundFunc2D,
    VariableLowerBoundFunc3D,
    LinearInterpOnInterp2D,
    BilinearInterpOnInterp1D,
    LowerEnvelope3D,
    TrilinearInterpOnInterp1D,
    BilinearInterpOnInterp2D,
    ConstantFunction,
    ValueFuncCRRA,
    MargValueFuncCRRA,
    MargMargValueFuncCRRA,
    HARKinterpolator1D,
)

import numpy as np
import pickle
import unittest
from copy import deepcopy

from HARK.numba_tools import cubic_interp_fast
from tests import HARK_PRECISION


class TestInterp1D(unittest.TestCase):
    """
    A class for testing subclasses of HARKinterpolator1D. To use it, define a subclass
    of this class and give it the class to be tested in the attribute interpolator_.
    Also define a method called make_interpolant that builds an interpolant for the
    test function stored in attribute function.
    """

    tol = 1e-6  # change this at the subclass level if necessary

    def setUp(self):
        """
        The test function for 1D interpolators is the natural log function.
        """
        f = np.log
        X = np.linspace(1.5, 15.0, 100)
        fX = f(X)
        self.function = f
        self.test_vals = X
        self.targets = fX
        self.make_interpolant()

    def make_interpolant(self):
        """
        Each subclass needs to overwrite this method with one that *actually*
        constructs an interpolant based on the function.
        """
        self.interpolant = None  # This is so the base class can "pass" tests

    def test_eval(self):
        if self.interpolant is None:
            return
        output = self.interpolant(self.test_vals)
        diffs = output - self.targets
        acc = np.mean(np.abs(diffs))
        self.assertTrue(acc < self.tol)

    def test_der(self):
        if self.interpolant is None:
            return

        derivs = self.interpolant.derivative(self.test_vals)
        checks = HARKinterpolator1D._der(self.interpolant, self.test_vals)

        self.assertTrue(np.all(np.logical_not(np.isnan(derivs))))
        self.assertTrue(np.all(np.logical_not(np.isinf(derivs))))
        np.testing.assert_allclose(derivs, checks, 1e-5)

    def test_eval_and_der(self):
        if self.interpolant is None:
            return
        output = self.interpolant(self.test_vals)
        vals, ders = self.interpolant.eval_with_derivative(self.test_vals)
        checks, d_checks = HARKinterpolator1D._evalAndDer(
            self.interpolant, self.test_vals
        )
        self.assertTrue(np.all(np.logical_not(np.isnan(ders))))
        self.assertTrue(np.all(np.logical_not(np.isinf(ders))))
        self.assertTrue(np.all(np.isclose(output, vals)))
        np.testing.assert_almost_equal(ders, d_checks, HARK_PRECISION)


class TestInterp2D(unittest.TestCase):
    """
    A class for testing subclasses of HARKinterpolator2D. To use it, define a subclass
    of this class and give it the class to be tested in the attribute interpolator_.
    Also define a method called make_interpolant that builds an interpolant for the
    test function stored in attribute function.
    """

    tol = 1e-6  # change this at the subclass level if necessary

    def setUp(self):
        """
        The test function for 2D interpolators is f(x,y) = log(3x + 5y)
        """
        f = lambda x, y: np.log(3 * x + 5 * y)
        RNG = np.random.RandomState(seed=10212026)
        N = 500
        X = 8 * RNG.rand(N) + 0.5  # 0.5 to 8.5
        Y = 4 * RNG.rand(N) + 0.2  # 0.2 to 4.2
        fXY = f(X, Y)
        self.function = f
        self.test_vals = (X, Y)
        self.targets = fXY
        self.make_interpolant()

    def make_interpolant(self):
        """
        Each subclass needs to overwrite this method with one that *actually*
        constructs an interpolant based on the function.
        """
        self.interpolant = None  # This is so the base class can "pass" tests

    def test_eval(self):
        if self.interpolant is None:
            return
        output = self.interpolant(*self.test_vals)
        diffs = output - self.targets
        acc = np.mean(np.abs(diffs))
        self.assertTrue(acc < self.tol)

    def test_derX(self):
        if self.interpolant is None:
            return

        derivs = self.interpolant.derivativeX(*self.test_vals)
        base = type(self.interpolant).__bases__[-1]
        checks = base._derX(self.interpolant, *self.test_vals)

        self.assertTrue(np.all(np.logical_not(np.isnan(derivs))))
        self.assertTrue(np.all(np.logical_not(np.isinf(derivs))))
        np.testing.assert_almost_equal(derivs, checks, HARK_PRECISION)

    def test_derY(self):
        if self.interpolant is None:
            return

        derivs = self.interpolant.derivativeY(*self.test_vals)
        base = type(self.interpolant).__bases__[-1]
        checks = base._derY(self.interpolant, *self.test_vals)

        self.assertTrue(np.all(np.logical_not(np.isnan(derivs))))
        self.assertTrue(np.all(np.logical_not(np.isinf(derivs))))
        np.testing.assert_almost_equal(derivs, checks, HARK_PRECISION)


class TestInterp3D(TestInterp2D):
    """
    A class for testing subclasses of HARKinterpolator3D. To use it, define a subclass
    of this class and give it the class to be tested in the attribute interpolator_.
    Also define a method called make_interpolant that builds an interpolant for the
    test function stored in attribute function.
    """

    tol = 1e-5  # change this at the subclass level if necessary

    def setUp(self):
        """
        The test function for 3D interpolators is f(x,y) = sqrt(3x + 5y + 2z)
        """
        f = lambda x, y, z: np.sqrt(3 * x + 5 * y + 2 * z)
        RNG = np.random.RandomState(seed=67676767)
        N = 500
        X = 8 * RNG.rand(N) + 0.5  # 0.5 to 8.5
        Y = 4 * RNG.rand(N) + 0.2  # 0.2 to 4.2
        Z = 6 * RNG.rand(N) + 0.3  # 0.3 to 6.3
        fXYZ = f(X, Y, Z)
        self.function = f
        self.test_vals = (X, Y, Z)
        self.targets = fXYZ
        self.make_interpolant()

    def test_derZ(self):
        if self.interpolant is None:
            return

        derivs = self.interpolant.derivativeZ(*self.test_vals)
        base = type(self.interpolant).__bases__[-1]
        checks = base._derZ(self.interpolant, *self.test_vals)

        self.assertTrue(np.all(np.logical_not(np.isnan(derivs))))
        self.assertTrue(np.all(np.logical_not(np.isinf(derivs))))
        np.testing.assert_almost_equal(derivs, checks, HARK_PRECISION)


class TestInterp4D(TestInterp3D):
    """
    A class for testing subclasses of HARKinterpolator4D. To use it, define a subclass
    of this class and give it the class to be tested in the attribute interpolator_.
    Also define a method called make_interpolant that builds an interpolant for the
    test function stored in attribute function.
    """

    tol = 5e-4  # change this at the subclass level if necessary
    # It is set to low accuracy because otherwise tests would take forever

    def setUp(self):
        """
        The test function for 4D interpolators is f(x,y) = sqrt(4w + 3x + 5y + 2z)
        """
        f = lambda w, x, y, z: np.sqrt(4 * w + 3 * x + 5 * y + 2 * z)
        RNG = np.random.RandomState(seed=2222222)
        N = 500
        W = 5 * RNG.rand(N) + 0.4  # 0.4 to 5.4
        X = 8 * RNG.rand(N) + 0.5  # 0.5 to 8.5
        Y = 4 * RNG.rand(N) + 0.2  # 0.2 to 4.2
        Z = 6 * RNG.rand(N) + 0.3  # 0.3 to 6.3
        fWXYZ = f(W, X, Y, Z)
        self.function = f
        self.test_vals = (W, X, Y, Z)
        self.targets = fWXYZ
        self.make_interpolant()

    def test_derW(self):
        if self.interpolant is None:
            return

        derivs = self.interpolant.derivativeW(*self.test_vals)
        base = type(self.interpolant).__bases__[-1]
        checks = base._derW(self.interpolant, *self.test_vals)

        self.assertTrue(np.all(np.logical_not(np.isnan(derivs))))
        self.assertTrue(np.all(np.logical_not(np.isinf(derivs))))
        np.testing.assert_almost_equal(derivs, checks, HARK_PRECISION)


###############################################################################


class TestLinearInterp(TestInterp1D):
    interpolator_ = LinearInterp
    tol = 1e-5

    def make_interpolant(self):
        bot = 0.001
        top = 20.0
        order = 3.0
        x_grid = (top - bot) * np.linspace(0.0, 1.0, 501) ** order + bot
        y_grid = self.function(x_grid)
        self.interpolant = self.interpolator_(x_grid, y_grid)


class TestCubicInterp(TestInterp1D):
    interpolator_ = CubicInterp

    def make_interpolant(self):
        bot = 0.001
        top = 20.0
        order = 3.0
        x_grid = (top - bot) * np.linspace(0.0, 1.0, 201) ** order + bot
        y_grid = self.function(x_grid)
        dydx_grid = x_grid ** (-1.0)  # derivative of log
        self.interpolant = self.interpolator_(x_grid, y_grid, dydx_grid)


class TestCubicHermiteInterp(TestCubicInterp):
    interpolator_ = CubicHermiteInterp


class TestCubicHermiteLinearSegment(unittest.TestCase):
    def test_set_linear_segment(self):
        """The patched segment is the chord between its knots, with one-sided
        slopes at them. Other segments are untouched. Pickling and deepcopy of a
        patched instance are tested in testsCubicHermiteInterpSerialization."""
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = x**2
        dydx = 2.0 * x
        f = CubicHermiteInterp(x, y, dydx)  # reproduces x ** 2 exactly
        g = CubicHermiteInterp(x, y, dydx)
        g.set_linear_segment(1)
        t = np.linspace(1.0, 2.0, 11)
        np.testing.assert_allclose(g(t), 1.0 + 3.0 * (t - 1.0), rtol=0, atol=1e-14)
        np.testing.assert_allclose(g.derivative(t[1:-1]), 3.0, rtol=0, atol=1e-12)
        s = np.array([0.25, 0.75, 2.25, 2.75])
        np.testing.assert_allclose(g(s), f(s), rtol=0, atol=1e-14)
        np.testing.assert_allclose(g.derivative(s), f.derivative(s), rtol=0, atol=1e-12)
        self.assertAlmostEqual(
            g.derivative(1.0 - 1e-9), 2.0, places=6
        )  # outside slopes kept
        self.assertAlmostEqual(g.derivative(2.0 + 1e-9), 4.0, places=6)
        with self.assertRaises(IndexError):
            g.set_linear_segment(3)

    def test_state_recorded_by_earlier_versions_loads(self):
        """A pickle from a version that recorded the patched segments in
        _linear_segments restores the chord from coeffs all the same."""
        x = np.array([0.0, 1.0, 2.0, 3.0])
        g = CubicHermiteInterp(x, x**2, 2.0 * x)
        g.set_linear_segment(1)
        state = g.__getstate__()
        state["_linear_segments"] = [1]
        h = CubicHermiteInterp.__new__(CubicHermiteInterp)
        h.__setstate__(state)
        t = np.linspace(0.0, 3.0, 31)
        np.testing.assert_array_equal(h(t), g(t))
        np.testing.assert_array_equal(h.derivative(t), g.derivative(t))


class TestCubicHermitePowerSegment(unittest.TestCase):
    """set_power_segment: a segment whose slope leaves its left knot's like a
    power of the distance, the power set by the secant."""

    power = 0.3

    def function(self, x):
        # the line y = x up to zero, then a slope 1 - x ** power, which leaves
        # one like a power below one: its second derivative is infinite at zero
        x = np.asarray(x, dtype=float)
        above = np.maximum(x, 0.0)
        return x - above ** (self.power + 1.0) / (self.power + 1.0)

    def slope(self, x):
        return 1.0 - np.maximum(np.asarray(x, dtype=float), 0.0) ** self.power

    def setUp(self):
        self.x = np.array([-1.0, 0.0, 0.5, 1.0])
        self.y = self.function(self.x)
        self.dydx = self.slope(self.x)
        self.cubic = CubicHermiteInterp(self.x, self.y, self.dydx)
        self.patched = CubicHermiteInterp(self.x, self.y, self.dydx)
        self.patched.set_power_segment(1)
        self.inside = np.linspace(0.0, 0.5, 41)[1:-1]

    def test_reproduces_a_power(self):
        """The segment recovers the power from the secant, and with it the
        function and its slope."""
        self.assertAlmostEqual(self.patched.power_segments[1], self.power, places=12)
        np.testing.assert_allclose(
            self.patched(self.inside), self.function(self.inside), rtol=0, atol=1e-14
        )
        np.testing.assert_allclose(
            self.patched.derivative(self.inside),
            self.slope(self.inside),
            rtol=0,
            atol=1e-13,
        )
        y, dydx = self.patched.eval_with_derivative(self.inside)
        np.testing.assert_array_equal(y, self.patched(self.inside))
        np.testing.assert_array_equal(dydx, self.patched.derivative(self.inside))

    def test_concave_where_the_cubic_is_not(self):
        """The data are concave, the cubic through them is not, and the power
        segment's slope falls throughout."""
        left, right = self.dydx[1], self.dydx[2]
        secant = (self.y[2] - self.y[1]) / (self.x[2] - self.x[1])
        self.assertTrue(left > secant > right)
        self.assertFalse((left + 2.0 * right) / 3.0 <= secant)  # the cubic's test
        self.assertTrue(np.any(np.diff(self.cubic.derivative(self.inside)) > 0.0))
        self.assertTrue(np.all(np.diff(self.patched.derivative(self.inside)) < 0.0))
        self.assertTrue(np.all(self.patched.derivative(self.inside) < left))
        self.assertTrue(np.all(self.patched.derivative(self.inside) > right))

    def test_knots_and_other_segments(self):
        """The knots keep their levels and slopes, and the other segments their
        cubics."""
        np.testing.assert_array_equal(self.patched(self.x), self.y)
        np.testing.assert_array_equal(self.patched.derivative(self.x), self.dydx)
        elsewhere = np.array([-0.75, -0.25, 0.625, 0.875])
        np.testing.assert_array_equal(self.patched(elsewhere), self.cubic(elsewhere))
        np.testing.assert_array_equal(
            self.patched.derivative(elsewhere), self.cubic.derivative(elsewhere)
        )
        # continuous into the knots from inside the segment
        for knot, level in ((0.0, self.y[1]), (0.5, self.y[2])):
            near = knot + (1e-12 if knot == 0.0 else -1e-12)
            self.assertAlmostEqual(float(self.patched(near)), level, places=11)

    def test_convex_data(self):
        """Slopes that rise take the mirrored shape."""
        g = CubicHermiteInterp(self.x, -self.y, -self.dydx)
        g.set_power_segment(1)
        np.testing.assert_allclose(
            g(self.inside), -self.function(self.inside), rtol=0, atol=1e-14
        )
        self.assertTrue(np.all(np.diff(g.derivative(self.inside)) > 0.0))

    def test_refusals(self):
        """A segment outside the grid, and a secant that is not strictly between
        the slopes at its knots."""
        with self.assertRaises(IndexError):
            self.patched.set_power_segment(3)
        with self.assertRaises(ValueError):
            self.patched.set_power_segment(0)  # the line: slopes and secant all one
        self.assertEqual(list(self.patched.power_segments), [1])

    def test_a_line_replaces_it(self):
        """set_linear_segment on the same segment takes its place."""
        self.patched.set_linear_segment(1)
        self.assertEqual(self.patched.power_segments, {})
        secant = (self.y[2] - self.y[1]) / (self.x[2] - self.x[1])
        np.testing.assert_allclose(
            self.patched(self.inside), secant * self.inside, rtol=0, atol=1e-14
        )


class TestLowerEnvelope(TestInterp1D):
    interpolator_ = LowerEnvelope
    tol = 1e-5

    def make_interpolant(self):
        # This class can't really be tested with this structure, so...
        temp = TestLinearInterp()
        temp.setUp()
        base_func = temp.interpolant
        high_func = lambda x: self.function(x) + 2.0  # always higher
        self.interpolant = self.interpolator_(base_func, high_func)


class TestUpperEnvelope(TestInterp1D):
    interpolator_ = UpperEnvelope
    tol = 1e-5

    def make_interpolant(self):
        # This class can't really be tested with this structure, so...
        temp = TestLinearInterp()
        temp.setUp()
        base_func = temp.interpolant
        low_func = lambda x: self.function(x) - 2.0  # always lower
        self.interpolant = self.interpolator_(base_func, low_func)


###############################################################################


class TestBilinearInterp(TestInterp2D):
    interpolator_ = BilinearInterp
    tol = 1e-5

    def make_interpolant(self):
        xbot = 0.3
        xtop = 10.0
        xorder = 3.0
        ybot = 0.1
        ytop = 6.0
        yorder = 2.5
        x_grid = (xtop - xbot) * np.linspace(0.0, 1.0, 401) ** xorder + xbot
        y_grid = (ytop - ybot) * np.linspace(0.0, 1.0, 301) ** yorder + ybot
        xmesh, ymesh = np.meshgrid(x_grid, y_grid, indexing="ij")
        values = self.function(xmesh, ymesh)
        self.interpolant = self.interpolator_(values, x_grid, y_grid)


class TestLinearInterpOnInterp1D(TestInterp2D):
    interpolator_ = LinearInterpOnInterp1D
    tol = 2e-5

    def make_interpolant(self):
        xbot = 0.3
        xtop = 10.0
        xorder = 3.0
        ybot = 0.1
        ytop = 6.0
        yorder = 2.5
        y_grid = (ytop - ybot) * np.linspace(0.0, 1.0, 301) ** yorder + ybot
        x_interpolators = []
        RNG = np.random.RandomState(seed=8675309)
        for j in range(y_grid.size):
            temp = np.sort(RNG.rand(401))
            x_grid = (xtop - xbot) * temp**xorder + xbot
            f_temp = self.function(x_grid, y_grid[j] * np.ones_like(x_grid))
            x_interpolators.append(LinearInterp(x_grid, f_temp))
        self.interpolant = self.interpolator_(x_interpolators, y_grid)


class TestCurvilinear2DInterp(TestInterp2D):
    interpolator_ = Curvilinear2DInterp
    tol = 1e-4

    def make_interpolant(self):
        xbot = 0.3
        xtop = 10.0
        ybot = 0.1
        ytop = 6.0
        x_grid = np.linspace(xbot, xtop, 401)
        y_grid = np.linspace(ybot, ytop, 301)
        xmesh, ymesh = np.meshgrid(x_grid, y_grid, indexing="ij")
        RNG = np.random.RandomState(seed=5318008)
        x_adj = 0.005 * RNG.rand(401, 301) - 0.0025
        y_adj = 0.004 * RNG.rand(401, 301) - 0.002
        xmesh += x_adj
        ymesh += y_adj
        values = self.function(xmesh, ymesh)
        self.interpolant = self.interpolator_(values, xmesh, ymesh)


class TestCurvilinear2DInterpSectorSearch(unittest.TestCase):
    """A point's value does not depend on the other points in the call (issue #1864)."""

    def test_nan_vertex_does_not_hold_later_points(self):
        # a 5 by 3 grid whose corner sector has two nan vertices: the search for
        # (0.1, 0.5) ends there, and a search for (0.9, 0.5) started from there
        # would stop there too
        x = np.tile(np.array([[0.0], [0.25], [0.5], [0.75], [1.0]]), (1, 3))
        y = np.array(
            [
                [0.0, 0.6, 1.0],
                [0.0, 0.6, 1.0],
                [0.0, 0.6, 1.0],
                [0.0, 0.4, 1.0],
                [0.0, 0.4, 1.0],
            ]
        )
        x[1, 0] = np.nan
        y[1, 0] = np.nan
        y[0, 0] = np.nan
        interp = Curvilinear2DInterp(x + 2.0 * y, x, y)
        xq = np.array([0.1, 0.9])
        yq = np.array([0.5, 0.5])
        together = interp(xq, yq)
        alone = interp(xq[1:], yq[1:])
        self.assertAlmostEqual(alone[0], 1.9)
        self.assertAlmostEqual(together[1], alone[0])


class TestLowerEnvelope2D(TestInterp2D):
    interpolator_ = LowerEnvelope2D
    tol = 2e-5

    def make_interpolant(self):
        # This is a pretty trivial class, and one that can't readily be tested
        # with the base test function, so...
        temp = TestBilinearInterp()
        temp.setUp()
        base_func = temp.interpolant
        high_func = lambda x, y: self.function(x, y) + 2.0  # always higher
        self.interpolant = LowerEnvelope2D(base_func, high_func)


class TestVariableLowerBoundFunc2D(TestInterp2D):
    interpolator_ = VariableLowerBoundFunc2D
    tol = 2e-5

    def make_interpolant(self):
        # Testing with a non-variable lower bound to make this work
        temp = TestBilinearInterp()
        temp.setUp()
        base_func = temp.interpolant
        lower_bound = ConstantFunction(0.0)
        self.interpolant = self.interpolator_(base_func, lower_bound)


###############################################################################


class TestTrilinearInterp(TestInterp3D):
    interpolator_ = TrilinearInterp

    def make_interpolant(self):
        xbot = 0.3
        xtop = 10.0
        xorder = 3.0
        ybot = 0.1
        ytop = 6.0
        yorder = 2.5
        zbot = 0.1
        ztop = 7.0
        zorder = 2.7
        x_grid = (xtop - xbot) * np.linspace(0.0, 1.0, 401) ** xorder + xbot
        y_grid = (ytop - ybot) * np.linspace(0.0, 1.0, 301) ** yorder + ybot
        z_grid = (ztop - zbot) * np.linspace(0.0, 1.0, 351) ** zorder + zbot
        xmesh, ymesh, zmesh = np.meshgrid(x_grid, y_grid, z_grid, indexing="ij")
        values = self.function(xmesh, ymesh, zmesh)
        self.interpolant = self.interpolator_(values, x_grid, y_grid, z_grid)


class TestLinearInterpOnInterp2D(TestInterp3D):
    interpolator_ = LinearInterpOnInterp2D

    def make_interpolant(self):
        # I'm not going to futz with making different interpolants in each layer
        temp = TestTrilinearInterp()
        temp.setUp()
        values = temp.interpolant.f_values
        x_grid = temp.interpolant.x_list
        y_grid = temp.interpolant.y_list
        z_grid = temp.interpolant.z_list
        xy_interpolators = []
        for j in range(z_grid.size):
            xy_interpolators.append(BilinearInterp(values[:, :, j], x_grid, y_grid))
        self.interpolant = self.interpolator_(xy_interpolators, z_grid)


class TestBilinearInterpOnInterp1D(TestInterp3D):
    interpolator_ = BilinearInterpOnInterp1D

    def make_interpolant(self):
        # I'm not going to futz with making different interpolants in each layer
        temp = TestTrilinearInterp()
        temp.setUp()
        values = temp.interpolant.f_values
        x_grid = temp.interpolant.x_list
        y_grid = temp.interpolant.y_list
        z_grid = temp.interpolant.z_list
        x_interpolators = []
        for i in range(y_grid.size):
            temp_list = []
            for j in range(z_grid.size):
                temp_list.append(LinearInterp(x_grid, values[:, i, j]))
            x_interpolators.append(temp_list)
        self.interpolant = self.interpolator_(x_interpolators, y_grid, z_grid)


class TestLowerEnvelope3D(TestInterp3D):
    interpolator_ = LowerEnvelope3D

    def make_interpolant(self):
        # Lower envelope classes aren't well suited to testing, so we'll do this...
        temp = TestTrilinearInterp()
        temp.setUp()
        base_func = temp.interpolant
        high_func = lambda x, y, z: base_func(x, y, z) + 2.0  # always higher
        self.interpolant = self.interpolator_(base_func, high_func)


class TestVariableLowerBoundFunc3D(TestInterp3D):
    interpolator_ = VariableLowerBoundFunc3D

    def make_interpolant(self):
        # Testing with a non-variable lower bound to make this work
        temp = TestTrilinearInterp()
        temp.setUp()
        base_func = temp.interpolant
        lower_bound = ConstantFunction(0.0)
        self.interpolant = self.interpolator_(base_func, lower_bound)


###############################################################################


class TestQuadlinearInterp(TestInterp4D):
    interpolator_ = QuadlinearInterp

    def make_interpolant(self):
        # Going to use many fewer gridpoints than before
        wbot = 0.3
        wtop = 6.0
        worder = 2.2
        xbot = 0.3
        xtop = 10.0
        xorder = 2.8
        ybot = 0.1
        ytop = 6.0
        yorder = 2.5
        zbot = 0.1
        ztop = 7.0
        zorder = 2.7
        w_grid = (wtop - wbot) * np.linspace(0.0, 1.0, 46) ** worder + wbot
        x_grid = (xtop - xbot) * np.linspace(0.0, 1.0, 41) ** xorder + xbot
        y_grid = (ytop - ybot) * np.linspace(0.0, 1.0, 31) ** yorder + ybot
        z_grid = (ztop - zbot) * np.linspace(0.0, 1.0, 36) ** zorder + zbot
        wmesh, xmesh, ymesh, zmesh = np.meshgrid(
            w_grid, x_grid, y_grid, z_grid, indexing="ij"
        )
        values = self.function(wmesh, xmesh, ymesh, zmesh)
        self.interpolant = self.interpolator_(values, w_grid, x_grid, y_grid, z_grid)


class TestTrilinearInterpOnInterp1D(TestInterp4D):
    interpolator_ = TrilinearInterpOnInterp1D
    tol = 6e-4  # test *barely* fails with 5e-4

    def make_interpolant(self):
        wbot = 0.3
        wtop = 6.0
        worder = 2.2
        xbot = 0.3
        xtop = 10.0
        xorder = 2.8
        ybot = 0.1
        ytop = 6.0
        yorder = 2.5
        zbot = 0.1
        ztop = 7.0
        zorder = 2.7
        RNG = np.random.RandomState(seed=31415926)
        x_grid = (xtop - xbot) * np.linspace(0.0, 1.0, 41) ** xorder + xbot
        y_grid = (ytop - ybot) * np.linspace(0.0, 1.0, 31) ** yorder + ybot
        z_grid = (ztop - zbot) * np.linspace(0.0, 1.0, 36) ** zorder + zbot
        w_interpolators = []
        for i in range(x_grid.size):
            x = x_grid[i]
            outer_list = []
            for j in range(y_grid.size):
                y = y_grid[j]
                temp_list = []
                for k in range(z_grid.size):
                    z = z_grid[k]
                    w_grid = (wtop - wbot) * np.sort(RNG.rand(46)) ** worder + wbot
                    temp_list.append(
                        LinearInterp(w_grid, self.function(w_grid, x, y, z))
                    )
                outer_list.append(temp_list)
            w_interpolators.append(outer_list)
        self.interpolant = self.interpolator_(w_interpolators, x_grid, y_grid, z_grid)


class TestBilinearInterpOnInterp2D(TestInterp4D):
    interpolator_ = BilinearInterpOnInterp2D

    def make_interpolant(self):
        # I'm not going to futz with different values for the layers here
        temp = TestQuadlinearInterp()
        temp.setUp()
        w_grid = temp.interpolant.w_list
        x_grid = temp.interpolant.x_list
        y_grid = temp.interpolant.y_list
        z_grid = temp.interpolant.z_list
        values = temp.interpolant.f_values
        wx_interpolators = []
        for j in range(y_grid.size):
            temp_list = []
            for k in range(z_grid.size):
                temp_list.append(BilinearInterp(values[:, :, j, k], w_grid, x_grid))
            wx_interpolators.append(temp_list)
        self.interpolant = self.interpolator_(wx_interpolators, y_grid, z_grid)


###############################################################################


class testsLinearInterp(unittest.TestCase):
    """tests for LinearInterp, currently tests for uneven length of
    x and y with user input as lists, arrays, arrays with column orientation
    """

    def setUp(self):
        self.x_list = [1, 2, 3]
        self.y_list = [3, 4]
        self.z_list = [3, 4, 5]
        self.x_array = np.array(self.x_list)
        self.y_array = np.array(self.y_list)
        self.z_array = np.array(self.z_list)
        self.x_array_t = self.x_array.reshape(len(self.x_array), 1)
        self.y_array_t = self.y_array.reshape(len(self.y_array), 1)
        self.z_array_t = self.z_array.reshape(len(self.z_array), 1)

    def test_uneven_length(self):
        self.assertRaises(ValueError, LinearInterp, self.x_list, self.y_list)
        self.assertRaises(ValueError, LinearInterp, self.x_array, self.y_array)
        self.assertRaises(ValueError, LinearInterp, self.x_array_t, self.y_array_t)

    def test_same_length(self):
        linear = LinearInterp(self.x_list, self.z_list)
        self.assertEqual(linear(1.5), 3.5)
        linear = LinearInterp(self.x_array, self.z_array)
        self.assertEqual(linear(1.5), 3.5)
        linear = LinearInterp(self.x_array_t, self.z_array_t)
        self.assertEqual(linear(1.5), 3.5)

    def testPreCompute(self):
        f = LinearInterp(self.x_array, self.z_array, lower_extrap=True)
        g = LinearInterp(
            self.x_array, self.z_array, lower_extrap=True, pre_compute=True
        )
        X = np.linspace(0.0, 4.0, 101)
        self.assertTrue(np.all(np.isclose(f(X), g(X))))

    def testIndexer(self):
        bot = 1.0
        top = 10.0
        N = 30
        order = 2.5
        grid = (top - bot) * np.linspace(0.0, 1.0, N) ** order + bot

        def my_indexer(x):
            below = x < bot
            above = x > top
            these = np.logical_not(np.logical_or(below, above))
            i = np.zeros_like(x, dtype=int)
            i[these] = np.ceil(
                (N - 1) * ((x[these] - bot) / (top - bot)) ** (1.0 / order)
            )
            i[below] = 1
            i[above] = N - 1
            return i

        f = np.log
        data = f(grid)
        g = LinearInterp(grid, data)  # default indexing with searchsorted
        h = LinearInterp(grid, data, indexer=my_indexer)  # custom indexing

        X = np.linspace(2, 11, 101)
        self.assertTrue(np.all(np.isclose(g(X), h(X))))


class testsLinearUpperExtrapolation(unittest.TestCase):
    """Above the grid, LinearInterp decays toward the limiting line y = b + m * x
    where the gap to it is shrinking at the top gridpoint, and otherwise extends
    the top segment."""

    x_list = np.array([0.0, 1.0, 2.0])
    # (y_list, intercept b, slope m)
    shrinking = {
        "below the line": ([0.0, 1.0, 2.0], 1.0, 0.75),
        "above the line": ([0.0, 1.0, 1.5], -2.0, 1.0),
    }
    growing = {
        "below the line": ([0.0, 1.0, 1.5], 1.0, 1.0),
        "above the line": ([0.0, 1.0, 2.5], -1.0, 1.0),
    }

    def test_decays_where_the_gap_is_shrinking(self):
        for label, (y, b, m) in self.shrinking.items():
            with self.subTest(label):
                f = LinearInterp(self.x_list, y, b, m)
                self.assertAlmostEqual(f(2.0 + 1e-9), y[-1], 8)
                self.assertAlmostEqual(f.derivative(2.0 + 1e-9), y[-1] - y[-2], 8)
                self.assertAlmostEqual(f(200.0), b + m * 200.0, 9)

    def test_extends_the_top_segment_where_the_gap_is_growing(self):
        x = np.array([2.5, 10.0, 200.0])
        for label, (y, b, m) in self.growing.items():
            with self.subTest(label):
                f = LinearInterp(self.x_list, y, b, m)
                top_slope = y[-1] - y[-2]
                np.testing.assert_allclose(f(x), y[-1] + top_slope * (x - 2.0))
                np.testing.assert_allclose(f.derivative(x), top_slope)

    def test_the_form_does_not_depend_on_how_close_the_slopes_are(self):
        # A gap of one at the top, and top slopes close to the line's, on either
        # side of the relative difference of 1e-5 at which the form once changed
        m, far = 0.05, 2e6
        gaps = []
        for closeness in (0.99e-5, 1.01e-5):
            y_top = 100.0 * m * (1.0 + closeness)
            b = 1.0 + y_top - 100.0 * m
            f = LinearInterp([0.0, 100.0], [0.0, y_top], b, m)
            gaps.append(b + m * far - f(far))
        np.testing.assert_allclose(gaps, np.exp([-0.99, -1.01]), rtol=1e-3)

    def test_a_function_on_the_line_stays_on_it(self):
        # Consumption without risk is its own limiting line. One rounding error in
        # its top value makes the gap to that line seem to grow at the top
        m, h = 0.04, 100.0
        x_list = np.linspace(0.0, 1000.0, 1001)
        x = np.array([1.1e3, 1e4, 1e6])
        for direction in (-np.inf, np.inf):
            with self.subTest(direction=direction):
                y_list = m * (x_list + h)
                y_list[-1] = np.nextafter(y_list[-1], direction)
                f = LinearInterp(x_list, y_list, m * h, m)
                np.testing.assert_allclose(f(x), m * (x + h), rtol=1e-9)


class testsCubicHermiteInterp(unittest.TestCase):
    """tests for CubicHermiteInterp, currently tests for uneven length of
    x, y and derivative with user input as lists, arrays, arrays with column orientation
    """

    def setUp(self):
        self.x_list = [1, 2, 3]
        self.y_list = [1, 4]
        self.dydx_list = [2, 4, 6]
        self.z_list = [1, 4, 9]
        self.x_array = np.array(self.x_list)
        self.y_array = np.array(self.y_list)
        self.dydx_array = np.array(self.dydx_list)
        self.z_array = np.array(self.z_list)
        self.x_array_t = self.x_array.reshape(len(self.x_array), 1)
        self.y_array_t = self.y_array.reshape(len(self.y_array), 1)
        self.dydx_array_t = self.dydx_array.reshape(len(self.dydx_array), 1)
        self.z_array_t = self.z_array.reshape(len(self.z_array), 1)

    def test_uneven_length(self):
        self.assertRaises(
            ValueError, CubicHermiteInterp, self.x_list, self.y_list, self.dydx_list
        )
        self.assertRaises(
            ValueError, CubicHermiteInterp, self.x_array, self.y_array, self.dydx_array
        )
        self.assertRaises(
            ValueError,
            CubicHermiteInterp,
            self.x_array_t,
            self.y_array_t,
            self.dydx_array_t,
        )

    def test_same_length(self):
        cube = CubicHermiteInterp(self.x_list, self.z_list, self.dydx_list)
        self.assertEqual(cube(1.5), 2.25)
        cube = CubicHermiteInterp(self.x_array, self.z_array, self.dydx_array)
        self.assertEqual(cube(1.5), 2.25)
        cube = CubicHermiteInterp(self.x_array_t, self.z_array_t, self.dydx_array_t)
        self.assertEqual(cube(1.5), 2.25)


class testsCubicInterpKnots(unittest.TestCase):
    """CubicInterp must reproduce y_list and dydx_list at both end knots, also
    when a limiting linear function leaves a gap at the top knot."""

    def setUp(self):
        self.x_list = np.array([0.0, 1.0, 2.0])
        self.y_list = np.array([0.0, 1.0, 2.0])
        self.dydx_list = np.array([1.0, 1.0, 0.5])
        # gap = 1.0 * 2.0 + 1.0 - 2.0 = 1 with slope_limit above dydx_list[-1]
        self.limits = {"intercept_limit": 1.0, "slope_limit": 1.0}

    def check_knots(self, **kwargs):
        cube = CubicInterp(self.x_list, self.y_list, self.dydx_list, **kwargs)
        np.testing.assert_allclose(cube(self.x_list), self.y_list)
        np.testing.assert_allclose(cube.derivative(self.x_list), self.dydx_list)
        vals, ders = cube.eval_with_derivative(self.x_list)
        np.testing.assert_allclose(vals, self.y_list)
        np.testing.assert_allclose(ders, self.dydx_list)

    def test_knots_default_extrapolation(self):
        self.check_knots()

    def test_knots_with_limiting_function(self):
        self.check_knots(**self.limits)

    def test_matches_hermite_at_knots(self):
        args = (self.x_list, self.y_list, self.dydx_list)
        cube = CubicInterp(*args, **self.limits)
        herm = CubicHermiteInterp(*args, **self.limits)
        np.testing.assert_allclose(cube(self.x_list), herm(self.x_list))
        np.testing.assert_allclose(
            cube.derivative(self.x_list), herm.derivative(self.x_list)
        )

    def test_bottom_knot_in_bounds_without_lower_extrap(self):
        # #1060: the bottom knot is on the grid, only points below it are NaN
        cube = CubicInterp(self.x_list, self.y_list, self.dydx_list)
        self.assertEqual(cube(self.x_list[0]), self.y_list[0])
        self.assertTrue(np.isnan(cube(self.x_list[0] - 1e-6)))

    def test_single_point_grid(self):
        cube = CubicInterp([1.0], [2.0], [0.5])
        np.testing.assert_allclose(cube(np.array([1.0, 2.0])), [2.0, 2.5])
        np.testing.assert_allclose(cube.derivative(np.array([1.0])), [0.5])

    def test_repeated_top_knot(self):
        cube = CubicInterp([0.0, 1.0, 2.0, 2.0], [0.0, 1.0, 2.0, 2.0], [1.0] * 4)
        np.testing.assert_allclose(cube(np.array([2.0])), [2.0])
        np.testing.assert_allclose(cube.derivative(np.array([2.0])), [1.0])

    def test_matches_cubic_interp_fast_at_knots(self):
        args = (self.x_list, self.y_list, self.dydx_list)
        for limits in ({}, self.limits):
            for lower_extrap in (False, True):
                with self.subTest(limits=bool(limits), lower_extrap=lower_extrap):
                    cube = CubicInterp(*args, lower_extrap=lower_extrap, **limits)
                    vals, ders = cubic_interp_fast(
                        self.x_list,
                        *args,
                        limits.get("intercept_limit"),
                        limits.get("slope_limit"),
                        lower_extrap,
                    )
                    np.testing.assert_allclose(vals, cube(self.x_list))
                    np.testing.assert_allclose(ders, cube.derivative(self.x_list))


class testsCubicUpperExtrapolation(unittest.TestCase):
    """Above the grid, CubicInterp passes through the top gridpoint and decays
    toward the limiting line y = b + m * x whenever a decay can also match the
    top slope; otherwise it follows that line shifted by the gap. The subclass
    below runs the same tests on CubicHermiteInterp."""

    interp = CubicInterp
    x_list = np.array([0.0, 1.0, 2.0])
    y_list = np.array([0.0, 1.0, 2.0])
    x_top = 2.0
    y_top = 2.0
    # (dydx at top, intercept b, slope m); gap = 2 m + b - 2, slope = m - dydx
    decay_cases = {
        "gap > 0, slope < 0": (1.5, 1.0, 1.0),
        "gap < 0, slope > 0": (0.5, -1.0, 1.0),
    }
    offset_cases = {
        "gap > 0, slope > 0": (0.5, 1.0, 1.0),
        "gap < 0, slope < 0": (1.0, -1.0, 0.5),
    }
    all_cases = decay_cases | offset_cases

    def make(self, dydx_top, b, m, **kwargs):
        dydx_list = np.array([1.0, 1.0, dydx_top])
        return self.interp(
            self.x_list,
            self.y_list,
            dydx_list,
            intercept_limit=b,
            slope_limit=m,
            **kwargs,
        )

    def test_continuous_at_top(self):
        for label, args in self.all_cases.items():
            with self.subTest(case=label):
                f = self.make(*args)
                self.assertAlmostEqual(f(self.x_top), self.y_top, 12)
                self.assertAlmostEqual(f(self.x_top + 1e-9), self.y_top, 6)

    def test_decay_matches_slope_and_reaches_limit(self):
        for label, (dydx_top, b, m) in self.decay_cases.items():
            with self.subTest(case=label):
                f = self.make(dydx_top, b, m)
                self.assertAlmostEqual(f.derivative(self.x_top + 1e-9), dydx_top, 6)
                self.assertAlmostEqual(f(200.0), b + m * 200.0, 9)

    def test_offset_line_when_no_decay_matches(self):
        x = np.array([2.5, 10.0, 200.0])
        for label, (dydx_top, b, m) in self.offset_cases.items():
            with self.subTest(case=label):
                f = self.make(dydx_top, b, m)
                gap = m * self.x_top + b - self.y_top
                np.testing.assert_allclose(f(x), b + m * x - gap)
                np.testing.assert_allclose(f.derivative(x), m)

    def test_default_limits_continue_linearly(self):
        x = np.array([2.5, 10.0, 200.0])
        f = self.make(0.5, None, None)
        np.testing.assert_allclose(f(x), 2.0 + 0.5 * (x - 2.0))
        np.testing.assert_allclose(f.derivative(x), 0.5)

    def test_zero_gap_or_zero_slope_gives_line(self):
        x = np.array([3.0, 50.0])
        cases = {
            "gap = 0": ((0.5, 0.0, 1.0), x),
            "slope = 0": ((0.5, 0.5, 0.5), 1.0 + 0.5 * x),
        }
        for label, (args, target) in cases.items():
            with self.subTest(case=label):
                f = self.make(*args)
                np.testing.assert_allclose(f(x), target)
                np.testing.assert_allclose(f.derivative(x), args[2])

    def test_infinite_argument(self):
        cases = {"default": (0.5, None, None), "decay": (1.5, 1.0, 1.0)}
        for label, args in cases.items():
            with self.subTest(case=label):
                f = self.make(*args)
                self.assertEqual(f(np.inf), np.inf)
                self.assertTrue(np.isfinite(f.derivative(np.inf)))

    def test_eval_with_derivative_out_of_bounds(self):
        xs = np.array([-1.0, 0.0, 1.5, 2.0, 3.0, 50.0])
        for label, args in self.all_cases.items():
            with self.subTest(case=label):
                f = self.make(*args, lower_extrap=True)
                vals, ders = f.eval_with_derivative(xs)
                np.testing.assert_allclose(vals, f(xs))
                np.testing.assert_allclose(ders, f.derivative(xs))

    def test_one_limit_raises(self):
        for b, m in ((1.0, None), (None, 1.0)):
            with self.subTest(intercept_limit=b, slope_limit=m):
                with self.assertRaises(ValueError):
                    self.make(1.0, b, m)

    def test_integer_argument_keeps_fractional_slope(self):
        x = np.array([1, 2, 3, 4])
        f = self.make(0.5, None, None)
        np.testing.assert_allclose(f.derivative(x)[2:], 0.5)
        np.testing.assert_allclose(f.eval_with_derivative(x)[1][2:], 0.5)

    def test_horizontal_limit_at_infinity(self):
        # slope_limit = 0 with b = 3: decay when dydx_top > 0, shifted line when < 0
        cases = {"decay": (0.5, 3.0), "shifted line": (-0.5, 2.0)}
        for label, (dydx_top, target) in cases.items():
            with self.subTest(case=label):
                f = self.make(dydx_top, 3.0, 0.0)
                vals, ders = f.eval_with_derivative(np.array([np.inf]))
                np.testing.assert_array_equal(vals, [target])
                np.testing.assert_array_equal(ders, [0.0])

    def test_negative_infinite_argument(self):
        dydx_list = np.ones(3)
        f = self.interp(self.x_list, self.y_list, dydx_list, lower_extrap=True)
        self.assertEqual(f(-np.inf), -np.inf)
        g = self.interp(self.x_list, self.y_list, dydx_list)
        self.assertTrue(np.isnan(g(-np.inf)))
        flat = self.interp(self.x_list, self.y_list, [0.0, 1.0, 1.0], lower_extrap=True)
        self.assertEqual(flat(-np.inf), self.y_list[0])

    def test_column_input(self):
        x = np.array([[1.0], [2.0], [3.0]])
        y = np.array([[1.0], [4.0], [9.0]])
        dydx = np.array([[2.0], [4.0], [6.0]])
        cube = self.interp(x, y, dydx, lower_extrap=True)
        np.testing.assert_allclose(cube(np.array([0.5, 1.5, 4.0])), [0.0, 2.25, 15.0])


class testsCubicHermiteUpperExtrapolation(testsCubicUpperExtrapolation):
    interp = CubicHermiteInterp


class testsCubicHermiteExtrapolationHooks(unittest.TestCase):
    """A subclass that overrides _eval_helper and _der_helper sets the
    extrapolation for every evaluation, as HARK.tail_interpolation's do."""

    def test_overridden_helpers_reach_every_evaluation(self):
        class FlatAbove(CubicHermiteInterp):
            def _eval_helper(self, x, out_bot, out_top):
                y = super()._eval_helper(x, out_bot, out_top)
                y[out_top] = -1.0
                return y

            def _der_helper(self, x, out_bot, out_top):
                dydx = super()._der_helper(x, out_bot, out_top)
                dydx[out_top] = 0.0
                return dydx

        x_list = np.array([0.0, 1.0, 2.0])
        f = FlatAbove(x_list, x_list, np.ones(3), intercept_limit=1.5, slope_limit=0.5)
        x = np.array([1.5, 3.0])
        np.testing.assert_allclose(f(x), [1.5, -1.0])
        np.testing.assert_allclose(f.derivative(x), [1.0, 0.0])
        vals, ders = f.eval_with_derivative(x)
        np.testing.assert_allclose(vals, [1.5, -1.0])
        np.testing.assert_allclose(ders, [1.0, 0.0])


class testsCubicInterpFast(unittest.TestCase):
    """numba_tools.cubic_interp_fast matches CubicInterp, extrapolation included."""

    x_list = testsCubicUpperExtrapolation.x_list
    y_list = testsCubicUpperExtrapolation.y_list

    def test_cubic_interp_fast_matches_cubic_interp(self):
        xs = np.array([-np.inf, -1.0, 0.0, 0.5, 1.0, 2.0, 2.5, 10.0, np.inf])
        cases = testsCubicUpperExtrapolation.all_cases | {
            "default": (0.5, None, None),
            "horizontal": (0.5, 3.0, 0.0),
        }
        for lower_extrap in (False, True):
            for label, (dydx_top, b, m) in cases.items():
                with self.subTest(case=label, lower_extrap=lower_extrap):
                    dydx_list = np.array([1.0, 1.0, dydx_top])
                    args = (self.x_list, self.y_list, dydx_list)
                    f = CubicInterp(*args, b, m, lower_extrap)
                    vals, ders = cubic_interp_fast(xs, *args, b, m, lower_extrap)
                    np.testing.assert_allclose(vals, f(xs), rtol=1e-12)
                    np.testing.assert_allclose(ders, f.derivative(xs), rtol=1e-12)

    def test_cubic_interp_fast_argument_types(self):
        dydx_list = np.array([1.0, 1.0, 0.5])
        args = (self.x_list, self.y_list, dydx_list)
        xs_int = np.array([0, 1, 3, 4])
        target = CubicInterp(*args)
        vals, ders = cubic_interp_fast(xs_int, *args)
        np.testing.assert_allclose(vals, target(xs_int), rtol=1e-12)
        np.testing.assert_allclose(ders, target.derivative(xs_int), rtol=1e-12)
        xs = np.array([0.5, 2.0, 3.0])
        target = CubicInterp(*args, 1.0, 1.0)
        for b, m in ((1, 1), (1, 1.0), (np.float32(1), np.float32(1))):
            with self.subTest(b=type(b).__name__, m=type(m).__name__):
                vals, ders = cubic_interp_fast(xs, *args, b, m)
                np.testing.assert_allclose(vals, target(xs), rtol=1e-12)
                np.testing.assert_allclose(ders, target.derivative(xs), rtol=1e-12)


class testsCubicHermiteInterpSerialization(unittest.TestCase):
    """tests that CubicHermiteInterp deepcopies and pickles without relying
    on scipy's spline internals being serializable: scipy 1.18.0 caches
    array-namespace module objects on spline instances (scipy issue #25489),
    and module objects cannot be pickled or deepcopied. The class rebuilds its
    scipy spline from the defining data on deserialization.
    """

    def setUp(self):
        self.x = np.linspace(1.0, 10.0, 25)
        self.y = np.log(self.x)
        self.dydx = 1.0 / self.x
        # points below, inside, and above the grid exercise the lower
        # extrapolation branch, the scipy spline, and the upper decay
        # extrapolation toward the limiting linear function
        self.probe = np.linspace(0.25, 15.0, 301)

    def make_interpolants(self):
        # the last two have a segment replaced: by its chord (set_linear_segment),
        # and by a power of the distance from its left knot (set_power_segment)
        patched = CubicHermiteInterp(self.x, self.y, self.dydx, lower_extrap=True)
        patched.set_linear_segment(3)
        power = CubicHermiteInterp(self.x, self.y, self.dydx, lower_extrap=True)
        power.set_power_segment(5)
        return [
            CubicHermiteInterp(self.x, self.y, self.dydx),
            CubicHermiteInterp(self.x, self.y, self.dydx, lower_extrap=True),
            CubicHermiteInterp(
                self.x,
                self.y,
                self.dydx,
                intercept_limit=3.0,
                slope_limit=0.0,
                lower_extrap=True,
            ),
            patched,
            power,
        ]

    def compare(self, original, clone):
        self.assertEqual(
            getattr(original, "power_segments", {}),
            getattr(clone, "power_segments", {}),
        )
        np.testing.assert_array_equal(original(self.probe), clone(self.probe))
        np.testing.assert_array_equal(
            original.derivative(self.probe), clone.derivative(self.probe)
        )
        np.testing.assert_array_equal(original._chs.c, clone._chs.c)
        np.testing.assert_array_equal(original.coeffs, clone.coeffs)
        self.assertIsNot(clone.x_list, original.x_list)

    def test_deepcopy(self):
        for original in self.make_interpolants():
            self.compare(original, deepcopy(original))

    def test_pickle(self):
        for original in self.make_interpolants():
            self.compare(original, pickle.loads(pickle.dumps(original)))


class testsBilinearInterp(unittest.TestCase):
    """tests for BilinearInterp, currently tests for uneven length of
    x, y, f(x,y) with user input as arrays, arrays with column orientation
    """

    def setUp(self):
        self.f_array = np.array([[2, 4], [4, 6]])
        self.x_array = np.array([1, 3])
        self.y_array = np.array([1, 3])
        self.z_array = np.array([1, 2, 3])
        self.z_array_t = self.z_array.reshape(len(self.z_array), 1)
        self.y_array_t = self.y_array.reshape(len(self.y_array), 1)

    def test_uneven_length(self):
        self.assertRaises(
            ValueError, BilinearInterp, self.f_array, self.x_array, self.z_array
        )
        self.assertRaises(
            ValueError, BilinearInterp, self.f_array, self.x_array, self.z_array_t
        )

    def test_same_length(self):
        bilinear = BilinearInterp(self.f_array, self.x_array, self.y_array)
        self.assertEqual(bilinear(2, 2), 4.0)
        bilinear = BilinearInterp(self.f_array, self.x_array, self.y_array_t)
        self.assertEqual(bilinear(2, 2), 4.0)


class testsTrilinearInterp(unittest.TestCase):
    """tests for TrilinearInterp, currently tests for uneven length of
    x, y, z, f(x, y, z) with user input as arrays, arrays with column orientation
    """

    def setUp(self):
        self.f_array = np.array([[[3, 5], [5, 7]], [[5, 7], [7, 10]]])
        self.x_array = np.array([1, 3])
        self.y_array = np.array([1, 3])
        self.z_array = np.array([1, 3])
        self.fail_array = np.array([1, 2, 3])
        self.fail_array_t = self.z_array.reshape(len(self.z_array), 1)
        self.y_array_t = self.y_array.reshape(len(self.y_array), 1)

    def test_uneven_length(self):
        self.assertRaises(
            ValueError,
            TrilinearInterp,
            self.f_array,
            self.x_array,
            self.y_array,
            self.fail_array,
        )
        self.assertRaises(
            ValueError,
            TrilinearInterp,
            self.f_array,
            self.x_array,
            self.fail_array,
            self.fail_array_t,
        )

    def test_same_length(self):
        bilinear = TrilinearInterp(
            self.f_array, self.x_array, self.y_array, self.z_array
        )
        self.assertEqual(bilinear(1, 2, 2), 5.0)
        bilinear = TrilinearInterp(
            self.f_array, self.x_array, self.y_array_t, self.z_array
        )
        self.assertEqual(bilinear(1, 2, 2), 5.0)


class testsQuadlinearInterp(unittest.TestCase):
    """tests for TrilinearInterp, currently tests for uneven length of
    w, x, y, z, f(w, x, y, z) with user input as arrays, arrays with column orientation
    """

    def setUp(self):
        self.f_array = np.array(
            [
                [[[4, 6], [6, 8]], [[6, 8], [8, 11]]],
                [[[6, 8], [8, 10]], [[8, 10], [10, 13]]],
            ]
        )
        self.x_array = np.array([1, 3])
        self.y_array = np.array([1, 3])
        self.z_array = np.array([1, 3])
        self.w_array = np.array([1, 3])
        self.fail_array = np.array([1, 2, 3])
        self.fail_array_t = self.z_array.reshape(len(self.z_array), 1)
        self.y_array_t = self.y_array.reshape(len(self.y_array), 1)

    def test_uneven_length(self):
        self.assertRaises(
            ValueError,
            QuadlinearInterp,
            self.f_array,
            self.x_array,
            self.y_array,
            self.fail_array,
            self.w_array,
        )
        self.assertRaises(
            ValueError,
            QuadlinearInterp,
            self.f_array,
            self.x_array,
            self.fail_array,
            self.fail_array_t,
            self.w_array,
        )

    def test_same_length(self):
        bilinear = QuadlinearInterp(
            self.f_array, self.w_array, self.x_array, self.y_array, self.z_array
        )
        self.assertEqual(bilinear(1, 2, 1, 2), 6.0)
        bilinear = QuadlinearInterp(
            self.f_array, self.w_array, self.x_array, self.y_array_t, self.z_array
        )
        self.assertEqual(bilinear(1, 2, 1, 2), 6.0)


class test_IdentityFunction(unittest.TestCase):
    """
    Tests evaluation and derivatives of IdentityFunction class.
    """

    def setUp(self):
        self.IF1D = IdentityFunction()
        self.IF2Da = IdentityFunction(i_dim=0, n_dims=2)
        self.IF2Db = IdentityFunction(i_dim=1, n_dims=2)
        self.IF3Da = IdentityFunction(i_dim=0, n_dims=3)
        self.IF3Db = IdentityFunction(i_dim=2, n_dims=3)
        self.IF4Da = IdentityFunction(i_dim=0, n_dims=4)
        self.IF4Db = IdentityFunction(i_dim=3, n_dims=4)
        self.W = 2 * np.ones(100)
        self.X = 3 * np.ones(100)
        self.Y = 4 * np.ones(100)
        self.Z = 5 * np.ones(100)
        self.zero = np.zeros(100)
        self.one = np.ones(100)

    def test_eval(self):
        assert np.all(self.X == self.IF1D(self.X))
        assert np.all(self.X == self.IF2Da(self.X, self.Y))
        assert np.all(self.Y == self.IF2Db(self.X, self.Y))
        assert np.all(self.X == self.IF3Da(self.X, self.Y, self.Z))
        assert np.all(self.Z == self.IF3Db(self.X, self.Y, self.Z))
        assert np.all(self.W == self.IF4Da(self.W, self.X, self.Y, self.Z))
        assert np.all(self.Z == self.IF4Db(self.W, self.X, self.Y, self.Z))

    def test_der(self):
        assert np.all(self.one == self.IF1D.derivative(self.X))

        assert np.all(self.one == self.IF2Da.derivativeX(self.X, self.Y))
        assert np.all(self.zero == self.IF2Da.derivativeY(self.X, self.Y))

        assert np.all(self.zero == self.IF2Db.derivativeX(self.X, self.Y))
        assert np.all(self.one == self.IF2Db.derivativeY(self.X, self.Y))

        assert np.all(self.one == self.IF3Da.derivativeX(self.X, self.Y, self.Z))
        assert np.all(self.zero == self.IF3Da.derivativeY(self.X, self.Y, self.Z))
        assert np.all(self.zero == self.IF3Da.derivativeZ(self.X, self.Y, self.Z))

        assert np.all(self.zero == self.IF3Db.derivativeX(self.X, self.Y, self.Z))
        assert np.all(self.zero == self.IF3Db.derivativeY(self.X, self.Y, self.Z))
        assert np.all(self.one == self.IF3Db.derivativeZ(self.X, self.Y, self.Z))

        assert np.all(
            self.one == self.IF4Da.derivativeW(self.W, self.X, self.Y, self.Z)
        )
        assert np.all(
            self.zero == self.IF4Da.derivativeX(self.W, self.X, self.Y, self.Z)
        )
        assert np.all(
            self.zero == self.IF4Da.derivativeY(self.W, self.X, self.Y, self.Z)
        )
        assert np.all(
            self.zero == self.IF4Da.derivativeZ(self.W, self.X, self.Y, self.Z)
        )

        assert np.all(
            self.zero == self.IF4Db.derivativeW(self.W, self.X, self.Y, self.Z)
        )
        assert np.all(
            self.zero == self.IF4Db.derivativeX(self.W, self.X, self.Y, self.Z)
        )
        assert np.all(
            self.zero == self.IF4Db.derivativeY(self.W, self.X, self.Y, self.Z)
        )
        assert np.all(
            self.one == self.IF4Db.derivativeZ(self.W, self.X, self.Y, self.Z)
        )


###############################################################################


class TestValueFuncCRRA(unittest.TestCase):
    def setUp(self):
        vNvrsFunc = IdentityFunction(i_dim=2, n_dims=4)
        CRRA = 2.5
        self.vFunc = ValueFuncCRRA(vNvrsFunc, CRRA)
        self.W = np.linspace(0.1, 20.0, 200) + 0
        self.X = np.linspace(0.1, 20.0, 200) + 1
        self.Y = np.linspace(0.1, 20.0, 200) + 2
        self.Z = np.linspace(0.1, 20.0, 200) + 3

    def test_vFunc(self):
        output = self.vFunc(self.W, self.X, self.Y, self.Z)
        rho = self.vFunc.CRRA
        check = self.Y ** (1 - rho) / (1 - rho)
        self.assertTrue(np.all(np.isclose(output, check)))

    def test_distance(self):
        # The distance compares the inverse value functions and CRRA; an
        # attribute missing from distance_criteria made every distance 1000.
        x = np.linspace(0.0, 5.0, 11)
        vFunc = ValueFuncCRRA(LinearInterp(x, x), 2.0)
        self.assertEqual(vFunc.distance(ValueFuncCRRA(LinearInterp(x, x), 2.0)), 0.0)
        self.assertAlmostEqual(
            vFunc.distance(ValueFuncCRRA(LinearInterp(x, x + 0.01), 2.0)), 0.01
        )
        self.assertAlmostEqual(
            vFunc.distance(ValueFuncCRRA(LinearInterp(x, x), 2.5)), 0.5
        )


class TestMargValueFuncCRRA(unittest.TestCase):
    def setUp(self):
        vPnvrsFunc = IdentityFunction(i_dim=1, n_dims=4)
        CRRA = 2.5
        self.vPfunc = MargValueFuncCRRA(vPnvrsFunc, CRRA)
        self.W = np.linspace(0.1, 20.0, 200) + 0
        self.X = np.linspace(0.1, 20.0, 200) + 1
        self.Y = np.linspace(0.1, 20.0, 200) + 2
        self.Z = np.linspace(0.1, 20.0, 200) + 3

    def test_vPfunc(self):
        output = self.vPfunc(self.W, self.X, self.Y, self.Z)
        rho = self.vPfunc.CRRA
        check = self.X ** (-rho)
        self.assertTrue(np.all(np.isclose(output, check)))


class TestMargMargValueFuncCRRA(unittest.TestCase):
    def setUp(self):
        vPPnvrsFunc = IdentityFunction(i_dim=1, n_dims=4)
        CRRA = 2.5
        self.vPPfunc = MargMargValueFuncCRRA(vPPnvrsFunc, CRRA)
        self.W = np.linspace(0.1, 20.0, 200) + 0
        self.X = np.linspace(0.1, 20.0, 200) + 1
        self.Y = np.linspace(0.1, 20.0, 200) + 2
        self.Z = np.linspace(0.1, 20.0, 200) + 3

    def test_vPPfunc(self):
        output = self.vPPfunc(self.W, self.X, self.Y, self.Z)
        rho = self.vPPfunc.CRRA
        check = -rho * self.X ** (-rho - 1)
        self.assertTrue(np.all(np.isclose(output, check)))


class TestInterpolation2DBroadcasting(unittest.TestCase):
    """Test that 2D interpolation handles mixed scalar/array inputs."""

    def test_linear_interp_on_interp1d_array_scalar(self):
        """
        Minimal example demonstrating the bug with LinearInterpOnInterp1D.

        This test fails without the broadcast fix:
        IndexError: boolean index did not match indexed array along dimension 0
        """
        y_list = np.array([0.8, 1.0, 1.2])
        x_interps = [
            LinearInterp([0, 1, 2, 5], [0, 0.8, 1.6, 4.0]),
            LinearInterp([0, 1, 2, 5], [0, 1.0, 2.0, 5.0]),
            LinearInterp([0, 1, 2, 5], [0, 1.2, 2.4, 6.0]),
        ]
        lioi = LinearInterpOnInterp1D(x_interps, y_list)

        x = np.array([1.0, 2.0])

        # This should work: both inputs are arrays of same length
        result_array = lioi(x, np.array([1.0, 1.0]))

        # This was failing with IndexError before the fix
        result_scalar = lioi(x, 1.0)

        np.testing.assert_array_almost_equal(result_scalar, result_array)
        np.testing.assert_array_almost_equal(result_scalar, [1.0, 2.0])

    def test_variable_lower_bound_func2d_array_scalar(self):
        """Test VariableLowerBoundFunc2D with (array, scalar) inputs."""
        y_list = np.array([0.8, 1.0, 1.2])
        x_interps = [
            LinearInterp([0, 1, 2, 5], [0, 1, 2, 5]),
            LinearInterp([0, 1, 2, 5], [0, 1, 2, 5]),
            LinearInterp([0, 1, 2, 5], [0, 1, 2, 5]),
        ]
        lioi = LinearInterpOnInterp1D(x_interps, y_list)
        lower_bound = LinearInterp(y_list, np.array([0.0, 0.0, 0.0]))
        vlbf = VariableLowerBoundFunc2D(lioi, lower_bound)

        x = np.array([1.0, 2.0, 5.0])

        result_scalar = vlbf(x, 1.0)
        result_array = vlbf(x, np.array([1.0, 1.0, 1.0]))

        np.testing.assert_array_almost_equal(result_scalar, result_array)

    def test_lower_envelope2d_nested_array_scalar(self):
        """Test LowerEnvelope2D with nested interpolators and (array, scalar)."""
        # Build complex nested structure like consumption-saving solvers
        y_list = np.array([0.8, 1.0, 1.2])
        x_interps = [
            LinearInterp([0, 1, 2, 5, 10], [0, 0.8, 1.6, 4.0, 8.0]),
            LinearInterp([0, 1, 2, 5, 10], [0, 1.0, 2.0, 5.0, 10.0]),
            LinearInterp([0, 1, 2, 5, 10], [0, 1.2, 2.4, 6.0, 12.0]),
        ]
        lioi = LinearInterpOnInterp1D(x_interps, y_list)
        lower_bound = LinearInterp(y_list, np.array([0.0, 0.0, 0.0]))
        vlbf = VariableLowerBoundFunc2D(lioi, lower_bound)

        x_list = np.array([0.0, 1.0, 2.0, 5.0, 10.0])
        y_list_bi = np.array([0.8, 1.0, 1.2])
        z_array = np.outer(x_list, y_list_bi)
        bi = BilinearInterp(z_array, x_list, y_list_bi)

        env = LowerEnvelope2D(vlbf, bi)

        x = np.array([1.0, 2.0, 5.0])

        result_scalar = env(x, 1.0)
        result_array = env(x, np.array([1.0, 1.0, 1.0]))

        np.testing.assert_array_almost_equal(result_scalar, result_array)

    def test_derivative_x_array_scalar(self):
        """Test derivativeX with (array, scalar) inputs."""
        y_list = np.array([0.8, 1.0, 1.2])
        x_interps = [
            LinearInterp([0, 1, 2, 5], [0, 1, 2, 5]),
            LinearInterp([0, 1, 2, 5], [0, 1, 2, 5]),
            LinearInterp([0, 1, 2, 5], [0, 1, 2, 5]),
        ]
        lioi = LinearInterpOnInterp1D(x_interps, y_list)

        x = np.array([1.0, 2.0])

        dx_scalar = lioi.derivativeX(x, 1.0)
        dx_array = lioi.derivativeX(x, np.array([1.0, 1.0]))

        np.testing.assert_array_almost_equal(dx_scalar, dx_array)

    def test_derivative_y_array_scalar(self):
        """Test derivativeY with (array, scalar) inputs."""
        y_list = np.array([0.8, 1.0, 1.2])
        x_interps = [
            LinearInterp([0, 1, 2, 5], [0, 1, 2, 5]),
            LinearInterp([0, 1, 2, 5], [0, 1, 2, 5]),
            LinearInterp([0, 1, 2, 5], [0, 1, 2, 5]),
        ]
        lioi = LinearInterpOnInterp1D(x_interps, y_list)

        x = np.array([1.0, 2.0])

        dy_scalar = lioi.derivativeY(x, 1.0)
        dy_array = lioi.derivativeY(x, np.array([1.0, 1.0]))

        np.testing.assert_array_almost_equal(dy_scalar, dy_array)

    def test_scalar_array_reversed(self):
        """Test (scalar, array) inputs - reversed order."""
        y_list = np.array([0.8, 1.0, 1.2])
        x_interps = [
            LinearInterp([0, 1, 2, 5], [0, 1, 2, 5]),
            LinearInterp([0, 1, 2, 5], [0, 1, 2, 5]),
            LinearInterp([0, 1, 2, 5], [0, 1, 2, 5]),
        ]
        lioi = LinearInterpOnInterp1D(x_interps, y_list)

        y = np.array([0.8, 1.0, 1.2])

        result_scalar = lioi(2.0, y)
        result_array = lioi(np.array([2.0, 2.0, 2.0]), y)

        np.testing.assert_array_almost_equal(result_scalar, result_array)


class TestIterUniquePairs(unittest.TestCase):
    """The integer packing in _iter_unique_pairs and its overflow fallback."""

    @staticmethod
    def _collect(*positions):
        return sorted(
            (tuple(idx), tuple(np.flatnonzero(mask)))
            for *idx, mask in _iter_unique_pairs(*positions)
        )

    @staticmethod
    def _reference(*positions):
        """What np.unique(axis=0) produced before the packing was introduced."""
        combos, inverse = np.unique(
            np.column_stack(positions), axis=0, return_inverse=True
        )
        inverse = inverse.reshape(-1)
        return sorted(
            (tuple(int(v) for v in combo), tuple(np.flatnonzero(inverse == k)))
            for k, combo in enumerate(combos)
        )

    def test_matches_unique_axis0_on_one_two_and_three_axes(self):
        rng = np.random.default_rng(0)
        for n_axes in (1, 2, 3):
            pos = [rng.integers(0, 7, size=500) for _ in range(n_axes)]
            self.assertEqual(self._collect(*pos), self._reference(*pos), n_axes)

    def test_empty_and_single_cell(self):
        self.assertEqual(self._collect(np.array([], dtype=int)), [])
        self.assertEqual(self._collect(np.zeros(4, dtype=int)), [((0,), (0, 1, 2, 3))])

    def test_overflow_falls_back_and_stays_correct(self):
        # Constructed so the packed key genuinely COLLIDES without the guard,
        # not merely so the guard's condition is true. With three axes of
        # stride 2**22, key = a * 2**44 + b * 2**22 + c, so the row
        # (2**20, 0, 0) packs to 2**64, which wraps to exactly 0 and merges
        # with (0, 0, 0). An earlier version of this test used rows whose
        # wrapped keys stayed distinct, so it passed with the guard removed.
        top = 2**22 - 1  # present in each axis, so every stride is 2**22
        pos = [
            np.array([0, 2**20, top]),
            np.array([0, 0, top]),
            np.array([0, 0, top]),
        ]
        self.assertGreater(2**66 - 1, np.iinfo(np.int64).max)

        got = self._collect(*pos)
        self.assertEqual(got, self._reference(*pos))
        # Three distinct rows must remain three distinct cells; under the
        # wrapped key the first two merge into one.
        self.assertEqual(len(got), 3)
