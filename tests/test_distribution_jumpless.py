import unittest

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from HARK.distributions import (
    DiscreteDistribution,
    LogNormal,
    LogNormalTruncated,
    LogNormalTruncatedJumpless,
    LogNormalTruncatedJumplessMeanOne,
    expected_continuous,
)
from HARK.distributions import LogNormalTruncatedMeanOne
from HARK.Calibration.Income.IncomeProcesses import LognormPermIncShk
from HARK.distributions.continuous import (
    _JumplessNormal,
    _jumpless_mass_from_sines,
    _jumpless_normal,
)


def integrate(fn, pieces):
    """The integral of fn over consecutive pieces, each by adaptive quadrature."""
    return sum(
        quad(fn, a, b, epsabs=1e-15, epsrel=1e-13, limit=400)[0]
        for a, b in zip(pieces[:-1], pieces[1:])
    )


class LogNormalTruncatedJumplessTests(unittest.TestCase):
    """
    The jumpless truncated lognormal: truncated below, its density zero at the
    bound and rising linearly from it, the lognormal's own away from the bound,
    with no upper bound.
    """

    cases = [(0.1, -3.0), (0.2, -2.0), (0.5, -3.5), (1.0, -2.5)]

    @staticmethod
    def pieces(d):
        # from the bound up, split where the density changes character
        z = [d.bot, d.bot + 0.5, d.bot + 2.0, 0.0, 3.0, 8.0, 14.0]
        return [np.exp(d.mu + d.sigma * v) for v in z]

    def test_probability_and_mean(self):
        for sigma, bot in self.cases:
            d = LogNormalTruncatedJumpless(mu=0.3, sigma=sigma, bot=bot)
            pieces = self.pieces(d)
            self.assertAlmostEqual(integrate(d.pdf, pieces), 1.0, places=12)
            mean = integrate(lambda x: x * d.pdf(x), pieces)
            self.assertAlmostEqual(d.mean() / mean, 1.0, places=11)
            self.assertAlmostEqual(d.moment(1) / mean, 1.0, places=11)
            # in closed form, and a little above the lognormal's
            b = -bot
            closed = (
                np.exp(0.3 + 0.5 * sigma**2)
                * (norm.cdf(b + sigma) - np.exp(-2 * b * sigma) * norm.cdf(sigma - b))
                / (norm.cdf(b) - norm.cdf(-b))
            )
            self.assertAlmostEqual(d.moment(1) / closed, 1.0, places=13)
            self.assertGreater(d.moment(1), np.exp(0.3 + 0.5 * sigma**2))

    def test_the_density_is_the_normals_less_its_reflection(self):
        for sigma, bot in self.cases:
            d = LogNormalTruncatedJumpless(mu=-0.2, sigma=sigma, bot=bot)
            z = bot + np.r_[np.geomspace(1e-12, 1.0, 40), np.linspace(1.0, 9.0, 30)]
            dist = z - bot  # the distance from the bound that z holds
            x = np.exp(d.mu + sigma * z)
            # phi(z) - phi(2 bot - z) = phi(z) (1 - exp(2 bot (z - bot)))
            expected = norm.pdf(z) * -np.expm1(2.0 * bot * dist) / d.mass
            np.testing.assert_allclose(d._law.pdf(z), expected, rtol=1e-12)
            # x recovers z to rounding, so close to the bound its distance from
            # the bound, and the density with it, is known only to that rounding
            np.testing.assert_allclose(
                d.pdf(x) * sigma * x, expected, rtol=1e-9, atol=4e-16
            )
            self.assertAlmostEqual(d.mass, 1.0 - 2.0 * norm.cdf(bot), places=15)

    def test_no_jump_at_the_bound(self):
        for sigma, bot in self.cases:
            d = LogNormalTruncatedJumpless(sigma=sigma, bot=bot)
            lo = d.infimum[0]
            self.assertEqual(d.pdf(lo), 0.0)
            self.assertEqual(d.pdf(0.5 * lo), 0.0)
            self.assertEqual(d.cdf(lo), 0.0)
            self.assertEqual(d.sf(lo), 1.0)
            # the density rises linearly from zero, where the truncated
            # lognormal's jumps to a positive value
            slope = -2.0 * bot * norm.pdf(bot) / d.mass / (sigma * lo) ** 2
            for step in (1e-6, 1e-5):
                h = lo * step
                self.assertAlmostEqual(d.pdf(lo + h) / (slope * h), 1.0, places=3)
            jump = LogNormalTruncated(sigma=sigma, bot=bot, top=None)
            self.assertGreater(jump.pdf(jump.infimum[0] * (1 + 1e-12)), 0.0)
            self.assertEqual(d.infimum[0], jump.infimum[0])
            self.assertEqual(d.supremum[0], np.inf)

    def test_the_upper_tail_is_the_lognormals(self):
        for sigma, bot in self.cases:
            d = LogNormalTruncatedJumpless(sigma=sigma, bot=bot)
            ln = LogNormal(0.0, sigma)
            for z in (0.0, 2.0, 5.0):
                x = np.exp(sigma * z)
                # all of the lognormal's density but the reflection's share of it
                share = -np.expm1(2.0 * bot * (z - bot))
                self.assertAlmostEqual(
                    d.pdf(x) * d.mass / (ln.pdf(x) * share), 1.0, places=12
                )
            x = np.exp(sigma * 6.0)
            self.assertAlmostEqual(d.sf(x) * d.mass / ln.sf(x), 1.0, places=9)

    def test_cdf_against_quadrature(self):
        for sigma, bot in self.cases:
            d = LogNormalTruncatedJumpless(sigma=sigma, bot=bot)
            law = d._law
            b = -bot

            def density(s):  # of the distance s above the bound, in z
                return 2.0 * norm.pdf(b) * np.exp(-0.5 * s * s) * np.sinh(b * s)

            # on both sides of where the series hands over to the closed form
            for dist in (
                1e-9,
                1e-6,
                1e-3,
                0.5 * law.near,
                0.999 * law.near,
                1.001 * law.near,
                2 * law.near,
                1.0,
                3.0,
            ):
                z = bot + dist
                held = z - bot  # the distance z holds, to its rounding
                ref = quad(density, 0.0, held, epsabs=0.0, epsrel=1e-13)[0] / law.mass
                self.assertAlmostEqual(law.cdf(z) / ref, 1.0, places=10)
            z = np.array([bot + 0.3, -1.0, 0.0, 1.5, 4.0])
            np.testing.assert_allclose(law.cdf(z) + law.sf(z), 1.0, rtol=0, atol=2e-16)
            # the probability approaches the bound with the square of the distance
            near = law.cdf(bot + np.array([1e-5, 2e-5]))
            self.assertAlmostEqual(near[1] / near[0], 4.0, places=8)

    def test_quantiles_invert_the_cdf(self):
        q = np.array([1e-12, 1e-9, 1e-4, 0.01, 0.2, 0.5, 0.8, 0.99, 1 - 1e-6])
        for sigma, bot in self.cases:
            d = LogNormalTruncatedJumpless(sigma=sigma, bot=bot)
            x = d.ppf(q)
            self.assertTrue(np.all(np.diff(x) > 0.0))
            np.testing.assert_allclose(d.cdf(x)[2:], q[2:], rtol=1e-12, atol=1e-15)
            # close to the bound a value holds its distance from it only to rounding
            np.testing.assert_allclose(d._law.cdf(d._law.ppf(q)), q, rtol=1e-7)
            np.testing.assert_allclose(d.sf(x), 1.0 - q, rtol=1e-9, atol=1e-15)
            self.assertEqual(d.ppf(0.0), d.infimum[0])
            self.assertEqual(d.ppf(1.0), np.inf)
            self.assertTrue(np.isnan(d.ppf(-0.1)) and np.isnan(d.ppf(1.1)))

    def test_moments_of_the_log(self):
        for bot in (-0.5, -2.0, -3.0, -4.5):
            law = _jumpless_normal(bot)
            top = 12.0
            mass = integrate(law.pdf, [bot, bot + 1.0, 0.0, 4.0, top])
            mean = integrate(lambda z: z * law.pdf(z), [bot, bot + 1.0, 0.0, 4.0, top])
            second = integrate(
                lambda z: z * z * law.pdf(z), [bot, bot + 1.0, 0.0, 4.0, top]
            )
            self.assertAlmostEqual(mass, 1.0, places=12)
            self.assertAlmostEqual(law.mean(), mean, places=12)
            self.assertAlmostEqual(law.variance(), second - mean**2, places=11)
        # at three standard deviations: a mean of 0.0081 and a variance of 0.9779
        law = _jumpless_normal(-3.0)
        self.assertAlmostEqual(law.mean(), 0.008121, places=6)
        self.assertAlmostEqual(law.variance(), 0.977869, places=6)

    def test_equiprobable_discretization(self):
        for sigma, bot in self.cases:
            d = LogNormalTruncatedJumplessMeanOne(sigma=sigma, bot=bot)
            for n in (1, 2, 7, 25):
                dd = d.discretize(n)
                atoms = dd.atoms[0]
                np.testing.assert_allclose(dd.pmv, np.ones(n) / n)
                self.assertAlmostEqual(np.dot(dd.pmv, atoms), 1.0, places=13)
                self.assertTrue(np.all(np.diff(atoms) > 0.0))
                self.assertGreater(atoms[0], d.infimum[0])
            ends = d.discretize(7, endpoints=True)
            self.assertEqual(ends.atoms[0][0], d.infimum[0])
            self.assertEqual(ends.atoms[0][-1], np.inf)
            self.assertIs(ends.limit["dist"], d)
            self.assertEqual(d.discretize(7).limit["infimum"][0], d.infimum[0])

    def test_draws(self):
        d = LogNormalTruncatedJumplessMeanOne(sigma=0.2, seed=11)
        x = d.draw(200000)
        self.assertGreaterEqual(x.min(), d.infimum[0])
        self.assertAlmostEqual(x.mean(), 1.0, delta=4 * 0.2 / np.sqrt(200000))

    def test_mean_one_and_the_sd_of_the_log(self):
        for sd in (0.05, 0.1, 0.3):
            for bot in (-2.0, -3.0):
                d = LogNormalTruncatedJumplessMeanOne.from_sd_log(sd, bot=bot)
                self.assertAlmostEqual(d.mean(), 1.0, places=13)
                pieces = self.pieces(d)
                m1 = integrate(lambda x: np.log(x) * d.pdf(x), pieces)
                m2 = integrate(lambda x: np.log(x) ** 2 * d.pdf(x), pieces)
                self.assertAlmostEqual(np.sqrt(m2 - m1**2) / sd, 1.0, places=9)
                self.assertGreater(d.sigma, sd)
        # HARK's default permanent shock: a lower bound of 0.7340
        d = LogNormalTruncatedJumplessMeanOne.from_sd_log(0.1)
        self.assertAlmostEqual(d.infimum[0], 0.734030, places=6)
        self.assertAlmostEqual(d.sigma, 0.10112525, places=8)

    def test_the_bound_its_sign_and_refusals(self):
        # the bound lies below the mean; one at or above it is refused, as is an
        # upper bound at or below the mean
        a = LogNormalTruncatedJumpless(mu=0.1, sigma=0.3, bot=-2.0)
        self.assertEqual(a.bot, -2.0)
        self.assertEqual(a.infimum[0], np.exp(0.1 - 2.0 * 0.3))
        self.assertEqual(LogNormalTruncatedJumpless(sigma=0.3, top=np.inf).top, np.inf)
        both = LogNormalTruncatedJumpless(mu=0.1, sigma=0.3, top=2.5)
        self.assertEqual(both.top, 2.5)
        self.assertEqual(both.supremum[0], np.exp(0.1 + 2.5 * 0.3))
        for top in (-1.0, 0.0, -np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "upper bound"):
                LogNormalTruncatedJumpless(sigma=0.3, top=top)
            with self.assertRaisesRegex(ValueError, "upper bound"):
                LogNormalTruncatedJumplessMeanOne.from_sd_log(0.1, top=top)
        for bad in (2.0, 0.0, None, np.inf, -np.inf, np.nan):
            with self.assertRaises(ValueError):
                LogNormalTruncatedJumpless(sigma=0.3, bot=bad)
            with self.assertRaises(ValueError):
                LogNormalTruncatedJumplessMeanOne(sigma=0.3, bot=bad)
        with self.assertRaises(ValueError):
            LogNormalTruncatedJumpless(sigma=-0.1)
        with self.assertRaises(ValueError):
            LogNormalTruncatedJumpless(mu=[0.0, 0.1], sigma=0.3)
        point = LogNormalTruncatedJumpless(mu=0.4, sigma=0.0)
        self.assertIsInstance(point, DiscreteDistribution)
        self.assertEqual(point.atoms[0][0], np.exp(0.4))
        one = LogNormalTruncatedJumplessMeanOne(sigma=0.0)
        self.assertEqual(one.atoms[0][0], 1.0)

    def test_its_functions_follow_the_law_of_its_log(self):
        # The density, CDF, survival and quantile functions are those of the law
        # of the log through exp(mu + sigma Z), inside and outside the support
        for sigma, bot in self.cases:
            d = LogNormalTruncatedJumpless(mu=0.3, sigma=sigma, bot=bot)
            law = _jumpless_normal(bot)
            lo = d.infimum[0]
            x = np.r_[0.5 * lo, lo * np.exp(sigma * np.linspace(1e-3, 8.0, 25))]
            z = (np.log(x) - 0.3) / sigma
            np.testing.assert_allclose(
                d.pdf(x), law.pdf(z) / (sigma * x), rtol=1e-12, atol=1e-14
            )
            np.testing.assert_allclose(d.cdf(x), law.cdf(z), rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(d.sf(x), law.sf(z), rtol=1e-12, atol=1e-14)
            q = np.array([0.0, 1e-6, 0.3, 0.9, 1.0])
            np.testing.assert_allclose(
                d.ppf(q), np.exp(0.3 + sigma * law.ppf(q)), rtol=1e-12
            )
            self.assertAlmostEqual(d.var() / (d.moment(2) - d.moment(1) ** 2), 1.0, 10)

    def test_quantiles_found_or_refused(self):
        # The steps close on the quantile from either side, at the extremes too
        law = _JumplessNormal(-3.0)
        q = np.array([1e-8, 1e-4, 0.25, 0.5, 0.75, 1.0 - 1e-12])
        np.testing.assert_allclose(law.cdf(law.ppf(q)), q, rtol=1e-9)
        # A quantile not found in the steps allowed is an error, not a number
        law._PPF_STEPS = 1
        with self.assertRaisesRegex(ValueError, "found no quantile"):
            law.ppf(np.array([0.3]))

    def test_quantiles_end_where_newton_has_converged(self):
        # A Newton step too small to move the point has found the quantile. It is
        # not a step that leaves the bracket, to be replaced by the bracket's
        # midpoint and searched for again by bisection: the cut points of
        # equiprobable atoms are found within twenty steps
        for bot in (-8.0, -6.0, -3.0, -2.0, -0.5, -0.05):
            law = _JumplessNormal(bot)
            law._PPF_STEPS = 20
            for count in (7, 25, 200):
                with self.subTest(bot=bot, count=count):
                    q = np.arange(1, count) / count
                    np.testing.assert_allclose(law.cdf(law.ppf(q)), q, rtol=1e-9)

    def test_expected_continuous_integrates_it(self):
        # In the coordinate the law supplies, with that coordinate's density
        for sigma, bot in self.cases:
            d = LogNormalTruncatedJumpless(mu=0.1, sigma=sigma, bot=bot)

            def expect(func, nodes):
                return float(expected_continuous(func, d, nodes=nodes))

            # at the default four nodes a piece, as closely as a lognormal
            # truncated below is integrated
            self.assertAlmostEqual(expect(lambda x: np.ones_like(x[0]), 4), 1.0, 7)
            self.assertAlmostEqual(expect(lambda x: x[0], 4) / d.moment(1), 1.0, 7)
            # and to rounding with more
            self.assertAlmostEqual(expect(lambda x: np.ones_like(x[0]), 8), 1.0, 13)
            self.assertAlmostEqual(expect(lambda x: x[0], 8) / d.moment(1), 1.0, 11)
            self.assertAlmostEqual(
                expect(lambda x: x[0] ** -2.0, 8) / d.moment(-2.0), 1.0, 11
            )
            # a kink inside the support, cut at
            kink = np.exp(d.mu + sigma * (bot + 0.4))
            exact = quad(
                lambda x: (kink - x) * d.pdf(x), d.infimum[0], kink, epsrel=1e-13
            )[0]
            split = float(
                expected_continuous(
                    lambda x: np.maximum(kink - x[0], 0.0),
                    d,
                    splits=[lambda: np.array([kink])],
                    nodes=8,
                )
            )
            self.assertAlmostEqual(split / exact, 1.0, places=10)


class LogNormalTruncatedJumplessTwoSidedTests(unittest.TestCase):
    """
    The jumpless truncated lognormal with an upper bound as well: on [bot, top]
    the distribution of Z is the normal density less its reflections in both bounds,
    each reflection reflected again in the other (the method of images), so
    that the density is zero at both bounds.
    """

    cases = [
        (-3.0, 3.0),
        (-3.0, 2.0),
        (-2.0, 3.0),
        (-1.0, 1.0),
        (-0.5, 0.5),
        (-4.0, 1.0),
    ]

    @staticmethod
    def images(z, bot, top, count=60):
        """The sum of the images, by brute force."""
        z = np.asarray(z, dtype=float)
        w = top - bot
        k = np.arange(-count, count + 1).reshape((-1,) + (1,) * z.ndim)
        return np.sum(
            norm.pdf(z - 2 * k * w) - norm.pdf(z - 2 * bot + 2 * k * w), axis=0
        )

    @staticmethod
    def pieces(bot, top):
        return np.linspace(bot, top, 9)

    def test_the_density_is_the_sum_of_the_images(self):
        for bot, top in self.cases:
            law = _jumpless_normal(bot, top)
            z = np.linspace(bot, top, 401)
            mass = integrate(lambda u: self.images(u, bot, top), self.pieces(bot, top))
            self.assertAlmostEqual(law.mass / mass, 1.0, places=13)
            ref = self.images(z, bot, top) / mass
            np.testing.assert_allclose(law.pdf(z), ref, rtol=0, atol=5e-14 * ref.max())
            # zero at both bounds and outside them, positive inside
            self.assertEqual(law.pdf(bot), 0.0)
            self.assertEqual(law.pdf(top), 0.0)
            self.assertEqual(law.pdf(bot - 0.1), 0.0)
            self.assertEqual(law.pdf(top + 0.1), 0.0)
            self.assertTrue(np.all(law.pdf(z[1:-1]) > 0.0))

    def test_a_single_reflection_would_break_the_zero_at_the_lower_bound(self):
        # which is why the reflections are reflected again
        bot, top = -1.0, 1.0
        single = norm.pdf(bot) - norm.pdf(2 * bot - bot) - norm.pdf(2 * top - bot)
        self.assertLess(single, -1e-3)
        self.assertEqual(_jumpless_normal(bot, top).pdf(bot), 0.0)

    def test_cdf_and_survival_against_quadrature(self):
        for bot, top in self.cases:
            law = _jumpless_normal(bot, top)
            pieces = self.pieces(bot, top)
            for dist in (1e-6, 1e-3, 0.1, 0.24, 0.26, 0.5 * (top - bot)):
                for z in (bot + dist, top - dist):
                    below = integrate(law.pdf, [bot, z]) if z > bot else 0.0
                    above = integrate(law.pdf, [z, top])
                    self.assertAlmostEqual(law.cdf(z) / below, 1.0, places=9)
                    self.assertAlmostEqual(law.sf(z) / above, 1.0, places=9)
            z = np.linspace(bot, top, 41)
            np.testing.assert_allclose(law.cdf(z) + law.sf(z), 1.0, rtol=0, atol=3e-14)
            self.assertAlmostEqual(integrate(law.pdf, pieces), 1.0, places=13)
            # the probability approaches each bound with the square of the distance
            near = law.cdf(bot + np.array([1e-5, 2e-5]))
            self.assertAlmostEqual(near[1] / near[0], 4.0, places=6)
            near = law.sf(top - np.array([1e-5, 2e-5]))
            self.assertAlmostEqual(near[1] / near[0], 4.0, places=6)

    def test_quantiles_invert_the_cdf(self):
        q = np.array([1e-12, 1e-6, 1e-3, 0.1, 0.5, 0.9, 0.999, 1 - 1e-6, 1 - 1e-12])
        low = q <= 0.5
        for bot, top in self.cases:
            law = _jumpless_normal(bot, top)
            z = law.ppf(q)
            self.assertTrue(np.all(np.diff(z) > 0.0))
            np.testing.assert_allclose(law.cdf(z[low]), q[low], rtol=1e-9)
            np.testing.assert_allclose(law.sf(z[~low]), 1.0 - q[~low], rtol=1e-9)
            self.assertEqual(law.ppf(np.array([0.0]))[0], bot)
            self.assertEqual(law.ppf(np.array([1.0]))[0], top)
            d = LogNormalTruncatedJumpless(mu=0.2, sigma=0.3, bot=bot, top=top)
            self.assertAlmostEqual(d.ppf(0.0) / d.infimum[0], 1.0, places=15)
            self.assertAlmostEqual(d.ppf(1.0) / d.supremum[0], 1.0, places=15)

    def test_moments_against_quadrature(self):
        for bot, top in self.cases:
            law = _jumpless_normal(bot, top)
            pieces = self.pieces(bot, top)
            mean = integrate(lambda z: z * law.pdf(z), pieces)
            second = integrate(lambda z: z * z * law.pdf(z), pieces)
            self.assertAlmostEqual(law.mean(), mean, places=13)
            self.assertAlmostEqual(law.variance() / (second - mean**2), 1.0, places=11)
            for c in (-0.4, 0.1, 0.8):
                for lo, hi in [
                    (bot, top),
                    (bot, bot + 0.2),
                    (0.0, 0.3),
                    (top - 0.2, top),
                ]:
                    exact = integrate(lambda z: np.exp(c * z) * law.pdf(z), [lo, hi])
                    got = float(law.expectation_exp(c, lo, hi))
                    self.assertAlmostEqual(got / exact, 1.0, places=11)

    def test_a_distant_upper_bound_gives_the_one_sided_distribution(self):
        one, two = _jumpless_normal(-3.0), _jumpless_normal(-3.0, 40.0)
        z = np.linspace(-3.0, 8.0, 301)
        np.testing.assert_allclose(two.pdf(z), one.pdf(z), rtol=0, atol=1e-15)
        np.testing.assert_allclose(two.cdf(z), one.cdf(z), rtol=0, atol=1e-15)
        self.assertAlmostEqual(two.mean(), one.mean(), places=14)
        self.assertAlmostEqual(two.variance(), one.variance(), places=14)
        self.assertAlmostEqual(
            float(two.expectation_exp(0.3, -np.inf, np.inf)),
            float(one.expectation_exp(0.3, -np.inf, np.inf)),
            places=14,
        )

    def test_mean_one_the_sd_of_the_log_and_discretization(self):
        for bot, top in [(-3.0, 3.0), (-2.0, 1.5)]:
            d = LogNormalTruncatedJumplessMeanOne.from_sd_log(0.1, bot=bot, top=top)
            self.assertEqual((d.bot, d.top), (bot, top))
            self.assertAlmostEqual(d.moment(1), 1.0, places=14)
            self.assertAlmostEqual(d.sigma**2 * d._law.variance(), 0.01, places=15)
            self.assertAlmostEqual(
                d.supremum[0], np.exp(d.mu + d.sigma * top), places=15
            )
            approx = d.discretize(7, method="equiprobable")
            self.assertAlmostEqual(np.dot(approx.pmv, approx.atoms[0]), 1.0, places=13)
            self.assertTrue(
                np.all(approx.atoms > d.infimum[0])
                and np.all(approx.atoms < d.supremum[0])
            )
            pieces = np.exp(d.mu + d.sigma * self.pieces(bot, top))
            self.assertAlmostEqual(integrate(d.pdf, pieces), 1.0, places=12)

    def test_bounds_too_narrow_are_refused(self):
        # The images cancel down to the distribution's mass, so below a mass of 1e-6 the
        # bounds are refused, with the series in sines pointed to: bounds too
        # narrow, or a bound too close to zero
        for bot, top in [(-0.2, 0.2), (-0.1, 0.1), (-0.001, 0.001), (-3.0, 1e-7)]:
            with self.assertRaisesRegex(ValueError, "series in\\s+sines"):
                _jumpless_normal(bot, top)
            with self.assertRaisesRegex(ValueError, "pull/1915"):
                LogNormalTruncatedJumplessMeanOne.from_sd_log(0.1, bot=bot, top=top)
        with self.assertRaises(ValueError):
            LognormPermIncShk(0.1, 7, bot=-0.2, top=0.2, tails="jumpless")

    def test_bounds_wide_enough_keep_their_digits(self):
        # Just above the least mass the distribution keeps about ten digits
        for bot, top in [(-0.3, 0.3), (-3.0, 1e-4)]:
            law = _jumpless_normal(bot, top)
            self.assertAlmostEqual(
                law.mass / _jumpless_mass_from_sines(bot, top), 1.0, places=9
            )
            self.assertGreater(law.mass, 1e-6)
            d = LogNormalTruncatedJumplessMeanOne.from_sd_log(0.1, bot=bot, top=top)
            pieces = np.exp(d.mu + d.sigma * np.linspace(bot, top, 9))
            self.assertAlmostEqual(integrate(d.pdf, pieces), 1.0, places=8)
            mean = integrate(lambda x: x * d.pdf(x), pieces)
            self.assertAlmostEqual(mean, 1.0, places=8)

    def test_the_mass_from_the_sines(self):
        # The series in sines and the images agree where both keep their digits
        for bot, top in [(-3.0, 3.0), (-1.0, 1.0), (-4.0, 1.0), (-0.5, 0.5)]:
            self.assertAlmostEqual(
                _jumpless_mass_from_sines(bot, top) / _jumpless_normal(bot, top).mass,
                1.0,
                places=12,
            )

    def test_with_sigma_zero_bounds_are_still_checked(self):
        # With sigma = 0 the distribution is a point, and it refuses the bounds
        # it would refuse with sigma above zero
        for kwds in (
            dict(top=-1.0),
            dict(top=0.0),
            dict(top=np.nan),
            dict(top=-np.inf),
            dict(bot=2.0, top=3.0),
        ):
            with self.assertRaises(ValueError):
                LogNormalTruncatedJumpless(sigma=0.0, **kwds)
            with self.assertRaises(ValueError):
                LogNormalTruncatedJumplessMeanOne(sigma=0.0, **kwds)
        point = LogNormalTruncatedJumplessMeanOne(sigma=0.0, top=3.0)
        self.assertIsInstance(point, DiscreteDistribution)
        self.assertEqual(point.atoms[0][0], 1.0)

    def test_expected_continuous_integrates_it(self):
        d = LogNormalTruncatedJumpless(mu=0.1, sigma=0.2, bot=-3.0, top=2.0)

        def expect(func, nodes):
            return float(expected_continuous(func, d, nodes=nodes))

        self.assertAlmostEqual(expect(lambda x: np.ones_like(x[0]), 8), 1.0, 12)
        self.assertAlmostEqual(expect(lambda x: x[0], 8) / d.moment(1), 1.0, 11)
        self.assertEqual(d.normal_coordinate()[1], 2.0)


class TruncatedLogNormalUnchangedTests(unittest.TestCase):
    """
    LogNormalTruncated, now built on the law of its log as the jumpless law is,
    gives the values it gave before, to rounding, and the same draws.
    """

    def test_values_as_before(self):
        # The values HARK 0.17.x's main gave (econ-ark/HARK 189751e0)
        d = LogNormalTruncatedMeanOne.from_sd_log(0.1, -3.0, 3.0)
        self.assertEqual(d.sigma, 0.10136041976422071)
        np.testing.assert_allclose(d.mu, -0.004999286685676649, rtol=0, atol=1e-15)
        np.testing.assert_allclose(
            d.discretize(7, method="equiprobable").atoms[0],
            [
                0.8502075621148192,
                0.9178823419256863,
                0.9587085393425105,
                0.9950678635098422,
                1.0328227307122522,
                1.0788517179683137,
                1.1664592444265764,
            ],
            rtol=1e-15,
        )
        d = LogNormalTruncated(mu=0.2, sigma=0.4, bot=-2.0, top=None, seed=7)
        x = np.array([0.5, 1.0, 1.7, 3.0])
        np.testing.assert_allclose(
            d.pdf(x),
            [0.0, 0.9006532982863253, 0.4266152847672957, 0.027277384618087732],
            rtol=1e-15,
        )
        np.testing.assert_allclose(
            d.cdf(x),
            [0.0, 0.29244046596551004, 0.791005102910299, 0.987377826889776],
            rtol=1e-15,
        )
        np.testing.assert_array_equal(
            d.ppf(np.array([0.01, 0.5, 0.99])),
            [0.5839273143499818, 1.235414783325525, 3.1080264050517545],
        )
        np.testing.assert_allclose(
            [d.moment(k) for k in (1, 2, -1.5)],
            [1.3428330369427175, 2.096888352740991, 0.834275584878861],
            rtol=1e-15,
        )
        np.testing.assert_allclose(
            d.partial_moment(1.0, np.array([0.0, 1.0]), np.array([1.0, np.inf])),
            [0.2381059773414918, 1.1047270596012257],
            rtol=1e-15,
        )
        np.testing.assert_array_equal(
            d.draw(4),
            [
                1.4001613147507865,
                2.0372516212415053,
                1.665198089167854,
                0.9241449190553113,
            ],
        )


if __name__ == "__main__":
    unittest.main()
