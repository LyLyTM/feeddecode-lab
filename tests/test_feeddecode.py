import math
import random
import unittest

from feeddecode.core import (
    Code,
    bivariate_bicycle,
    cylinder,
    dp_free_energies,
    fault_histogram,
    gf2_nullspace,
    gf2_rank,
    hook_fault_patterns,
    ler_from_histogram,
    ler_mismatched,
    perturbed_ensemble_ler,
    popcount,
    quotient_reps,
    steane,
    toric,
)


class TestGF2(unittest.TestCase):
    def test_nullspace(self):
        rows = [0b101, 0b011]
        basis = gf2_nullspace(rows, 3)
        self.assertEqual(len(basis), 1)
        for v in basis:
            for r in rows:
                self.assertEqual(popcount(v & r) & 1, 0)

    def test_quotient_reps(self):
        ker = gf2_nullspace([0b110], 3)
        reps = quotient_reps(ker, [0b110])
        self.assertEqual(len(reps), 1)

    def test_rank(self):
        self.assertEqual(gf2_rank([0b101, 0b011, 0b110]), 2)


class TestCodes(unittest.TestCase):
    def test_steane_params(self):
        c = steane()
        self.assertEqual((c.n, c.k, c.distance()), (7, 1, 3))

    def test_toric_params(self):
        c = toric(3)
        self.assertEqual((c.n, c.k, c.distance()), (18, 2, 3))

    def test_cylinder_params(self):
        c = cylinder(4, 2)
        self.assertEqual((c.n, c.k, c.distance()), (20, 2, 3))

    def test_bb_params(self):
        c = bivariate_bicycle(2, 6)
        self.assertEqual((c.n, c.k, c.distance()), (24, 3, 6))

    def test_histogram_totals(self):
        c = cylinder(3, 2)
        hist = c.histogram()
        total = sum(cnt for row in hist.values() for _, cnt in row)
        self.assertEqual(total, 1 << c.n)
        sizes = {sum(cnt for _, cnt in row) for row in hist.values()}
        self.assertEqual(len(sizes), 1)  # all classes equal size

    def test_partition_function_sum(self):
        c = steane()
        p, q = 0.03, 0.03 / 0.97
        ztot = sum(
            est["z"]
            for _s, _zt, classes in c.analyse(p)
            for est in classes.values()
        )
        self.assertAlmostEqual(ztot, (1 + q) ** c.n, places=9)

    def test_free_energy_ordering(self):
        # F_exact <= F_trunc <= F_deg <= F_saddle
        c = cylinder(4, 2)
        for _s, _zt, classes in c.analyse(0.03):
            for est in classes.values():
                self.assertLessEqual(est["exact"], est["trunc2"] + 1e-12)
                self.assertLessEqual(est["trunc2"], est["trunc1"] + 1e-12)
                self.assertLessEqual(est["trunc1"], est["deg"] + 1e-12)
                self.assertLessEqual(est["deg"], est["saddle"] + 1e-12)

    def test_exact_decoder_optimal(self):
        c = cylinder(4, 2)
        lers = c.logical_error_rates(0.03)
        for mode, ler in lers.items():
            self.assertLessEqual(lers["exact"], ler + 1e-15, mode)

    def test_saddle_gap_cylinder(self):
        # boundary asymmetry: saddle-only loses >10% vs exact
        c = cylinder(4, 2)
        lers = c.logical_error_rates(0.01)
        self.assertGreater(lers["saddle"] / lers["exact"], 1.10)
        self.assertLess(lers["deg"] / lers["exact"], 1.01)

    def test_symmetric_code_no_gap(self):
        c = steane()
        lers = c.logical_error_rates(0.05)
        self.assertAlmostEqual(lers["saddle"], lers["exact"], places=12)

    def test_truncation_examined_monotone(self):
        c = toric(3)
        for _s, _zt, classes in c.analyse(0.01):
            for est in classes.values():
                self.assertLessEqual(est["examined0"], est["examined1"])
                self.assertLessEqual(est["examined1"], est["examined2"])
                self.assertLessEqual(est["examined2"], c.class_size())

    def test_ball_radius_large_is_exact(self):
        c = steane()
        ler, frac = c.ball_estimates(0.05, radius=7)
        exact = c.logical_error_rates(0.05)["exact"]
        self.assertAlmostEqual(ler, exact, places=12)
        self.assertAlmostEqual(frac, 1.0, places=12)

    def test_descent_preserves_class(self):
        c = toric(3)
        rng = random.Random(1)
        for _ in range(50):
            e = rng.getrandbits(c.n)
            d, _steps = c.descent(e)
            self.assertEqual(c.syndrome(d), c.syndrome(e))
            self.assertEqual(c.logical_class(d), c.logical_class(e))
            self.assertLessEqual(popcount(d), popcount(e))
            # local minimum: no move improves
            for mv in c.moves:
                self.assertGreaterEqual(popcount(d ^ mv), popcount(d))

    def test_moves_preserve_class(self):
        for c in (steane(), toric(3), cylinder(4, 2)):
            for mv in c.moves:
                self.assertEqual(c.syndrome(mv), 0)
                self.assertEqual(c.logical_class(mv), 0)

    def test_particular_solution(self):
        for c in (steane(), toric(3), cylinder(4, 2)):
            for s in c.syndromes:
                e = c.particular_solution(s)
                self.assertIsNotNone(e)
                self.assertEqual(c.syndrome(e), s)

    def test_coset_reps(self):
        c = cylinder(4, 2)
        reps = c.coset_reps()
        for l, e in reps.items():
            self.assertEqual(c.syndrome(e), 0)
            self.assertEqual(c.logical_class(e), l)


class TestFaultModel(unittest.TestCase):
    def test_fault_histogram_total(self):
        c = cylinder(3, 2)
        patterns = hook_fault_patterns(c)
        hist = fault_histogram(c, patterns)
        total = sum(cnt for row in hist.values() for _, cnt in row)
        self.assertEqual(total, 1 << len(patterns))

    def test_data_only_faults_match_histogram(self):
        c = steane()
        patterns = [1 << j for j in range(c.n)]
        hist = fault_histogram(c, patterns)
        self.assertEqual(hist, c.histogram())

    def test_hook_mismatch_hurts(self):
        c = cylinder(4, 2)
        true_hist = fault_histogram(c, hook_fault_patterns(c))
        assumed = c.histogram()
        matched = ler_from_histogram(true_hist, c.k, 0.01)["exact"]
        mismatched = ler_mismatched(true_hist, assumed, c.k, 0.01)
        self.assertGreater(mismatched, matched)


class TestPerturbedPriors(unittest.TestCase):
    def test_dp_matches_histogram(self):
        c = cylinder(3, 2)
        p = 0.03
        q = p / (1 - p)
        free, saddle = dp_free_energies(c, [q] * c.n)
        for s, _zt, classes in c.analyse(p):
            for l, est in classes.items():
                self.assertAlmostEqual(free[(s, l)], est["exact"], places=9)
                self.assertAlmostEqual(saddle[(s, l)], est["saddle"], places=9)

    def test_zero_sigma_ensemble_is_exact(self):
        c = cylinder(4, 2)
        ler = perturbed_ensemble_ler(c, 0.01, sigma=0.0, restarts=3)
        exact = c.logical_error_rates(0.01)["exact"]
        self.assertAlmostEqual(ler, exact, places=12)

    def test_ensemble_not_worse_than_single_much(self):
        c = cylinder(4, 2)
        exact = c.logical_error_rates(0.01)["exact"]
        ens = perturbed_ensemble_ler(c, 0.01, sigma=0.5, restarts=16, seed=3)
        self.assertGreaterEqual(ens, exact - 1e-15)
        self.assertLess(ens / exact, 1.05)


if __name__ == "__main__":
    unittest.main()
