"""Independent checks on small grids covering every attainable spike train."""

from fractions import Fraction as F
from itertools import product
from math import floor
import unittest

from counter_stability import CounterReadout, DECAY, P, dot, example, patterns, winner


def direct_scores(model, starts):
    """Evaluate cumulative counts using floors, independently of the simulator."""
    scores = list(model.b)
    for i, u in enumerate(starts):
        for t, p in enumerate(model.p[i]):
            bit = floor(u + p) - floor(u)
            u += p
            for a in range(len(scores)):
                scores[a] += model.A[a][i][t] * bit
    return scores


class CounterTests(unittest.TestCase):
    def compare_all(self, model, denominator):
        # Every threshold lies on this grid when each p is a multiple of 1/d.
        for row in model.p:
            self.assertTrue(all((p * denominator).denominator == 1 for p in row))
        grid = [F(k, denominator) for k in range(denominator)]
        scores = [direct_scores(model, u) for u in product(grid, repeat=len(model.p))]
        center = direct_scores(model, [F(1, 2)] * len(model.p))
        c = center.index(max(center))
        checks = model.check()
        self.assertEqual({r.rival for r in checks}, set(range(len(center))) - {c})
        for r in checks:
            self.assertEqual(r.reference, c)
            self.assertEqual(r.margin, min(s[c] - s[r.rival] for s in scores))
            replay = direct_scores(model, r.starts)
            self.assertEqual(list(model.scores(r.starts)), replay)
            self.assertEqual(replay[c] - replay[r.rival], r.margin)
            if not r.safe:
                self.assertNotEqual(replay.index(max(replay)), c)
        self.assertEqual(all(r.safe for r in checks),
                         all(s.index(max(s)) == c for s in scores))

    def test_figure_2(self):
        rows = list(reversed(patterns(P)))
        self.assertEqual([u for u, _ in rows], [F(3, 4), F(1, 2), F(1, 4), 0])
        for t, (_, z) in enumerate(rows, 1):
            self.assertEqual([s for s, bit in enumerate(z, 1) if bit], [t, t + 4])
            response = F(0)
            for bit in z:
                response = response / 2 + bit
            self.assertEqual(response, F(17 * 2 ** (t - 1), 128))
            self.assertEqual(response, dot(DECAY, z))
        case, = example(0).check()
        self.assertEqual((case.margin, case.starts), (-F(119, 128), (F(3, 4), 0)))
        for bias in (0, F(1, 2), 1):
            self.compare_all(example(bias), 8)

    def test_equal_scores_at_the_minimum(self):
        self.assertEqual(winner([7, 7]), 0)
        for bias, reference, safe in [(F(119, 128), 0, True), (-F(119, 128), 1, False)]:
            model = example(bias)
            check, = model.check()
            self.assertEqual((check.margin, check.reference, check.safe), (0, reference, safe))
            self.compare_all(model, 4)

    def test_three_classes_and_signed_weights(self):
        p = [[F(1, 3), 0, 1], [F(2, 3), F(1, 3), F(2, 3)]]
        weights = [[[0, 1, 0], [1, 0, 0]],
                   [[2, 0, 0], [0, 0, -1]],
                   [[-1, 0, 0], [2, 0, 1]]]
        model = CounterReadout(p, weights, [1, 0, -1])
        self.compare_all(model, 6)
        left, right = model.check()
        self.assertNotEqual(left.starts, right.starts)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            example(0).scores([1, 0])
        with self.assertRaises(TypeError):
            example(0.1)
        with self.assertRaises(ValueError):
            CounterReadout([[1]], [[[1]], [[1, 2]]], [0, 0])


if __name__ == "__main__":
    unittest.main()
