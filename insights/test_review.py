"""Independent checks of the comparison and its boundary cases."""

import unittest

from . import review


class ReviewTests(unittest.TestCase):
    def test_partition_ranges(self):
        a, b, c, d, e = review.calculate()
        self.assertEqual(
            [i.value for i in (a, b, c, d, e)], [52.5, 45.4, 45.1, 49.1, 55.0]
        )
        self.assertEqual(c.detail, "Range 41 to 52")

    def test_incomplete_or_repeated_experiment(self):
        rows = review.read(review.SOURCE)
        with self.assertRaises(ValueError):
            review.stability(rows[9:])
        with self.assertRaises(ValueError):
            review.stability(rows + rows[:9])
