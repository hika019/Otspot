"""Check stacked QR constraints against independent interval bounds."""
import unittest

from cbflib import CbfDoc, cbf2cvxpy


class Batch(unittest.TestCase):
    def test_independent_intervals(self):
        # |x| <= sqrt(2*2*1) and |y-1| <= sqrt(2*1*4.5).
        doc = CbfDoc(n=2, var_blocks=[("F", 2)], m=6,
                     con_blocks=[("QR", 3), ("QR", 3)],
                     obj_a={0: -1., 1: -2.}, a_coord={(2, 0): 1., (5, 1): 1.},
                     b_coord={0: 2., 1: 1., 3: 1., 4: 4.5, 5: -1.})
        x, problem = cbf2cvxpy(doc)
        self.assertEqual(len(problem.constraints), 1)
        self.assertAlmostEqual(problem.solve(solver="CLARABEL"), -10., places=6)
        self.assertAlmostEqual(x.value[0], 2., places=6)
        self.assertAlmostEqual(x.value[1], 4., places=6)


if __name__ == "__main__":
    unittest.main()
