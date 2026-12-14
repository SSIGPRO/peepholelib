import unittest
import torch
from peepholelib.peepholes.classifiers.paper_coverage import coverage


class TestCoverage(unittest.TestCase):
    def test_exact_cutoff_and_nominal_denominators(self):
        u, s = coverage(torch.tensor([[4,1],[9,1],[0,1],[0,0],[3,2]]))
        self.assertEqual(s["CL"], .5)
        self.assertEqual(s["CK"], .4)
        self.assertAlmostEqual(s["coverage"], 4/9)
        self.assertTrue(torch.equal(u[2], torch.tensor([0.,1.])))
        self.assertTrue(torch.isfinite(u).all())

    def test_no_hits(self):
        for counts in (torch.zeros(3,4), torch.eye(3), torch.ones(3,3)):
            _, s = coverage(counts)
            self.assertEqual(s["coverage"],0)


if __name__ == "__main__":
    unittest.main()
