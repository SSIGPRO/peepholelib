"""Property 6 compared with explicit patch projection on small CPU examples."""
import unittest
import torch
from torch import nn
from torch.nn import functional as F
from peepholelib.coreVectors.dimReduction.svds.mean_projection import (
    energy_basis, mean_patches, project, flatten_conv2d_weight,
)


class TestProjection(unittest.TestCase):
    def test_patch_order_and_energy(self):
        torch.manual_seed(42)
        x = torch.randn(4, 6, 12, 17, dtype=torch.double)
        for groups, bias, kernel, stride, pad, dilation in [
            (1, True, 1, 1, 0, 1), (1, False, 1, 2, 1, 1),
            (2, True, (2, 3), (2, 1), (1, 2), (2, 1)),
            (6, False, 5, 2, 2, 1), (6, True, 3, 1, 1, 1),
        ]:
            with self.subTest(groups=groups, kernel=kernel, bias=bias):
                layer = nn.Conv2d(6,6,kernel,stride,pad,dilation,groups,bias).double()
                patches = F.unfold(x,kernel,dilation,pad,stride)
                torch.testing.assert_close(mean_patches(x,layer),patches.mean(-1))
                if bias:
                    patches = torch.cat((patches,torch.ones_like(patches[:,:1])),1)
                s, basis = energy_basis(layer)
                vh, idx = basis
                if idx is not None:
                    vh = torch.block_diag(*layer.weight.flatten(1).unbind())[idx]/s[:len(idx),None]
                ref = (vh@patches).mean(-1)
                torch.testing.assert_close(project(layer,x,basis),ref)
                torch.testing.assert_close(s,torch.linalg.svdvals(flatten_conv2d_weight(layer)))

    def test_linear(self):
        for bias in (True,False):
            m = nn.Linear(6,4,bias=bias).double()
            x = torch.randn(2,6,dtype=torch.double)
            _,basis = energy_basis(m)
            z = torch.column_stack((x,torch.ones_like(x[:,0]))) if bias else x
            torch.testing.assert_close(project(m,x,basis), z@basis[0].T)


if __name__ == "__main__":
    unittest.main()
