"""Average patches before a shared SVD projection. No changes to legacy reducers."""
import torch
from torch import nn
from torch.nn import functional as F
from .conv2d_avg_kernel_svd import flatten_conv2d_weight


def mean_patches(x, layer):
    """Match F.unfold(...).mean(-1) without materializing the patch matrix."""
    if layer.padding_mode != 'zeros' or isinstance(layer.padding, str):
        raise ValueError("Expected numeric zero padding")
    kh, kw = layer.kernel_size
    sh, sw = layer.stride
    dh, dw = layer.dilation
    ph, pw = layer.padding
    if ph or pw:
        x = F.pad(x, (pw, pw, ph, ph))
    if (kh, kw) == (1, 1):
        return x[:, :, ::sh, ::sw].mean((2, 3))
    windows = x.unfold(2, 1+(kh-1)*dh, sh).unfold(3, 1+(kw-1)*dw, sw)
    return windows[..., ::dh, ::dw].mean((2, 3)).flatten(1)


@torch.no_grad()
def energy_basis(layer, fraction=.99):
    """Full spectrum and compact right basis. Depthwise rows have disjoint support."""
    if not 0 < fraction <= 1:
        raise ValueError("Energy fraction outside (0,1]")
    dw = (isinstance(layer, nn.Conv2d) and layer.bias is None and
          layer.groups == layer.in_channels == layer.out_channels)
    if dw:
        w = layer.weight.double().flatten(1)
        s, index = w.norm(dim=1).sort(descending=True)
    else:
        if isinstance(layer, nn.Conv2d):
            w = flatten_conv2d_weight(layer)
        elif isinstance(layer, nn.Linear):
            w = layer.weight
            if layer.bias is not None:
                w = torch.column_stack((w, layer.bias))
        else:
            raise TypeError(type(layer))
        w = w.double()
        _, s, vh = torch.linalg.svd(w, full_matrices=False,
                                    driver='gesvd' if w.is_cuda else None)
    energy = s.square().cumsum(0)
    if not energy[-1] > 0:
        raise ValueError("Zero operator")
    k = int(torch.searchsorted(energy, energy[-1]*fraction))+1
    if dw:
        index = index[:k]
        vh = w[index]/s[:k, None]
    else:
        index = None
    return s, (vh[:k].to(layer.weight.dtype).contiguous(), index)


def project(layer, x, basis):
    vh, index = basis
    if isinstance(layer, nn.Conv2d):
        x = mean_patches(x, layer)
    if index is not None:
        x = x.reshape(len(x), layer.in_channels, -1).index_select(1, index)
        return (x*vh).sum(-1)
    if layer.bias is not None:
        x = torch.cat((x, torch.ones_like(x[:, :1])), 1)
    return F.linear(x, vh)
