"""He's guided filter with a color guide, fast (He and Sun 2015): a mask's edge moved onto the picture's."""

import torch
import torch.nn.functional as F


def box_filter(x: torch.Tensor, radius: int) -> torch.Tensor:
    """The mean over the (2 radius + 1)² window of each pixel of (N, C, H, W), the window cut at the border."""
    return F.avg_pool2d(x, 2 * radius + 1, stride=1, padding=radius, count_include_pad=False)


def guided_filter(guide: torch.Tensor, mask: torch.Tensor, radius: int, epsilon: float, scale: int = 1) -> torch.Tensor:
    """`mask` (N, 1, H, W) filtered by `guide` (N, 3, H, W), both float in [0, 1], in a window of `radius` px and with
    the regularization `epsilon`; with `scale` above 1 the coefficients are found at 1/`scale` of the size, the radius
    with them, and brought up bilinearly. Returns (N, 1, H, W), not clamped."""
    full: torch.Tensor = guide
    if scale > 1:
        size: tuple[int, int] = (guide.shape[2] // scale, guide.shape[3] // scale)
        guide = F.interpolate(guide, size=size, mode='bilinear', align_corners=False)
        mask = F.interpolate(mask, size=size, mode='bilinear', align_corners=False)
        radius = max(1, radius // scale)
    r, g, b = guide[:, 0:1], guide[:, 1:2], guide[:, 2:3]
    means: torch.Tensor = box_filter(torch.cat((guide, mask, guide * mask, r * r, r * g, r * b, g * g, g * b, b * b), 1), radius)
    mean_guide, mean_mask = means[:, 0:3], means[:, 3:4]
    covariance: torch.Tensor = means[:, 4:7] - mean_guide * mean_mask
    mr, mg, mb = mean_guide[:, 0:1], mean_guide[:, 1:2], mean_guide[:, 2:3]
    variance: torch.Tensor = means[:, 7:13] - torch.cat((mr * mr, mr * mg, mr * mb, mg * mg, mg * mb, mb * mb), 1)
    rr, rg, rb, gg, gb, bb = (variance[:, k] + (epsilon if k in (0, 3, 5) else 0.0) for k in range(6))
    # the inverse of the symmetric 3x3 covariance of the guide, by its cofactors
    i_rr, i_rg, i_rb = gg * bb - gb * gb, gb * rb - rg * bb, rg * gb - gg * rb
    i_gg, i_gb, i_bb = rr * bb - rb * rb, rb * rg - rr * gb, rr * gg - rg * rg
    determinant: torch.Tensor = rr * i_rr + rg * i_rg + rb * i_rb
    c0, c1, c2 = covariance[:, 0], covariance[:, 1], covariance[:, 2]
    a: torch.Tensor = torch.stack((i_rr * c0 + i_rg * c1 + i_rb * c2, i_rg * c0 + i_gg * c1 + i_gb * c2,
                                   i_rb * c0 + i_gb * c1 + i_bb * c2), 1) / determinant[:, None]
    offset: torch.Tensor = mean_mask - (a * mean_guide).sum(1, keepdim=True)
    coefficients: torch.Tensor = box_filter(torch.cat((a, offset), 1), radius)
    if scale > 1:
        coefficients = F.interpolate(coefficients, size=full.shape[2:], mode='bilinear', align_corners=False)
    return (coefficients[:, :3] * full).sum(1, keepdim=True) + coefficients[:, 3:4]
