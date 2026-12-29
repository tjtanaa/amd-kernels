# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""The expert weights' e8m0 block scales in 2 bits and one base a row, without loss.

For rows that span at most 3 exponents (K3.1's do): ``scale = base(row) + 2-bit code``. The kernels read
143 KB of scales an expert in aiter's layout (w2 padded from 12 to 16 columns) and 53 KB in this one: 4.1% of all bytes the
expert launch reads. A lane (quarter q16 of a k128 step, row l16) holds two n16 tiles (ni = 0, 1). Its nibble s is
``code(ni 0) | code(ni 1) << 2`` of k128 step s. w13: 28 nibbles, then base(ni 0), base(ni 1) as bytes = 16 B a lane.
w2: 3 nibbles, 4 zero bits, the two bases = 4 B a lane.
"""
import flydsl.expr as fx
import torch

from .common import H, I


def row_scales(codes, shift, bases):
    """Bytes 0 and 1 = e8m0 scales of tiles ni 0 and 1: the nibble of ``codes`` at bit ``shift`` + the bases in bits 16-31."""
    c = fx.Uint32(fx.Int32(codes)) >> fx.Uint32(fx.Int32(shift))
    return fx.Int32((fx.Uint32(fx.Int32(bases)) >> fx.Uint32(16)) + (c & fx.Uint32(3)) + ((c & fx.Uint32(12)) << fx.Uint32(6)))


def _pack(s: torch.Tensor, groups: int, kblk: int, steps: int):
    """aiter ``e8m0_shuffle`` bytes [groups, kblk, 64 lanes, 4 = (step parity, ni)] -> (nibbles [groups, 64, steps], bases)."""
    v = s.reshape(groups, kblk, 64, 2, 2).permute(0, 2, 1, 3, 4).reshape(groups, 64, kblk * 2, 2)[:, :, :steps]
    lo = v.amin(2)
    c = v - lo[:, :, None]
    if int(c.max()) > 3:
        return None, None
    return (c[..., 0] | c[..., 1] << 2).to(torch.int32), lo[..., 0].to(torch.int32) << 16 | lo[..., 1].to(torch.int32) << 24


def pack_scales2(s13: torch.Tensor, s2: torch.Tensor, chunk: int = 64):
    """``MoeWeights.s13`` / ``s2`` -> their 2-bit forms (int32), or None if a row spans more than 3 exponents (then the
    kernel must read the stock scales)."""
    n = s13.numel() // (2 * I * (H // 32))
    a, b = s13.view(torch.uint8).view(n, -1), s2.view(torch.uint8).view(n, -1)
    o13 = torch.empty(n, 2 * I // 32, 64, 4, dtype=torch.int32, device=s13.device)
    o2 = torch.empty(n, H // 32, 64, dtype=torch.int32, device=s13.device)
    sh = torch.arange(8, device=s13.device, dtype=torch.int32) * 4
    for i in range(0, n, chunk):
        e = a[i:i + chunk]
        c, lo = _pack(e, e.shape[0] * (2 * I // 32), H // 256, H // 128)
        d, lo2 = _pack(b[i:i + chunk], e.shape[0] * (H // 32), 2, I // 128)
        if c is None or d is None:
            return None
        w = torch.cat([c, c.new_zeros(*c.shape[:2], 4)], 2).view(*c.shape[:2], 4, 8) << sh
        w = w.sum(3).to(torch.int32)
        w[..., 3] |= lo
        o13[i:i + chunk] = w.view(e.shape[0], -1, 64, 4)
        o2[i:i + chunk] = ((d << sh[:3]).sum(2).to(torch.int32) | lo2).view(e.shape[0], -1, 64)
    return o13, o2
