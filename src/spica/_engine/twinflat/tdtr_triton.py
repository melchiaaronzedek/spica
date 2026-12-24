"""Triton kernel of TDTR's per-tile cut: block maxima of a chunk S (m x W, fp16 / bf16, row stride ldS) of
low-precision scores, MX[r, b] = max(S[r, b*CH : (b+1)*CH]) -- exactly the stored values (fp16 max is exact), one
read of S. (The candidate re-scan that follows is in tdtr.py: torch gathers of the blocks reaching their cut.)"""
import torch
import triton
import triton.language as tl


@triton.jit
def _blockmax16(S, MX, NB, ldS, CH: tl.constexpr, BB: tl.constexpr):
    row = tl.program_id(0)
    b = tl.program_id(1) * BB + tl.arange(0, BB)
    bm = b < NB
    cols = b.to(tl.int64)[:, None] * CH + tl.arange(0, CH)[None, :]
    v = tl.load(S + row.to(tl.int64) * ldS + cols, mask=bm[:, None], other=float("-inf"))
    tl.store(MX + row.to(tl.int64) * NB + b, tl.max(v, 1), mask=bm)


def _bb(ch):
    return max(1, 4096 // ch)


def blockmax(S, W, ch):
    """(m x W/ch) block maxima of the first W columns of S (W a multiple of ch)"""
    m = S.shape[0]
    NB = W // ch
    MX = torch.empty((m, NB), dtype=S.dtype, device=S.device)
    BB = _bb(ch)
    _blockmax16[(m, triton.cdiv(NB, BB))](S, MX, NB, S.stride(0), CH=ch, BB=BB)
    return MX


from ._tlock import serialise as _serialise  # noqa: E402  (thread-safe launches, see _tlock.py)
_serialise(globals())
