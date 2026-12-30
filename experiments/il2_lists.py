"""v19: per-tile top-K lists for integer L2 (BIGANN-type data: integers in [0, 255], d <= 128) from an exact int8
tensor-core GEMM, a block-max cut and torch.topk -- TDTR's L'_t (twinflat/docs/TDTR_PROOF.md section 3) built without
a re-scoring chain, because every key is an exact integer:

  key(q, x) = 2 q.x - |x|^2 = -(D - |q|^2), D = FAISS's squared L2 distance (exact in fp32 for this data: every term
  and partial sum is an integer below 2^24 when d * 255^2 * 2 < 2^24).
  With x8 = x - 128, q8 = q - 128 (int8):  q.x = S + 128 sum(q8) + 128 sum(x8) + 128^2 d,  S = q8.x8 (int32, exact)
  key = 2 S + colc[x] + rowc[q],  colc = 256 sum(x8) - |x|^2,  rowc = 256 sum(q8) + 2 * 128^2 d.

Per tile: S by torch._int_mm; one Triton pass gives the 64-column block maxima of 2 S + colc (rowc is a per-row
constant and changes no order); the K+1 largest block maxima select (K+1) * 64 candidate columns that contain every
column of the tile's top K+1 values (each value above the (K+1)-th block maximum lies in a selected block, and the
selected blocks hold at least K+1 values >= it); torch.topk over the candidates gives the sorted top K+1 keys.
So the key sequence equals FAISS's BlockSelect list (Cor. 4); columns at slots holding equal keys may differ, which
the flag test covers. The engine is not used or changed."""
import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _blockmax(S, colc, M, w, nb, s_row, m_row, BW: tl.constexpr, NBP: tl.constexpr):
        r = tl.program_id(0).to(tl.int64)               # row offsets exceed 2^31 at 10^4 rows x 262144
        b0 = tl.program_id(1) * NBP
        bi = b0 + tl.arange(0, NBP)
        cj = bi[:, None] * BW + tl.arange(0, BW)[None, :]
        ok = cj < w
        s = tl.load(S + r * s_row + cj, mask=ok, other=0)
        c = tl.load(colc + cj, mask=ok, other=0)
        v = tl.where(ok, 2 * s + c, -(1 << 30))
        mx = tl.max(v, axis=1)
        tl.store(M + r * m_row + bi, mx, mask=bi < nb)

    @triton.jit
    def _gather_blocks(S, colc, B, C, w, nsel, s_row, b_row, c_row, BW: tl.constexpr, NBP: tl.constexpr):
        r = tl.program_id(0).to(tl.int64)               # row offsets exceed 2^31 at 10^4 rows x 262144
        j = tl.program_id(1) * NBP + tl.arange(0, NBP)
        jm = j < nsel
        b = tl.load(B + r * b_row + j, mask=jm, other=0).to(tl.int64)
        cj = b[:, None] * BW + tl.arange(0, BW)[None, :]
        ok = (cj < w) & jm[:, None]
        s = tl.load(S + r * s_row + cj, mask=ok, other=0)
        c = tl.load(colc + cj, mask=ok, other=0)
        v = tl.where(ok, (2 * s + c).to(tl.float32), -3.0e38)
        o = j[:, None] * BW + tl.arange(0, BW)[None, :]
        tl.store(C + r * c_row + o, v, mask=jm[:, None])
    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False

import os
BW = int(os.environ.get("IL2_BW", "32"))      # 32 measured faster than 64
NBP = 16


def _pt(prof, name):
    """optional synchronised stage timing (prof = dict, or None for none)"""
    if prof is None:
        return
    import time
    torch.cuda.synchronize()
    now = time.perf_counter()
    if "_t" in prof:
        prof[name] = prof.get(name, 0.0) + now - prof["_t"]
    prof["_t"] = now


def blockmax(S, colc, w):
    m = S.shape[0]
    nb = -(-w // BW)
    M = torch.empty((m, nb), dtype=torch.int32, device=S.device)
    if HAVE_TRITON:
        grid = (m, -(-nb // NBP))
        _blockmax[grid](S, colc, M, w, nb, S.stride(0), M.stride(0), BW=BW, NBP=NBP)
    else:
        Kp = torch.add(colc[:w].view(1, -1), S[:, :w], alpha=2)
        if nb * BW != w:
            Kp = torch.nn.functional.pad(Kp, (0, nb * BW - w), value=-(1 << 30))
        M = Kp.view(m, nb, BW).amax(-1)
    return M


class IntL2:
    """state of one shard: X32 (fp32, exact integers 0..255) -> per-tile int8 copies made on the fly"""

    def __init__(self, X32, tile_cols):
        self.X32, self.TC = X32, tile_cols
        self.N, self.d = X32.shape
        dev = X32.device
        self.dev = dev
        ok = self.d % 8 == 0 and 2 * self.d * 255 * 255 < (1 << 24)
        colc = torch.empty(self.N, dtype=torch.int32, device=dev)
        step = 1 << 22
        for c0 in range(0, self.N, step):
            xc = X32[c0:c0 + step]
            ok = ok and bool(torch.equal(xc, xc.round())) and float(xc.min()) >= 0 and float(xc.max()) <= 255
            xi = xc.to(torch.int64)
            colc[c0:c0 + len(xc)] = (256 * (xi - 128).sum(1) - (xi * xi).sum(1)).to(torch.int32)
        self.colc = colc
        self.ok = bool(ok)

    def queries_ok(self, q32):
        return bool(torch.equal(q32, q32.round())) and float(q32.min()) >= 0 and float(q32.max()) <= 255

    def prep(self, q32):
        """the query rows of one call, prepared once for all tiles: (int8 rows padded for _int_mm, rowc, m)"""
        m = len(q32)
        mp = max(32, -(-m // 8) * 8)
        q8 = torch.zeros((mp, self.d), dtype=torch.int8, device=self.dev)
        q8[:m] = (q32 - 128).to(torch.int8)
        rowc = 256 * q8[:m].to(torch.int64).sum(1) + 2 * 128 * 128 * self.d
        return q8, rowc, m

    def tile_lists(self, t, qp, k, prof=None):
        """(keys (m, k+1) fp32 sorted desc, tile-relative ids (m, k+1) int64) of tile t, or None when the tile has
        fewer than BW * (k + 1) columns (the caller uses FAISS's list for that tile)"""
        c0 = t * self.TC
        c1 = min(self.N, c0 + self.TC)
        w = c1 - c0
        if w < BW * (k + 1):
            return None
        q8, rowc, m = qp
        wp = -(-w // 8) * 8
        x8 = torch.zeros((wp, self.d), dtype=torch.int8, device=self.dev)
        x8[:w] = (self.X32[c0:c1] - 128).to(torch.int8)
        _pt(prof, "prep")
        S = torch._int_mm(q8, x8.t())[:m]                        # (m, wp) int32
        if not S.is_contiguous():
            S = S.contiguous()
        cc = self.colc[c0:c1]
        _pt(prof, "gemm")
        M = blockmax(S, cc, w)
        _pt(prof, "blockmax")
        _, bid = torch.topk(M.float(), k + 1, dim=1, largest=True, sorted=False)
        _pt(prof, "topk_blocks")
        nsel = k + 1
        if HAVE_TRITON:
            bid = bid.contiguous()
            C = torch.empty((m, nsel * BW), dtype=torch.float32, device=self.dev)
            _gather_blocks[(m, -(-nsel // NBP))](S, cc, bid, C, w, nsel, S.stride(0), bid.stride(0), C.stride(0),
                                                 BW=BW, NBP=NBP)
        else:
            cols = (bid.to(torch.int64).unsqueeze(-1) * BW + torch.arange(BW, device=self.dev)).view(m, -1)
            valid = cols < w
            cols = cols.clamp(max=w - 1)
            C = (2 * torch.gather(S, 1, cols) + cc[cols]).float()   # exact (|.| < 2^24)
            C = torch.where(valid, C, torch.full_like(C, -3.0e38))
        _pt(prof, "gather")
        v, p = torch.topk(C, k + 1, dim=1, largest=True, sorted=True)
        keys = v + rowc.view(-1, 1).float()                      # exact: |key| < 2^24
        ids = torch.gather(bid.to(torch.int64), 1, p // BW) * BW + p % BW
        _pt(prof, "topk_final")
        return keys, ids
