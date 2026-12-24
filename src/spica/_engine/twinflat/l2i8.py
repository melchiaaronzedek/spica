"""int8 block minima for the canonical real-valued squared-L2 screen (CanonicalL2._l2screen, CHANGES_r13.md,
Lemma L2C8). Per row of X: s_x > 0 (the smallest fp32 >= max|x| / 127), x~ = rint(x / s_x) in int8, residual
r = x - s_x x~ (exact in fp64), R = max_j ||r_j|| (fp64, rounded up). Per query row likewise s_q, q~, q^ = s_q q~,
rho = ||q - q^||. A_ij = q~_i . x~_j is computed exactly in INT32 (|A| <= 127^2 d < 2^24 for d <= 1,040, so the fp32
conversion is exact); the epilogue forms v = fl(fl(s_q s_x) A) and g8 = fl(Xn + (-2) v), Xn = FAISS's fp32 squared
norm (the same Xn as the fp16 screen), and stores the block minima of g8 over BN-column blocks (+inf past N).
v = fl(fl(s_q s_x) A): two fp32 roundings, |v - q^.x^| <= (2u + u^2) |q^.x^| (u = 2^-24)."""
import torch
import triton
import triton.language as tl

D8_MAX = 1040              # |A| <= 127^2 d < 2^24: exact fp32 conversion of the INT32 accumulator


@triton.autotune(configs=[triton.Config({"BM": 128}, num_warps=8, num_stages=3),
                          triton.Config({"BM": 128}, num_warps=8, num_stages=4),
                          triton.Config({"BM": 64}, num_warps=4, num_stages=4),
                          triton.Config({"BM": 256}, num_warps=8, num_stages=3)],
                 key=["N", "D", "BN"])
@triton.jit
def _l2_blockmin_i8(Q, X, SQ, SX, XN, OUT, M, N, NB, D: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
                    BM: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    pid_m = pid % num_m
    pid_n = pid // num_m
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k0 in range(0, D, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(Q + rm.to(tl.int64)[:, None] * D + rk[None, :], mask=rm[:, None] < M, other=0)
        b = tl.load(X + rn.to(tl.int64)[None, :] * D + rk[:, None], mask=rn[None, :] < N, other=0)
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
    sq = tl.load(SQ + rm, mask=rm < M, other=0.0)
    sx = tl.load(SX + rn, mask=rn < N, other=0.0)
    xn = tl.load(XN + rn, mask=rn < N, other=0.0)
    c = sq[:, None] * sx[None, :]                      # one fp32 rounding
    v = acc.to(tl.float32) * c                         # one more (A is exact in fp32)
    g = tl.where(rn[None, :] < N, xn[None, :] + v * -2.0, float("inf"))
    tl.store(OUT + rm.to(tl.int64) * NB + pid_n, tl.min(g, axis=1), mask=rm < M)


def row_scale(a):
    """per row s = the smallest fp32 value >= max|a_row| / 127 (1 for a zero row) and the int8 codes rint(a / s)
    (|a / s| <= 127; computed in fp64)"""
    amax = a.abs().amax(dim=1).double()
    t = amax / 127.0
    s = t.float()
    s = torch.where(s.double() < t, torch.nextafter(s, torch.full_like(s, float("inf"))), s)
    s = torch.where(amax == 0, torch.ones_like(s), s)
    codes = torch.clamp(torch.round(a.double() / s.double()[:, None]), -127, 127)
    return s, codes


def quantize_rows(a, DP8):
    """(int8 codes padded to DP8 columns, fp32 scales, fp64 rounded-up residual norms, fp64 ||a^||)"""
    s, codes = row_scale(a)
    out = torch.zeros((a.shape[0], DP8), dtype=torch.int8, device=a.device)
    out[:, :a.shape[1]] = codes.to(torch.int8)
    ah = codes * s.double()[:, None]                              # exact in fp64 (24-bit s x 8-bit code)
    res = (a.double() - ah).norm(dim=1) * (1.0 + 2.0 ** -40)
    ahn = ah.norm(dim=1) * (1.0 + 2.0 ** -40)
    return out, s, res, ahn


def scales_ok(s):
    """every scale in [2^-50, 2^50]: s_q s_x and s_q s_x A are normal fp32 values (or zero)"""
    return bool(((s >= 2.0 ** -50) & (s <= 2.0 ** 50)).all())


def block_min_i8(q8, sq, X8, sx, xn, N, BN):
    M, D = q8.shape
    NB = triton.cdiv(N, BN)
    out = torch.empty((M, NB), dtype=torch.float32, device=q8.device)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * NB,)  # noqa: E731
    _l2_blockmin_i8[grid](q8, X8, sq, sx, xn, out, M, N, NB, D=D, BK=128 if D % 128 == 0 else 64, BN=BN)
    return out
