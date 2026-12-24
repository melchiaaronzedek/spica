"""FAISS 1.8 GpuIndexFlatL2 arithmetic, reproduced bit for bit (see NOTES_L2.md).

  ||v||^2   l2NormRowMajor<float, float4, 8, true> (impl/L2Norm.cu) when d % 4 == 0: thread t of a block of
            T = min(roundUp(d/4, 32), 1024) threads holds, for each float4 group j = t, t + T, ... of the row,
            u_j = fma(w, w, fma(z, z, fma(x, x, y * y)))            (PTX: mul.f32, then three fma.rn.f32)
            acc_t = (0 + u_t) + u_{t+T} + ...                          (add.f32)
            then a butterfly sum inside each warp (xor 16, 8, 4, 2, 1: a_l + a_{l^m}), and the warp sums
            (lane w of warp 0, zeros beyond the number of warps) are summed by the same butterfly.
            d % 4 != 0: l2NormRowMajor<float, float, 8, true>: acc_t = fma(x_j, x_j, acc_t) over j = t, t + T, ...
            (T = min(roundUp(d, 32), 1024)), same two butterflies. The norms of the index are computed once per
            add() over all rows; query norms per search call. The per-row arithmetic does not depend on the row's
            position (the 'last row tile' branch has the same instruction sequence).
  distance  GEMM with alpha = -2, beta = 0 gives p = -2 s (s = the sequential FMA chain; scaling by -2 is exact);
            the k-select kernel forms g = fl(||x||^2 + p) (l2SelectMin1 / l2SelectMinK) and selects the k smallest g;
            then runSumAlongRows adds ||q||^2 to the selected values and clamps: D = fl(g + ||q||^2), D = 0 if D < 0.
            With several column tiles the clamped D of every tile are merged by BlockSelectPair (smallest first).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _norm_threads(X, U, M, ld, D: tl.constexpr, NU: tl.constexpr, NT: tl.constexpr, NTP: tl.constexpr,
                  ITERS: tl.constexpr, VEC4: tl.constexpr, BR: tl.constexpr):
    """U[row, t] = the per-thread accumulator of FAISS's l2NormRowMajor for thread t < NT (zeros for t >= NU)"""
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    t = tl.arange(0, NTP)
    rmask = rows < M
    base = rows.to(tl.int64)[:, None] * ld
    acc = tl.zeros((BR, NTP), dtype=tl.float32)
    for it in range(ITERS):
        j = t + it * NT
        m = rmask[:, None] & (t[None, :] < NT) & (j[None, :] < NU)
        if VEC4:
            p = X + base + 4 * j[None, :]
            x = tl.load(p, mask=m, other=0.0)
            y = tl.load(p + 1, mask=m, other=0.0)
            z = tl.load(p + 2, mask=m, other=0.0)
            w = tl.load(p + 3, mask=m, other=0.0)
            u = tl.fma(w, w, tl.fma(z, z, tl.fma(x, x, y * y)))
            acc = acc + u
        else:
            x = tl.load(X + base + j[None, :], mask=m, other=0.0)
            acc = tl.fma(x, x, acc)
    tl.store(U + rows.to(tl.int64)[:, None] * NT + t[None, :], acc, mask=rmask[:, None] & (t[None, :] < NT))


def _butterfly32(a):
    """FAISS warpReduceAllSum on the last dimension (32 lanes): for m = 16, 8, 4, 2, 1: a_l = a_l + a_{l ^ m}"""
    lane = torch.arange(32, device=a.device)
    for m in (16, 8, 4, 2, 1):
        a = a + a[..., lane ^ m]
    return a


def faiss_geometry(d, max_threads=1024):
    vec4 = d % 4 == 0
    nu = d // 4 if vec4 else d
    nt = min(-(-nu // 32) * 32, max_threads)
    return vec4, nu, nt


def faiss_sqnorms(V, chunk=None, max_threads=1024):
    """FAISS 1.8's fp32 squared norms of the rows of V (M x d fp32 CUDA tensor, row stride V.stride(0))"""
    M, d = V.shape
    out = torch.empty(M, dtype=torch.float32, device=V.device)
    if M == 0:
        return out
    if V.stride(1) != 1:
        V = V.contiguous()
    vec4, nu, nt = faiss_geometry(d, max_threads)
    iters = -(-nu // nt)
    ntp = triton.next_power_of_2(nt)
    br = max(1, min(64, 4096 // ntp))
    chunk = chunk or max(br, (1 << 26) // (nt * 4) // br * br)
    nw = nt // 32
    for a in range(0, M, chunk):
        b = min(M, a + chunk)
        U = torch.empty((b - a, nt), dtype=torch.float32, device=V.device)
        Va = V[a:b]
        _norm_threads[(triton.cdiv(b - a, br),)](Va, U, b - a, Va.stride(0), D=d, NU=nu, NT=nt, NTP=ntp, ITERS=iters,
                                                 VEC4=vec4, BR=br)
        W = _butterfly32(U.view(b - a, nw, 32))[..., 0]                 # lane 0 of every warp
        P = torch.zeros((b - a, 32), dtype=torch.float32, device=V.device)
        P[:, :nw] = W
        out[a:b] = _butterfly32(P)[:, 0]
        del U, W, P
    return out


def combine(s, xn, qn):
    """FAISS's L2 values from the inner-product chain s and the norms (all fp32 tensors of one shape):
    g = fl(xn + (-2 s)) (what the k-select kernel compares), D = max(0, fl(g + qn)) (FAISS's output; -0.0 and NaN
    are kept as runSumAlongRows keeps them)"""
    g = xn + (-2.0 * s)
    D = g + qn
    D = torch.where(D < 0, torch.zeros_like(D), D)
    return g, D


def clamp_add(K, qn):
    """runSumAlongRows(qn, K, zeroClamp=true): fl(K + qn), 0 where that is < 0"""
    D = K + qn
    return torch.where(D < 0, torch.zeros_like(D), D)
