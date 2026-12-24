"""canonical inner product with an exact int8 screen in place of the fp16 pass A (TIE_ORDER = "canonical").

Same contract, flags and output as graphcanon.GraphCanonIP (one captured CUDA graph per (rows, k); flagged rows go to
the caller's non-graph exact path). What changes is stage 2-4: the block maxima come from an int8 tensor-core product
that is exact in INT32, and the cut is certified by Lemma I8 below instead of by the fp16 bound. Pass B (_fbg, the
probed fp16 recomputation), the exact values (_rn32) and the selection (_sel / _sel_topk) are graphcanon's, unchanged.

Index side (built once per shard, CanonicalIP._i8): one fp32 scale s_x > 0 (max |x| / 127), x~_j = round(x_j / s_x) in
int8 (|x~| <= 127), the residual r_j = x_j - s_x x~_j (exact in fp64), R = max_j ||r_j|| and X = max_j ||x_j|| (fp64,
rounded up). Query side (inside the graph, per row): s_q > 0 (max |q| / 127; 1 for a zero row), q~ = clamp(round(q /
s_q), -127, 127) in int8, q^ = s_q q~ (exact in fp64), rho = ||q - q^|| and ||q^|| (fp64, rounded up), c = s_q s_x.
A_j = q~ . x~_j is an exact integer (|A_j| <= 127^2 d < 2^24 for d <= 1040), so c A_j is exact in fp64.

Lemma I8 (int8 screen). Let v_j = RN32(q . x_j), the canonical key. For every column j,
    |v_j - c A_j| <= E := rho X + ||q^|| R + gamma_d(2^-24) ||q|| X + d 2^-149.
Proof. q . x_j - c A_j = q . x_j - q^ . (s_x x~_j) = (q - q^) . x_j + q^ . r_j, so by Cauchy-Schwarz
|q . x_j - c A_j| <= rho ||x_j|| + ||q^|| ||r_j|| <= rho X + ||q^|| R. RN32 moves q . x_j by at most
2^-24 |q . x_j| + 2^-150 <= gamma_d(2^-24) ||q|| X + d 2^-149 (bounds.ref_term). The computed E multiplies the sum by
bounds.SLACK > 1, so it is >= the exact sum. []

Cut (stage 3). Let GA_g be the maximum of A over the columns of group g (G consecutive BN-wide blocks), A_K the K-th
largest GA_g over K distinct groups, and tau = c A_K - E (fp64, one step down). Each of the K groups holds a column j
with A_j = GA_g >= A_K, so v_j >= c A_j - E >= tau (Lemma I8): K distinct columns have key >= tau, hence the K-th largest
key v_(K) >= tau. A column with v_j >= v_(K) (boundary ties included) has c A_j >= v_j - E >= tau - E = c A_K - 2E, so
its block maximum A_b satisfies -2 A_b <= -2 A_K + 4 E / c; the work list keeps every (row group, block) in which a
row's -2 A_b is at most that value rounded up to fp32 (comparisons only). Pass B then keeps every column of a listed
block whose fp16 score is >= cut_down(tau, m), m the fp16 bound of graphcanon (bounds.combine): such a column has
fp16 score >= v_j - m >= tau - m. So the candidates hold every column with v_j >= v_(K) and at least K columns (the
K witnesses), which is what graphcanon's stages 6-7 need (Theorem 1, the complete-candidate premise).
"""
import torch
import triton
import triton.language as tl

from . import bounds as _bounds
from . import graphcanon as _gc
from .core import norm64_up, cut_down, fp16_normal

GR = _gc.GR
K_MAX = 1024               # k up to 1024 in the graph (cap below; overflow -> flag 1 -> non-graph path)
ROWS_MAX = 2048            # larger batches run as consecutive captured sub-batches of this height (CanonicalIP)
I8_CFG = {"BM": 128, "BK": 128, "num_warps": 8, "num_stages": 2}   # stage-1 configuration


def cap_for(k):
    return 1024 if k <= 16 else 2048 if k <= 64 else 4096 if k <= 256 else 8192


def _up64(x):
    return torch.nextafter(x, torch.full_like(x, float("inf")))


def _down64(x):
    return torch.nextafter(x, torch.full_like(x, float("-inf")))


def _f32_up(x64):
    x32 = x64.float()
    return torch.where(x32.double() < x64, torch.nextafter(x32, torch.full_like(x32, float("inf"))), x32)


def build_i8(sh):
    """the int8 copy of shard sh and its constants (Lemma I8): Xi (N x DP int8), sx, R, X, zero norms"""
    dev, N, d, DP = sh.dev, sh.N, sh.d, sh.DP
    amax = 0.0
    for a in range(0, N, 1 << 21):
        amax = max(amax, float(sh.X32[a:a + (1 << 21)].abs().max()))
    sx = float(torch.tensor(amax / 127.0 if amax > 0 else 1.0, dtype=torch.float32))   # an fp32 value
    Xi = torch.zeros((N, DP), dtype=torch.int8, device=dev)
    R = torch.zeros((), dtype=torch.float64, device=dev)
    sx64 = torch.tensor(sx, dtype=torch.float64, device=dev)
    for a in range(0, N, 1 << 21):
        x = sh.X32[a:a + (1 << 21)]
        xt = torch.clamp(torch.round(x / sx), -127, 127)
        Xi[a:a + len(x), :d] = xt.to(torch.int8)
        r = x.double() - sx64 * xt.double()                  # exact: both terms are fp32 x small-int values
        R = torch.maximum(R, norm64_up(r).max())
    X = torch.tensor(sh.xmax, dtype=torch.float64) * (1 + 2.0 ** -50)
    return {"Xi": Xi, "sx": sx, "R": float(R) * (1 + 2.0 ** -50), "X": float(X),
            "zN": torch.zeros(N, dtype=torch.int32, device=dev)}


class GraphCanonIP8(_gc.GraphCanonIP):
    """one captured canonical batch of M query rows, k results, on shard sh, with the int8 screen"""

    MODE = "canonical"

    def __init__(self, tf, sh, M, k, xn, i8):
        if not (1 <= k <= K_MAX and 1 <= M <= ROWS_MAX):
            raise _gc.GraphUnavailable("shape outside the int8 graph envelope")
        if sh.d > 1040 or sh.DP > 128:
            raise _gc.GraphUnavailable("int8 screen: d too large for one 128-wide K step")
        if sh._topk_kernel() != "fused" or sh.Xlp is None or sh.Xlp.dtype != torch.float16:
            raise _gc.GraphUnavailable("needs the fp16 copy for pass B")
        if tf.PRECISION != "fp16" or tf.MARGIN is not None or tf.MARGIN_MULT < 1.0 or tf.BOUND != "aposteriori":
            raise _gc.GraphUnavailable("needs the default certified filter")
        if torch.cuda.get_device_capability(sh.dev)[0] < 9:
            raise _gc.GraphUnavailable("int8 TMA screen needs sm_90")
        fk = tf._fk
        self.tf, self.sh, self.M, self.k, self.i8 = tf, sh, M, k, i8
        dev = sh.dev
        self.N, self.d, self.DP = sh.N, sh.d, sh.DP
        self.BN = tf.effective_block(sh.N, k, tf.FUSED_BN)
        gp = getattr(sh, "graph_probe", None) or {}
        if not gp.get("PASS") or self.BN not in gp.get("block_widths", []):
            raise _gc.GraphUnavailable("pass-B graph kernel not probed (Assumption 1) at this block width")
        self.NB = triton.cdiv(self.N, self.BN)
        self.G = fk._group_for(self.NB, k)
        if self.G < 2 and triton.cdiv(self.NB, self.G) < k:
            raise _gc.GraphUnavailable("too few blocks")
        self.NG = triton.cdiv(self.NB, self.G)
        if self.NG < k:
            raise _gc.GraphUnavailable("fewer groups than k")
        self.cap = cap_for(k)
        self.WCAP = triton.cdiv(M, GR) * self.NB
        if self.WCAP >= (1 << 31) or M * self.NB >= (1 << 31):
            raise _gc.GraphUnavailable("work list too long")
        self.nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        self.xn = xn
        self.g64 = _bounds.gamma(self.d, 2.0 ** -53) * (1 + 2.0 ** -50)
        self.refg = _bounds.gamma(self.d, 2.0 ** -24)
        self.Q32 = torch.zeros((M, self.d), dtype=torch.float32, device=dev)
        self.Q16 = torch.zeros((M, self.DP), dtype=torch.float16, device=dev)
        self.qi = torch.zeros((M, self.DP), dtype=torch.int8, device=dev)
        self.zM = torch.zeros(M, dtype=torch.int32, device=dev)
        self.MX = torch.empty((M, self.NB), dtype=torch.float32, device=dev)
        self.GM = torch.empty((M, self.NG), dtype=torch.float32, device=dev)
        self.WQ = torch.empty(self.WCAP, dtype=torch.int32, device=dev)
        self.WB = torch.empty(self.WCAP, dtype=torch.int32, device=dev)
        self.WN = torch.zeros(1, dtype=torch.int32, device=dev)
        self.C = torch.empty((M, self.cap), dtype=torch.int32, device=dev)
        self.CNT = torch.zeros(M, dtype=torch.int32, device=dev)
        self.FL = torch.zeros(M, dtype=torch.int32, device=dev)
        self.V = torch.empty((M, self.cap), dtype=torch.float32, device=dev)
        self.D = torch.empty((M, k), dtype=torch.float32, device=dev)
        self.I = torch.empty((M, k), dtype=torch.int64, device=dev)
        self.hD = torch.empty((M, k), dtype=torch.float32, pin_memory=True)
        self.hI = torch.empty((M, k), dtype=torch.int64, pin_memory=True)
        self.hF = torch.empty(M, dtype=torch.int32, pin_memory=True)
        from triton.tools.experimental_descriptor import create_2d_tma_descriptor
        self.cfg = dict(I8_CFG)
        self.qd = create_2d_tma_descriptor(self.qi.data_ptr(), M, self.DP, self.cfg["BM"], self.cfg["BK"], 1)
        self.xd = create_2d_tma_descriptor(i8["Xi"].data_ptr(), self.N, self.DP, self.BN, self.cfg["BK"], 1)
        self.cfg_record = dict(self.cfg, pass_a="int8_screen", BN=self.BN)
        self.graph = None
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(2):
                self._pipeline()
        torch.cuda.current_stream(dev).wait_stream(s)
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.Stream(device=dev)):
            self._pipeline()
        torch.cuda.synchronize(dev)
        self.graph = g

    def _pipeline(self):
        tf, fk, sh, i8 = self.tf, self.tf._fk, self.sh, self.i8
        from . import canonical as cn
        from . import graphl2 as gl
        M, k, d = self.M, self.k, self.d
        self.CNT.zero_(); self.FL.zero_(); self.WN.zero_()
        q = self.Q32
        # fp16 copy and bound for pass B (as graphcanon)
        self.Q16[:, :d].copy_(fp16_normal(q.to(torch.float16)))
        qn = norm64_up(q)
        dq = norm64_up(self.Q16[:, :d].double() - q.double())
        m = tf.MARGIN_MULT * _bounds.combine(dq, qn, sh.dxmax, sh.xmax, d, "fp16", "fp32", cut="directed")
        # int8 query copy and Lemma I8's E (fp64, rounded up)
        amax = q.abs().amax(1)
        # the fast path's input range (as CanonicalIP._in_range / _batch), per row on the GPU: flag 4 -> non-graph path
        bad = (qn * sh.xmax > 3.0e4) | (amax > 6.0e4) | ~torch.isfinite(qn)
        self.FL.copy_(torch.where(bad, 4, 0).to(torch.int32))
        sq = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
        qt = torch.clamp(torch.round(q / sq[:, None]), -127, 127)
        self.qi[:, :d].copy_(qt.to(torch.int8))
        qh = sq.double()[:, None] * qt.double()                      # exact (fp32 x small integer)
        rho = norm64_up(q.double() - qh)
        qhn = norm64_up(qh)
        E = (rho * i8["X"] + qhn * i8["R"] + self.refg * qn * i8["X"] + d * 2.0 ** -149) * _bounds.SLACK
        c = sq.double() * i8["sx"]                                   # exact (two fp32 factors)
        # stage 1: exact INT32 block minima of -2 A (the L2 kernel with zero norms)
        c8 = self.cfg
        grid = (min(self.nsm, triton.cdiv(M, c8["BM"]) * self.NB),)
        cn._int8_blockmin_tma[grid](self.qd, self.xd, self.zM, i8["zN"], self.MX, M, self.N, self.NB,
                                    NUM_SMS=self.nsm, DP=self.DP, BN=self.BN, BM=c8["BM"], BK=c8["BK"],
                                    num_warps=c8["num_warps"], num_stages=c8["num_stages"])
        cn._group_min[(triton.cdiv(M, 4), triton.cdiv(self.NB, 1024))](self.MX, self.GM, M, self.NB, self.NG,
                                                                      G=self.G, BR=4, BC=1024, num_warps=4)
        t = (self.GM.amin(1) if k == 1 else torch.topk(self.GM, k, dim=1, largest=False).values[:, -1]).double()
        AK = -0.5 * t                                                # exact
        thr8 = _f32_up(_up64(_up64(t + _up64(_up64(4.0 * E) / c)))).contiguous()
        tau = _down64(c * AK - E)                                    # c AK exact; one rounding, stepped down
        thr16 = cut_down(tau, m).contiguous()
        gl._work_l2[(triton.cdiv(M, GR), triton.cdiv(self.NB, 128))](self.MX, thr8, self.WQ, self.WB, self.WN, M,
                                                                    self.NB, self.WCAP, QG=GR, BC=128, num_warps=4)
        npg = self.nsm * _gc.PROGRAMS_PER_SM
        _gc._fbg[(npg,)](self.Q16, sh.Xlp, thr16, self.WQ, self.WB, self.WN, self.C, self.CNT, M, self.N, self.cap,
                         self.WCAP, sh.Xlp.stride(0), NPROG=npg, D=self.DP, BK=fk._bk(self.DP), BN=self.BN, GR=GR,
                         num_warps=_gc.FB_WARPS, num_stages=_gc.FB_STAGES)
        _gc._rn32[(M,)](self.Q32, sh.X32, self.C, self.CNT, qn, self.xn, self.V, self.FL, self.N, self.g64, D=d,
                        CAP=self.cap, CD=triton.next_power_of_2(d), CS=64, num_warps=4)
        if k >= _gc.SEL_TOPK_MIN_K:
            _gc._sel_topk(self.C, self.V, self.CNT, self.FL, self.D, self.I, self.cap, k)
            return
        _gc._sel[(M,)](self.C, self.V, self.CNT, self.FL, self.D, self.I, CAP=self.cap,
                       CP=triton.next_power_of_2(self.cap), K=k, num_warps=4)
