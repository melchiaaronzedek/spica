# Tile-decomposed tie resolution (TDTR): correctness

This note proves that TDTR (`twinflat/tdtr.py`) returns FAISS 1.8.0's `GpuIndexFlatIP` answer bit for bit: the D row
as fp32 bit patterns and the I row, including the order of equal scores and which tied item fills the last
positions. It is written so that it can go into the paper's tie section (theory.tex / method.tex). The references
"Prop. det", "Prop. cod", "Lemma blockmax", "Thm. topk", "Ass. chain" are to the paper (v9).

## 1. Setting

One query row q of an index X (N rows, fp32), K <= 2048. FAISS's tile width is C (`tile_cols`; 262,144 on a 141 GB
H200 for d > 32), there are n_T = ceil(N / C) column tiles, tile t holds the columns [tC, min(N, (t+1)C)), of width
w_t (w_t = C except possibly the last, ragged tile). s_j is the fp32 score FAISS computes for column j in its call
(the output bits of its SGEMM for that tile). Only n_T >= 2 is considered; with one tile there is no pair pass and
TDTR is not used.

**FAISS's program** (FAISS 1.8.0, `Distance.cu` `runDistance` for inner product with n_T >= 2; validated on GPU in
the prototype and here):

1. for each tile t: `L_t = BS_K(tile t)`, BlockSelect over the scores of the tile in column order, with the
   tile-relative column as payload. It writes K slots (key, payload) into the buffer row at positions
   [tK, (t+1)K).
2. `incrementIndex`: payload += tC in every slot of block t (sentinel slots included).
3. the answer is `PS_K(L_0 ++ L_1 ++ ... ++ L_{n_T-1})`, BlockSelectPair over the n_T K slots in buffer order.

`BS_K` and `PS_K` are exact K-selections: each returns an admissible output (Def. admissible) of its input
multiset as a sorted sequence, padded with FAISS's initial value (-FLT_MAX, -1) when its input has fewer than K
elements. (FAISS's correctness; tested by every bit-identity run.)

## 2. Two properties of the selection code

**Definition (comparison-equal).** Two non-NaN floats a, b are comparison-equal (a ≐ b) if a == b in IEEE
arithmetic, i.e. they are the same real number (only +0 and -0 are comparison-equal with different bits). Two key
sequences k, k' of the same length are *order-equivalent* if k_i ≐ k'_i for every slot i. Then every IEEE comparison
(<, >, ==) between two slots, or between a slot and a constant, has the same outcome on k and on k'.

**Lemma 1 (slot transport).** Let P be BS_K or PS_K of FAISS 1.8.0. There is a map pi from output positions to
input slots or initial constants, depending only on the vector of comparison outcomes of an execution, such that
output position j holds (key, payload) of input slot pi(j) (or the constant). In particular two executions on
order-equivalent key sequences use the same pi, whatever the payloads.

*Proof.* Prop. cod: the keys are never used in arithmetic or as addresses, control flow depends on them only through
comparison outcomes (and warp votes on counts of such outcomes), loop bounds and positions depend only on N, K and
the tiling. Payloads are never read except to be moved together with their key (every move in BlockSelect /
WarpSelect / the merge networks / `reduce()` moves the pair (k, v)). Run P with payload i in input slot i: by
induction over the instruction sequence, every register and shared-memory pair holds (key of slot i, i) for some
input slot i, or an initial constant, and which slot is determined by the outcomes so far. The output positions
therefore hold pi(j), and replacing the payloads (or replacing keys by comparison-equal keys, which leaves every
outcome unchanged) changes nothing but the moved contents. []

(Prop. cod is stated for identical keys; Lemma 1 is the same inspection, made explicit for payloads and for
comparison-equal keys. It was also tested on FAISS's binary in round 3: strictly increasing maps of the scores leave
I unchanged on 84,480 rows.)

**Lemma 2 (exact selection fixes the keys).** If the input of PS_K has at least K slots and its K-th largest key
T satisfies T > -FLT_MAX, then every output position j holds an input slot pi(j) whose key is >= T. *Proof.* PS_K's
output keys are the K largest input keys (exact selection), all >= T > -FLT_MAX, so none is the initial constant
-FLT_MAX; keys are only moved, so each output key came from an input slot. []

## 3. The per-tile lists TDTR builds

For tile t let s_(1),t >= s_(2),t >= ... be the tile's scores sorted, and let T be the row's K-th largest score
(over all N columns).

**TDTR's list** L'_t: the K largest exact scores of tile t sorted by (score desc, column asc), with tile-relative
columns as payloads; (-FLT_MAX, -1) in the slots beyond w_t when w_t < K. Also s'_t := the (K+1)-th value of the
same sort (or -inf if fewer than K+1 candidates).

**Lemma 3 (per-tile completeness).** Let the candidates C_t of tile t be the columns with fp16 score
\hat s_j >= theta_t, where theta_t is the directed cut of tau_t - 2m (m >= E_topk the row's margin; cut_down then
lowp_down, as pass 1), and tau_t is (a) the K-th largest of the maxima of the full blocks of width ch_t inside the
tile when there are >= K of them, else (b) the K-th largest single fp16 score of the tile when w_t >= K, else
(c) -inf. Then C_t contains every column j of tile t with s_j >= s_(K),t, and the (K+1)-th largest value over C_t
equals s_(K),t if and only if s_(K+1),t = s_(K),t.

*Proof.* In cases (a) and (b), K distinct real columns of the tile have \hat s >= tau_t (one per block in (a)),
so s_(K),t >= tau_t - E_topk (Lemma blockmax restricted to the tile). Every j with s_j >= s_(K),t then has
\hat s_j >= s_j - E >= tau_t - 2E >= theta_t (Thm. topk; the directed roundings make theta_t <= tau_t - 2m
exactly). Blocks whose maximum is below theta_t hold no such column, so scanning only the other blocks (and the
columns of a ragged tile's partial block) loses nothing. In case (c) every column is a candidate. The (K+1)-th
statement: every column tied with s_(K),t is in C_t (Cor. exact, per tile). []

With Ass. chain (calibrated: the FMA chain gives FAISS's bits for every column of every tile of the call, the
ragged tile included -- `col_tail_ok` -- and the row is in a full query tile or a verified partial height), the
re-scored values of C_t are FAISS's s_j bit for bit. *Sign of zero:* FAISS's cuBLAS epilogue writes
fma(acc, 1, +0), which turns a chain result of -0 into +0 and leaves every other value unchanged; a raw chain can
end in -0 when a negative partial sum underflows. So "FAISS's bits" means canon(chain), canon(-0) = +0, with the
rule read by calibrate() from FAISS's own output on sign-of-zero probe rows (`zero_canon`). TDTR applies the same
canon to every score it emits (chain re-scores, TieEmu tile keys; FAISS's tile lists already follow it). Since
-0 and +0 compare equal, canon changes no comparison outcome anywhere in the argument below, only output bits.
Hence:

**Corollary 4.** The key sequence of L'_t is the sorted sequence of the K largest scores of tile t (padded), which is
also the key sequence of FAISS's L_t up to comparison-equality (Prop. det, D part, applied to the tile). So
L_0 ++ ... and L'_0 ++ ... are order-equivalent, slot by slot. Moreover s'_t ≐ s_(K),t iff s_(K+1),t = s_(K),t.

**Definition (flag).** (t) is *flagged* if L'_t holds two comparison-equal keys >= T in adjacent slots, or its K-th
key is comparison-equal to s'_t and s'_t >= T. (T is computed from the lists: the K-th largest key of
L'_0 ++ ... ++ L'_{n_T-1}, which equals the row's K-th largest score, because each tile's list holds the tile's K
largest values and at most K of the row's top K lie in one tile.)

**Lemma 5 (list determination).** If t is not flagged, then for every slot i of block t whose key is >= T, the
slot holds the same column (and therefore the same key bits) in L_t and in L'_t.

*Proof.* Fix such a slot i with key v >= T. By Cor. 4 both lists hold v (up to ≐) at slot i, and the run J of
slots holding values ≐ v is the same in both lists. Since t is not flagged and v >= T, J = {i}. Let G be the
columns of tile t with score ≐ v. If |G| = 1, both lists hold that column at slot i. If |G| >= 2, the list
holds |J| = 1 < |G| of them, so some column of value v is not in L_t; an admissible tile output then has its K-th
key ≐ v (every column with a value above the K-th key is in the list), i.e. v ≐ s_(K),t = s_(K+1),t, so by Cor. 4
s'_t ≐ v >= T and t would be flagged. So |G| = 1. Same column, so the same s_j bits (Ass. chain). []

Slots with keys below T may hold different columns (and, for ±0, different key bits); slots of padding hold the
same sentinel (-FLT_MAX, -1) in both.

**Lemma 6 (flagged tiles).** For a flagged t TDTR uses FAISS's own L_t, from one of two sources:

* *FAISS on the tile:* `bfKnn` with the tile's columns as the whole index (N' = w_t <= C, so one tile), the flagged
  query rows padded with zero rows to a query-tile height that calibration verified to give full-tile bits
  (`heights`, else whole 512-row tiles). The SGEMM of that tile has the shape of FAISS's full call (same bits), and
  BS_K runs on the same keys in the same column order, so it returns L_t exactly (a deterministic program on the
  same input). Not used when w_t < K.
* *TieEmu's tile pass* (k <= 256 by default, full tiles only): FAISS's BlockSelect compiled from the verbatim
  headers, run on fp16 scores with the certified bound and exact chain scores wherever a comparison is not decided
  by the bound (invariants I1-I3 of the paper). Every comparison has FAISS's outcome, so by Prop. cod the list is
  FAISS's L_t, with exact keys. One CUDA block per (row, tile) pair; the only change to the emulator is that each
  block reads its tile offset from an array (`lazy == 2`). Rows where the emulator reports an undecidable
  comparison (counter 7) are not answered by TDTR.

In both cases TDTR checks that the returned keys are comparison-equal, slot by slot, to the keys of L'_t (they must
be, by Cor. 4); a row with any mismatch is not answered by TDTR.

## 4. The theorem

**Theorem (TDTR = FAISS).** Under Ass. chain (as calibrated) and for a row TDTR answers (the guards of §5 pass),
TDTR's (D, I) row equals FAISS's bit for bit.

*Proof.* Let F = L_0 ++ ... ++ L_{n_T-1} be FAISS's pair-pass input and G TDTR's (L'_t for unflagged t, FAISS's
L_t for flagged t), both after `incrementIndex` (a payload map applied slot by slot, identically). By Cor. 4 and
Lemma 6, F and G are order-equivalent, so by Lemma 1 PS_K uses the same pi on both. The input has n_T K >= K
slots and its K-th largest key is T > -FLT_MAX (guard), so by Lemma 2 every output position j holds an input slot
pi(j) with key >= T. That slot lies in some block t; if t is flagged, F and G hold the identical slot; if not, by
Lemma 5 they hold the same column with the same key bits, hence (after the increment) the same payload. So every
output position holds the same (key bits, payload) in both executions. TDTR runs FAISS's own BlockSelectPair and
incrementIndex (libtieemu, compiled from the verbatim FAISS 1.8.0 headers; the code only compares and moves keys,
so code generation cannot change an outcome). []

**Remarks.**
* Only the keys >= T and their columns matter; the order of equal keys below T, and which low key fills a slot, are
  irrelevant (they are moved like FAISS's but never output). This is why most tie rows need no tie emulation:
  ties *across* tiles are resolved by FAISS's own pair pass on exact keys.
* The flag is necessary, not only sufficient: in the prototype and the CPU tests, building every list as
  (score desc, column asc) without the flagged replacement gives a different answer on rows that are flagged (and
  only on such rows).
* Nothing in the proof uses which rows are tied; TDTR answers any row. "TDTR_ALL" (whole batches through TDTR, no
  pass-1 global selection) is therefore covered by the same theorem.
* The CPU test `tests/test_tdtr_cpu.py` checks the reduction on a model of FAISS whose per-tile tie order is an
  arbitrary permutation and whose pair pass is either an insertion top-k (FAISS's `key > warpKTop` rule) or a
  full bitonic network, and checks `tdtr.search` itself (cuts, candidates, ranks, the (K+1)-th, flags, padding,
  tiles narrower than K) against that model.

## 5. Guards (implementation conditions)

A row is answered by TDTR only if all of these hold; otherwise it goes on to the TwinFlat 1.0 path (TieEmu or
FAISS's brute force), which is itself byte-identical.

1. Calibration (`calibrate()`, per shard): `fma_ok` (the chain = FAISS's bits), `col_tail_ok` (the ragged tile too;
   RAGGED_TRUST_MIN = 64 columns), the TDTR chain kernel's own bits equal FAISS's on every calibration pair and on
   the subnormal probe (fp16-gather and fp32-gather variants), and TDTR == FAISS (D bits, I) on the 512 calibration
   rows at K = 64 and K = 1, for each source of flagged lists (FAISS on the tile; TieEmu tile pass). The
   chain check uses canon() under the calibrated zero-sign rule, and the subnormal / sign-of-zero probe rows
   (probe_queries) are part of it.
2. The row is finite, inside the fp16 range (same rule as pass 1), and FAISS scores it in a full query tile or a
   verified partial-tile height (rows of an unverified partial tile go to FAISS as they are).
3. n_T >= 2; precision fp16 or bf16; K <= MAX_K (1024).
4. Every (row, tile) has at least min(K, w_t) candidates, no (row, tile) has more than max(8K, 4096) blocks
   reaching its cut, and none has more than 65,536 candidates (candidate blow-up guards; each acts on its own row
   only -- e.g. an all-zero query, whose N scores all tie, is declined and goes to FAISS).
5. T > -FLT_MAX.
6. A flagged tile narrower than K is not answered by TDTR (FAISS's single-tile call with k > numVectors is not used).
7. FAISS's (or TieEmu's) list of a flagged tile has keys comparison-equal to L'_t; TieEmu reported no undecidable
   comparison.
8. Per K bucket of BlockSelect, the first use is bit-compared with FAISS (D bits and I) on up to 64 rows
   (`TDTR = "on"`), or (`TDTR = "auto"`) on every probe row (up to 2,048) together with a timing against FAISS; a
   mismatch turns TDTR off for that bucket.

## 6. Cost (per answered row)

* per tile: the fp16 scores of the tile (the pass-1 GEMM again, or instead of pass 1 in TDTR_ALL mode), the block
  maxima, a k-th-largest selection over C / ch_t block maxima, and |C_t| ≈ K + (columns within 2m below the
  tile's K-th score) exact chains (about 1.1-1.4 K per tile with ch_t such that C / ch_t >= 4K);
* per (row, tile) a top-(K+1) selection over its candidates by score (no global sort; any order among equal
  scores, which Lemma 5 allows);
* FAISS's pair pass over n_T K keys;
* FAISS's tile list only for flagged (row, tile) pairs.
