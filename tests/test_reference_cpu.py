"""Cross-check the installed portable code against exact small examples on CPU."""
import numpy as np
import pytest
import torch

import spica
from spica import canon_portable, check


@pytest.mark.parametrize("metric", ["ip", "l2"])
@pytest.mark.parametrize("chunk", [1, 3, 8])
def test_ties_across_chunks(metric, chunk):
    # In IP, row 1 has a larger exact product than row 0. Both round to 1.
    if metric == "ip":
        x = [[1, 0], [1, 2**-13], [0, 1], [1, 0]]
        q, routine = [[1, 2**-13]], canon_portable.topk_ip
        expected = [1, 1, 1, 2**-13]
    else:
        x = [[1, 0], [0, 1], [0, 2], [1, 0]]
        q, routine = [[0, 0]], canon_portable.topk_l2int
        expected = [1, 1, 1, 4]
    vectors, queries = [torch.tensor(v, dtype=torch.float32) for v in (x, q)]
    for k in (1, 2, 4):
        d, i = routine(queries, vectors, k, chunk, {})
        assert d.tobytes() == np.array([expected[:k]], np.float32).tobytes()
        assert i.tobytes() == np.array([[0, 1, 3, 2][:k]], np.int64).tobytes()


@pytest.mark.parametrize("metric", ["ip", "l2"])
def test_portable_command(metric):
    x, q = check.synthetic(metric, 64, 16, 3, seed=42)
    # Duplicates and nonconsecutive identifiers cross the split.
    x[45] = x[0] = q[0]
    routine = canon_portable.topk_ip if metric == "ip" else canon_portable.topk_l2int
    expected = check.portable(x, q, metric, [1, 10])
    for k in (1, 10):
        parts = []
        for lo, hi in [(0, 17), (17, 64)]:
            d, i = routine(torch.from_numpy(q), torch.from_numpy(x[lo:hi]), k, 13, {})
            parts.append((d, i + lo))
        assert check.sha(*spica.merge(parts[::-1], k, metric)) == expected[k]


def test_interface_scope():
    with pytest.raises(ValueError, match="one GPU"):
        spica.Index(4, order="compat", gpus=[0, 1])
    index = spica.Index(4, metric="l2")
    d, i = index.search(np.zeros((1, 4)), 1)
    assert np.isposinf(d).all() and (i == -1).all()
