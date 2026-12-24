"""Checks on an NVIDIA GPU, against the separate reference program."""
import numpy as np
import pytest
import torch

import spica
from spica import check

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")]
KS = (1, 10, 100)


@pytest.fixture(scope="module", params=["ip", "l2"])
def data(request):
    x, q = check.synthetic(request.param, 300_000, 96 if request.param == "ip" else 128, 64)
    return request.param, x, q, check.portable(x, q, request.param, KS)


def test_canonical(data):
    metric, x, q, ref = data
    ix = spica.Index(x.shape[1], metric); ix.add(x[:1000]); ix.add(x[1000:])
    for k in KS:
        assert check.sha(*ix.search(q, k)) == ref[k]
        assert ix.last_stats[0]["brute_rows"] == 0


def test_split_does_not_change_the_answer(data):
    metric, x, q, ref = data
    parts = []
    for lo, hi in ((0, 70_001), (70_001, 300_000)):
        ix = spica.Index(x.shape[1], metric); ix.add(x[lo:hi])
        parts.append({k: (lambda r: (r[0], r[1] + lo))(ix.search(q, k)) for k in KS})
    for k in KS:
        assert check.sha(*spica.merge([p[k] for p in parts], k, metric)) == ref[k]


def test_batch_does_not_change_the_answer(data):
    metric, x, q, _ = data
    ix = spica.Index(x.shape[1], metric); ix.add(x)
    D, I = ix.search(q, 10)
    for i in (0, 5, 63):
        d, j = ix.search(q[i:i + 1], 10)
        assert d.tobytes() == D[i:i + 1].tobytes() and j.tobytes() == I[i:i + 1].tobytes()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_two_gpus(data):
    metric, x, q, ref = data
    ix = spica.Index(x.shape[1], metric, gpus=[0, 1]); ix.add(x)
    for k in KS:
        for _ in range(3):
            assert check.sha(*ix.search(q, k)) == ref[k]


def test_more_neighbours_than_vectors():
    x, q = check.synthetic("ip", 50, 32, 4)
    ix = spica.Index(32); ix.add(x)
    D, I = ix.search(q, 60)
    assert D.shape == (4, 60) and (I[:, 50:] == -1).all() and (I[:, :50] >= 0).all()
