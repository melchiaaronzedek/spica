"""Checks that need no GPU."""
import os
import subprocess
import sys

import numpy as np
import pytest

import spica


def test_loads_without_faiss():
    code = "import spica, sys; e = spica.load(); assert e.NO_FAISS and not spica.has_compat(); assert 'faiss' not in sys.modules; print('ok')"
    r = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, SPICA_FAISS="off"), capture_output=True, text=True)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


def test_pinned_files():
    e = spica.load()
    from importlib import import_module
    v = import_module("twinflat._pins").verdict(e)
    assert v["ok"], v


def test_merge_equals_one_list():
    r = np.random.default_rng(0)
    for metric in ("ip", "l2"):
        s = r.integers(0, 9, (50, 400)).astype(np.float32)                    # many ties
        key = -s if metric == "ip" else s
        ids = np.broadcast_to(np.arange(400), s.shape)
        o = np.lexsort((ids, key), axis=1)[:, :20]
        parts = []
        for lo, hi in ((0, 3), (3, 150), (150, 400)):                         # the first part is shorter than k
            m = min(20, hi - lo); p = np.lexsort((ids[:, lo:hi], key[:, lo:hi]), axis=1)[:, :m]
            D = np.take_along_axis(s[:, lo:hi], p, 1); I = p + lo
            fill = -np.inf if metric == "ip" else np.inf
            parts.append((np.pad(D, ((0, 0), (0, 20 - m)), constant_values=fill), np.pad(I, ((0, 0), (0, 20 - m)), constant_values=-1)))
        D, I = spica.merge(parts, 20, metric)
        assert np.array_equal(I, o) and np.array_equal(D, np.take_along_axis(s, o, 1))


def test_arguments():
    with pytest.raises(ValueError):
        spica.Index(8, metric="cosine")
    with pytest.raises(ValueError):
        spica.Index(8, order="faiss")
    with pytest.raises(ValueError):
        spica.Index(8, gpus=[0, 0])
    ix = spica.Index(8)
    with pytest.raises(ValueError):
        ix.add(np.zeros((3, 7), np.float32))
    with pytest.raises(TypeError):
        ix.add(np.zeros((3, 8), np.complex64))
    D, I = ix.search(np.zeros((2, 8), np.float32), 5)                         # an empty index
    assert (I == -1).all() and np.isneginf(D).all()
