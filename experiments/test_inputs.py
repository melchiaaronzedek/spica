"""CPU-only checks of study input readers, split recovery and the distributed CLI."""
from itertools import combinations
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

import recovery
from compare import compare
from vectors import matrix, read_rows


class StudyInputs(unittest.TestCase):
    def test_files(self):
        with tempfile.TemporaryDirectory() as work:
            for suffix, dtype in ((".u8bin","uint8"), (".fbin","float32"), (".f32bin","float32")):
                x = np.arange(32,dtype=dtype).reshape(8,4)
                f = Path(work)/("base"+suffix)
                f.write_bytes(np.asarray(x.shape,dtype="<u4").tobytes()+x.tobytes())
                np.testing.assert_array_equal(read_rows(f,1,4),x[1:4].astype("float32"))
                with self.assertRaises(ValueError):
                    read_rows(f,0,9)
                f.write_bytes(f.read_bytes()[:-1])
                with self.assertRaises(ValueError):
                    matrix(f)

    def test_synthetic(self):
        with tempfile.TemporaryDirectory() as work:
            for metric in ("ip","l2"):
                d = Path(work)/metric
                subprocess.run([sys.executable,"experiments/vectors.py",d,"--metric",metric,"--n","64","--nq","5"],check=True)
                x,q = matrix(d/"base.npy"),matrix(d/"queries.npy")
                np.testing.assert_array_equal(x[-5:],q)
                for role in ("canonical","compat","matched","sharded","direct"):
                    cmd = [sys.executable,"experiments/distributed.py","--base",d/"base.npy","--queries",d/"queries.npy",
                           "--metric",metric,"--nq","5","--ks","1,10","--role",role,"--out",d/"run","--validate-only"]
                    subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
                    self.assertFalse((d/"run").exists())

    def test_compare(self):
        with tempfile.TemporaryDirectory() as work:
            a, b = [Path(work)/name for name in ("a.npz","b.npz")]
            d = np.zeros((3,2),dtype=np.float32)
            i = np.arange(6,dtype=np.int64).reshape(3,2)
            np.savez(a,D=d,I=i)
            d[1,0] = -0.0
            i[2] = i[2,::-1]
            np.savez(b,D=d,I=i)
            scores,ids = compare(a,b)
            self.assertEqual(scores.tolist(),[True,False,True])
            self.assertEqual(ids.tolist(),[True,True,False])
            np.savez(b,D=d[:1],I=i[:1])
            with self.assertRaises(ValueError):
                compare(a,b)
            self.assertTrue(all(x.all() for x in compare(a,b,1)))
            with self.assertRaises(ValueError):
                compare(a,b,2)

    def test_recovery(self):
        for g in (4,8):
            for n in (512,509):
                plan = recovery.equal_plan(list(range(g)),16,n)
                for count in range(1,g):
                    for lost in combinations(range(g),count):
                        missing = [p for i in lost for p in plan[i]]
                        live = {i:v for i,v in plan.items() if i not in lost}
                        extra = recovery.rehome(missing,sorted(live),16,n)
                        full = recovery.coalesce(live,missing,16,n)
                        for pieces in (list(live.values())+list(extra.values()),list(full.values())):
                            rows = sorted(j for runs in pieces for a,b in runs for j in range(a,b))
                            self.assertEqual(rows,list(range(n)))


if __name__ == "__main__":
    unittest.main()
