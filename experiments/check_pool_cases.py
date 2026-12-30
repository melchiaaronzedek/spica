import numpy as np
from pool_check import check

x = np.arange(10,dtype="float32").reshape(10,1)
q = np.array([[9],[9],[9],[0]],dtype="float32")
ref = np.tile(np.arange(9,-1,-1,dtype="int64"),(4,1))
ans = np.array([[9,8],[8,9],[8,7],[9,8]],dtype="int64")
r = check(x,q,ans,ref,"ip")
assert r["excluded_boundary"] == [3] and r["changed_set"] == [2] and r["changed_list"] == [1,2,3]
ans[3] = [0,1]
r = check(x,q,ans,ref,"l2")
assert not r["excluded_boundary"] and r["changed_set"] == [2] and r["changed_list"] == [1,2]
print("Pooled fp64 set, order and boundary checks passed")
