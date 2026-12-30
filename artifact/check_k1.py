"""Test the single-neighbour lane and warp reductions from Section S2.1."""
from itertools import product
import random

def reference(slots,l2,threads=128,width=32):
    # Strict per-lane key comparisons, lexicographic warp, then strict block.
    best=[None]*threads
    for j,p in enumerate(slots):
        i=j%threads
        if p is not None and (best[i] is None or (p[0]<best[i][0] if l2 else p[0]>best[i][0])):
            best[i]=p
    winners=[]
    for j in range(0,threads,width):
        a=[p for p in best[j:j+width] if p is not None]
        if a:winners.append((min if l2 else max)(a))
    return (min if l2 else max)(winners,key=lambda p:p[0])
def model(x,l2,t,w):
    signed=[(-k,-i) if l2 else (k,i) for k,i in x]
    top=max(k for k,i in signed)
    # Drop arbitrary worse entries and compact empty full steps. Retain lane order.
    cut=[p if p[0]==top or p[1]%3==1 else None for p in signed]
    seq=[]
    for j in range(0,len(cut),t):
        block=cut[j:j+t]
        if any(block) or len(block)<t:seq+=block
    # Independent formula for the winning pair, with the first occurrence per lane.
    first={}
    for j,p in enumerate(seq):
        if p is not None and p[0]==top:first.setdefault(j%t,p)
    warp=min(first)//w
    result=max(p for i,p in first.items() if i//w==warp)
    return tuple(-v for v in result) if l2 else result
n=0
for keys in product(range(3),repeat=8):
    x=list(zip(keys,[4,3,1,6,5,2,7,0]))
    for mode in (False,True):
        assert reference(x,mode,4,2)==model(x,mode,4,2)
        n+=1
print(n,'exhaustive reduced-geometry comparisons')
rng=random.Random(47); n=0
for length in [1,2,31,32,33,127,128,129,255,256,257,383,384,385,3815]:
    for mode in (False,True):
        for sample in range(20):
            # Test boundary ties, all-equal rows, gaps and flagged tile repair.
            tiles=[]
            for i in range(length):
                k=0 if sample==0 else (int(i%257==0) if sample==1 else rng.randrange(10))
                tiles.append([(k,i*4+j) for j in range(1+i%3)])
            actual=[min(t) if mode else max(t) for t in tiles]
            provisional=[t[0] for t in tiles]
            winner=model(provisional,mode,128,32)[0]
            patched=[a if len(t)>1 and a[0]==winner else t[0] for t,a in zip(tiles,actual)]
            assert reference(actual,mode)==model(patched,mode,128,32)
            n+=1
print(n,'128-thread comparisons with 32-thread warps')
# Gaps of one or more whole steps, equal winners on both sides, and partial tails.
for l2 in (False,True):
    for gap in (1,2,5):
        for tail in (0,1,31,32,33,127):
            x=[(0,3*i) for i in range((gap+2)*128+tail)]
            for i in (1,31,64,128*(gap+1)+1,128*(gap+1)+2,len(x)-1):
                x[i]=(-1 if l2 else 1,x[i][1])
            assert reference(x,l2)==model(x,l2,128,32)
print('36 empty-step and partial-tail cases')
