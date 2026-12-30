"""Small scalar checks of the published test. No engine import or benchmark."""
from fractions import Fraction as Q
from pathlib import Path
import ast,math,re
base=Path(__file__).resolve().parents[1]
src=(base/'src/spica/_engine/twinflat/ext10.py').read_text()
for term in ['2.0 ** -480','2.0 ** 480','enable_fp_fusion=False','tl.fma(x, y, -h)','rn64(_exact_ip64(']:
    assert term in src
class Scalar:
    sign=staticmethod(lambda x: (x>0)-(x<0))
    full_like=staticmethod(lambda x,y:y)
    minimum=staticmethod(min)
    isfinite=staticmethod(math.isfinite)
    nextafter=staticmethod(math.nextafter)
ns={'torch':Scalar,'U53':2.**-53}
for node in ast.parse(src).body:
    if isinstance(node,ast.FunctionDef) and node.name in ['certify64','gamma']:
        code=ast.get_source_segment(src,node)
        exec(re.sub(r'(\w+)\.abs\(\)',r'abs(\1)',code),ns)
def case(name,x,y,expected=None):
    p=s=a=0.
    exact=Q(0)
    for u,w in zip(x,y):
        product=Q(u)*Q(w)
        exact+=product
        h=float(product)
        residual=float(product-Q(h))
        t=p+h; z=t-p
        q=(p-(t-z))+(h-z)
        p=t; s=s+(q+residual);a+=abs(h)
    v,ok=ns['certify64'](p,s,a,len(x))
    g=2*len(x)*2.**-53
    error=2*(g/(1-g))**2*a*(1+2.**-40)*(1+len(x)*2.**-53)+2.**-1060
    assert abs(Q(p)+Q(s)-exact)<=Q(error)
    if expected is not None:assert ok==expected,(name,v,ok)
    if ok:assert Q(v)==Q(float(exact))
    print(name,'certified' if ok else 'requires exact sum',float(exact))
case('regular',[1.25,2.5],[3.,4.],True)
case('negative',[-1.25,-2.5],[3.,4.],True)
case('zero',[0.,0.],[1.,1.],False)
case('midpoint',[1.,2.**-53],[1.,1.],False)
case('cancellation',[1.,2.**-60,-1.],[1.]*3,False)
case('near midpoint',[1.,2.**-53,2.**-80],[1.]*3,True)
case('smallest inputs',[2.**-480],[2.**-480],True)
case('largest inputs',[2.**480],[2.**480],True)
case('nonexact product',[1.1,2.3,4.4],[0.23,0.32,0.45])
