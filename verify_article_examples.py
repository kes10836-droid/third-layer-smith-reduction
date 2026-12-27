#!/usr/bin/env python3
"""Exact checks for the explicit examples in the manuscript, independent of
the compressed evaluator. Python 3.10+; NumPy and SymPy via verify_QRC_N.
All modular matrix products use Python integers."""
from pathlib import Path
from functools import lru_cache
import json
import numpy as np
from verify_QRC_N import ref, counts

def comb(w,outermost_first=True):
    t=(0,1)
    for a in (reversed(w) if outermost_first else w):
        t=(int(a=='B'),t)
    return t

def run(p,q,terms,marker=1):
    A,E,U,O=ref(p)
    m=q*(p-1);k=m-1-q;mod=p**(k+3)
    A=A+(marker-1)*p*p*E;B=A.T
    @lru_cache(None)
    def eval_(t):
        if isinstance(t,int): return (A if t==0 else B)%mod
        x,y=map(eval_,t); return (x@y-y@x)%mod
    v=sum(c*eval_(t) for c,t in terms)%mod
    assert not np.any(v%p**k)
    return v//p**k
def main():
    C=(0,1);L=(0,(0,C));Cp=(1,0)
    examples=[
      ('live_comb',11,1,[(1,comb('A'*8))],[1,9,2]),
      ('live_middle',11,1,[(1,((C,L),L))],[1,9,1]),
      ('live_zero_third',11,1,[(1,((1,(Cp,1)),((Cp,0),(1,Cp))))],[1,9,0]),
      ('dark_rank_two',11,1,[(a,comb(w,False)) for a,w in [(1,'ABABABBA'),(7,'BBBABAAA'),(1,'ABABBBAA'),(10,'AABBAABB'),(7,'BAAABABB')]], [0,2,18]),
      ('dark_hidden_third',7,2,[(int(a),comb(w)) for a,w in [x.split() for x in '3 ABAABABABB;2 AAAABBABBB;2 ABABABBBAA;2 AABBBABBAA;6 AAABABABBB;4 BABBBAAABA;6 BABABAAABB;3 ABABAABBBA;4 BBBBABAAAA;4 ABBAABABAB;2 BABAAABABB;1 BAABAABABB;6 BBAAABBAAB;6 BBABBAAAAB;5 BBAABBAABA;1 BBAAABABAB;5 BAAABBABAB;2 AABBBBABAA;5 ABBABBBAAA;1 BBABAABBAA'.split(';')]], [0,0,12])]
    out=[]
    for name,p,q,terms,expected in examples:
        D=run(p,q,terms)
        z=counts(D,p)
        assert all(e is None or e==a for e,a in zip(expected,z)),(name,z,expected)
        row=dict(name=name,p=p,q=q,terms=terms,smith=z)
        if name=='dark_hidden_third':
            R=(run(p,q,terms,1)+run(p,q,terms,-1)-2*run(p,q,terms,0))*pow(2,-1,p**3)%p**3
            y=np.arange(p*(p+1))//(p+1);H=np.column_stack([np.array([int(v)**i for v in y],dtype=object) for i in range(1,p-1)])
            Q=H.T@R@H%p**3; assert not np.any(Q%p**2)
            J=Q//p**2
            assert J[-1,-1]==2 and np.count_nonzero(J)==1
            row['double_pairing']=[[int(x) for x in rr] for rr in J]
        print(name,z,flush=True);out.append(row)
    (Path(__file__).parent/'article_examples_results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__': main()
