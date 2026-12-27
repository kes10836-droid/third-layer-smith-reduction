#!/usr/bin/env python3
"""QRC-N: independent reference construction and checks against QRC-M.
Python 3.10+, numpy, sympy. Pass --backend path/to/verify_QRC_M.py.
No prior result JSON consumed. Fixed random seed; all arithmetic exact.
"""
import argparse, importlib.util, json, random
from pathlib import Path
from functools import lru_cache
import numpy as np
from sympy import Matrix
from sympy.matrices.normalforms import smith_normal_form
from sympy import ZZ

def ref(p):
    # Definition directly, no use of the production feature or wrap routines.
    y,u=np.divmod(np.arange(p*(p+1)),p+1)
    S = p*((y[:,None]+y[None,:])%p)+((y[:,None]+2*y[None,:])%p)+1
    M = S + np.where(u==p,p,(-u)%p)[:,None]+u[None,:]
    A = (M-1)%(p*p)+1
    E = (A-M)//(p*p)
    U=np.column_stack((y[:,None]==np.arange(p),u,(u==p).astype(int)-(u==0)))
    O=np.column_stack((U,E@U,E.T@U))
    return A.astype(object),E,U,O

def field_rank(M,p):
    # Column basis, with reduction against already chosen pivot columns.
    basis={}
    for c in np.asarray(M,dtype=np.int64).T:
        v=c.copy()%p
        for r,b in basis.items():
            v=(v-v[r]*b)%p
        nz=np.flatnonzero(v)
        if len(nz):
            r=int(nz[0]);basis[r]=v*pow(int(v[r]),-1,p)%p
    return len(basis)

def counts(D,p):
    # Independent local diagonalization, choosing a globally least-valuation
    # entry and dividing only by its exact p-power, not recursively dividing the
    # entire remaining matrix.
    mod=p**3; A=np.asarray(D,dtype=object).copy()%mod
    h,w=A.shape; out=[0,0,0]; r=0
    for v in range(3):
        pv=p**v
        while r<min(h,w):
            Z=np.argwhere(A[r:,r:]%(pv*p)!=0)
            if len(Z)==0:break
            i,j=Z[0]+r; A[[r,i]]=A[[i,r]]; A[:,[r,j]]=A[:,[j,r]]
            a=int(A[r,r]);assert a%pv==0
            # Direct Schur complement after normalizing the pivot unit.
            b=pow(a//pv,-1,mod//pv)
            X=A[r+1:,r].copy(); Y=A[r,r+1:].copy()
            assert not np.any(X%pv) and not np.any(Y%pv)
            A[r+1:,r+1:]=(A[r+1:,r+1:]-np.outer((X//pv)*b,Y))%mod
            out[v]+=1;r+=1
    return out

def direct_boundary(p,E,U,B):
    d=p+2; N=len(U); special=[0,1,2,p-2,p-1]
    # Unknowns [g special,h special,gamma,eta]. Generic h=gamma.
    G=np.zeros((d,12),dtype=np.int64);H=G.copy(); F=G.copy()
    for i,x in enumerate(special):
        G[x,i]=1; H[x,5+i]=1
    for x in range(3,p-2):H[x,10]=1
    F[-2,10]=1;F[-1,11]=1
    R= -E@U@G-E.T@U@H-U@F
    pairs=[(0,0),(0,2),(0,p-2),(0,p-1),(0,p),(1,0),(p-4,p-4),(p-4,p),(p-3,0),(p-3,p-4),(p-2,0),(p-2,4)]
    Q=np.array([R[y*(p+1)+u]-R[y*(p+1)+1] for y,u in pairs])
    assert np.array_equal(Q%p,B.M12%p)
    assert int(Matrix(B.M12.tolist()).det())==144
    # Direct second-difference comparison at all admissible generic blocks
    # for the six stated local formulas when the centered triple is interior.
    n=2*d
    C=np.column_stack((-E@U,-E.T@U))
    for k in range(2,p-3):
        y=p-2-k;start=y*(p+1)
        for z,terms in [
          (-3,{p:-1,d+p:1}),(-2,{p:-1,p+1:-1,d+p:1}),
          (-1,{p+1:1,d+p:1,k:1}),(0,{p+1:1,d+p:1,k+1:-1}),
          (2,{p:-1,d+p:1,d+p+1:-1}),
          (3,{p:-1,d+p+1:2,d+k+1:-1,d+k:1})]:
            u=k+z
            if not 2<=u<=p-2:continue
            v=np.zeros(n,dtype=np.int64)
            for i,c in terms.items():v[i]=c
            assert np.array_equal((C[start+u-1]-2*C[start+u]+C[start+u+1])%p,v%p),(p,k,z)
    return True

def invert(X,p,mod):
    n=len(X); A=np.column_stack((X,np.eye(n,dtype=object)))%mod
    for j in range(n):
        i=next(i for i in range(j,n) if int(A[i,j])%p)
        A[[i,j]]=A[[j,i]]; A[j]=A[j]*pow(int(A[j,j]),-1,mod)%mod
        v=A[:,j].copy(); v[j]=0
        A=(A-v[:,None]*A[j])%mod
    assert np.array_equal(A[:,:n],np.eye(n,dtype=object))
    return A[:,n:]

def actual_group(A,p,s,h,terms):
    mod=p**h;n=len(A);I=np.eye(n,dtype=object)
    def mul(x,y):return x@y%mod
    def power(x,e):
        if e<0:x=invert(x,p,mod);e=-e
        out=I.copy()
        while e:
            if e&1:out=mul(out,x)
            x=mul(x,x);e//=2
        return out
    leaves=[(I+p**s*A)%mod,(I+p**s*A.T)%mod]
    @lru_cache(None)
    def tree(T):
        if isinstance(T,int):return leaves[T],invert(leaves[T],p,mod)
        x,xi=tree(T[0]);y,yi=tree(T[1])
        return mul(mul(mul(x,y),xi),yi),mul(mul(mul(y,x),yi),xi)
    out=I.copy()
    for a,T in terms:out=mul(out,power(tree(T)[0],a))
    return (out-I)%mod

def tree(words,base=(0,1)):
    for x in words:base=(x,base)
    return base

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--backend',default=str(Path(__file__).with_name('verify_QRC_M.py')))
    ap.add_argument('--output',default=str(Path(__file__).with_name('QRC_N_results.json')))
    args=ap.parse_args(); spec=importlib.util.spec_from_file_location('production',args.backend)
    B=importlib.util.module_from_spec(spec);spec.loader.exec_module(B)
    rng=random.Random(20261227);out={'seed':20261227,'saturation':[],'group':[],'synthetic_arrowhead':0,'integer_smith_checks':[]}
    for p in (5,7,11,13,17,19,23,29,31,43,53):
        A,E,U,O=ref(p);r=field_rank(O,p);assert r==3*(p+2)
        row={'p':p,'rank':r,'N':len(O),'boundary_matrix':None}
        if p in B.SMALL:
            rows,d=B.SMALL[p]; det=int(Matrix(O[rows].tolist()).det())%p
            assert det==d;row['small_minor']=det
        else:row['boundary_matrix']=direct_boundary(p,E,U,B)
        out['saturation'].append(row);print(row,flush=True)
    for p,q in ((5,1),(5,2),(7,1),(7,2)):
        A,E,U,O=ref(p);O=O.astype(object);m=q*(p-1);k=m-1-q
        letters=[rng.randrange(2) for j in range(m-2)]
        shuffled=letters.copy();rng.shuffle(shuffled)
        # Same multidegree with negative power, as well as a single comb.
        sets=[[(1,tree(letters))],[(2,tree(letters)),(-3,tree(shuffled))]]
        for s in (1,2):
            ctx=B.stream_context(p,q)
            for kind,terms in enumerate(sets):
                t=m*s+k;G=actual_group(A,p,s,t+3,terms)
                assert not np.any(G%p**t),('divisibility',p,q,s,kind)
                D=G//p**t;K=B.core_and_endpoints(ctx,terms,s)
                assert np.array_equal(D,O@K@O.T%p**3),('factorization',p,q,s,kind)
                c=counts(D,p)
                assert c==counts(K,p)==B.arrow_certificate(K,p,p+2)['smith']
                row=dict(p=p,q=q,s=s,kind=kind,terms=terms,smith=c)
                out['group'].append(row);print(row,flush=True)
    # L1/L2: independent direct Gram identities and selected termwise
    # marked associative words, including actual and reduced power lifts.
    out['mixed_gram_pairs']=0;out['locality']=[]
    for p in (5,7,11,13,17,19,31):
        A,E,U,O=ref(p); y=np.arange(len(A))//(p+1)
        H=np.column_stack([np.array([pow(int(v),i,p) for v in y]) for i in range(p-3)])
        for F in (E,E.T):
            V=F@H%p;Z=V.T@V%p
            for a in range(p-3):
                for b in range(p-3-a):
                    assert Z[a,b]==0
                    out['mixed_gram_pairs']+=1
    for p,q in ((5,1),(5,2),(7,1),(7,2),(11,1),(11,2)):
        A,E,U,O=ref(p);m=q*(p-1);k=m-1-q;mod=p**(k+3)
        M=A-p*p*E;pure=(M,M.T);wrap=(E.astype(object),E.T.astype(object))
        y=np.arange(len(A))//(p+1)
        for reduced in (False,True):
            H=np.column_stack([np.array([pow(int(v),i,p) if reduced else int(v)**i for v in y],dtype=object) for i in range(1,p-1)])
            for typ in ('adjacent_mixed','separated','adjacent_equal'):
                # all selected wrap positions interior; q=1,p=5 has no
                # possible separated interior pair.
                pairs=[(i,j) for i in range(1,m-1) for j in range(i+1,m-1) if (j==i+1)==(typ!='separated')]
                for run in range(min(3,len(pairs))):
                    i,j=rng.choice(pairs);w=[rng.randrange(2) for _ in range(m)]
                    if typ=='adjacent_mixed':w[j]=1-w[i]
                    if typ=='adjacent_equal':w[j]=w[i]
                    V=H.copy()
                    for pos in range(m-1,-1,-1):
                        F=wrap[w[pos]] if pos in (i,j) else pure[w[pos]]
                        V=F@V%mod
                    D=(p**4*(H.T@V))%mod
                    assert not np.any(D%p**k)
                    D=D//p**k
                    z=not np.any(D)
                    if typ!='adjacent_equal':assert z,(p,q,typ,w,i,j)
                    out['locality'].append(dict(p=p,q=q,reduced_lift=reduced,type=typ,word=w,positions=[i,j],zero=bool(z)))
        print('locality',p,q,flush=True)
    # Adversarial random arrowheads independent of attainable group examples.
    for p in (5,7,13):
        for d in (3,6,9):
            for _ in range(15):
                K=np.zeros((3*d,3*d),dtype=object)
                # Core mixed valuations incl. all-zero rows, sparse and dense.
                j=rng.randrange(d+1); C=np.array([[rng.randrange(p**3) for x in range(d)] for y in range(d)],dtype=object)
                C[j:]*=p;C[:,j:]*=p
                K[:d,:d]=C%p**3
                for i in range(d):
                    for t in range(d,3*d):
                        K[i,t]=p*p*rng.randrange(p);K[t,i]=p*p*rng.randrange(p)
                c=counts(K,p);assert c==B.arrow_certificate(K,p,d)['smith']
                out['synthetic_arrowhead']+=1
                if d==3 and _==0:
                    Z=smith_normal_form(Matrix(K.tolist()),domain=ZZ)
                    exact=[sum(1 for z in range(3*d) if (int(Z[z,z])%p**(v+1) and not int(Z[z,z])%p**v)) for v in range(3)]
                    assert c==exact
                    out['integer_smith_checks'].append(dict(p=p,d=d,smith=c))
    out['status']='PASS';Path(args.output).write_text(json.dumps(out,indent=2)+'\n')
    print('PASS',len(out['saturation']),len(out['group']),out['synthetic_arrowhead'],flush=True)

if __name__=='__main__':main()
