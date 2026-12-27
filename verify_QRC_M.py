#!/usr/bin/env python3
"""QRC-M exact verification, Python 3.10+, NumPy.
Saturated feature factorization, streamed moments, and exact arrowhead Smith certificate.
Standalone; dense helpers for independent verification.
"""
import math, random, json
from functools import lru_cache
from collections import Counter
from pathlib import Path
import numpy as np

def deg(T):return 1 if isinstance(T,int) else deg(T[0])+deg(T[1])
def comb(w):
 T=(0,1)
 for x in w:T=(x,T)
 return T
def swap(T):return 1-T if isinstance(T,int) else tuple(swap(x)for x in T)
def rndtree(m,rng,balanced=False):
 if m==1:return rng.randrange(2)
 j=rng.randrange(max(1,m//3),min(m-1,2*m//3)+1) if balanced else rng.randrange(1,m)
 return rndtree(j,rng,balanced),rndtree(m-j,rng,balanced)
def live_scalar(T,p):
 # c0 from QRC-A; nonzero iff live at resonance
 r=(-2%p,pow(-2,-1,p));aa=(1,2)
 def f(T):
  if isinstance(T,int):return 1,r[T],aa[T]
  d,R,c=f(T[0]);e,S,b=f(T[1])
  return d+e,R*S%p,c*b*(pow(R,-e,p)-pow(S,-d,p))%p
 return f(T)[2]
def word_stats(T,p):
 # first min(2,length), last; exact signed coefficients modulo p
 def f(T):
  if isinstance(T,int):return {((T,),T):1}
  A,B=(f(t)for t in T);out=Counter()
  def prod(A,B,sign):
   for (a,i),c in A.items():
    for (b,j),d in B.items():
     out[((a+b)[:2],j)]+=sign*c*d
  prod(A,B,1);prod(B,A,-1)
  return {k:v%p for k,v in out.items() if v%p}
 S=f(T);a=[0,0];b=[0,0]
 for ((x,y),z),c in S.items():
  a[x]=(a[x]+c*(2*z-1))%p
  b[x]=(b[x]+c*(2*y-1)*(2*z-1))%p
 assert a[0]==a[1]
 return a[0],b[0],b[1]

def canonical(p):
 b=p+1;N=p*b;d=p+2
 S=np.array([[p*((y+x)%p)+(y+2*x)%p+1 for x in range(p)]for y in range(p)],dtype=object)
 e=np.ones(N,dtype=object);c=np.tile(np.arange(b,dtype=object),p);x=np.zeros(N,dtype=object);x[1]=1;x[0]=-1
 r=np.tile(np.array([(-u)%p for u in range(p)]+[p],dtype=object),p)
 U=np.zeros((N,d),dtype=object)
 for i in range(N):
  y,u=divmod(i,b);U[i,y]=1;U[i,p]=u;U[i,p+1]=int(u==p)-int(u==0)
 L=np.zeros((d,d),dtype=object);L[:p,:p]=S+p;L[p,:p]=-1;L[p+1,:p]=p;L[:p,p]=1
 M=U@L@U.T
 A=np.array([[1+(S[i//b,j//b]-1+r[i]+c[j])%(p*p) for j in range(N)]for i in range(N)],dtype=object)
 E=(A-M)//(p*p);assert np.array_equal(A,M+p*p*E)
 return A,(M,M.T),(E,E.T),e,c,U[:,-1],x

def lie(T,X,mod):
 @lru_cache(None)
 def f(T):
  if isinstance(T,int):return X[T]%mod
  A,B=(f(t)for t in T);return (A@B-B@A)%mod
 return f(T)

def rank(A,p):
 A=np.array(A,dtype=np.int64)%p;r=0
 for j in range(A.shape[1]):
  z=np.flatnonzero(A[r:,j])
  if not len(z):continue
  i=r+z[0];A[[r,i]]=A[[i,r]];A[r]=A[r]*pow(int(A[r,j]),-1,p)%p
  A[r+1:]=(A[r+1:]-A[r+1:,j,None]*A[r])%p;r+=1
  if r==len(A):break
 return r

def smith_counts(C,p,ell):
 A=C.copy()%p**ell;counts=[]
 for k in range(ell):
  mod=p**(ell-k);r=0
  while r<len(A):
   z=np.argwhere(A[r:,r:]%p!=0)
   if not len(z):break
   i,j=z[0]+r;A[[i,r]]=A[[r,i]];A[:,[j,r]]=A[:,[r,j]]
   A[r]=A[r]*pow(int(A[r,r]),-1,mod)%mod
   for i in range(r+1,len(A)):
    if A[i,r]:A[i]=(A[i]-A[i,r]*A[r])%mod
   for j in range(r+1,len(A)):
    if A[r,j]:A[:,j]=(A[:,j]-A[r,j]*A[:,r])%mod
   r+=1
  counts.append(r);A=A[r:,r:];assert not np.any(A%p);A=A//p
 return counts

def residual_basis(p):
 N=p*(p+1);V=np.zeros((N,1+p*p),dtype=object);V[:,0]=1
 for y in range(p):
  for u in range(p):V[y*(p+1)+u,1+y*p+u]=1;V[y*(p+1)+p,1+y*p+u]=-1
 v0=np.zeros(N,dtype=object);v0[:p+1]=1
 return V,v0

class Ring:
    # F_p[pi]/pi^(p-1), pi=1-zeta
    def __init__(self,p):
        self.p=p;self.n=p-1; self.r=(-2%p,pow(-2,-1,p));self.a=(1,pow(2,-1,p))
        self.one=np.zeros(self.n,dtype=np.int64);self.one[0]=1
        self.D=next(i for i in range(1,p) if pow(self.r[0],i,p)==1)
    def mul(self,a,b):return np.convolve(a,b)[:self.n]%self.p
    def power(self,a,d):
        d%=self.p*(self.p-1)
        b=self.one.copy()
        while d:
            if d&1:b=self.mul(b,a)
            a=self.mul(a,a);d//=2
        return b
    @lru_cache(None)
    def den(self,r):
        return np.array([((-1)**i*math.comb(r,i+1))%self.p if i<r else 0 for i in range(self.n)],dtype=np.int64)
    @lru_cache(None)
    def ratio(self,r):
        a=self.den(r);b=np.zeros(self.n,dtype=np.int64);b[0]=pow(int(a[0]),-1,self.p)
        for i in range(1,self.n):b[i]=(-int(a[1:i+1]@b[i-1::-1])*int(b[0]))%self.p
        assert np.array_equal(self.mul(a,b),self.one);return b
    @lru_cache(None)
    def subst(self,r):
        t=np.r_[0,self.den(r)[:-1]];z=self.one.copy();C=[]
        for _ in range(self.n):C.append(z);z=self.mul(z,t)
        return np.array(C).T
    def val(self,z):
        ix=np.flatnonzero(z);return int(ix[0]) if len(ix) else self.n
    def combine(self,A,B):
        d,r,F=A;e,s,G=B
        H=self.mul(self.mul(F,self.power(self.ratio(r),e)),self.subst(r)@G%self.p)
        K=self.mul(self.mul(G,self.power(self.ratio(s),d)),self.subst(s)@F%self.p)
        return d+e,r*s%self.p,(H-K)%self.p
    def leaf(self,x):return 1,self.r[x],self.ratio(self.a[x])
    def tree(self,T):
        if isinstance(T,int):return self.leaf(T)
        return self.combine(self.tree(T[0]),self.tree(T[1]))
    def conj(self,x,d,R,F):
        a,r=self.a[x],self.r[x]
        pref=self.mul(self.mul(self.ratio(a),self.power(self.ratio(r),d)),self.den(R*a%self.p))
        return self.mul(pref,self.subst(r)@F%self.p)
    def delta(self,x,d,R,F):return (self.conj(x,d,R,F)-F)%self.p
    def run_fast(self,x,d,R,F,k):
        if not k:return d,R,F.copy()
        # delta^p=delta, so reduce positive exponent mod p-1
        g=F.copy()
        for _ in range(1+(k-1)%(self.p-1)):g=self.delta(x,d,R,g)
        # right multiplication by X^k, normalized; period D
        r=self.r[x];a=self.a[x];cycle=self.one.copy();part=self.one.copy()
        q,j=divmod(k,self.D)
        for i in range(self.D):
            u=self.ratio(R*pow(r,i,self.p)*a%self.p);cycle=self.mul(cycle,u)
            if i<j:part=self.mul(part,u)
        return d+k,R*pow(r,k,self.p)%self.p,self.mul(g,self.mul(self.power(cycle,q),part))

def coeff_group(T,X,mod):
    Z=np.zeros_like(X[0])
    def br(A,B):return (A@B-B@A)%mod
    def f(T):
        if isinstance(T,int):return 1,X[T]%mod,Z.copy()
        d,P,J=f(T[0]);e,Q,K=f(T[1]);S=br(P,Q);R=(br(J,Q)+br(P,K))%mod
        if d==1:R=(R-S@P)%mod
        if e==1:R=(R-S@Q)%mod
        return d+e,S,R
    return f(T)[1:]

def merged(U,L,E,p,ell):
    """Exact run-limited transfer: merge longest interior E-runs into their U^T moment."""
    from itertools import product
    d=U.shape[1];N=len(U);R=ell-1
    short=[tuple(t) for j in range(R) for t in product((0,1),repeat=j)]
    idx={w:i*d for i,w in enumerate(short)}
    merge=len(short)*d;pending=merge+d;D=pending+len(short)*d
    V={():U}
    def Vof(w):
        if w not in V:V[w]=E[w[0]]@Vof(w[1:])
        return V[w]
    G={w:U.T@Vof(w) for w in short};O=np.zeros((N,D),dtype=object);I=np.zeros((D,N),dtype=object);Hs=[]
    for w in short:
        i=idx[w];O[:,i:i+d]=Vof(w);I[pending+i:pending+i+d,:]=Vof(tuple(1-x for x in w[::-1])).T
    for x in (0,1):
        H=np.zeros((D,D),dtype=object)
        for w,i in idx.items():
            H[:d,i:i+d]=L[x]@G[w]
            if len(w)<R-1:
                j=idx[(x,)+w];H[j:j+d,i:i+d]=p*p*np.eye(d,dtype=object)
                j=idx[w+(x,)];H[pending+i:pending+i+d,pending+j:pending+j+d]=p*p*np.eye(d,dtype=object)
            else:
                H[merge:merge+d,i:i+d]=p*p*(U.T@Vof((x,)+w))
        H[:d,merge:merge+d]=L[x];H[:d,pending:pending+d]=L[x];Hs.append(H)
    assert not np.any(O@I)
    return tuple(Hs),O,I

def null(A,p):
 A=np.array(A,dtype=np.int64)%p;r=0;piv=[]
 for j in range(A.shape[1]):
  ii=np.flatnonzero(A[r:,j])
  if not len(ii):continue
  i=r+ii[0];A[[r,i]]=A[[i,r]];A[r]=A[r]*pow(int(A[r,j]),-1,p)%p
  z=A[:,j].copy();z[r]=0;A=(A-z[:,None]*A[r])%p;piv.append(j);r+=1
  if r==len(A):break
 free=[j for j in range(A.shape[1]) if j not in piv]
 Z=np.zeros((A.shape[1],len(free)),dtype=np.int64)
 Z[free,np.arange(len(free))]=1;Z[piv,:]=-A[:r,free]%p
 return Z

def setup(p,q):
 A,M,E,e,c,d,x0=canonical(p)
 N=len(A);m=q*(p-1);k=m-1-q
 V,_=residual_basis(p)
 H=np.array([[pow(i//(p+1),j,p) for j in range(1,p)]for i in range(N)],dtype=object)
 if q==1:
  # Explicit basis for W=ker(chi|V); discard vector (0,1), with chi=1.
  chi=(c@V)%p
  cols=[i for i in range(V.shape[1]) if i!=2]
  S=V[:,cols]-x0[:,None]*chi[cols]
  F=np.column_stack((x0,H))
 else:
  S=V;F=H
 assert S.shape[1]+F.shape[1]==N and rank(np.column_stack((S,F)),p)==N
 U=np.column_stack((np.repeat(np.eye(p,dtype=object),p+1,axis=0),c,d))
 L=np.zeros((p+2,p+2),dtype=object)
 L[:p,:p]=np.array([[p*((y+z)%p)+(y+2*z)%p+1+p for z in range(p)]for y in range(p)],dtype=object)
 L[p,:p]=-1;L[p+1,:p]=p;L[:p,p]=1
 assert np.array_equal(U@L@U.T,M[0])
 T,O,I=merged(U,(L,L.T),E,p,3)
 return dict(A=A,M=M,E=E,S=S,F=F,H=H,V=V,e=e,c=c,x0=x0,T=T,O=O,I=I,m=m,k=k,p=p,q=q,N=N)

def residual_certificate(B,C,H,p):
 # Basis-independent block elimination on [[0,B],[C,H]].
 a=rank(B,p);b=rank(C,p)
 X=null(C.T,p);Y=null(B,p)
 g=rank(X.T@H@Y%p,p)
 return a,b,g,a+b+g

def evaluate(ctx, terms, s=2, transfer=True, check_smith=True):
 p,q,m,k,N=(ctx[x]for x in ('p','q','m','k','N'))
 A,M,S,F=(ctx[x]for x in ('A','M','S','F'))
 mod=p**(k+3);P=p**k;ring=Ring(p)
 def mc(T):
  if isinstance(T,int):return (1-T,T)
  a,b=mc(T[0]);c,d=mc(T[1]);return a+c,b+d
 assert all(deg(T)==m and mc(T)==mc(terms[0][1]) for a,T in terms)
 Fp=sum(a*ring.tree(T)[2] for a,T in terms)%p
 nu=ring.val(Fp);assert nu>0
 stat=tuple(sum(a*word_stats(T,p)[j] for a,T in terms)%p for j in range(3))
 def coeff(X):
  return sum(a*(lie(T,X,mod)+(p*coeff_group(T,X,mod)[1] if s==1 else 0)) for a,T in terms)%mod
 if transfer:
  TT,O,I=(ctx[x]for x in ('T','O','I'))
  J=coeff(TT)
  def proj(X,Y,h):
   z=((X.T@O%mod)@J%mod)@(I@Y%mod)%mod
   assert not np.any(z%p**(k+h))
   return np.array(z//p**(k+h)%p,dtype=np.int64)
 else:
  DD=coeff((A,A.T))
  def proj(X,Y,h):
   z=X.T@DD@Y%mod
   assert not np.any(z%p**(k+h))
   return np.array(z//p**(k+h)%p,dtype=np.int64)
 C1=proj(F,F,1);r=rank(C1,p)
 R=F@null(C1,p);L=F@null(C1.T,p);d=F.shape[1]-r
 assert R.shape[1]==L.shape[1]==d
 if nu<p-1:assert r==p-nu
 B=proj(S,R,2);C=proj(L,S,2);H=proj(L,R,2)
 a,b,g,w=residual_certificate(B,C,H,p)
 assert w<=2*d
 if check_smith:
  DD=coeff((A,A.T));assert not np.any(DD%p**(k+1));D=DD//P
  assert not np.any(D@S%p**2) and not np.any(S.T@D%p**2)
  assert not np.any(S.T@D@S%p**3)
  assert np.array_equal(F.T@D@F//p%p,C1)
  assert np.array_equal(S.T@D@R//p**2%p,B)
  assert np.array_equal(L.T@D@S//p**2%p,C)
  assert np.array_equal(L.T@D@R//p**2%p,H)
  assert smith_counts(D,p,3)==[0,r,w]
  if nu<p-1:
   V=ctx['V'];hh=ctx['H'][:,:nu-1]
   assert not np.any(D@hh%p**2) and not np.any(hh.T@D%p**2)
   assert not np.any(D@ctx['e']%p**2) and not np.any(ctx['e']@D%p**2)
   if q>=2:
    assert not np.any(D@V%p**2) and not np.any(V.T@D%p**2)
   else:
    # verify graph direction using actual constant boundary values
    h=ctx['H'][:,nu-1];x=ctx['x0'];e=ctx['e']
    ar=D@h//p%p;al=h@D//p%p;b0=D@x//p%p;b1=x@D//p%p
    assert ar[0] and al[0] and np.all(ar==ar[0]) and np.all(al==al[0])
    assert np.all(b0==(-4*stat[0])%p) and np.all(b1==(-4*stat[0])%p)
    rr=x- int(b0[0])*pow(int(ar[0]),-1,p)*h
    ll=x- int(b1[0])*pow(int(al[0]),-1,p)*h
    assert not np.any(D@rr%p**2) and not np.any(ll@D%p**2)
  # For s=1 independent dense degree-(m+1) coefficient on pure M,
  # and independence on residual kernel when r>0.
  if s==1:
   base=sum(a*lie(T,(A,A.T),mod) for a,T in terms)%mod
   J=sum(a*coeff_group(T,M,mod)[1] for a,T in terms)%mod
   assert np.array_equal((base+p*J)%mod,DD)
   if r>0:
    LR=np.column_stack((S,L));RR=np.column_stack((S,R))
    assert not np.any(LR.T@J@RR%p**(k+2))
 return dict(p=p,q=q,s=s,nu=nu,endpoint=list(stat),r=r,d=d,a=a,b=b,g=g,w=w,terms=terms)

def group(T,X,p,s,h):
 mod=p**h;I=np.eye(len(X[0]),dtype=object)
 def mm(A,B):return A@B%mod
 def inv(A):
  P=(I-A)%mod;R=I.copy()
  while np.any(P):R=mm(R,I+P);P=mm(P,P)
  return R
 @lru_cache(None)
 def f(T):
  if isinstance(T,int):
   M=(I+p**s*X[T])%mod;return M,inv(M)
  A,Ai=f(T[0]);B,Bi=f(T[1])
  return mm(mm(mm(A,B),Ai),Bi),mm(mm(mm(B,A),Bi),Ai)
 return f(T)[0]


def apply_wrap(p,X,v):
 # Tail-sum (A) or interval-difference (B) evaluation: O(p^2) work.
 b=p+1;V=np.asarray(v,dtype=object).reshape(p,b);out=np.zeros_like(V)
 r=[(-u)%p for u in range(p)]+[p]
 if X==0:
  suffix=np.cumsum(V[:,::-1],axis=1)[:,::-1]
  for y in range(p):
   for Q in (p-2,p-1):
    x=(Q-y)%p;R=(y+2*x)%p;T=p*p-p*Q-R
    for u in range(b):
     z=max(0,T-r[u])
     if z<b:out[y,u]-=suffix[x,z]
 else:
  for y in range(p):
   for Q in (p-2,p-1):
    x=(Q-y)%p;R=(y+2*x)%p;T=p*p-p*Q-R
    for u in range(b):
     z=max(0,T-r[u])
     if z<b:out[x,z]-=V[y,u]
  out=np.cumsum(out,axis=1)
 return out.reshape(-1)


def row_generators(A,p,ell=3):
 """Select original rows generating the entire module over Z/p^ell."""
 mod=p**ell;B=np.asarray(A,dtype=object).copy()%mod;ids=np.arange(len(B));chosen=[]
 for j in range(min(B.shape)):
  sub=B[j:,j:]
  v=0
  while v<ell and not np.any(sub%p**(v+1)):v+=1
  if v==ell:break
  i,l=np.argwhere(sub%p**(v+1)!=0)[0]+j
  B[[j,i]]=B[[i,j]];ids[[j,i]]=ids[[i,j]];B[:,[j,l]]=B[:,[l,j]]
  pivot=int(B[j,j]);u=pow(pivot//p**v,-1,mod//p**v)
  qs=(B[j+1:,j]//p**v*u)%(mod//p**v)
  B[j+1:]=(B[j+1:]-qs[:,None]*B[j])%mod
  assert not np.any(B[j+1:,j]);chosen.append(int(ids[j]))
 return chosen

def sparse_context(p,q):
 b=p+1;N=p*b;d=p+2;m=q*(p-1);k=m-1-q;mod=p**(k+3)
 U=np.zeros((N,d),dtype=object)
 for i in range(N):
  y,u=divmod(i,b);U[i,y]=1;U[i,p]=u;U[i,p+1]=int(u==p)-int(u==0)
 L0=np.zeros((d,d),dtype=object)
 L0[:p,:p]=np.array([[p*((y+x)%p)+(y+2*x)%p+1+p for x in range(p)]for y in range(p)],dtype=object)
 L0[p,:p]=-1;L0[p+1,:p]=p;L0[:p,p]=1
 LL=(L0,L0.T)
 def wrap(x,V):return np.column_stack([apply_wrap(p,x,v) for v in V.T])
 EU=[wrap(x,U)for x in (0,1)]
 G=U.T@U;GE=[U.T@x for x in EU];GEE=[[U.T@wrap(x,EU[y]) for y in (0,1)]for x in (0,1)]
 AA=[];J=[]
 for x in (0,1):
  T=np.zeros((4*d,4*d),dtype=object);L=LL[x]
  T[:d,:d]=L@G;T[:d,d:2*d]=L@GE[0];T[:d,2*d:3*d]=L@GE[1];T[:d,3*d:]=L
  T[(x+1)*d:(x+2)*d,:d]=p*p*np.eye(d,dtype=object)
  for y in (0,1):T[3*d:,(y+1)*d:(y+2)*d]=p*p*GEE[x][y]
  Z=np.zeros((4*d,d),dtype=object);Z[:d]=L
  AA.append(T%mod);J.append(Z%mod)
 Omega=np.column_stack((U,EU[0],EU[1]))
 # Actual row features of V, or W, without constructing their N-by-O(N) basis.
 xf=Omega[1]-Omega[0];ss=[Omega.sum(axis=0)]
 for y in range(p):
  for u in range(p):
   if q==1 and (y,u)==(0,1):continue
   row=Omega[y*b+u]-Omega[y*b+p]
   if q==1:row=row-u*xf
   ss.append(row)
 Sfeat=np.array(ss,dtype=object)%p**3
 f=[np.array([pow(y,j,p) for y in range(p) for u in range(b)],dtype=object)@Omega for j in range(1,p)]
 if q==1:f=[xf]+f
 Ffeat=np.array(f,dtype=object)%p**3
 idx=row_generators(Sfeat,p)
 return dict(p=p,q=q,N=N,d=d,m=m,k=k,mod=mod,U=U,Omega=Omega,Sfeat=Sfeat,Sred=Sfeat[idx],Ffeat=Ffeat,LL=LL,G=G,AA=AA,J=J,idx=idx)

def core_and_endpoints(ctx,terms,s=2):
 p,d,k,mod=(ctx[x]for x in ('p','d','k','mod'));LL,G,AA,J=(ctx[x] for x in ('LL','G','AA','J'))
 zero=np.zeros((d,d),dtype=object)
 def mul(a,b):return a@G@b%mod
 def br(a,b):return (mul(a,b)-mul(b,a))%mod
 @lru_cache(None)
 def tree(T):
  # length, active word operator, active word with mandatory rightmost M,
  # pure core, group next coefficient, two stripped left/right pure cores
  if isinstance(T,int):return 1,AA[T],J[T],LL[T],zero,(zero,zero),(zero,zero)
  A,B=T
  a,X,Z,P,K,PL,PR=tree(A);b,Y,W,Q,L,QL,QR=tree(B)
  V=br(P,Q);H=(br(K,Q)+br(P,L)-(mul(V,P) if a==1 else 0)-(mul(V,Q) if b==1 else 0))%mod
  def left(T,deg,LL,Q,i):return (Q if T==i else zero) if deg==1 else mul(LL[i],Q)
  def right(T,deg,RR,P,i):return (P if T==i else zero) if deg==1 else mul(P,RR[i])
  LS=tuple((left(A,a,PL,Q,i)-left(B,b,QL,P,i))%mod for i in (0,1))
  RS=tuple((right(B,b,QR,P,i)-right(A,a,PR,Q,i))%mod for i in (0,1))
  return a+b,(X@Y-Y@X)%mod,(X@W-Y@Z)%mod,V,H,LS,RS
 core=zero.copy();left=[zero.copy(),zero.copy()];right=[zero.copy(),zero.copy()]
 for v,T in terms:
  m,_,Z,_,H,L,R=tree(T);assert m==ctx['m']
  core=(core+v*(Z[:d]+(p*H if s==1 else 0)))%mod
  for i in (0,1):
   left[i]=(left[i]+v*L[i])%mod;right[i]=(right[i]+v*R[i])%mod
 assert not np.any(core%p**k)
 K=np.zeros((3*d,3*d),dtype=object);K[:d,:d]=core//p**k
 for i in (0,1):
  assert not np.any(left[i]%p**k) and not np.any(right[i]%p**k)
  K[(i+1)*d:(i+2)*d,:d]=p*p*(left[i]//p**k)
  j=2-i;K[:d,j*d:(j+1)*d]=p*p*(right[i]//p**k)
 return K%p**3

def certify(ctx,terms,s=2,check=True):
 p,q,k,N=(ctx[x]for x in ('p','q','k','N'));S,F=ctx['Sred'],ctx['Ffeat'];K=core_and_endpoints(ctx,terms,s)
 ring=Ring(p);Fpol=sum(a*ring.tree(T)[2]for a,T in terms)%p;nu=ring.val(Fpol);assert nu>0
 Rchar=ring.tree(terms[0][1])[1];assert all(ring.tree(T)[1]==Rchar for a,T in terms)
 def proj(X,Y,h):
  D=(X@K@Y.T)%p**3;assert not np.any(D%p**h);return np.array(D//p**h%p,dtype=np.int64)
 C1=proj(F,F,1);r=rank(C1,p);R=null(C1,p).T@F;L=null(C1.T,p).T@F
 B=proj(S,R,2);C=proj(L,S,2);H=proj(L,R,2)
 a,b,g,w=residual_certificate(B,C,H,p)
 # H_11 uses prescribed integral h1, not arbitrary residual basis.
 h=F[(1 if q==1 else 0):][:1,:]
 h11=int(proj(h,h,2)[0,0]);pred=(-1)**q*int(Fpol[2])*pow(Rchar,-1,p)%p
 assert h11==pred
 if nu==2:
  if q>=2:
   assert R.shape[0]==L.shape[0]==1 and w==(2 if a==b==1 else 1)
 if check:
  A,M,E,*_=canonical(p);mod=p**(k+3)
  D=sum(v*(lie(T,(A,A.T),mod)+(p*coeff_group(T,(A,A.T),mod)[1] if s==1 else 0))for v,T in terms)%mod
  assert not np.any(D%p**k);D=D//p**k
  actual=ctx['Omega']@K@ctx['Omega'].T%p**3
  assert np.array_equal(actual,D)
  assert smith_counts(D,p,3)==[0,r,w]
  # Independent full row feature calculation verifies small generating subset.
  Sf=ctx['Sfeat'];B0=proj(Sf,R,2);C0=proj(L,Sf,2)
  assert residual_certificate(B0,C0,H,p)==(a,b,g,w)
 return dict(p=p,q=q,s=s,nu=nu,r=r,a=a,b=b,g=g,w=w,h11=h11,F=Fpol.tolist(),character=Rchar,endpoint=[sum(v*word_stats(T,p)[j]for v,T in terms)%p for j in range(3)],N=N,old_transfer=7*(p+2),new_transfer=4*(p+2),S_original=len(ctx['Sfeat']),S_reduced=len(S),terms=terms)


class CycloLift:
 """O/p^3 O using pi=1-zeta, exact ramified arithmetic."""
 def __init__(self,p):
  self.p=p;self.n=p-1;self.mod=p**3
  self.rel=np.array([(-1)**j*math.comb(p,j+1) for j in range(p-1)],dtype=object)
  self.one=np.zeros(self.n,dtype=object);self.one[0]=1
  # pi^n=-p*U, U constant term 1. Invert U by finite nilpotent series.
  U=self.rel//p;v=(self.one-U)%self.mod;term=self.one.copy();inv=term.copy()
  for _ in range(1,3*self.n):
   term=self.mul(term,v);inv=(inv+term)%self.mod
  assert np.array_equal(self.mul(inv,U),self.one)
  self.p_over_pi_n=-inv%self.mod
  self.zeta=[self.reduce(np.array([(-1)**j*math.comb(r,j)for j in range(r+1)],dtype=object)) for r in range(p)]
  self.trace_vec=np.array([self.n]+[p]*(self.n-1),dtype=object)
 def reduce(self,v):
  a=np.zeros(max(self.n,len(v)),dtype=object);a[:len(v)]=v;a%=self.mod
  for j in range(len(a)-1,self.n-1,-1):
   if a[j]:a[j-self.n:j]=(a[j-self.n:j]-a[j]*self.rel)%self.mod
  return a[:self.n]%self.mod
 def mul(self,a,b):return self.reduce(np.convolve(a,b))
 def power(self,a,k):
  z=self.one.copy()
  while k:
   if k&1:z=self.mul(z,a)
   a=self.mul(a,a);k//=2
  return z
 def z(self,j,r=1):
  # use same integral lifts y^j mod p as the matrix reference
  return sum(pow(y,j,self.p)*self.zeta[(r*y)%self.p] for y in range(self.p))%self.mod
 def trace(self,a):return int(self.trace_vec@a%self.mod)
 def forced(self,F,R,q):
  p,n=self.p,self.n;m=q*n
  beta=self.mul(self.power(self.p_over_pi_n,q),np.array(F,dtype=object))*pow(p+1,m,self.mod)%self.mod
  A=np.zeros((n-2,n-2),dtype=object);mask=np.zeros_like(A,dtype=bool)
  for i in range(1,n-1):
   L=self.z(i,p-1)
   for j in range(1,n-i):
    A[i-1,j-1]=(p+1)*self.trace(self.mul(self.mul(L,beta),self.z(j,R)))%self.mod
    mask[i-1,j-1]=True
  return A,mask

def pure_core(ctx,terms):
 G,LL,mod=ctx['G'],ctx['LL'],ctx['mod'];p,k=ctx['p'],ctx['k']
 @lru_cache(None)
 def tree(T):
  if isinstance(T,int):return LL[T]%mod
  A,B=(tree(x)for x in T);return (A@G@B-B@G@A)%mod
 core=sum(a*tree(T)for a,T in terms)%mod
 assert not np.any(core%p**k)
 return core//p**k

def inverse_field(A,p):
 A=np.array(A,dtype=np.int64)%p;I=np.eye(len(A),dtype=np.int64)
 for j in range(len(A)):
  k=j+np.flatnonzero(A[j:,j])[0]
  A[[j,k]]=A[[k,j]];I[[j,k]]=I[[k,j]]
  u=pow(int(A[j,j]),-1,p);A[j]=A[j]*u%p;I[j]=I[j]*u%p
  v=A[:,j].copy();v[j]=0;A=(A-v[:,None]*A[j])%p;I=(I-v[:,None]*I[j])%p
 assert np.array_equal(A,np.eye(len(A),dtype=np.int64))
 return I


def boundary_invariants(p,terms,lift=True):
 """Return position moments, dominant F at extra precision, and one-secondary pure scalars."""
 n=p-1;rx=(-2%p,pow(-2,-1,p));ax=(1,pow(2,-1,p));alt=tuple(-pow(r,-1,p)%p for r in rx)
 C=CycloLift(p) if lift else None
 @lru_cache(None)
 def U(r):
  return sum(C.zeta[(r*j)%p] for j in range(pow(r,-1,p)))%C.mod
 @lru_cache(None)
 def U_power(r,d):
  return C.power(U(r),d)
 @lru_cache(None)
 def subst(r):
  t=(C.one-C.zeta[r])%C.mod
  v=C.one.copy();ls=[]
  for _ in range(n):
   ls.append(v);v=C.mul(v,t)
  return np.array(ls,dtype=object).T
 @lru_cache(None)
 def tree(T):
  if isinstance(T,int):
   f=pow(ax[T],-1,p);M=np.zeros((2,n),dtype=np.int64);M[T,0]=f
   g=np.zeros(2,dtype=np.int64);g[T]=1
   return 1,rx[T],f,M,U(ax[T]) if lift else None,g
  d,r,f,M,F,c=tree(T[0]);e,s,g,J,G,h=tree(T[1]);a=pow(r,-e,p);b=pow(s,-d,p)
  V=(a*(g*M+f*np.roll(J,d%n,axis=1))-b*(f*J+g*np.roll(M,e%n,axis=1)))%p
  cp=np.array([int(c[x])*g*pow(r*alt[x]%p,-e,p)+f*int(h[x])*a-int(h[x])*f*pow(s*alt[x]%p,-d,p)-g*int(c[x])*b for x in (0,1)],dtype=np.int64)%p
  FF=None
  if lift:
   FF=(C.mul(C.mul(F,U_power(r,e)),subst(r)@G%C.mod)-C.mul(C.mul(G,U_power(s,d)),subst(s)@F%C.mod))%C.mod
  return d+e,r*s%p,f*g*(a-b)%p,V,FF,cp
 rows=[tree(T)for v,T in terms];m,R=rows[0][:2]
 # also enforce same multidegree, not just character
 def mult(T):
  if isinstance(T,int):return (1-T,T)
  a,b=mult(T[0]);c,d=mult(T[1]);return a+c,b+d
 assert all(mult(T)==mult(terms[0][1])for _,T in terms)
 f=sum(v*row[2]for (v,_),row in zip(terms,rows))%p
 M=sum(v*row[3]for (v,_),row in zip(terms,rows))%p
 F=sum(v*row[4]for (v,_),row in zip(terms,rows))%C.mod if lift else None
 cp=sum(v*row[5]for (v,_),row in zip(terms,rows))%p
 assert m%n==0 and np.all(M.sum(axis=0)%p==(m//n*f)%p)
 assert np.array_equal(M.sum(axis=1)%p,np.array(mult(terms[0][1]))*f%p)
 return m,R,int(f),M,F,cp,C

def boundary_wrap(p,m,R,M):
 n=p-1;rx=(-2%p,pow(-2,-1,p));ax=(1,pow(2,-1,p));inv2=pow(2,-1,p)
 # cyclic convolution, t=j-1; return pairs ordered i=1,...,n-1.
 K=np.array([[ax[x]*pow(-rx[x],d,p)*(d+1)*(d+2*x)*inv2%p for d in range(n)]for x in (0,1)],dtype=np.int64)
 out=[]
 for i in range(1,n):
  j=n-i;t=j-1
  z=sum(int(M[x,r])*int(K[x,(t-r)%n])for x in (0,1)for r in range(n))
  out.append((-1)**(m//n+1)*pow(R,i,p)*z%p)
 return np.array(out,dtype=np.int64),K

def recover_dark(p,q,R,wrap,M):
 """Reconstruct mean-zero moments from boundary outputs and missing Fourier data."""
 n=p-1;k=np.array([pow(2,d,p)*d*(d+1)*pow(2,-1,p)-pow(2,-d,p)*(d+1)*(d+2)*pow(4,-1,p)for d in range(n)],dtype=object)%p
 y=np.zeros(n,dtype=object)
 for i in range(1,n):
  t=n-i-1
  y[t]=int(wrap[i-1])*(-1)**(q+1)*pow(R,-i,p)%p
 y[n-1]=-sum(y)%p
 def hat(v,w):return sum(int(v[d])*pow(w,d,p)for d in range(n))%p
 data={};missing={}
 for w in range(1,p):
  f=hat(k,w)
  if f:data[w]=hat(y,w)*pow(f,-1,p)%p
  elif w==1:data[w]=0;assert hat(M,w)==0
  else:missing[w]=hat(M,w);data[w]=missing[w]
 recovered=np.array([sum(data[w]*pow(w,-r,p)for w in data)*pow(n,-1,p)%p for r in range(n)],dtype=np.int64)
 assert np.array_equal(M%p,recovered)
 return missing

def boundary_pure(p,m,R,F,cp,C):
 n=p-1;q=m//n;rx=(-2%p,pow(-2,-1,p));alt=tuple(-pow(r,-1,p)%p for r in rx)
 unit=C.power(C.p_over_pi_n,q)*pow(p+1,m,C.mod)%C.mod
 beta=C.mul(unit,F)
 out=[]
 for i in range(1,n):
  j=n-i
  # Dominant coefficient at extra precision plus one alternate path.
  v=(p+1)*C.trace(C.mul(C.mul(C.z(i,p-1),beta),C.z(j,R)))
  sec=sum((-1)**(q+i)*math.factorial(i)*math.factorial(j)*pow(R*alt[x]%p,-j,p)*int(cp[x]) for x in (0,1))%p
  out.append(int((v+p*p*sec)%p**3))
 return np.array(out,dtype=object)

def polyword(w):
 T=(0,1)
 for c in w[::-1]:T=('AB'.index(c),T)
 return T

def adjacent(p,terms):
 n=p-1;rx=(-2%p,pow(-2,-1,p));ax=(1,pow(2,-1,p))
 @lru_cache(None)
 def tree(T):
  if isinstance(T,int):
   f=pow(ax[T],-1,p);e=np.zeros(2,dtype=np.int64);e[T]=f
   return 1,rx[T],f,e,e.copy(),np.zeros((2,n),dtype=np.int64)
  def prod(A,B):
   d,r,f,F,L,M=A;e,s,g,G,J,N=B;u=pow(r,-e,p)
   v=(g*pow(s,-2,p)*M+f*np.roll(N,d%n,axis=1))%p
   for X in (0,1):
    v[X,(d-1)%n]=(v[X,(d-1)%n]+int(L[X])*int(G[X])*pow(s*pow(rx[X],-1,p)%p,-2,p))%p
   return d+e,r*s%p,u*f*g%p,u*g*F%p,u*f*J%p,u*v%p
  a,b=tree(T[0]),tree(T[1]);x,y=prod(a,b),prod(b,a)
  return x[:2]+tuple((v-w)%p for v,w in zip(x[2:],y[2:]))
 rr=[tree(T)for c,T in terms];return rr[0][0],rr[0][1],sum(c*r[-1]for (c,T),r in zip(terms,rr))%p

def predict(p,terms):
 m,R,T=adjacent(p,terms);n=p-1;qq=m//n
 return [(-1)**qq*3*pow(4,-1,p)*i*(i-1)*pow(R,i,p)*(int(T[0,(n-i)%n])+16*int(T[1,(n-i)%n]))%p for i in range(3,n)]
def marker_ctx(ctx,sgn):
 # 4-block internal transfer: z_X=p^2 z0 and z_star=p^2 G_XY z_Y
 c=dict(ctx);d=ctx['d'];AA=[x.copy()for x in ctx['AA']]
 for X in (0,1):
  AA[X][(X+1)*d:(X+2)*d,:d]*=sgn
  AA[X][3*d:,(1)*d:3*d]*=sgn
 c['AA']=AA
 return c
def core_coeff(ctx,terms):
 p=ctx['p'];d=ctx['d'];mod=p**3
 plus=core_and_endpoints(ctx,terms,2)
 minus=core_and_endpoints(marker_ctx(ctx,-1),terms,2);minus[:d,d:]*=-1;minus[d:,:d]*=-1
 # pure concentrated core
 K=np.zeros_like(plus);K[:d,:d]=pure_core(ctx,terms)
 return (plus+minus-2*K)*pow(2,-1,mod)%mod
def check(p,qq,terms,ctx):
 n=p-1;F=ctx['Ffeat'][(1 if qq==1 else 0):][:n-1];K=core_coeff(ctx,terms)
 a=F@K@F.T%p**3
 for i in range(1,n):
  for j in range(1,n):
   if i+j<=n+1:assert a[i-1,j-1]==0,(p,qq,i,j,a[i-1,j-1])
 vals=[int(a[i-1,n+2-i-1]) for i in range(3,n)]
 assert all(v%p**2==0 for v in vals);vals=[v//p**2 for v in vals]
 pred=predict(p,terms)
 print(p,qq,vals,pred,vals==pred,flush=True);assert vals==pred
 return vals

def test(p,qq,terms,ctx,dense=False):
    n=p-1; k=ctx['k'];mod=p**(k+3)
    F=ctx['Ffeat'][(1 if qq==1 else 0):][:n-1]
    K=core_coeff(ctx,terms); a=F@K@F.T%p**3
    low=0
    for i in range(1,n):
        for j in range(1,n):
            if i+j<=n+1:
                assert a[i-1,j-1]==0
                low+=1
    vals=[int(a[i-1,n+1-i]) for i in range(3,n)]
    assert vals==[p*p*v for v in predict(p,terms)], (p,qq,vals,predict(p,terms))
    if dense:
        A,M,E,*_=canonical(p)
        z=[]
        for sign in (1,-1,0):
            X=tuple(M[x]+sign*p*p*E[x] for x in (0,1))
            z.append(sum(c*lie(T,X,mod) for c,T in terms)%mod)
        D=(z[0]+z[1]-2*z[2])*pow(2,-1,mod)%mod
        assert not np.any(D%p**k)
        O=ctx['Omega']
        assert np.array_equal(O@K@O.T%p**3,D//p**k)
    ring=Ring(p);f=sum(c*ring.tree(T)[2]for c,T in terms)%p
    return dict(p=p,q=qq,nu=ring.val(f),lower_zero_entries=low,onset=[v//p**2 for v in vals],dense=dense,terms=terms)

def local_tests(p):
    # Compare explicit E from A-M to row/column count formulas.
    A,M,E,e,*_=canonical(p)
    fa=-E[0]@e%p;ga=-E[1]@e%p
    ff=[];gg=[]
    for y in range(p):
        k=(-2-y)%p
        for u in range(p+1):
            r=(-u)%p if u<p else p
            if k>=2:f=k+1+r-int(r>=p-k+1)
            elif k==0:f=2*r+int(r==0)
            else:f=2*r+2-int(r==p)
            g=y-r if y!=1 else 1-2*r
            ff.append(f%p);gg.append(g%p)
    assert np.array_equal(fa,ff) and np.array_equal(ga,gg)
    c=[[int(e@E[i]@E[j]@e%p)for j in (0,1)]for i in (0,1)]
    assert c==[[(-6)%p,0],[0,(-6)%p]]
    return dict(p=p,local_pairings=c)

def sharp_test(p):
    n=p-1;T=comb([0]*(n-2));m,R,C=adjacent(p,[(1,T)])
    r=-2%p
    # A^(n-1)B: the B scalar is 2 and the exponents
    # of A are -(n-1),...,-1.
    f=2*pow(r,-(n-1)*n//2,p)%p
    expect=[f*pow(r,-2*(i-2),p)*2*pow(3,-1,p)*(2-pow(4,i,p))%p for i in range(3,n)]
    assert expect==[int(C[0,n-i])for i in range(3,n)]
    assert not any(C[1,:])
    vals=predict(p,[(1,T)])
    assert any(vals)
    return dict(p=p,nonzero=sum(bool(v)for v in vals),onset=vals)

def old_certificate(p,terms):
    m,R,f,M,F,cp,C=boundary_invariants(p,terms)
    stats=sum(c*np.array(word_stats(T,p),dtype=np.int64)for c,T in terms)%p
    return (m,R,int(f),M%p,F%p,int(F[0])%(p*p),cp%p,stats)

def equal_old(A,B):
    return all(np.array_equal(a,b)for a,b in zip(A,B))

def project_U(p,v):
    """Project U^T v exactly, in O(p^2) operations and memory."""
    a=np.asarray(v,dtype=object).reshape(p,p+1)
    return np.r_[a.sum(axis=1), int(sum(a[:,u].sum()*u for u in range(p+1))), int(a[:,-1].sum()-a[:,0].sum())]

def stream_context(p,q):
    """Only O(p^2) live storage for local moment preprocessing; no N-by-d feature matrices."""
    b=p+1;N=p*b;d=p+2;m=q*(p-1);kk=m-1-q;mod=p**(kk+3)
    L0=np.zeros((d,d),dtype=object)
    L0[:p,:p]=[[p*((y+x)%p)+(y+2*x)%p+1+p for x in range(p)]for y in range(p)]
    L0[p,:p]=-1;L0[p+1,:p]=p;L0[:p,p]=1
    LL=(L0,L0.T);G=np.zeros((d,d),dtype=object)
    GE=[np.zeros_like(G)for _ in range(2)]
    GEE=[[np.zeros_like(G)for _ in range(2)]for _ in range(2)]
    for i in range(d):
        if i<p:
            v=np.zeros(N,dtype=object);v[i*b:(i+1)*b]=1
        elif i==p:v=np.tile(np.arange(b,dtype=object),p)
        else:v=np.tile(np.array([-1]+[0]*(p-1)+[1],dtype=object),p)
        G[:,i]=project_U(p,v)
        for y in (0,1):
            w=apply_wrap(p,y,v);GE[y][:,i]=project_U(p,w)
            for x in (0,1):GEE[x][y][:,i]=project_U(p,apply_wrap(p,x,w))
    AA=[];J=[]
    for x in (0,1):
        T=np.zeros((4*d,4*d),dtype=object);L=LL[x]
        T[:d,:d]=L@G;T[:d,d:2*d]=L@GE[0];T[:d,2*d:3*d]=L@GE[1];T[:d,3*d:]=L
        T[(x+1)*d:(x+2)*d,:d]=p*p*np.eye(d,dtype=object)
        for y in (0,1):T[3*d:,(y+1)*d:(y+2)*d]=p*p*GEE[x][y]
        Z=np.zeros((4*d,d),dtype=object);Z[:d]=L
        AA.append(T%mod);J.append(Z%mod)
    return dict(p=p,q=q,N=N,d=d,m=m,k=kk,mod=mod,LL=LL,G=G,GE=GE,GEE=GEE,AA=AA,J=J)

def arrow_certificate(K,p,d):
    """Exact U/R-equivalence on the d-by-d core; endpoint blocks only need mod p."""
    mod=p**3;C=np.array(K[:d,:d],dtype=object)%mod
    assert not np.any(K[d:,d:]%mod)
    assert not np.any(K[:d,d:]%p**2) and not np.any(K[d:,:d]%p**2)
    R=np.array(K[:d,d:]//p**2%p,dtype=np.int64)
    L=np.array(K[d:,:d]//p**2%p,dtype=np.int64)
    t=0;counts=[]
    for v in (0,1):
        cnt=0
        while t<d:
            Z=np.argwhere(C[t:,t:]%p**(v+1)!=0)
            if len(Z)==0:break
            i,j=Z[0]+t
            C[[t,i]]=C[[i,t]];R[[t,i]]=R[[i,t]]
            C[:,[t,j]]=C[:,[j,t]];L[:,[t,j]]=L[:,[j,t]]
            x=int(C[t,t]);assert x%p**v==0 and x%p**(v+1)!=0
            inv=pow(x//p**v,-1,p**(3-v))
            C[t]=C[t]*inv%mod;R[t]=R[t]*(inv%p)%p
            for i in range(t+1,d):
                assert C[i,t]%p**v==0
                c=int(C[i,t]//p**v);C[i]=(C[i]-c*C[t])%mod;R[i]=(R[i]-(c%p)*R[t])%p
            for j in range(t+1,d):
                assert C[t,j]%p**v==0
                c=int(C[t,j]//p**v);C[:,j]=(C[:,j]-c*C[:,t])%mod;L[:,j]=(L[:,j]-(c%p)*L[:,t])%p
            t+=1;cnt+=1
        counts.append(cnt)
    H=np.array(C[t:,t:]//p**2%p,dtype=np.int64)
    assert not np.any(C[t:,t:]%p**2)
    A=L[:,t:];B=R[t:,:]
    a=rank(A,p);b=rank(B,p)
    X=null(B.T,p);Y=null(A,p)
    g=rank(X.T@H@Y%p,p)
    counts.append(a+b+g)
    return dict(smith=counts,core_residual=d-t,a=a,b=b,g=g,hidden=(X.T@H@Y%p).tolist())

SMALL={5:([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,17,18,19,22,24,25],1),
       7:([0,1,2,3,4,5,6,7,8,9,10,11,12,16,17,18,23,24,30,31,32,33,37,40,41,44,48],6),
       11:([0,1,2,3,4,8,9,10,11,12,13,14,15,24,25,26,35,36,37,46,48,49,57,60,61,68,72,73,79,84,90,95,96,97,101,108,109,112,120],8)}
M12=np.array([[0,0,0,4,-2,0,0,0,0,-1,1,1],[0,0,0,-1,0,0,0,0,1,0,-1,0],[0,0,0,4,0,0,0,0,-3,0,3,0],[0,0,0,4,-1,0,0,0,-2,0,2,0],[0,0,0,1,0,0,0,0,-1,0,1,-1],[0,0,0,-3,0,0,0,0,-1,0,0,1],[0,0,0,0,0,0,0,-9,0,0,9,0],[0,0,1,0,0,0,0,-5,0,0,5,-1],[0,1,1,0,0,0,0,-1,0,0,1,1],[0,5,5,0,0,0,-8,3,0,0,5,0],[2,1,0,0,0,0,-1,0,0,0,1,1],[-3,-3,0,0,0,1,2,0,0,0,-3,0]],dtype=np.int64)
def det_mod(A,p):
    A=np.array(A,dtype=np.int64)%p;det=1
    for j in range(len(A)):
        z=np.flatnonzero(A[j:,j])
        if not len(z):return 0
        i=j+z[0]
        if i!=j:det=-det;A[[i,j]]=A[[j,i]]
        v=int(A[j,j]);det=det*v%p
        A[j+1:]=(A[j+1:]-A[j+1:,j,None]*pow(v,-1,p)*A[j])%p
    return int(det%p)

def proof_boundary_matrix(p):
    special=[0,1,2,p-2,p-1];d=12
    def co(x,h):
        z=np.zeros(d,dtype=np.int64)
        if x in special:z[(5 if h else 0)+special.index(x)]=1
        elif h:z[10]=1
        return z
    def coeff(y,u):
        z=np.zeros(d,dtype=np.int64);r=(-u)%p if u<p else p
        for X in (0,1):
            k=(-2-y)%p if X==0 else (y-1)%p;r0=r if X==0 else u
            k2=(k-(2 if X==0 else 1))%p
            z+=min(p+1,k+r0+1)*co((-1-y)%p,X==1)+max(0,k2+r0-p+1)*co((-2-y)%p,X==1)
        z[10]-=u;z[11]-=int(u==p)-int(u==0)
        return z
    pairs=[(0,0),(0,2),(0,p-2),(0,p-1),(0,p),(1,0),(p-4,p-4),(p-4,p),(p-3,0),(p-3,p-4),(p-2,0),(p-2,4)]
    A=np.array([coeff(y,u)-coeff(y,1)for y,u in pairs])
    assert np.array_equal(A%p,M12%p)
    assert det_mod(A,p)==144%p!=0
    return int(144%p)

def check_case(p,q,terms,s,ctx,old,dense=False):
    K=core_and_endpoints(ctx,terms,s)
    assert np.array_equal(K,core_and_endpoints(old,terms,s))
    a=arrow_certificate(K,p,ctx['d'])
    assert a['smith']==smith_counts(K,p,3)
    if dense:
        mod=ctx['mod'];kk=ctx['k'];A,*_=canonical(p)
        D=sum(c*(lie(T,(A,A.T),mod)+(p*coeff_group(T,(A,A.T),mod)[1]if s==1 else 0))for c,T in terms)%mod
        assert not np.any(D%p**kk);D=D//p**kk
        assert np.array_equal(D,old['Omega']@K@old['Omega'].T%p**3)
        assert a['smith']==smith_counts(D,p,3)
    ring=Ring(p);f=sum(c*ring.tree(T)[2]for c,T in terms)%p
    return dict(p=p,q=q,s=s,nu=ring.val(f),dense=dense,terms=terms,**a)

def group_checks():
 out=[]
 for p,q,w in [(5,1,'AA'),(5,2,'ABBABA'),(7,1,'ABBA')]:
  ctx=stream_context(p,q);old=sparse_context(p,q);T=polyword(w);A,*_=canonical(p)
  for step in (1,2):
   t=ctx['m']*step+ctx['k'];h=t+3;mod=p**h
   G=group(T,(A,A.T),p,step,h)
   D=(G-np.eye(len(A),dtype=object))%mod
   assert not np.any(D%p**t);D=D//p**t
   K=core_and_endpoints(ctx,[(1,T)],step)
   assert np.array_equal(D,old['Omega']@K@old['Omega'].T%p**3)
   assert smith_counts(D,p,3)==arrow_certificate(K,p,ctx['d'])['smith']
   out.append(dict(p=p,q=q,s=step,word=w,smith=smith_counts(D,p,3)))
   print('full group',out[-1],flush=True)
 return out


def integer_det(A):
    """Fraction-free exact determinant (Bareiss)."""
    B=np.array(A,dtype=object).copy();last=1;sg=1
    for j in range(len(B)-1):
        nz=[i for i in range(j,len(B))if B[i,j]]
        if not nz:return 0
        i=nz[0]
        if i!=j:B[[i,j]]=B[[j,i]];sg=-sg
        pv=B[j,j]
        for i in range(j+1,len(B)):
            for l in range(j+1,len(B)):
                v=B[i,l]*pv-B[i,j]*B[j,l];assert v%last==0;B[i,l]=v//last
            B[i,j]=0
        last=pv
    return int(sg*B[-1,-1])

def main():
    assert integer_det(M12)==144
    rng=random.Random(271230);rows=[];proof=[];cases=[]
    for p,q,count in [(5,1,7),(5,2,7),(5,3,5),(7,1,7),(7,2,7),(11,1,5),(11,2,5),(13,1,4),(13,2,3),(17,1,3)]:
        ctx=stream_context(p,q);old=sparse_context(p,q)
        for x in ('G','LL','AA','J'):
            assert np.array_equal(np.array(ctx[x]),np.array(old[x]))
        assert rank(old['Omega'],p)==3*ctx['d']
        if p in SMALL:
            ids,det=SMALL[p];assert det_mod(old['Omega'][ids],p)==det
        else:proof_boundary_matrix(p)
        for i in range(count):
            T=comb([rng.randrange(2)for _ in range(ctx['m']-2)]) if i%2==0 else rndtree(ctx['m'],rng)
            rows.append(check_case(p,q,[(1,T)],1+i%2,ctx,old,dense=(p<=7 and i<2 or (p==11 and q==1 and i==0))))
        # Nonzero all-pure live/dark branch, depending on p and q.
        rows.append(check_case(p,q,[(1,comb([0]*(ctx['m']-2)))],2,ctx,old))
        print('checked',p,q,count,flush=True)
    for p in range(13,102):
        if all(p%d for d in range(2,math.isqrt(p)+1)):proof.append(dict(p=p,boundary_det=proof_boundary_matrix(p)))
    # Reuse prior hard examples as explicit input, not recorded outputs.
    for p,q,ws in [(5,2,[(3,'AAABAB'),(2,'AABAAB'),(1,'ABAAAB'),(4,'ABABAA'),(4,'BAAAAB'),(1,'BAABAA')]),(7,2,[(1,'AAAAAABABB'),(3,'AAAAABBAAB'),(1,'AAABAABAAB')]),(7,2,[(4,'AAAAAABABB'),(5,'AAAABAAABB')]),(7,2,[(2,'AAAAAABABB'),(5,'AAAAABABAB'),(1,'AAAABABBAA'),(1,'AABAAAAABB')]),(7,2,[(3,'ABAABABABB'),(2,'AAAABBABBB'),(2,'ABABABBBAA'),(2,'AABBBABBAA'),(6,'AAABABABBB'),(4,'BABBBAAABA'),(6,'BABABAAABB'),(3,'ABABAABBBA'),(4,'BBBBABAAAA'),(4,'ABBAABABAB'),(2,'BABAAABABB'),(1,'BAABAABABB'),(6,'BBAAABBAAB'),(6,'BBABBAAAAB'),(5,'BBAABBAABA'),(1,'BBAAABABAB'),(5,'BAAABBABAB'),(2,'AABBBBABAA'),(5,'ABBABBBAAA'),(1,'BBABAABBAA')])]:
        ctx=stream_context(p,q);old=sparse_context(p,q);ts=[(a,polyword(w))for a,w in ws]
        for s in (1,2):
            row=check_case(p,q,ts,s,ctx,old,dense=True);row['words']=ws;cases.append(row);rows.append(row)
        print('hard witness',p,q,cases[-2]['smith'],cases[-1]['smith'],flush=True)
    # Synthetic arbitrary arrow blocks exercise pivot clearance even outside attainable tree subspace.
    synth=[]
    for p in (5,7,11):
        for d in (3,5,9):
            for i in range(12):
                C=np.diag([p**rng.randrange(4)for j in range(d)]).astype(object)
                for j in range(2*d):
                    a,b=rng.sample(range(d),2);C[a]+=rng.randrange(p**3)*C[b];C[:,b]+=rng.randrange(p**3)*C[:,a]
                K=np.zeros((3*d,3*d),dtype=object);K[:d,:d]=C%p**3
                for r in range(d):
                    for c in range(d,3*d):K[r,c]=rng.randrange(p)*p**2;K[c,r]=rng.randrange(p)*p**2
                assert arrow_certificate(K,p,d)['smith']==smith_counts(K,p,3)
                synth.append((p,d))
    out=dict(status='PASS',integer_boundary_det=integer_det(M12),direct_group_checks=group_checks(),checks=len(rows),dense_checks=sum(x['dense']for x in rows),synthetic_arrow_checks=len(synth),saturation_boundary_checks=proof,small_minors={str(p):dict(ids=v[0],det_mod_p=v[1])for p,v in SMALL.items()},hard_cases=cases,rows=rows)
    Path(__file__).with_name('QRC_M_results.json').write_text(json.dumps(out,indent=2))
    print('PASS',{k:out[k]for k in ('checks','dense_checks','synthetic_arrow_checks')},flush=True)
if __name__=='__main__':main()
