"""Reproducible local CPU benchmark of QRC-H vs QRC-M preprocessing.
Run separately after verify_QRC_M.py. Python 3.10+, NumPy.
No dense original operator is built by either benchmarked method.
"""
import gc,json,platform,time,tracemalloc,statistics
from pathlib import Path
import numpy as np
from verify_QRC_M import sparse_context,stream_context,core_and_endpoints,arrow_certificate,smith_counts,comb

def median_time(fun,repeats=3):
    t=[]
    for _ in range(repeats):
        gc.collect();a=time.perf_counter();result=fun();t.append(time.perf_counter()-a);del result
    return statistics.median(t),t

def peak(fun):
    gc.collect();tracemalloc.start()
    try: out=fun();_,b=tracemalloc.get_traced_memory()
    finally: tracemalloc.stop()
    del out
    return b

def main():
    rows=[]
    for p in (5,11,17,31,43):
        q=1
        old=lambda:sparse_context(p,q)
        new=lambda:stream_context(p,q)
        a=old();b=new()
        assert all(np.array_equal(np.array(a[x]),np.array(b[x]))for x in ('G','LL','AA','J'))
        del a,b
        ta,samples_a=median_time(old);tb,samples_b=median_time(new)
        # Peak allocation measured separately to avoid distorting timed samples.
        ma=peak(old);mb=peak(new)
        # Also compare rank-only part on the same precomputed K. Both methods exact.
        c=new();T=comb([0]*(c['m']-2));K=core_and_endpoints(c,[(1,T)],2)
        assert arrow_certificate(K,p,c['d'])['smith']==smith_counts(K,p,3)
        sa,_=median_time(lambda:smith_counts(K,p,3),5)
        sb,_=median_time(lambda:arrow_certificate(K,p,c['d']),5)
        row=dict(p=p,N=p*(p+1),old_seconds=ta,new_seconds=tb,old_samples=samples_a,new_samples=samples_b,speed_ratio=ta/tb,old_peak_bytes=ma,new_peak_bytes=mb,memory_ratio=ma/mb,direct_K_smith_seconds=sa,arrow_smith_seconds=sb,smith_ratio=sa/sb)
        rows.append(row);print(row,flush=True)
    result=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),repeats=3,scope='preprocessing only; exact same local moments/transfer. Rank comparison vs generic Smith on identical K, not vs prior specialized dark rank solver',rows=rows)
    Path(__file__).with_name('QRC_M_benchmark.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
