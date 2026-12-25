"""Verify all saved points against ordered per-task success bits, no training dependencies."""
from collections import defaultdict
from pathlib import Path
from math import comb,isclose
import csv

def same(x,y):
    if not isclose(float(x),float(y),rel_tol=1e-6,abs_tol=2e-6):
        raise ValueError((x,y))

def main():
    if not __debug__:raise RuntimeError("Enable Python assertions")
    with Path(__file__).with_name('live25_summary.csv').open(encoding='utf-8-sig') as stream:
        rows=list(csv.DictReader(stream))
    assert len(rows)==68
    curves=defaultdict(dict)
    for r in rows:
        key=(r['benchmark'],r['method'])
        step=int(r['step'])
        assert step not in curves[key] and int(r['seed'])==43
        bits=r['ordered_task_wins']
        assert bits.startswith('bits_') and set(bits[5:])<={'0','1'}
        assert len(bits)-5==int(r['eval_n']) and bits.count('1')==int(r['wins'])
        same(100*int(r['wins'])/int(r['eval_n']),r['success_pct'])
        curves[key][step]=r
    assert len(curves)==12
    compared=0
    for (env,arm),curve in curves.items():
        common=set.intersection(*(set(curves[env,k]) for k in ('GRPO','GiGPO','V1')))
        points=[]
        for step,r in sorted(curve.items()):
            assert int(r['common_latest_step'])==max(common)
            assert int(r['is_common_latest'])==int(step==max(common))
            assert int(r['is_method_latest'])==int(step==max(curve))
            points.append((int(r['train_episodes']),100*int(r['wins'])/int(r['eval_n'])))
            if r['nauc_pct']:
                area=sum((b-a)*(x+y)/2 for (a,x),(b,y) in zip(points,points[1:]))
                same(area/(points[-1][0]-points[0][0]),r['nauc_pct'])
            if r['v1_minus_method_pp']:
                v=curves[env,'V1'][step]
                assert v['train_episodes']==r['train_episodes'] and v['eval_n']==r['eval_n']
                a,b=v['ordered_task_wins'][5:],r['ordered_task_wins'][5:]
                plus=sum(x>y for x,y in zip(a,b))
                minus=sum(x<y for x,y in zip(a,b))
                assert (plus,minus)==(int(r['v1_only']),int(r['method_only']))
                same((plus-minus)*100/len(a),r['v1_minus_method_pp'])
                n=plus+minus
                p=min(1,2*sum(comb(n,k) for k in range(min(plus,minus)+1))/2**n)
                same(p,r['exact_mcnemar_p'])
                compared+=1
    print(f'PASS {len(rows)} evaluation records, {len(curves)} learning curves, {compared} paired contrasts')
if __name__=='__main__':main()
