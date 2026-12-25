"""Paired sensitivity of nonconstant learned action rankings to episode memory."""
from collections import Counter
from array import array
import random,sys,csv,json
from pathlib import Path
from memory_report import contrast,WITHIN
from audit_memory import check
from report import ARMS,LABEL
from memory import RULES

def report(source,out):
    assert __debug__
    d=json.loads(source.read_bytes())
    n=len(d['ids'])
    expanded=all(i>=2**30 for i in d['ids'])
    verify=check(d,d['initial'],heads=True,expanded=expanded)
    assert d['step']==96
    if not expanded:
        ref=json.loads((source.parent/'study/confirm.json').read_bytes())
        assert ref['dev']==d['ids'] and ref['head_sha256']==d['weights']
        for k in ARMS:
            assert ref['evals'][k]['moves']==[x['moves'] for x in d['runs'][k]['greedy']]
    assert 1<=n<=8192
    rng=random.Random(43)
    draws=[array('H',rng.choices(range(n),k=n)) for _ in range(5000)]
    wins={(arm,rule):[row['won'] for row in rows]
          for arm,rules in d['runs'].items() for rule,rows in rules.items()}
    table=[]
    pairs=[]
    md=['# Sokoban 动作记忆与已训练的四动作策略头','',
        ('使用全新棋盘。' if expanded else '在原有补充集上追加的探索，复用了已经查看过结果的棋盘。')+
        f'共 {n} 题。冻结第 96 步策略头，最多交互 15 步。每个动作都用保存的状态排序在本地复算。'
        '随机对照对每个棋盘状态使用固定伪随机排序。没有 GiGPO 策略头。','',
        'greedy 每次取第一。noop 跳过在该状态下已知无效的动作。visit 先选在该状态下尝试次数最少的动作，再按原排序打破平局。','',
        '| 排序 | 首选上/下/左/右 | greedy | noop | visit | visit − noop，百分点 [95% 区间] | visit − greedy，百分点 | visit − 随机 visit，百分点 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    def pair(a,r,b,s):
        p=contrast(wins[a,r],wins[b,s],draws)
        pairs.append(dict(arm=a,rule=r,reference=b,reference_rule=s,**p))
        return p
    def pretty(p):
        return f"{p['delta_pp']:+.2f} [{p['lo95_pp']:+.2f}, {p['hi95_pp']:+.2f}]"
    for a in (*ARMS,'random'):
        freq=Counter(d['ranks'][a][s][0] for s in d['initial'])
        hist='/'.join(str(freq[i]) for i in range(1,5))
        stats=[]
        for r in RULES:
            v=sum(wins[a,r])
            table.append(dict(arm=a,rule=r,n=n,wins=v,success_pct=100*v/n,initial_hist=hist))
            stats.append(f'{100*v/n:.2f}% ({v})')
        diff,_,vs_filter= [pair(a,r,a,s) for r,s in WITHIN]
        versus=pretty(pair(a,'visit','random','visit')) if a!='random' else '—'
        if a not in ('grpo','random'):pair(a,'visit','grpo','visit')
        if a not in ('v1','random'):pair(a,'visit','v1','visit')
        md.append('| '+' | '.join([LABEL.get(a,'随机排名'),hist,*stats,pretty(vs_filter),pretty(diff),versus])+' |')
    if expanded and n==512:
        focal=[p for p in pairs if p['arm'] in ('grpo','v1') and p['rule']=='visit'
               and p['reference']==p['arm'] and p['reference_rule']=='noop']
        assert len(focal)==2
        passed=all(p['lo95_pp']>0 for p in focal)
        md+=['','**512 题筛选结果**  '+('两个配对区间下界均高于零，可优先做跨环境复验。' if passed
                   else 'visit 相对 noop 尚未满足两个配对区间下界均高于零的条件。')]
    md+=['',f"复算 {verify['episodes']:,} 局、{verify['steps']:,} 步。区间为按棋盘配对抽样 5,000 次的 95% 区间。"
        '多个探索性比较未校正，单训练种子不能衡量重训波动。推理规则的提升不能当作训练算法的提升。']
    out.mkdir(exist_ok=False)
    for name,rows in [('summary',table),('paired',pairs)]:
        with (out/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (out/'REPORT.md').write_text('\n'.join(md)+'\n')
    print('\n'.join(md))

if __name__=='__main__':report(*map(Path,sys.argv[1:3]))
