"""State-change credit on a private copy of the rollout and training loops."""
from collections import defaultdict, Counter
import math

WEIGHT = 0.5

class Transitions:
    def __init__(self, env, count):
        if env=='alf':
            from state_alf import transition
        elif env=='shop':
            from state_shop import transition
        else:
            raise ValueError(env)
        self.transition=transition
        self.seen=[set() for _ in range(count)]
        self.counts=Counter()

    def record(self, rows, before, after, infos, active, dones, turn):
        """Record only actions that were still active going into env.step()."""
        assert len(rows)==len(before)==len(after)==len(infos)==len(self.seen)
        for i,row in enumerate(rows):
            if not active[i]:
                continue
            action=infos[i]['sc24_executed']
            terminal=bool(dones[i])
            strength=0.
            if not terminal:
                # No reward, metadata or reference solution goes into the scorer.
                key,value=self.transition(before[i], action, after[i], {})
                assert isinstance(key,str) and math.isfinite(value) and 0<=value<=1
                if key and key not in self.seen[i]:
                    strength=float(value)
                elif value>0:
                    self.counts['repeats']+=1
                if key:
                    self.seen[i].add(key)
            row['sc_change']=strength
            row['sc_terminal']=terminal
            self.counts['decisions']+=1
            self.counts['terminal']+=int(terminal)
            self.counts['novel']+=int(strength>0)
        if turn in (0,4,9,14,24,39,49) or all(dones):
            print('SC24 observed', turn+1, dict(self.counts),flush=True)

def residuals(uid,traj,strength,terminal,lengths,outcome,arm,weight=WEIGHT):
    """Compute token-weighted zero-sum residuals within each real trajectory."""
    if arm not in ('state','mixed') or not 0 <= weight <= 1:
        raise ValueError('Unexpected credit configuration')
    n=len(uid)
    assert all(len(x)==n for x in (traj,strength,terminal,lengths,outcome))
    paths=defaultdict(list)
    rewards=defaultdict(dict)
    for i,u in enumerate(uid):
        if u=='__pad__':
            assert lengths[i]==0
            continue
        assert 0<=strength[i]<=1 and math.isfinite(outcome[i])
        k=traj[i]
        assert rewards[u].setdefault(k,outcome[i])==outcome[i]
        if not terminal[i] and lengths[i]>0:
            paths[(u,k)].append(i)
    mixed={u for u,r in rewards.items() if len(set(r.values()))>1}
    result=[0.]*n
    for (u,k),ix in paths.items():
        if arm=='mixed' and u not in mixed:
            continue
        total=sum(lengths[i] for i in ix)
        center=math.fsum(strength[i]*lengths[i] for i in ix)/total
        for i in ix:
            result[i]=weight*(strength[i]-center)
        assert abs(math.fsum(result[i]*lengths[i] for i in ix))<1.e-6
    return result, mixed

def adjust(batch,arm):
    """Runs on driver after GRPO and DP reordering, before actor.update_policy."""
    import torch
    import numpy as np
    d=batch.non_tensor_batch
    b=batch.batch
    with torch.no_grad():
        mask=b['response_mask']
        counts=mask.sum(-1).long().cpu().tolist()
        strength=list(map(float,d.pop('sc_change')))
        terminal=list(map(bool,d.pop('sc_terminal')))
        uid=d['uid']
        offset,mixed=residuals(uid,d['traj_uid'],strength,terminal,counts,
                               list(map(float,d['episode_rewards'])),arm)
        base=b['advantages']
        delta=base.new_tensor(offset).unsqueeze(-1)*mask.to(base.dtype)
        assert torch.isfinite(delta).all() and float(delta.abs().max())<=WEIGHT+1.e-5
        # GRPO can alias returns and advantages. Never mutate the return tensor.
        b['advantages']=base+delta
        valid=np.asarray([u!='__pad__' for u in uid])
        changes=np.asarray(strength)[valid]
        adj=np.asarray(offset)[valid]
        active=np.abs(adj)>1.e-7
        uniform=np.asarray([u not in mixed for u in uid])[valid]
        assert len(changes)>0
        stats={'state/weight':WEIGHT,'state/decisions':int(len(adj)),
               'state/novel':int(np.sum(changes>0)),'state/mixed_groups':len(mixed),
               'state/changed':int(active.sum()),'state/changed_uniform':int((active&uniform).sum()),
               'state/mean_abs':float(np.mean(np.abs(adj))),
               'state/token_sum':float(delta.double().sum().item()),
               'state/gained_signal':int(((base.abs().max(-1).values<1.e-6)&
                         (delta.abs().max(-1).values>1.e-6)).sum().item())}
        if arm=='mixed':
            assert stats['state/changed_uniform']==0
        if not active.any() and (arm=='state' or mixed):
            print('SC24 zero residual batch',flush=True)
        print('SC24 applied',arm,stats,flush=True)
        return stats
