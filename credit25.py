"""Alternate advantages on top of the unmodified GRPO tensor, before actor update."""
import os

ARMS=('v1','zero','weak','decay','guard','progress')

def coefficient(arm, step, total):
    """Steps are one-based. Linear warm-down has the same initial weight as V1."""
    if arm not in ARMS: raise ValueError(arm)
    if arm=='weak':return .125
    if arm=='decay':
        if not 1<=step<=total: raise ValueError((step,total))
        return .5*(total-step)/max(total-1,1) if total>1 else .5
    return .5

def distance(x,y):
    return abs(x//6-y//6)+abs(x%6-y%6)

def directional(old,new,arm):
    """Single-box 6x6, only visible geometry. No solver or future reward."""
    walls,goal,player,box=old
    _,_,p2,b2=new
    if b2!=box:
        corner=(walls[b2-6]=='#' or walls[b2+6]=='#') and (walls[b2-1]=='#' or walls[b2+1]=='#')
        if b2!=goal and (corner or distance(b2,goal)>=distance(box,goal)):return 0.
        return 1.
    if p2==player:return 0.
    if arm=='progress' and distance(p2,box)>=distance(player,box):return 0.
    return .25

def transition25(before,action,after,info,arm):
    import state_soko
    native=getattr(state_soko,'v1_transition',state_soko.transition)
    key,x=native(before,action,after,info)
    if x==0:return key,0.
    def parsed(obs):
        z=''.join(state_soko._board(obs))
        if len(z)!=36 or sum(c in 'OS√' for c in z)!=1 or sum(c in 'X√' for c in z)!=1:
            return None
        return (z,next(i for i,c in enumerate(z) if c in 'OS√'),
                next(i for i,c in enumerate(z) if c in 'PS'),next(i for i,c in enumerate(z) if c in 'X√'))
    old=parsed(before)
    new=parsed(after)
    if old is None or new is None:return key,0.
    return key,directional(old,new,arm)

def guard_transition(before,action,after,info):
    return transition25(before,action,after,info,'guard')

def progress_transition(before,action,after,info):
    return transition25(before,action,after,info,'progress')

def offsets(uid,traj,strength,terminal,counts,outcome,zero,arm,step,total):
    from state_credit import residuals
    # Exclude nonzero advantages BEFORE centering. Post-hoc masking would break conservation.
    skip=[bool(t) or (arm=='zero' and not z) for t,z in zip(terminal,zero)]
    return residuals(uid,traj,strength,skip,counts,outcome,'state',coefficient(arm,step,total))

def adjust(batch,arm,step):
    import torch
    import numpy as np
    b,d=batch.batch,batch.non_tensor_batch
    total=int(os.environ['CREDIT25_STEPS'])
    with torch.no_grad():
        base=b['advantages']
        mask=b['response_mask']
        counts=mask.sum(-1).long().cpu().tolist()
        strengths=list(map(float,d.pop('sc_change')))
        terminals=list(map(bool,d.pop('sc_terminal')))
        uid=d['uid']
        zero=base.abs().amax(-1)<1e-6
        val,mixed=offsets(uid,d['traj_uid'],strengths,terminals,counts,
                          list(map(float,d['episode_rewards'])),zero.cpu().tolist(),arm,int(step),total)
        delta=base.new_tensor(val).unsqueeze(1)*mask.to(base.dtype)
        assert torch.isfinite(delta).all() and delta.abs().max()<=.50001
        if arm=='zero':assert not delta[~zero].any()
        b['advantages']=base+delta
        active=np.abs(np.asarray(val))>1e-7
        real=np.asarray([u!='__pad__' for u in uid])
        uniform=np.asarray([u not in mixed for u in uid])
        assert not active[~real].any()
        return {'state/decisions':int(real.sum()),'state/weight':coefficient(arm,int(step),total),
                'state/token_sum':float(delta.double().sum().item()),
                'state/changed':int(active.sum()),'state/changed_uniform':int((active&uniform).sum()),
                'state/novel':int((np.asarray(strengths)[real]>0).sum()),
                'state/mixed_groups':len(mixed),'state/mean_abs':float(np.abs(np.asarray(val)[real]).mean()),
                'state/gained_signal':int((zero&(delta.abs().amax(-1)>1e-6)).sum().item())}
