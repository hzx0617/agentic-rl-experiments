"""Matched, on-policy screening using a frozen Qwen3 encoder and a rank-32 action head."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,json,time,hashlib,random
from pathlib import Path
import torch
from torch import nn
from credit25 import ARMS,coefficient,directional
from boards import DIRECTIONS,move,view

STEPS=96
METHODS=('grpo',)+ARMS
DEV_N=32
LR=2e-4
SEED=43

def center(raw,eligible):
    weights=eligible.float()
    mean=(raw*weights).sum(1,keepdim=True)/weights.sum(1,keepdim=True).clamp(min=1)
    return (raw-mean)*weights

def transition_data(data,device):
    states=data['states']
    rows=[]
    for i,old in enumerate(states):
        one=[]
        for k,n in enumerate(data['next'][i]):
            new=states[n]
            if old[1]!=old[3]:
                assert tuple(new)==move(old,DIRECTIONS[k])
            push=old[3]!=new[3]
            v=float(push) if push else (.25 if i!=n else 0.)
            g=directional(old,new,'guard')
            p=directional(old,new,'progress')
            one.append([float(new[1]==new[3]),v,g,p,float(push and g==0)])
        rows.append(one)
    return torch.tensor(data['next'],device=device),torch.tensor(rows,device=device)

def head():
    a=nn.Linear(4096,32,bias=False)
    b=nn.Linear(32,4,bias=False)
    nn.init.normal_(b.weight,std=.012)
    return nn.Sequential(a,b).cuda()

def gumbel(shape,seed,device='cuda'):
    u=torch.rand(*shape,device=device,generator=torch.Generator(device=device).manual_seed(seed))
    return -torch.log(-torch.log(u.clamp_min(1e-12)))

@torch.no_grad()
def rollout(policy,feat,first,env,noise=None):
    trans,signals=env
    curr=first
    active=torch.ones_like(first,dtype=torch.bool)
    done=torch.zeros_like(active)
    record=[]
    for t in range(15):
        logits=policy(feat[curr])
        action=(logits if noise is None else logits+noise[:,t]).argmax(1)
        following=trans[curr,action]
        sig=signals[curr,action]
        win=sig[:,0].bool()&active
        terminal=win|(t==14)
        record.append((curr,action,following,active,active&~terminal,sig,win))
        active=active&~terminal
        curr=following
    return tuple(torch.stack(f,1) for f in zip(*record))

def advantages(roll,arm,step):
    obs,a,nxt,valid,eligible,sig,win=roll
    length=valid.sum(1)
    score=11*win.any(1).float()-.1*length
    grouped=score.view(-1,8)
    std=grouped.std(1,keepdim=True)
    norm=(grouped-grouped.mean(1,keepdim=True))/(std+1e-6)
    norm=torch.where(std<1e-7,0.,norm)
    base=norm.reshape(-1,1)*valid
    if arm=='grpo':return base,torch.zeros_like(base)
    if arm=='zero':eligible=eligible&(base.abs()<1e-6)
    # Compare each next state against the full prior prefix including the initial state.
    repeats=(nxt[:,:,None]==obs[:,None,:]).tril().any(-1)
    raw=sig[:,:,{'guard':2,'progress':3}.get(arm,1)]*(~repeats)
    delta=center(raw,eligible)*coefficient(arm,step,STEPS)
    return base+delta,delta

@torch.no_grad()
def evaluate(policy,feat,dev,env,noise):
    def measure(k,noise):
        roll=rollout(policy,feat,dev.repeat_interleave(k),env,noise)
        _,a,_,active,_,sig,win=roll
        w=win.any(1).view(-1,k).sum(1)
        return w.tolist(),active.sum().item(),((sig[:,:,4]>0)&active).sum().item(),a,active
    greedy,turns,bad,actions,mask=measure(1,None)
    sampled,*_=measure(DEV_N,noise)
    return {'greedy':greedy,'sampled':sampled,'tries':DEV_N,'actions':turns,
            'bad_pushes':bad,'moves':[(row[:int(l)]+1).tolist() for row,l in zip(actions.cpu(),mask.sum(1).tolist())]}

def main():
    board,cache,out=map(Path,sys.argv[1:4])
    assert __debug__ and torch.cuda.device_count()==1
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw=board.read_bytes()
    data=json.loads(raw)
    cachedata=torch.load(cache,map_location='cpu',weights_only=True)
    assert cachedata['digest']==hashlib.sha256(raw).hexdigest()
    out.mkdir(exist_ok=False)
    first=torch.tensor(data['first'],device='cuda')
    train,dev=first[:384],first[384:]
    assert len(train)==384 and len(dev)==128 and set(data['train']).isdisjoint(data['dev'])
    x=cachedata['features'].cuda().float()
    # Train-only normalization. No dev statistics used for fitting.
    sigma,mu=torch.std_mean(x[train],dim=0)
    x=((x-mu)/sigma.clamp_min(1e-4)).clamp(-5,5)
    x=torch.nn.functional.normalize(x)*64
    env=transition_data(data,'cuda')
    eval_noise=gumbel((len(dev)*DEV_N,15,4),20261225)
    order=[]
    rng=random.Random(SEED)
    for j in range(STEPS//24):
        ix=list(range(len(train)))
        rng.shuffle(ix)
        order.extend(ix)
    schedule=train[torch.tensor(order,device='cuda')].view(STEPS,16)
    meta=dict(seed=SEED,lr=LR,steps=STEPS,rank=32,methods=METHODS,feature_shape=list(x.shape),
              board_digest=cachedata['digest'],train=data['train'],dev=data['dev'],order=order,
              device=os.environ['CUDA_VISIBLE_DEVICES'],model=torch.cuda.get_device_name(0),
              native_checks=data['native_checks'],torch=str(torch.__version__))
    (out/'config.json').write_text(json.dumps(meta))
    start=time.monotonic()
    initial=None
    for arm in METHODS:
        torch.manual_seed(SEED)
        policy=head()
        opt=torch.optim.AdamW(policy.parameters(),lr=LR,weight_decay=0.)
        rows=[]
        stats=[]
        for step in range(STEPS+1):
            if step:
                noise=gumbel((128,15,4),10000+step)
                roll=rollout(policy,x,schedule[step-1].repeat_interleave(8),env,noise)
                adv,delta=advantages(roll,arm,step)
                obs,a,_,valid,eligible,sig,w=roll
                assert delta.sum(1).abs().max()<1e-5 and not delta[~eligible].any()
                logits=policy(x[obs[valid]])
                lp=logits.log_softmax(-1)
                entropy=-(lp.exp()*lp).sum(1).mean()
                chosen=lp.gather(1,a[valid][:,None]).squeeze(1)
                loss=-(adv[valid]*chosen).mean()-.001*entropy
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad=nn.utils.clip_grad_norm_(policy.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                stats.append([step,int(w.sum()),int(valid.sum()),int((delta.abs()>1e-7).sum()),
                              float(loss.detach()),float(grad),float(entropy.detach())])
            if step%12==0:
                row=dict(step=step,**evaluate(policy,x,dev,env,eval_noise))
                if step==0:
                    if initial is None:initial=row
                    assert row==initial
                rows.append(row)
                print('eval',arm,step,sum(row['greedy']),sum(row['sampled']),round(time.monotonic()-start,2),flush=True)
        assert sum(r[5] for r in stats)>0
        torch.save({'head':policy.state_dict(),'mean':mu,'std':sigma},out/(arm+'.pt'))
        (out/(arm+'.json')).write_text(json.dumps(dict(arm=arm,evals=rows,stats=stats)))
    (out/'COMPLETE').touch()
    print('PILOT_OK',time.monotonic()-start,flush=True)

if __name__=='__main__':main()
