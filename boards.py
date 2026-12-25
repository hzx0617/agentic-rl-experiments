"""Build a fast transition table from training-only Sokoban layouts.
GPU cache sees the current visible board, never a goal label, solution or future.
"""
import os, json, random, hashlib, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'official23'))
from state_soko import _board, board_id

DIRECTIONS=(-6,6,-1,1)
def parse(text):
    s=''.join(_board(text))
    assert len(s)==36
    return (''.join('#' if ch=='#' else '_' for ch in s),
            next(i for i,ch in enumerate(s) if ch in 'OS√'),
            next(i for i,ch in enumerate(s) if ch in 'PS'),
            next(i for i,ch in enumerate(s) if ch in 'X√'))

def view(st):
    w,t,p,b=st
    grid=list(w)
    grid[t]='O'
    grid[p]='S' if p==t else 'P'
    grid[b]='√' if b==t else 'X'
    return '\n'.join(''.join(grid[j:j+6]) for j in range(0,36,6))

def move(st,d):
    w,t,p,b=st
    q=p+d
    if w[q]=='#' or (q==b and w[b+d]=='#'):
        return tuple(st)
    return w,t,q,(b+d if q==b else b)

def generate(path, base=None):
    from soko24_env import single,reset1
    assert os.environ['PYTHONHASHSEED']=='43'
    split=ROOT/'results/official23/long24_soko/split.json'
    manifest=json.loads(split.read_text())
    assert len(manifest['train'])==960
    env=single()
    rng=random.Random(43)
    starts=[]
    checks=0
    for j,(seed,key) in enumerate(manifest['train']):
        obs,_=reset1(env,seed)
        assert board_id(obs)==key
        st=parse(obs)
        starts.append(st)
        # Compare uniform and box-seeking actions against the native implementation.
        for k in range(15):
            choices=[i for i,d in enumerate(DIRECTIONS) if move(st,d)[3]!=st[3]]
            a=rng.choice(choices) if choices and k%2==0 else rng.randrange(4)
            st=move(st,DIRECTIONS[a])
            obs,r,done,info=env.step(a+1)
            won=st[1]==st[3]
            assert st==parse(obs) and bool(info['won'])==won
            assert bool(done)==(won or k==14) and abs(r-(11*won-.1))<1e-5
            checks+=1
            if done:break
    assert len(set(starts))==960
    # No common wall/goal layout across the two sets, even if starting positions differ.
    order=list(range(len(starts)))
    random.Random(43).shuffle(order)
    dev=order[:128]
    blocked={starts[i][:2] for i in dev}
    train=[i for i in order[128:] if starts[i][:2] not in blocked][:384]
    assert len(train)==384 and not {starts[i][:2] for i in train}.intersection(blocked)
    if base:
        previous=json.loads(base.read_bytes())
        assert previous['train']==train and previous['dev']==dev
        blocked.update(starts[i][:2] for i in train)
        dev=[i for i in order if starts[i][:2] not in blocked][:128]
        assert len(dev)==128
        train=[]
    ids={}
    states=[]
    def index(st):
        if st not in ids:
            ids[st]=len(states)
            states.append(st)
        return ids[st]
    first=[index(starts[i]) for i in train+dev]
    nxt=[]
    # Enumerate reachable states. The rollout still stops after at most 15 actions.
    while len(nxt)<len(states):
        i=len(nxt)
        s=states[i]
        nxt.append([index(move(s,d)) if s[1]!=s[3] else i for d in DIRECTIONS])
    payload=dict(manifest_sha256=hashlib.sha256(split.read_bytes()).hexdigest(),train=train,dev=dev,
                 first=first,states=states,next=nxt,native_checks=checks)
    with path.open('x') as f: json.dump(payload,f,separators=(',',':'))
    print('Boards',len(train),len(dev),'states',len(states),'native checks',checks,flush=True)

if __name__=='__main__':
    generate(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None)
