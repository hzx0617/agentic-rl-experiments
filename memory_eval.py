"""Evaluate fixed, ranked single-token choices using actual sc24 LoRAs, seed 43."""
import os,sys,random,hashlib,json,time
from copy import deepcopy
from pathlib import Path
from boards import ROOT,parse,view,board_id
from memory import RULES,ActionMemory
from soko24_env import single,reset1

NAMES=['up','down','left','right']
RUNS={'grpo':'grpo','gigpo':'gigpo','v1':'state'}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()

def select(study):
    root=ROOT/'results/official23'
    split=root/'long24_soko/split.json'
    train=json.loads(split.read_bytes())['train']
    old=json.loads((root/'sc24_soko/split.json').read_bytes())['train']
    assert old==train[:320] and len(train)==960
    d=json.loads((study/'config.json').read_bytes())
    c=json.loads((study/'confirm.json').read_bytes())
    used=set(range(320)).union(d['train'],d['dev'],c['dev'])
    env=single()
    starts=[]
    for seed,k in train:
        obs,_=reset1(env,seed)
        assert board_id(obs)==k
        starts.append(parse(obs))
    blocked={starts[i][:2] for i in used}
    ids=[i for i,s in enumerate(starts) if s[:2] not in blocked]
    random.Random(43).shuffle(ids)
    print('unseen candidates',len(ids),flush=True)
    ids=ids[:128]
    assert len(ids)==128 and set(ids).isdisjoint(used)
    episodes=[]
    for i in ids:
        obs,_=reset1(env,train[i][0])
        assert board_id(obs)==train[i][1]
        episodes.append((deepcopy(env),obs))
    return ids,episodes

def prompt(grid):
    return ('Sokoban. Push X onto O. P is the player, # wall, _ floor, S player on target. '
            'Choose one action: up, down, left, right.\n'+grid+'\n<action>')

def rank_random(grids):
    def order(s):
        return sorted(range(1,5),key=lambda a:hashlib.sha256(f'43:{s}:{a}'.encode()).digest())
    return [order(g) for g in grids]

def evaluate(episodes,ranker):
    rows={r:[] for r in RULES}
    live=[]
    seen={}
    for rule in RULES:
        for env,obs in episodes:
            row=dict(won=0,moves=[],noop=0,repeat=0)
            rows[rule].append(row)
            live.append((deepcopy(env),obs,ActionMemory(rule),row))
    for t in range(15):
        need=list(dict.fromkeys(view(parse(obs)) for _,obs,_,_ in live))
        new=[s for s in need if s not in seen]
        if new:
            ranks=ranker(new)
            assert len(ranks)==len(new) and all(sorted(r)==[1,2,3,4] for r in ranks)
            seen.update(zip(new,ranks))
        more=[]
        for env,obs,memory,row in live:
            key=view(parse(obs))
            a=memory.choose(key,seen[key])
            after,reward,done,info=env.step(a)
            memory.observe(key,a,view(parse(after)))
            row['moves'].append(a)
            row.update(noop=memory.noop,repeat=memory.repeat,won=int(info['won']))
            assert bool(done)==(bool(row['won']) or t==14) and abs(reward-(11*row['won']-.1))<1e-5
            if not done:more.append((env,after,memory,row))
        live=more
        if not live:break
    assert not live
    return rows,seen

def run(study,model_path,adapters,output,selection=None,chat=False):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    from peft.utils.save_and_load import get_peft_model_state_dict
    from safetensors.torch import load_file
    assert __debug__ and os.environ['PYTHONHASHSEED']=='43' and torch.cuda.device_count()==1
    assert not output.exists()
    torch.manual_seed(43)
    torch.set_num_threads(1)
    start=time.monotonic()
    ids,episodes=select(study) if selection is None else selection
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    tok.padding_side='left'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    render=prompt
    if chat:
        from agent_system.environments.prompts.sokoban import SOKOBAN_TEMPLATE_NO_HIS
        def render(grid):
            text='\n'.join('\t'.join(row) for row in grid.splitlines())
            if grid=='{grid}':text=grid
            msg=SOKOBAN_TEMPLATE_NO_HIS.format(current_observation=text)
            return tok.apply_chat_template([dict(role='user',content=msg)],tokenize=False,
                       add_generation_prompt=True,enable_thinking=False)+'<action>'
    tokens=[tok.encode(a,add_special_tokens=False) for a in NAMES]
    assert all(len(x)==1 for x in tokens) and len(set(x[0] for x in tokens))==4
    tids=torch.tensor([x[0] for x in tokens],device='cuda')
    results=dict(ids=ids,runs={},ranks={},weights={},step=20,device=os.environ['CUDA_VISIBLE_DEVICES'],
                 tokens=tids.tolist(),template=render('{grid}'),torch=str(torch.__version__))
    llm=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,torch_dtype=torch.bfloat16,
                             attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    @torch.inference_mode()
    def ranker(grids):
        out=[]
        for j in range(0,len(grids),64):
            inp=tok([render(g) for g in grids[j:j+64]],padding=True,return_tensors='pt').to('cuda')
            pos=(inp.attention_mask.cumsum(1)-1).clamp(min=0)
            h=llm.model(**inp,position_ids=pos,use_cache=False).last_hidden_state[:,-1]
            logits=h.float()@llm.lm_head.weight[tids].float().T
            assert logits.isfinite().all()
            out.extend((logits.argsort(1,descending=True)+1).tolist())
        return out
    peft=None
    for name in [*RUNS,'random']:
        if name!='random':
            p=adapters/('sc24_soko_'+RUNS[name]+'_43')/'checkpoints/global_step_20/actor/lora_adapter'
            params=p/'adapter_model.safetensors'
            conf=json.loads((p/'adapter_config.json').read_bytes())
            assert conf['r']==32 and conf['lora_alpha']==32
            if peft is None:
                peft=PeftModel.from_pretrained(llm,str(p),adapter_name=name,is_trainable=False,
                                               autocast_adapter_dtype=False,local_files_only=True)
            else:
                peft.load_adapter(str(p),adapter_name=name,is_trainable=False,
                                  autocast_adapter_dtype=False,local_files_only=True)
            peft.set_adapter(name)
            peft.eval().requires_grad_(False)
            assert peft.get_base_model() is llm
            with torch.no_grad():
                actual=get_peft_model_state_dict(peft,adapter_name=name,save_embedding_layers=False)
                expected=load_file(str(params),device='cpu')
                assert actual.keys()==expected.keys() and len(actual)==504
                for k,v in actual.items():
                    assert torch.equal(v.cpu(),expected[k].to(v.dtype)), k
                del actual,expected
            results['weights'][name]={'adapter':sha(params),'config':sha(p/'adapter_config.json')}
            print('adapter verified',name,flush=True)
        runs,ranks=evaluate(episodes,rank_random if name=='random' else ranker)
        results['runs'][name]=runs
        results['ranks'][name]=ranks
        print(name,len(ranks),{k:sum(row['won'] for row in rows) for k,rows in runs.items()},
              round(time.monotonic()-start,2),flush=True)
    assert len(set(x['adapter'] for x in results['weights'].values()))==3
    with output.open('x') as f:json.dump(results,f,separators=(',',':'))
    print('MEMORY_OK',sha(output))

if __name__=='__main__':
    if sys.argv[5:] not in ([],['--chat']):raise SystemExit('expected STUDY MODEL ADAPTERS OUTPUT [--chat]')
    run(*map(Path,sys.argv[1:5]),chat=bool(sys.argv[5:]))
