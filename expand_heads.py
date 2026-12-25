"""Evaluate the seven frozen step-96 pilot heads on new Sokoban layouts.

--dry-run needs only the standard library. --replay verifies cached rankings in
the native environment without model inference or a GPU. No weights are fitted.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
from boards import ROOT, DIRECTIONS, move, parse, view, board_id
from credit25 import ARMS
from expand_memory import fresh, save, ORIGINAL_HASH, START, STOP
import memory_eval as ev
import scale

HERE = Path(__file__).resolve().parent
HEADS = ("grpo",) + ARMS
RULES = ("greedy", "noop", "visit")


def states_for_encoding(episodes):
    """Breadth-first enumeration for caching only, including turns 1 through 15.

    A ranking only sees its own current board. Edges, distances, rewards and
    future states are never included in the features or the decision rule.
    """
    states = [parse(obs) for _,obs in episodes]
    seen = set(states)
    assert len(seen) == len(states)
    frontier = states.copy()
    for _ in range(14):
        following = []
        for state in frontier:
            for action in DIRECTIONS:
                nxt = move(state, action)
                if nxt[1] != nxt[3] and nxt not in seen:
                    seen.add(nxt)
                    following.append(nxt)
        states.extend(following)
        frontier = following
        if not frontier:
            break
    return states


def head_files(study):
    hashes = {name:ev.sha(study/(name+".pt")) for name in HEADS}
    # Permit handoffs containing only the seven .pt files. Check the original
    # pilot manifests whenever the operator also supplied them.
    if (study/"confirm.json").is_file():
        assert hashes == json.loads((study/"confirm.json").read_bytes())["head_sha256"]
    if (study/"config.json").is_file():
        cfg = json.loads((study/"config.json").read_bytes())
        assert cfg["seed"] == 43 and cfg["steps"] == 96 and tuple(cfg["methods"]) == HEADS
    return hashes


def evaluate(study, hashes, selection, states, source, cache):
    # Delay import until the device lock is held and encode.py has exited.
    from pilot import METHODS, STEPS, head, torch
    assert tuple(METHODS) == HEADS and STEPS == 96 and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.manual_seed(43)
    torch.use_deterministic_algorithms(True)
    ids, episodes = selection
    features = torch.load(cache,map_location="cpu",weights_only=True)
    assert features["digest"] == ev.sha(source)
    x = features["features"]
    assert tuple(x.shape) == (len(states),4096)
    index = {view(s):j for j,s in enumerate(states)}
    assert len(index) == len(states)
    result = dict(ids=ids, runs={}, initial=[view(parse(obs)) for _,obs in episodes],
                  ranks={}, weights=hashes, step=STEPS)
    for name in (*HEADS,"random"):
        if name == "random":
            ranker = ev.rank_random
        else:
            path = study/(name+".pt")
            assert ev.sha(path) == hashes[name]
            saved = torch.load(path,map_location="cuda",weights_only=True)
            policy = head()
            policy.load_state_dict(saved["head"],strict=True)
            policy.eval().requires_grad_(False)
            order = []
            with torch.no_grad():
                for chunk in x.split(2048):
                    # Only the original training means and deviations are used.
                    y = (chunk.cuda().float()-saved["mean"])/saved["std"].clamp_min(1e-4)
                    z = torch.nn.functional.normalize(y.clamp(-5,5))*64
                    scores = policy(z)
                    assert scores.isfinite().all()
                    order.extend((torch.argsort(scores,dim=1,descending=True,stable=True)+1).tolist())
            def ranker(grids):
                return [order[index[g]] for g in grids]
        rows, ranks = ev.evaluate(episodes,ranker)
        result["runs"][name] = rows
        result["ranks"][name] = ranks
        print(name,{r:sum(row["won"] for row in rows[r]) for r in RULES},flush=True)
    return result


def verify(result, manifest, selection):
    ids, episodes = selection
    assert set(result) == {"ids","runs","initial","ranks","weights","step"}
    assert result["ids"] == ids == [b["seed"] for b in manifest["boards"]]
    assert len(ids) == len(set(ids)) == len(episodes)
    assert result["initial"] == [view(parse(obs)) for _,obs in episodes]
    assert result["initial"] == [b["grid"] for b in manifest["boards"]]
    assert [board_id(g) for g in result["initial"]] == [b["board"] for b in manifest["boards"]]
    assert result["step"] == 96 and set(result["weights"]) == set(HEADS)
    assert set(result["runs"]) == set(result["ranks"]) == {*HEADS, "random"}
    count = total = 0
    for name in (*HEADS,"random"):
        ranks = result["ranks"][name]
        if name=="random":
            assert list(ranks.values()) == ev.rank_random(list(ranks))
        rows, used = ev.evaluate(episodes,lambda grids:[ranks[g] for g in grids])
        assert set(rows) == set(RULES) and rows == result["runs"][name] and used == ranks
        for seq in rows.values():
            assert len(seq) == len(ids)
            count += len(seq)
            total += sum(len(row["moves"]) for row in seq)
    return dict(episodes=count,steps=total)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag",required=True)
    p.add_argument("--offset",type=int,default=64,help="skip accepted layouts, reserve first 64 for pilot")
    p.add_argument("--count",type=int,default=512)
    p.add_argument("--study",type=Path,help="directory with seven pilot .pt files")
    p.add_argument("--model",type=Path,default=Path("/tmp/qa_multi_1211_model"))
    p.add_argument("--gpus",help="one physical GPU ID for the encoder and frozen heads")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run",action="store_true")
    mode.add_argument("--replay",action="store_true")
    a = p.parse_args()
    if not 0<=a.offset<=4096: p.error("Invalid split offset")
    if not __debug__:
        p.error("Do not disable assertions")
    if not re.fullmatch("[a-z][a-z0-9-]{0,23}",a.tag) or not 1 <= a.count <= 512:
        p.error("Use a lowercase tag and 1 to 512 boards")
    if not (a.dry_run or a.replay) and (a.gpus is None or a.study is None):
        p.error("Evaluation requires --gpus and --study")
    if a.gpus is not None and not re.fullmatch(r"0|[1-9]\d?",a.gpus):
        p.error("--gpus expects exactly one physical GPU index")
    out = ROOT/"results/explore25"/f"{a.tag}_heads_{a.count}_43"
    split, target = out/"split.json", out/"heads.json"
    source, cache = out/"states.json", out/"features.pt"
    plan = dict(offset=a.offset,seed=43,step=96,heads=HEADS,control="random",rules=RULES,count=a.count,
                episodes=a.count*(len(HEADS)+1)*len(RULES),max_steps=15,seed_range=[START,STOP],
                exclude_sha256=ORIGINAL_HASH,study=str(a.study.resolve()) if a.study else None,
                files=[h+".pt" for h in HEADS],model=str(a.model.resolve()),gpu=a.gpus,output=str(out),
                training=False, encoder="encode.py",upstream=scale.UPSTREAM)
    if a.dry_run:
        print(json.dumps(plan,indent=2))
        return
    if os.environ.get("PYTHONHASHSEED") != "43":
        os.execve(sys.executable,[sys.executable,"-Bu",*sys.argv],dict(os.environ,PYTHONHASHSEED="43"))
    os.environ.update(CUDA_VISIBLE_DEVICES="" if a.replay else a.gpus,CUDA_DEVICE_ORDER="PCI_BUS_ID",
                      CUBLAS_WORKSPACE_CONFIG=":4096:8",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1",MPLBACKEND="Agg",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    scale.check_upstream(scale.CACHE/"upstream")
    sys.path[:0] = [str(scale.CACHE/"upstream"),"/tmp/va24soko/deps"]
    if a.replay:
        log = json.loads((out/"audit.json").read_bytes())
        assert ev.sha(split) == log["split_sha256"] and ev.sha(target) == log["heads_sha256"]
        manifest, selection = fresh(a.count, a.offset)
        assert manifest == json.loads(split.read_bytes())
        counts = verify(json.loads(target.read_bytes()),manifest,selection)
        assert all(log[k] == v for k,v in counts.items())
        print("Replay OK",counts)
        return
    if out.exists():
        raise FileExistsError(out)
    hashes = head_files(a.study)
    assert ev.sha(scale.MODEL_HASHES)=="682f56e6e347a8c3737c5dcb57f04366abb427dd52d37ccf77f3afe62f2a4198"
    card = [int(a.gpus)]
    with (scale.CACHE/f"exp24-card{a.gpus}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        scale.gpu_free(card)
        subprocess.run(["sha256sum","--check",str(scale.MODEL_HASHES)],cwd=a.model,check=True)
        out.mkdir(parents=True,exist_ok=False)
        save(out/"plan.json",dict(plan,head_sha256=hashes))
        manifest, selection = fresh(a.count, a.offset)
        save(split,manifest)
        states = states_for_encoding(selection[1])
        save(source,{"states":states})
        print("New layouts",a.count,"nonterminal states",len(states),flush=True)
        scale.gpu_free(card)
        subprocess.run([sys.executable,"-Bu",str(HERE/"encode.py"),str(source),str(cache),str(a.model)],check=True)
        result = evaluate(a.study,hashes,selection,states,source,cache)
        with target.open("x") as stream:
            json.dump(result,stream,separators=(",",":"))
        counts = verify(json.loads(target.read_bytes()),manifest,selection)
        assert counts["episodes"] == plan["episodes"]
        save(out/"audit.json",dict(counts,split_sha256=ev.sha(split),heads_sha256=ev.sha(target),
                                   states_sha256=ev.sha(source),features_sha256=ev.sha(cache)))
        (out/"COMPLETE").touch(exist_ok=False)
        print("Verified",counts,target)


if __name__=="__main__":
    main()
