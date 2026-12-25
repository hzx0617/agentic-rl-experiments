"""Strict, read-only comparison of matched explore25 scale jobs. Python 3.9+."""
import argparse
import csv
from hashlib import sha256
from itertools import combinations
import json
from math import comb, fsum, isclose, isfinite
from pathlib import Path
import random
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("grpo", "gigpo", "v1", "zero", "weak", "decay", "progress", "guard")
SPECS = {"alf": ("alfworld/AlfredTWEnv", 134, 134, 50),
         "shop": ("Webshop", 500, 100, 15), "soko": ("Sokoban", 128, 128, 15)}
UPSTREAM = "20bd331bdbc9026a5668e11362178e10ab7400c8"
UPSTREAM_TREE = "d30b5b56ab0de1352b52de79f7faaa16cdf39871c0b59876700133c97d2c9298"
MODEL_MANIFEST = "682f56e6e347a8c3737c5dcb57f04366abb427dd52d37ccf77f3afe62f2a4198"
SPLIT = "06538e35cd01b2df5822584cdab7c838dfebea292cecfb6d5ac0c7b4670a1126"
ALF = {"train":"342defbc46cf1380d6c5ddcd6dde3dacb8f88c24a34b5ca04be059c362f9a8d8",
       "valid_unseen":"35a6770c01d237d2247fb58b107a666ffe31ff48d1941a63851ce469ad1bafc8"}
# Only per-process paths, trainer labels and the estimator may differ.
IGNORE = {"trainer.experiment_name", "trainer.default_local_dir", "hydra.run.dir",
          "ray_init._temp_dir", "ray_init.dashboard_port", "data.train_files",
          "data.val_files", "algorithm.adv_estimator"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(path):
    with path.open("rb") as stream:
        for i,line in enumerate(stream, 1):
            require(line.endswith(b"\n"), f"{path.name} 第 {i} 行未写完")
            yield json.loads(line)


def split_ids(path, env, meta):
    if env == "soko":
        raw = (path / "split.json").read_bytes()
        require(sha256(raw).hexdigest() == meta["split_sha256"] == SPLIT, "棋盘清单不一致")
        d = json.loads(raw)
        return tuple([key for _,key in d[k]] for k in ("train","test"))
    if env == "shop":
        return [str(i) for i in range(1500,12087)], [str(i) for i in range(500)]
    ids = []
    for name, digest in ALF.items():
        raw = (ROOT / "results" / f"alfworld_{name}.jsonl").read_bytes()
        require(sha256(raw).hexdigest() == digest, "ALFWorld 清单不匹配")
        paths = (f"/tmp/va23alf/json_2.1.1/{name}/" + json.loads(s)["id"] for s in raw.splitlines())
        ids.append([sha256(p.encode()).hexdigest()[:16] for p in paths])
    return ids


def protocol(path, env, arm, through):
    meta = json.loads((path / "run.json").read_bytes())
    goal = meta["steps"]
    require(type(goal) is int and goal > 0 and goal % 10 == 0, "计划步数异常")
    require((meta["domain"], meta["arm"], meta["seed"]) == (env,arm,43), "作业名、环境或种子不一致")
    require(meta["upstream"] == UPSTREAM and meta["upstream_tree"] == UPSTREAM_TREE
            and meta["model_sha256"] == MODEL_MANIFEST, "上游框架或基座不匹配")
    sources = meta["sources"]
    require(isinstance(sources,dict) and {"official23/run.sh","explore25/scale.py","explore25/credit25.py"} <= sources.keys()
            and all(len(x)==64 and all(c in "0123456789abcdef" for c in x) for x in sources.values()),
            "源码指纹缺失或格式错误")
    require(meta["eval_size"] == SPECS[env][1] and (env!="soko" or goal<=60), "评测规模或训练预算越界")
    require(env == "soko" or arm not in ("progress","guard"), "该方法仅用于 Sokoban")
    if through is None:
        require((path/"COMPLETE").is_file() and (path/"exitcode").read_text().strip()=="0", "作业尚未正常完成")
    else:
        require(0 < through <= goal and through % 10 == 0, "--through 必须为预算内的固定评测步")
    if arm not in ("grpo","gigpo"):
        require(json.loads((path/"credit.json").read_bytes())["arm"] == arm, "过程项标签不一致")
    else:
        require(not (path/"credit.json").exists(), "基线含过程项配置")
    lines = (path/"args.txt").read_text().splitlines()
    cfg = dict(s.lstrip("+").split("=",1) for s in lines)
    require(len(lines) == len(cfg), "存在重复参数")
    name, _, width, turns = SPECS[env]
    required = {"env.env_name": name, "env.max_steps":turns, "env.seed":43, "data.seed":43,
                "actor_rollout_ref.rollout.seed":43, "trainer.total_training_steps":goal,
                "trainer.test_freq":10, "data.train_batch_size":16, "data.val_batch_size":width,
                "env.rollout.n":8, "actor_rollout_ref.rollout.val_kwargs.do_sample":False,
                "actor_rollout_ref.rollout.val_kwargs.temperature":0,
                "actor_rollout_ref.rollout.val_kwargs.n":1, "trainer.val_before_train":False,
                "algorithm.filter_groups.enable":False, "trainer.resume_mode":"disable",
                "algorithm.adv_estimator":"gigpo" if arm=="gigpo" else "grpo"}
    for k,v in required.items():
        require(cfg.get(k) == str(v), f"实际训练参数不符合约定，{k}")
    return meta, {k:v for k,v in cfg.items() if k not in IGNORE}


def batch(events, env, evaluating, width):
    row = next(events, None)
    require(row is not None and row["validation"] is evaluating, "缺少批次或评测时点错位")
    fields = ["ids","wins","scores","lengths","rewards","valid"]
    if env == "soko":
        fields.append("moves")
    require(all(isinstance(row[k], list) and len(row[k]) == width for k in fields), "样本数不齐")
    for i, (w,s,n,r,v) in enumerate(zip(*(row[k] for k in fields[1:6]))):
        require(w in (0,1) and isfinite(r) and 0 <= s <= 1 and 1 <= n <= SPECS[env][3]
                and int(n)==n and 0 <= v <= n and int(v)==v, "动作、成败或回报越界")
        if env == "soko":
            moves = row["moves"][i]
            require(len(moves) == n and all(type(a) is int and 0 <= a <= 4 for a in moves), "棋盘动作记录不完整")
        else:
            require(w == (s==1) and r == 10*w and (env=="shop" or s==w), "原生得分与成败不一致")
    return row


def load(path, env, arm, through):
    meta, cfg = protocol(path, env, arm, through)
    stop = through or meta["steps"]
    train_ids, test_ids = split_ids(path, env, meta)
    n, width = SPECS[env][1:3]
    pool = set(train_ids)
    require(len(set(test_ids)) == len(test_ids) == n and pool.isdisjoint(test_ids), "测试清单异常")
    if through is None:
        audit = next(records(path/"parameter_check.jsonl"), None)
        require(audit and all(0<audit[k] and isfinite(audit[k]) for k in ("delta_l2","grad_norm")), "缺少参数更新证据")
    logs, events = records(path/"training.jsonl"), records(path/"episodes.jsonl")
    ids, points, wins = [], [], []
    base = arm in ("grpo","gigpo")
    updates = nonzero = actions = changed = gained = uniform = 0
    for step in range(1,stop+1):
        item = next(logs,None)
        require(item and item["step"] == step, f"第 {step} 步缺失或乱序")
        m = item["metrics"]
        require(m["sample/sampled_episodes"] == 128 and m["sample/sampled_groups"] == m["sample/kept_groups"] == 16
                and m["sample/num_gen_batches"] == 1, "训练交互预算不一致")
        tr = batch(events,env,False,128)
        keys = tr["ids"][::8]
        require(len(set(keys))==16 and set(keys)<=pool and tr["ids"] == [x for x in keys for _ in range(8)],
                "训练任务越界或 16×8 分组不符")
        ids.extend(keys)
        total = sum(tr["lengths"])
        require(total == m["sample/sampled_decisions"] == m["sample/kept_decisions"], "训练动作数不一致")
        actions += int(total)
        u,g = m["training/optimizer_steps"],m["training/nonzero_gradient_steps"]
        require(0 <= g <= u and int(u)==u and int(g)==g, "优化步数异常")
        updates += int(u)
        nonzero += int(g)
        if base:
            require("state/decisions" not in m, "基线有过程优势记录")
        else:
            c,h,b = m["state/changed"], m["state/changed_uniform"], m["state/gained_signal"]
            goal = meta["steps"]
            weight = {"weak":.125, "decay":.5*(goal-step)/(goal-1)}.get(arm,.5)
            require(isclose(m["state/weight"],weight,abs_tol=1e-7), "过程权重或退火计划错误")
            require(m["state/decisions"]==total and all(x==int(x) for x in (h,c,b)) and 0<=h<=c<=total and 0<=b<=c
                    and abs(m["state/token_sum"])<.01, "过程项覆盖或零和检查失败")
            changed += int(c)
            gained += int(b)
            uniform += int(h)
        require(("val/success_rate" in m) == (step % 10 == 0), "训练器评测时点错误")
        if step%10:
            continue
        val = [batch(events,env,True,width) for _ in range(n//width)]
        require([k for b in val for k in b["ids"]] == test_ids, "固定评测 ID 或顺序不符")
        w = [int(x) for b in val for x in b["wins"]]
        require(isclose(sum(w)/n,m["val/success_rate"],abs_tol=1e-6) and nonzero>0,"评测不一致或未更新参数")
        score = ""
        if env=="shop":
            score = fsum(x for b in val for x in b["scores"])/n
            require(isclose(score,m["val/webshop_task_score (not success_rate)"],abs_tol=1e-6), "WebShop 均分错误")
            score *= 100
        wins.append(w)
        points.append(dict(env=env, seed=43, arm=arm, step=step, episodes=step*128,
                           unique_train=len(set(ids)), n=n, wins=sum(w), success_pct=sum(w)*100/n,
                           shop_score=score, optimizer_steps=updates, train_actions=actions,
                           adjusted_pct="" if base else 100*changed/actions,
                           gained_pct="" if base else 100*gained/actions,
                           adjusted_uniform="" if base else uniform))
    if through is None:
        require(next(logs,None) is None and next(events,None) is None, "完成后存在多余记录")
    if env=="soko":
        require(ids == train_ids[:len(ids)], "训练棋盘顺序不符")
    return dict(cfg=cfg, train=ids, test=test_ids, points=points, wins=wins, meta=meta)


def area(y):
    # Equal spacing of 1,280 trajectories. Each outcome is a binary task score.
    return 100*(sum(y)-(y[0]+y[-1])/2)/(len(y)-1) if len(y)>1 else None


def interval(diff):
    # Resample task-wise differences, preserving all method and step pairings.
    rng = random.Random(43)
    n = len(diff)
    draws = sorted(sum(rng.choices(diff,k=n))/n for _ in range(2000))
    return draws[49], draws[1949]


def contrast(a,b):
    diff = [100*(x-y) for x,y in zip(a[-1],b[-1])]
    g,l = diff.count(100),diff.count(-100)
    p = min(1., 2*sum(comb(g+l,i) for i in range(min(g,l)+1))/2**(g+l))
    row = dict(delta_pp=mean(diff), candidate_only=g, reference_only=l, p_exact=p)
    row["lo95"],row["hi95"] = interval(diff)
    if len(a)>1:
        auc_diff = [area(u)-area(v) for u,v in zip(zip(*a),zip(*b))]
        row["delta_nauc_pp"] = mean(auc_diff)
        row["nauc_lo95"],row["nauc_hi95"] = interval(auc_diff)
    else:
        row.update(delta_nauc_pp="",nauc_lo95="",nauc_hi95="")
    return row


def write_csv(path, rows):
    with path.open("x",encoding="utf-8-sig",newline="") as stream:
        out = csv.DictWriter(stream,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def compare(env, runs, out, through=None):
    require(len(runs)>=2, "至少需要两个不同方法")
    require(len({p.resolve() for p in runs.values()})==len(runs), "同一目录被重复使用")
    by_arm = {}
    for arm,path in runs.items():
        require(arm in ARMS, f"未知方法 {arm}")
        try:
            row = load(path,env,arm,through)
        except (KeyError,ValueError,TypeError,OSError,OverflowError) as e:
            raise ValueError(f"{arm} {path} 核验失败，{e}") from e
        if by_arm:
            first = next(iter(by_arm.values()))
            require(first["meta"]["sources"] == row["meta"]["sources"], f"{arm} 的源码指纹不匹配")
            for key in ("cfg","train","test"):
                require(first[key] == row[key], f"{arm} 的 {key} 与首组不匹配")
        by_arm[arm] = row
    rows, pairs, curves = [], [], []
    for arm,r in by_arm.items():
        curves += r["points"]
        last = r["points"][-1]
        sr = [p["success_pct"] for p in r["points"]]
        auc = mean(area(x) for x in zip(*r["wins"])) if len(sr)>1 else ""
        rows.append(dict(**last,nauc=auc,last3=mean(sr[-3:]) if len(sr)>=3 else ""))
    for ref,arm in combinations(by_arm,2):
        pairs.append(dict(env=env,seed=43,step=last["step"],candidate=arm,reference=ref,
                          **contrast(by_arm[arm]["wins"],by_arm[ref]["wins"])))
    title = "共同前缀" if through else "固定终点"
    md = [f"# {SPECS[env][0]} · {title} · 种子 43", "",
          f"第 {last['step']} 步，每组 {last['episodes']:,} 条训练轨迹，固定评测 {last['n']} 题。", "",
          "| 方法 | 成功数 | 成功率 % | nAUC | 末三次均值 % | 调整动作 % | 新增信号 % |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    if env=="shop":
        md[-2] += " 原生均分 ×100 |"
        md[-1] += "---:|"
    for r in rows:
        cells = []
        for key in ("success_pct","nauc","last3","adjusted_pct","gained_pct"):
            v = r[key]
            cell = "—" if v=="" else f"{v:.2f}"
            if v!="" and key in ("success_pct","nauc","last3") and v==max(x[key] for x in rows):
                cell = "**"+cell+"**"
            cells.append(cell)
        if env=="shop":
            cells.append(f"{r['shop_score']:.2f}")
        md.append(f"| {r['arm']} | {r['wins']} | "+" | ".join(cells)+" |")
    md += ["","| 候选 − 对照 | 成功率差（百分点） | 95% 区间 | 双侧 p | nAUC 差（百分点） | 95% 区间 |","|---|---:|---:|---:|---:|---:|"]
    for r in pairs:
        delta = "—" if r["delta_nauc_pp"]=="" else f"{r['delta_nauc_pp']:+.2f}"
        ci = "—" if r["nauc_lo95"]=="" else f"[{r['nauc_lo95']:.2f}, {r['nauc_hi95']:.2f}]"
        md.append(f"| {r['candidate']} − {r['reference']} | {r['delta_pp']:+.2f} | "
                  f"[{r['lo95']:.2f}, {r['hi95']:.2f}] | {r['p_exact']:.4g} | {delta} | {ci} |")
    md += ["","nAUC 为从第 10 步起按轨迹数积分后除以跨度的平均成功率，单位为 %。缺少测点时留空。",
           "区间来自 2,000 次逐题配对重采样，p 为未校正多重比较的精确 McNemar 检验。单种子无法估计跨种子波动。",
           "表中数据由已有日志复算，未重新推理或回放环境。调整动作及新增信号比例只说明信号覆盖，不代表动作正确。"]
    if env=="shop":
        md += ["WebShop 按任务 ID 划分，相同指令文本可能对应不同 ID。"]
    for r in rows:
        if r["adjusted_pct"]==0:
            md += [f"注意，{r['arm']} 的过程项从未改变训练动作的优势，请检查该条件是否产生了有效干预。"]
    if through:
        md += ["仅核对此前缀的已记录步，后续步、作业退出状态和最终保存点不在本次核验范围内。"]
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"curve.csv",curves)
    write_csv(out/"matched.csv",rows)
    write_csv(out/"paired.csv",pairs)
    audit = dict(env=env, seed=43, mode=title, stop=last["step"],
                 upstream=UPSTREAM, upstream_tree=UPSTREAM_TREE, model_sha256=MODEL_MANIFEST, planned_steps=first["meta"]["steps"],
                 sources=first["meta"]["sources"], matched_args=first["cfg"],
                 train_sha256=sha256(json.dumps(first["train"]).encode()).hexdigest(),
                 test_sha256=sha256(json.dumps(first["test"]).encode()).hexdigest(),
                 runs={a:p.name for a,p in runs.items()})
    (out/"audit.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False)+"\n")
    (out/"REPORT.md").write_text("\n".join(md)+"\n",encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env",choices=SPECS,required=True)
    ap.add_argument("--run",action="append",metavar="ARM=DIR",required=True)
    ap.add_argument("--through",type=int,help="use this common evaluation prefix only")
    ap.add_argument("--out",type=Path,required=True,help="a new directory")
    args = ap.parse_args()
    try:
        runs = {}
        for arg in args.run:
            arm, directory = arg.split("=",1)
            require(directory and arm not in runs, "方法名重复或路径为空")
            runs[arm] = Path(directory)
        compare(args.env,runs,args.out,args.through)
        print(args.out/"REPORT.md")
    except (ValueError,OSError,TypeError,KeyError,OverflowError) as exc:
        ap.error(str(exc))
