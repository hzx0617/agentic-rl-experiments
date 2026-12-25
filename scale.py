"""Isolated seed-43 training entry for verl-agent 20bd331b. No training on --dry-run."""
import argparse
from contextlib import ExitStack
import difflib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
from string import Template
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "official23"
CACHE = Path("/tmp/va23")
MODEL_HASHES = ROOT / "results/official23/model.sha256"
SPLIT = ROOT / "results/official23/long24_soko/split.json"
UPSTREAM = "20bd331bdbc9026a5668e11362178e10ab7400c8"
UPSTREAM_TREE = "d30b5b56ab0de1352b52de79f7faaa16cdf39871c0b59876700133c97d2c9298"
BASELINES = ("grpo", "gigpo")
BOARD_ARMS = ("progress", "guard")
ARMS = BASELINES + ("v1", "zero", "weak", "decay") + BOARD_ARMS
# name, GPU count, steps, max actions, context, eval batch, eval size, PPO mini, group normalization
SPECS = {
    "alf": ("alfworld/AlfredTWEnv", 2, 40, 50, 2048, 134, 134, 256, "mean_std_norm"),
    "shop": ("Webshop", 2, 80, 15, 4096, 100, 500, 64, "mean_norm"),
    "soko": ("Sokoban", 1, 60, 15, 2048, 128, 128, 64, "mean_norm"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_upstream(path):
    # Compare Python and YAML sources with both the original git checkout
    # and the pinned 404-file tree on the experimental host.
    files = sorted(f for d in ("verl", "gigpo", "agent_system") for f in (path/d).rglob("*")
                   if f.suffix in {".py", ".yml", ".yaml"})
    tree = "".join(f"{f.relative_to(path)} {digest(f)}\n" for f in files)
    if hashlib.sha256(tree.encode()).hexdigest() != UPSTREAM_TREE:
        raise RuntimeError(f"Unexpected verl-agent files in {path}, expected {UPSTREAM}")


def plan(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", required=True, choices=SPECS)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--tag", required=True, help="new experiment tag, [a-z][a-z0-9-]{0,23}")
    ap.add_argument("--gpus", required=True, help="physical IDs, e.g. 0,1 or 5")
    ap.add_argument("--seed", type=int, default=43, choices=[43], help="pinned training seed")
    ap.add_argument("--steps", type=int, help="multiple of 10. Defaults: alf 40, shop 80, soko 60")
    ap.add_argument("--port", type=int, help="Ray dashboard port, default 23500 + first GPU")
    ap.add_argument("--model", type=Path, default=Path("/tmp/qa_multi_1211_model"))
    ap.add_argument("--dry-run", action="store_true", help="print the plan only; no GPU access or writes")
    a = ap.parse_args(argv)
    name, ng, default, horizon, prompt, val, size, mini, norm = SPECS[a.domain]
    if a.arm in BOARD_ARMS and a.domain != "soko":
        ap.error("progress and guard require Sokoban")
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,23}", a.tag):
        ap.error("invalid tag")
    if not re.fullmatch(r"[0-9]+(,[0-9]+)*", a.gpus):
        ap.error("provide comma-separated physical GPU indices")
    cards = [int(x) for x in a.gpus.split(",")]
    if len(cards) != ng or len(set(cards)) != ng or max(cards) >= 64:
        ap.error(f"{a.domain} requires {ng} distinct GPU(s)")
    steps = default if a.steps is None else a.steps
    if steps < 10 or steps % 10 or (a.domain == "soko" and steps > 60):
        ap.error("use positive multiples of 10; the fixed Sokoban split ends at 60")
    port = 23500 + cards[0] if a.port is None else a.port
    if not 1024 <= port <= 65535:
        ap.error("invalid port")
    if not a.model.is_absolute() or not all(re.fullmatch(r"[/a-zA-Z0-9_.-]+", str(p)) for p in (ROOT, a.model)):
        ap.error("provide absolute Hydra-compatible project and model paths")
    run = f"{a.tag}_{a.domain}_{a.arm}_43"
    out, work = ROOT / "results/explore25" / run, CACHE / ("v_ex25_" + run)
    rt = f"/tmp/r25_{port}_{hashlib.sha256(run.encode()).hexdigest()[:10]}"
    # Resolve the pinned Bash argument array with Python. Never source the launcher.
    recipe = BASE / "run.sh"
    assert digest(recipe) == "63571ef2536a8468ce23e1f0ed8e80996632ffb5c2cf90d0ec8b1b4609ac82a6"
    assert digest(MODEL_HASHES) == "682f56e6e347a8c3737c5dcb57f04366abb427dd52d37ccf77f3afe62f2a4198"
    array = recipe.read_text().split("\nargs=(\n")[1].split("\n)\n")[0]
    variables = dict(adv="gigpo" if a.arm=="gigpo" else "grpo", filter=False, clip=0.2,
                     norm=norm, VA_CODE=work, VA_RUN=out, batch=16, val=val, prompt=prompt,
                     resp=256, seed=43, model=a.model, mini=mini, micro=4, name=name,
                     max=horizon, group=8, id=run, ng=ng, save=10, freq=10, steps=steps,
                     ckpt=out/"checkpoints", rt=rt, port=port)
    overrides = [Template(x).substitute(variables).split("=", 1) for x in shlex.split(array)]
    args = dict(overrides)
    assert len(args) == len(overrides) and args["trainer.resume_mode"] == "disable"
    if a.domain == "soko":
        assert digest(SPLIT) == "06538e35cd01b2df5822584cdab7c838dfebea292cecfb6d5ac0c7b4670a1126"
        args.update({"env.sokoban.mode":"tiny_rgb_array", "env.sokoban.dim_room":"[6,6]",
                     "env.sokoban.num_boxes":"1", "env.sokoban.search_depth":"30",
                     "actor_rollout_ref.rollout.gpu_memory_utilization":"0.36",
                     "ray_init.num_cpus":"8", "+ray_init.object_store_memory":"4294967296"})
    sources = list(BASE.rglob("*.py")) + [recipe, HERE/"scale.py", HERE/"scale.sh", HERE/"credit25.py"]
    metadata = dict(domain=a.domain, arm=a.arm, seed=43, steps=steps, tag=a.tag, run_id=run,
                    gpus=cards, port=port, eval_size=size, root=str(ROOT), output=str(out),
                    work=str(work), upstream=UPSTREAM, upstream_tree=UPSTREAM_TREE,
                    model_sha256=digest(MODEL_HASHES),
                    split_sha256=digest(SPLIT) if a.domain=="soko" else None,
                    sources={str(f.relative_to(ROOT)):digest(f) for f in sorted(sources)})
    return a.dry_run, metadata, args


def patch_runtime(meta, work, out):
    """Run only after the shared setup has prepared this run's private copy."""
    arm, domain = meta["arm"], meta["domain"]
    assert work.name == "v_ex25_" + out.name and out.name == meta["run_id"]
    shutil.copy2(BASE/"va_record.py", work)
    if domain == "soko":
        # Reuse exactly the original env, move recorder, first-board dedup and V1
        # patch. Omit the legacy tail that requires an earlier r1_shop directory.
        path = BASE / "soko24_setup.py"
        assert digest(path) == "6726acf93c7fd3a01c4b9f3efecf64b3aad2daba7ff13756a5365d7c78e00db0"
        src = path.read_text().split("\nref='r1_shop_'")[0]
        src = src.replace("arm=sys.argv[1]", "arm=legacy_arm")
        src = src.replace("work.name=='v_'+out.name", "work.name=='v_ex25_'+out.name")
        src = src.replace("out.name.startswith('sc24')", "out.name==expected_id")
        ns = {"__file__":str(path), "__name__":"soko_setup25", "expected_id":out.name,
              "legacy_arm":arm if arm in BASELINES else "state"}
        exec(compile(src, str(path), "exec"), ns)
        shutil.copy2(SPLIT, out/"split.json")
    elif arm not in BASELINES:
        sys.path.insert(0, str(BASE))
        from state_patch import patch
        patch(work, out, domain, "state")
    if arm in BASELINES:
        return
    changes = []
    def revise(rel, fn):
        f = work / rel
        before = f.read_text()
        after = fn(before)
        assert before != after
        compile(after, rel, "exec")
        changes.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                            "v1/"+rel, "explore25/"+rel))
        f.write_text(after)
    def inject(src):
        old = 'state_metrics=state_credit.adjust(batch, "state")'
        assert src.count(old) == 1
        return src.replace(old, f'import credit25\n                    state_metrics=credit25.adjust(batch, "{arm}", self.global_steps)')
    revise("verl/trainer/ppo/ray_trainer.py", inject)
    if arm in BOARD_ARMS:
        revise("state_soko.py", lambda src: src + "\nv1_transition = transition\n"
               + f"from credit25 import {arm}_transition as transition\n")
    shutil.copy2(HERE/"credit25.py", work)
    manifest = json.loads((out/"credit.json").read_text())
    manifest["arm"] = arm
    for name in [*manifest["sha256"], "credit25.py"]:
        shutil.copy2(work/name, out/name)
        manifest["sha256"][name] = digest(work/name)
    (out/"credit.json").write_text(json.dumps(manifest, indent=2)+"\n")
    (out/"explore25.diff").write_text("".join(changes))


def gpu_free(cards):
    for card in cards:
        def query(spec):
            return subprocess.check_output(["nvidia-smi", "-i", str(card), "--query-"+spec,
                                             "--format=csv,noheader,nounits"], text=True, timeout=20).strip()
        if query("compute-apps=pid") or int(query("gpu=memory.used")) >= 512:
            raise RuntimeError(f"GPU {card} is busy. No training started.")


def environment(meta, out, work):
    domain = meta["domain"]
    dep = {"soko":"/tmp/va24soko/deps", "alf":"/tmp/va23alf/deps", "shop":str(BASE/"shop")}[domain]
    if not Path(dep).is_dir():
        raise FileNotFoundError(dep)
    if domain=="alf" and not all(Path("/tmp/va23alf/json_2.1.1",s).is_dir() for s in ("train","valid_unseen")):
        raise FileNotFoundError("Stage ALFWorld using official23/alf/bootstrap.sh")
    if domain=="shop" and not all(Path(f"/tmp/va23shop/server{i}.sock").is_socket() for i in range(8)):
        raise RuntimeError("WebShop needs 8 running socket services")
    cards = ",".join(map(str,meta["gpus"]))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=cards, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               VA_RUN=str(out), VA_CODE=str(work),
               VA_ENV=domain, PYTHONPATH=f"{work}:{dep}:{BASE}", PYTHONHASHSEED="43",
               SOKO_MANIFEST=str(out/"split.json"), ALFWORLD_DATA="/tmp/va23alf",
               CREDIT25_STEPS=str(meta["steps"]), CREDIT25_DOMAIN=domain, SHOP23_SHARDS="8",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               RAYON_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", MPLBACKEND="Agg",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               WANDB_MODE="disabled", HYDRA_FULL_ERROR="1", RAY_USAGE_STATS_ENABLED="0",
               VLLM_NO_USAGE_STATS="1", VLLM_USE_V1="0", VLLM_ATTENTION_BACKEND="XFORMERS",
               VLLM_ALLOW_RUNTIME_LORA_UPDATING="true", VLLM_LOGGING_LEVEL="WARNING",
               RAY_DEDUP_LOGS="1", RAY_DISABLE_DOCKER_CPU_WARNING="1", NCCL_DEBUG="WARN",
               NCCL_IB_DISABLE="1")
    for k in ("RAY_ADDRESS","PYTORCH_CUDA_ALLOC_CONF","SHOP23_DEDUP","PYTHONOPTIMIZE"):
        env.pop(k,None)
    return env


def train(meta, args):
    out, work = Path(meta["output"]), Path(meta["work"])
    env = environment(meta, out, work)
    if any(p.exists() for p in (out,work,Path(args["+ray_init._temp_dir"]))):
        raise FileExistsError("Run or working directory exists. Choose a fresh --tag.")
    check_upstream(CACHE/"upstream")
    model = Path(args["actor_rollout_ref.model.path"])
    if not (model/"model.safetensors.index.json").is_file():
        raise FileNotFoundError(f"Missing model index in {model}")
    with ExitStack() as locks:
        for name in [f"exp24-card{x}" for x in sorted(meta["gpus"])] + [f"ex25-port{meta['port']}"]:
            fd = locks.enter_context((CACHE/(name+".lock")).open("a"))
            fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
        with socket.socket() as s:
            s.bind(("0.0.0.0",meta["port"]))
        gpu_free(meta["gpus"])
        out.mkdir(parents=True, exist_ok=False)
        print(f"Logs: {out/'console.log'}", flush=True)
        (out/"run.json").write_text(json.dumps(meta, indent=2)+"\n")
        (out/"driver.pid").write_text(str(os.getpid())+"\n")
        (out/"devices").write_text(env["CUDA_VISIBLE_DEVICES"]+"\n")
        opts = [f"{k}={v}" for k,v in args.items()]
        (out/"args.txt").write_text("\n".join(opts)+"\n")
        rc = 1
        try:
            with (out/"console.log").open("x") as log:
                def run(cmd, cwd=ROOT):
                    subprocess.run(cmd, env=env, cwd=cwd, check=True, stdout=log, stderr=subprocess.STDOUT)
                run(["sha256sum","--check",str(MODEL_HASHES)],model)
                run([sys.executable,"-Bu",str(BASE/"setup.py"),"16",str(meta["eval_size"])])
                os.environ.update({k:v for k,v in env.items() if k in ("VA_ENV","VA_RUN","VA_CODE")})
                patch_runtime(meta, work, out)
                gpu_free(meta["gpus"])
                run([sys.executable,"-Bu","-m","verl.trainer.main_ppo",*opts],work)
            stats = (out/"training.jsonl").read_text().splitlines()
            assert [json.loads(x)["step"] for x in stats] == list(range(1,meta["steps"]+1))
            assert "val/success_rate" in json.loads(stats[-1])["metrics"]
            assert json.loads((out/"parameter_check.jsonl").read_text().splitlines()[0])["delta_l2"] > 0
            (out/"COMPLETE").touch(exist_ok=False)
            rc = 0
        finally:
            (out/"exitcode").write_text(str(rc)+"\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    dry, metadata, args = plan()
    if dry:
        print(json.dumps({"run":metadata, "args":args},indent=2))
    else:
        train(metadata,args)
