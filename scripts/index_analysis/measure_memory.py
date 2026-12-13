"""Measure only loaded indexes in fresh CPU processes, excluding loader imports."""
import argparse
import csv
import statistics
import subprocess
import importlib.machinery
import ctypes
import gc
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


class Mallinfo2(ctypes.Structure):
    _fields_ = [(n, ctypes.c_size_t) for n in
                ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]


def probe(job_path):
    job = json.loads(Path(job_path).read_text())
    result = {"job": job, "success": False, "pid": os.getpid(), "python": sys.version}
    output = Path(job["output"])
    if output.exists():
        raise FileExistsError(output)
    libc = ctypes.CDLL("libc.so.6")
    libc.mallinfo2.restype = Mallinfo2
    libc.malloc_trim.argtypes = [ctypes.c_size_t]
    process = psutil.Process()
    try:
        # Import actual loader/classes before taking the baseline.
        if job["loader"] == "cpp":
            spec = importlib.util.spec_from_file_location("_gsamd_core", Path(job["core"]))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            def load():
                return module.StaticSAMCore.load(str(ROOT / job["path"]), job.get("map_type", ""), job.get("threshold", 1))
        elif job["loader"] == "python_sam":
            from model.samd.sam.utils import load_sam
            def load():
                return load_sam(str(ROOT / job["path"]))
        elif job["loader"] == "cacheback":
            from model.cacheback.lru_cache import TwoLevelLRUCache
            def load():
                return TwoLevelLRUCache.load_from_file(str(ROOT / job["path"]), frozen=False)
        elif job["loader"] == "rest":
            import draftretriever
            def load():
                return draftretriever.Reader(index_file_path=str(ROOT / job["path"]))
        else:
            raise ValueError(job["loader"])

        def snapshot():
            mem = process.memory_full_info()
            heap = libc.mallinfo2()
            return {"rss": mem.rss, "uss": mem.uss, "pss": mem.pss, "vms": mem.vms,
                    "glibc_live": heap.uordblks + heap.hblkhd, "glibc_free_arena": heap.fordblks}

        gc.collect()
        libc.malloc_trim(0)
        before = snapshot()
        started = time.monotonic()
        index = load()
        load_seconds = time.monotonic() - started
        gc.collect()
        loaded = snapshot()
        libc.malloc_trim(0)
        trimmed = snapshot()
        result.update(before=before, loaded=loaded, trimmed=trimmed, load_seconds=load_seconds,
                      loaded_delta={k: loaded[k] - before[k] for k in before},
                      trimmed_delta={k: trimmed[k] - before[k] for k in before},
                      peak_rss_including_load=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        if job["loader"] == "cpp":
            result.update(states_including_root=index.state_count(), use_gsam=index.use_gsam,
                          map_type=index.map_type, threshold=index.lazy_threshold,
                          state_and_transition_estimate_bytes=index.transition_memory_usage())
            assert not job["map_type"] or result["map_type"] == job["map_type"]
            assert not job["map_type"].startswith("lazy") or result["threshold"] == job["threshold"]
            if "expected_states" in job:
                assert result["states_including_root"] == job["expected_states"]
        elif job["loader"] == "python_sam":
            result.update(states_including_root=len(index.states), input_tokens=len(index.input_ids))
        elif job["loader"] == "cacheback":
            result.update(leader_count=len(index), leader_capacity=index._leader_capacity,
                          follower_capacity=index._follower_capacity, leader_len=index._leader_len, follower_len=index._follower_len)
        if "torch" in sys.modules:
            assert not sys.modules["torch"].cuda.is_initialized()
        result["cuda_initialized"] = False
        result["success"] = True
        print(json.dumps({"id": job["id"], "repeat": job["repeat"],
                          "index_RSS_GB": result["trimmed_delta"]["rss"] / 1e9,
                          "load_seconds": load_seconds}), flush=True)
    except BaseException:
        result["error"] = traceback.format_exc()
        raise
    finally:
        output.write_text(json.dumps(result, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("indexes", nargs="*", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--core", type=Path)
    parser.add_argument("--loader", choices=("cpp", "python_sam", "rest", "cacheback"), default="cpp")
    parser.add_argument("--map-type", choices=("unordered", "int32", "lazy", "lazy_int32"), default="lazy_int32")
    parser.add_argument("--threshold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--job", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.job:
        probe(args.job)
        return
    if not args.indexes or not args.output or args.repeats < 1:
        parser.error("provide indexes, --output, and a positive --repeats")
    paths = [p.expanduser().resolve(strict=True) for p in args.indexes]
    core = args.core
    if args.loader == "cpp":
        if core is None:
            core = next((ROOT / "model/gsamd" / ("_gsamd_core" + suffix)
                         for suffix in importlib.machinery.EXTENSION_SUFFIXES
                         if (ROOT / "model/gsamd" / ("_gsamd_core" + suffix)).is_file()), None)
        if core is None:
            parser.error("build the C++ extension for this Python or pass --core")
        core = core.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "raw").mkdir()
    (output / "jobs").mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    rows, configs = [], []
    for number, path in enumerate(paths):
        identifier = f"{number:02d}_{path.stem}"
        samples = []
        for repeat in range(1, args.repeats + 1):
            result_path = output / "raw" / f"{identifier}.r{repeat}.json"
            job = dict(id=identifier, repeat=repeat, loader=args.loader, path=str(path),
                       core=str(core) if core else None, map_type=args.map_type,
                       threshold=args.threshold, output=str(result_path))
            configs.append(job)
            job_path = output / "jobs" / f"{identifier}.r{repeat}.json"
            job_path.write_text(json.dumps(job, indent=2)+"\n")
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--job", str(job_path)],
                           env=env, cwd=ROOT, check=True)
            samples.append(json.loads(result_path.read_text()))
        row = dict(index=str(path), loader=args.loader, repeats=args.repeats)
        if args.loader == "cpp":
            row.update(states_excluding_root=samples[0]["states_including_root"]-1,
                       map_type=samples[0]["map_type"], threshold=samples[0]["threshold"])
        for metric, section, key in (("index_rss", "trimmed_delta", "rss"),
                                     ("untrimmed_rss", "loaded_delta", "rss"),
                                     ("index_uss", "trimmed_delta", "uss")):
            values = [s[section][key] for s in samples]
            row[metric+"_bytes"] = statistics.mean(values)
            row[metric+"_std_bytes"] = statistics.stdev(values) if len(values)>1 else 0
        rows.append(row)
    (output / "configurations.json").write_text(json.dumps(configs, indent=2)+"\n")
    with (output / "summary.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
