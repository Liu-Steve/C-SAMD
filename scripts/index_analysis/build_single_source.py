#!/usr/bin/env python3
"""Build source-isolated SAM/GSAM files from the original tokenization cache.

Uses pyarrow and the project C++ core directly; no model weights are loaded.
Example (compile the extension for the active Python into /tmp first):
  python scripts/index_analysis/build_single_source.py --help
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("alpaca_cleaned", "python_code_instructions_18k_alpaca", "gsm8k")
CATEGORIES = ("all_contain_eos", "none_contain_eos", "mixed")


def read_arrow(path):
    with pa.memory_map(str(path), "r") as f:
        return ipc.open_stream(f).read_all()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def prepare(args):
    data = args.data_dir
    template = json.loads((data / "templates/vicuna.json").read_text())
    raw = [
        json.loads((data / "alpaca-cleaned/alpaca_data_cleaned.json").read_text()),
        pq.read_table(sorted((data / "python_code_instructions_18k_alpaca/data").glob("*.parquet"))).to_pylist(),
        pq.read_table(sorted((data / "gsm8k/main").glob("train-*.parquet"))).to_pylist(),
    ]
    dialogues = read_arrow(data / "sam_dialogues/data-00000-of-00001.arrow")
    cache = read_arrow(args.token_cache)
    if not dialogues.equals(cache.select(["prompt", "response"])):
        raise ValueError("token cache does not match original dialogues")
    sources = {}
    offset = 0
    for source, rows in zip(SOURCES, raw):
        for i, row in enumerate(rows):
            instruction = row["question"] if source == "gsm8k" else row["instruction"]
            context = "" if source == "gsm8k" else row["input"]
            prompt = (template["prompt_input"].format(instruction=instruction, input=context)
                      if context else template["prompt_no_input"].format(instruction=instruction))
            if prompt != dialogues["prompt"][offset + i].as_py():
                raise ValueError(f"source/order mismatch: {source} row {i}")
        tokens = cache["input_ids"].slice(offset, len(rows)).combine_chunks()
        sources[source] = {
            "offset": offset, "dialogues": len(rows),
            "dialogue_tokens": len(tokens.values),
            "eos_in_dialogue_tokens": pc.sum(pc.equal(tokens.values, 2)).as_py(),
        }
        offset += len(rows)
    if offset != dialogues.num_rows:
        raise ValueError("source row counts do not cover the merged dataset")
    manifest = {
        "token_cache": str(args.token_cache), "dialogue_data": str(data / "sam_dialogues"),
        "source_prompt_order_verified": True, "cache_dialogues_verified": True,
        "sources": sources,
        "config": {"eos_token_id": 2, "vocabulary_size": 32000,
                   "n_predicts": 40, "alpha": 4.0, "K": 8,
                   "map_type": "lazy_int32", "lazy_threshold": 1,
                   "append_all_vocabulary_singletons": True,
                   "append_eos_to_sam_sequences": True,
                   "append_eos_to_gsam_sequences": True},
    }
    for label, path in (("token_cache_sha256", args.token_cache), ("core_sha256", args.core)):
        with path.open("rb") as f:
            manifest[label] = hashlib.file_digest(f, "sha256").hexdigest()
    write_json(args.output / "manifest.json", manifest)
    return manifest


def worker(args):
    source, kind = args.worker
    manifest = json.loads((args.output / "manifest.json").read_text())
    details = manifest["sources"][source]
    cache = read_arrow(args.token_cache)
    tokens = cache["input_ids"].slice(details["offset"], details["dialogues"]).to_pylist()
    tokens.extend([i] for i in range(32000))
    for sequence in tokens:
        if not sequence or sequence[-1] != 2:
            sequence.append(2)
    spec = importlib.util.spec_from_file_location("_gsamd_core", args.core)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(f"Building {source}/{kind}: {details['dialogues']} dialogues, "
          f"{details['dialogue_tokens']} dialogue tokens + 32000 vocabulary singletons", flush=True)
    start = time.monotonic()
    core = module.StaticSAMCore(40, 4.0, 8, kind == "gsam", False, "lazy_int32", 1)
    core.add_batch_tokens(tokens, 2, False)  # Both kinds already have explicit EOS.
    print(f"Built {source}/{kind}: {core.state_count()} states; preparing top-k", flush=True)
    core.init_topk_next()
    path = args.output / f"static_data_{kind}_{source}.pb"
    temporary = path.with_suffix(".pb.tmp")
    core.save(str(temporary))
    temporary.replace(path)
    write_json(path.with_suffix(".build.json"), {
        "source": source, "kind": kind, "states_including_root": core.state_count(),
        "elapsed_seconds": time.monotonic() - start, "size_bytes": path.stat().st_size,
    })
    print(f"Saved {path.name}: {path.stat().st_size:,} bytes in {time.monotonic()-start:.1f}s", flush=True)


def reports(args, manifest, results):
    rows, comparisons = [], []
    for source in SOURCES:
        sam = results[source]["sam"]
        gsam = results[source]["gsam"]
        before, after = sam["total_states_excluding_root"], gsam["total_states_excluding_root"]
        comparison = {"source": source, "sam_states": before, "gsam_states": after,
                      "states_removed": before - after, "reduction_percent": 100 * (before-after) / before}
        for cat in CATEGORIES:
            comparison[cat + "_sam_minus_gsam"] = sam[cat]["count"] - gsam[cat]["count"]
        comparisons.append(comparison)
        for kind in ("sam", "gsam"):
            r = results[source][kind]
            row = {"source": source, "kind": kind, "dialogues": manifest["sources"][source]["dialogues"],
                   "total_states": r["total_states_excluding_root"]}
            for cat in CATEGORIES:
                row[cat + "_count"] = r[cat]["count"]
                row[cat + "_percent"] = r[cat]["percent"]
            rows.append(row)
    for name, data in (("eos_distribution.csv", rows), ("state_reduction.csv", comparisons)):
        with (args.output / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    report = {"root_excluded": True, "eos_token_id": 2, "results": results, "state_reduction": comparisons}
    write_json(args.output / "statistics.json", report)
    lines = ["# 单来源 SAM / GSAM 统计", "", "EOS token ID = 2；所有统计均排除根状态。", "",
             "| 来源 | 类型 | 状态数 | 全含 EOS | 全不含 EOS | 部分含 EOS |",
             "|---|---|---:|---:|---:|---:|"]
    for row in rows:
        cells = [row['source'], row['kind'].upper(), f"{row['total_states']:,}"]
        cells += [f"{row[cat+'_count']:,} ({row[cat+'_percent']:.6f}%)" for cat in CATEGORIES]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "| 来源 | SAM → GSAM 减少状态数 | 减少比例 |", "|---|---:|---:|"]
    for row in comparisons:
        lines.append(f"| {row['source']} | {row['states_removed']:,} | {row['reduction_percent']:.6f}% |")
    lines += ["", "每个来源均保留原有 prompt + 生成 response、分词结果和词表单 token 补全。",
              "普通 SAM 和 GSAM 均为每条输入补 EOS；包含词表单 token 输入。",
              "分布通过完整转移图计算，不使用 top-k 剪枝图。", ""]
    (args.output / "statistics.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--analyzer", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/sam_data")
    parser.add_argument("--token-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", nargs=2, metavar=("SOURCE", "KIND"))
    args = parser.parse_args()
    for name in ("core", "analyzer", "data_dir", "token_cache", "output"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.worker:
        worker(args)
        return
    if args.output.exists():
        raise FileExistsError("Choose a new output directory; historical results are never overwritten")
    args.output.mkdir(parents=True)
    manifest = prepare(args)
    results = {}
    for source in SOURCES:
        results[source] = {}
        for kind in ("sam", "gsam"):
            path = args.output / f"static_data_{kind}_{source}.pb"
            if not path.exists():
                subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--core", str(args.core),
                                "--analyzer", str(args.analyzer), "--token-cache", str(args.token_cache), "--output", str(args.output),
                                "--worker", source, kind], check=True)
            run = subprocess.run([str(args.analyzer), str(path), "2"], capture_output=True, text=True, check=True)
            print(run.stderr, end="", flush=True)
            r = json.loads(run.stdout)
            if r["use_gsam"] != (kind == "gsam"):
                raise ValueError(f"unexpected automaton kind: {path}")
            if sum(r[cat]["count"] for cat in CATEGORIES) != r["total_states_excluding_root"]:
                raise ValueError(f"category counts do not sum to total: {path}")
            build = json.loads(path.with_suffix(".build.json").read_text())
            if build["states_including_root"] != r["total_states_including_root"]:
                raise ValueError(f"serialized state count mismatch: {path}")
            r.update({"source": source, "kind": kind, "file": path.name})
            results[source][kind] = r
            write_json(path.with_suffix(".eos.json"), r)
            print(json.dumps(r), flush=True)
    reports(args, manifest, results)
    print(f"Completed six builds and statistics: {args.output}", flush=True)


if __name__ == "__main__":
    main()
