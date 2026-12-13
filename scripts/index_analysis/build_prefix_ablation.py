#!/usr/bin/env python3
"""Build SAM/GSAM x keep/strip common prefix from cached tokens, without inference."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pyarrow as pa
import pyarrow.ipc as ipc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-cache", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bos", type=int, default=1)
    parser.add_argument("--eos", type=int, default=2)
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--measure-repeats", type=int, default=3)
    parser.add_argument("--case", choices=("sam_keep", "sam_strip", "gsam_keep", "gsam_strip"),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.count < 1 or args.offset < 0 or args.vocab_size < 1 or args.measure_repeats < 1:
        parser.error("count, vocabulary size and repeats must be positive; offset must be nonnegative")
    cache = args.token_cache.expanduser().resolve(strict=True)
    core_path = args.core.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    with pa.memory_map(str(cache), "r") as f:
        table = ipc.open_stream(f).read_all()
    if args.offset + args.count > table.num_rows:
        raise ValueError("requested rows exceed token cache")
    sequences = table["input_ids"].slice(args.offset, args.count).to_pylist()
    low, high = min(sequences), max(sequences)
    length = 0
    while length < min(len(low), len(high)) and low[length] == high[length]:
        length += 1
    prefix = low[:length]
    if length <= 1 or prefix[0] != args.bos or any(len(s) <= length for s in sequences):
        raise ValueError("need a shared prefix beginning with BOS and nonempty content after it")
    if args.case:
        kind, condition = args.case.split("_")
        if condition == "strip":
            sequences = [s[:1] + s[length:] for s in sequences]
        sequences.extend([i] for i in range(args.vocab_size))
        for sequence in sequences:
            if sequence[-1] != args.eos:
                sequence.append(args.eos)
        spec = importlib.util.spec_from_file_location("_gsamd_core", core_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        core = module.StaticSAMCore(40, 4.0, 8, kind == "gsam", False, "lazy_int32", 1)
        core.add_batch_tokens(sequences, args.eos, False)
        core.init_topk_next()
        target = output / f"{args.case}.pb"
        if target.exists():
            raise FileExistsError(target)
        temporary = target.with_suffix(".pb.tmp")
        core.save(str(temporary))
        temporary.replace(target)
        record = dict(case=args.case, states_excluding_root=core.state_count()-1,
                      input_tokens_including_sentinel=1+sum(map(len, sequences)))
        (output / f"{args.case}.json").write_text(json.dumps(record, indent=2)+"\n")
        return
    output.mkdir(parents=True, exist_ok=False)
    with cache.open("rb") as f:
        cache_hash = hashlib.file_digest(f, "sha256").hexdigest()
    with core_path.open("rb") as f:
        core_hash = hashlib.file_digest(f, "sha256").hexdigest()
    manifest = dict(token_cache_sha256=cache_hash, offset=args.offset, count=args.count,
                    core_sha256=core_hash,
                    common_prefix_ids=prefix, removed_tokens_per_row=length-1,
                    original_tokens=sum(map(len, sequences)), preserve_bos=True,
                    append_eos_to_all_sequences=True, vocabulary_singletons=args.vocab_size,
                    eos=args.eos, bos=args.bos, map_type="lazy_int32", threshold=1,
                    n_predicts=40, alpha=4.0, top_k=8,
                    note="No retokenization; preserve cached truncation. No inference or speed measurements.")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    cases = ("sam_keep", "sam_strip", "gsam_keep", "gsam_strip")
    for case in cases:
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                        "--token-cache", str(cache), "--offset", str(args.offset),
                        "--count", str(args.count), "--core", str(core_path),
                        "--output", str(output), "--bos", str(args.bos), "--eos", str(args.eos),
                        "--vocab-size", str(args.vocab_size), "--case", case], check=True)
    subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("measure_memory.py")),
                    *[str(output / f"{case}.pb") for case in cases],
                    "--core", str(core_path), "--output", str(output / "memory"),
                    "--repeats", str(args.measure_repeats)], check=True)
    with (output / "memory/summary.csv").open() as f:
        rows = {Path(row["index"]).stem: row for row in csv.DictReader(f)}
    comparisons = []
    for before, after in (("sam_keep", "sam_strip"), ("gsam_keep", "gsam_strip"),
                          ("sam_keep", "gsam_keep"), ("sam_strip", "gsam_strip")):
        row = dict(before=before, after=after)
        for key in ("states_excluding_root", "index_rss_bytes"):
            a, b = float(rows[before][key]), float(rows[after][key])
            row[key+"_removed"] = a-b
            row[key+"_reduction_percent"] = 100*(a-b)/a if a else None
        comparisons.append(row)
    with (output / "comparisons.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)


if __name__ == "__main__":
    main()
