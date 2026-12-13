# Index structure and memory tools

Build SAM/GSAM indexes, analyze their states, and measure loaded-index CPU memory.
Run commands from the repository root with a new output directory for each run.

## Setup

Use Python 3.11+, the repository dependencies, `pyarrow` and `psutil`.
Memory measurement requires Linux/glibc with `mallinfo2` and `malloc_trim`.

```bash
python model/gsamd/setup.py build_ext --inplace
g++ -O3 -std=c++17 scripts/index_analysis/analyze_eos.cpp -o /tmp/sam-eos
g++ -O3 -std=c++17 scripts/index_analysis/analyze_degrees.cpp -o /tmp/sam-degrees
```

Set `CORE` to the built `model/gsamd/_gsamd_core*.so` matching your Python.

## State statistics

```bash
/tmp/sam-eos /path/to/index.pb 2 > /tmp/eos.json
/tmp/sam-degrees /path/to/index.pb > /tmp/degrees.json
```

The first command classifies states by whether their represented substrings all,
none, or partly contain EOS (token ID 2). The second reports the outdegree
histogram. Both use full `State.edge` transitions and exclude the root.
For plotting, use `scripts/analyze_static_sam_successors.py`.

## Single-source indexes

```bash
python scripts/index_analysis/build_single_source.py \
  --core "$CORE" --analyzer /tmp/sam-eos \
  --data-dir /path/to/SAM-Decoding/sam_data \
  --token-cache /path/to/token-cache.arrow \
  --output local_cache/single_source_run
```

Builds SAM and GSAM for Alpaca, Python Code and GSM8K, with EOS statistics and
state-reduction reports. Uses the Vicuna-7B tokenizer's 32,000-token vocabulary,
`lazy_int32`, threshold 1, top-k 8, n_predicts 40 and alpha 4. All input sequences,
including vocabulary singletons, receive a trailing EOS.

Required source layout:

```text
sam_data/
  templates/vicuna.json
  alpaca-cleaned/alpaca_data_cleaned.json
  python_code_instructions_18k_alpaca/data/*.parquet
  gsm8k/main/train-*.parquet
  sam_dialogues/data-00000-of-00001.arrow
```

The token cache is an Arrow IPC stream containing `prompt`, `response` and
`input_ids`, ordered Alpaca → Python Code → GSM8K. The tool validates source
prompts and preserves cached tokenization and truncation. To create a cache,
follow the main README's corpus preparation, tokenize `prompt + response`, and
export these columns with `pyarrow.ipc.new_stream`.

## Loaded-index memory

```bash
python scripts/index_analysis/measure_memory.py \
  /path/to/sam.pb /path/to/gsam.pb \
  --map-type lazy_int32 --threshold 1 --repeats 3 \
  --output local_cache/index_memory_run
```

Each repeat loads the index in a fresh CPU process. The extension is detected
automatically; `--core "$CORE"` selects it explicitly. Container choices are
`unordered`, `int32`, `lazy` and `lazy_int32`; lazy thresholds range from 1 to 5.
Other index formats use `--loader python_sam`, `rest` or `cacheback` with their
corresponding dependencies.

Index RSS increment = RSS after loading − RSS after importing the loader.
Both snapshots follow GC and `malloc_trim(0)`. The loaded index stays alive,
including states, transitions, top-k caches, input and boundary arrays.
Outputs include `summary.csv` and per-load JSON with RSS, USS and load peak.
Values are bytes; divide by 1e9 for GB.

## Common-prefix ablation

```bash
python scripts/index_analysis/build_prefix_ablation.py \
  --token-cache /path/to/token-cache.arrow \
  --offset 0 --count 51760 --core "$CORE" \
  --output local_cache/prefix_run --measure-repeats 3
```

Select rows using `--offset` and `--count`. The token cache needs an `input_ids`
column. For the merged corpus order above, the row ranges are:

| Source | Offset | Count |
| --- | ---: | ---: |
| Alpaca | 0 | 51,760 |
| Python Code | 51,760 | 18,612 |
| GSM8K | 70,372 | 7,473 |

Builds SAM/GSAM × keep/strip longest common prefix. Stripping preserves BOS and
all tokens following the prefix. Each row must contain content after the prefix.
Cached truncation, row order and vocabulary singletons are preserved; all
sequences receive EOS. Defaults are BOS 1, EOS 2 and vocabulary size 32,000,
configurable with `--bos`, `--eos` and `--vocab-size`.

Outputs include four indexes, state counts, independent memory measurements,
and `comparisons.csv` with state and RSS reductions for prefix removal and
SAM-to-GSAM comparisons.
