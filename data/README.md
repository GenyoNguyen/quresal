# Allocation datasets

`selective_mckp_4x2.json` is a complete small instance from Krajniak's released
[knapsack-hld v1.1.2 generator](https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/code/instances/generator.py),
resolved to commit `c1764180c027f7e24ae8b134c01b96b15bc291df`. It uses
`N=4`, `M=2`, `R=10`, `correlation="uncorrelated"`, `f=0.5`, `seed=7`.
The generated budget is `B=10`. This is a reduced benchmark-family instance,
not one of the paper's large-scale experiment instances.

Items retain upstream `[profit, cost]` order. The saved instance has two
original options per group; the allocator adds the zero-profit, zero-cost
skip option in memory. The upstream `generator_version` is `0.1.0`, distinct
from release `v1.1.2`. The adjacent `.provenance.json` records generation
parameters, source hashes, runtime versions, and the saved JSON byte checksum.
Loading and tests require no network or upstream installation.

## Generate or reproduce

From the repository root:

```bash
python scripts/generate_dataset.py
python scripts/generate_dataset.py --groups 5 --options 3 --amplitude 20 --correlation weakly --budget-factor 0.25 --seed 42
python scripts/generate_dataset.py --output-dir /tmp/quresal-reproduction --cache-dir /tmp/quresal-generator-cache
```

The launcher accepts all six generation settings, defaulting to the sample's
`N=4`, `M=2`, `R=10`, `correlation=uncorrelated`, `f=0.5`, `seed=7`.
Default output goes to this repository's `data/` directory, even when launched
elsewhere. Explicit relative output/cache paths use the launch directory.
Each generated basename includes all settings; the default dataset is
`selective_mckp_N4_M2_R10_uncorrelated_f0.5_seed7.json`, alongside its
`.provenance.json`. The original shorter-named sample is preserved.
If either output already exists, the command exits 2; replacement requires
`--overwrite`. Success prints both absolute paths and generated dimensions/budget.

First setup needs uv and network access to retrieve two hash-verified sources
at the pinned commit and prepare isolated Python 3.13.5, NumPy 2.5.4, and
Pydantic 2.14.4. Cache defaults to
`$XDG_CACHE_HOME/quresal/dataset-generator` for an absolute XDG setting, otherwise
`~/.cache/quresal/dataset-generator`. A valid cache is checked and reused offline,
without uv. Retrieval/setup/generation/write failures exit 1 with stderr details.
See the [generation reference](../docs/api/generation.md) for full options,
provenance fields, cache layout, and paired-write recovery limitations.

The original sample was generated with the same unmodified upstream sources
and runtime in `/tmp/quresal-upstream/`. Dataset serialization remains exactly
`instance.model_dump_json(indent=2) + "\n"`, UTF-8; sidecars include source,
runtime, parameter, and exact dataset checksum evidence. To compare a fresh
default generation without overwriting the checked-in sample:

```bash
python scripts/generate_dataset.py --output-dir /tmp/quresal-reproduction
cmp data/selective_mckp_4x2.json /tmp/quresal-reproduction/selective_mckp_N4_M2_R10_uncorrelated_f0.5_seed7.json
cmp data/selective_mckp_4x2.provenance.json /tmp/quresal-reproduction/selective_mckp_N4_M2_R10_uncorrelated_f0.5_seed7.provenance.json
```

These comparisons check both exact byte sequences. Ordinary loading and solving
still require neither network nor a generator cache. Generation does not add
skip options or invoke a solver.

## Legacy fixtures

`ram_allocation_3x3.json` and `ram_allocation_5x5.json` retain the original
unit-cost RAM-increment format. They are independent regression examples and
do not establish correctness for Selective-MCKP.
