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

## Regeneration

Generation was performed using the unmodified `code/instances/generator.py`
and `code/instances/schema.py` retrieved at the commit above, placed beneath
`/tmp/quresal-upstream/code/instances/`. The temporary environment was created
with `uv venv --python .venv/bin/python /tmp/quresal-upstream/.venv`; NumPy
`2.5.4` and Pydantic `2.14.4` were installed only there. The Python runtime was
`3.13.5`. The source checksums are recorded in the provenance file.

To reproduce, run from the Quresal repository root with Python 3.13.5 and
network access for this one-time preparation. For example, retrieve a fresh
upstream checkout into a temporary directory:

```bash
git clone --branch v1.1.2 --depth 1 https://github.com/jkrajniak/knapsack-hld.git /tmp/quresal-hld-reproduction
git -C /tmp/quresal-hld-reproduction rev-parse HEAD
uv venv --python .venv/bin/python /tmp/quresal-hld-reproduction/.venv
uv pip install --python /tmp/quresal-hld-reproduction/.venv/bin/python 'numpy==2.5.4' 'pydantic==2.14.4'
```

Confirm `HEAD` matches the recorded commit. The actual generation/export code
used is below (substitute the fresh checkout's code/interpreter paths when
reproducing). `model_dump_json(indent=2)` plus one trailing newline, encoded
as UTF-8, defines the exact saved bytes:

```bash
PYTHONPATH=/tmp/quresal-upstream/code /tmp/quresal-upstream/.venv/bin/python - <<'PY'
from pathlib import Path
from instances.generator import generate_instance

instance = generate_instance(
    N=4, M=2, R=10, correlation="uncorrelated", f=0.5, seed=7,
)
Path("data/selective_mckp_4x2.json").write_text(
    instance.model_dump_json(indent=2) + "\n", encoding="utf-8",
)
PY
```

Verification command (also used after a fresh second generation):

```bash
PYTHONPATH=/tmp/quresal-upstream/code /tmp/quresal-upstream/.venv/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path
from instances.generator import generate_instance

sample = Path("data/selective_mckp_4x2.json")
provenance = json.loads(sample.with_suffix(".provenance.json").read_text())
for relative, expected in provenance["source_sha256"].items():
    source = Path("/tmp/quresal-upstream") / relative
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
fresh = generate_instance(**provenance["parameters"])
assert fresh.model_dump() == json.loads(sample.read_text())
assert (fresh.model_dump_json(indent=2) + "\n").encode() == sample.read_bytes()
assert hashlib.sha256(sample.read_bytes()).hexdigest() == provenance["sample_sha256"]
print("Source checksums, fresh generation, and saved checksum match")
PY
```

## Legacy fixtures

`ram_allocation_3x3.json` and `ram_allocation_5x5.json` retain the original
unit-cost RAM-increment format. They are independent regression examples and
do not establish correctness for Selective-MCKP.
