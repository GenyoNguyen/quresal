# Selective-MCKP dataset generation

Source: [generate_dataset.py](../../scripts/generate_dataset.py).
Related: [dataset instructions](../../data/README.md),
[loader/model](selective-mckp.md), [solver CLI](cli.md),
[spec 002](../specs/002-configurable-dataset-generation.md).

## Command and interface

Run from the repository root with Python 3.11 or later:

```bash
python scripts/generate_dataset.py
python scripts/generate_dataset.py --groups 5 --options 3 --amplitude 20 --correlation weakly --budget-factor 0.25 --seed 42
python scripts/generate_dataset.py --output-dir data/experiments --cache-dir /tmp/quresal-generator-cache --overwrite
```

The launcher uses only the standard library; it does not import the project,
Qiskit, NumPy, or Pydantic into the calling interpreter. Its public script
interface is `main(argv: list[str] | None = None) -> int`; direct execution
exits with that status. Argparse handles help and invalid arguments with
`SystemExit`. All helpers are private. There is no installed console entry point
or package-level generation API.

| Option | Default | Validation / meaning |
| --- | --- | --- |
| `--groups` | `4` | Positive integer; upstream `N` |
| `--options` | `2` | Positive integer; upstream `M`, excluding skips |
| `--amplitude` | `10` | Integer > 1; upstream `R` |
| `--correlation` | `uncorrelated` | `uncorrelated`, `weakly`, `strongly`, `inversely_strongly` |
| `--budget-factor` | `0.5` | Positive finite float; upstream `f` |
| `--seed` | `7` | Nonnegative integer; upstream instance seed |
| `--output-dir` | Repository-root `data/` | Independent of launch directory |
| `--cache-dir` | See below | Source/runtime cache root |
| `--overwrite` | False | Allow replacement of both matching output paths |

Explicit relative paths resolve against the launch directory. Missing output
directories are created when publishing the generated pair. All six parameters
are passed explicitly to the upstream generator; budget `B` is generated there.
There is no direct budget override or automatic QAOA-size limit. The instance
seed is independent of the quantum/classical solver seed.

## Files and provenance

The basename is
`selective_mckp_N{N}_M{M}_R{R}_{correlation}_f{str(float(f))}_seed{seed}`.
Each run creates `.json` and `.provenance.json` files. Equivalent factor
spellings, such as `0.50` and `0.5`, have the same name. Defaults produce
`selective_mckp_N4_M2_R10_uncorrelated_f0.5_seed7.json`, leaving the existing
shorter-named checked-in sample untouched.

Dataset bytes are upstream `InstanceModel.model_dump_json(indent=2)` plus
one newline, encoded as UTF-8. Original option ordering and `[profit, cost]`
coefficients are preserved. No skip options or extra metadata are inserted;
the loader/model adds skips separately. Default dataset and provenance bytes
match the checked-in pair, with the new filenames.

The sidecar records `repository`, `release`, `commit`, all six `parameters`,
`generator_version`, actual `runtime` versions, `source_sha256`, `sample_sha256`,
and `serialization`, using `json.dumps(..., indent=2)` plus a UTF-8 newline.
`R` is recorded in the sidecar because it is absent from the upstream schema.
Release `v1.1.2` and upstream `generator_version="0.1.0"` are distinct.

## Cache and setup

The default cache is `$XDG_CACHE_HOME/quresal/dataset-generator` when
`XDG_CACHE_HOME` is absolute, otherwise `~/.cache/quresal/dataset-generator`.
Each recipe directory includes the full upstream commit and Python 3.13.5,
NumPy 2.5.4, and Pydantic 2.14.4 pins. It separates `code/instances/` from
`.venv/`; uv's package cache and managed Python installations are also beneath
the selected cache root.

On first use, the launcher retrieves only `generator.py` and `schema.py` from
immutable raw GitHub URLs at commit
`c1764180c027f7e24ae8b134c01b96b15bc291df`, with a 30-second timeout per
request. Their SHA-256 hashes are pinned in the launcher and checked before
cache publication. Missing or mismatched source files are retrieved again.
Unverified code is never executed.

Cold setup requires network access and `uv` on PATH. The launcher creates an
isolated environment with the pinned Python (downloaded if necessary), installs
the pinned packages, and checks all three runtime versions. Missing, incomplete,
or mismatched environments are rebuilt inside their recipe directory. Project
dependencies and `uv.lock` are unchanged.

Every reuse verifies source bytes and probes the cached runtime. A complete,
valid cache requires no network, package resolution, or uv invocation, including
when uv is absent from PATH. Generation runs in a cached-interpreter subprocess
with `-I`; parameters travel as JSON arguments. Setup progress goes to stderr.

## Output protection and errors

Help, argument validation, and existing-output preflight do not download or
install anything. If either destination exists without `--overwrite`, both
are preserved and the operation is refused. Conflicts are checked again before
publication, with exclusive creation when replacement is disallowed.

Both files are staged before publication. Overwrite retains temporary backups
until the pair is replaced. Caught publication failures remove new partial
outputs or restore prior files; temporary files are cleaned. If the filesystem
also prevents restoration, the error identifies retained recovery backups.
There is no two-file atomicity guarantee across process kill or power loss,
and concurrent writers sharing an output name or cache recipe are unsupported.

| Exit | Meaning |
| --- | --- |
| `0` | Success, or argparse help |
| `2` | Invalid arguments or existing-output conflict |
| `1` | Source retrieval/integrity, setup, generation, or write failure |

Success prints absolute dataset/provenance paths and `N`, `M`, generated `B`.
Failures print an actionable stderr message. Install uv for a cold-cache
missing-tool error; check network access for retrieval/install errors; choose
another output directory or explicitly use `--overwrite` for conflicts.

## Verification and limits

[Offline tests](../../tests/test_generate_dataset.py) cover argument/path
contracts, cache orchestration, worker execution with controlled imports,
provenance, exclusive creation, staged writes, overwrite, rollback, and exit
codes. Mocked worker responses do not establish upstream reproducibility.
Separate real cold/warm checks reproduce the saved bytes, and custom checks
cover all four correlations; commands and observed evidence are in spec 002.

The command generates one pair only. It does not solve instances, implement
batch sweeps, change the upstream algorithm, run HLD/QAOA, or assess solver
quality. Existing saved-data loading and solving remain offline workflows.
