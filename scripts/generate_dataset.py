"""Generate one upstream Selective-MCKP dataset in an isolated cached runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen as _urlopen

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_CORRELATIONS = ("uncorrelated", "weakly", "strongly", "inversely_strongly")
_REPOSITORY = "https://github.com/jkrajniak/knapsack-hld"
_COMMIT = "c1764180c027f7e24ae8b134c01b96b15bc291df"
_RUNTIME = {"python": "3.13.5", "numpy": "2.5.4", "pydantic": "2.14.4"}
_SOURCE_SHA256 = {
    "code/instances/generator.py": (
        "a18c1e58eea13734d350396489e53799b8d535fb198903778106f84a2d995159"
    ),
    "code/instances/schema.py": (
        "c789da540749b5aa515b3f7171c37259413674010e4bdb109c8a4fb085f130ed"
    ),
}
_RECIPE = f"{_COMMIT}-py3.13.5-numpy2.5.4-pydantic2.14.4"
_PROBE = """
import json, platform
import numpy, pydantic
print(json.dumps(dict(python=platform.python_version(), numpy=numpy.__version__,
                     pydantic=pydantic.__version__)))
"""
_WORKER = """
import json, platform, sys
sys.path.insert(0, sys.argv[1])
import numpy, pydantic
from instances.generator import generate_instance
instance = generate_instance(**json.loads(sys.argv[2]))
print(json.dumps(dict(
    dataset=instance.model_dump_json(indent=2) + "\\n",
    runtime=dict(python=platform.python_version(), numpy=numpy.__version__,
                 pydantic=pydantic.__version__),
)))
"""


def _generate_pair(
    sources: Path, python: Path, parameters: dict
) -> tuple[bytes, bytes]:
    result = _run(
        [str(python), "-I", "-c", _WORKER, str(sources), json.dumps(parameters)],
        shell=False,
    )
    try:
        response = json.loads(result.stdout)
        if response["runtime"] != _RUNTIME:
            raise ValueError("runtime versions differ from the pinned recipe")
        dataset = response["dataset"].encode("utf-8")
        instance = json.loads(dataset)
        if type(instance["B"]) is not int or instance["B"] < 1:
            raise ValueError("missing positive integer budget")
        version = instance["generator_version"]
        if version != "0.1.0":
            raise ValueError("unexpected generator version")
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"invalid generator worker response: {exc}") from exc
    provenance = dict(
        repository=_REPOSITORY,
        release="v1.1.2",
        commit=_COMMIT,
        parameters=parameters,
        generator_version=version,
        runtime=response["runtime"],
        source_sha256=_SOURCE_SHA256,
        sample_sha256=hashlib.sha256(dataset).hexdigest(),
        serialization="InstanceModel.model_dump_json(indent=2) + newline, UTF-8",
    )
    return dataset, (json.dumps(provenance, indent=2) + "\n").encode("utf-8")


def _run(argv: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(
        argv, capture_output=True, text=True, encoding="utf-8", check=True, **kwargs
    )


def _find_uv() -> str | None:
    return shutil.which("uv")


def _probe_runtime(python: Path) -> bool:
    if not python.is_file():
        return False
    try:
        result = _run([str(python), "-I", "-c", _PROBE], shell=False)
        return json.loads(result.stdout) == _RUNTIME
    except (OSError, subprocess.CalledProcessError, ValueError):
        return False


def _stage(directory: Path, content: bytes) -> Path:
    """Create a complete temporary file beside its eventual destination."""
    name = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=directory, prefix=".quresal-", delete=False
        ) as f:
            name = Path(f.name)
            f.write(content)
        return name
    except OSError:
        if name is not None:
            name.unlink(missing_ok=True)
        raise


def _prepare_cache(cache: Path) -> tuple[Path, Path]:
    recipe = cache / _RECIPE
    for relative, expected in _SOURCE_SHA256.items():
        path = recipe / relative
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            continue
        url = f"https://raw.githubusercontent.com/jkrajniak/knapsack-hld/{_COMMIT}/{relative}"
        print(f"Retrieving {relative}", file=sys.stderr)
        with _urlopen(url, timeout=30) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {relative}; refusing to execute it")
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = _stage(path.parent, content)
        try:
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)

    environment = recipe / ".venv"
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not _probe_runtime(python):
        uv = _find_uv()
        if uv is None:
            raise RuntimeError("install uv on PATH to prepare the generator cache")
        print(
            "Preparing Python 3.13.5 / NumPy 2.5.4 / Pydantic 2.14.4", file=sys.stderr
        )
        if environment.exists():
            shutil.rmtree(environment)
        env = os.environ.copy()
        env.update(
            UV_CACHE_DIR=str(cache / "uv-cache"),
            UV_PYTHON_INSTALL_DIR=str(cache / "python"),
            UV_PYTHON_DOWNLOADS="automatic",
        )
        _run(
            [
                uv,
                "--no-config",
                "venv",
                "--no-project",
                "--python",
                "3.13.5",
                str(environment),
            ],
            shell=False,
            env=env,
        )
        _run(
            [
                uv,
                "--no-config",
                "pip",
                "install",
                "--python",
                str(python),
                "numpy==2.5.4",
                "pydantic==2.14.4",
            ],
            shell=False,
            env=env,
        )
        if not _probe_runtime(python):
            raise RuntimeError(
                "cached runtime does not match pinned versions; retry setup"
            )
    return recipe / "code", python


def _integer(value: str, minimum: int) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number < minimum:
        raise argparse.ArgumentTypeError(f"must be an integer >= {minimum}")
    return number


def _factor(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive finite number") from exc
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    xdg = Path(os.environ.get("XDG_CACHE_HOME", ""))
    cache = xdg if xdg.is_absolute() else Path.home() / ".cache"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=lambda v: _integer(v, 1), default=4)
    parser.add_argument("--options", type=lambda v: _integer(v, 1), default=2)
    parser.add_argument("--amplitude", type=lambda v: _integer(v, 2), default=10)
    parser.add_argument("--correlation", choices=_CORRELATIONS, default="uncorrelated")
    parser.add_argument("--budget-factor", type=_factor, default=0.5)
    parser.add_argument("--seed", type=lambda v: _integer(v, 0), default=7)
    parser.add_argument("--output-dir", type=Path, default=_REPOSITORY_ROOT / "data")
    parser.add_argument(
        "--cache-dir", type=Path, default=cache / "quresal/dataset-generator"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir = args.output_dir.absolute()
    args.cache_dir = args.cache_dir.absolute()
    return args


def _parameters(args: argparse.Namespace) -> dict:
    return dict(
        N=args.groups,
        M=args.options,
        R=args.amplitude,
        correlation=args.correlation,
        f=args.budget_factor,
        seed=args.seed,
    )


def _output_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    basename = (
        f"selective_mckp_N{args.groups}_M{args.options}_R{args.amplitude}_"
        f"{args.correlation}_f{args.budget_factor}_seed{args.seed}"
    )
    return (
        args.output_dir / f"{basename}.json",
        args.output_dir / f"{basename}.provenance.json",
    )


class _OutputConflict(FileExistsError):
    """An existing output, distinct from a cache/setup filesystem failure."""


def _check_conflicts(paths: tuple[Path, Path], overwrite: bool) -> None:
    if not overwrite:
        for path in paths:
            if path.exists() or path.is_symlink():
                raise _OutputConflict(f"output already exists: {path}; use --overwrite")


def _publish_pair(
    paths: tuple[Path, Path], contents: tuple[bytes, bytes], overwrite: bool
) -> None:
    staged: list[Path] = []
    backups: dict[Path, Path] = {}
    touched: list[Path] = []
    retained: set[Path] = set()
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    try:
        for content in contents:
            staged.append(_stage(paths[0].parent, content))
        _check_conflicts(paths, overwrite)
        if overwrite:
            for path in paths:
                if path.exists() or path.is_symlink():
                    backups[path] = _stage(path.parent, path.read_bytes())
        for path, temporary in zip(paths, staged, strict=True):
            if overwrite:
                os.replace(temporary, path)
                touched.append(path)
            else:
                try:
                    destination = path.open("xb")
                except FileExistsError as exc:
                    raise _OutputConflict(
                        f"output already exists: {path}; use --overwrite"
                    ) from exc
                with destination:
                    touched.append(path)
                    with temporary.open("rb") as source:
                        shutil.copyfileobj(source, destination)
    except OSError as exc:
        recovery_errors = []
        for path in reversed(touched):
            try:
                if path in backups:
                    os.replace(backups[path], path)
                else:
                    path.unlink(missing_ok=True)
            except OSError as recovery:
                backup = backups.get(path)
                if backup is not None:
                    retained.add(backup)
                recovery_errors.append(f"{path}: {recovery}; backup: {backup}")
        if recovery_errors:
            raise RuntimeError(
                f"publication failed ({exc}); recovery incomplete: "
                + "; ".join(recovery_errors)
            ) from exc
        raise
    finally:
        for temporary in [*staged, *backups.values()]:
            if temporary not in retained:
                temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    """Generate one dataset/provenance pair; return a process exit status."""
    args = _parse_args(argv)
    paths = _output_paths(args)
    try:
        _check_conflicts(paths, args.overwrite)
        sources, python = _prepare_cache(args.cache_dir)
        contents = _generate_pair(sources, python, _parameters(args))
        budget = json.loads(contents[0])["B"]
        _publish_pair(paths, contents, args.overwrite)
    except _OutputConflict as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError):
            detail = (exc.stderr or str(exc)).strip().splitlines()[-1]
            message = f"command {exc.cmd[0]} failed: {detail}"
        else:
            message = str(exc)
        print(f"Dataset generation failed: {message}", file=sys.stderr)
        return 1
    print(f"Dataset: {paths[0]}\nProvenance: {paths[1]}")
    print(f"N={args.groups} M={args.options} B={budget}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
