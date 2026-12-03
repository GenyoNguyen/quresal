"""Offline orchestration tests; real upstream reproduction is checked separately."""

import hashlib
import importlib.util
import io
import json
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "generate_dataset.py"
BASENAME = "selective_mckp_N4_M2_R10_uncorrelated_f0.5_seed7"
DEFAULTS = {
    "N": 4,
    "M": 2,
    "R": 10,
    "correlation": "uncorrelated",
    "f": 0.5,
    "seed": 7,
}


@pytest.fixture
def launcher():
    spec = importlib.util.spec_from_file_location("dataset_generator", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_defaults_and_generated_paths(launcher, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = launcher._parse_args([])
    assert launcher._parameters(args) == DEFAULTS
    assert launcher._output_paths(args) == (
        ROOT / "data" / f"{BASENAME}.json",
        ROOT / "data" / f"{BASENAME}.provenance.json",
    )
    assert not args.overwrite


def test_custom_parameters(launcher, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = launcher._parse_args(
        [
            "--groups",
            "5",
            "--options",
            "3",
            "--amplitude",
            "20",
            "--correlation",
            "weakly",
            "--budget-factor",
            "0.50",
            "--seed",
            "42",
            "--output-dir",
            "outputs",
            "--cache-dir",
            "cache",
            "--overwrite",
        ]
    )
    assert launcher._parameters(args) == {
        "N": 5,
        "M": 3,
        "R": 20,
        "correlation": "weakly",
        "f": 0.5,
        "seed": 42,
    }
    assert launcher._output_paths(args)[0] == (
        tmp_path / "outputs/selective_mckp_N5_M3_R20_weakly_f0.5_seed42.json"
    )
    assert args.cache_dir == tmp_path / "cache"
    assert args.overwrite


@pytest.mark.parametrize("xdg", [None, "relative", "/tmp/absolute-xdg"])
def test_cache_defaults(launcher, tmp_path, monkeypatch, xdg):
    monkeypatch.setenv("HOME", str(tmp_path))
    if xdg is None:
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    else:
        monkeypatch.setenv("XDG_CACHE_HOME", xdg)
    root = Path(xdg) if xdg and Path(xdg).is_absolute() else tmp_path / ".cache"
    assert launcher._parse_args([]).cache_dir == root / "quresal/dataset-generator"


@pytest.mark.parametrize(
    "option,value",
    [
        ("groups", "0"),
        ("groups", "-1"),
        ("groups", "1.5"),
        ("options", "0"),
        ("options", "x"),
        ("amplitude", "1"),
        ("amplitude", "2.5"),
        ("seed", "-1"),
        ("seed", "1.5"),
        ("budget-factor", "0"),
        ("budget-factor", "-0.5"),
        ("budget-factor", "nan"),
        ("budget-factor", "inf"),
        ("correlation", "subset_sum"),
    ],
)
def test_invalid_parameters(launcher, monkeypatch, option, value):
    def no_setup(*args, **kwargs):
        pytest.fail("invalid input must not prepare cache")

    monkeypatch.setattr(launcher, "_prepare_cache", no_setup, raising=False)
    with pytest.raises(SystemExit) as exc:
        launcher.main([f"--{option}", value])
    assert exc.value.code == 2


def test_help_needs_no_setup(launcher, monkeypatch, capsys):
    def no_setup(*args, **kwargs):
        pytest.fail("help must not prepare cache")

    monkeypatch.setattr(launcher, "_prepare_cache", no_setup, raising=False)
    with pytest.raises(SystemExit) as exc:
        launcher.main(["--help"])
    assert exc.value.code == 0
    assert "--amplitude" in capsys.readouterr().out


# Cache tests use independently hashed fixture bytes, never network/upstream code.

RUNTIME = {"python": "3.13.5", "numpy": "2.5.4", "pydantic": "2.14.4"}
COMMIT = "c1764180c027f7e24ae8b134c01b96b15bc291df"


@pytest.fixture
def cache_harness(launcher, tmp_path, monkeypatch):
    contents = {
        "code/instances/generator.py": b"# fixture generator\n",
        "code/instances/schema.py": b"# fixture schema\n",
    }
    hashes = {p: hashlib.sha256(b).hexdigest() for p, b in contents.items()}
    monkeypatch.setattr(launcher, "_SOURCE_SHA256", hashes, raising=False)
    downloads, calls = [], []
    recipe = tmp_path / f"{COMMIT}-py3.13.5-numpy2.5.4-pydantic2.14.4"
    python = recipe / ".venv/bin/python"

    def download(url, timeout):
        assert timeout == 30
        downloads.append(url)
        prefix = f"https://raw.githubusercontent.com/jkrajniak/knapsack-hld/{COMMIT}/"
        assert url.startswith(prefix)
        return io.BytesIO(contents[url.removeprefix(prefix)])

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        assert kwargs["shell"] is False
        if argv[0] == "/fake/uv":
            if "venv" in argv:
                python.parent.mkdir(parents=True, exist_ok=True)
                python.write_bytes(b"fake interpreter")
            return subprocess.CompletedProcess(argv, 0, "", "")
        assert argv[0] == str(python)
        assert argv[1:3] == ["-I", "-c"]
        return subprocess.CompletedProcess(argv, 0, json.dumps(RUNTIME), "")

    monkeypatch.setattr(launcher, "_urlopen", download, raising=False)
    monkeypatch.setattr(launcher, "_run", run, raising=False)
    monkeypatch.setattr(launcher, "_find_uv", lambda: "/fake/uv", raising=False)
    return SimpleNamespace(
        root=tmp_path,
        recipe=recipe,
        python=python,
        contents=contents,
        hashes=hashes,
        downloads=downloads,
        calls=calls,
    )


def seed_sources(h):
    for relative, content in h.contents.items():
        path = h.recipe / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def test_pinned_sources_and_runtime(launcher):
    saved = json.loads((ROOT / "data/selective_mckp_4x2.provenance.json").read_text())
    assert launcher._SOURCE_SHA256 == saved["source_sha256"]
    assert launcher._RUNTIME == RUNTIME
    assert launcher._COMMIT == COMMIT


def test_cold_cache_setup(launcher, cache_harness):
    h = cache_harness
    assert launcher._prepare_cache(h.root) == (h.recipe / "code", h.python)
    assert len(h.downloads) == 2
    for p, content in h.contents.items():
        assert (h.recipe / p).read_bytes() == content
    uv_calls = [(a, k) for a, k in h.calls if a[0] == "/fake/uv"]
    assert len(uv_calls) == 2
    venv, install = [a for a, _ in uv_calls]
    assert venv[venv.index("--python") + 1] == "3.13.5"
    assert str(h.recipe / ".venv") in venv
    assert "venv" in venv
    assert install[install.index("--python") + 1] == str(h.python)
    assert "numpy==2.5.4" in install and "pydantic==2.14.4" in install
    for _, kwargs in uv_calls:
        assert Path(kwargs["env"]["UV_CACHE_DIR"]).is_relative_to(h.root)
        assert Path(kwargs["env"]["UV_PYTHON_INSTALL_DIR"]).is_relative_to(h.root)
    assert h.calls[-1][0][0] == str(h.python)  # probe after installation


def test_warm_cache_is_offline(launcher, cache_harness, monkeypatch):
    h = cache_harness
    launcher._prepare_cache(h.root)
    h.calls.clear()

    def forbidden(*args, **kwargs):
        pytest.fail("warm cache must not retrieve sources or locate uv")

    monkeypatch.setattr(launcher, "_urlopen", forbidden)
    monkeypatch.setattr(launcher, "_find_uv", forbidden)
    assert launcher._prepare_cache(h.root) == (h.recipe / "code", h.python)
    assert len(h.calls) == 1  # runtime probe only


def test_corrupt_source_is_refetched(launcher, cache_harness):
    h = cache_harness
    launcher._prepare_cache(h.root)
    h.downloads.clear()
    (h.recipe / "code/instances/generator.py").write_bytes(b"bad")
    launcher._prepare_cache(h.root)
    assert len(h.downloads) == 1
    assert (h.recipe / "code/instances/generator.py").read_bytes() == h.contents[
        "code/instances/generator.py"
    ]


def test_hash_mismatch_never_executes(launcher, cache_harness, monkeypatch):
    h = cache_harness
    monkeypatch.setattr(launcher, "_urlopen", lambda *a, **k: io.BytesIO(b"wrong"))
    with pytest.raises(ValueError, match="SHA-256"):
        launcher._prepare_cache(h.root)
    assert h.calls == []
    assert not (h.recipe / "code/instances/generator.py").exists()


@pytest.mark.parametrize("state", ["missing", "incomplete", "wrong-version"])
def test_incomplete_environment_rebuilds(launcher, cache_harness, monkeypatch, state):
    h = cache_harness
    seed_sources(h)
    if state != "missing":
        h.python.parent.mkdir(parents=True)
        h.python.write_bytes(b"fake")
        (h.python.parent / "stale-marker").write_bytes(b"old")
    original = launcher._run
    failed = False

    def run(argv, **kwargs):
        nonlocal failed
        if argv[0] == str(h.python) and not failed and state != "missing":
            failed = True
            if state == "incomplete":
                raise subprocess.CalledProcessError(1, argv, stderr="no numpy")
            return subprocess.CompletedProcess(
                argv, 0, json.dumps({**RUNTIME, "numpy": "0"}), ""
            )
        return original(argv, **kwargs)

    monkeypatch.setattr(launcher, "_run", run)
    launcher._prepare_cache(h.root)
    assert len([a for a, _ in h.calls if a[0] == "/fake/uv"]) == 2
    assert not (h.python.parent / "stale-marker").exists()
    assert not h.downloads


def test_missing_uv_setup_error(launcher, cache_harness, monkeypatch):
    seed_sources(cache_harness)
    monkeypatch.setattr(launcher, "_find_uv", lambda: None)
    with pytest.raises(RuntimeError, match="uv"):
        launcher._prepare_cache(cache_harness.root)


def test_setup_failure_preserves_outputs(launcher, cache_harness, monkeypatch):
    h = cache_harness
    old = h.root / "existing.json"
    old.write_bytes(b"previous output")
    seed_sources(h)

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["uv"], stderr="install failed")

    monkeypatch.setattr(launcher, "_run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        launcher._prepare_cache(h.root)
    assert old.read_bytes() == b"previous output"


def test_generation_worker_executes_with_controlled_imports(launcher, tmp_path):
    # Execute the actual worker in isolation, with tiny stand-ins for its imports.
    sources = tmp_path / "code"
    (sources / "instances").mkdir(parents=True)
    for name, version in [("numpy", "test-numpy"), ("pydantic", "test-pydantic")]:
        (sources / f"{name}.py").write_text(f"__version__ = {version!r}\n")
    (sources / "instances/generator.py").write_text("""
import json
class Instance:
    def __init__(self, parameters):
        self.parameters = parameters
    def model_dump_json(self, *, indent):
        assert indent == 2
        return json.dumps(self.parameters, indent=indent)
def generate_instance(**parameters):
    return Instance(parameters)
""")
    custom = {"N": 5, "M": 3, "R": 20, "correlation": "weakly", "f": 0.25, "seed": 42}
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            launcher._WORKER,
            str(sources),
            json.dumps(custom),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    response = json.loads(result.stdout)
    assert response["dataset"] == json.dumps(custom, indent=2) + "\n"
    assert response["runtime"] == {
        "python": platform.python_version(),
        "numpy": "test-numpy",
        "pydantic": "test-pydantic",
    }


@pytest.mark.parametrize("custom", [False, True])
def test_generation_provenance_and_saved_sample(
    launcher, tmp_path, monkeypatch, custom
):
    sample = (ROOT / "data/selective_mckp_4x2.json").read_bytes()
    expected = json.loads(
        (ROOT / "data/selective_mckp_4x2.provenance.json").read_text()
    )
    params = {**DEFAULTS}
    if custom:
        params.update(N=5, M=3, R=20, correlation="strongly", f=0.25, seed=42)
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(
            argv,
            0,
            json.dumps(
                {
                    "dataset": sample.decode(),
                    "runtime": RUNTIME,
                }
            ),
            "",
        )

    monkeypatch.setattr(launcher, "_run", run)
    sources, python = tmp_path / "code", tmp_path / ".venv/bin/python"
    dataset, sidecar = launcher._generate_pair(sources, python, params)
    assert dataset == sample
    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert argv[:3] == [str(python), "-I", "-c"]
    assert argv[4] == str(sources)
    assert json.loads(argv[5]) == params
    assert kwargs["shell"] is False
    expected["parameters"] = params
    assert json.loads(sidecar) == expected
    assert sidecar == (json.dumps(expected, indent=2) + "\n").encode()
    assert hashlib.sha256(dataset).hexdigest() == expected["sample_sha256"]


@pytest.mark.parametrize(
    "response",
    [
        "not json",
        json.dumps({}),
        json.dumps({"dataset": "invalid", "runtime": RUNTIME}),
        json.dumps({"dataset": "{}", "runtime": {**RUNTIME, "numpy": "wrong"}}),
    ],
)
def test_generation_rejects_invalid_worker_response(
    launcher, tmp_path, monkeypatch, response
):
    monkeypatch.setattr(
        launcher,
        "_run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, response, ""),
    )
    with pytest.raises(ValueError, match="worker"):
        launcher._generate_pair(tmp_path / "code", tmp_path / "python", DEFAULTS)


@pytest.fixture
def cli_harness(launcher, tmp_path, monkeypatch):
    output = tmp_path / "outputs"
    sample = (ROOT / "data/selective_mckp_4x2.json").read_bytes()
    sidecar = (ROOT / "data/selective_mckp_4x2.provenance.json").read_bytes()
    calls = []

    def setup(cache):
        calls.append("setup")
        return tmp_path / "code", tmp_path / "python"

    monkeypatch.setattr(launcher, "_prepare_cache", setup)
    monkeypatch.setattr(launcher, "_generate_pair", lambda *a: (sample, sidecar))
    return SimpleNamespace(
        output=output,
        sample=sample,
        sidecar=sidecar,
        calls=calls,
        argv=["--output-dir", str(output), "--cache-dir", str(tmp_path / "cache")],
        paths=(output / f"{BASENAME}.json", output / f"{BASENAME}.provenance.json"),
    )


@pytest.mark.parametrize("existing", [(0,), (1,), (0, 1)])
def test_existing_outputs_require_overwrite(launcher, cli_harness, existing, capsys):
    h = cli_harness
    h.output.mkdir()
    for i in existing:
        h.paths[i].write_bytes(b"previous")
    assert launcher.main(h.argv) == 2
    assert h.calls == []
    assert "overwrite" in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in h.output.iterdir()} == {
        h.paths[i].name: b"previous" for i in existing
    }


def test_overwrite_replaces_pair_and_reports(launcher, cli_harness, capsys):
    h = cli_harness
    h.output.mkdir()
    for p in h.paths:
        p.write_bytes(b"previous")
    assert launcher.main([*h.argv, "--overwrite"]) == 0
    assert [p.read_bytes() for p in h.paths] == [h.sample, h.sidecar]
    output = capsys.readouterr().out
    assert all(str(p) in output for p in h.paths)
    assert "N=4" in output and "M=2" in output and "B=10" in output
    assert set(h.output.iterdir()) == set(h.paths)


def test_cli_creates_new_pair(launcher, cli_harness):
    h = cli_harness
    assert launcher.main(h.argv) == 0
    assert [p.read_bytes() for p in h.paths] == [h.sample, h.sidecar]


@pytest.mark.parametrize("existing", [(), (0,), (1,), (0, 1)])
@pytest.mark.parametrize("failure_index", [0, 1])
def test_publication_failure_restores_pair(
    launcher, tmp_path, monkeypatch, existing, failure_index
):
    paths = (tmp_path / "dataset.json", tmp_path / "dataset.provenance.json")
    old = (b"old dataset", b"old provenance")
    for i in existing:
        paths[i].write_bytes(old[i])
    replace = launcher.os.replace
    failed = False

    def fail_once(source, destination):
        nonlocal failed
        if Path(destination) == paths[failure_index] and not failed:
            failed = True
            raise OSError("injected publication failure")
        return replace(source, destination)

    monkeypatch.setattr(launcher.os, "replace", fail_once)
    with pytest.raises(OSError, match="injected"):
        launcher._publish_pair(paths, (b"new dataset", b"new provenance"), True)
    assert failed
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {
        paths[i].name: old[i] for i in existing
    }


@pytest.mark.parametrize("failure_index", [0, 1])
def test_exclusive_creation_failure_cleans_partial_pair(
    launcher, tmp_path, monkeypatch, failure_index
):
    paths = (tmp_path / "data.json", tmp_path / "data.provenance.json")
    original = launcher.shutil.copyfileobj
    count = 0

    def fail_write(source, destination, *args, **kwargs):
        nonlocal count
        index = count
        count += 1
        if index == failure_index:
            destination.write(b"partial")
            raise OSError("injected write failure")
        return original(source, destination, *args, **kwargs)

    monkeypatch.setattr(launcher.shutil, "copyfileobj", fail_write)
    with pytest.raises(OSError, match="injected"):
        launcher._publish_pair(paths, (b"dataset", b"provenance"), False)
    assert list(tmp_path.iterdir()) == []


def test_publication_rechecks_conflicts(launcher, tmp_path, monkeypatch):
    paths = (tmp_path / "data.json", tmp_path / "data.provenance.json")
    original = launcher._stage

    def staged(directory, content):
        result = original(directory, content)
        paths[1].write_bytes(b"arrived during generation")
        return result

    monkeypatch.setattr(launcher, "_stage", staged)
    with pytest.raises(FileExistsError):
        launcher._publish_pair(paths, (b"new dataset", b"new provenance"), False)
    assert not paths[0].exists()
    assert paths[1].read_bytes() == b"arrived during generation"
    assert list(tmp_path.iterdir()) == [paths[1]]


def test_publication_uses_exclusive_creation(launcher, tmp_path, monkeypatch):
    paths = (tmp_path / "data.json", tmp_path / "data.provenance.json")
    original = Path.open

    def arrive(path, mode="r", *args, **kwargs):
        if path == paths[1] and mode == "xb":
            paths[1].write_bytes(b"late arrival")
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", arrive)
    with pytest.raises(FileExistsError):
        launcher._publish_pair(paths, (b"dataset", b"provenance"), False)
    assert not paths[0].exists()
    assert paths[1].read_bytes() == b"late arrival"
    assert list(tmp_path.iterdir()) == [paths[1]]


@pytest.mark.parametrize("failure_index", [0, 1, 2, 3])
def test_staging_failure_preserves_outputs(
    launcher, tmp_path, monkeypatch, failure_index
):
    paths = (tmp_path / "data.json", tmp_path / "data.provenance.json")
    for p in paths:
        p.write_bytes(b"old")
    original = launcher._stage
    count = 0

    def fail(directory, content):
        nonlocal count
        index = count
        count += 1
        if index == failure_index:
            raise OSError("staging failed")
        return original(directory, content)

    monkeypatch.setattr(launcher, "_stage", fail)
    with pytest.raises(OSError, match="staging"):
        launcher._publish_pair(paths, (b"dataset", b"provenance"), True)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {
        p.name: b"old" for p in paths
    }


@pytest.mark.parametrize(
    "boundary", ["_prepare_cache", "_generate_pair", "_publish_pair"]
)
def test_generator_cli_failure_codes(
    launcher, cli_harness, monkeypatch, capsys, boundary
):
    h = cli_harness
    h.output.mkdir()
    for p in h.paths:
        p.write_bytes(b"old")

    def fail(*args, **kwargs):
        raise OSError("injected failure")

    monkeypatch.setattr(launcher, boundary, fail)
    assert launcher.main([*h.argv, "--overwrite"]) == 1
    result = capsys.readouterr()
    assert "injected failure" in result.err and not result.out
    assert [p.read_bytes() for p in h.paths] == [b"old", b"old"]
    assert set(h.output.iterdir()) == set(h.paths)


def test_setup_file_exists_is_failure_not_output_conflict(
    launcher, cli_harness, monkeypatch
):
    def fail(*args, **kwargs):
        raise FileExistsError("cache path is a file")

    monkeypatch.setattr(launcher, "_prepare_cache", fail)
    assert launcher.main(cli_harness.argv) == 1
    assert not cli_harness.output.exists()


def test_failed_rollback_retains_recovery_backup(launcher, tmp_path, monkeypatch):
    paths = (tmp_path / "data.json", tmp_path / "data.provenance.json")
    for path, content in zip(paths, (b"old dataset", b"old sidecar"), strict=True):
        path.write_bytes(content)
    original = launcher.os.replace
    count = 0

    def fail(source, destination):
        nonlocal count
        count += 1
        if count >= 2:
            raise OSError("persistent filesystem failure")
        return original(source, destination)

    monkeypatch.setattr(launcher.os, "replace", fail)
    with pytest.raises(RuntimeError, match="recovery incomplete") as exc:
        launcher._publish_pair(paths, (b"new dataset", b"new sidecar"), True)
    backups = [p for p in tmp_path.iterdir() if p not in paths]
    assert len(backups) == 1
    assert backups[0].read_bytes() == b"old dataset"
    assert str(backups[0]) in str(exc.value)
    assert paths[1].read_bytes() == b"old sidecar"


def test_broken_symlink_is_output_conflict(launcher, cli_harness):
    h = cli_harness
    h.output.mkdir()
    h.paths[0].symlink_to(h.output / "missing")
    assert launcher.main(h.argv) == 2
    assert h.paths[0].is_symlink()
    assert h.calls == []


@pytest.mark.parametrize("arguments,code", [(["--help"], 0), (["--groups", "0"], 2)])
def test_standalone_cli_without_project_imports(tmp_path, arguments, code):
    result = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *arguments],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == code
    assert "Traceback" not in result.stderr
