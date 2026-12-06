import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement


@pytest.mark.parametrize(
    "system,machine,expected",
    [("linux", "x86_64", "qiskit-aer-gpu"), ("darwin", "arm64", "qiskit-aer")],
)
def test_single_aer_provider_selection(system, machine, expected):
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    selected = []
    for value in project["project"]["dependencies"]:
        requirement = Requirement(value)
        if requirement.name in {"qiskit-aer", "qiskit-aer-gpu"} and (
            requirement.marker is None
            or requirement.marker.evaluate(
                {"sys_platform": system, "platform_machine": machine}
            )
        ):
            selected.append((requirement.name, str(requirement.specifier)))
    assert selected == [(expected, "==0.18.2")]


@pytest.mark.parametrize("provider", ["qiskit-aer", "qiskit-aer-gpu"])
def test_cpu_gpu_provider_versions(monkeypatch, provider):
    import quresal.qaoa as q

    def version(name):
        if name == provider:
            return "0.18.2"
        raise q.importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(q.importlib.metadata, "version", version)
    info = q._aer_provider()
    assert info["name"] == provider
    assert info["version"] == info["engine_version"] == "0.18.2"
    assert info["module_path"].endswith("qiskit_aer/__init__.py")
