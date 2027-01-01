"""Check which decoders a standard BriteKit installation requests."""

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement


@pytest.mark.parametrize(
    "system, machine, release, expect_torchcodec",
    [
        ("darwin", "arm64", "22.6.0", False),  # macOS 13
        ("darwin", "arm64", "23.0.0", True),  # macOS 14
        ("darwin", "arm64", "24.1.0", True),
        ("darwin", "x86_64", "23.0.0", False),
        ("linux", "x86_64", "6.8.0-45-generic", True),
        ("win32", "AMD64", "10", True),
    ],
)
def test_default_audio_dependencies(system, machine, release, expect_torchcodec):
    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with project.open("rb") as stream:
        dependencies = tomllib.load(stream)["project"]["dependencies"]
    environment = {
        "sys_platform": system,
        "platform_machine": machine,
        "platform_release": release,
    }
    installed = {
        req.name
        for req in map(Requirement, dependencies)
        if req.marker is None or req.marker.evaluate(environment)
    }
    assert "av" in installed
    assert ("torchcodec" in installed) == expect_torchcodec
