"""Check which audio and inference dependencies a standard installation requests."""

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement


@pytest.mark.parametrize(
    "system, machine, release, expect_torchcodec, expect_coreml",
    [
        ("darwin", "arm64", "22.6.0", False, False),  # macOS 13
        ("darwin", "arm64", "23.0.0", True, True),  # macOS 14
        ("darwin", "arm64", "24.1.0", True, True),
        ("darwin", "x86_64", "23.0.0", False, False),
        ("linux", "x86_64", "6.8.0-45-generic", True, False),
        ("win32", "AMD64", "10", True, False),
    ],
)
@pytest.mark.parametrize("python_version", ["3.11", "3.13", "3.14"])
def test_default_audio_dependencies(
    system, machine, release, expect_torchcodec, expect_coreml, python_version
):
    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with project.open("rb") as stream:
        dependencies = tomllib.load(stream)["project"]["dependencies"]
    environment = {
        "sys_platform": system,
        "platform_machine": machine,
        "platform_release": release,
        "python_version": python_version,
    }
    installed = {
        req.name
        for req in map(Requirement, dependencies)
        if req.marker is None or req.marker.evaluate(environment)
    }
    assert "av" in installed
    assert ("torchcodec" in installed) == expect_torchcodec
    assert ("coremltools" in installed) == (expect_coreml and python_version != "3.14")
