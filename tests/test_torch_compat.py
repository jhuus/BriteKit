from importlib import metadata

import pytest

from britekit.core.torch_compat import check_torch_versions


@pytest.mark.parametrize(
    "torch,audio,vision,required,compatible",
    [
        ("2.11.0", "2.11.0", "0.26.0", "2.11.0", True),
        ("2.8.0+cu126", "2.8.0+cu126", "0.23.0+cu126", "2.8.0", True),
        ("2.11.0", "2.11.1", "0.26.0", "2.11.0", False),
        ("2.8.0", "2.11.0", "0.23.0", "2.8.0", False),
        ("2.8.0", "2.8.0", "0.26.0", "2.11.0", False),
        ("2.8.0+cu126", "2.8.0+cpu", "0.23.0", "2.8.0", False),
    ],
)
def test_torch_versions(monkeypatch, torch, audio, vision, required, compatible):
    versions = {"torch": torch, "torchaudio": audio, "torchvision": vision}
    monkeypatch.setattr(metadata, "version", versions.__getitem__)
    monkeypatch.setattr(metadata, "requires", lambda name: [f"torch (=={required})"])
    if compatible:
        check_torch_versions()
    else:
        with pytest.raises(RuntimeError, match="Reinstall all three") as error:
            check_torch_versions()
        for name, version in versions.items():
            assert f"{name} {version}" in str(error.value)


def test_standalone_without_distribution_metadata(monkeypatch):
    def missing(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "version", missing)
    check_torch_versions()
