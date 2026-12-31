"""Check wheel metadata before importing native PyTorch extensions."""

from importlib import metadata

from packaging.requirements import Requirement
from packaging.version import Version


def check_torch_versions() -> None:
    """Report incompatible releases and explicitly mismatched accelerator builds."""
    try:
        torch = Version(metadata.version("torch"))
        audio = Version(metadata.version("torchaudio"))
        vision = Version(metadata.version("torchvision"))
        requirements = metadata.requires("torchvision") or []
    except metadata.PackageNotFoundError:
        # Standalone executables may omit distribution metadata.
        return

    # Some TorchAudio wheels omit their torch requirement. TorchVision uses
    # different release numbers and declares the corresponding torch version.
    vision_matches = all(
        torch in req.specifier
        for req in map(Requirement, requirements)
        if req.name == "torch" and (req.marker is None or req.marker.evaluate())
    )
    builds = {
        v.local
        for v in (torch, audio, vision)
        if v.local and v.local.startswith(("cu", "cpu", "rocm", "xpu"))
    }
    if torch.release != audio.release or not vision_matches or len(builds) > 1:
        raise RuntimeError(
            f"Incompatible PyTorch packages: torch {torch}, torchaudio {audio}, "
            f"torchvision {vision}. Reinstall all three from the same PyTorch "
            "index with matching versions, e.g. torch==2.11.0 torchaudio==2.11.0 "
            "torchvision==0.26.0. See https://pytorch.org/get-started/previous-versions/"
        )
