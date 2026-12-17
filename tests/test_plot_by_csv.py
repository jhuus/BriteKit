import wave

from click.testing import CliRunner
from PIL import Image

from britekit.cli import cli


def test_plot_by_csv_matches_filename_and_numeric_stem(tmp_path):
    with wave.open(str(tmp_path / "123.wav"), "wb") as audio:
        audio.setparams((1, 2, 32000, 0, "NONE", ""))
        audio.writeframes(bytes(4 * 32000 * 2))
    source = tmp_path / "segments.csv"
    source.write_text("recording,offset\n123,0.24\n123.wav,0.25\n123.wav,0.24\n")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("audio:\n  spec_duration: 1.0\n")
    out = tmp_path / "plots"
    result = CliRunner().invoke(
        cli,
        [
            "plot-by-csv",
            "--rec-dir",
            str(tmp_path),
            "--csv",
            str(source),
            "-o",
            str(out),
            "--cfg",
            str(cfg),
            "--ndims",
        ],
    )
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in out.iterdir()) == ["123-0.24.jpeg", "123-0.25.jpeg"]
    for path in out.iterdir():
        with Image.open(path) as image:
            assert image.format == "JPEG"
            image.verify()


def test_plot_by_csv_reports_ambiguous_recording(tmp_path):
    for name in ("clip.wav", "clip.mp3"):
        (tmp_path / name).touch()
    source = tmp_path / "segments.csv"
    source.write_text("recording,offset\nclip,2\n")
    result = CliRunner().invoke(
        cli,
        [
            "plot-by-csv",
            "-i",
            str(tmp_path),
            "--csv",
            str(source),
            "-o",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 1
    assert "CSV line 2" in result.output and "ambiguous stem" in result.output
