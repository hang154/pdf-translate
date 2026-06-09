from pathlib import Path
from typer.testing import CliRunner

from scripts.create_sample_pdf import app as sample_app
from scripts.run_pipeline import app as pipeline_app


def test_dry_run_pipeline_smoke(tmp_path: Path) -> None:
    runner = CliRunner()
    sample = tmp_path / "sample.pdf"
    sample_result = runner.invoke(sample_app, ["--output", str(sample)])
    assert sample_result.exit_code == 0

    result = runner.invoke(
        pipeline_app,
        [
            "--input",
            str(sample),
            "--output-dir",
            str(tmp_path / "artifacts"),
            "--no-start-server",
            "--dry-run",
        ],
    )

    assert result.exit_code == 0
    assert (tmp_path / "artifacts" / "translation_chunks.jsonl").exists()
    assert "Workers effective 6GB cap" in result.stdout
