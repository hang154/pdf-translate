from pathlib import Path

from local_pdf_translator.hashing import sha256_file, sha256_text


def test_sha256_text_stable() -> None:
    assert sha256_text("hello") == sha256_text("hello")
    assert sha256_text("hello") != sha256_text("world")


def test_sha256_file_stable(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("sample", encoding="utf-8")
    assert sha256_file(path) == sha256_file(path)

