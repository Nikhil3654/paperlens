import io
import json
import tarfile

import pytest

from scripts import scifact as cli
from src.scifact import DATA_FILES, validate_dataset


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def dataset(directory):
    directory.mkdir(parents=True, exist_ok=True)
    corpus = [
        {"doc_id": 10, "title": "Study A", "abstract": ["Claim A holds.", "Further results."], "structured": False},
        {"doc_id": 20, "title": "Study B", "abstract": ["An unrelated study."], "structured": True},
    ]
    train = [{"id": 1, "claim": "Claim A holds", "evidence": {"10": [{"label": "SUPPORT", "sentences": [0]}]}, "cited_doc_ids": [10]}]
    dev = [{"id": 2, "claim": "Other claim", "evidence": {}, "cited_doc_ids": [20]}]
    test = [{"id": 3, "claim": "Unlabeled claim", "evidence": {}, "cited_doc_ids": []}]
    for name, rows in zip(DATA_FILES, [corpus, train, dev, test]):
        write_jsonl(directory / name, rows)
    return directory


def test_valid_dataset_has_counts_and_hashes(tmp_path):
    report = validate_dataset(dataset(tmp_path))
    assert report["corpus"] == {"documents": 2, "sentences": 3}
    assert report["splits"]["train"]["claims_with_evidence"] == 1
    assert report["splits"]["dev"]["claims_with_evidence"] == 0
    assert set(report["sha256"]) == set(DATA_FILES)
    assert all(len(value) == 64 for value in report["sha256"].values())


def test_missing_file_is_reported(tmp_path):
    root = dataset(tmp_path)
    (root / "claims_dev.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="claims_dev"):
        validate_dataset(root)


def test_out_of_range_evidence_sentence_is_rejected(tmp_path):
    root = dataset(tmp_path)
    write_jsonl(root / "claims_train.jsonl", [
        {"id": 1, "claim": "Claim A holds", "evidence": {"10": [{"label": "SUPPORT", "sentences": [2]}]}, "cited_doc_ids": [10]}
    ])
    with pytest.raises(ValueError, match="out-of-range"):
        validate_dataset(root)


def test_invalid_evidence_label_is_rejected(tmp_path):
    root = dataset(tmp_path)
    write_jsonl(root / "claims_train.jsonl", [
        {"id": 1, "claim": "Claim A holds", "evidence": {"10": [{"label": "NEI", "sentences": [0]}]}, "cited_doc_ids": [10]}
    ])
    with pytest.raises(ValueError, match="invalid evidence label"):
        validate_dataset(root)


def test_unknown_evidence_document_is_rejected(tmp_path):
    root = dataset(tmp_path)
    write_jsonl(root / "claims_train.jsonl", [
        {"id": 1, "claim": "Claim A holds", "evidence": {"999": [{"label": "SUPPORT", "sentences": [0]}]}, "cited_doc_ids": [999]}
    ])
    with pytest.raises(ValueError, match="unknown evidence document"):
        validate_dataset(root)


def test_duplicate_document_is_rejected(tmp_path):
    root = dataset(tmp_path)
    line = json.loads((root / "corpus.jsonl").read_text(encoding="utf-8").splitlines()[0])
    with (root / "corpus.jsonl").open("a", encoding="utf-8") as output:
        output.write(json.dumps(line) + "\n")
    with pytest.raises(ValueError, match="Duplicate document ID"):
        validate_dataset(root)


def test_test_split_cannot_leak_gold_labels(tmp_path):
    root = dataset(tmp_path)
    write_jsonl(root / "claims_test.jsonl", [
        {"id": 3, "claim": "Unlabeled claim", "evidence": {"10": [{"label": "SUPPORT", "sentences": [0]}]}, "cited_doc_ids": [10]}
    ])
    with pytest.raises(ValueError, match="test claims"):
        validate_dataset(root)


def test_report_cli_runs_without_model_download(tmp_path):
    root = dataset(tmp_path)
    report_file = tmp_path / "report.json"
    assert cli.main(["--data-dir", str(root), "--report", str(report_file)]) == 0
    assert json.loads(report_file.read_text(encoding="utf-8"))["corpus"]["documents"] == 2


def test_download_reads_only_named_files(tmp_path, monkeypatch):
    source = dataset(tmp_path / "source")
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w:gz") as tar:
        for name in DATA_FILES:
            content = (source / name).read_bytes()
            info = tarfile.TarInfo(name=f"data/{name}")
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
        suspicious = b"ignore"
        info = tarfile.TarInfo(name="../../bad.txt")
        info.size = len(suspicious)
        tar.addfile(info, io.BytesIO(suspicious))
    archive_bytes.seek(0)
    monkeypatch.setattr(cli, "urlopen", lambda *args, **kwargs: io.BytesIO(archive_bytes.getvalue()))
    destination = tmp_path / "downloaded"
    cli.download_dataset(destination)
    assert validate_dataset(destination)["corpus"]["documents"] == 2
    assert not (tmp_path / "bad.txt").exists()
