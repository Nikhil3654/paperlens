import json
from pathlib import Path

import numpy as np

from src.pdf_index_cache import fingerprint, get_or_build


class Index:
    def __init__(self, count, dim):
        self.ntotal = count
        self.d = dim


def fake_reader(path):
    x = json.loads(Path(path).read_text())
    return Index(x["count"], x["dim"])


def fake_writer(index, path):
    Path(path).write_text(json.dumps({"count": index.ntotal, "dim": index.d}))


def setup(tmp_path):
    file = tmp_path / "bert.pdf"
    file.write_bytes(b"pdf file, fixture data")
    papers = [{"path": str(file), "title": "BERT"}]
    seen = {"read": 0, "encode": 0}
    def read_pages(_):
        seen["read"] += 1
        return [{"text": "BERT model", "page_number": 1, "file_name": "bert.pdf", "paper_title": "BERT"}]
    def chunk_pages(*, pages, chunk_size, overlap):
        assert (chunk_size, overlap) == (220, 40)
        return [{"text": "BERT model", "chunk_id": "bert_1_1", "page_number": 1, "paper_title": "BERT"}]
    def embed(texts):
        seen["encode"] += 1
        return np.ones((len(texts), 4), dtype=np.float32)
    def build(vectors):
        return Index(*vectors.shape)
    def run(rev="abc"):
        return get_or_build(papers, "BAAI/bge-small-en-v1.5", rev, read_pages, chunk_pages,
                            embed, build, fake_reader, fake_writer, tmp_path / "cache")
    return file, seen, run


def test_first_build_then_reuse_without_reencoding(tmp_path):
    _, seen, run = setup(tmp_path)
    assert run()[-1] is False
    assert run()[-1] is True
    assert seen == {"read": 1, "encode": 1}


def test_pdf_change_invalidates(tmp_path):
    file, seen, run = setup(tmp_path)
    run()
    file.write_bytes(b"another content")
    assert run()[-1] is False
    assert seen["encode"] == 2


def test_model_revision_change_invalidates(tmp_path):
    _, seen, run = setup(tmp_path)
    run("a")
    assert run("b")[-1] is False
    assert seen["encode"] == 2


def test_corrupted_embeddings_rebuild(tmp_path):
    _, seen, run = setup(tmp_path)
    run()
    target = next((tmp_path / "cache").glob("*/embeddings.npy"))
    target.write_bytes(b"not an array")
    assert run()[-1] is False
    assert seen["encode"] == 2


def test_corrupted_index_rebuild(tmp_path):
    _, seen, run = setup(tmp_path)
    run()
    target = next((tmp_path / "cache").glob("*/index.faiss"))
    target.write_text("invalid")
    assert run()[-1] is False
    assert seen["encode"] == 2


def test_source_title_part_of_fingerprint(tmp_path):
    f = tmp_path / "x.pdf"
    f.write_bytes(b"x")
    assert fingerprint([{"path":str(f), "title":"A"}], "M", "r") != fingerprint([{"path":str(f), "title":"B"}], "M", "r")
