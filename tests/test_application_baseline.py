import pytest

from scripts.application_baseline import summarize, validate_response


def response(title="BERT"):
    evidence = {"paper_title": title, "page_number": 2, "chunk_id": "bert_2_1", "text": "example"}
    return {"answer": "example", "citations": [dict(evidence)], "evidence_used": [evidence]}


def test_valid_scope():
    assert validate_response(response(), ["BERT"]) == {"accepted_chunks": 1, "citations": 1}


def test_abstention():
    assert validate_response({"answer": "insufficient", "citations": [], "evidence_used": []})["citations"] == 0


def test_wrong_scope():
    with pytest.raises(ValueError, match="scope"):
        validate_response(response("LoRA"), ["BERT"])


def test_wrong_citation():
    value = response()
    value["citations"][0]["chunk_id"] = "unknown"
    with pytest.raises(ValueError, match="Citation"):
        validate_response(value)


def test_missing_evidence():
    value = response()
    del value["evidence_used"]
    with pytest.raises(ValueError, match="evidence_used"):
        validate_response(value)


def test_failed_requests_excluded_from_latency():
    result = summarize([{"ok": True, "seconds": 2}, {"ok": True, "seconds": 4}, {"ok": False, "seconds": .1}])
    assert result["median_seconds"] == 3
    assert result["p95_seconds_nearest_rank"] == 4
    assert result["failed"] == 1
    assert summarize([{"ok": False, "seconds": .1}])["median_seconds"] is None
