"""Scientific claim verification endpoints; no model downloads on import."""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from api.verification_service import (
    ScientificVerificationService,
    VerificationUnavailable,
    get_verification_service,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/verify", tags=["Scientific claim verification"])


class ClaimRequest(BaseModel):
    claim: str = Field(min_length=3, max_length=1000)


class CitationSentence(BaseModel):
    sentence_id: int
    text: str


class VerificationSource(BaseModel):
    doc_id: int
    title: str
    retrieval_rank: int
    verdict: str
    nli_score_uncalibrated: float
    nli_probabilities: dict[str, float]
    sentence_ids: list[int]
    evidence: list[CitationSentence]


class ClaimResponse(BaseModel):
    claim: str
    verdict: str
    documents_checked: int
    sources: list[VerificationSource]
    interpretation: str
    corpus: str
    scores_calibrated: bool


@router.get("/status")
def verification_status(service: ScientificVerificationService = Depends(get_verification_service)):
    return service.status()


@router.post("", response_model=ClaimResponse)
def verify_scientific_claim(
    request: ClaimRequest,
    service: ScientificVerificationService = Depends(get_verification_service),
):
    if not request.claim.strip():
        raise HTTPException(status_code=422, detail="Claim cannot be only whitespace")
    try:
        return service.verify(request.claim)
    except VerificationUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (OSError, RuntimeError, ImportError) as error:
        logger.exception("Scientific verification is unavailable")
        raise HTTPException(status_code=503, detail="Verification models are unavailable") from error
