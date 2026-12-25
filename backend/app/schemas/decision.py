from enum import Enum
from pydantic import BaseModel, Field
from typing import Optional


class ApplicabilityStatus(str, Enum):
    APPLICABLE = "APPLICABLE"
    CONDITIONAL = "CONDITIONAL"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNRESOLVED = "UNRESOLVED"
    REQUIRES_HUMAN_REVIEW = "REQUIRES_HUMAN_REVIEW"


class CompletionStatus(str, Enum):
    SATISFIED = "SATISFIED"
    NOT_SATISFIED = "NOT_SATISFIED"
    MISSING_INFORMATION = "MISSING_INFORMATION"
    MISSING_DOCUMENT = "MISSING_DOCUMENT"
    CONFLICTING = "CONFLICTING"
    NOT_CHECKED = "NOT_CHECKED"


class BusinessFact(BaseModel):
    fact_id: str
    value: Optional[str] = None
    source: Optional[str] = None
    confirmed: bool = False


class EvidenceReference(BaseModel):
    source_name: str
    source_url: Optional[str] = None
    section: Optional[str] = None
    retrieved_at: Optional[str] = None


class DecisionNode(BaseModel):
    node_id: str
    title: str
    applicability: ApplicabilityStatus
    completion: CompletionStatus
    explanation: str
    required_facts: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    conflicting_facts: list[str] = Field(default_factory=list)
    missing_documents: list[str] = Field(default_factory=list)
    evidence: list[EvidenceReference] = Field(default_factory=list)
    rule_id: Optional[str] = None
    rule_version: Optional[str] = None


class DecisionGraph(BaseModel):
    journey_id: str
    business_facts: list[BusinessFact] = Field(default_factory=list)
    decisions: list[DecisionNode] = Field(default_factory=list)
    overall_status: ApplicabilityStatus = ApplicabilityStatus.UNRESOLVED