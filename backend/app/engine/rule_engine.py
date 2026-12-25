
from typing import Any

from backend.app.schemas.decision import (
    ApplicabilityStatus,
    CompletionStatus,
    DecisionNode,
)


def evaluate_rule(
    rule: dict[str, Any],
    business_facts: dict[str, Any],
    available_documents: set[str] | None = None,
) -> DecisionNode:
    """
    Evaluate business conditions and required documents.
    """

    node_id = rule["node_id"]
    title = rule["title"]
    conditions = rule.get("conditions", [])
    required_documents = rule.get("required_documents", [])

    available_documents = available_documents or set()

    missing_information = []
    failed_conditions = []

    for condition in conditions:
        fact_id = condition["fact_id"]
        expected_value = condition["equals"]

        if fact_id not in business_facts:
            missing_information.append(fact_id)
            continue

        if business_facts[fact_id] != expected_value:
            failed_conditions.append(fact_id)

    missing_documents = [
        document
        for document in required_documents
        if document not in available_documents
    ]

    # Missing facts take priority over document checks.
    if missing_information:
        applicability = ApplicabilityStatus.UNRESOLVED
        completion = CompletionStatus.MISSING_INFORMATION
        explanation = "Required business information is missing."

    elif failed_conditions:
        applicability = ApplicabilityStatus.NOT_APPLICABLE
        completion = CompletionStatus.NOT_SATISFIED
        explanation = "One or more required conditions are not met."

    elif missing_documents:
        applicability = ApplicabilityStatus.APPLICABLE
        completion = CompletionStatus.MISSING_DOCUMENT
        explanation = (
            "Business conditions are satisfied, "
            "but required documents are missing."
        )

    # else:
    #     applicability = ApplicabilityStatus.APPLICABLE
    #     completion = CompletionStatus.NOT_CHECKED
    #     explanation = "All configured rule conditions are satisfied."


    else:
        applicability = ApplicabilityStatus.APPLICABLE
        completion = CompletionStatus.SATISFIED
        explanation = (
            "All configured conditions are satisfied "
            "and required document IDs are present."
        )

    return DecisionNode(
        node_id=node_id,
        title=title,
        applicability=applicability,
        completion=completion,
        explanation=explanation,
        required_facts=[c["fact_id"] for c in conditions],
        missing_information=missing_information,
        missing_documents=missing_documents,
        rule_id=rule.get("rule_id"),
        rule_version=rule.get("version"),
    )
