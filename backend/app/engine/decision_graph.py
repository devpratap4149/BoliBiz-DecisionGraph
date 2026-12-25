
import json
from pathlib import Path

from backend.app.engine.rule_engine import evaluate_rule
from backend.app.schemas.decision import (
    ApplicabilityStatus,
    BusinessFact,
    DecisionGraph,
    CompletionStatus,
)


RULES_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "sample_rules.json"
)


def load_rules() -> dict:
    with RULES_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_decision_graph(
    business_facts: list[BusinessFact],
    available_documents: set[str] | None = None,
) -> DecisionGraph:

    config = load_rules()

    facts = {}
    conflicts = set()
    grouped_facts = {}

    for fact in business_facts:
        grouped_facts.setdefault(fact.fact_id, []).append(fact)

    for fact_id, entries in grouped_facts.items():

        confirmed_values = {
            entry.value
            for entry in entries
            if entry.confirmed and entry.value is not None
        }

        if len(confirmed_values) > 1:
            conflicts.add(fact_id)

        elif len(confirmed_values) == 1:
            facts[fact_id] = next(iter(confirmed_values))

    documents = available_documents or set()
    decisions = []

    for rule in config["rules"]:

        decision = evaluate_rule(
            rule,
            facts,
            documents,
        )

        affected_conflicts = (
            set(decision.required_facts) & conflicts
        )

        if affected_conflicts:
            decision.applicability = ApplicabilityStatus.UNRESOLVED
            decision.completion = CompletionStatus.CONFLICTING
            decision.conflicting_facts = sorted(affected_conflicts)

            # A conflict is not the same as missing information.
            decision.missing_information = [
                fact
                for fact in decision.missing_information
                if fact not in affected_conflicts
            ]

            decision.explanation = (
                "Conflicting confirmed answers were received. "
                "Clarification is required before this decision "
                "can be evaluated."
            )

        decisions.append(decision)

    if any(
        d.applicability == ApplicabilityStatus.REQUIRES_HUMAN_REVIEW
        for d in decisions
    ):
        overall_status = ApplicabilityStatus.REQUIRES_HUMAN_REVIEW

    elif any(
        d.applicability == ApplicabilityStatus.UNRESOLVED
        for d in decisions
    ):
        overall_status = ApplicabilityStatus.UNRESOLVED

    elif all(
        d.applicability == ApplicabilityStatus.APPLICABLE
        for d in decisions
    ):
        overall_status = ApplicabilityStatus.APPLICABLE

    else:
        overall_status = ApplicabilityStatus.NOT_APPLICABLE

    return DecisionGraph(
        journey_id=config["journey_id"],
        business_facts=business_facts,
        decisions=decisions,
        overall_status=overall_status,
    )
