from backend.app.engine.decision_graph import build_decision_graph
from backend.app.schemas.decision import (
    ApplicabilityStatus,
    BusinessFact,
)


# Test 1: Both rules satisfied
facts = [
    BusinessFact(
        fact_id="business_type",
        value="manufacturing",
        source="user",
        confirmed=True,
    ),
    BusinessFact(
        fact_id="state",
        value="Uttar Pradesh",
        source="user",
        confirmed=True,
    ),
]

graph = build_decision_graph(facts)

assert graph.overall_status == ApplicabilityStatus.APPLICABLE
assert len(graph.decisions) == 2

print("Test 1 passed: Both rules satisfied.")


# Test 2: One rule not satisfied
facts = [
    BusinessFact(
        fact_id="business_type",
        value="trading",
        source="user",
        confirmed=True,
    ),
    BusinessFact(
        fact_id="state",
        value="Uttar Pradesh",
        source="user",
        confirmed=True,
    ),
]

graph = build_decision_graph(facts)

assert graph.overall_status == ApplicabilityStatus.NOT_APPLICABLE

print("Test 2 passed: Failed condition detected.")


# Test 3: One required fact is unconfirmed
facts = [
    BusinessFact(
        fact_id="business_type",
        value="manufacturing",
        source="user",
        confirmed=True,
    ),
    BusinessFact(
        fact_id="state",
        value="Uttar Pradesh",
        source="user",
        confirmed=False,
    ),
]

graph = build_decision_graph(facts)

assert graph.overall_status == ApplicabilityStatus.UNRESOLVED

print("Test 3 passed: Unconfirmed fact blocked from evaluation.")

print("\nAll DecisionGraph tests passed!")


# Test 4: Conflicting confirmed facts
facts = [
    BusinessFact(
        fact_id="business_type",
        value="manufacturing",
        source="user",
        confirmed=True,
    ),
    BusinessFact(
        fact_id="business_type",
        value="trading",
        source="user",
        confirmed=True,
    ),
    BusinessFact(
        fact_id="state",
        value="Uttar Pradesh",
        source="user",
        confirmed=True,
    ),
]

graph = build_decision_graph(facts)

assert graph.overall_status == ApplicabilityStatus.UNRESOLVED

business_type_decision = next(
    d for d in graph.decisions
    if d.node_id == "DEMO-001"
)

assert business_type_decision.completion.value == "CONFLICTING"
assert "business_type" in business_type_decision.conflicting_facts

print("Test 4 passed: Conflicting facts detected and blocked.")