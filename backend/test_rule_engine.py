from backend.app.engine.rule_engine import evaluate_rule
from backend.app.schemas.decision import (
    ApplicabilityStatus,
    CompletionStatus,
)

test_rule = {
    "node_id": "TEST-001",
    "title": "Test business condition",
    "rule_id": "RULE-001",
    "version": "1.0",
    "conditions": [
        {
            "fact_id": "business_type",
            "equals": "manufacturing",
        },
        {
            "fact_id": "state",
            "equals": "Uttar Pradesh",
        },
    ],
}

# Test 1: All conditions satisfied
result = evaluate_rule(
    test_rule,
    {
        "business_type": "manufacturing",
        "state": "Uttar Pradesh",
    },
)

assert result.applicability == ApplicabilityStatus.APPLICABLE
print("Test 1 passed: All conditions satisfied.")

# Test 2: A condition is not satisfied
result = evaluate_rule(
    test_rule,
    {
        "business_type": "trading",
        "state": "Uttar Pradesh",
    },
)

assert result.applicability == ApplicabilityStatus.NOT_APPLICABLE
print("Test 2 passed: Condition not satisfied.")

# Test 3: Required information is missing
result = evaluate_rule(
    test_rule,
    {
        "business_type": "manufacturing",
    },
)

assert result.applicability == ApplicabilityStatus.UNRESOLVED
assert result.completion == CompletionStatus.MISSING_INFORMATION
print("Test 3 passed: Missing information detected.")

print("\nAll rule engine tests passed!")