
import unittest

from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


class TestBoliBizAPI(unittest.TestCase):

    def test_health_endpoint(self):
        response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "healthy")

    def test_satisfied_decision(self):
        payload = {
            "business_facts": [
                {
                    "fact_id": "business_type",
                    "value": "manufacturing",
                    "source": "user",
                    "confirmed": True
                },
                {
                    "fact_id": "state",
                    "value": "Uttar Pradesh",
                    "source": "user",
                    "confirmed": True
                }
            ],
            "available_documents": [
                "business_registration_proof"
            ]
        }

        response = client.post(
            "/api/v1/decision/evaluate",
            json=payload
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["overall_status"], "APPLICABLE")
        self.assertEqual(
            data["decisions"][0]["completion"],
            "SATISFIED"
        )

    def test_missing_document(self):
        payload = {
            "business_facts": [
                {
                    "fact_id": "business_type",
                    "value": "manufacturing",
                    "source": "user",
                    "confirmed": True
                },
                {
                    "fact_id": "state",
                    "value": "Uttar Pradesh",
                    "source": "user",
                    "confirmed": True
                }
            ],
            "available_documents": []
        }

        response = client.post(
            "/api/v1/decision/evaluate",
            json=payload
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(
            data["decisions"][0]["completion"],
            "MISSING_DOCUMENT"
        )

    def test_conflicting_facts(self):
        payload = {
            "business_facts": [
                {
                    "fact_id": "business_type",
                    "value": "manufacturing",
                    "source": "user",
                    "confirmed": True
                },
                {
                    "fact_id": "business_type",
                    "value": "trading",
                    "source": "user",
                    "confirmed": True
                },
                {
                    "fact_id": "state",
                    "value": "Uttar Pradesh",
                    "source": "user",
                    "confirmed": True
                }
            ],
            "available_documents": []
        }

        response = client.post(
            "/api/v1/decision/evaluate",
            json=payload
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(
            data["decisions"][0]["completion"],
            "CONFLICTING"
        )
        self.assertEqual(data["overall_status"], "UNRESOLVED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
