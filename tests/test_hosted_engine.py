"""Hosted integration contract tests, with no real API token or network calls."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from backend.config import Settings, DEFAULT_MODEL
from backend.fixtures import EXAMPLES
from backend.main import create_app


class HostedIntegrationTests(unittest.TestCase):
    def test_remote_engine_request_and_response(self):
        context, question, expected = EXAMPLES[0]
        start = context.index(expected)
        remote_client = Mock()
        remote_client.question_answering.return_value = SimpleNamespace(
            answer=expected, start=start, end=start+len(expected), score=0.95)
        factory = Mock(return_value=remote_client)
        fake_module = SimpleNamespace(InferenceClient=factory)
        with patch.dict(sys.modules, {"huggingface_hub": fake_module}):
            app = create_app(Settings(mode="api", hf_token="mock-only"))
            response = TestClient(app).post("/qa",json={"context":context,"question":question})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["mode"], "api")
        self.assertEqual(data["answer"], expected)
        self.assertEqual(data["score"], 0.95)
        factory.assert_called_once_with(model=DEFAULT_MODEL, token="mock-only",
                                        provider="hf-inference", timeout=45)
        remote_client.question_answering.assert_called_once_with(question=question, context=context)

    def test_remote_provider_error_is_sanitized(self):
        remote_client = Mock()
        remote_client.question_answering.side_effect = RuntimeError("mock private provider payload")
        factory = Mock(return_value=remote_client)
        with patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(InferenceClient=factory)}):
            client = TestClient(create_app(Settings(mode="api", hf_token="mock-only")))
            response = client.post("/qa", json={"context":"Example passage","question":"Question?"})
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("mock private", response.text)
        self.assertIn('result="error"} 1', client.get("/metrics").text)


if __name__ == "__main__":
    unittest.main()
