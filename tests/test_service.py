import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.config import Settings, DEFAULT_MODEL
from backend.engines import (Answer, FixtureEngine, LocalEngine, RemoteEngine,
                             InputValidationError, best_span, span_answer,
                             normalize_remote_answer)
from backend.fixtures import EXAMPLES
from backend.main import create_app
from frontend.app import ask


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(Settings()))

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["mode"], "fixture")

    def test_readiness(self):
        self.assertEqual(self.client.get("/ready").json()["status"], "ready")
        cold = TestClient(create_app(Settings(mode="local")))
        self.assertEqual(cold.get("/ready").status_code, 503)
        self.assertEqual(cold.get("/health").status_code, 200)
        remote = TestClient(create_app(Settings(mode="api")))
        self.assertEqual(remote.get("/ready").status_code, 503)
        configured = TestClient(create_app(Settings(mode="api", hf_token="dummy")))
        self.assertEqual(configured.get("/ready").json()["status"], "configured")

    def test_answer_examples(self):
        for context, question, expected in EXAMPLES:
            with self.subTest(question=question):
                r = self.client.post("/qa",json={"context":context,"question":question})
                self.assertEqual(r.status_code,200)
                data=r.json()
                self.assertEqual(data["answer"],expected)
                self.assertEqual(data["status"],"answered" if expected else "no_answer")
                self.assertEqual(data["mode"],"fixture")
                if expected:
                    self.assertEqual(context[data["start"]:data["end"]],expected)
                else:
                    self.assertIsNone(data["start"])
                    self.assertIsNone(data["end"])

    def test_validation(self):
        for payload in ({"context":"","question":"Q"},
                        {"context":"x","question":"  "},
                        {"context":"x"*8001,"question":"Q"},
                        {"context":"x","question":"Q"*513},
                        {"context":"x"}):
            with self.subTest(length=len(str(payload))):
                self.assertEqual(self.client.post("/qa",json=payload).status_code,422)

    def test_unknown_fixture_abstains(self):
        r=self.client.post("/qa",json={"context":"Paris is a city.","question":"What is Paris?"})
        self.assertEqual(r.json()["status"],"no_answer")

    def test_metrics_track_outcomes(self):
        for c,q,_ in EXAMPLES:
            self.client.post("/qa",json={"context":c,"question":q})
        result=self.client.get("/metrics")
        self.assertEqual(result.status_code,200)
        self.assertIn('qa_requests_total{mode="fixture",result="answered"} 3',result.text)
        self.assertIn('qa_requests_total{mode="fixture",result="no_answer"} 1',result.text)
        self.assertIn('qa_request_duration_seconds_count{mode="fixture"} 4',result.text)

    def test_inference_failure_hides_sensitive_details(self):
        class Broken:
            name=DEFAULT_MODEL
            loaded=True
            def answer(self,*args):
                raise RuntimeError("private token should not be emitted")
        client=TestClient(create_app(Settings(mode="api", hf_token="dummy"),Broken()))
        with self.assertLogs("qa-service",level="WARNING") as log:
            r=client.post("/qa",json={"context":"private context","question":"private question"})
        self.assertEqual(r.status_code,502)
        self.assertNotIn("private",r.text)
        self.assertNotIn("private"," ".join(log.output))
        self.assertIn('result="error"} 1',client.get("/metrics").text)

    def test_missing_api_token(self):
        client=TestClient(create_app(Settings(mode="api")))
        response=client.post("/qa",json={"context":"c","question":"q"})
        self.assertEqual(response.status_code,503)

    def test_model_input_validation(self):
        class Engine:
            name="test"
            loaded=True
            def answer(self,*args):
                raise InputValidationError("Question exceeds token limit")
        client=TestClient(create_app(Settings(mode="local"),Engine()))
        self.assertEqual(client.post("/qa",json={"context":"c","question":"q"}).status_code,422)

    def test_mock_local_service(self):
        class Engine:
            name=DEFAULT_MODEL
            loaded=True
            def answer(self,c,q):
                return span_answer(c,"Gradio")
        c,q,_=EXAMPLES[0]
        response=TestClient(create_app(Settings(mode="local"),Engine())).post(
            "/qa",json={"context":c,"question":q})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()["answer"],"Gradio")
        self.assertEqual(response.json()["mode"],"local")

    def test_settings_guard(self):
        with self.assertRaises(ValueError):
            Settings(mode="unknown")
        with self.assertRaises(ValueError):
            Settings(device="invalid")
        self.assertNotIn("sample-secret",repr(Settings(hf_token="sample-secret")))


class EngineTests(unittest.TestCase):
    def test_exact_span(self):
        a=span_answer("A B C","B",score=.6)
        self.assertEqual(a,Answer("B",2,3,.6))

    def test_invalid_span(self):
        for start,end,text in ((-1,2,"A"),(0,3,"B"),(0,9,"A B")):
            with self.assertRaises(ValueError):
                span_answer("A B",text,start,end)

    def test_invalid_score(self):
        with self.assertRaises(ValueError):
            span_answer("A","A",score=float("nan"))

    def test_remote_response_shapes(self):
        for result in ({"answer":"B","start":2,"end":3,"score":.9},
                       SimpleNamespace(answer="B",start=2,end=3,score=.9)):
            self.assertEqual(normalize_remote_answer("A B",result),Answer("B",2,3,.9))

    def test_remote_invalid_response(self):
        with self.assertRaises(ValueError):
            normalize_remote_answer("A",{"error":"no API"})
        with self.assertRaises(ValueError):
            normalize_remote_answer("A",{"answer":"invented"})

    def test_span_excludes_question_tokens(self):
        best,null=best_span(
            [1,99,1,8,1,99],[1,99,1,2,7,99],
            [(0,0),(0,4),(0,0),(0,3),(4,7),(0,0)],
            [None,0,None,1,1,None],0)
        self.assertEqual(best,(15.0,0,7))
        self.assertEqual(null,2)

    def test_span_max_length(self):
        best,_=best_span([0,10,1],[0,1,10],[(0,0),(0,1),(2,3)],
                         [None,1,1],0,max_tokens=1)
        self.assertEqual(best,(11.0,0,1))

    def test_lazy_local_creation(self):
        self.assertFalse(LocalEngine(Settings(mode="local")).loaded)

    def test_frontend_empty_input(self):
        self.assertIn("Enter both",ask("", "Q")[1])


if __name__ == "__main__":
    unittest.main()
