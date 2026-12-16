"""Automated unit tests for Phase 6 (Jenus Identity) & Phase 7 (FastAPI + Cleaned UI)."""

import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from chatbot.backend.server import app  # noqa: E402


class TestJenusChatbot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_frontend_ui_served_without_ide_nav(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("JENUS", res.text)
        self.assertNotIn("jenusIdeNav", res.text)
        self.assertEqual(self.client.get("/styles.css").status_code, 200)
        self.assertEqual(self.client.get("/app.js").status_code, 200)

    def test_health_and_identity(self):
        h = self.client.get("/api/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["model"], "Jenus")
        self.assertEqual(h.json()["powered_by"], "Scryvian AI")

        ident = self.client.get("/api/identity")
        self.assertEqual(ident.status_code, 200)
        self.assertEqual(ident.json()["name"], "Jenus")

    def test_chat_and_stream_and_history(self):
        sid = "unit_test_session"
        res = self.client.post("/api/chat", json={"message": "Hello Jenus", "session_id": sid})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["model"], "Jenus")
        self.assertGreater(data["usage"]["total_tokens"], 0)

        hist = self.client.get(f"/api/conversations/{sid}")
        self.assertEqual(hist.status_code, 200)
        self.assertGreaterEqual(len(hist.json()["messages"]), 2)

        stream_res = self.client.post("/api/chat/stream", json={"message": "Stream test", "session_id": sid})
        self.assertEqual(stream_res.status_code, 200)
        self.assertIn('"done": true', stream_res.text)

        del_res = self.client.delete(f"/api/conversations/{sid}")
        self.assertEqual(del_res.status_code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
