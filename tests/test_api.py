import unittest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from app.main import app
from app.api import routes
from app.models.schemas import QuizQuestion, QuizResponse
from app.services.chatbot_service import _normalize_quiz_payload
from app.services.transcript_service import CaptionsUnavailableError
from app.services.vector_store import IndexedVideo


class TestYouTubeBotBackendAPI(unittest.TestCase):
    def setUp(self):
        routes.vector_store_manager.clear()
        self.client = TestClient(app)

    def test_health_endpoint(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"status": "healthy", "service": "youtube-bot-backend"})

    def test_video_status_not_processed(self):
        res = self.client.get("/api/video/dQw4w9WgXcQ/status")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(
            res.json(),
            {
                "video_id": "dQw4w9WgXcQ",
                "processed": False,
                "status": "not_processed",
                "chunk_count": 0,
            },
        )

    def test_process_video_invalid_id(self):
        res = self.client.post("/api/video/process", json={"video_id": "bad"})
        self.assertEqual(res.status_code, 422)

    @patch.object(routes.vector_store_manager, "index_video")
    @patch.object(routes.transcript_service, "fetch_transcript")
    def test_process_video_success(self, mock_fetch, mock_index):
        mock_fetch.return_value = {
            "source": "youtube",
            "segments": [{"text": "Hello", "start": 0.0, "end": 2.0}],
            "text": "[00:00] Hello",
        }
        mock_index.return_value = IndexedVideo(
            video_id="dQw4w9WgXcQ",
            retriever=MagicMock(),
            transcript_text="[00:00] Hello",
            chunk_count=1,
            source="youtube",
        )

        res = self.client.post("/api/video/process", json={"video_id": "dQw4w9WgXcQ"})
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["status"], "success")
        self.assertEqual(body["chunk_count"], 1)

    @patch.object(routes.transcript_service, "fetch_transcript")
    def test_process_video_captions_unavailable(self, mock_fetch):
        mock_fetch.side_effect = CaptionsUnavailableError("No captions")
        res = self.client.post("/api/video/process", json={"video_id": "dQw4w9WgXcQ"})
        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.json()["detail"]["code"], "CAPTIONS_UNAVAILABLE")

    def test_chat_requires_processed_video(self):
        res = self.client.post(
            "/api/chat",
            json={"video_id": "dQw4w9WgXcQ", "question": "What is this about?"},
        )
        self.assertEqual(res.status_code, 400)
        self.assertEqual(res.json()["detail"]["code"], "NOT_INITIALIZED")

    @patch.object(routes.chatbot_service, "answer_question")
    def test_chat_success_and_rate_limit(self, mock_answer):
        routes.vector_store_manager._store["dQw4w9WgXcQ"] = IndexedVideo(
            video_id="dQw4w9WgXcQ",
            retriever=MagicMock(),
            transcript_text="[00:12] FastAPI middleware explained.",
            chunk_count=1,
        )

        mock_answer.return_value = "Middleware is explained at [00:12]."
        res = self.client.post(
            "/api/chat",
            json={"video_id": "dQw4w9WgXcQ", "question": "Where is middleware?"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["answer"], "Middleware is explained at [00:12].")

        mock_answer.side_effect = RuntimeError("429 Too Many Requests: rate limit exceeded")
        res_rl = self.client.post(
            "/api/chat",
            json={"video_id": "dQw4w9WgXcQ", "question": "Another question"},
        )
        self.assertEqual(res_rl.status_code, 429)
        self.assertEqual(res_rl.json()["detail"]["code"], "RATE_LIMIT")

    @patch.object(routes.summarizer_service, "summarize")
    def test_summarize_success(self, mock_summarize):
        routes.vector_store_manager._store["dQw4w9WgXcQ"] = IndexedVideo(
            video_id="dQw4w9WgXcQ",
            retriever=MagicMock(),
            transcript_text="[00:00] Intro\n[01:30] Core concepts",
            chunk_count=1,
        )
        mock_summarize.return_value = "TL;DR\n- [00:00] Intro\n- [01:30] Core concepts"

        res = self.client.post(
            "/api/video/summarize",
            json={"video_id": "dQw4w9WgXcQ", "style": "detailed"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["style"], "detailed")
        self.assertIn("[00:00]", res.json()["summary"])

    @patch.object(routes.chatbot_service, "generate_quiz")
    def test_chat_quiz_returns_structured_json(self, mock_quiz):
        routes.vector_store_manager._store["dQw4w9WgXcQ"] = IndexedVideo(
            video_id="dQw4w9WgXcQ",
            retriever=MagicMock(),
            transcript_text="[00:15] Stoicism focuses on what you can control.",
            chunk_count=1,
        )
        mock_quiz.return_value = QuizResponse(
            type="quiz",
            questions=[
                QuizQuestion(
                    id=1,
                    question="What does Stoicism focus on?",
                    options=["Wealth", "What you can control", "Fame", "Luck"],
                    correct_index=1,
                    explanation="The speaker states Stoicism focuses on what you can control.",
                    timestamp="00:15",
                )
            ],
        )

        res = self.client.post(
            "/api/chat",
            json={"video_id": "dQw4w9WgXcQ", "question": "/quiz"},
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["type"], "quiz")
        self.assertEqual(len(body["questions"]), 1)
        self.assertEqual(body["questions"][0]["correct_index"], 1)
        self.assertEqual(body["questions"][0]["timestamp"], "00:15")

    def test_normalize_quiz_payload_strips_fences(self):
        raw = """```json
        {
          "type": "quiz",
          "questions": [
            {
              "id": 1,
              "question": "Sample?",
              "options": ["A. One", "B. Two", "C. Three", "D. Four"],
              "correct_index": 2,
              "explanation": "From transcript.",
              "timestamp": "[01:23]"
            }
          ]
        }
        ```"""
        parsed = _normalize_quiz_payload(raw)
        self.assertEqual(parsed.type, "quiz")
        self.assertEqual(parsed.questions[0].options, ["One", "Two", "Three", "Four"])
        self.assertEqual(parsed.questions[0].correct_index, 2)
        self.assertEqual(parsed.questions[0].timestamp, "01:23")


if __name__ == "__main__":
    unittest.main()
