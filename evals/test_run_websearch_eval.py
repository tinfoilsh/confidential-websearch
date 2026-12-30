import json
import tempfile
import unittest
from pathlib import Path

import httpx

from analyze_websearch_eval import analyze_file
from run_websearch_eval import build_body, enumerate_cases, fetch_catalog, run_case


class WebSearchEvalTest(unittest.TestCase):
    def test_long_answers_have_room_for_reasoning_on_both_apis(self):
        models = {"gpt-oss-120b": {"endpoints": ["/v1/chat/completions", "/v1/responses"]}}
        cases = enumerate_cases(models, ["medium"], ["long-answer"])
        self.assertEqual(len(cases), 4)
        for case in cases:
            body = build_body(case, "Question", None)
            field = "max_completion_tokens" if case.endpoint == "chat" else "max_output_tokens"
            self.assertEqual(body[field], 16384)
            self.assertNotIn("reasoning_effort", body)
            self.assertNotIn("reasoning", body)

    def test_catalog_drives_requests_and_saved_answers_on_both_apis(self):
        endpoints = ["/v1/chat/completions", "/v1/responses"]
        model = {
            "id": "gpt-oss-120b", "type": "chat", "tool_calling": True,
            "endpoints": endpoints, "supported_efforts": ["low", "high"],
        }

        def respond(request):
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [model]})
            body = json.loads(request.content)
            if request.url.path == endpoints[0]:
                self.assertEqual(body["reasoning_effort"], "low")
                options = body["web_search_options"]
                budget = body["max_completion_tokens"]
                data = {"choices": [{"message": {"content": "Answer"}}]}
                delta = {"choices": [{"delta": {"content": "Answer"}}]}
            else:
                self.assertEqual(request.url.path, endpoints[1])
                self.assertEqual(body["reasoning"], {"effort": "low"})
                options = body["tools"][0]
                budget = body["max_output_tokens"]
                data = {"output": [{"type": "message", "content": [{"text": "Answer"}]}]}
                delta = {"type": "response.output_text.delta", "delta": "Answer"}
            self.assertEqual(budget, 4096)
            self.assertEqual(options["filters"]["allowed_domains"], ["python.org"])
            self.assertEqual(options["max_content_chars"], 1500)
            if body["stream"]:
                return httpx.Response(200, text=f"data: {json.dumps(delta)}\n\ndata: [DONE]\n\n")
            return httpx.Response(200, json=data)

        with tempfile.TemporaryDirectory() as directory, httpx.Client(transport=httpx.MockTransport(respond)) as client:
            raw = Path(directory) / "raw"
            raw.mkdir()
            models = fetch_catalog(client, "https://example.org/v1/models")
            cases = enumerate_cases(models, ["low", "medium", "high"], ["domains"])
            self.assertEqual(len(cases), 4)
            for case in cases:
                run_case(client, "https://example.org", "", case, "Question", raw, None, 1500)
            rows = [analyze_file(directory, f.name) for f in raw.iterdir() if f.suffix in {".json", ".sse"}]
            self.assertEqual(len(rows), 4)
            for row in rows:
                self.assertEqual((row["question"], row["content"], row["ctx"]), ("Question", "Answer", "medium"))
