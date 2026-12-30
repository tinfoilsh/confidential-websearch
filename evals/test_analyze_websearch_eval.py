import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import analyze_websearch_eval as analyzer


class JudgePromptTest(unittest.TestCase):
    def test_full_answer_and_all_citations_reach_judge(self):
        answer = "Supporting detail. " * 150 + "Final conclusion."
        citations = [
            {"title": f"Source {i}: " + "long title " * 10 + "end", "url": f"https://example.org/{i}/"}
            for i in range(12)
        ]
        message = {
            "content": answer,
            "annotations": [{"url_citation": citation} for citation in citations],
        }
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw"
            raw.mkdir()
            response = raw / "gpt-oss-120b__chat__stream-false__ctx-medium__search.json"
            response.write_text(json.dumps({"choices": [{"message": message}]}))
            result = analyzer.analyze_file(directory, response.name)

        prompt = analyzer.build_judge_prompt(result)
        self.assertIn(answer, prompt)
        self.assertEqual(result["annotation_details"], citations)
        for citation in citations:
            self.assertIn(f"{citation['title']} ({citation['url']})", prompt)

    def test_streamed_citations_are_merged_without_repeating_final_annotations(self):
        first = {"url": "https://example.org/one", "title": "One"}
        second = {"url": "https://example.org/two", "title": "Two"}
        call = {"type": "web_search_call", "id": "search"}
        events = [
            {"type": "response.output_item.added", "item": call},
            {"type": "response.output_text.delta", "delta": "Answer"},
            {"type": "response.output_text.annotation.added", "annotation": first},
            {"type": "response.output_text.annotation.added", "annotation": second},
            {"type": "response.completed", "response": {"output": [
                call, {"type": "message", "content": [{"annotations": [first]}]},
            ]}},
        ]
        stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        answer, citations, calls, error = analyzer.parse_stream(stream, "responses")
        self.assertIsNone(error)
        self.assertEqual(answer, "Answer")
        self.assertEqual(citations, [first, second])
        self.assertEqual(calls, [call])

    def test_location_requires_evidence(self):
        assertion = analyzer.run_assertion("location", "Seattle weather", [], [{}], None, None)
        self.assertFalse(assertion["pass"])

    def test_failed_response_is_not_graded_as_a_complete_answer(self):
        events = [
            {"type": "response.output_text.delta", "delta": "Partial answer"},
            {"type": "response.failed", "response": {"error": {"message": "max_output_tokens"}}},
        ]
        stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        answer, _, _, error = analyzer.parse_stream(stream, "responses")
        self.assertIsNone(answer)
        self.assertEqual(error, "max_output_tokens")


class JudgeResponseTest(unittest.TestCase):
    grade = {
        "correctness": 3, "cited_support": 2, "helpfulness": 3,
        "verdict": "good", "notes": "One claim needs a citation.",
    }

    def evaluate(self, grade, finish="stop"):
        choice = {"message": {"content": json.dumps(grade)}, "finish_reason": finish}
        response = io.BytesIO(json.dumps({"choices": [choice]}).encode())
        with patch("urllib.request.urlopen", return_value=response) as send:
            result = analyzer.grade_with_llm(
                {"question": "When?", "content": "Yesterday."}, "",
                analyzer.DEFAULT_JUDGE_MODEL, analyzer.DEFAULT_JUDGE_ENDPOINT, analyzer.DEFAULT_JUDGE_TIMEOUT,
            )
        return result, json.loads(send.call_args.args[0].data)

    def test_judge_requests_and_validates_the_same_grade(self):
        result, request = self.evaluate(self.grade)
        self.assertEqual(request["response_format"]["type"], "json_schema")
        self.assertEqual(set(request["response_format"]["json_schema"]["schema"]["required"]), set(self.grade))
        self.assertEqual(result, {**self.grade, "model": request["model"], "skipped": False})

    def test_rate_limit_honors_retry_after_and_stops_at_budget(self):
        def limited(retry_after):
            return urllib.error.HTTPError(analyzer.DEFAULT_JUDGE_ENDPOINT, 429, "busy", {"Retry-After": retry_after}, None)

        args = ({"question": "When?", "content": "Today."}, "", analyzer.DEFAULT_JUDGE_MODEL,
                analyzer.DEFAULT_JUDGE_ENDPOINT, analyzer.DEFAULT_JUDGE_TIMEOUT)
        choice = {"message": {"content": json.dumps(self.grade)}, "finish_reason": "stop"}
        for header in ("7", "Thu, 01 Jan 1970 00:00:07 GMT"):
            response = io.BytesIO(json.dumps({"choices": [choice]}).encode())
            with patch("time.time", return_value=0), patch("time.sleep") as wait, \
                    patch("urllib.request.urlopen", side_effect=[limited(header), response]):
                result = analyzer.grade_with_llm(*args)
                wait.assert_called_once_with(7)
                self.assertEqual(result["verdict"], self.grade["verdict"])
        with patch("time.sleep"), patch("urllib.request.urlopen", side_effect=limited("7")) as send:
            result = analyzer.grade_with_llm(*args)
            self.assertEqual(send.call_count, analyzer.JUDGE_MAX_RETRIES + 1)
            self.assertIn("429", result["error"])

    def test_invalid_or_incomplete_grades_do_not_become_scores(self):
        for grade, finish in [
            ({}, "stop"),
            ({**self.grade, "correctness": 4}, "stop"),
            ({**self.grade, "helpfulness": "3"}, "stop"),
            ({**self.grade, "verdict": "invalid"}, "stop"),
            (self.grade, "length"),
        ]:
            with self.subTest(grade=grade, finish=finish):
                result, _ = self.evaluate(grade, finish)
                self.assertTrue(result["skipped"])
                self.assertTrue(result["error"])
                self.assertNotIn("verdict", result)
                self.assertNotIn("correctness", result)
