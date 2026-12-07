import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import requests

from meshy import API_URL, USER_AGENT, generate_glb


def response(task, retry_after=None):
    result = MagicMock()
    result.json.return_value = task
    result.headers = {} if retry_after is None else {"Retry-After": retry_after}
    return result


class GenerateGLBTest(unittest.TestCase):
    @patch("meshy.time.sleep")
    @patch("meshy.requests.request")
    def test_submits_polls_and_downloads_glb_without_sending_key_to_asset_host(
        self, request, sleep
    ):
        url = "https://assets.meshy.ai/model.glb"
        done = {
            "id": "test-task",
            "status": "SUCCEEDED",
            "output": {"model_urls": {"glb": url}},
        }
        download = MagicMock()
        download.__enter__.return_value.iter_content.return_value = [b"glTF", b"model"]
        request.side_effect = [
            response({"id": "test-task", "status": "PENDING"}, "2"),
            response({"id": "test-task", "status": "IN_PROGRESS"}),
            response(done),
            download,
        ]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.glb"
            self.assertEqual(generate_glb("fake-key", "A teapot", str(path)), done)
            self.assertEqual(path.read_bytes(), b"glTFmodel")

        headers = {"User-Agent": USER_AGENT, "Authorization": "Bearer fake-key"}
        self.assertEqual(
            request.call_args_list,
            [
                call(
                    "POST",
                    f"{API_URL}/text-to-3d",
                    timeout=30,
                    headers=headers,
                    json={
                        "prompt": "A teapot",
                        "ai_model": "latest",
                        "should_texture": False,
                        "target_formats": ["glb"],
                    },
                ),
                call("GET", f"{API_URL}/tasks/test-task", timeout=30, headers=headers),
                call("GET", f"{API_URL}/tasks/test-task", timeout=30, headers=headers),
                call(
                    "GET", url, timeout=30, headers={"User-Agent": USER_AGENT}, stream=True
                ),
            ],
        )
        self.assertEqual(sleep.call_args_list, [call(2), call(5)])

    @patch("meshy.time.sleep")
    @patch("meshy.requests.request")
    def test_reports_a_failed_task_without_downloading(self, request, sleep):
        request.side_effect = [
            response({"id": "test-task", "status": "PENDING"}),
            response(
                {
                    "id": "test-task",
                    "status": "FAILED",
                    "task_error": {"message": "Could not generate the model"},
                }
            ),
        ]
        with self.assertRaisesRegex(RuntimeError, "Could not generate the model"):
            generate_glb("fake-key", "A teapot", "unused.glb")
        self.assertEqual(request.call_count, 2)

    @patch("meshy.requests.request")
    def test_reports_missing_glb(self, request):
        request.return_value = response(
            {"id": "test-task", "status": "SUCCEEDED", "output": {"model_urls": {}}}
        )
        with self.assertRaisesRegex(RuntimeError, "did not return a GLB"):
            generate_glb("fake-key", "A teapot", "unused.glb")
        request.assert_called_once()

    @patch("meshy.time.sleep")
    @patch("meshy.requests.request")
    def test_does_not_poll_past_the_deadline(self, request, sleep):
        request.return_value = response(
            {"id": "test-task", "status": "PENDING"}, "600"
        )
        with self.assertRaisesRegex(RuntimeError, "Timed out waiting for Meshy task"):
            generate_glb("fake-key", "A teapot", "unused.glb")
        sleep.assert_not_called()

    @patch("meshy.requests.request")
    def test_reports_http_status(self, request):
        request.return_value = requests.Response()
        request.return_value.status_code = 401
        with self.assertRaisesRegex(RuntimeError, "HTTP 401"):
            generate_glb("fake-key", "A teapot", "unused.glb")
