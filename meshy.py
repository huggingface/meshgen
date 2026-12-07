import time
import tomllib
from pathlib import Path

import requests


API_URL = "https://api.meshy.ai/openapi/v2"
with Path(__file__).with_name("blender_manifest.toml").open("rb") as manifest:
    USER_AGENT = f"meshgen/{tomllib.load(manifest)['version']}"


def _request(method, url, operation, **kwargs):
    try:
        response = requests.request(method, url, timeout=30, **kwargs)
        response.raise_for_status()
        return response
    except requests.HTTPError as e:
        raise RuntimeError(
            f"Meshy {operation} failed (HTTP {e.response.status_code})."
        ) from None
    except requests.RequestException:
        raise RuntimeError(f"Could not reach Meshy to {operation}.") from None


def generate_glb(api_key: str, prompt: str, filepath: str):
    headers = {"User-Agent": USER_AGENT, "Authorization": f"Bearer {api_key}"}
    response = _request(
        "POST",
        f"{API_URL}/text-to-3d",
        "create task",
        headers=headers,
        json={
            "prompt": prompt,
            "ai_model": "latest",
            "should_texture": False,
            "target_formats": ["glb"],
        },
    )
    task = response.json()
    task_id = task["id"]
    deadline = time.monotonic() + 600
    while task["status"] in ("PENDING", "IN_PROGRESS"):
        retry_after = response.headers.get("Retry-After", "")
        delay = max(1, int(retry_after)) if retry_after.isdecimal() else 5
        if time.monotonic() + delay >= deadline:
            raise RuntimeError(f"Timed out waiting for Meshy task {task_id}.")
        time.sleep(delay)
        response = _request(
            "GET", f"{API_URL}/tasks/{task_id}", "read task", headers=headers
        )
        task = response.json()

    if task["status"] != "SUCCEEDED":
        error = (task.get("task_error") or {}).get("message") or task["status"]
        raise RuntimeError(f"Meshy task {task_id} did not succeed: {error}")

    glb_url = ((task.get("output") or {}).get("model_urls") or {}).get("glb")
    if not glb_url:
        raise RuntimeError(f"Meshy task {task_id} did not return a GLB.")

    with (
        _request(
            "GET",
            glb_url,
            "download model",
            headers={"User-Agent": USER_AGENT},
            stream=True,
        ) as download,
        open(filepath, "wb") as model,
    ):
        try:
            for chunk in download.iter_content(chunk_size=65536):
                model.write(chunk)
        except requests.RequestException:
            raise RuntimeError(
                f"Could not download the GLB from Meshy task {task_id}."
            ) from None
    return task
