"""Deterministic fake OpenAI-compatible model server for CI/smoke (M6 #3).

Stdlib-only. Implements just enough of the chat-completions surface the
platform uses: generation answers, schema-bound critic verdicts
(plain JSON when the prompt carries the critic schema markers), and
token usage counts so FinOps telemetry records real numbers. It is a
test fixture, not a model: answers are canned by prompt heuristic so
the golden-path smoke can assert plumbing (auth, tenant routing,
worker execution, telemetry, isolation) without a host llama-server.
Embeddings stay real (ONNX) in containers; only generation is faked.
"""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = os.getenv("FAKE_MODEL_NAME", "fake-model")
LEAVE_ANSWER = (
    "According to the leave policy in the context, every permanent employee "
    "is entitled to 24 days of annual leave per calendar year. Additionally, "
    "a maximum of 5 unused annual leave days may be carried forward to the "
    "next calendar year."
)
PASS_VERDICT = json.dumps(
    {
        "groundedness": True,
        "relevance": True,
        "insufficient_evidence": False,
        "unsupported_claims": [],
    }
)


def _prompt_text(payload: dict) -> str:
    parts = []
    for message in payload.get("messages") or []:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    parts.append(block["text"])
    return "\n".join(parts)


def fake_completion(payload: dict) -> str:
    prompt = _prompt_text(payload)
    if "unsupported_claims" in prompt:
        if os.getenv("FAKE_CRITIC_MALFORMED") == "1":
            return "critic unavailable"
        return PASS_VERDICT
    if "annual leave" in prompt.lower():
        return LEAVE_ANSWER
    return "Based on the retrieved context, the documents address the question."


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):  # keep CI logs clean
        pass

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        if self.path.rstrip("/").endswith("/models"):
            self._send_json(
                {"object": "list", "data": [{"id": MODEL, "object": "model", "owned_by": "fake"}]}
            )
            return
        self._send_json({"status": "ok"})

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except json.JSONDecodeError:
            payload = {}
        prompt = _prompt_text(payload)
        if "poison-smoke" in prompt:
            # Smoke-only poison pill: forces the worker retry path to
            # exhaustion so the golden path can demonstrate dead-lettering.
            self._send_json({"error": {"message": "poison smoke fixture failure"}}, status=500)
            return
        content = fake_completion(payload)
        prompt_tokens = max(1, len(prompt) // 4)
        completion_tokens = max(1, len(content) // 4)
        self._send_json(
            {
                "id": "chatcmpl-fake",
                "object": "chat.completion",
                "created": 0,
                "model": payload.get("model") or MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fake OpenAI-compatible model fixture server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=11436)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"fake model server listening on {args.host}:{args.port} (model={MODEL})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
