#!/usr/bin/env python3
"""Minimal OpenAI-compatible /v1/chat/completions bridge onto the `claude` CLI or the Gemini API.

Lets the existing runner (openai client) AND the samyama server's enrich worker (OpenAI-format
HTTP) run "under Claude" / "under Gemini" without an Anthropic key, by swapping only the endpoint.

  BACKEND=claude  -> shells out to `claude -p --model $CLAUDE_MODEL` (uses Claude Code auth/quota)
  BACKEND=gemini  -> calls the Gemini REST API with $GEMINI_API_KEY

Env: BACKEND, PORT (default 8900), CLAUDE_MODEL (default sonnet), GEMINI_MODEL (default
gemini-2.0-flash), GEMINI_API_KEY. Concurrency via ThreadingHTTPServer.
"""
import json, os, subprocess, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BACKEND = os.environ.get("BACKEND", "claude")
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "sonnet")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")


def flatten(messages, want_json):
    parts = []
    for m in messages:
        role = m.get("role", "user")
        prefix = {"system": "[SYSTEM]", "assistant": "[ASSISTANT]", "user": "[USER]"}.get(role, "[USER]")
        parts.append(f"{prefix}\n{m.get('content','')}")
    p = "\n\n".join(parts)
    if want_json:
        p += "\n\n[OUTPUT] Respond with ONLY a single valid JSON object. No prose, no code fences."
    return p


def call_claude(prompt):
    r = subprocess.run(["claude", "-p", "--model", CLAUDE_MODEL, prompt],
                       capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError(f"claude cli rc={r.returncode}: {r.stderr[:300]}")
    return r.stdout.strip()


def call_agy(prompt):
    # agy (new Gemini CLI) is agentic and chatty; force a bare answer with no meta-commentary.
    disciplined = ("Answer the following DIRECTLY. Output only the answer content itself — no "
                   "preamble, no meta-commentary about which model you are, no tool talk.\n\n" + prompt)
    r = subprocess.run(["agy", "-p", disciplined],
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"agy cli rc={r.returncode}: {r.stderr[:300]}")
    return r.stdout.strip()


def call_gemini(prompt):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_KEY}"
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}],
                       "generationConfig": {"temperature": 0.0}}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        d = json.load(resp)
    return d["candidates"][0]["content"]["parts"][0]["text"].strip()


def strip_fences(s):
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    return s.strip()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            want_json = (req.get("response_format", {}) or {}).get("type") == "json_object"
            prompt = flatten(req.get("messages", []), want_json)
            out = {"claude": call_claude, "agy": call_agy, "gemini": call_gemini}[BACKEND](prompt)
            if want_json:
                out = strip_fences(out)
            body = {"id": "chatcmpl-bridge", "object": "chat.completion",
                    "model": req.get("model", BACKEND),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": out},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
            self._send(200, body)
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": {"message": str(e)}})

    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8900"))
    print(f"[bridge] BACKEND={BACKEND} model={CLAUDE_MODEL if BACKEND=='claude' else GEMINI_MODEL} on :{port}")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
