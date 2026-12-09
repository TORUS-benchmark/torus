"""TORUS listen-only adapter for gpt-audio (OpenAI), the specialist understanding head.

This is the reader of the Cascaded Baseline and the frontier judge behind UGC_F. It only answers
questions about a clip: it has no generator and no edit op, so generate() and edit() raise. Run it
with `run.py --listen-only` on clips that another system already produced.

Configuration (constructor args, each with an environment-variable fallback):

  model     TORUS_GPT_AUDIO_MODEL   model id (default "gpt-audio")
  api_key   OPENAI_API_KEY          API key. REQUIRED. Never written to any output file.
  base_url  OPENAI_BASE_URL         API root (default https://api.openai.com/v1)

Azure OpenAI is used instead when an Azure endpoint is set (the key then goes in the api-key header):

  azure_endpoint    TORUS_GPT_AUDIO_AZURE_ENDPOINT     e.g. https://<resource>.openai.azure.com
  azure_deployment  TORUS_GPT_AUDIO_AZURE_DEPLOYMENT   deployment name of the gpt-audio model
  azure_api_version TORUS_GPT_AUDIO_AZURE_API_VERSION  default 2025-01-01-preview
  api_key           TORUS_GPT_AUDIO_AZURE_KEY          REQUIRED with an Azure endpoint

OpenRouter (how the published UGC_F numbers were judged) is the plain path with
base_url=https://openrouter.ai/api/v1, model=openai/gpt-audio, key_env=OPENROUTER_API_KEY,
max_tokens=8, temperature=0.

system is an optional system prompt (the published judge used: "You are an expert audio analyst.
Answer the question using ONLY what you hear in the audio provided. Reply with a single option
letter and nothing else."); without one gpt-audio sometimes replies that it cannot hear audio.

key_env names the variable that holds the key (default OPENAI_API_KEY), read from the environment
or from env_file. temperature is sent only when set.

env_file (or TORUS_GPT_AUDIO_ENV_FILE, default ~/.config/torus/gpt_audio.env) names an optional
KEY=VALUE file holding any of the variables above, so keys stay out of the config and the shell.

Calls are billed per question. The clip is sent as wav bytes with the question block as text, and
the reply text is returned raw; eval.answer.resolve extracts the letter.
"""
from __future__ import annotations
import base64
import json
import os
import time
from typing import Optional

from ..base import ModelAdapter

_RETRY_STATUS = (408, 409, 429, 500, 502, 503, 504)


def _read_env_file(path):
    """KEY=VALUE pairs from an optional env file (missing file is fine)."""
    path = os.path.expanduser(path or "")
    if not os.path.isfile(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                yield key.strip(), value.strip().strip("\"'")


class GptAudioAdapter(ModelAdapter):
    """Listen-only adapter: understand() via OpenAI Chat Completions with audio input."""

    name = "gpt-audio"
    token_param = "max_completion_tokens"

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None,
                 base_url: Optional[str] = None, max_tokens: int = 16, retries: int = 6,
                 timeout: int = 120, azure_endpoint: Optional[str] = None,
                 azure_deployment: Optional[str] = None, azure_api_version: Optional[str] = None,
                 env_file: Optional[str] = None, key_env: str = "OPENAI_API_KEY",
                 temperature: Optional[float] = None, system: Optional[str] = None):
        env = dict(_read_env_file(env_file or os.environ.get(
            "TORUS_GPT_AUDIO_ENV_FILE", "~/.config/torus/gpt_audio.env")))
        env.update(os.environ)
        self.model = model or env.get("TORUS_GPT_AUDIO_MODEL", "gpt-audio")
        self.azure_endpoint = (azure_endpoint or env.get("TORUS_GPT_AUDIO_AZURE_ENDPOINT", "")).rstrip("/")
        if self.azure_endpoint:
            deployment = azure_deployment or env.get("TORUS_GPT_AUDIO_AZURE_DEPLOYMENT") or self.model
            version = azure_api_version or env.get("TORUS_GPT_AUDIO_AZURE_API_VERSION", "2025-01-01-preview")
            self.api_key = api_key or env.get("TORUS_GPT_AUDIO_AZURE_KEY", "")
            self.url = (f"{self.azure_endpoint}/openai/deployments/{deployment}"
                        f"/chat/completions?api-version={version}")
            self.auth = {"api-key": self.api_key}
        else:
            self.api_key = api_key or env.get(key_env, "")
            root = (base_url or env.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
            self.url = root + "/chat/completions"
            # api.openai.com wants max_completion_tokens; OpenAI-compatible gateways take max_tokens
            if "api.openai.com" not in root:
                self.token_param = "max_tokens"
            self.auth = {"Authorization": f"Bearer {self.api_key}"}
        self.temperature = temperature
        self.system = system      # optional system prompt; the published judge used one
        self.max_tokens = int(max_tokens)
        self.retries = int(retries)
        self.timeout = int(timeout)
        self.name = self.model
        if not self.api_key:
            raise SystemExit(f"gpt_audio adapter is not configured: set {key_env}, or the "
                             "TORUS_GPT_AUDIO_AZURE_* variables (see the "
                             "models/gpt_audio/adapter.py docstring).")

    def generate(self, prompt: str):
        raise NotImplementedError("gpt_audio is a listen-only adapter; it has no generator")

    def edit(self, prompt: str, source_wav: str, edit_type: str,
             source: Optional[str] = None, target: Optional[str] = None):
        raise NotImplementedError("gpt_audio is a listen-only adapter; it has no edit op")

    def understand(self, question_block: str, wav: str) -> str:
        """Answer one lettered MCQ about a clip. Retries rate limits and server errors with backoff."""
        import urllib.error
        import urllib.request

        content = []
        if wav:                                   # audio first, then the question (published order)
            with open(wav, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            content.append({"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}})
        content.append({"type": "text", "text": question_block})
        messages = [{"role": "user", "content": content}]
        if self.system:
            messages.insert(0, {"role": "system", "content": self.system})
        payload = {"model": self.model, self.token_param: self.max_tokens, "messages": messages}
        if self.token_param == "max_completion_tokens":
            payload["modalities"] = ["text"]
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            self.url, data=body, headers={**self.auth, "Content-Type": "application/json"})

        last = None
        for attempt in range(self.retries):
            try:
                reply = json.loads(urllib.request.urlopen(req, timeout=self.timeout).read())
                return (reply["choices"][0]["message"].get("content") or "").strip()
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}"
                if e.code not in _RETRY_STATUS:
                    break
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last = str(e)
            time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"gpt-audio call failed: {last}")
