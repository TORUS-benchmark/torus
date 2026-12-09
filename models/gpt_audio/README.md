# gpt-audio (Listener)

A listener only: `understand()` sends the clip (wav bytes) and the question block to a Chat
Completions endpoint and returns the reply text. It has no generator and no edit op (`generate` and
`edit` raise), so run it with `run.py --listen-only` on clips another system produced. It is the
listener of the Cascaded Baseline (below) and the frontier judge behind UGC_F. Calls are billed per
question. The API key is never written to any output file.

Three ways to reach the model: api.openai.com (the default), any OpenAI-compatible gateway
(`base_url`), or Azure OpenAI (`azure_endpoint`, which switches to the `api-key` header).

| Argument / environment variable | Meaning |
|---|---|
| `model` / `TORUS_GPT_AUDIO_MODEL` | Model id (default `gpt-audio`); also recorded as the adapter's name |
| `api_key` / the variable named by `key_env` | REQUIRED. API key. With an Azure endpoint the fallback variable is `TORUS_GPT_AUDIO_AZURE_KEY` instead. |
| `key_env` (no env) | Name of the environment variable that holds the key (default `OPENAI_API_KEY`) |
| `base_url` / `OPENAI_BASE_URL` | API root (default `https://api.openai.com/v1`). Any other host is sent `max_tokens` in place of `max_completion_tokens`. |
| `azure_endpoint` / `TORUS_GPT_AUDIO_AZURE_ENDPOINT` | Azure OpenAI endpoint, e.g. `https://<resource>.openai.azure.com`; setting it selects Azure |
| `azure_deployment` / `TORUS_GPT_AUDIO_AZURE_DEPLOYMENT` | Azure deployment name (default: the `model` value) |
| `azure_api_version` / `TORUS_GPT_AUDIO_AZURE_API_VERSION` | Azure API version (default `2025-01-01-preview`) |
| `env_file` / `TORUS_GPT_AUDIO_ENV_FILE` | Optional `KEY=VALUE` file holding any of the variables in this table, so keys stay out of the config and the shell (default `~/.config/torus/gpt_audio.env`; a missing file is fine). The real environment wins over the file. |
| `max_tokens` (no env) | Reply token budget (default 16) |
| `temperature` (no env) | Sampling temperature; sent only when set (default: not sent) |
| `system` (no env) | Optional system prompt (default none). Without one gpt-audio sometimes replies that it cannot hear audio. |
| `retries` (no env) | Attempts per question on rate limits and server errors, with backoff (default 6) |
| `timeout` (no env) | Seconds per HTTP request (default 120) |

The published UGC_F numbers were judged through OpenRouter with these args:
`model=openai/gpt-audio`, `base_url=https://openrouter.ai/api/v1`, `key_env=OPENROUTER_API_KEY`,
`max_tokens=8`, `temperature=0`, and the system prompt "You are an expert audio analyst. Answer the
question using ONLY what you hear in the audio provided. Reply with a single option letter and
nothing else." Pass these as `--model-arg` values, for example
`--model-arg base_url=https://openrouter.ai/api/v1 --model-arg model=openai/gpt-audio
--model-arg key_env=OPENROUTER_API_KEY --model-arg max_tokens=8 --model-arg temperature=0`.
