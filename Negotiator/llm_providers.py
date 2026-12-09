"""LLM providers of the Intent Negotiator (Gemini API, Groq / OpenAI-compatible API).

Both: temperature 0, JSON output, retry on 429/5xx (Retry-After respected), optional on-disk cache
keyed by (model, prompt) so that a rerun, or a lambda study, costs no extra API call.
Keys are read from the environment (GEMINI_API_KEY, GROQ_API_KEY) and never put in a URL.
"""
import hashlib
import json
import os
import re
import time

import requests


class ProviderConfigError(RuntimeError):
    """Configuration problem (bad key/model, daily quota): retrying is useless, the run must stop."""


def _extract_json(text):
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text or "", flags=re.DOTALL)
        if not m:
            raise ValueError(f"LLM response is not valid JSON: {(text or '')[:300]}")
        obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("LLM response must be a JSON object")
    return obj


def _post(url, max_retries=6, **kw):
    retries = 0
    while True:
        r = requests.post(url, **kw)
        if r.status_code == 200:
            return r
        body = r.text[:500]
        if r.status_code in (401, 403, 404):
            raise ProviderConfigError(f"HTTP {r.status_code}: {body}")
        if r.status_code == 429 and "per day" in body.lower():
            raise ProviderConfigError("Daily quota reached: " + body)
        if r.status_code in (429, 500, 502, 503, 504) and retries < max_retries:
            try:
                wait = float(r.headers.get("retry-after", ""))
            except ValueError:
                wait = min(10.0 * 2 ** retries, 60.0)
            time.sleep(min(max(wait, 1.0) + 0.5, 120.0))
            retries += 1
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {body}")


class BaseProvider:
    provider_name = "base"

    def __init__(self, model, cache_path=None):
        self.model, self.cache_path = model, cache_path
        self.cache, self.last_from_cache = {}, False
        if cache_path and os.path.exists(cache_path):
            try:
                with open(cache_path, encoding="utf-8") as f:
                    self.cache = json.load(f)
            except Exception:
                self.cache = {}

    def generate_json(self, prompt):
        key = hashlib.sha256(f"{self.provider_name}|{self.model}|{prompt}".encode()).hexdigest()
        if key in self.cache:
            self.last_from_cache = True
            return json.loads(json.dumps(self.cache[key]))
        self.last_from_cache = False
        out = self._call(prompt)
        self.cache[key] = out
        if self.cache_path:
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, ensure_ascii=False)
        return out

    def _call(self, prompt):
        raise NotImplementedError


class GeminiProvider(BaseProvider):
    provider_name = "Gemini"

    def __init__(self, model, api_key=None, timeout=120, cache_path=None):
        super().__init__(model, cache_path)
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.timeout = timeout
        if not self.api_key:
            raise ProviderConfigError("Set the GEMINI_API_KEY environment variable.")

    def _call(self, prompt):
        r = _post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            headers={"x-goog-api-key": self.api_key},
            json={"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                  "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}},
            timeout=self.timeout)
        try:
            text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError, ValueError):
            raise RuntimeError(f"Unexpected Gemini response: {r.text[:300]}")
        return _extract_json(text)


class GroqProvider(BaseProvider):
    """OpenAI-compatible chat API (Groq by default)."""
    provider_name = "Groq"

    def __init__(self, model="openai/gpt-oss-120b", api_key=None, timeout=120, cache_path=None,
                 base_url="https://api.groq.com/openai/v1", reasoning_effort=None):
        super().__init__(model, cache_path)
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.timeout, self.base_url, self.reasoning_effort = timeout, base_url, reasoning_effort
        if not self.api_key:
            raise ProviderConfigError("Set the GROQ_API_KEY environment variable.")

    def _call(self, prompt):
        payload = {
            "model": self.model, "temperature": 0, "max_completion_tokens": 4096,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "You are an SLO Intent Negotiator. "
                                              "Return only a valid JSON object."},
                {"role": "user", "content": prompt}],
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        headers = {"Authorization": f"Bearer {self.api_key}"}
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        try:
            r = _post(url, headers=headers, json=payload, timeout=self.timeout)
        except RuntimeError as e:
            if "HTTP 400" in str(e) and "response_format" in str(e):
                del payload["response_format"]      # model without JSON mode
                r = _post(url, headers=headers, json=payload, timeout=self.timeout)
            else:
                raise
        text = ((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        return _extract_json(text)
