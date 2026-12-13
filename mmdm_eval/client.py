"""Resumable decision API transport for remote and local model providers.

API keys are read only from environment variables.
Ollama runs locally and does not require an API key.
"""

import asyncio
import json
import os
import sqlite3
import time
import urllib.error
import urllib.request
from .common import digest, dump

PROVIDERS = {
    "jev": {
        "url": "https://api.typesafe.ai/v1/systemone",
        "model": "jev-1.14.0",
        "expected_model": "jev-1.14.0",
        "key_env": "JEV_API_KEY",
    },
    "microsoft": {
        "url": "https://openrouter.ai/api/alpha/decisions",
        "model": "microsoft/microsoft-decision-1",
        "expected_model": "microsoft/microsoft-decision-1-20261009",
        "key_env": "OPENROUTER_API_KEY",
    },
    "custom": {
        "url": None,
        "model": None,
        "expected_model": None,
        "key_env": None,
    },
    "ollama": {
        "url": os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434/api/chat"
        ),
        "model": "qwen2.5:1.5b",
        "expected_model": "qwen2.5:1.5b",
        "key_env": None,
        "transport": "ollama",
        "num_ctx": 4096,
        "num_predict": 2048,
    },
}
def ollama_messages(body):
    """Build the exact system and user message contents sent to Ollama."""

    system_prompt = (
        "You are a careful reasoning assistant. "
        "Solve the decision task using the supplied state, "
        "question, and option criteria. "
        "For each option, determine how strongly it is supported "
        "by the information provided. "
        "Return a probability for every option. "
        "Use numeric probabilities between 0 and 1. "
        "The probabilities must sum to 1. "
        "Return only valid JSON matching the required schema."
    )
    user_content = json.dumps(
        body,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

def ollama_prompt_text(body):
    """Return the message contents for local tokenizer estimation."""

    return "\n".join(
        message["content"]
        for message in ollama_messages(body)
    )

class ApiError(RuntimeError):
    def __init__(self, status, key, context=False):
        self.status = status
        self.cache_key = key
        self.context = context
        super().__init__(f"http_{status}_cache_{key}")

class ProviderBlocked(ApiError):
    pass

def is_context_error(status, response):
    text = dump(response).lower()

    return status == 413 or (
        status in (400, 422)
        and any(
            term in text
            for term in (
                "max_tokens_exceeded",
                "context limit",
                "context length",
                "maximum context",
                "too many tokens",
                "limit for the state plus all questions",
            )
        )
    )

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

class Client:

    def __init__(
        self,
        root,
        provider,
        concurrency,
        run_identity,
        *,
        config=None,
    ):
        self.config = config or PROVIDERS[provider]

        key_env = self.config.get("key_env")

        self.secret = (
            os.environ.get(key_env, "").strip()
            if key_env
            else ""
        )

        if key_env and not self.secret:
            raise ValueError("set " + key_env)

        self.root = root
        self.identity = run_identity
        self.sem = asyncio.Semaphore(concurrency)
        self.db = sqlite3.connect(root / "calls.sqlite")
        self.db.execute("pragma journal_mode=WAL")
        self.db.execute(
            """
            create table if not exists calls(
                key text primary key,
                request text,
                response text,
                status integer,
                at real
            )
            """
        )

        self.db.commit()

        self.attempts = 0
        self.cache_hits = 0
        self.fatal = None

    def _post_ollama(self, body):
        """Convert an MMDM decision request into an Ollama chat request."""

        decision = body["questions"]["decision"]

        task_type = decision["type"]
        criteria = decision.get("criteria", {})

        if isinstance(criteria, dict):
            keys = list(criteria.keys())
        elif isinstance(criteria, list):
            keys = [str(i) for i in range(len(criteria))]
        else:
            raise ValueError("invalid_decision_criteria")

        if not keys:
            raise ValueError("empty_decision_criteria")

        messages = ollama_messages(body)

        if task_type == "noul":
            response_schema = {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": ["noul"],
                    },
                    "noul": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                    },
                },
                "required": ["type", "noul"],
                "additionalProperties": False,
            }
        else:
            response_schema = {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": [task_type],
                    },
                    "probabilities": {
                        "type": "object",
                        "properties": {
                            key: {
                                "type": "number",
                                "minimum": 0,
                                "maximum": 1,
                            }
                            for key in keys
                        },
                        "required": keys,
                        "additionalProperties": False,
                    },
                },
                "required": ["type", "probabilities"],
                "additionalProperties": False,
            }

        request_body = {
            "model": self.config["model"],
            "messages": messages,
            "stream": False,
            "format": response_schema,
            "options": {
                "temperature": 0,
                "num_ctx": self.config.get("num_ctx", 4096),
                "num_predict": self.config.get("num_predict", 2048),
            },
        }

        return self._send_request(
            request_body,
            ollama=True,
            task_type=task_type,
            keys=keys,
        )

    def _send_request(self, request_body, *, ollama=False,
                      task_type=None, keys=None):
        """Send an HTTP request and parse the provider response."""

        headers = {
            "Content-Type": "application/json",
        }

        if self.secret:
            headers["Authorization"] = "Bearer " + self.secret

        request = urllib.request.Request(
            self.config["url"],
            data=json.dumps(
                request_body,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8"),
            headers=headers,
        )

        opener = urllib.request.build_opener(NoRedirect())

        try:
            with opener.open(request, timeout=360) as response:
                status = response.status
                raw = response.read()

        except urllib.error.HTTPError as exc:
            status = exc.code
            raw = exc.read()

        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
        ) as exc:
            return 0, {
                "error_type": type(exc).__name__,
            }

        try:
            payload = json.loads(raw)

            if not isinstance(payload, dict):
                payload = {
                    "error_type": "non_object_response",
                }

        except (ValueError, UnicodeError):
            payload = {
                "error_type": "non_json_response",
            }

        if not ollama or status != 200:
            return status, payload

        return self._parse_ollama_response(
            status,
            payload,
            task_type,
            keys,
        )

    def _parse_ollama_response(self, status, payload, task_type, keys):
        """Convert Ollama's response into the existing MMDM response format."""

        try:
            actual_model = payload["model"]

            if actual_model != self.config["expected_model"]:
                raise ValueError("model_version_changed")

            content = payload["message"]["content"]

            if not isinstance(content, str):
                raise ValueError("invalid_message_content")

            answer = json.loads(content)

            if not isinstance(answer, dict):
                raise ValueError("answer_not_object")

            if answer.get("type") != task_type:
                raise ValueError("response_type_mismatch")

            if task_type == "noul":

                probability = answer.get("noul")

                if (
                    not isinstance(probability, (int, float))
                    or isinstance(probability, bool)
                    or not 0 <= probability <= 1
                ):
                    raise ValueError("invalid_noul_probability")

            else:
                probabilities = answer.get("probabilities")

                if not isinstance(probabilities, dict):
                    raise ValueError("missing_probabilities")

                if set(probabilities) != set(keys):
                    raise ValueError("option_key_mismatch")

                for probability in probabilities.values():

                    if (
                        not isinstance(probability, (int, float))
                        or isinstance(probability, bool)
                        or not 0 <= probability <= 1
                    ):
                        raise ValueError("invalid_probability")

                total = sum(probabilities.values())

                if total <= 0 or abs(total - 1.0) > 0.020000001:
                    raise ValueError("invalid_probability_sum")

            normalized_response = {
                "model": actual_model,
                "answers": {
                    "decision": answer,
                },
            }

            return status, normalized_response

        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:

            return 422, {
                "error_type": "invalid_ollama_response",
                "reason": str(exc),
            }

    def post(self, body):
        """Dispatch to the configured provider transport."""

        if self.config.get("transport") == "ollama":
            return self._post_ollama(body)

        return self._send_request(body)

    async def call(self, body):

        key = digest(
            {
                "run_identity": self.identity,
                "endpoint": self.config["url"],
                "body": body,
            }
        )

        old = self.db.execute(
            "select response,status from calls where key=?",
            (key,),
        ).fetchone()

        if old:
            response, status = json.loads(old[0]), old[1]

            if (
                status == 200
                and not response.get("error")
                and not response.get("error_type")
            ):
                self.cache_hits += 1
                return response, key

            if is_context_error(status, response):
                raise ApiError(status, key, context=True)

        for attempt in range(5):

            async with self.sem:

                if self.fatal:
                    raise self.fatal

                status, response = await asyncio.to_thread(
                    self.post,
                    body,
                )

                self.attempts += 1

                self.db.execute(
                    "insert or replace into calls values(?,?,?,?,?)",
                    (
                        key,
                        dump(body),
                        dump(response),
                        status,
                        time.time(),
                    ),
                )

                self.db.commit()

                with (self.root / "http-attempts.jsonl").open("a") as f:
                    f.write(
                        dump(
                            {
                                "cache_key": key,
                                "status": status,
                                "at": time.time(),
                            }
                        ) + "\n"
                    )

                if (
                    status == 200
                    and not response.get("error")
                    and not response.get("error_type")
                ):
                    return response, key

                if status in (401, 402, 403, 404) or 300 <= status < 400:

                    self.fatal = ProviderBlocked(status, key)
                    raise self.fatal

                if status not in (
                    0,
                    408,
                    409,
                    425,
                    429,
                    500,
                    502,
                    503,
                    504,
                    529,
                ):
                    raise ApiError(
                        status,
                        key,
                        context=is_context_error(status, response),
                    )

            if attempt < 4:
                await asyncio.sleep(min(60, 2 ** attempt))

        raise ApiError(status, key)

    def close(self):
        self.db.close()
