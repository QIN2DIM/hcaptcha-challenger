# -*- coding: utf-8 -*-
"""
OpenAIProvider - OpenAI (and OpenAI-compatible) Chat Completions API implementation.

Implements the ChatProvider protocol using Structured Outputs (`beta.chat.completions.parse`)
with automatic fallback to `response_format={"type": "json_object"}` when strict JSON schema
constraints (such as `minItems`/`maxItems` on 3x3 binary grids) are rejected by the endpoint.
"""
import base64
import json
import re
from pathlib import Path
from typing import List, Type, TypeVar

from loguru import logger
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_fixed

ResponseT = TypeVar("ResponseT", bound=BaseModel)


def _image_to_data_url(path: Path) -> str:
    raw = Path(path).read_bytes()
    suffix = Path(path).suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    return f"data:image/{mime};base64," + base64.b64encode(raw).decode("ascii")


class OpenAIProvider:
    """
    OpenAI-based chat provider implementation with high-detail vision and structured output.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4.1",
        *,
        base_url: str | None = None,
        reasoning_effort: str | None = None,
    ):
        self._api_key = api_key
        self._model = model
        self._base_url = base_url
        self._reasoning_effort = reasoning_effort
        self._client = None
        self._response = None

    @property
    def client(self):
        if self._client is None:
            from openai import AsyncOpenAI

            kwargs = {"api_key": self._api_key}
            if self._base_url:
                kwargs["base_url"] = self._base_url
            self._client = AsyncOpenAI(**kwargs)
        return self._client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_fixed(3),
        before_sleep=lambda retry_state: logger.warning(
            f"Retry OpenAI request ({retry_state.attempt_number}/3) - "
            f"Wait 3 seconds - Exception: {retry_state.outcome.exception()}"
        ),
    )
    async def generate_with_images(
        self,
        *,
        images: List[Path],
        response_schema: Type[ResponseT],
        user_prompt: str | None = None,
        description: str | None = None,
        **kwargs,
    ) -> ResponseT:
        try:
            from openai import BadRequestError
        except ImportError:
            BadRequestError = None  # type: ignore[assignment,misc]

        content: list = []
        if user_prompt:
            content.append({"type": "text", "text": user_prompt})
        for img in images:
            if img and Path(img).exists():
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": _image_to_data_url(img), "detail": "high"},
                    }
                )

        messages = []
        if description:
            messages.append({"role": "system", "content": description})
        messages.append({"role": "user", "content": content})

        req: dict = {"model": self._model, "messages": messages}
        if self._reasoning_effort:
            req["reasoning_effort"] = self._reasoning_effort

        if BadRequestError is None:
            # Zero-dependency fallback via built-in httpx if `openai` extra is not installed
            import httpx

            schema_json = json.dumps(response_schema.model_json_schema(), ensure_ascii=False)
            sys_prompt = (
                (description or "")
                + f"\n\nReturn ONLY a valid JSON object matching this JSON schema:\n{schema_json}"
            )
            req["messages"] = [{"role": "system", "content": sys_prompt}, messages[-1]]
            req["response_format"] = {"type": "json_object"}
            base = (self._base_url or "https://api.openai.com/v1").rstrip("/")
            async with httpx.AsyncClient(timeout=60.0) as http_client:
                resp = await http_client.post(
                    f"{base}/chat/completions",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json=req,
                )
                resp.raise_for_status()
                data = resp.json()
            self._response = data
            text = data["choices"][0]["message"].get("content") or ""
            match = re.search(r"\{[\s\S]*\}", text)
            if match:
                return response_schema(**json.loads(match.group(0)))
            raise ValueError(f"Failed to parse OpenAI structured response: {text[:300]}")

        try:
            completion = await self.client.beta.chat.completions.parse(
                **req, response_format=response_schema
            )
            self._response = completion
            parsed = completion.choices[0].message.parsed
            if parsed is not None:
                return parsed
        except BadRequestError as err:
            msg = str(err).lower()
            if "schema" not in msg and "response_format" not in msg:
                raise
            schema_json = json.dumps(response_schema.model_json_schema(), ensure_ascii=False)
            sys_prompt = (
                (description or "")
                + f"\n\nReturn ONLY a valid JSON object matching this JSON schema:\n{schema_json}"
            )
            req["messages"] = [{"role": "system", "content": sys_prompt}, messages[-1]]
            completion = await self.client.chat.completions.create(
                **req, response_format={"type": "json_object"}
            )
            self._response = completion

        text = completion.choices[0].message.content or ""
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            return response_schema(**json.loads(match.group(0)))
        raise ValueError(f"Failed to parse OpenAI structured response: {text[:300]}")

    def cache_response(self, path: Path) -> None:
        if self._response is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(self._response.model_dump_json(indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning(f"Failed to cache OpenAI response: {exc}")
