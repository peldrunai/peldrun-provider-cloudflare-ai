# src/cloudflare_ai_peldrun/adapter.py
"""
Cloudflare Workers AI adapter for PELDRUN.

Talks to Cloudflare's OpenAI-compatible surface:

    POST https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1/chat/completions

for chat completions, and to the native REST surface:

    GET  https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/models/search

for model discovery (the OpenAI SDK does not expose arbitrary paths).

Design invariants
-----------------

1. **Dynamic base URL.** The account ID is part of the URL path, so the
   adapter *computes* the base URL from ``connection.extra_params["account_id"]``
   at construction time. A user-supplied ``base_url`` is ignored with a
   warning — the manifest documents this.

2. **Uses AsyncOpenAI as the wire client.** Cloudflare officially supports
   the OpenAI Chat Completions protocol on ``/ai/v1/``, so the standard
   ``openai`` SDK works unmodified. We never touch raw HTTP for chat.

3. **Uses httpx only for model discovery.** ``/ai/models/search`` is a
   Cloudflare-specific endpoint not exposed by the OpenAI SDK.

4. **13 models have hardcoded facts.** ``/ai/models/search`` does not always
   return context length. We merge ``model_facts`` from ``manifest.json``
   with the live list, preferring the hardcoded values.

5. **Errors are canonical.** Every SDK exception is mapped to a
   ``ProviderError`` subclass. Cancellation is re-raised untouched.

6. **Streaming is truthful.** We request SSE from ``/ai/v1/chat/completions``
   with ``stream=True``. The OpenAI SDK parses it into delta chunks that we
   re-emit as ``LLMStreamEvent``. No buffering.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx
import openai
from openai import AsyncOpenAI

from peldrun.llm.client import (
    LLMResponse,
    TokenUsage,
    ToolCall,
    UsageSource,
)
from peldrun.llm.contracts import (
    AdapterFeatures,
    AdapterProfile,
    ConnectionContext,
    LLMStreamEvent,
    StreamEventType,
    ToolCallStyle,
)
from peldrun.llm.errors import (
    ProviderAuthError,
    ProviderConnectionError,
    ProviderError,
    ProviderInvalidRequestError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from peldrun.llm.request import LLMRequest
from peldrun.llm.request_compiler import CompiledRequest, compile_request


logger = logging.getLogger("cloudflare_ai_peldrun.adapter")


# A Cloudflare Account ID is a 32-character lowercase hexadecimal string.
# Validated here even though the manifest's `pattern` also enforces it,
# because the `pattern` is client-side only (documented in
# docs/providers/05-connection-fields.md §"pattern — for security").
_ACCOUNT_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")


# The masked placeholder that the Store UI displays for password fields
# when the user has not edited them. Should never reach the adapter, but
# we defensively reject it (documented in
# docs/providers/10-connection-management.md §"Secret masking").
_MASKED_PLACEHOLDER = "\u2022" * 8  # "••••••••"


# ---------------------------------------------------------------------------
# Image-generation model detection
# ---------------------------------------------------------------------------
#
# Cloudflare Workers AI serves TWO distinct families of models under the
# same account:
#
#   * **Chat models** — served at ``/ai/v1/chat/completions`` (OpenAI
#     compatible). ``AsyncOpenAI`` handles them correctly.
#
#   * **Image models** — served at ``/ai/run/{model}`` with a completely
#     DIFFERENT payload (``{"prompt": ..., "steps": ...}``). They reject
#     every Chat-Completions field (``messages``, ``stream``,
#     ``max_tokens``, ``temperature``) with HTTP 400 / error code 5006.
#
# The detection below is performed at request time — BEFORE any
# Chat-Completions SDK call — so image requests never reach the wrong
# endpoint.
#
# Detection has TWO complementary signals:
#
#   1. **Model-ID pattern** (this constant) — fast, deterministic, and
#      works even before ``discover_models()`` has been called. Every
#      Cloudflare image model currently shipping contains one of these
#      markers in its ID. New families are added with one line.
#
#   2. **Live discovery metadata** (``properties.task``) — extracted by
#      ``discover_models()`` from ``/ai/models/search``. Used to enrich
#      the model picker with a proper ``capabilities.image_generation``
#      flag and the ``type="image"`` hint, so the UI can badge image
#      models. This is a SUPPLEMENT to (1), not a replacement: a future
#      model with an unfamiliar ID will still be detected correctly
#      once its task property is visible, and a familiar ID will route
#      correctly even when discovery is not yet warmed.
#
# The marker list is intentionally explicit rather than pattern-based:
# a new ``@cf/text-*`` model whose name happens to contain "flux" must
# NOT be misrouted. Cloudflare's current families all use these unique
# substrings.
_IMAGE_MODEL_MARKERS = (
    "flux",                    # Black Forest Labs FLUX family
    "stable-diffusion",        # Stability AI SD 1.x / 2.x / XL
    "sdxl",                    # SDXL shorthand
    "playground-v",            # Playground AI models
    "dreamshaper",             # Lykon DreamShaper family
    "photomaker",              # PhotoMaker
    "lightning",               # ByteDance SDXL-Lightning
)


_PROFILE = AdapterProfile(
    provider_id="cloudflare-ai",
    api_surface="chat_completions",
    features=AdapterFeatures(
        model_discovery=True,
        native_streaming=True,
        buffered_streaming=True,
        tool_calling=True,
        parallel_tool_calls=False,
        forced_tool_choice=False,
        vision=True,
        audio=False,
        structured_output=True,
        usage_reporting=True,
        reasoning=True,
    ),
    tool_call_style=ToolCallStyle.OPENAI_FUNCTION,
)


class CloudflareAIAdapter:
    """Native adapter for Cloudflare Workers AI."""

    ADAPTER_STYLE = "v1"
    API_CONTRACT = "peldrun.llm.provider.v1"
    PROFILE = _PROFILE
    provider_id = "cloudflare-ai"

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        context: Any = None,
        *,
        connection: Optional[ConnectionContext] = None,
        profile: Optional[AdapterProfile] = None,
    ) -> None:
        # Support both constructor styles used by ProviderFactory
        # (mirrors openai_native.py).
        if context is not None:
            self._connection: ConnectionContext = context.connection
            self._profile: AdapterProfile = context.profile or _PROFILE
            self._credentials: Dict[str, str] = dict(context.credentials or {})
        else:
            if connection is None:
                raise TypeError(
                    "CloudflareAIAdapter requires either `context=` or "
                    "`connection=` (and optionally `profile=`)."
                )
            self._connection = connection
            self._profile = profile or _PROFILE
            self._credentials = (
                {"api_key": connection.api_key}
                if connection.api_key
                else {}
            )

        self.profile = self._profile

        # Load model_facts from the package's manifest.json.
        self._model_facts = self._load_model_facts()

        # Extract connection-specific fields.
        extra = dict(self._connection.extra_params or {})
        extra.pop("_peldrun_plugin", None)

        account_id = str(extra.get("account_id") or "").strip()
        if not account_id:
            raise ProviderAuthError(
                "Cloudflare Workers AI requires an 'account_id' field. "
                "Find it via `wrangler whoami` or in the Cloudflare dashboard URL.",
                provider=self.provider_id,
            )
        if not _ACCOUNT_ID_PATTERN.match(account_id):
            raise ProviderInvalidRequestError(
                f"account_id {account_id!r} is not a valid Cloudflare Account ID. "
                "It must be a 32-character lowercase hexadecimal string.",
                provider=self.provider_id,
            )

        # The manifest declares `api_key` (label "API Token"), so the
        # runtime hoists it to `connection.api_key`. We also accept it
        # in `extra` for defensive compatibility.
        api_key = (
            self._credentials.get("api_key")
            or self._connection.api_key
            or extra.get("api_key")
            or ""
        ).strip()

        if not api_key:
            raise ProviderAuthError(
                "Cloudflare Workers AI requires an 'api_key' field (API Token). "
                "Create one with the 'Workers AI Read' permission at "
                "dash.cloudflare.com/profile/api-tokens.",
                provider=self.provider_id,
            )
        if api_key == _MASKED_PLACEHOLDER:
            raise ProviderAuthError(
                "The API Token appears to be masked. Please re-enter it.",
                provider=self.provider_id,
            )

        # The manifest says base_url is auto-computed. Warn if the user
        # supplied something, but ignore it to guarantee a valid endpoint.
        custom_base = (self._connection.base_url or "").strip()
        if custom_base:
            logger.warning(
                "Custom base_url %r ignored. The Cloudflare AI adapter "
                "always computes the endpoint from account_id.",
                custom_base,
            )

        # Build the dynamic endpoints.
        self._api_base = (
            f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"
        )
        self._models_base = (
            f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai"
        )

        # IMPORTANT: The PELDRUN runtime enforcer uses `connection.base_url`
        # to build the network allowlist. If it's empty, it blocks ALL
        # network I/O. Since we compute the base URL dynamically from
        # account_id, we MUST inject it here so the enforcer allows the call.
        if not self._connection.base_url:
            self._connection.base_url = self._api_base

        self._timeout = float(self._connection.timeout or 120.0)

        # OpenAI-compatible client for chat completions.
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=self._api_base,
            timeout=self._timeout,
            max_retries=0,  # PELDRUN's runtime handles retries.
        )

        # httpx client for the Cloudflare-specific model search endpoint.
        self._http = httpx.AsyncClient(
            timeout=self._timeout,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
            },
        )

        # Clean httpx client without Authorization header for fetching external image URLs.
        self._external_http = httpx.AsyncClient(
            timeout=self._timeout,
            headers={"Accept": "image/*,*/*;q=0.8"},
        )

        logger.debug(
            "CloudflareAIAdapter ready: account_id=%s... endpoint=%s",
            account_id[:8],
            self._api_base,
        )

    # ------------------------------------------------------------------
    # ProviderAdapter: generate (non-streaming)
    # ------------------------------------------------------------------

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute a non-streaming completion (chat OR image generation)."""
        # ------------------------------------------------------------------
        # Image-generation models live on a DIFFERENT endpoint and use a
        # DIFFERENT payload. Detected here BEFORE the Chat-Completions
        # SDK is touched — see ``_IMAGE_MODEL_MARKERS`` for rationale.
        # ------------------------------------------------------------------
        if self._is_image_model(request.model_id):
            return await self._generate_image(request)

        started_at = time.time()
        compiled = compile_request(request, self._profile)

        try:
            response = await self._client.chat.completions.create(
                **self._build_chat_kwargs(compiled, stream=False),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise _map_openai_exception(
                exc, provider=self.provider_id, model=compiled.model
            ) from exc

        result = self._convert_response(response, compiled.model)
        result.latency_ms = round((time.time() - started_at) * 1000.0, 2)
        result.ttft_ms = result.latency_ms
        return result

    # ------------------------------------------------------------------
    # ProviderAdapter: stream
    # ------------------------------------------------------------------

    async def stream(
        self, request: LLMRequest
    ) -> AsyncIterator[LLMStreamEvent]:
        """Execute a streaming completion (chat OR image generation).

        Cloudflare image models do NOT support SSE streaming. For those
        models this method generates the image once and emits a single
        ``IMAGE_OUTPUT`` event, wrapped in the standard
        ``MESSAGE_START`` / ``MESSAGE_COMPLETE`` envelope so downstream
        consumers (StreamNormalizer, ToolCallAgent) treat it uniformly.
        """
        # ------------------------------------------------------------------
        # Image-generation path — never touches the Chat-Completions
        # SDK. Emits a synthetic 3-event sequence that mimics a
        # non-streaming provider wrapped in the streaming protocol.
        # ------------------------------------------------------------------
        if self._is_image_model(request.model_id):
            async for event in self._stream_image(request):
                yield event
            return

        compiled = compile_request(request, self._profile)
        seq = 0

        try:
            stream = await self._client.chat.completions.create(
                **self._build_chat_kwargs(compiled, stream=True),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            seq += 1
            yield _error_event(
                _map_openai_exception(
                    exc, provider=self.provider_id, model=compiled.model
                ),
                sequence=seq,
            )
            return

        active_tools: Dict[int, Dict[str, Any]] = {}
        captured_usage: Optional[TokenUsage] = None
        finish_reason: Optional[str] = None

        try:
            async for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    converted = _convert_usage(chunk_usage)
                    if converted is not None:
                        captured_usage = converted
                        seq += 1
                        yield LLMStreamEvent(
                            type=StreamEventType.USAGE_UPDATE,
                            usage=captured_usage,
                            sequence=seq,
                        )

                if not choices:
                    continue

                choice = choices[0]
                delta = getattr(choice, "delta", None)
                if delta is not None:
                    # Content token
                    content_piece = getattr(delta, "content", None)
                    if isinstance(content_piece, str) and content_piece:
                        seq += 1
                        yield LLMStreamEvent(
                            type=StreamEventType.CONTENT_DELTA,
                            content_delta=content_piece,
                            sequence=seq,
                        )

                    # Tool call deltas
                    raw_tc_deltas = getattr(delta, "tool_calls", None) or []
                    for tc_delta in raw_tc_deltas:
                        tool_index = getattr(tc_delta, "index", 0) or 0
                        fn = getattr(tc_delta, "function", None)

                        if tool_index not in active_tools:
                            tool_id = (
                                getattr(tc_delta, "id", None)
                                or f"call_{tool_index}"
                            )
                            tool_name = (
                                getattr(fn, "name", None) if fn else None
                            ) or ""
                            active_tools[tool_index] = {
                                "id": tool_id,
                                "name": tool_name,
                                "arguments": "",
                            }
                            seq += 1
                            yield LLMStreamEvent(
                                type=StreamEventType.TOOL_CALL_START,
                                tool_call_id=tool_id,
                                tool_name=tool_name,
                                tool_index=tool_index,
                                sequence=seq,
                            )
                        else:
                            late_id = getattr(tc_delta, "id", None)
                            if late_id:
                                active_tools[tool_index]["id"] = late_id

                        if fn is not None:
                            args_piece = getattr(fn, "arguments", None)
                            if isinstance(args_piece, str) and args_piece:
                                active_tools[tool_index]["arguments"] += args_piece
                                seq += 1
                                yield LLMStreamEvent(
                                    type=StreamEventType.TOOL_CALL_DELTA,
                                    tool_call_id=active_tools[tool_index]["id"],
                                    tool_name=active_tools[tool_index]["name"],
                                    tool_index=tool_index,
                                    tool_arguments_delta=args_piece,
                                    sequence=seq,
                                )

                chunk_finish = getattr(choice, "finish_reason", None)
                if chunk_finish:
                    finish_reason = chunk_finish

        except asyncio.CancelledError:
            try:
                await stream.close()
            except Exception:
                pass
            raise
        except Exception as exc:
            seq += 1
            yield _error_event(
                _map_openai_exception(
                    exc, provider=self.provider_id, model=compiled.model
                ),
                sequence=seq,
            )
            return

        # Emit TOOL_CALL_COMPLETE for each accumulated tool.
        for tool_idx in sorted(active_tools.keys()):
            tool = active_tools[tool_idx]
            parsed_args: Any = tool["arguments"]
            if isinstance(parsed_args, str) and parsed_args:
                try:
                    parsed_args = json.loads(parsed_args)
                except Exception:
                    parsed_args = {"raw": parsed_args}
            elif not parsed_args:
                parsed_args = {}
            seq += 1
            yield LLMStreamEvent(
                type=StreamEventType.TOOL_CALL_COMPLETE,
                tool_call_id=tool["id"],
                tool_name=tool["name"],
                tool_index=tool_idx,
                tool_arguments_complete=parsed_args,
                sequence=seq,
            )

        seq += 1
        yield LLMStreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE,
            finish_reason=finish_reason or "stop",
            usage=captured_usage,
            sequence=seq,
        )

    # ------------------------------------------------------------------
    # ProviderAdapter: discover_models
    # ------------------------------------------------------------------

    async def discover_models(
        self, connection: Optional[ConnectionContext] = None
    ) -> List[Dict[str, Any]]:
        """
        Query ``/ai/models/search`` and merge with hardcoded ``model_facts``.
        """
        try:
            response = await self._http.get(f"{self._models_base}/models/search")
            response.raise_for_status()
            payload = response.json()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Cloudflare model discovery failed: %s", exc
            )
            return []

        raw_models = payload.get("result") or []
        results: List[Dict[str, Any]] = []
        seen_ids: set = set()

        for model in raw_models:
            model_id = model.get("name") or model.get("id")
            if not isinstance(model_id, str):
                continue
            if not model_id.startswith("@cf/"):
                continue
            if model_id in seen_ids:
                continue
            seen_ids.add(model_id)

            facts = self._model_facts.get(model_id, {})
            # Two complementary image-classification signals:
            #   * marker-based detection (works before facts exist)
            #   * live ``task`` property from discovery
            # Either one flags the model as image-generation.
            is_image = (
                self._is_image_model(model_id)
                or self._task_property_says_image(model)
                or bool(facts.get("image_generation"))
            )

            entry: Dict[str, Any] = {
                "id": model_id,
                "display_name": (
                    model.get("description")
                    or facts.get("display_name")
                    or model_id
                )[:80],
                "type": "image" if is_image else "llm",
            }

            # Capabilities block — surfaced to the model picker so the
            # UI can badge image models and enable/disable tool-calling
            # / vision / reasoning features accurately.
            caps: Dict[str, bool] = {}
            if facts.get("vision"):
                caps["vision"] = True
            if facts.get("tools"):
                caps["trained_for_tool_use"] = True
            if facts.get("reasoning"):
                caps["reasoning"] = True
            if is_image:
                caps["image_generation"] = True
            if caps:
                entry["capabilities"] = caps

            # Image models have no token limits — skip those fields
            # so the UI does not display nonsense zeros.
            if not is_image:
                ctx_len = (
                    facts.get("max_context_length")
                    or _extract_property(model, "max_input_tokens")
                )
                if ctx_len:
                    entry["max_context_length"] = ctx_len

                out_len = (
                    facts.get("max_output_tokens")
                    or _extract_property(model, "max_output_tokens")
                )
                if out_len:
                    entry["max_output_tokens"] = out_len

            results.append(entry)

        # Ensure hardcoded models appear even if the live list did not
        # include them (e.g., deprecated-but-still-usable models).
        for model_id, facts in self._model_facts.items():
            if model_id in seen_ids:
                continue
            is_image = self._is_image_model(model_id) or bool(
                facts.get("image_generation")
            )
            entry: Dict[str, Any] = {
                "id": model_id,
                "display_name": facts.get("display_name") or model_id,
                "type": "image" if is_image else "llm",
            }
            caps = {}
            if facts.get("vision"):
                caps["vision"] = True
            if facts.get("tools"):
                caps["trained_for_tool_use"] = True
            if facts.get("reasoning"):
                caps["reasoning"] = True
            if is_image:
                caps["image_generation"] = True
            if caps:
                entry["capabilities"] = caps
            if not is_image:
                if facts.get("max_context_length"):
                    entry["max_context_length"] = facts["max_context_length"]
                if facts.get("max_output_tokens"):
                    entry["max_output_tokens"] = facts["max_output_tokens"]
            results.append(entry)

        return results

    # ------------------------------------------------------------------
    # ProviderAdapter: validate_connection
    # ------------------------------------------------------------------

    async def validate_connection(
        self, connection: Optional[ConnectionContext] = None
    ) -> Dict[str, Any]:
        """
        Ping ``/ai/models/search`` (cheap, no inference cost).

        Uses the ``per_page=1`` query parameter to minimize payload size.
        Returns ``{ok, message, latency_ms}`` — never raises.
        """
        started_at = time.time()
        try:
            response = await self._http.get(
                f"{self._models_base}/models/search",
                params={"per_page": 1},
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return {
                "ok": False,
                "message": str(exc),
                "latency_ms": round((time.time() - started_at) * 1000.0, 2),
            }

        latency_ms = round((time.time() - started_at) * 1000.0, 2)

        if response.status_code == 200:
            return {
                "ok": True,
                "message": "Cloudflare Workers AI reachable.",
                "latency_ms": latency_ms,
            }

        message = _short_body(response)
        if response.status_code == 401:
            message = f"Authentication failed: {message}"
        elif response.status_code == 403:
            message = f"Permission denied: {message}"
        elif response.status_code == 404:
            message = f"Account not found: {message}"

        return {
            "ok": False,
            "message": message,
            "latency_ms": latency_ms,
            "status_code": response.status_code,
        }

    # ------------------------------------------------------------------
    # ProviderAdapter: get_model_metadata
    # ------------------------------------------------------------------

    async def get_model_metadata(
        self, model_id: str
    ) -> Optional[Dict[str, Any]]:
        """Return metadata for a specific model, or ``None``."""
        for model in await self.discover_models():
            if model["id"] == model_id:
                return model
        return None

    # ------------------------------------------------------------------
    # ProviderAdapter: close
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Release both HTTP clients. Idempotent, never raises."""
        try:
            await self._client.close()
        except Exception as exc:
            logger.debug("OpenAI client close raised: %s", exc)

        try:
            await self._http.aclose()
        except Exception as exc:
            logger.debug("httpx client close raised: %s", exc)

        try:
            await self._external_http.aclose()
        except Exception as exc:
            logger.debug("external httpx client close raised: %s", exc)

    # ==================================================================
    # Internal helpers
    # ==================================================================

    # ------------------------------------------------------------------
    # Image model detection
    # ------------------------------------------------------------------

    @staticmethod
    def _is_image_model(model_id: Optional[str]) -> bool:
        """Return True when ``model_id`` is a Cloudflare image-generation model.

        Primary detection via the marker list in ``_IMAGE_MODEL_MARKERS``.
        Case-insensitive substring match — Cloudflare model IDs are
        lowercase by convention but we do not rely on that.

        Returns False for:
          * ``None`` / empty / non-string inputs.
          * Chat models whose IDs do NOT contain an image marker
            (e.g. ``@cf/meta/llama-3.3-70b-instruct-fp8-fast``).
          * Anything whose markers do NOT appear verbatim in the id.

        A False negative is safe (request fails with the original 400
        the user would have seen anyway). A false positive is worse
        (a chat request routed to ``/ai/run/{model}`` returns bytes
        the model runner cannot parse), which is why we require a
        known family marker rather than a loose regex.
        """
        if not model_id or not isinstance(model_id, str):
            return False
        lower = model_id.strip().lower()
        return any(marker in lower for marker in _IMAGE_MODEL_MARKERS)

    @staticmethod
    def _task_property_says_image(model: Dict[str, Any]) -> bool:
        """Return True when the live discovery record declares an image task.

        Cloudflare's ``/ai/models/search`` response includes a
        ``properties`` array. Among those properties is ``task``, whose
        value is one of: ``text-generation``, ``text-to-image``,
        ``text-embeddings``, ``image-to-text``, ``automatic-speech-*``,
        etc.

        Used ONLY to enrich discovery output. Routing decisions still
        hinge on ``_is_image_model`` (marker-based), so a discovery
        hiccup does not silently change behavior.
        """
        props = model.get("properties") or []
        if not isinstance(props, list):
            return False
        for entry in props:
            if not isinstance(entry, dict):
                continue
            if entry.get("property_id") != "task":
                continue
            value = entry.get("value")
            if not isinstance(value, str):
                continue
            v = value.lower()
            if "text-to-image" in v or "image-generation" in v:
                return True
        return False

    # ------------------------------------------------------------------
    # Image generation — payload builder
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_prompt_from_request(request: LLMRequest) -> str:
        """Extract the user's prompt from an LLMRequest for image models.

        Cloudflare image endpoints take a single ``prompt`` string and
        nothing else. The system prompt (if any) is deliberately NOT
        prepended: system prompts in PELDRUN are chat-persona
        instructions ("You are a helpful assistant") that would pollute
        an image prompt. If the caller wants style directives, they
        must appear in the user message itself.

        Multimodal user content is flattened: only ``{"type": "text"}``
        parts are concatenated. ``image_url`` parts are ignored — the
        Cloudflare text-to-image endpoints do NOT accept image input
        (image-to-image is a separate model family we do not route).
        """
        user_text = ""
        for msg in reversed(request.messages or []):
            if not isinstance(msg, dict):
                continue
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                user_text = content.strip()
                break
            if isinstance(content, list):
                fragments = [
                    p.get("text", "").strip()
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                ]
                fragments = [f for f in fragments if f]
                if fragments:
                    user_text = " ".join(fragments)
                    break
        return user_text

    def _build_image_payload(self, request: LLMRequest) -> Dict[str, Any]:
        """Assemble the ``/ai/run/{model}`` payload for an image model.

        Per-family defaults + caller overrides:

          * ``flux-*``  — ``steps`` (1-8, default 4).
          * ``sdxl`` / ``stable-diffusion`` / ``playground`` /
            ``dreamshaper`` — ``num_steps`` (default 20).

        ``provider_options`` on the request is forwarded verbatim
        AFTER the defaults, so callers can tune any parameter
        (``seed``, ``width``, ``height``, ``negative_prompt``,
        ``guidance``, etc.). The only field we refuse to override is
        ``prompt`` itself — it MUST come from the user message, never
        from a stale option, otherwise a forgotten override would
        silently replace the user's actual request.
        """
        prompt = self._extract_prompt_from_request(request)
        if not prompt:
            raise ProviderInvalidRequestError(
                "Image-generation request has no user prompt. "
                "Provide a text message describing the image to generate.",
                provider=self.provider_id,
                model=request.model_id,
            )

        model_lower = request.model_id.lower()
        body: Dict[str, Any] = {"prompt": prompt}

        # Per-family defaults. Flux uses the short ``steps`` field
        # (1-8) and its sweet spot is 4. SD/Playground/DreamShaper use
        # the longer ``num_steps`` field (typically 20-30).
        if "flux" in model_lower:
            body["steps"] = 4
        elif any(
            m in model_lower
            for m in ("sdxl", "stable-diffusion", "playground", "dreamshaper")
        ):
            body["num_steps"] = 20

        # Caller overrides. Exclude ``prompt`` to keep it single-sourced.
        provider_options = getattr(request, "provider_options", None) or {}
        if isinstance(provider_options, dict):
            for key, value in provider_options.items():
                if key == "prompt":
                    continue
                body[key] = value

        return body

    # ------------------------------------------------------------------
    # Image generation — request execution
    # ------------------------------------------------------------------

    async def _extract_image_from_response(
        self,
        response: httpx.Response,
        request: LLMRequest,
    ) -> Tuple[Optional[bytes], Optional[str], Optional[str]]:
        """Extract image bytes from ANY Cloudflare response shape.

        Returns ``(image_bytes, detected_mime, error_message)``.

        Handles every shape Cloudflare has been observed to return
        across its image-model families:

          1. **Raw image body** — ``Content-Type: image/*`` and the
             body IS the image. (Some newer endpoints.)

          2. **Data URI** — ``{"result": {"image": "data:image/png;
             base64,iVBOR..."}}``. ``flux-2-klein-*`` and other
             recent models use this. ``base64.b64decode`` on the
             whole string WITHOUT stripping the prefix produces
             garbage bytes (the ``:;`` and ``,`` are dropped but
             ``dataimagepngbase64`` remains as bogus base64),
             which fails magic-byte validation downstream.

          3. **Plain base64** — ``{"result": {"image": "iVBOR..."}}``.
             The classic format used by ``flux-1-schnell``.

          4. **URL** — ``{"result": {"image": "https://..."}}``.
             Fetched server-side and cached by the browser's CDN.

          5. **Nested list/dict** — ``{"result": {"images": [...]}}``
             or ``{"result": {"image": {"base64": "...", "url": "..."}}}``.

        Fields probed in order: ``image``, ``image_url``, ``images``,
        ``data``, ``output``. This order reflects observed behavior
        — ``image`` is by far the most common, and the rest are
        escape hatches for future format drift.

        Any failure is logged at INFO/WARNING with enough context to
        diagnose without a live reproducer (keys, types, 100-char
        preview of the offending field).
        """
        content_type = (response.headers.get("content-type") or "").lower()

        # ---------- Case 1: raw image body ----------
        if content_type.startswith("image/"):
            return response.content, content_type.split(";")[0].strip(), None

        # ---------- JSON path ----------
        try:
            payload = response.json()
        except Exception as exc:
            return None, None, (
                f"the provider returned a non-JSON, non-image response "
                f"({type(exc).__name__}: {exc})."
            )

        if not isinstance(payload, dict):
            return None, None, (
                f"the provider returned an unexpected payload type: "
                f"{type(payload).__name__}."
            )

        if not payload.get("success", True):
            _msg = ""
            for _entry in payload.get("errors") or []:
                if isinstance(_entry, dict):
                    _msg = str(_entry.get("message") or "")
                    if _msg:
                        break
            return None, None, (
                f"the provider returned success=false: "
                f"{_msg or 'no error message given'}."
            )

        result = payload.get("result")
        if not isinstance(result, dict):
            logger.warning(
                "CF_IMG_DEBUG: result is %s, not dict. payload_keys=%s preview=%r",
                type(result).__name__,
                list(payload.keys()),
                str(result)[:160],
            )
            return None, None, (
                "the provider's response did not contain a result object."
            )

        # Log at WARNING level so diagnostics remain visible even when INFO is filtered.
        logger.warning(
            "CF_IMG_DEBUG: content_type=%s result_keys=%s",
            content_type,
            list(result.keys()),
        )

        # ---------- Locate the image payload ----------
        image_data: Any = None
        source_field: str = ""
        for field in ("image", "image_url", "images", "data", "output"):
            if field in result:
                image_data = result[field]
                source_field = field
                break

        if image_data is None:
            return None, None, (
                "the provider's response did not include an image field "
                f"(available keys: {list(result.keys())})."
            )

        # Log a preview so the exact format is visible in the console.
        if isinstance(image_data, (bytes, bytearray)):
            logger.info(
                "CF image: field=%s type=bytes len=%d head=%r",
                source_field,
                len(image_data),
                bytes(image_data[:16]),
            )
        elif isinstance(image_data, str):
            logger.info(
                "CF image: field=%s type=str len=%d preview=%r",
                source_field,
                len(image_data),
                image_data[:80],
            )
        else:
            logger.info(
                "CF image: field=%s type=%s",
                source_field,
                type(image_data).__name__,
            )

        # ---------- Case 5a: list → take first ----------
        if isinstance(image_data, list):
            if not image_data:
                return None, None, (
                    "the provider returned an empty image list."
                )
            image_data = image_data[0]

        # ---------- Case 5b: dict → probe common keys ----------
        if isinstance(image_data, dict):
            for field in ("base64", "b64_json", "data", "url", "image"):
                if field in image_data:
                    image_data = image_data[field]
                    break
            else:
                return None, None, (
                    "the provider's image object did not contain a "
                    "recognized key (expected base64, b64_json, data, "
                    "url, or image)."
                )

        # ---------- String cases ----------
        if isinstance(image_data, str):
            text = image_data.strip()
            if not text:
                return None, None, (
                    "the provider's image field was empty."
                )

            # Case 2: data URI (flux-2-klein-* observed)
            if text.startswith("data:"):
                # Format: "data:image/png;base64,iVBOR..."
                header, _, b64_payload = text.partition(",")
                clean_b64 = "".join(b64_payload.split())
                mime_hint: Optional[str] = None
                if "image/" in header:
                    # Extract "image/png" from "data:image/png;base64"
                    _seg = header.split("image/", 1)[1].split(";", 1)[0].strip()
                    mime_hint = f"image/{_seg}" if _seg else None
                import base64 as _b64
                try:
                    decoded = _b64.b64decode(clean_b64, validate=True)
                    logger.info(
                        "CF image data-URI decoded: mime_hint=%s bytes=%d head_hex=%s",
                        mime_hint,
                        len(decoded),
                        decoded[:16].hex(),
                    )
                    return decoded, mime_hint, None
                except Exception as exc:
                    return None, None, (
                        f"the provider returned a data URI whose base64 "
                        f"payload could not be decoded ({type(exc).__name__})."
                    )

            # Case 4: URL
            if text.startswith(("http://", "https://")):
                try:
                    img_resp = await self._external_http.get(
                        text, follow_redirects=True
                    )
                    if img_resp.status_code >= 400:
                        return None, None, (
                            f"the provider's image URL returned HTTP "
                            f"{img_resp.status_code}."
                        )
                    _resp_ct = (
                        img_resp.headers.get("content-type") or ""
                    ).lower()
                    _mime_hint = (
                        _resp_ct.split(";")[0].strip() if _resp_ct else None
                    )
                    return img_resp.content, _mime_hint, None
                except Exception as exc:
                    return None, None, (
                        f"could not fetch the provider's image URL "
                        f"({type(exc).__name__}: {exc})."
                    )

            # Case 3: plain base64
            import base64 as _b64
            try:
                return _b64.b64decode(text, validate=True), None, None
            except Exception as exc:
                return None, None, (
                    f"the provider's image field is neither a valid "
                    f"data URI, URL, nor base64 payload "
                    f"({type(exc).__name__})."
                )

        return None, None, (
            f"the provider's image field had an unsupported type: "
            f"{type(image_data).__name__}."
        )

    async def _generate_image(self, request: LLMRequest) -> LLMResponse:
        """Call ``/ai/run/{model}`` and decode the returned image.

        Accepts BOTH payload encodings that Cloudflare exposes:

          * ``application/json`` — ``flux-1-schnell``, ``stable-diffusion``,
            ``dreamshaper``, etc.
          * ``multipart/form-data`` — newer models such as
            ``flux-2-klein-*``. Cloudflare returns HTTP 400 with the
            message ``"required properties at '/' are 'multipart'"``
            when JSON is sent to these.

        Strategy: try JSON first (works for the majority of models),
        then retry as multipart ONLY when the 400 response explicitly
        mentions ``multipart``. This is cheap (one extra API call in
        the rare case) and avoids model-ID hardcoding.

        Response parsing is delegated to ``_extract_image_from_response``
        which handles every observed Cloudflare response shape (raw
        bytes, data URI, plain base64, URL, nested objects/lists).

        On any failure, ``content`` carries a human-readable error
        message (never empty). This bypasses ``chat_dispatch.py``'s
        ``_EMPTY_RESULT_TEXT`` fallback so the user sees the actual
        reason instead of "no content was returned by the model."
        """
        from peldrun.llm.output_media import (
            LLMOutputPart,
            detect_image_mime,
        )

        started_at = time.time()
        try:
            body = self._build_image_payload(request)
        except ProviderInvalidRequestError as build_err:
            return LLMResponse(
                content=f"Image generation setup failed: {build_err}",
                model=request.model_id,
                raw={"error": str(build_err)},
                finish_reason="error",
                latency_ms=round((time.time() - started_at) * 1000.0, 2),
            )

        url = f"{self._models_base}/run/{request.model_id}"

        # ---------- Attempt 1: JSON payload ----------
        try:
            response = await self._http.post(url, json=body)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(
                "Cloudflare image call failed for %r: %s",
                request.model_id,
                exc,
            )
            return LLMResponse(
                content=f"Image generation failed: network error ({exc}).",
                model=request.model_id,
                raw={"error": f"network: {exc}"},
                finish_reason="error",
                latency_ms=round((time.time() - started_at) * 1000.0, 2),
            )

        # ---------- Attempt 2 (conditional): multipart retry ----------
        if response.status_code == 400:
            _needs_multipart = False
            try:
                _err_payload = response.json()
                _errors = _err_payload.get("errors") or []
                for _entry in _errors:
                    if not isinstance(_entry, dict):
                        continue
                    _msg = str(_entry.get("message") or "").lower()
                    if "multipart" in _msg:
                        _needs_multipart = True
                        break
            except Exception:
                _needs_multipart = False

            if _needs_multipart:
                logger.info(
                    "Cloudflare model %r requires multipart/form-data; "
                    "retrying with encoded form fields.",
                    request.model_id,
                )
                _form_fields: Dict[str, Any] = {}
                for _k, _v in body.items():
                    if _v is None:
                        continue
                    if isinstance(_v, (dict, list)):
                        _form_fields[_k] = (None, json.dumps(_v))
                    else:
                        _form_fields[_k] = (None, str(_v))
                try:
                    response = await self._http.post(url, files=_form_fields)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.error(
                        "Cloudflare image multipart retry failed for "
                        "%r: %s",
                        request.model_id,
                        exc,
                    )
                    return LLMResponse(
                        content=(
                            f"Image generation failed: network error "
                            f"({exc})."
                        ),
                        model=request.model_id,
                        raw={"error": f"network: {exc}"},
                        finish_reason="error",
                        latency_ms=round(
                            (time.time() - started_at) * 1000.0, 2
                        ),
                    )

        latency_ms = round((time.time() - started_at) * 1000.0, 2)

        # ---------- HTTP error ----------
        if response.status_code >= 400:
            try:
                err_body = response.json()
            except Exception:
                err_body = response.text[:500]

            _short_err = ""
            try:
                if isinstance(err_body, dict):
                    _errs = err_body.get("errors") or []
                    if _errs and isinstance(_errs[0], dict):
                        _short_err = str(_errs[0].get("message") or "")
                if not _short_err and isinstance(err_body, str):
                    _short_err = err_body[:300]
            except Exception:
                pass

            logger.error(
                "Cloudflare image endpoint returned HTTP %d for %r: %r",
                response.status_code,
                request.model_id,
                err_body,
            )
            return LLMResponse(
                content=(
                    f"Image generation failed (HTTP "
                    f"{response.status_code})"
                    + (f": {_short_err}" if _short_err else ".")
                ),
                model=request.model_id,
                raw={
                    "error": f"HTTP {response.status_code}",
                    "upstream": err_body,
                },
                finish_reason="error",
                latency_ms=latency_ms,
            )

        # ---------- Extract image bytes (any shape) ----------
        image_bytes, mime_hint, extract_err = await self._extract_image_from_response(
            response, request
        )

        if image_bytes is None:
            logger.error(
                "Cloudflare image extraction failed for %r: %s",
                request.model_id,
                extract_err or "unknown reason",
            )
            return LLMResponse(
                content=(
                    f"Image generation failed: "
                    f"{extract_err or 'the provider response could not be parsed.'}"
                ),
                model=request.model_id,
                raw={"error": extract_err or "extract_failed"},
                finish_reason="error",
                latency_ms=latency_ms,
            )

        if not image_bytes:
            return LLMResponse(
                content="Image generation failed: the provider returned an empty image.",
                model=request.model_id,
                raw={"error": "empty_image"},
                finish_reason="error",
                latency_ms=latency_ms,
            )

        # Always log the first decoded bytes at WARNING level so the real
        # format is visible even when INFO logging is filtered.
        logger.warning(
            "CF_IMG_DEBUG: decoded bytes=%d head_hex=%s head_ascii=%r",
            len(image_bytes),
            bytes(image_bytes[:16]).hex(),
            bytes(image_bytes[:32]),
        )

        # Unwrap nested encodings (data URI inside base64, double base64)
        # until the payload starts with a recognised image signature.
        import base64 as _b64_unwrap

        for _attempt in range(3):
            if detect_image_mime(image_bytes):
                break
            try:
                _as_text = bytes(image_bytes).strip().decode("ascii")
            except UnicodeDecodeError:
                break
            if _as_text.startswith("data:"):
                _as_text = _as_text.partition(",")[2]
            try:
                image_bytes = _b64_unwrap.b64decode(
                    "".join(_as_text.split()), validate=True
                )
            except Exception:
                break
            mime_hint = None
            logger.warning(
                "CF_IMG_DEBUG: unwrapped nested encoding (attempt %d) "
                "bytes=%d head_hex=%s",
                _attempt + 1,
                len(image_bytes),
                bytes(image_bytes[:16]).hex(),
            )

        # Fail fast with a diagnosable error instead of a silent
        # persistence failure downstream.
        if not detect_image_mime(image_bytes):
            _head_hex = bytes(image_bytes[:16]).hex()
            logger.error(
                "Cloudflare image has unrecognised signature for %r: head_hex=%s",
                request.model_id,
                _head_hex,
            )
            return LLMResponse(
                content=(
                    "Image generation failed: the provider returned data "
                    f"with an unrecognised image signature (head_hex={_head_hex})."
                ),
                model=request.model_id,
                raw={"error": "unrecognised_signature", "head_hex": _head_hex},
                finish_reason="error",
                latency_ms=latency_ms,
            )

        # Trust the actual magic bytes over the declared content-type.
        authoritative_mime = (
            detect_image_mime(image_bytes) or mime_hint or "image/png"
        )

        try:
            output_part = LLMOutputPart.image_part_from_bytes(
                data=image_bytes,
                mime_type=authoritative_mime,
                position=1,
                metadata={
                    "provider": "cloudflare-ai",
                    "model": request.model_id,
                    "prompt": body["prompt"],
                },
            )
        except (ValueError, TypeError) as exc:
            logger.error(
                "Cloudflare image rejected by validation for %r: %s",
                request.model_id,
                exc,
            )
            return LLMResponse(
                content=(
                    f"Image generation failed: the returned image was "
                    f"rejected during validation ({exc})."
                ),
                model=request.model_id,
                raw={"error": f"invalid_image: {exc}"},
                finish_reason="error",
                latency_ms=latency_ms,
            )

        logger.info(
            "Cloudflare image generated: model=%s bytes=%d mime=%s "
            "dimensions=%sx%s latency=%sms",
            request.model_id,
            len(image_bytes),
            authoritative_mime,
            output_part.width,
            output_part.height,
            latency_ms,
        )

        return LLMResponse(
            content="",
            model=request.model_id,
            output_parts=[output_part],
            finish_reason="stop",
            latency_ms=latency_ms,
            ttft_ms=latency_ms,
            raw={"cloudflare_response": {"success": True}},
        )

    async def _stream_image(
        self, request: LLMRequest,
    ) -> AsyncIterator[LLMStreamEvent]:
        """Streaming wrapper for image models.

        Cloudflare image endpoints do NOT support SSE. This method
        produces a synthetic event sequence that mimics the contract
        every other adapter honors, so downstream consumers
        (StreamNormalizer, ToolCallAgent, _ToolCallAgentBridge) do
        not need a special case.

        Error handling
        --------------
        When ``_generate_image`` fails, we emit the error text as a
        ``CONTENT_DELTA`` and then a normal ``MESSAGE_COMPLETE``
        with ``finish_reason="error"``. This has two benefits:

          1. The response's ``content`` field ends up carrying the
             actual error message (instead of empty string), so
             ``chat_dispatch.py`` does NOT fall back to its generic
             "no content was returned" placeholder. The user sees
             *why* generation failed.

          2. We do NOT emit ``PROVIDER_ERROR``. That event causes
             StreamNormalizer to raise a RuntimeError, which
             ``invoke_chat_llm`` interprets as a transient streaming
             failure and retries with a non-streaming call — making
             the exact same failing Cloudflare request a second time
             (double neuron consumption, double log lines, no
             benefit). Emitting a normal completion avoids that.

        Success path is unchanged: one ``IMAGE_OUTPUT`` event per
        image part, followed by a normal ``MESSAGE_COMPLETE``.
        """
        seq = 0

        seq += 1
        yield LLMStreamEvent(
            type=StreamEventType.MESSAGE_START,
            sequence=seq,
        )

        response = await self._generate_image(request)

        # -------- Error path --------
        if response.finish_reason == "error":
            error_text = (
                response.content
                or "Image generation failed with no additional details."
            )
            seq += 1
            yield LLMStreamEvent(
                type=StreamEventType.CONTENT_DELTA,
                content_delta=error_text,
                sequence=seq,
            )
            seq += 1
            yield LLMStreamEvent(
                type=StreamEventType.MESSAGE_COMPLETE,
                finish_reason="error",
                sequence=seq,
            )
            return

        # -------- Success path --------
        for part in response.output_parts:
            if part.type != "image":
                continue
            seq += 1
            image_event = LLMStreamEvent(
                type=StreamEventType.IMAGE_OUTPUT,
                image_data=part.data,
                image_mime_type=part.mime_type,
                image_sha256=part.sha256,
                image_width=part.width,
                image_height=part.height,
                image_size_bytes=part.size_bytes,
                image_position=part.position,
                provider_metadata=dict(part.metadata or {}),
                sequence=seq,
            )
            # Diagnostic: compare the payload before and after the
            # pydantic model construction to locate any mutation.
            logger.warning(
                "CF_IMG_DEBUG[stream]: part_type=%s part_len=%s part_head=%s "
                "| event_type=%s event_len=%s event_head=%s",
                type(part.data).__name__,
                len(part.data),
                bytes(part.data[:8]).hex(),
                type(image_event.image_data).__name__,
                len(image_event.image_data or b""),
                bytes((image_event.image_data or b"")[:8]).hex(),
            )
            yield image_event

        seq += 1
        yield LLMStreamEvent(
            type=StreamEventType.MESSAGE_COMPLETE,
            finish_reason="stop",
            sequence=seq,
        )

    def _load_model_facts(self) -> Dict[str, Dict[str, Any]]:
        """
        Load ``model_facts`` from the package's ``manifest.json``.

        Same pattern as ``gigachat``'s adapter: the plugin descriptor
        provides ``package_dir``. Falls back to walking up from this
        module's location if the descriptor is unavailable (e.g., during
        local unit tests).
        """
        package_dir: Optional[str] = None

        raw_extra = self._connection.extra_params or {}
        plugin_info = raw_extra.get("_peldrun_plugin")
        if isinstance(plugin_info, dict):
            candidate = plugin_info.get("package_dir")
            if isinstance(candidate, str) and candidate:
                package_dir = candidate

        if not package_dir:
            # src/cloudflare_ai_peldrun/adapter.py -> package root
            package_dir = str(Path(__file__).parent.parent)

        try:
            manifest_path = Path(package_dir) / "manifest.json"
            if not manifest_path.is_file():
                logger.debug(
                    "No manifest.json found at %s; model_facts will be empty.",
                    manifest_path,
                )
                return {}

            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            facts = data.get("model_facts") or {}
            if not isinstance(facts, dict):
                return {}

            return {
                str(k): dict(v)
                for k, v in facts.items()
                if isinstance(v, dict)
            }
        except Exception as exc:
            logger.warning("Could not load model_facts: %s", exc)
            return {}

    def _build_chat_kwargs(
        self, compiled: CompiledRequest, *, stream: bool
    ) -> Dict[str, Any]:
        """Assemble kwargs for ``chat.completions.create``."""
        messages: List[Dict[str, Any]] = []
        if compiled.system_prompt:
            messages.append(
                {"role": "system", "content": compiled.system_prompt}
            )
        messages.extend(compiled.messages)

        kwargs: Dict[str, Any] = {
            "model": compiled.model,
            "messages": messages,
            "stream": stream,
        }

        # Generation parameters. Cloudflare Workers AI uses ``max_tokens``
        # (not ``max_completion_tokens``), so we intentionally send
        # ``max_tokens`` here even though it is deprecated upstream.
        for key in (
            "max_tokens",
            "temperature",
            "top_p",
            "stop",
            "seed",
            "frequency_penalty",
            "presence_penalty",
        ):
            value = compiled.generation.get(key)
            if value is not None:
                kwargs[key] = value

        # Tools. Normalize the compiler's dict-form generic modes to the
        # string form OpenAI's SDK expects ("auto"/"none"/"required").
        if compiled.tools:
            kwargs["tools"] = compiled.tools
            if compiled.tool_choice:
                tc = compiled.tool_choice
                if isinstance(tc, dict) and tc.get("type") in (
                    "auto",
                    "none",
                    "required",
                ):
                    kwargs["tool_choice"] = tc["type"]
                else:
                    kwargs["tool_choice"] = tc

        # Structured output.
        if compiled.response_format:
            kwargs["response_format"] = compiled.response_format

        # Reasoning — Cloudflare supports ``reasoning_effort`` on some
        # models (QwQ, R1, Kimi). It must go through ``extra_body`` for
        # the OpenAI SDK.
        if compiled.reasoning:
            effort = compiled.reasoning.get("reasoning_effort")
            if effort:
                extra_body = dict(kwargs.get("extra_body") or {})
                extra_body["reasoning_effort"] = effort
                kwargs["extra_body"] = extra_body

        # Streaming usage: Cloudflare accepts ``stream_options`` on the
        # compatible endpoint for models that report usage.
        if stream:
            kwargs["stream_options"] = {"include_usage": True}

        # Provider-option escape hatch (e.g., rejectIfBusy).
        if compiled.provider_options:
            kwargs.update(compiled.provider_options)

        return kwargs

    def _convert_response(
        self, response: Any, model: str
    ) -> LLMResponse:
        """Convert an OpenAI ``ChatCompletion`` into ``LLMResponse``."""
        choices = getattr(response, "choices", None) or []
        if not choices:
            return LLMResponse(
                content="",
                model=getattr(response, "model", model) or model,
                raw=response,
                usage=_convert_usage(getattr(response, "usage", None)),
                finish_reason="stop",
            )

        first = choices[0]
        message = getattr(first, "message", None)

        # Content may be a plain string or a list of parts (rare).
        content = getattr(message, "content", None) if message else None
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) if isinstance(part, dict) else str(part)
                for part in content
            )

        # Reasoning text extraction (some models expose it via model_extra).
        reasoning_text: Optional[str] = None
        if message is not None:
            extra = getattr(message, "model_extra", None) or {}
            if isinstance(extra, dict):
                for key in ("reasoning_content", "reasoning", "thinking"):
                    value = extra.get(key)
                    if isinstance(value, str) and value:
                        reasoning_text = value
                        break

        # Tool calls.
        tool_calls = _extract_tool_calls(message)

        finish_reason = getattr(first, "finish_reason", None)

        return LLMResponse(
            content=content or "",
            reasoning=reasoning_text,
            reasoning_content=reasoning_text,
            thought=reasoning_text,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=_convert_usage(getattr(response, "usage", None)),
            model=getattr(response, "model", model) or model,
            raw=response,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_tool_calls(message: Any) -> List[ToolCall]:
    """Convert ``message.tool_calls`` to ``ToolCall`` instances."""
    if message is None:
        return []
    raw_calls = getattr(message, "tool_calls", None) or []
    result: List[ToolCall] = []
    for idx, tc in enumerate(raw_calls):
        fn = getattr(tc, "function", None)
        if fn is None:
            continue
        name = getattr(fn, "name", None) or ""
        raw_args = getattr(fn, "arguments", None)
        parsed_args: Any
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args)
            except Exception:
                parsed_args = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            parsed_args = raw_args
        else:
            parsed_args = {}
        result.append(
            ToolCall(
                id=getattr(tc, "id", None) or f"call_{idx}",
                name=name,
                arguments=parsed_args,
                type="function",
            )
        )
    return result


def _convert_usage(raw_usage: Any) -> Optional[TokenUsage]:
    """Convert OpenAI ``CompletionUsage`` into ``TokenUsage``."""
    if raw_usage is None:
        return None

    inp = getattr(raw_usage, "prompt_tokens", None)
    out = getattr(raw_usage, "completion_tokens", None)
    total = getattr(raw_usage, "total_tokens", None)

    cached: Optional[int] = None
    prompt_details = getattr(raw_usage, "prompt_tokens_details", None)
    if prompt_details is not None:
        cached = getattr(prompt_details, "cached_tokens", None)

    reasoning: Optional[int] = None
    completion_details = getattr(raw_usage, "completion_tokens_details", None)
    if completion_details is not None:
        reasoning = getattr(completion_details, "reasoning_tokens", None)

    if inp is None and out is None and total is None:
        return None

    return TokenUsage(
        input_tokens=int(inp) if inp is not None else None,
        output_tokens=int(out) if out is not None else None,
        total_tokens=int(total) if total is not None else (
            int(inp or 0) + int(out or 0)
        ),
        cached_input_tokens=int(cached) if cached is not None else None,
        reasoning_output_tokens=int(reasoning) if reasoning is not None else None,
        source=UsageSource.PROVIDER,
        estimated=False,
    )


def _extract_property(model: Dict[str, Any], property_id: str) -> Optional[int]:
    """
    Extract a numeric property from the Cloudflare model search payload.

    Cloudflare's response shape:
        "properties": [{"property_id": "max_input_tokens", "value": 32000}, ...]
    """
    props = model.get("properties") or []
    if not isinstance(props, list):
        return None
    for entry in props:
        if not isinstance(entry, dict):
            continue
        if entry.get("property_id") != property_id:
            continue
        value = entry.get("value")
        if value is None:
            continue
        try:
            return int(value)
        except (ValueError, TypeError):
            continue
    return None


def _short_body(response: httpx.Response, limit: int = 200) -> str:
    """Return a truncated body for error messages."""
    try:
        text = response.text
    except Exception:
        return f"HTTP {response.status_code}"
    text = text.strip()
    if not text:
        return f"HTTP {response.status_code}"
    return text[:limit]


def _map_openai_exception(
    exc: BaseException, *, provider: str, model: str
) -> ProviderError:
    """Translate an OpenAI SDK exception into a canonical ProviderError."""
    if isinstance(exc, openai.AuthenticationError):
        return ProviderAuthError(
            str(exc), provider=provider, model=model, status_code=401
        )
    if isinstance(exc, openai.PermissionDeniedError):
        return ProviderAuthError(
            str(exc), provider=provider, model=model, status_code=403
        )
    if isinstance(exc, openai.RateLimitError):
        return ProviderRateLimitError(
            str(exc), provider=provider, model=model, status_code=429
        )
    if isinstance(exc, openai.APITimeoutError):
        return ProviderTimeoutError(
            str(exc), provider=provider, model=model, phase="request"
        )
    if isinstance(exc, openai.APIConnectionError):
        return ProviderConnectionError(
            str(exc), provider=provider, model=model
        )
    if isinstance(exc, openai.BadRequestError):
        return ProviderInvalidRequestError(
            str(exc), provider=provider, model=model, status_code=400
        )
    if isinstance(exc, openai.APIStatusError):
        status = getattr(exc, "status_code", 500) or 500
        if status >= 500:
            return ProviderUnavailableError(
                str(exc), provider=provider, model=model, status_code=status
            )
        return ProviderInvalidRequestError(
            str(exc), provider=provider, model=model, status_code=status
        )
    if isinstance(exc, openai.APIError):
        return ProviderUnavailableError(
            str(exc), provider=provider, model=model
        )

    return ProviderError(
        f"{type(exc).__name__}: {exc}", provider=provider, model=model
    )


def _error_event(err: ProviderError, *, sequence: int) -> LLMStreamEvent:
    """Wrap a ``ProviderError`` in a ``PROVIDER_ERROR`` stream event."""
    return LLMStreamEvent(
        type=StreamEventType.PROVIDER_ERROR,
        error=err.to_dict(),
        sequence=sequence,
    )


__all__ = ["CloudflareAIAdapter"]
