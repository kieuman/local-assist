"""Conversation platform for Assist Canonicalizer."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import hashlib
import inspect
import logging
import re
import time
import unicodedata
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import timedelta
from functools import partial
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from homeassistant.components import conversation
from homeassistant.components.conversation.const import HOME_ASSISTANT_AGENT
from homeassistant.components.conversation.models import (
    AbstractConversationAgent,
    ConversationInput,
    ConversationResult,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import MATCH_ALL
from homeassistant.core import HomeAssistant, ServiceResponse
from homeassistant.helpers import intent
from homeassistant.util import dt as dt_util

if TYPE_CHECKING:
    from homeassistant.components.conversation.chat_log import ChatLog
    from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from homeassistant.helpers import area_registry, device_registry, entity_registry

from .const import (
    CONVERSATION_INPUT_OPTIONAL_FIELDS,
    DATA_RUNTIME,
    DEFAULT_HOTWORD_MIN_CONFIDENCE,
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_MAX_PREFLIGHT_ATTEMPTS,
    DOMAIN,
    NAME,
    ConfigKey,
    ConversationInputField,
    FallbackReason,
)
from .indexer import CanonicalIndex
from .normalization import normalize_text
from .preparation import async_prepare_language_caches
from .ranking import (
    ConfidenceGateDecision,
    RankedCandidate,
    evaluate_confidence_gates,
    match_hotword_prefix,
)
from .recognition import (
    RecognitionObservation,
    async_observe_delegated_text,
    metadata_matches_observation,
)
from .rehydration import get_wildcard_rehydration
from .runtime import CanonicalizerRuntime
from .utils import (
    elapsed_ms,
    intent_context_from_area_name,
    normalize_language,
    resolve_entry_hotword_options,
    resolve_entry_thresholds,
    strip_hotword_prefix,
)

_LOGGER = logging.getLogger(__name__)

# Safety guard: a fuzzy match must never change an explicitly spoken floor.
_FLOOR_WORDS = {
    "mot": 1,
    "hai": 2,
    "ba": 3,
    "bon": 4,
    "tu": 4,
    "nam": 5,
    "sau": 6,
    "bay": 7,
    "tam": 8,
    "chin": 9,
    "muoi": 10,
}
_FLOOR_PATTERN = re.compile(
    r"\b(?:tang|lau|t)\s*[- ]?\s*(\d{1,2}|mot|hai|ba|bon|tu|nam|sau|bay|tam|chin|muoi)\b"
)
_CONTROL_PATTERN = re.compile(
    r"\b(?:bat|tat|mo|dong|khoa|mo khoa|chuyen|tang|giam|dat|set|turn|switch)\b"
)


def _fold_vietnamese(text: str) -> str:
    """Fold accents for comparing floor identifiers, not device names."""
    text = text.lower().replace("đ", "d")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def _explicit_floors(text: str) -> frozenset[int]:
    """Return floor numbers explicitly spoken in the request."""
    folded = _fold_vietnamese(text)
    return frozenset(
        int(v) if v.isdigit() else _FLOOR_WORDS[v] for v in _FLOOR_PATTERN.findall(folded)
    )


def _protected_floor_command(text: str) -> bool:
    """Identify a control command whose requested floor must remain unchanged."""
    folded = _fold_vietnamese(text)
    return bool(_explicit_floors(text) and _CONTROL_PATTERN.search(folded))


_SEARCH_TOPIC = re.compile(
    r"\b(?:thoi tiet|du bao|tin tuc|ty gia|gia vang|gia xang|chung khoan|weather|news)\b"
)
_SEARCH_PREFIX = re.compile(
    r"^(?:(?:hay|giup toi|cho toi|ban co the)\s+)*(?:tim kiem|tra cuu|tim hieu|giai thich|ke cho toi|dich|viet|tom tat|tai sao|vi sao|ai la|cai gi la|the nao la|what is|who is|why|how to)\b"  # noqa: E501
)
_SEARCH_QUESTION = re.compile(r"\b(?:la gi|la ai|nhu the nao|bao nhieu|o dau|khi nao|nam nao)\s*$")
_DEVICE_WORD = re.compile(
    r"\b(?:den|quat|dieu hoa|may lanh|nuoc nong|binh nong lanh|may suoi|robot|hut bui|cong tac|o cam|rem|cua|khoa|cam bien|thiet bi|trong nha|home assistant|hen gio|lich hen|nhiet do phong|do am phong)\b"  # noqa: E501
)
_DEVICE_ACTION = re.compile(
    r"\b(?:bat|tat|mo|dong|khoa|chuyen|dieu khien|hen gio|huy lich|ve sinh|hut bui|lau nha|ve sac|ve dock|dung|tam dung|khoi dong|turn on|turn off)\b"  # noqa: E501
)


def _is_search_query(text: str) -> bool:
    """Conservative local routing; uncertain requests keep the existing path."""
    folded = _fold_vietnamese(text).strip().rstrip("?!., ")
    if (
        not folded
        or _explicit_floors(text)
        or _DEVICE_WORD.search(folded)
        or _DEVICE_ACTION.search(folded)
    ):
        return False
    return bool(
        _SEARCH_TOPIC.search(folded)
        or _SEARCH_PREFIX.search(folded)
        or _SEARCH_QUESTION.search(folded)
    )


# Explicit read-only queries: exact device names/aliases, no fuzzy execution.
_STATUS_PREFIX = re.compile(
    r"^(?:(?:hay|giup toi|cho toi)\s+)*(?:kiem tra(?: trang thai)?|xem trang thai|trang thai(?: cua)?)\s+(.+)$"  # noqa: E501
)
_STATUS_SUFFIX = re.compile(
    r"^(.+?)\s+(?:dang bat hay tat|dang mo hay dong|co dang bat khong|co bat khong|dang bat khong|bat hay tat|dang o trang thai nao|bao nhieu)$"  # noqa: E501
)
_STATUS_DOMAINS = {
    "light",
    "switch",
    "fan",
    "climate",
    "cover",
    "lock",
    "binary_sensor",
    "sensor",
    "input_boolean",
    "vacuum",
    "media_player",
}


def _status_target(text: str) -> str | None:
    """Extract an exact device name from a read-only status question."""
    folded = _fold_vietnamese(text).strip().rstrip("?!., ")
    match = _STATUS_PREFIX.fullmatch(folded) or _STATUS_SUFFIX.fullmatch(folded)
    if not match:
        return None
    target = match.group(1).strip()
    if re.search(r"\b(?:roi|va|sau do|neu|thi|hay bat|hay tat)\b", target):
        return None
    return target


# Local on/off scheduler. Ambiguous requests never execute a device action.
_LOCAL_TIMER_ACTION = re.compile(r"^(?P<action>bat|tat)\s+(?P<entity>.+)$")
_LOCAL_TIME_AMOUNT = r"(?:(?P<hours>\d+)\s*(?:gio|tieng)\s*)?(?:(?P<minutes>\d+)\s*phut\s*)?(?:(?P<seconds>\d+)\s*giay\s*)?"  # noqa: E501
_LOCAL_REL = re.compile(r"^sau\s+" + _LOCAL_TIME_AMOUNT + r"(?:nua)?$")
_LOCAL_HALF = re.compile(r"^sau\s+(?:nua\s+tieng|nua\s+gio)(?:\s+nua)?$")
_LOCAL_AT = re.compile(
    r"^luc\s+(?P<hour>\d{1,2})\s*(?:gio|h|:)\s*(?P<minute>\d{1,2})?\s*(?:phut)?$"
)
_LOCAL_FOR = re.compile(r"\s+trong\s+(?P<length>.+?)(?:\s+roi\s+(?:bat|tat)(?:\s+(?:lai|di))?)?$")


def _duration_seconds(text: str) -> int | None:
    """Convert a Vietnamese duration phrase to seconds."""
    text = text.strip()
    if text in {"nua tieng", "nua gio"}:
        return 1800
    match = re.fullmatch(_LOCAL_TIME_AMOUNT, text)
    if match is None or not any(match.groupdict().values()):
        return None
    seconds = (
        int(match.group("hours") or 0) * 3600
        + int(match.group("minutes") or 0) * 60
        + int(match.group("seconds") or 0)
    )
    return seconds if seconds > 0 else None


def _parse_local_timer(text: str) -> tuple[str, str, int, int | None, bool] | None:
    """Return action, device, start delay, optional active length, immediate flag."""
    folded = _fold_vietnamese(text).strip()
    active_length = None
    for_match = _LOCAL_FOR.search(folded)
    if for_match:
        active_length = _duration_seconds(for_match.group("length"))
        if active_length is None:
            return None
        folded = folded[: for_match.start()].strip()
    start_delay = 0
    scheduled = False
    for pattern in (_LOCAL_HALF, _LOCAL_REL, _LOCAL_AT):
        # Locate the final scheduling clause without swallowing the device name.
        match = re.search(r"\s+(?:sau|luc)\s+.+$", folded)
        if match is None:
            continue
        clause = folded[match.start() :].strip()
        found = pattern.fullmatch(clause)
        if not found:
            continue
        scheduled = True
        folded = folded[: match.start()].strip()
        if pattern is _LOCAL_HALF:
            start_delay = 1800
        elif pattern is _LOCAL_REL:
            start_delay = _duration_seconds(clause[4:].removesuffix(" nua").strip()) or 0
        else:
            hour, minute = int(found.group("hour")), int(found.group("minute") or 0)
            if hour > 23 or minute > 59:
                return None
            now = dt_util.now()
            target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if target <= now:
                target += timedelta(days=1)
            start_delay = max(1, int((target - now).total_seconds()))
        break
    if not scheduled and active_length is None:
        return None
    if scheduled and start_delay <= 0:
        return None
    command = _LOCAL_TIMER_ACTION.fullmatch(folded)
    if command is None:
        return None
    return (
        command.group("action"),
        command.group("entity"),
        start_delay,
        active_length,
        not scheduled,
    )


def _timer_device_key(text: str) -> str:
    """Match full names, allowing only tầng N / TN spelling differences."""
    folded = _fold_vietnamese(text).strip()
    folded = re.sub(
        r"\b(?:tang|lau)\s*(\d{1,2}|mot|hai|ba|bon|tu|nam|sau|bay|tam|chin|muoi)\b",
        lambda m: "t" + (m.group(1) if m.group(1).isdigit() else str(_FLOOR_WORDS[m.group(1)])),
        folded,
    )
    folded = re.sub(
        r"\bt\s+(\d{1,2}|mot|hai|ba|bon|tu|nam|sau|bay|tam|chin|muoi)\b",
        lambda m: "t" + (m.group(1) if m.group(1).isdigit() else str(_FLOOR_WORDS[m.group(1)])),
        folded,
    )
    return re.sub(r"\s+", " ", folded)


_ASYNC_CONVERSE_PARAMETERS = frozenset(inspect.signature(conversation.async_converse).parameters)
type ChatLogDelta = dict[str, object]


@runtime_checkable
class ChatLogDeltaListener(Protocol):
    """Callback shape used by Home Assistant chat-log delta listeners."""

    def __call__(self, log: object, delta: ChatLogDelta) -> object:
        """Consume one chat-log delta."""
        ...


@dataclass(frozen=True, slots=True)
class _PreflightSelection:
    """One live-valid candidate selected after bounded preflight."""

    ranked_candidate: RankedCandidate
    delegated_text: str
    observation: RecognitionObservation
    decision: ConfidenceGateDecision
    attempt_count: int
    attempted_text_keys: frozenset[str]


@dataclass(frozen=True, slots=True)
class _RankedRequest:
    """Ranked candidates and thresholds for one conversation request."""

    ranked: tuple[RankedCandidate, ...]
    decision: ConfidenceGateDecision
    min_confidence: float
    min_margin: float


@dataclass(frozen=True, slots=True)
class _PreflightAttempt:
    """One distinct delegated text selected for live recognition."""

    ranked_candidate: RankedCandidate
    delegated_text: str
    delegated_key: str
    decision: ConfidenceGateDecision


@runtime_checkable
class _ChatLogWithDeltaListener(Protocol):
    """Protocol for chat log objects exposing a delta listener."""

    delta_listener: ChatLogDeltaListener | TaskDeltaWrapper | None


@dataclass(slots=True)
class _PreflightState:
    """Mutable state for the bounded preflight search."""

    remaining: list[RankedCandidate]
    attempted_texts: set[str]
    intent_divergent_fallback: _PreflightSelection | None
    pending_decision: ConfidenceGateDecision | None


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the Assist Canonicalizer conversation entity."""
    runtime = hass.data[DOMAIN][config_entry.entry_id][DATA_RUNTIME]
    if not isinstance(runtime, CanonicalizerRuntime):
        msg = "Assist Canonicalizer runtime is not loaded"
        raise RuntimeError(msg)
    async_add_entities([AssistCanonicalizerConversationEntity(config_entry, runtime)])


class TaskDeltaWrapper:
    """Task-safe wrapper for chat log delta listener."""

    def __init__(self, original_listener: ChatLogDeltaListener | None = None) -> None:
        """Initialize the wrapper."""
        self.original_listener = original_listener
        self._listener_var: contextvars.ContextVar[ChatLogDeltaListener | None] = (
            contextvars.ContextVar("task_listener", default=None)
        )
        self._active_tasks: dict[int, int] = {}

    def __call__(self, log: object, delta: ChatLogDelta) -> None:
        """Forward callbacks to task-local listener if active, else to original listener."""
        if (listener := self._listener_var.get()) is not None:
            listener(log, delta)
        elif self.original_listener is not None:
            self.original_listener(log, delta)

    def set_listener(
        self, listener: ChatLogDeltaListener
    ) -> contextvars.Token[ChatLogDeltaListener | None]:
        """Register the task-local listener."""
        with contextlib.suppress(RuntimeError):
            if (task := asyncio.current_task()) is not None:
                task_id = id(task)
                self._active_tasks[task_id] = self._active_tasks.get(task_id, 0) + 1
        return self._listener_var.set(listener)

    def reset_listener(self, token: contextvars.Token[ChatLogDeltaListener | None]) -> None:
        """Deregister the task-local listener."""
        with contextlib.suppress(RuntimeError):
            if (task := asyncio.current_task()) is not None:
                task_id = id(task)
                if task_id in self._active_tasks:
                    self._active_tasks[task_id] -= 1
                    if self._active_tasks[task_id] <= 0:
                        del self._active_tasks[task_id]
        self._listener_var.reset(token)

    def has_active_listeners(self) -> bool:
        """Return whether there are active listeners."""
        return len(self._active_tasks) > 0


def _snapshot_entry_hotword(val: object) -> tuple[str, ...]:
    """Return an immutable snapshot of a hotword configuration value."""
    if isinstance(val, set):
        return tuple(sorted(item.strip() for item in val if isinstance(item, str) and item.strip()))
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes, Mapping)):
        return tuple(item.strip() for item in val if isinstance(item, str) and item.strip())
    if isinstance(val, str) and (stripped := val.strip()):
        return (stripped,)
    return ()


class AssistCanonicalizerConversationEntity(
    conversation.ConversationEntity,
    AbstractConversationAgent,
):
    """Protect HassIL-supported input, then canonicalize unsupported Assist requests."""

    _attr_has_entity_name = True
    _attr_name = NAME
    _attr_supported_features = conversation.ConversationEntityFeature.CONTROL

    def __init__(self, entry: ConfigEntry, runtime: CanonicalizerRuntime) -> None:
        """Initialize the conversation entity."""
        super().__init__()
        self._entry = entry
        self._runtime = runtime
        self._attr_unique_id = f"{entry.entry_id}-conversation"
        self._cached_hotword_state: tuple[object, ...] | None = None
        self._cached_hotword_options: tuple[bool, Sequence[str], float] | None = None

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return languages accepted from the active Assist pipeline."""
        return MATCH_ALL

    async def async_added_to_hass(self) -> None:
        """Register this entity as a Home Assistant conversation agent."""
        await super().async_added_to_hass()
        conversation.async_set_agent(self.hass, self._entry, self)

    async def async_will_remove_from_hass(self) -> None:
        """Unregister this entity from Home Assistant conversation agents."""
        conversation.async_unset_agent(self.hass, self._entry)
        await super().async_will_remove_from_hass()

    async def async_process(self, user_input: ConversationInput) -> ConversationResult:
        """Process a request through the lifecycle provided by the installed HA."""
        if hasattr(conversation.ConversationEntity, "_async_handle_message"):
            return await super().async_process(user_input)
        return await self._async_process_request(user_input)

    async def _async_handle_message(
        self,
        user_input: ConversationInput,
        chat_log: ChatLog,
    ) -> ConversationResult:
        """Process a request inside the modern Home Assistant chat-log lifecycle."""
        return await self._async_process_request(user_input)

    async def _async_process_request(
        self,
        user_input: ConversationInput,
    ) -> ConversationResult:
        """Process one request after Home Assistant establishes its lifecycle context."""
        started_at = time.monotonic()
        request_id = user_input.conversation_id or getattr(user_input.context, "id", None)
        self._runtime.update_diagnostics(
            clear_last_fallback_reason=True,
            clear_last_error=True,
            clear_request_trace=True,
            last_request_id=request_id,
        )
        try:
            result = await self._async_process_with_runtime(user_input)
        except Exception as err:
            self._runtime.update_diagnostics(
                last_query_latency_ms=elapsed_ms(started_at),
                last_fallback_reason=FallbackReason.UNEXPECTED_EXCEPTION,
                last_error=str(err),
            )
            return self._error_result(user_input, str(err))
        self._runtime.update_diagnostics(last_query_latency_ms=elapsed_ms(started_at))
        return result

    async def async_prepare(self, language: str | None = None) -> None:
        """Prepare the agent for a language."""
        if not language:
            return
        language = normalize_language(language)
        index = self._runtime.get_index(language)
        if index is None:
            index = await self._runtime.async_load_index_from_store(self.hass, language)
        if index is None:
            await self._runtime.async_rebuild_index(self.hass, language)
        await async_prepare_language_caches(self.hass, self._runtime, language)

    async def async_reload(self, language: str | None = None) -> None:
        """Reload cached indexes for a language."""
        self._cached_hotword_state = None
        self._cached_hotword_options = None
        await self._runtime.async_clear_index(
            self.hass,
            normalize_language(language) if language else None,
        )

    def _get_hotword_options(self) -> tuple[bool, Sequence[str], float]:
        """Return cached hotword options if config entry state has not changed."""
        opts = getattr(self._entry, "options", None) or {}
        data = getattr(self._entry, "data", None) or {}
        state = (
            id(self._entry),
            ConfigKey.ENABLE_HOTWORD in opts,
            bool(opts.get(ConfigKey.ENABLE_HOTWORD)),
            ConfigKey.HOTWORD in opts,
            _snapshot_entry_hotword(opts.get(ConfigKey.HOTWORD)),
            ConfigKey.HOTWORD_MIN_CONFIDENCE in opts,
            opts.get(ConfigKey.HOTWORD_MIN_CONFIDENCE),
            ConfigKey.ENABLE_HOTWORD in data,
            bool(data.get(ConfigKey.ENABLE_HOTWORD)),
            ConfigKey.HOTWORD in data,
            _snapshot_entry_hotword(data.get(ConfigKey.HOTWORD)),
            ConfigKey.HOTWORD_MIN_CONFIDENCE in data,
            data.get(ConfigKey.HOTWORD_MIN_CONFIDENCE),
        )
        if self._cached_hotword_state != state:
            resolved_options = resolve_entry_hotword_options(self._entry)
            self._cached_hotword_options = resolved_options
            self._cached_hotword_state = state
        return self._cached_hotword_options or (False, (), DEFAULT_HOTWORD_MIN_CONFIDENCE)

    def _is_hotword_matched(self, user_input: ConversationInput) -> tuple[bool, str]:
        """Return whether user input starts with a configured hotword and the stripped text."""
        enable_hotword, hotword, min_confidence = self._get_hotword_options()
        if not enable_hotword or not hotword or not user_input.text:
            return False, user_input.text
        language = normalize_language(user_input.language) if user_input.language else None
        matched, _score, matched_hw = match_hotword_prefix(
            user_input.text,
            hotword,
            min_confidence=min_confidence,
            language=language,
        )
        if matched and matched_hw:
            stripped = strip_hotword_prefix(user_input.text, matched_hw, already_matched=True)
            return True, stripped
        return False, user_input.text

    async def _async_try_assist_pipeline_shortcut(
        self, user_input: ConversationInput
    ) -> ConversationResult | None:
        """Try HassIL when the active Assist pipeline has not already done so.

        With ``prefer_local_intents`` enabled, Home Assistant tries local intents
        before falling back to this conversation agent, so repeating that work here
        would duplicate the pipeline's HassIL-first routing. When the option is
        disabled, the pipeline delegates directly to this entity and this shortcut
        supplies the equivalent HassIL-first behavior.

        Direct calls without an active pipeline run skip this pipeline-specific
        shortcut. A shortcut error or rejected HassIL result is non-terminal:
        chat-log state is restored, then canonical matching and the configured
        fallback agent remain available.
        """
        chat_log = self._get_active_chat_log()
        old_len = len(chat_log.content) if chat_log is not None else None

        try:
            from homeassistant.components.assist_pipeline.const import DOMAIN as PIPELINE_DOMAIN

            pipeline_data = self.hass.data.get(PIPELINE_DOMAIN)
            current_pipeline = None
            if (
                pipeline_data
                and user_input.context
                and (pipeline_runs := getattr(pipeline_data, "pipeline_runs", None))
            ):
                for runs_dict in getattr(pipeline_runs, "_pipeline_runs", {}).values():
                    for run in runs_dict.values():
                        if run.context and run.context.id == user_input.context.id:
                            current_pipeline = run.pipeline
                            break
                    if current_pipeline:
                        break

            if current_pipeline is None or getattr(current_pipeline, "prefer_local_intents", False):
                return None

            shortcut_result = await self._delegate_with_capture(
                user_input.text,
                user_input,
                chat_log,
                old_len,
            )
            if shortcut_result is None:
                return None
        except Exception as err:
            _LOGGER.debug(
                "Assist pipeline shortcut path not available: %s",
                err,
            )
            return None

        self._runtime.update_diagnostics(clear_last_error=True)
        return shortcut_result

    async def _delegate_with_capture(
        self,
        text: str,
        user_input: ConversationInput,
        chat_log: ChatLog | None,
        old_len: int | None,
        *,
        update_diagnostics_on_error: bool = False,
        return_error_result: bool = False,
    ) -> ConversationResult | None:
        """Delegate text and capture/play back deltas silently, restoring on failure."""
        deltas: list[ChatLogDelta] = []
        try:
            with self._capture_chat_log_deltas(chat_log) as captured:
                result = await self._delegate_text(
                    text,
                    user_input,
                    primary=True,
                )
                deltas = captured
            if self._result_has_error(result):
                self._restore_chat_log_content(chat_log, old_len)
                return result if return_error_result else None
        except Exception as err:
            if update_diagnostics_on_error:
                self._runtime.update_diagnostics(last_error=str(err))
            self._restore_chat_log_content(chat_log, old_len)
            raise

        try:
            self._play_back_deltas(chat_log, deltas)
        except Exception as err:
            _LOGGER.debug("Error during chat log delta playback: %s", err)
        return result

    async def _async_process_with_runtime(
        self, user_input: ConversationInput
    ) -> ConversationResult:
        """Apply pipeline-aware HassIL protection, canonicalization, and fallback.

        Home Assistant owns the HassIL-first boundary when ``prefer_local_intents`` is
        enabled; otherwise the shortcut supplies it before ranking. Direct entity
        calls have no pipeline-level protection and intentionally skip the shortcut.
        Every unsuccessful local path still delegates the original text to the
        configured fallback agent.
        """
        timer_result = await self._async_try_local_timer(user_input)
        if timer_result is not None:
            _LOGGER.info("[Router] LOCAL_TIMER")
            return timer_result

        is_hotword, hotword_stripped_text = self._is_hotword_matched(user_input)
        status_result = self._try_local_status(hotword_stripped_text, user_input)
        if status_result is not None:
            return status_result
        if _status_target(hotword_stripped_text) is not None and not _is_search_query(
            hotword_stripped_text
        ):
            chat_log = self._get_active_chat_log()
            old_len = len(chat_log.content) if chat_log is not None else None
            local_result = await self._delegate_with_capture(
                hotword_stripped_text, user_input, chat_log, old_len
            )
            if local_result is not None:
                return local_result
            return self._error_result(
                user_input,
                "Không xác định được thiết bị cần kiểm tra. Bạn hãy nói rõ tên thiết bị.",
            )
        search_agent_enabled = bool(self._configured_search_agent_id())
        if search_agent_enabled and (
            _is_search_query(hotword_stripped_text)
            or (
                (
                    _SEARCH_PREFIX.search(_fold_vietnamese(hotword_stripped_text).strip())
                    or _SEARCH_QUESTION.search(
                        _fold_vietnamese(hotword_stripped_text).strip().rstrip("?!., ")
                    )
                )
                and not _DEVICE_ACTION.search(_fold_vietnamese(hotword_stripped_text))
            )
        ):
            # Try exact local intents first; never fuzzy-match a clear search query.
            chat_log = self._get_active_chat_log()
            old_len = len(chat_log.content) if chat_log is not None else None
            local_result = await self._delegate_with_capture(
                hotword_stripped_text, user_input, chat_log, old_len
            )
            if local_result is not None:
                return local_result
            return await self._async_delegate_search(hotword_stripped_text, user_input)
        if is_hotword and not _protected_floor_command(hotword_stripped_text):
            self._runtime.update_diagnostics(
                last_fallback_reason=FallbackReason.HOTWORD_MATCHED,
                execution_result="hotword_fallback",
            )
            chat_log = self._get_active_chat_log()
            self._sync_chat_log_current_user_text(
                chat_log,
                user_input.text,
                hotword_stripped_text,
            )
            return await self._delegate_text(hotword_stripped_text, user_input, primary=False)

        # Do not use the shortcut for floor-qualified device commands.
        if not _protected_floor_command(user_input.text) and (
            shortcut_result := await self._async_try_assist_pipeline_shortcut(user_input)
        ):
            return shortcut_result

        language = normalize_language(user_input.language)
        index = await self._async_request_index(language)
        if index is None:
            return await self._delegate_raw_text(user_input)

        ranked_request = await self._async_rank_request(user_input, language, index)
        if ranked_request is None:
            return await self._delegate_raw_text(user_input)

        if ranked_request.decision.accepted_candidate is None:
            self._runtime.update_diagnostics(
                last_fallback_reason=(
                    ranked_request.decision.rejection_reason or FallbackReason.LOW_CONFIDENCE
                ),
                execution_result="raw_fallback",
            )
            return await self._delegate_raw_text(user_input)

        return await self._async_execute_ranked_request(ranked_request, user_input)

    def _try_local_status(
        self, text: str, user_input: ConversationInput
    ) -> ConversationResult | None:
        """Read exact exposed entity state without invoking an LLM or a service."""
        target = _status_target(text)
        if target is None:
            return None
        from homeassistant.components.homeassistant.exposed_entities import async_should_expose

        registry = entity_registry.async_get(self.hass)
        key = _timer_device_key(target)
        matches = []
        for state in self.hass.states.async_all():
            if state.domain not in _STATUS_DOMAINS:
                continue
            if not async_should_expose(self.hass, "conversation", state.entity_id):
                continue
            entry = registry.async_get(state.entity_id)
            if entry is not None and entry.disabled_by is not None:
                continue
            names = [state.name] if isinstance(state.name, str) else []
            if entry is not None:
                names.extend(
                    name
                    for name in (entry.name, entry.original_name, *(entry.aliases or []))
                    if isinstance(name, str)
                )
            if any(isinstance(name, str) and _timer_device_key(name) == key for name in names):
                matches.append(state)
        if not matches:
            return None
        _LOGGER.info("[Router] LOCAL_STATUS matches=%d", len(matches))
        if len(matches) != 1:
            return self._error_result(
                user_input, "Có nhiều thiết bị trùng tên. Bạn hãy nói rõ thiết bị cần kiểm tra."
            )
        state = matches[0]
        labels = {
            "on": "đang bật",
            "off": "đang tắt",
            "open": "đang mở",
            "closed": "đang đóng",
            "locked": "đang khóa",
            "unlocked": "đang mở khóa",
            "unavailable": "không khả dụng",
            "unknown": "chưa xác định",
        }
        value = labels.get(state.state, state.state)
        if state.domain == "binary_sensor" and state.state in {"on", "off"}:
            value = "đang phát hiện" if state.state == "on" else "không phát hiện"
        unit = state.attributes.get("unit_of_measurement")
        if unit and state.state not in {"unknown", "unavailable"}:
            value = f"{value} {unit}"
        response = intent.IntentResponse(language=user_input.language)
        response.async_set_speech(f"{state.name}: {value}.")
        return ConversationResult(response=response, conversation_id=user_input.conversation_id)

    async def _async_try_local_timer(
        self, user_input: ConversationInput
    ) -> ConversationResult | None:
        """Handle straightforward on/off timers locally, using persistent Pyscript."""
        parsed = _parse_local_timer(user_input.text)
        if parsed is None:
            return None
        action, requested, delay, active_length, immediate = parsed
        requested_key = _timer_device_key(requested)
        registry = entity_registry.async_get(self.hass)
        candidates: set[str] = set()
        for state in self.hass.states.async_all():
            if state.domain not in {"switch", "light", "fan", "input_boolean"}:
                continue
            entry = registry.async_get(state.entity_id)
            if entry is not None and getattr(entry, "disabled_by", None) is not None:
                continue
            names = [state.name] if isinstance(state.name, str) else []
            if entry is not None:
                names.extend(
                    name
                    for name in (
                        entry.name,
                        entry.original_name,
                        *(getattr(entry, "aliases", []) or []),
                    )
                    if isinstance(name, str)
                )
            if any(
                isinstance(name, str) and _timer_device_key(name) == requested_key for name in names
            ):
                candidates.add(state.entity_id)
        if len(candidates) != 1:
            return self._error_result(
                user_input, f"Không tìm thấy duy nhất thiết bị '{requested}'. Không tạo lịch."
            )
        entity_id = next(iter(candidates))
        if not self.hass.services.has_service("pyscript", "devices_schedules_start"):
            return self._error_result(user_input, "Dịch vụ hẹn giờ Pyscript chưa sẵn sàng.")
        service_on = "homeassistant.turn_on" if action == "bat" else "homeassistant.turn_off"
        service_off = "homeassistant.turn_off" if action == "bat" else "homeassistant.turn_on"

        async def schedule(seconds: int, service: str) -> ServiceResponse | None:
            """Create a persistent Pyscript timer for the target entity."""
            return await self.hass.services.async_call(
                "pyscript",
                "devices_schedules_start",
                {
                    "target_entity": entity_id,
                    "duration_seconds": seconds,
                    "actions": [
                        {"action": service, "target": {"entity_id": entity_id}, "data": {}}
                    ],
                    "dedupe_mode": "none",
                },
                blocking=True,
                return_response=True,
                context=user_input.context,
            )

        created_timer_ids: list[str] = []
        try:
            if immediate:
                # Schedule reversal first so the device is not left on without a timer.
                if active_length is None:
                    raise ValueError("Thiếu thời lượng đảo trạng thái.")
                result = await schedule(active_length, service_off)
                if not isinstance(result, dict) or result.get("status") != "scheduled":
                    raise ValueError(f"Lịch đảo trạng thái không được xác nhận: {result}")
                timer_id = result.get("timer_id")
                if not isinstance(timer_id, str):
                    raise ValueError(f"Thiếu timer_id trong phản hồi: {result}")
                created_timer_ids.append(timer_id)
                domain, service = service_on.split(".", 1)
                await self.hass.services.async_call(
                    domain,
                    service,
                    {"entity_id": entity_id},
                    blocking=True,
                    context=user_input.context,
                )
            else:
                # Schedule the end action first, then the start action.
                if active_length is not None:
                    end_result = await schedule(delay + active_length, service_off)
                    if not isinstance(end_result, dict) or end_result.get("status") != "scheduled":
                        raise ValueError(f"Lịch kết thúc không được xác nhận: {end_result}")
                    timer_id = end_result.get("timer_id")
                    if not isinstance(timer_id, str):
                        raise ValueError(f"Thiếu timer_id trong phản hồi: {end_result}")
                    created_timer_ids.append(timer_id)
                result = await schedule(delay, service_on)
                if not isinstance(result, dict) or result.get("status") != "scheduled":
                    raise ValueError(f"Lịch bắt đầu không được xác nhận: {result}")
                timer_id = result.get("timer_id")
                if not isinstance(timer_id, str):
                    raise ValueError(f"Thiếu timer_id trong phản hồi: {result}")
                created_timer_ids.append(timer_id)
        except Exception as err:
            _LOGGER.exception("Local timer scheduling failed")
            for timer_id in created_timer_ids:
                with contextlib.suppress(Exception):
                    await self.hass.services.async_call(
                        "pyscript",
                        "devices_schedules_cancel",
                        {"timer_id": timer_id},
                        blocking=True,
                        return_response=True,
                        context=user_input.context,
                    )
            return self._error_result(user_input, f"Không hoàn tất hẹn giờ: {err}")

        device_state = self.hass.states.get(entity_id)
        device_name = device_state.name if device_state is not None else entity_id
        if immediate:
            message = f"Đã {'bật' if action == 'bat' else 'tắt'} {device_name}, sẽ đảo trạng thái sau {_format_duration_vi(active_length)}."  # noqa: E501
        elif active_length is not None:
            message = (
                f"Đã hẹn {'bật' if action == 'bat' else 'tắt'} {device_name} "
                f"sau {_format_duration_vi(delay)}, duy trì {_format_duration_vi(active_length)} rồi đảo trạng thái."  # noqa: E501
            )
        else:
            message = f"Đã hẹn {'bật' if action == 'bat' else 'tắt'} {device_name} sau {_format_duration_vi(delay)}."  # noqa: E501
        response = intent.IntentResponse(language=user_input.language)
        response.async_set_speech(message)
        return ConversationResult(response=response, conversation_id=user_input.conversation_id)

    async def _async_request_index(self, language: str) -> CanonicalIndex | None:
        """Return the request index and record acquisition failures."""
        index = self._runtime.get_index(language)
        try:
            index = await self._async_load_or_rebuild_index(language, index)
        except Exception as err:
            self._runtime.update_diagnostics(
                last_fallback_reason=FallbackReason.EMPTY_INDEX,
                last_error=str(err),
            )
            return None
        if index is None:
            self._runtime.update_diagnostics(last_fallback_reason=FallbackReason.EMPTY_INDEX)
        return index

    async def _async_rank_request(
        self,
        user_input: ConversationInput,
        language: str,
        index: CanonicalIndex,
    ) -> _RankedRequest | None:
        """Rank one request and record ranking failures."""
        try:
            min_confidence, min_margin = resolve_entry_thresholds(self._entry)
            ranked, decision = await self._async_rank_user_input(
                user_input,
                language,
                index,
                min_confidence,
                min_margin,
            )
        except Exception as err:
            self._runtime.update_diagnostics(
                last_fallback_reason=FallbackReason.RANKING_FAILED,
                last_error=str(err),
            )
            return None
        return _RankedRequest(ranked, decision, min_confidence, min_margin)

    async def _async_execute_ranked_request(
        self,
        ranked_request: _RankedRequest,
        user_input: ConversationInput,
    ) -> ConversationResult:
        """Execute an accepted request and preserve raw fallback on unexpected errors."""
        try:
            return await self._async_execute_accepted_candidates(
                ranked_request.ranked,
                ranked_request.decision,
                user_input,
                ranked_request.min_confidence,
                ranked_request.min_margin,
            )
        except Exception as err:
            _LOGGER.warning(
                "Unexpected error while executing canonical candidates; "
                "delegating original text to the fallback agent: %s",
                err,
            )
            self._runtime.update_diagnostics(
                last_fallback_reason=FallbackReason.UNEXPECTED_EXCEPTION,
                last_error=str(err),
            )
            return await self._delegate_raw_text(user_input)

    async def _async_load_or_rebuild_index(
        self, language: str, index: CanonicalIndex | None
    ) -> CanonicalIndex | None:
        """Load a persisted language index or rebuild it when none is cached."""
        if index is None:
            index = await self._runtime.async_load_index_from_store(
                self.hass,
                language,
            )
        if index is None:
            index = await self._runtime.async_rebuild_index(
                self.hass,
                language,
            )
        return index

    async def _async_rank_user_input(
        self,
        user_input: ConversationInput,
        language: str,
        index: CanonicalIndex,
        min_confidence: float,
        min_margin: float,
    ) -> tuple[tuple[RankedCandidate, ...], ConfidenceGateDecision]:
        """Rank candidates on the executor and publish the gate decision."""
        intent_context = self._intent_context_from_user_input(user_input)
        expected_generation = self._runtime.current_cache_generation
        cached = self._runtime.get_cached_ranking(
            language,
            user_input.text,
            index=index,
            max_candidates=DEFAULT_MAX_CANDIDATES,
            intent_context=intent_context,
            min_confidence=min_confidence,
            min_margin=min_margin,
            expected_generation=expected_generation,
        )
        if cached is not None:
            ranked, decision = cached
            self._runtime.update_diagnostics(confidence_gate=decision.as_json_dict())
            return ranked, decision

        ranked, decision = await self.hass.async_add_executor_job(
            partial(
                self._runtime.rank_and_evaluate,
                intent_context=intent_context,
                min_confidence=min_confidence,
                min_margin=min_margin,
            ),
            language,
            index,
            user_input.text,
            DEFAULT_MAX_CANDIDATES,
        )
        self._runtime.update_diagnostics(confidence_gate=decision.as_json_dict())
        return ranked, decision

    async def _async_execute_accepted_candidates(
        self,
        ranked: tuple[RankedCandidate, ...],
        decision: ConfidenceGateDecision,
        user_input: ConversationInput,
        min_confidence: float,
        min_margin: float,
    ) -> ConversationResult:
        """Preflight, execute, and recover gate-accepted candidates."""
        delegation_texts: dict[RankedCandidate, str | None] = {}
        preflight = await self._async_preflight_ranked_candidates(
            ranked,
            user_input,
            min_confidence,
            min_margin,
            initial_decision=decision,
            delegation_texts=delegation_texts,
        )
        if preflight is None:
            self._runtime.update_diagnostics(
                last_fallback_reason=FallbackReason.VALIDATION_FAILED,
                execution_result="raw_fallback",
            )
            return await self._delegate_raw_text(user_input)

        selected = preflight.ranked_candidate
        delegated_text = preflight.delegated_text
        execution_result = await self._async_execute_ranked_candidate(
            selected,
            user_input,
            delegated_text,
        )
        if execution_result is not None and not self._result_has_error(execution_result):
            self._runtime.update_diagnostics(
                clear_last_error=True,
                execution_result="success",
            )
            return execution_result

        error_code = self._result_error_code(execution_result)
        recovery_result = await self._async_attempt_execution_recovery(
            ranked,
            selected,
            delegated_text,
            error_code,
            min_confidence,
            min_margin,
            user_input,
            preflight,
            delegation_texts,
        )
        if recovery_result is not None:
            return recovery_result

        self._runtime.update_diagnostics(
            last_fallback_reason=FallbackReason.VALIDATION_FAILED,
            execution_result=error_code or "candidate_execution_failed",
        )
        return await self._delegate_raw_text(user_input)

    async def _async_attempt_execution_recovery(
        self,
        ranked: tuple[RankedCandidate, ...],
        selected: RankedCandidate,
        delegated_text: str | None,
        error_code: str | None,
        min_confidence: float,
        min_margin: float,
        user_input: ConversationInput,
        preflight: _PreflightSelection,
        delegation_texts: dict[RankedCandidate, str | None],
    ) -> ConversationResult | None:
        """Execute one re-gated recovery candidate, returning only a success result."""
        recovery = await self._async_ranked_recovery_candidate(
            ranked,
            selected,
            delegated_text,
            error_code,
            min_confidence,
            min_margin,
            user_input,
            excluded_delegated_keys=preflight.attempted_text_keys,
            delegation_texts=delegation_texts,
        )
        if recovery is None:
            return None
        recovery_candidate, recovery_text, recovery_observation = recovery
        self._record_recognition_diagnostics(
            recovery_candidate,
            recovery_text,
            recovery_observation,
            preflight.attempt_count + 1,
        )
        self._runtime.update_diagnostics(recovery_used=True)
        recovery_result = await self._async_execute_ranked_candidate(
            recovery_candidate,
            user_input,
            recovery_text,
        )
        if recovery_result is not None and not self._result_has_error(recovery_result):
            self._runtime.update_diagnostics(
                clear_last_error=True,
                execution_result="success_after_execution_recovery",
            )
            return recovery_result
        return None

    def _intent_context_from_user_input(
        self, user_input: ConversationInput
    ) -> dict[str, dict[str, str]] | None:
        """Return HassIL-style intent context from satellite or device area."""
        area = self._area_from_user_input(user_input)
        if area is None:
            return None
        area_name = getattr(area, "name", None)
        return intent_context_from_area_name(area_name)

    def _area_from_user_input(
        self, user_input: ConversationInput
    ) -> area_registry.AreaEntry | None:
        """Return the request area using Home Assistant registry metadata."""
        try:
            reg_entity = entity_registry.async_get(self.hass)
            reg_device = device_registry.async_get(self.hass)
            reg_area = area_registry.async_get(self.hass)
        except (AttributeError, RuntimeError):
            return None

        area_id: str | None = None
        device_id = user_input.device_id
        satellite_id = getattr(user_input, ConversationInputField.SATELLITE_ID, None)

        if (
            satellite_id is not None
            and (entity_entry := reg_entity.async_get(satellite_id)) is not None
        ):
            area_id = getattr(entity_entry, "area_id", None)
            if satellite_device_id := getattr(
                entity_entry,
                ConversationInputField.DEVICE_ID,
                None,
            ):
                device_id = satellite_device_id

        if (
            area_id is None
            and device_id is not None
            and (device_entry := reg_device.async_get(device_id)) is not None
        ):
            area_id = getattr(device_entry, "area_id", None)

        return None if area_id is None else reg_area.async_get_area(area_id)

    def _candidate_delegation_text(
        self,
        ranked_candidate: RankedCandidate,
        user_input: ConversationInput,
        delegation_texts: dict[RankedCandidate, str | None] | None = None,
    ) -> str | None:
        """Return the rehydrated canonical text to execute for one candidate.

        ``delegation_texts`` memoizes results per request so preflight and
        recovery sweeps do not repeat wildcard stem alignment for the same
        ranked candidate.
        """
        if delegation_texts is not None and ranked_candidate in delegation_texts:
            return delegation_texts[ranked_candidate]
        candidate = ranked_candidate.candidate
        rehydrated, _replacements = get_wildcard_rehydration(candidate, user_input.text)
        result = None if candidate.has_wildcard and rehydrated == candidate.text else rehydrated
        if (
            result is not None
            and _protected_floor_command(user_input.text)
            and _explicit_floors(result) != _explicit_floors(user_input.text)
        ):
            # Reject candidates that omit, add, or change the requested floor.
            _LOGGER.warning(
                "Canonicalizer blocked floor mismatch: input=%r candidate=%r",
                user_input.text,
                result,
            )
            result = None
        if delegation_texts is not None:
            delegation_texts[ranked_candidate] = result
        return result

    def _next_preflight_attempt(
        self,
        state: _PreflightState,
        user_input: ConversationInput,
        min_confidence: float,
        min_margin: float,
        delegation_texts: dict[RankedCandidate, str | None] | None,
    ) -> _PreflightAttempt | None:
        """Return the next distinct gate-accepted text within the attempt budget."""
        while state.remaining and len(state.attempted_texts) < DEFAULT_MAX_PREFLIGHT_ATTEMPTS:
            decision = state.pending_decision
            state.pending_decision = None
            if decision is None:
                decision = self._evaluate_preflight_gate(
                    state.remaining,
                    user_input,
                    min_confidence,
                    min_margin,
                )
            selected = decision.accepted_candidate
            if selected is None:
                return None
            delegated_text = self._candidate_delegation_text(
                selected,
                user_input,
                delegation_texts,
            )
            if delegated_text is None:
                state.remaining = [
                    candidate for candidate in state.remaining if candidate is not selected
                ]
                continue
            delegated_key = normalize_text(delegated_text)
            if not delegated_key or delegated_key in state.attempted_texts:
                state.remaining = self._remaining_distinct_candidates(
                    state.remaining,
                    user_input,
                    delegated_key,
                    delegation_texts,
                )
                continue
            state.attempted_texts.add(delegated_key)
            return _PreflightAttempt(
                selected,
                delegated_text,
                delegated_key,
                decision,
            )
        return None

    async def _async_preflight_ranked_candidates(
        self,
        ranked: Sequence[RankedCandidate],
        user_input: ConversationInput,
        min_confidence: float,
        min_margin: float,
        *,
        initial_decision: ConfidenceGateDecision | None = None,
        delegation_texts: dict[RankedCandidate, str | None] | None = None,
    ) -> _PreflightSelection | None:
        """Return a distinct, fully re-gated, live-valid delegated text.

        An executable parse whose intent disagrees with candidate metadata is
        retained as a safe fallback. Within the bounded attempt budget, prefer
        a lower-ranked surface form of that same intended intent when live
        recognition confirms the metadata. This changes wording, not the
        lexical intent decision, and preserves the original executable result
        when no consistent alternative exists.

        ``initial_decision`` carries the caller's gate evaluation of the full
        ranked sequence so the first iteration does not repeat it.
        """
        state = _PreflightState(list(ranked), set(), None, initial_decision)
        while attempt := self._next_preflight_attempt(
            state,
            user_input,
            min_confidence,
            min_margin,
            delegation_texts,
        ):
            selection, divergent = await self._async_observe_preflight_candidate(
                attempt.ranked_candidate,
                attempt.delegated_text,
                attempt.decision,
                state.attempted_texts,
                user_input,
            )
            if selection is not None:
                return selection
            if divergent is not None and state.intent_divergent_fallback is None:
                state.intent_divergent_fallback = divergent
            state.remaining = self._filter_preflight_remaining(
                state.remaining,
                user_input,
                attempt.delegated_key,
                delegation_texts,
                state.intent_divergent_fallback,
            )

        if state.intent_divergent_fallback is None:
            return None
        return self._finalize_intent_divergent_fallback(
            state.intent_divergent_fallback,
            state.attempted_texts,
        )

    def _evaluate_preflight_gate(
        self,
        remaining: Sequence[RankedCandidate],
        user_input: ConversationInput,
        min_confidence: float,
        min_margin: float,
    ) -> ConfidenceGateDecision:
        """Evaluate confidence gates over remaining candidates and publish the decision."""
        decision = evaluate_confidence_gates(
            remaining,
            min_confidence=min_confidence,
            min_margin=min_margin,
            query=user_input.text,
            language=normalize_language(user_input.language),
        )
        self._runtime.update_diagnostics(confidence_gate=decision.as_json_dict())
        return decision

    async def _async_observe_preflight_candidate(
        self,
        selected: RankedCandidate,
        delegated_text: str,
        decision: ConfidenceGateDecision,
        attempted_texts: set[str],
        user_input: ConversationInput,
    ) -> tuple[_PreflightSelection | None, _PreflightSelection | None]:
        """Observe one delegated text and classify the executable outcome.

        Returns ``(selection, None)`` when live recognition confirms the
        candidate's intended intent, ``(None, selection)`` for an executable
        parse whose intent diverges from candidate metadata, and
        ``(None, None)`` when the text is not executable.
        """
        observation = await async_observe_delegated_text(
            self.hass,
            user_input,
            delegated_text,
        )
        self._record_recognition_diagnostics(
            selected,
            delegated_text,
            observation,
            len(attempted_texts),
        )
        if observation.executable:
            selection = _PreflightSelection(
                ranked_candidate=selected,
                delegated_text=delegated_text,
                observation=observation,
                decision=decision,
                attempt_count=len(attempted_texts),
                attempted_text_keys=frozenset(attempted_texts),
            )
            if observation.intent_name == selected.candidate.intent_name:
                return selection, None
            return None, selection
        return None, None

    def _filter_preflight_remaining(
        self,
        remaining: Sequence[RankedCandidate],
        user_input: ConversationInput,
        delegated_key: str,
        delegation_texts: dict[RankedCandidate, str | None] | None,
        intent_divergent_fallback: _PreflightSelection | None,
    ) -> list[RankedCandidate]:
        """Drop the attempted text and, after a divergence, other-intent candidates."""
        filtered = self._remaining_distinct_candidates(
            remaining,
            user_input,
            delegated_key,
            delegation_texts,
        )
        if intent_divergent_fallback is not None:
            intended_intent = intent_divergent_fallback.ranked_candidate.candidate.intent_name
            filtered = [
                candidate
                for candidate in filtered
                if candidate.candidate.intent_name == intended_intent
            ]
        return filtered

    def _finalize_intent_divergent_fallback(
        self,
        intent_divergent_fallback: _PreflightSelection,
        attempted_texts: set[str],
    ) -> _PreflightSelection:
        """Re-publish diagnostics for the retained intent-divergent fallback selection."""
        self._record_recognition_diagnostics(
            intent_divergent_fallback.ranked_candidate,
            intent_divergent_fallback.delegated_text,
            intent_divergent_fallback.observation,
            len(attempted_texts),
        )
        return _PreflightSelection(
            ranked_candidate=intent_divergent_fallback.ranked_candidate,
            delegated_text=intent_divergent_fallback.delegated_text,
            observation=intent_divergent_fallback.observation,
            decision=intent_divergent_fallback.decision,
            attempt_count=len(attempted_texts),
            attempted_text_keys=frozenset(attempted_texts),
        )

    def _remaining_distinct_candidates(
        self,
        ranked: Sequence[RankedCandidate],
        user_input: ConversationInput,
        attempted_key: str,
        delegation_texts: dict[RankedCandidate, str | None] | None = None,
    ) -> list[RankedCandidate]:
        """Remove every candidate that delegates the attempted normalized text."""
        remaining: list[RankedCandidate] = []
        for candidate in ranked:
            candidate_text = self._candidate_delegation_text(
                candidate, user_input, delegation_texts
            )
            if candidate_text is None or normalize_text(candidate_text) == attempted_key:
                continue
            remaining.append(candidate)
        return remaining

    def _record_recognition_diagnostics(
        self,
        ranked_candidate: RankedCandidate,
        delegated_text: str,
        observation: RecognitionObservation,
        attempt_count: int,
    ) -> None:
        """Publish bounded live-recognition and metadata-divergence evidence."""
        intent_matches, slots_match = metadata_matches_observation(
            ranked_candidate.candidate.intent_name,
            ranked_candidate.candidate.parsed_slots,
            observation,
        )
        metadata_diverged = observation.executable and not (intent_matches and slots_match)
        if not observation.executable or (
            (intent_matches or slots_match) and intent_matches and slots_match
        ):
            divergence_reason = None
        elif not intent_matches and not slots_match:
            divergence_reason = "intent_and_slots"
        elif not intent_matches:
            divergence_reason = "intent"
        else:
            divergence_reason = "slots"
        self._runtime.update_diagnostics(
            clear_recognition_trace=True,
            selected_delegated_text_hash=hashlib.sha256(
                normalize_text(delegated_text).encode()
            ).hexdigest(),
            selected_candidate_source=ranked_candidate.candidate.source.value,
            recognition_kind=observation.kind.value,
            recognition_intent=observation.intent_name,
            recognition_unmatched_count=len(observation.unmatched_entities),
            recognition_latency_ms=observation.latency_ms,
            preflight_attempt_count=attempt_count,
            metadata_diverged=metadata_diverged,
            metadata_intent_matches_observed=(intent_matches if observation.executable else None),
            metadata_slots_match_observed=(slots_match if observation.executable else None),
            metadata_divergence_reason=divergence_reason,
            recovery_used=attempt_count > 1,
            selected_from_fuzzy_registry=(
                ranked_candidate.candidate.metadata.get("registry_retrieval") == "fuzzy"
            ),
        )

    async def _async_execute_ranked_candidate(
        self,
        ranked_candidate: RankedCandidate,
        user_input: ConversationInput,
        delegated_text: str | None = None,
    ) -> ConversationResult | None:
        """Execute one canonical candidate through the primary HassIL agent.

        Wildcard placeholders (e.g. ``shopping_list_item``) in candidate text
        are rehydrated from the original query before delegation so that the
        downstream agent receives real free-text values. Delegate exceptions return
        ``None`` so the caller can preserve the configured fallback-agent contract.
        """
        chat_log = self._get_active_chat_log()
        old_len = len(chat_log.content) if chat_log is not None else None

        if delegated_text is None:
            delegated_text = self._candidate_delegation_text(ranked_candidate, user_input)
        if delegated_text is None:
            return None

        try:
            execution_result = await self._delegate_with_capture(
                delegated_text,
                user_input,
                chat_log,
                old_len,
                update_diagnostics_on_error=True,
                return_error_result=True,
            )
        except Exception:
            return None

        return execution_result

    async def _delegate_raw_text(self, user_input: ConversationInput) -> ConversationResult:
        """Send untouched user text to the configured fallback conversation agent.

        This boundary must remain reachable after every unsuccessful local path,
        including handler errors and delegate exceptions. The configured agent may be
        an LLM and must not be bypassed based on assumptions about local side effects.
        """
        if _protected_floor_command(user_input.text):
            _LOGGER.warning(
                "Canonicalizer blocked unsafe fallback for floor-qualified command: %r",
                user_input.text,
            )
            return self._error_result(
                user_input,
                "Không tìm thấy thiết bị phù hợp với số tầng đã yêu cầu. Không thực hiện lệnh.",
            )
        return await self._delegate_text(user_input.text, user_input, primary=False)

    async def _async_error_allows_candidate_recovery(
        self,
        error_code: str | None,
        delegated_text: str | None,
        user_input: ConversationInput,
    ) -> bool:
        """Return whether an error permits another local canonical-candidate attempt.

        This gate controls only local recovery. It must never be used to decide whether
        the original text reaches the user-configured fallback conversation agent.

        The re-recognition for NO_VALID_TARGETS is deliberate: execution can
        fail against registry state that changed after preflight, so the
        preflight observation must not substitute for a fresh check.
        """
        if error_code == intent.IntentResponseErrorCode.NO_INTENT_MATCH.value:
            return True
        if (
            error_code != intent.IntentResponseErrorCode.NO_VALID_TARGETS.value
            or delegated_text is None
        ):
            return False
        return await self._async_has_unmatched_entities(delegated_text, user_input)

    async def _async_ranked_recovery_candidate(
        self,
        ranked: Sequence[RankedCandidate],
        selected: RankedCandidate,
        delegated_text: str | None,
        error_code: str | None,
        min_confidence: float,
        min_margin: float,
        user_input: ConversationInput,
        *,
        excluded_delegated_keys: frozenset[str] = frozenset(),
        delegation_texts: dict[RankedCandidate, str | None] | None = None,
    ) -> tuple[RankedCandidate, str, RecognitionObservation] | None:
        """Return at most one fully re-gated, error-compatible recovery candidate."""
        if not await self._async_error_allows_candidate_recovery(
            error_code, delegated_text, user_input
        ):
            return None

        remaining = self._recovery_candidate_pairs(
            ranked,
            selected,
            delegated_text,
            user_input,
            excluded_delegated_keys,
            delegation_texts,
        )
        selected_pair = self._gated_recovery_pair(
            remaining,
            min_confidence,
            min_margin,
            user_input,
        )
        if selected_pair is None:
            return None
        candidate, candidate_text = selected_pair
        observation = await async_observe_delegated_text(
            self.hass,
            user_input,
            candidate_text,
        )
        if not observation.executable:
            return None
        return candidate, candidate_text, observation

    def _recovery_candidate_pairs(
        self,
        ranked: Sequence[RankedCandidate],
        selected: RankedCandidate,
        delegated_text: str | None,
        user_input: ConversationInput,
        excluded_delegated_keys: frozenset[str],
        delegation_texts: dict[RankedCandidate, str | None] | None,
    ) -> list[tuple[RankedCandidate, str]]:
        """Return delegable candidate-text pairs excluding attempted delegated texts."""
        delegated_key = normalize_text(delegated_text) if delegated_text is not None else None
        remaining: list[tuple[RankedCandidate, str]] = []
        for candidate in ranked:
            if candidate is selected:
                continue
            candidate_text = self._candidate_delegation_text(
                candidate, user_input, delegation_texts
            )
            if candidate_text is None:
                continue
            candidate_key = normalize_text(candidate_text)
            if candidate_key in excluded_delegated_keys or (
                delegated_key is not None and candidate_key == delegated_key
            ):
                continue
            remaining.append((candidate, candidate_text))
        return remaining

    def _gated_recovery_pair(
        self,
        remaining: list[tuple[RankedCandidate, str]],
        min_confidence: float,
        min_margin: float,
        user_input: ConversationInput,
    ) -> tuple[RankedCandidate, str] | None:
        """Re-gate recovery pairs, publish the decision, and return the accepted pair."""
        decision = evaluate_confidence_gates(
            tuple(candidate for candidate, _text in remaining),
            min_confidence=min_confidence,
            min_margin=min_margin,
            query=user_input.text,
            language=normalize_language(user_input.language),
        )
        self._runtime.update_diagnostics(confidence_gate=decision.as_json_dict())
        accepted = decision.accepted_candidate
        if accepted is None:
            return None
        return next(
            (
                (candidate, candidate_text)
                for candidate, candidate_text in remaining
                if candidate is accepted
            ),
            None,
        )

    async def _async_has_unmatched_entities(
        self,
        delegated_text: str,
        user_input: ConversationInput,
    ) -> bool:
        """Return whether side-effect-free HassIL recognition has unmatched entities."""
        observation = await async_observe_delegated_text(
            self.hass,
            user_input,
            delegated_text,
        )
        return bool(observation.unmatched_entities)

    async def _async_delegate_search(
        self, text: str, user_input: ConversationInput
    ) -> ConversationResult:
        """Use Search Agent when available; otherwise preserve fallback-agent behavior."""
        agent_id = self._configured_search_agent_id()
        fallback_agent_id = self._fallback_agent_id(HOME_ASSISTANT_AGENT)
        if not agent_id.startswith("conversation.") or agent_id in {
            self.entity_id,
            self._entry.entry_id,
            fallback_agent_id,
            HOME_ASSISTANT_AGENT,
        }:
            _LOGGER.warning(
                "[Router] AI_SEARCH unavailable or conflicting; using fallback agent=%s",
                fallback_agent_id,
            )
            return await self._async_delegate_fallback(text, user_input)

        _LOGGER.info("[Router] AI_SEARCH agent=%s", agent_id)
        try:
            result = await conversation.async_converse(
                self.hass,
                text,
                None,
                user_input.context,
                language=user_input.language,
                agent_id=agent_id,
                device_id=user_input.device_id,
            )
        except Exception as err:
            _LOGGER.warning(
                "[Router] AI_SEARCH failed: %s; using fallback agent=%s",
                err,
                fallback_agent_id,
            )
            return await self._async_delegate_fallback(text, user_input)

        # Remove Gemini internal card placeholders from the spoken response only.
        speech = result.response.speech.get("plain", {}).get("speech")
        if isinstance(speech, str):
            cleaned = re.sub(
                r"https?://googleusercontent\.com/card_content/\d+(?![\w/?#=&%-])",
                "",
                speech,
            )
            if cleaned != speech:
                cleaned = re.sub(r"(?m)^[ \t]+$", "", cleaned).strip()
                result.response.speech["plain"]["speech"] = cleaned
        # Keep the caller's conversation ID, not the isolated search session ID.
        return ConversationResult(
            response=result.response, conversation_id=user_input.conversation_id
        )

    async def _async_delegate_fallback(
        self, text: str, user_input: ConversationInput
    ) -> ConversationResult:
        """Delegate directly to the configured fallback without re-entering Search routing."""
        agent_id = self._fallback_agent_id(HOME_ASSISTANT_AGENT)
        optional_arguments = {
            argument: getattr(user_input, argument, None)
            for argument in CONVERSATION_INPUT_OPTIONAL_FIELDS
            if argument in _ASYNC_CONVERSE_PARAMETERS
        }
        try:
            return await conversation.async_converse(
                self.hass,
                text,
                user_input.conversation_id,
                user_input.context,
                language=user_input.language,
                agent_id=agent_id,
                device_id=user_input.device_id,
                **optional_arguments,
            )
        except Exception as err:
            _LOGGER.error("[Router] Fallback agent=%s failed: %s", agent_id, err)
            return self._error_result(
                user_input, "Không thể kết nối AI Search hoặc trợ lý dự phòng."
            )

    def _fallback_named_entities(self, text: str) -> set[str]:
        """Find exposed entities explicitly named in the utterance."""
        from homeassistant.components.homeassistant.exposed_entities import async_should_expose

        key = _timer_device_key(text)
        registry = entity_registry.async_get(self.hass)
        matches = []
        for state in self.hass.states.async_all():
            if not async_should_expose(self.hass, "conversation", state.entity_id):
                continue
            entry = registry.async_get(state.entity_id)
            if entry is not None and entry.disabled_by is not None:
                continue
            names = [state.name] if isinstance(state.name, str) else []
            if entry is not None:
                names.extend(
                    name
                    for name in (entry.name, entry.original_name, *(entry.aliases or []))
                    if isinstance(name, str)
                )
            for name in names:
                if not isinstance(name, str) or not name.strip():
                    continue
                alias = _timer_device_key(name)
                for match in re.finditer(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", key):
                    matches.append((match.start(), match.end(), state.entity_id))
        # Prefer complete names over shorter aliases contained in them.
        return {
            entity
            for start, end, entity in matches
            if not any(a <= start and b >= end and (a < start or b > end) for a, b, _ in matches)
        }

    async def _delegate_text(
        self,
        text: str,
        user_input: ConversationInput,
        *,
        primary: bool,
    ) -> ConversationResult:
        """Delegate text to a Home Assistant conversation agent."""
        if not primary:
            folded = _fold_vietnamese(text).strip().rstrip("?!., ")
            # Use the dedicated Search Agent for informational requests when configured.
            search_agent_enabled = bool(self._configured_search_agent_id())
            if (
                search_agent_enabled
                and (_SEARCH_PREFIX.search(folded) or _SEARCH_QUESTION.search(folded))
                and not _DEVICE_ACTION.search(folded)
            ):
                return await self._async_delegate_search(text, user_input)
            targets = self._fallback_named_entities(text)
            if not targets:
                if (
                    _DEVICE_WORD.search(folded)
                    or _DEVICE_ACTION.search(folded)
                    or _protected_floor_command(text)
                ):
                    _LOGGER.warning(
                        "[Router] BLOCKED_AI_CONTROL: no explicit entity name: %r", text
                    )
                    return self._error_result(
                        user_input,
                        "Không xác định được tên thiết bị. Bạn hãy nói rõ tên thiết bị cần điều khiển.",  # noqa: E501
                    )
                if search_agent_enabled:
                    return await self._async_delegate_search(text, user_input)
                # With Search Agent disabled, continue to the configured fallback agent.
            if targets and len(targets) != 1:
                _LOGGER.warning("[Router] BLOCKED_AI_CONTROL: ambiguous targets: %r", text)
                return self._error_result(
                    user_input,
                    "Có nhiều thiết bị phù hợp. Bạn hãy nói rõ tên thiết bị cần điều khiển.",
                )
            if targets:
                _LOGGER.info("[Router] AI_CONTROL explicit target=%s", next(iter(targets)))
        agent_id = (
            HOME_ASSISTANT_AGENT if primary else self._fallback_agent_id(HOME_ASSISTANT_AGENT)
        )
        _LOGGER.debug(
            "[Router] %s agent=%s", "LOCAL_CONTROL" if primary else "AI_CONTROL", agent_id
        )
        optional_arguments = {
            argument: getattr(user_input, argument, None)
            for argument in CONVERSATION_INPUT_OPTIONAL_FIELDS
            if argument in _ASYNC_CONVERSE_PARAMETERS
        }
        return await conversation.async_converse(
            self.hass,
            text,
            user_input.conversation_id,
            user_input.context,
            language=user_input.language,
            agent_id=agent_id,
            device_id=user_input.device_id,
            **optional_arguments,
        )

    @contextlib.contextmanager
    def _capture_chat_log_deltas(self, chat_log: object | None) -> Generator[list[ChatLogDelta]]:
        """Temporarily intercept and capture chat log delta listener callbacks."""
        captured_deltas: list[ChatLogDelta] = []
        if not isinstance(chat_log, _ChatLogWithDeltaListener):
            yield captured_deltas
            return

        def task_listener(log: object, delta: ChatLogDelta) -> None:
            captured_deltas.append(delta)

        current_listener = getattr(chat_log, "delta_listener", None)

        if isinstance(current_listener, TaskDeltaWrapper):
            wrapper = current_listener
            restore_listener = wrapper.original_listener
        else:
            wrapper = TaskDeltaWrapper(
                current_listener if isinstance(current_listener, ChatLogDeltaListener) else None
            )
            chat_log.delta_listener = wrapper
            restore_listener = current_listener

        token = wrapper.set_listener(task_listener)
        try:
            yield captured_deltas
        finally:
            wrapper.reset_listener(token)
            # Only restore if no other task is actively intercepting and the
            # listener was not reassigned externally while we were running.
            if (
                not wrapper.has_active_listeners()
                and getattr(chat_log, "delta_listener", None) is wrapper
            ):
                chat_log.delta_listener = restore_listener

    def _play_back_deltas(self, chat_log: object | None, deltas: list[ChatLogDelta]) -> None:
        """Play back captured deltas to the original listener."""
        if chat_log is not None and deltas:
            listener = getattr(chat_log, "delta_listener", None)
            while isinstance(listener, TaskDeltaWrapper):
                listener = listener.original_listener
            if callable(listener):
                for delta in deltas:
                    listener(chat_log, delta)

    def _get_active_chat_log(self) -> ChatLog | None:
        """Return the active chat log for the current conversation context."""
        try:
            from homeassistant.components.conversation.chat_log import current_chat_log

            return current_chat_log.get(None)
        except (ImportError, RuntimeError, AttributeError, LookupError) as err:
            _LOGGER.debug("No conversation chat log available: %s", err)
        return None

    @staticmethod
    def _restore_chat_log_content(chat_log: ChatLog | None, old_len: int | None) -> None:
        """Restore the chat log content to the pre-delegation length."""
        if chat_log is not None and old_len is not None:
            del chat_log.content[old_len:]

    @staticmethod
    def _sync_chat_log_current_user_text(
        chat_log: ChatLog | None,
        original_text: str,
        stripped_text: str,
    ) -> None:
        """Update active chat log's current turn user message to stripped text.

        Only modifies the latest user message in the active chat log if it matches
        the incoming original text for this turn, ensuring past turns in multi-turn
        sessions remain completely untouched to preserve LLM prefix and prompt caching.
        """
        if chat_log is None or not chat_log.content:
            return

        try:
            last_item = chat_log.content[-1]
            role = getattr(last_item, "role", None)
            content = getattr(last_item, "content", None)
        except Exception as err:
            _LOGGER.warning("Unable to inspect active chat log item: %s", err)
            return

        if role != "user" or content != original_text:
            return

        if is_dataclass(last_item):
            try:
                updated_item = replace(last_item, content=stripped_text)
                for field in fields(last_item):
                    if not field.init and hasattr(last_item, field.name):
                        with contextlib.suppress(AttributeError, TypeError):
                            object.__setattr__(
                                updated_item, field.name, getattr(last_item, field.name)
                            )
            except (TypeError, ValueError) as err:
                _LOGGER.warning("Dataclass replacement failed: %s", err)
                return

            try:
                chat_log.content[-1] = updated_item
            except (TypeError, AttributeError):
                try:
                    new_content = list(chat_log.content)
                    new_content[-1] = updated_item
                    chat_log.content = new_content
                except Exception as seq_err:
                    _LOGGER.warning("Failed to update chat log sequence: %s", seq_err)
            return

        # For non-dataclass mutable items, update content directly without bypassing invariants
        try:
            last_item.content = stripped_text
        except Exception as err:
            _LOGGER.warning("Unable to update non-dataclass item content: %s", err)

    def _configured_search_agent_id(self) -> str:
        """Return the configured Search Agent ID, honoring an explicit Disabled option."""
        options = getattr(self._entry, "options", {}) or {}
        data = getattr(self._entry, "data", {}) or {}
        configured = options.get(ConfigKey.SEARCH_AGENT_ID)
        if configured is None:
            configured = data.get(ConfigKey.SEARCH_AGENT_ID)
        return configured.strip() if isinstance(configured, str) else ""

    def _fallback_agent_id(self, default_agent_id: str) -> str:
        """Return a configured fallback agent without allowing self-forwarding."""
        options = getattr(self._entry, "options", {}) or {}
        data = getattr(self._entry, "data", {}) or {}
        configured = options.get(ConfigKey.FALLBACK_AGENT_ID) or data.get(
            ConfigKey.FALLBACK_AGENT_ID
        )
        if not isinstance(configured, str) or configured == self._entry.entry_id:
            return default_agent_id
        return configured

    @staticmethod
    def _result_has_error(result: ConversationResult) -> bool:
        """Return whether a conversation result contains an intent error."""
        return AssistCanonicalizerConversationEntity._result_error_code(result) is not None

    @staticmethod
    def _result_error_code(result: ConversationResult | None) -> str | None:
        """Return a normalized Home Assistant intent error code."""
        if result is None:
            return None
        response = getattr(result, "response", None)
        error_code = getattr(response, "error_code", None)
        if error_code is None:
            return None
        normalized = getattr(error_code, "value", error_code)
        return normalized if isinstance(normalized, str) else str(normalized)

    @staticmethod
    def _error_result(user_input: ConversationInput, message: str) -> ConversationResult:
        """Build a Home Assistant conversation error result."""
        response = intent.IntentResponse(language=user_input.language)
        response.async_set_error(intent.IntentResponseErrorCode.UNKNOWN, message)
        return ConversationResult(
            response=response,
            conversation_id=user_input.conversation_id,
        )


def _format_duration_vi(seconds):
    """Format duration in natural Vietnamese."""
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    parts = []
    if hours:
        parts.append(f"{hours} giờ")
    if minutes:
        parts.append(f"{minutes} phút")
    if seconds:
        parts.append(f"{seconds} giây")

    return " ".join(parts) or "0 giây"
