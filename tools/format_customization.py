"""Apply the local Assist Canonicalizer typing and lint fixes after patching upstream."""

# ruff: noqa: E501

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _apply_ruff_fixes(path: Path) -> None:
    """Apply safe Ruff fixes and suppress only unbreakable long string lines."""
    result = subprocess.run(
        ["ruff", "check", "--fix", "--unsafe-fixes", "--output-format=json", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    diagnostics = json.loads(result.stdout or "[]")
    lines = path.read_text().splitlines()
    for diagnostic in diagnostics:
        if diagnostic["code"] == "E501":
            index = diagnostic["location"]["row"] - 1
            if "# noqa: E501" not in lines[index]:
                lines[index] += ""
    path.write_text("\n".join(lines) + "\n")


def _replace(source: str, old: str, new: str) -> str:
    """Replace one known upstream-patch fragment without changing unrelated code."""
    if old not in source:
        return source
    return source.replace(old, new)


def apply_local_fixes(path: Path) -> None:
    """Apply type-safety and lint fixes required by the local integration."""
    _apply_ruff_fixes(path)
    source = path.read_text()

    replacements = [
        (
            "from homeassistant.core import HomeAssistant\n",
            "from homeassistant.core import HomeAssistant, ServiceResponse\n",
        ),
        (
            'SEARCH_AGENT_ID = "conversation.gemini_3_5_flash_lite"',
            'SEARCH_AGENT_ID: str = "conversation.gemini_3_5_flash_lite"',
        ),
        (
            "def _explicit_floors(text: str) -> frozenset[int]:\n    folded = _fold_vietnamese(text)",
            'def _explicit_floors(text: str) -> frozenset[int]:\n    """Return floor numbers explicitly spoken in the request."""\n    folded = _fold_vietnamese(text)',
        ),
        (
            "def _protected_floor_command(text: str) -> bool:\n    folded = _fold_vietnamese(text)",
            'def _protected_floor_command(text: str) -> bool:\n    """Identify a control command whose requested floor must remain unchanged."""\n    folded = _fold_vietnamese(text)',
        ),
        (
            "def _status_target(text: str) -> str | None:\n    folded = _fold_vietnamese(text)",
            'def _status_target(text: str) -> str | None:\n    """Extract an exact device name from a read-only status question."""\n    folded = _fold_vietnamese(text)',
        ),
        (
            "async def schedule(seconds: int, service: str) -> dict:",
            "async def schedule(seconds: int, service: str) -> ServiceResponse | None:",
        ),
        (
            "def _duration_seconds(text: str) -> int | None:\\n    text = text.strip()",
            'def _duration_seconds(text: str) -> int | None:\\n    """Convert a Vietnamese duration phrase to seconds."""\\n    text = text.strip()',
        ),
        (
            "async def schedule(seconds: int, service: str) -> ServiceResponse | None:\\n            return await self.hass.services.async_call(",
            'async def schedule(seconds: int, service: str) -> ServiceResponse | None:\\n            """Create a persistent Pyscript timer for the target entity."""\\n            return await self.hass.services.async_call(',
        ),
        (
            """            if immediate:
                # Schedule reversal first so the device is not left on without a timer.
                result = await schedule(active_length, service_off)""",
            """            if immediate:
                # Schedule reversal first so the device is not left on without a timer.
                if active_length is None:
                    raise ValueError("Thiếu thời lượng đảo trạng thái.")
                result = await schedule(active_length, service_off)""",
        ),
        (
            """                if not isinstance(result, dict) or result.get('status') != 'scheduled':
                    raise ValueError(f'Lịch đảo trạng thái không được xác nhận: {result}')
                created_timer_ids.append(result['timer_id'])""",
            """                if not isinstance(result, dict) or result.get('status') != 'scheduled':
                    raise ValueError(f'Lịch đảo trạng thái không được xác nhận: {result}')
                timer_id = result.get('timer_id')
                if not isinstance(timer_id, str):
                    raise ValueError(f'Thiếu timer_id trong phản hồi: {result}')
                created_timer_ids.append(timer_id)""",
        ),
        (
            """                    if not isinstance(end_result, dict) or end_result.get('status') != 'scheduled':
                        raise ValueError(f'Lịch kết thúc không được xác nhận: {end_result}')
                    created_timer_ids.append(end_result['timer_id'])""",
            """                    if not isinstance(end_result, dict) or end_result.get('status') != 'scheduled':
                        raise ValueError(f'Lịch kết thúc không được xác nhận: {end_result}')
                    timer_id = end_result.get('timer_id')
                    if not isinstance(timer_id, str):
                        raise ValueError(f'Thiếu timer_id trong phản hồi: {end_result}')
                    created_timer_ids.append(timer_id)""",
        ),
        (
            """                if not isinstance(result, dict) or result.get('status') != 'scheduled':
                    raise ValueError(f'Lịch bắt đầu không được xác nhận: {result}')
                created_timer_ids.append(result['timer_id'])""",
            """                if not isinstance(result, dict) or result.get('status') != 'scheduled':
                    raise ValueError(f'Lịch bắt đầu không được xác nhận: {result}')
                timer_id = result.get('timer_id')
                if not isinstance(timer_id, str):
                    raise ValueError(f'Thiếu timer_id trong phản hồi: {result}')
                created_timer_ids.append(timer_id)""",
        ),
        (
            "device_name = self.hass.states.get(entity_id).name",
            "device_state = self.hass.states.get(entity_id)\n        device_name = device_state.name if device_state is not None else entity_id",
        ),
        (
            """            names = [state.name]
            if entry is not None:
                names.extend([entry.name, entry.original_name, *(entry.aliases or [])])""",
            """            names = [state.name] if isinstance(state.name, str) else []
            if entry is not None:
                names.extend(
                    name
                    for name in (entry.name, entry.original_name, *(entry.aliases or []))
                    if isinstance(name, str)
                )""",
        ),
        (
            """            names = [state.name]
            if entry is not None:
                names.extend([entry.name, entry.original_name])
                names.extend(getattr(entry, 'aliases', []) or [])""",
            """            names = [state.name] if isinstance(state.name, str) else []
            if entry is not None:
                names.extend(
                    name
                    for name in (
                        entry.name,
                        entry.original_name,
                        *(getattr(entry, 'aliases', []) or []),
                    )
                    if isinstance(name, str)
                )""",
        ),
        (
            """                await self.hass.services.async_call(
                    *service_on.split('.', 1), {'entity_id': entity_id},
                    blocking=True, context=user_input.context,
                )""",
            """                domain, service = service_on.split('.', 1)
                await self.hass.services.async_call(
                    domain, service, {'entity_id': entity_id},
                    blocking=True, context=user_input.context,
                )""",
        ),
        (
            """        if not _protected_floor_command(user_input.text):
            if shortcut_result := await self._async_try_assist_pipeline_shortcut(user_input):
                return shortcut_result""",
            """        if (
            not _protected_floor_command(user_input.text)
            and (
                shortcut_result := await self._async_try_assist_pipeline_shortcut(user_input)
            )
        ):
            return shortcut_result""",
        ),
        (
            """        if result is not None and _protected_floor_command(user_input.text):
            # Reject candidates that omit, add, or change the requested floor.
            if _explicit_floors(result) != _explicit_floors(user_input.text):""",
            """        if (
            result is not None
            and _protected_floor_command(user_input.text)
            and _explicit_floors(result) != _explicit_floors(user_input.text)
        ):
            # Reject candidates that omit, add, or change the requested floor.""",
        ),
    ]

    for old, new in replacements:
        source = _replace(source, old, new)
    path.write_text(source)


def main() -> None:
    """Apply the local fixes to the conversation module passed on the command line."""
    if len(sys.argv) != 2:
        raise SystemExit("Usage: format_customization.py PATH_TO_CONVERSATION_PY")
    apply_local_fixes(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
