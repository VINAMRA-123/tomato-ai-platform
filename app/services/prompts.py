"""Prompt registry: named, versioned, per-team message templates.

Design points (the interview answers):
  * Versions are immutable (a DB trigger forbids UPDATE). To "edit" a prompt you create
    version n+1. That makes every past response reproducible from (name, version).
  * `active_version` is a pointer. Promoting or rolling back is one UPDATE, takes effect on
    the next request, and needs no deploy. Every move is logged in prompt_events.
  * The first version of a prompt becomes active automatically (a prompt with nothing
    active would be unusable); later versions stay inactive until promoted, so adding a
    draft never changes production behaviour.
  * Rendering is strict and single-pass: a template variable that is not supplied is an
    error (never a silent empty string), and a supplied VALUE that itself contains
    "{{x}}" is inserted literally, not expanded again, so user input cannot inject
    other variables.
"""

import json
import re
from dataclasses import dataclass

from sqlalchemy import text

from app.core.database import get_database_engine
from app.core.errors import GatewayError

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
VAR_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
ROLES = {"system", "developer", "user", "assistant"}
MAX_MESSAGES = 20
MAX_TEMPLATE_CHARS = 20_000


@dataclass(frozen=True)
class PromptVersion:
    name: str
    version: int
    messages: list[dict]
    variables: list[str]
    note: str | None = None
    active: bool = False


def _bad(code: str, message: str, status: int = 400) -> GatewayError:
    return GatewayError(status, code, message)


def validate_name(name: object) -> str:
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise _bad("invalid_prompt_name", "Prompt names are 1-64 chars of a-z, 0-9, '_', '.', '-', starting with a letter or digit.")
    return name


def validate_messages(messages: object) -> list[dict]:
    if not isinstance(messages, list) or not messages or len(messages) > MAX_MESSAGES:
        raise _bad("invalid_prompt", f"A prompt needs 1-{MAX_MESSAGES} messages.")
    clean, total = [], 0
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
            raise _bad("invalid_prompt", f"messages[{i}] must be {{role: one of {sorted(ROLES)}, content: string}}.")
        total += len(m["content"])
        clean.append({"role": m["role"], "content": m["content"]})
    if total > MAX_TEMPLATE_CHARS:
        raise _bad("invalid_prompt", f"A prompt template may hold at most {MAX_TEMPLATE_CHARS} characters.")
    return clean


def extract_variables(messages: list[dict]) -> list[str]:
    seen: dict[str, None] = {}
    for m in messages:
        for name in VAR_RE.findall(m["content"]):
            seen.setdefault(name)
    return list(seen)


def render(messages: list[dict], variables: dict | None) -> list[dict]:
    """Substitute {{var}} placeholders. Raises 400 if a variable is missing or not scalar."""
    variables = variables or {}
    if not isinstance(variables, dict):
        raise _bad("invalid_prompt_variables", "variables must be an object.")
    needed = extract_variables(messages)
    missing = [v for v in needed if v not in variables]
    if missing:
        raise GatewayError(
            400, "prompt_variable_missing", f"Missing prompt variables: {', '.join(missing)}.",
            extra={"missing": missing},
        )
    for k in needed:
        if not isinstance(variables[k], (str, int, float, bool)):
            raise _bad("invalid_prompt_variables", f"Variable '{k}' must be a string, number or boolean.")

    def sub(match: re.Match) -> str:
        value = variables[match.group(1)]
        return json.dumps(value) if isinstance(value, bool) else str(value)

    return [{"role": m["role"], "content": VAR_RE.sub(sub, m["content"])} for m in messages]


def _not_found(name: str, version: int | None = None) -> GatewayError:
    what = f"Prompt '{name}'" + (f" version {version}" if version is not None else "")
    return GatewayError(404, "prompt_not_found", f"{what} was not found.")


async def create_version(team_id: str, name: str, messages: list[dict], note: str | None = None) -> PromptVersion:
    name = validate_name(name)
    messages = validate_messages(messages)
    variables = extract_variables(messages)
    if note is not None and (not isinstance(note, str) or len(note) > 500):
        raise _bad("invalid_prompt", "note must be a string of at most 500 characters.")
    async with get_database_engine().begin() as conn:
        await conn.execute(
            text("insert into prompts (team_id, name) values (cast(:t as uuid), :n) on conflict (team_id, name) do nothing"),
            {"t": team_id, "n": name},
        )
        # Row lock: concurrent creators of the same prompt queue here, so versions are gap-free and unique.
        row = (
            await conn.execute(
                text("select id::text, active_version from prompts where team_id = cast(:t as uuid) and name = :n for update"),
                {"t": team_id, "n": name},
            )
        ).one()
        prompt_id, active = row
        version = (
            await conn.execute(
                text("select coalesce(max(version), 0) + 1 from prompt_versions where prompt_id = cast(:p as uuid)"),
                {"p": prompt_id},
            )
        ).scalar_one()
        await conn.execute(
            text(
                "insert into prompt_versions (prompt_id, version, messages, variables, note) "
                "values (cast(:p as uuid), :v, cast(:m as jsonb), :vars, :note)"
            ),
            {"p": prompt_id, "v": version, "m": json.dumps(messages), "vars": variables, "note": note},
        )
        await conn.execute(
            text("insert into prompt_events (prompt_id, action, version) values (cast(:p as uuid), 'create', :v)"),
            {"p": prompt_id, "v": version},
        )
        if active is None:
            await conn.execute(text("update prompts set active_version = :v where id = cast(:p as uuid)"), {"p": prompt_id, "v": version})
            await conn.execute(
                text("insert into prompt_events (prompt_id, action, version) values (cast(:p as uuid), 'promote', :v)"),
                {"p": prompt_id, "v": version},
            )
            active = version
    return PromptVersion(name, version, messages, variables, note, active == version)


async def promote(team_id: str, name: str, version: int) -> tuple[int | None, int]:
    """Point the prompt at `version`. Returns (previous_active, new_active). Rollback = promote an older version."""
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise _bad("invalid_prompt_version", "version must be a positive integer.")
    async with get_database_engine().begin() as conn:
        row = (
            await conn.execute(
                text("select id::text, active_version from prompts where team_id = cast(:t as uuid) and name = :n for update"),
                {"t": team_id, "n": name},
            )
        ).first()
        if row is None:
            raise _not_found(name)
        prompt_id, previous = row
        exists = (
            await conn.execute(
                text("select 1 from prompt_versions where prompt_id = cast(:p as uuid) and version = :v"),
                {"p": prompt_id, "v": version},
            )
        ).first()
        if exists is None:
            raise _not_found(name, version)
        if previous != version:
            await conn.execute(text("update prompts set active_version = :v where id = cast(:p as uuid)"), {"p": prompt_id, "v": version})
            await conn.execute(
                text("insert into prompt_events (prompt_id, action, version, previous_version) values (cast(:p as uuid), 'promote', :v, :prev)"),
                {"p": prompt_id, "v": version, "prev": previous},
            )
    return previous, version


async def get_version(team_id: str, name: str, version: int | None = None) -> PromptVersion:
    """Fetch an explicit version, or the active one when `version` is None."""
    async with get_database_engine().connect() as conn:
        row = (
            await conn.execute(
                text(
                    "select p.active_version, v.version, v.messages, v.variables, v.note "
                    "from prompts p join prompt_versions v on v.prompt_id = p.id "
                    "where p.team_id = cast(:t as uuid) and p.name = :n and v.version = coalesce(:v, p.active_version)"
                ),
                {"t": team_id, "n": name, "v": version},
            )
        ).first()
    if row is None:
        raise _not_found(name, version)
    active, ver, messages, variables, note = row
    return PromptVersion(name, ver, messages, list(variables), note, active == ver)


async def list_prompts(team_id: str) -> list[dict]:
    async with get_database_engine().connect() as conn:
        rows = await conn.execute(
            text(
                "select p.name, p.active_version, max(v.version) as latest, p.created_at "
                "from prompts p join prompt_versions v on v.prompt_id = p.id "
                "where p.team_id = cast(:t as uuid) group by p.id order by p.name"
            ),
            {"t": team_id},
        )
        return [
            {"name": r.name, "active_version": r.active_version, "latest_version": r.latest, "created_at": r.created_at.isoformat()}
            for r in rows
        ]


async def describe(team_id: str, name: str) -> dict:
    async with get_database_engine().connect() as conn:
        prompt = (
            await conn.execute(
                text("select id::text, active_version from prompts where team_id = cast(:t as uuid) and name = :n"),
                {"t": team_id, "n": name},
            )
        ).first()
        if prompt is None:
            raise _not_found(name)
        versions = await conn.execute(
            text("select version, variables, note, created_at from prompt_versions where prompt_id = cast(:p as uuid) order by version"),
            {"p": prompt[0]},
        )
        events = await conn.execute(
            text("select action, version, previous_version, created_at from prompt_events where prompt_id = cast(:p as uuid) order by id"),
            {"p": prompt[0]},
        )
        return {
            "name": name,
            "active_version": prompt[1],
            "versions": [
                {"version": r.version, "variables": list(r.variables), "note": r.note, "created_at": r.created_at.isoformat()}
                for r in versions
            ],
            "history": [
                {"action": r.action, "version": r.version, "previous_version": r.previous_version, "at": r.created_at.isoformat()}
                for r in events
            ],
        }
