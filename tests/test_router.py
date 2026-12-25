from app.core.config import Settings
from app.providers.catalog import build_catalog, resolve_model
from app.services.router import plan_candidates

SETTINGS = Settings(
    database_url="postgresql://x@h/d",
    groq_api_key="k",
    gemini_api_key="k",
    groq_model="openai/gpt-oss-120b",
    gemini_model="gemini-3.5-flash-lite",
    enable_mock_provider=True,
)
CATALOG = build_catalog(SETTINGS)
BOTH = {"groq", "gemini", "mock"}


def order(requested, policy, tools=False, available=BOTH):
    return [
        m.provider
        for m in plan_candidates(CATALOG, available, requested, policy, tools)
    ]


def test_cheapest_prefers_groq_and_best_quality_prefers_gemini():
    assert order("auto", "cheapest") == ["groq", "gemini"]
    assert order("auto", "best_quality") == ["gemini", "groq"]
    assert order("auto", "fastest") == ["groq", "gemini"]


def test_unknown_model_names_route_by_policy():
    assert order("gpt-4o", "best_quality") == ["gemini", "groq"]
    assert order("totally-made-up", "cheapest") == ["groq", "gemini"]
    assert order(None, "cheapest") == ["groq", "gemini"]


def test_pinned_model_goes_first_with_policy_fallback():
    assert order("gemini/gemini-3.5-flash-lite", "cheapest") == [
        "gemini", "groq"
    ]
    assert order("openai/gpt-oss-120b", "best_quality") == [
        "groq", "gemini"
    ]


def test_hidden_mock_only_when_pinned_and_without_fallback():
    assert "mock" not in order("auto", "cheapest")
    assert order("mock/echo", "cheapest") == ["mock"]


def test_unavailable_provider_is_skipped():
    assert order("auto", "cheapest", available={"gemini"}) == ["gemini"]
    assert order("auto", "cheapest", available=set()) == []


def test_unknown_policy_falls_back_to_cheapest():
    assert order("auto", "nonsense") == ["groq", "gemini"]


def test_resolve_model_accepts_full_and_bare_names():
    assert resolve_model(
        CATALOG, "groq/openai/gpt-oss-120b"
    ).provider == "groq"
    assert resolve_model(
        CATALOG, "openai/gpt-oss-120b"
    ).provider == "groq"
    assert resolve_model(
        CATALOG, "gemini/gemini-3.5-flash-lite"
    ).provider == "gemini"
    assert resolve_model(
        CATALOG, "gemini-3.5-flash-lite"
    ).provider == "gemini"
    assert resolve_model(CATALOG, "auto") is None
