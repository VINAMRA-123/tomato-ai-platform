from app.core.config import Settings


def test_settings_load_from_environment():
    settings = Settings(
        database_url="postgresql+asyncpg://test:test@localhost/test",
        groq_api_key="test-groq-key",
        gemini_api_key="test-gemini-key",
    )

    assert settings.app_name == "Tomato AI Platform"
    assert settings.app_env == "development"
    assert settings.redis_url == "redis://localhost:6379/0"
    assert settings.default_max_tokens == 1024
    assert settings.groq_api_key.get_secret_value() == "test-groq-key"
