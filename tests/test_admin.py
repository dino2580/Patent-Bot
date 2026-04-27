from __future__ import annotations


def test_reload_settings_reloads_env_values(client, monkeypatch) -> None:
    monkeypatch.setenv("PATENT_BOT_OPENAI_ENABLED", "true")
    monkeypatch.setenv("PATENT_BOT_OPENAI_CHAT_MODEL", "gpt-5.1")
    monkeypatch.setenv("PATENT_BOT_OPENAI_VISION_MODEL", "gpt-5.1-mini")

    response = client.post("/admin/reload-settings")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "reloaded"
    assert body["openai_enabled"] is True
    assert body["openai_chat_model"] == "gpt-5.1"
    assert body["openai_vision_model"] == "gpt-5.1-mini"
