"""HTTP User-Agent helper tests."""

import os

from pipeline.utils import http_user_agent


def test_http_user_agent_prefers_sec_env(monkeypatch):
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "TestApp/1.0 (a@b.com)")
    monkeypatch.delenv("CONTACT_EMAIL", raising=False)
    assert http_user_agent() == "TestApp/1.0 (a@b.com)"


def test_http_user_agent_falls_back_to_contact_email(monkeypatch):
    monkeypatch.delenv("SEC_EDGAR_USER_AGENT", raising=False)
    monkeypatch.setenv("CONTACT_EMAIL", "dev@example.com")
    assert "dev@example.com" in http_user_agent()
