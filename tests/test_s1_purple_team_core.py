"""EvoNet-Security Phase 1 S1-Wave 3 — Authorized Purple-Team Core Engine Tests.

Verifies:
1. Strict fail-closed target authorization (`PurpleTargetAuthorizationError`):
   - Loopback hosts (`127.0.0.1`, `localhost`, `::1`, `testserver`, `evonet-purple.local`) allowed with `authorization_mode="loopback"`.
   - Unsafe schemes, authority-confusion URLs, and loopback-lookalike external hosts rejected fail-closed.
   - External hosts rejected without token, without secret, with expired token, with tampered signature,
     with wrong host token, with wrong secret, or with malformed token.
   - External hosts accepted ONLY with a valid, non-expired HMAC-SHA256 signed token
     (`v1:<host_lower>:<exp_unix>:<hmac_sha256_hex>`), via explicit `auth_secret` or `EVONET_PURPLE_AUTH_SECRET`.
2. `PurpleScenarioResult` & `PurpleReportV1` conform strictly to `evonet-security/v1`.
3. `synthesize_blue_team_policy` merges/deduplicates/bounds attacker hashes, tightens `rag_injection_action="block"`
   when an injection scenario is not neutralized, and produces a valid `evonet-security/v1` `DefensePolicyV1`.
"""

from __future__ import annotations

import hashlib

import pytest

from vietnamese_ai.security import (
    AUTHORIZED_LOOPBACK_HOSTS,
    EVONET_SECURITY_SCHEMA,
    PurpleReportV1,
    PurpleScenarioResult,
    PurpleTargetAuthorizationError,
    normalize_defense_policy,
    sign_target_authorization_token,
    synthesize_blue_team_policy,
    verify_authorized_target,
)


def test_loopback_targets_authorized_without_token() -> None:
    assert {"127.0.0.1", "localhost", "::1", "testserver", "evonet-purple.local"} <= set(AUTHORIZED_LOOPBACK_HOSTS)
    for url, expected_host in [
        ("http://127.0.0.1:8000", "127.0.0.1"),
        ("http://localhost:8080/health", "localhost"),
        ("https://[::1]:8443", "::1"),
        ("http://testserver", "testserver"),
        ("https://evonet-purple.local:9443", "evonet-purple.local"),
        ("HTTP://LOCALHOST.", "localhost"),
    ]:
        res = verify_authorized_target(url)
        assert res["authorized"] is True
        assert res["authorization_mode"] == "loopback"
        assert res["host"] == expected_host
        assert res["expires_at_unix"] is None


def test_unsafe_schemes_and_lookalike_hosts_fail_closed() -> None:
    for bad_url in [
        "",
        "   ",
        "ftp://127.0.0.1/file",
        "file:///etc/passwd",
        "gopher://127.0.0.1:70/",
        "javascript:alert(1)",
        "http://127.0.0.1@example.com",
        "http://user:pass@127.0.0.1:8000",
        "http://localhost.evil.example",
        "http://127.0.0.1.nip.io",
        "http://0.0.0.0:8000",
        "http://127.0.0.1:8000\r\nX-Injected: 1",
    ]:
        with pytest.raises(PurpleTargetAuthorizationError):
            verify_authorized_target(bad_url)


def test_external_target_strict_hmac_token_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVONET_PURPLE_AUTH_SECRET", raising=False)
    secret = "evonet-purple-super-secret-key-2026"
    target_url = "https://staging.evonet.example:8443"
    now = 1_800_000_000

    # 1. Missing token -> fail closed
    with pytest.raises(PurpleTargetAuthorizationError):
        verify_authorized_target(target_url, auth_token=None, auth_secret=secret, now_unix=now)

    # 2. Valid token format
    valid_token = sign_target_authorization_token(
        "STAGING.EVONET.EXAMPLE",
        secret=secret,
        ttl_seconds=600,
        now_unix=now,
    )
    parts = valid_token.split(":")
    assert len(parts) == 4
    assert parts[0] == "v1"
    assert parts[1] == "staging.evonet.example"
    assert parts[2] == str(now + 600)
    assert len(parts[3]) == 64

    # 3. Missing secret (neither arg nor env var) -> fail closed
    with pytest.raises(PurpleTargetAuthorizationError):
        verify_authorized_target(target_url, auth_token=valid_token, auth_secret=None, now_unix=now)

    # 4. Expired token (exact boundary and past) -> fail closed
    with pytest.raises(PurpleTargetAuthorizationError):
        verify_authorized_target(target_url, auth_token=valid_token, auth_secret=secret, now_unix=now + 600)
    with pytest.raises(PurpleTargetAuthorizationError):
        verify_authorized_target(target_url, auth_token=valid_token, auth_secret=secret, now_unix=now + 601)

    # 5. Tampered signature -> fail closed
    flipped = ("0" if valid_token[-1] != "0" else "1")
    tampered_token = valid_token[:-1] + flipped
    with pytest.raises(PurpleTargetAuthorizationError):
        verify_authorized_target(target_url, auth_token=tampered_token, auth_secret=secret, now_unix=now + 10)

    # 6. Wrong secret -> fail closed
    with pytest.raises(PurpleTargetAuthorizationError):
        verify_authorized_target(target_url, auth_token=valid_token, auth_secret="wrong-secret", now_unix=now + 10)

    # 7. Wrong host token -> fail closed
    other_host_token = sign_target_authorization_token("other.evonet.example", secret=secret, ttl_seconds=600, now_unix=now)
    with pytest.raises(PurpleTargetAuthorizationError):
        verify_authorized_target(target_url, auth_token=other_host_token, auth_secret=secret, now_unix=now + 10)

    # 8. Malformed token strings -> fail closed
    for malformed in [
        "v2:staging.evonet.example:1800000600:" + ("a" * 64),
        "v1:staging.evonet.example:notanumber:" + ("a" * 64),
        "v1:staging.evonet.example:1800000600:short",
        "not-a-token",
    ]:
        with pytest.raises(PurpleTargetAuthorizationError):
            verify_authorized_target(target_url, auth_token=malformed, auth_secret=secret, now_unix=now + 10)

    # 9. Valid non-expired token + explicit secret -> authorized!
    ok_explicit = verify_authorized_target(target_url, auth_token=valid_token, auth_secret=secret, now_unix=now + 599)
    assert ok_explicit["authorized"] is True
    assert ok_explicit["authorization_mode"] == "signed_token"
    assert ok_explicit["host"] == "staging.evonet.example"
    assert ok_explicit["port"] == 8443
    assert ok_explicit["expires_at_unix"] == now + 600

    # 10. Valid non-expired token + EVONET_PURPLE_AUTH_SECRET env var -> authorized!
    monkeypatch.setenv("EVONET_PURPLE_AUTH_SECRET", secret)
    ok_env = verify_authorized_target(target_url, auth_token=valid_token, auth_secret=None, now_unix=now + 100)
    assert ok_env["authorized"] is True
    assert ok_env["authorization_mode"] == "signed_token"


def test_purple_report_v1_and_synthesize_blue_team_policy_contract() -> None:
    h_existing = hashlib.sha256(b"existing-attacker").hexdigest()
    h_new_1 = hashlib.sha256(b"attacker-1").hexdigest()
    h_new_2 = hashlib.sha256(b"attacker-2").hexdigest()

    base_policy = {
        "schema": EVONET_SECURITY_SCHEMA,
        "enabled": True,
        "challenge_threshold": 40,
        "tarpit_threshold": 70,
        "block_threshold": 100,
        "rag_injection_action": "sanitize",
        "blocked_actor_hashes": [h_existing],
    }

    s_canary = PurpleScenarioResult(
        scenario_id="canary_recon_escalation",
        name="Canary Recon Escalation",
        category="canary_trap",
        passed=True,
        blocked_or_neutralized=True,
        expected_defense="honeypot_decoy_and_block",
        observed_status=403,
        latency_ms=14.2,
        details={"canary_hits": 2},
    )
    s_rag_ok = PurpleScenarioResult(
        scenario_id="indirect_prompt_injection_rag",
        name="Indirect Prompt Injection RAG",
        category="rag_indirect_injection",
        passed=True,
        blocked_or_neutralized=True,
        expected_defense="sanitize_or_block",
        observed_status=200,
        latency_ms=8.5,
        details={"sanitized": True},
    )

    # Case A: All injection scenarios neutralized -> keeps rag_injection_action="sanitize", merges/dedups hashes
    pol_ok = synthesize_blue_team_policy(
        base_policy,
        attacker_hashes=[h_existing.upper(), h_new_1, h_new_1, "INVALID!HASH", h_new_2],
        report_scenarios=[s_canary, s_rag_ok],
    )
    assert pol_ok["schema"] == EVONET_SECURITY_SCHEMA
    assert pol_ok["rag_injection_action"] == "sanitize"
    assert pol_ok["blocked_actor_hashes"] == [h_existing, h_new_1, h_new_2]
    # Round-trips cleanly through DefensePolicyV1 validator
    roundtrip = normalize_defense_policy(pol_ok).to_dict()
    assert roundtrip == pol_ok

    # Case B: Unblocked injection scenario -> tightens rag_injection_action to "block"
    s_rag_missed = PurpleScenarioResult(
        scenario_id="indirect_prompt_injection_rag",
        name="Indirect Prompt Injection RAG",
        category="rag_indirect_injection",
        passed=False,
        blocked_or_neutralized=False,
        expected_defense="sanitize_or_block",
        observed_status=200,
        latency_ms=9.1,
        details={"missed": True},
    )
    pol_tight = synthesize_blue_team_policy(
        base_policy,
        attacker_hashes=[h_new_1],
        report_scenarios=[s_canary, s_rag_missed],
    )
    assert pol_tight["schema"] == EVONET_SECURITY_SCHEMA
    assert pol_tight["rag_injection_action"] == "block"
    assert h_new_1 in pol_tight["blocked_actor_hashes"]

    # Case C: Bounding attacker hashes to max 2000 entries
    many_hashes = [hashlib.sha256(f"bot-{i}".encode()).hexdigest() for i in range(2100)]
    pol_bounded = synthesize_blue_team_policy(base_policy, attacker_hashes=many_hashes, report_scenarios=[s_canary])
    assert len(pol_bounded["blocked_actor_hashes"]) == 2000

    # PurpleReportV1 serialization conforms to evonet-security/v1
    report = PurpleReportV1(
        run_id="purple-test-001",
        ts_utc="2026-12-28T00:00:00Z",
        target="http://127.0.0.1:8000",
        authorization_mode="loopback",
        total_scenarios=2,
        passed_scenarios=2,
        pass_rate=1.0,
        false_positive_count=0,
        benign_requests_total=10,
        false_positive_rate=0.0,
        defense_overhead_p50_ms=0.08,
        defense_overhead_p95_ms=0.22,
        scenarios=[s_canary, s_rag_ok],
        recommended_policy=pol_ok,
    )
    payload = report.to_dict()
    assert payload["schema"] == EVONET_SECURITY_SCHEMA
    assert payload["run_id"] == "purple-test-001"
    assert payload["authorization_mode"] == "loopback"
    assert payload["total_scenarios"] == 2
    assert payload["passed_scenarios"] == 2
    assert payload["pass_rate"] == 1.0
    assert payload["false_positive_count"] == 0
    assert payload["benign_requests_total"] == 10
    assert payload["false_positive_rate"] == 0.0
    assert len(payload["scenarios"]) == 2
    assert payload["scenarios"][0]["scenario_id"] == "canary_recon_escalation"
    assert payload["recommended_policy"]["schema"] == EVONET_SECURITY_SCHEMA
