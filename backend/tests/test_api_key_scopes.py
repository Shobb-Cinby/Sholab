"""Tests for fine-grained API key scopes (runtime, model, workflow) and live PATCH updates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from app.auth.deps import AuthPrincipal, parse_scope_ids_json
from app.db.database import Database, utc_now_iso
from tests import conftest as ct


def _make_llm_workflow_payload(name: str) -> dict[str, Any]:
    return {
        "name": name,
        "description": "Test workflow for API key scoping",
        "category": "general",
        "spec": {
            "inputs": [
                {
                    "key": "prompt",
                    "label": "Prompt",
                    "type": "text",
                    "required": True,
                    "default": "hello",
                }
            ],
            "nodes": [
                {
                    "id": "in_txt",
                    "type": "input_text",
                    "label": "Input",
                    "params": {"input_key": "prompt"},
                },
                {
                    "id": "llm_step",
                    "type": "generate_text",
                    "label": "LLM",
                    "model_id": "qwen3-8b-instruct",
                    "params": {"prompt": "{{inputs.prompt}}", "max_tokens": 32},
                },
                {
                    "id": "out",
                    "type": "output",
                    "label": "Output",
                    "params": {},
                },
            ],
            "edges": [
                {"id": "e1", "source": "in_txt", "target": "llm_step"},
                {"id": "e2", "source": "llm_step", "target": "out"},
            ],
        },
    }


@pytest.mark.asyncio
async def test_scope_migration_and_fail_closed_parser(isolated_data_dir: Path) -> None:
    """Legacy api_keys rows migrate cleanly to global scope; malformed JSON fails closed."""
    db_path = isolated_data_dir / "legacy_scope.db"
    db = Database(db_path)
    await db.initialize()
    async with db.write_transaction() as conn:
        await conn.execute(
            "INSERT INTO api_keys (id, name, key_prefix, key_hash, rpm_limit, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("k_legacy", "legacy", "sk-colab-leg", "hash_leg", 60, utc_now_iso()),
        )
    await db.close()

    # Re-initialize idempotently and verify NULL columns remain global
    db2 = Database(db_path)
    await db2.initialize()
    async with db2.connection() as conn:
        cur = await conn.execute(
            "SELECT allowed_runtime_ids_json, allowed_models_json, allowed_workflows_json "
            "FROM api_keys WHERE id = ?",
            ("k_legacy",),
        )
        row = await cur.fetchone()
        await cur.close()
    await db2.close()
    assert row is not None
    assert row["allowed_runtime_ids_json"] is None
    assert row["allowed_models_json"] is None
    assert row["allowed_workflows_json"] is None

    # Fail-closed parsing checks
    assert parse_scope_ids_json(None) is None
    assert parse_scope_ids_json("null") is None
    assert parse_scope_ids_json("[]") == []
    assert parse_scope_ids_json('["a", "b", "a"]') == ["a", "b"]
    assert parse_scope_ids_json("{corrupt-json") == []
    assert parse_scope_ids_json('{"not": "a_list"}') == []


@pytest.mark.asyncio
async def test_api_key_crud_and_live_patch_validation(
    app: FastAPI, admin_client: httpx.AsyncClient
) -> None:
    """POST/PATCH supports partial updates, explicit null reset, and rejects revoked keys."""
    # Reject invalid scope IDs (whitespace / empty)
    bad = await admin_client.post(
        "/api/admin/keys",
        json={"name": "bad-scope", "allowed_models": ["   "]},
    )
    assert bad.status_code == 422

    # Create scoped key with duplicates -> normalized & deduplicated
    created_resp = await admin_client.post(
        "/api/admin/keys",
        json={
            "name": "colleague-key",
            "rpm_limit": 30,
            "expires_in_hours": 24,
            "allowed_runtime_ids": None,
            "allowed_models": [],
            "allowed_workflows": ["wf_1", "wf_2", "wf_1"],
        },
    )
    assert created_resp.status_code == 201, created_resp.text
    body = created_resp.json()
    key_dto = body["key"]
    key_id = key_dto["id"]
    plaintext = body["plaintext_key"]
    assert key_dto["is_scoped"] is True
    assert key_dto["allowed_runtime_ids"] is None
    assert key_dto["allowed_models"] == []
    assert key_dto["allowed_workflows"] == ["wf_1", "wf_2"]
    assert key_dto["expires_at"] is not None

    # Partial PATCH updates only specified fields (omitted fields stay intact)
    patch1 = await admin_client.patch(
        f"/api/admin/keys/{key_id}",
        json={"name": "colleague-key-v2", "allowed_models": ["qwen3-8b-instruct"]},
    )
    assert patch1.status_code == 200, patch1.text
    p1 = patch1.json()
    assert p1["name"] == "colleague-key-v2"
    assert p1["rpm_limit"] == 30
    assert p1["expires_at"] == key_dto["expires_at"]
    assert p1["allowed_models"] == ["qwen3-8b-instruct"]
    assert p1["allowed_workflows"] == ["wf_1", "wf_2"]
    assert p1["allowed_runtime_ids"] is None
    assert p1["is_scoped"] is True

    # Explicit null resets scopes back to global and clears TTL to never-expire
    patch2 = await admin_client.patch(
        f"/api/admin/keys/{key_id}",
        json={
            "expires_in_hours": None,
            "allowed_runtime_ids": None,
            "allowed_models": None,
            "allowed_workflows": None,
        },
    )
    assert patch2.status_code == 200, patch2.text
    p2 = patch2.json()
    assert p2["expires_at"] is None
    assert p2["allowed_runtime_ids"] is None
    assert p2["allowed_models"] is None
    assert p2["allowed_workflows"] is None
    assert p2["is_scoped"] is False

    # Inference key cannot call PATCH admin route
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as raw:
        forbid = await raw.patch(
            f"/api/admin/keys/{key_id}",
            headers={"Authorization": f"Bearer {plaintext}"},
            json={"rpm_limit": 999},
        )
        assert forbid.status_code == 403
        assert forbid.json()["error"]["code"] == "api_key_forbidden_on_admin"

    # Revoked key cannot be patched
    rev = await admin_client.delete(f"/api/admin/keys/{key_id}")
    assert rev.status_code == 200
    patch_rev = await admin_client.patch(f"/api/admin/keys/{key_id}", json={"rpm_limit": 100})
    assert patch_rev.status_code == 409
    assert patch_rev.json()["error"]["code"] == "key_revoked"


@pytest.mark.asyncio
async def test_model_and_runtime_scope_isolation_on_gateway(
    app: FastAPI, admin_client: httpx.AsyncClient
) -> None:
    """Scoped API keys strictly isolate /v1/models, /v1/audio/voices, /v1/*, and /instances/*."""
    db: Database = app.state.db
    await ct.seed_ready_runtime(
        db,
        runtime_id="rt_alpha_01",
        models=["qwen3-8b-instruct", "qwen3-tts", "flux2-klein-4b"],
        comfy_port=39210,
        tts_port=39211,
    )
    await ct.seed_ready_runtime(
        db,
        runtime_id="rt_beta_02",
        models=["qwen3-8b-instruct", "wan-2.2-5b"],
        comfy_port=39212,
        tts_port=None,
    )

    # 1) Model-only key: only qwen3-8b-instruct, no workflows
    k_model = (
        await admin_client.post(
            "/api/admin/keys",
            json={
                "name": "only-qwen-chat",
                "allowed_models": ["qwen3-8b-instruct"],
                "allowed_workflows": [],
            },
        )
    ).json()
    h_model = {"Authorization": f"Bearer {k_model['plaintext_key']}"}

    # 2) Runtime-locked key: only rt_alpha (unrestricted models on rt_alpha)
    k_rt = (
        await admin_client.post(
            "/api/admin/keys",
            json={
                "name": "only-rt-alpha",
                "allowed_runtime_ids": ["rt_alpha_01"],
            },
        )
    ).json()
    h_rt = {"Authorization": f"Bearer {k_rt['plaintext_key']}"}

    # 3) Deny-all runtimes key
    k_none = (
        await admin_client.post(
            "/api/admin/keys",
            json={"name": "deny-all-rt", "allowed_runtime_ids": []},
        )
    ).json()
    h_none = {"Authorization": f"Bearer {k_none['plaintext_key']}"}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as raw:
        # Model-scoped /v1/models only exposes qwen3-8b-instruct
        m_res = await raw.get("/v1/models", headers=h_model)
        assert m_res.status_code == 200
        assert [m["id"] for m in m_res.json()["data"]] == ["qwen3-8b-instruct"]

        # Allowed model chat succeeds
        chat_ok = await raw.post(
            "/v1/chat/completions",
            headers=h_model,
            json={"model": "qwen3-8b-instruct", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert chat_ok.status_code == 200, chat_ok.text

        # Disallowed image / audio models fail with 403 api_key_scope_denied
        img_deny = await raw.post(
            "/v1/images/generations",
            headers=h_model,
            json={"model": "flux2-klein-4b", "prompt": "cat"},
        )
        assert img_deny.status_code == 403
        assert img_deny.json()["error"]["code"] == "api_key_scope_denied"

        tts_deny = await raw.post(
            "/v1/audio/speech",
            headers=h_model,
            json={"model": "qwen3-tts", "input": "hello"},
        )
        assert tts_deny.status_code == 403
        assert tts_deny.json()["error"]["code"] == "api_key_scope_denied"

        # Voices filtered to empty when TTS model not allowed
        voices_res = await raw.get("/v1/audio/voices", headers=h_model)
        assert voices_res.status_code == 200
        assert voices_res.json()["voices"] == []

        # Workflow upload denied when allowed_workflows == []
        up_deny = await raw.post(
            "/v1/workflows/assets/upload",
            headers=h_model,
            files={"file": ("a.png", ct.make_png(), "image/png")},
        )
        assert up_deny.status_code == 403
        assert up_deny.json()["error"]["code"] == "api_key_scope_denied"

        # Runtime-locked key sees only rt_alpha models & runtime_ids
        rt_models = await raw.get("/v1/models", headers=h_rt)
        assert rt_models.status_code == 200
        rt_data = {m["id"]: m["runtime_ids"] for m in rt_models.json()["data"]}
        assert set(rt_data.keys()) == {"qwen3-8b-instruct", "qwen3-tts", "flux2-klein-4b"}
        assert all(rids == ["rt_alpha_01"] for rids in rt_data.values())
        assert "wan-2.2-5b" not in rt_data

        # Pinned access to disallowed rt_beta_02 is 403
        assert (await raw.get("/instances/rt_beta_02/v1/models", headers=h_rt)).status_code == 403
        assert (
            await raw.get("/instances/rt_beta_02/v1/audio/voices", headers=h_rt)
        ).status_code == 403
        pin_chat_deny = await raw.post(
            "/instances/rt_beta_02/v1/chat/completions",
            headers=h_rt,
            json={"model": "qwen3-8b-instruct", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert pin_chat_deny.status_code == 403
        assert pin_chat_deny.json()["error"]["code"] == "api_key_scope_denied"

        # Global /v1/videos/generations for model ONLY on rt_beta returns 403 (never rt_beta)
        vid_deny = await raw.post(
            "/v1/videos/generations",
            headers=h_rt,
            json={"model": "wan-2.2-5b", "prompt": "ocean"},
        )
        assert vid_deny.status_code == 403
        assert vid_deny.json()["error"]["code"] == "api_key_scope_denied"

        # Global /v1/chat/completions for shared model routes strictly to rt_alpha
        chat_rt = await raw.post(
            "/v1/chat/completions",
            headers=h_rt,
            json={"model": "qwen3-8b-instruct", "messages": [{"role": "user", "content": "ping"}]},
        )
        assert chat_rt.status_code == 200, chat_rt.text
        job_id = chat_rt.headers["x-job-id"]
        async with db.connection() as conn:
            cur = await conn.execute("SELECT runtime_id FROM jobs WHERE id = ?", (job_id,))
            jrow = await cur.fetchone()
            await cur.close()
        assert jrow is not None and jrow["runtime_id"] == "rt_alpha_01"

        # Deny-all runtimes key cannot invoke any model
        assert (await raw.get("/v1/models", headers=h_none)).json()["data"] == []
        none_chat = await raw.post(
            "/v1/chat/completions",
            headers=h_none,
            json={"model": "qwen3-8b-instruct", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert none_chat.status_code == 403
        assert none_chat.json()["error"]["code"] == "api_key_scope_denied"


@pytest.mark.asyncio
async def test_workflow_colleague_distribution_and_dynamic_repermission(
    app: FastAPI, admin_client: httpx.AsyncClient
) -> None:
    """Workflow-only key runs authorized workflows despite allowed_models=[], and live PATCH updates."""  # noqa: E501
    db: Database = app.state.db
    await ct.seed_ready_runtime(
        db,
        runtime_id="rt_wf_alpha_01",
        models=["qwen3-8b-instruct"],
        comfy_port=39220,
        tts_port=None,
    )
    await ct.seed_ready_runtime(
        db,
        runtime_id="rt_wf_beta_02",
        models=["qwen3-8b-instruct"],
        comfy_port=39221,
        tts_port=None,
    )

    wf_a = (await admin_client.post("/api/admin/workflows", json=_make_llm_workflow_payload("WF A"))).json()  # noqa: E501
    wf_b = (await admin_client.post("/api/admin/workflows", json=_make_llm_workflow_payload("WF B"))).json()  # noqa: E501
    assert (
        await admin_client.post(f"/api/admin/workflows/{wf_a['id']}/publish", json={"is_published": True})  # noqa: E501
    ).status_code == 200
    assert (
        await admin_client.post(f"/api/admin/workflows/{wf_b['id']}/publish", json={"is_published": True})  # noqa: E501
    ).status_code == 200

    # Mint colleague key: ONLY WF A, direct model APIs forbidden (allowed_models=[])
    k_res = (
        await admin_client.post(
            "/api/admin/keys",
            json={
                "name": "colleague-wf-a",
                "allowed_runtime_ids": None,
                "allowed_models": [],
                "allowed_workflows": [wf_a["id"]],
            },
        )
    ).json()
    key_id = k_res["key"]["id"]
    hdr = {"Authorization": f"Bearer {k_res['plaintext_key']}"}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as raw:
        # Direct LLM call blocked, /v1/models empty
        assert (await raw.get("/v1/models", headers=hdr)).json()["data"] == []
        direct_chat = await raw.post(
            "/v1/chat/completions",
            headers=hdr,
            json={"model": "qwen3-8b-instruct", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert direct_chat.status_code == 403
        assert direct_chat.json()["error"]["code"] == "api_key_scope_denied"

        # /v1/workflows exposes only WF A; WF B detail & run return 403
        wf_list = await raw.get("/v1/workflows", headers=hdr)
        assert wf_list.status_code == 200
        assert [w["id"] for w in wf_list.json()["items"]] == [wf_a["id"]]
        assert (await raw.get(f"/v1/workflows/{wf_b['id']}", headers=hdr)).status_code == 403
        assert (
            await raw.post(f"/v1/workflows/{wf_b['id']}/run", headers=hdr, json={"inputs": {"prompt": "hi"}})  # noqa: E501
        ).status_code == 403

        # Asset upload allowed because workflow scope is non-empty
        up_ok = await raw.post(
            "/v1/workflows/assets/upload",
            headers=hdr,
            files={"file": ("ref.png", ct.make_png(), "image/png")},
        )
        assert up_ok.status_code == 201, up_ok.text

        # Running authorized WF A succeeds even though direct allowed_models=[]
        run_a = await raw.post(
            f"/v1/workflows/{wf_a['id']}/run",
            headers=hdr,
            json={"inputs": {"prompt": "hello wf a"}},
        )
        assert run_a.status_code == 202, run_a.text
        done_a = await ct.poll_until_terminal(raw, run_a.json()["poll_url"], headers=hdr)
        assert done_a["status"] == "succeeded", done_a

        # Admin dynamically adjusts permissions via PATCH (same key!):
        # grant WF B + qwen3-8b-instruct, revoke WF A, lock runtime to rt_wf_a
        patch_res = await admin_client.patch(
            f"/api/admin/keys/{key_id}",
            json={
                "allowed_runtime_ids": ["rt_wf_alpha_01"],
                "allowed_models": ["qwen3-8b-instruct"],
                "allowed_workflows": [wf_b["id"]],
            },
        )
        assert patch_res.status_code == 200, patch_res.text

        # WF A is now immediately blocked; WF B is visible & runnable on rt_wf_a
        assert [w["id"] for w in (await raw.get("/v1/workflows", headers=hdr)).json()["items"]] == [
            wf_b["id"]
        ]
        assert (
            await raw.post(f"/v1/workflows/{wf_a['id']}/run", headers=hdr, json={"inputs": {"prompt": "hi"}})  # noqa: E501
        ).status_code == 403

        # Disallowed runtime_overrides rejected with 403
        ovr_deny = await raw.post(
            f"/v1/workflows/{wf_b['id']}/run",
            headers=hdr,
            json={"inputs": {"prompt": "hi"}, "runtime_overrides": {"llm_step": "rt_wf_beta_02"}},
        )
        assert ovr_deny.status_code == 403
        assert ovr_deny.json()["error"]["code"] == "api_key_scope_denied"

        # WF B runs cleanly and pins strictly onto allowed rt_wf_a
        run_b = await raw.post(
            f"/v1/workflows/{wf_b['id']}/run",
            headers=hdr,
            json={"inputs": {"prompt": "hello wf b"}},
        )
        assert run_b.status_code == 202, run_b.text
        done_b = await ct.poll_until_terminal(raw, run_b.json()["poll_url"], headers=hdr)
        assert done_b["status"] == "succeeded", done_b
        llm_step = next(st for st in done_b["steps"] if st["node_id"] == "llm_step")
        assert llm_step["runtime_id"] == "rt_wf_alpha_01"

        # Newly granted model works immediately with same key
        chat_now_ok = await raw.post(
            "/v1/chat/completions",
            headers=hdr,
            json={"model": "qwen3-8b-instruct", "messages": [{"role": "user", "content": "ok"}]},
        )
        assert chat_now_ok.status_code == 200, chat_now_ok.text

    # Sanity-check AuthPrincipal defaults
    assert AuthPrincipal(kind="admin", subject="admin").allowed_models is None
    assert json.dumps(patch_res.json()["allowed_workflows"]) == json.dumps([wf_b["id"]])
