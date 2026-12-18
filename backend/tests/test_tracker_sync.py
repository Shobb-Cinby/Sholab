"""Tests for daily Google Doc tracker Markdown parsing, staging, and auto-import APIs."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from app.catalog.tracker_sync import (
    GDriveTrackerService,
    normalize_doc_id,
    parse_tracker_markdown,
)
from app.errors import AppError
from app.main import create_app
from app.schemas import TrackerSyncConfigDTO
from tests.conftest import login_admin, make_settings, sqlite_data_version

SAMPLE_TRACKER_MD = "\n".join([
    "# **Colab Model Studio 每日多模态模型与工作流追踪日志**",
    "",
    "# **2026-12-08 增量更新（工作流优先·四大方向，4 款）**",
    "",
    "| 模型 ID | 模型与仓库 | 类型 / 精度 / 显存 | 协议与地域风险 | 工作流亮点与混部建议 |",
    "| :---- | :---- | :---- | :---- | :---- |",
    (
        "| safe-native-image-comfy | [org/Safe-Native-Comfy]"
        "(https://huggingface.co/org/Safe-Native-Comfy) | Image / INT8 / 4.5GB "
        "| MIT（无风险，无地域限制） | \\[即插即用·ComfyUI原生\\] 零自定义节点单文件超分 |"
    ),
    (
        "| nc-4step-lora-comfy | [org/NC-LoRA](https://huggingface.co/org/NC-LoRA) "
        "| Image / BF16 / 7.5GB | MG-BY-NC-2.0（非商用，无地域限制） "
        "| \\[需装ComfyUI节点\\] 4 步蒸馏 LoRA |"
    ),
    (
        "| restricted-h3-video | [org/H3-Video](https://huggingface.co/org/H3-Video) "
        "| Video / INT8 / 20.0GB | MiniMax H3 社区协议（地域受限） "
        "| \\[即插即用·ComfyUI原生\\] 3 步视频适配器 |"
    ),
    (
        "| qwen3-35b-a3b-gsq-gguf | [example-org/Qwen3-35B-A3B-GSQ-GGUF]"
        "(https://huggingface.co/example-org/Qwen3-35B-A3B-GSQ-GGUF) "
        "| Chat (LLM/VLM) / GSQ-RCO IQ3 GGUF / 16.5GB | Apache 2.0（无风险，通用主力推荐） "
        "| \\[需Notebook·llama-server/Strata\\] 35B MoE + 1M 上下文 |"
    ),
    "",
    "# **2026-11-28 增量更新（遗留列表格式）**",
    "",
    (
        "* **legacy-bullet-audio** — [audio-cpp/demo-tts]"
        "(https://huggingface.co/audio-cpp/demo-tts) \\| Audio / INT8 / 2.0GB "
        "\\| Apache 2.0（无风险） \\| audio.cpp 零样本克隆"
    ),
])


def test_normalize_doc_id_accepts_bare_id_and_url() -> None:
    doc_id = "1TestTrackerDocIdExample00000000000000000001"
    url = f"https://docs.google.com/document/d/{doc_id}/edit?usp=drivesdk"
    assert normalize_doc_id(doc_id) == doc_id
    assert normalize_doc_id(url) == doc_id
    with pytest.raises(AppError) as exc_info:
        normalize_doc_id("https://evil.example.com/bad")
    assert exc_info.value.code == "invalid_tracker_doc_id"


def test_parse_tracker_markdown_handles_tables_bullets_and_negated_risk_phrases() -> None:
    items = parse_tracker_markdown(SAMPLE_TRACKER_MD)
    by_id = {item.id: item for item in items}
    assert len(items) == 5

    safe = by_id["safe-native-image-comfy"]
    assert safe.report_date == "2026-12-08"
    assert safe.kind == "image" and safe.engine == "comfyui"
    assert safe.vram_gb == 4.5
    assert safe.license_tier == "permissive" and safe.license_warning is None
    assert safe.readiness == "native_ready"
    assert safe.hf_repo == "org/Safe-Native-Comfy"

    # "无地域限制" MUST NOT false-trigger restricted!
    nc = by_id["nc-4step-lora-comfy"]
    assert nc.license_tier == "non_commercial"
    assert nc.readiness == "needs_custom_node"

    restricted = by_id["restricted-h3-video"]
    assert restricted.license_tier == "restricted"
    assert restricted.readiness == "native_ready"

    llm = by_id["qwen3-35b-a3b-gsq-gguf"]
    assert llm.kind == "chat" and llm.engine == "llm"
    assert llm.license_tier == "permissive"
    assert llm.readiness == "needs_adapter"
    gpus = llm.suggested_spec.compatible_gpus
    assert "L4" in gpus and "T4" not in gpus

    legacy = by_id["legacy-bullet-audio"]
    assert legacy.report_date == "2026-11-28"
    assert legacy.kind == "audio" and legacy.engine == "tts"
    assert legacy.license_tier == "permissive"


@pytest.mark.asyncio
async def test_tracker_sync_lifecycle_auto_safe_and_readonly_get(isolated_data_dir: Path) -> None:
    test_doc_id = "1TestTrackerDocIdExample00000000000000000001"

    async def fake_fetch(doc_id: str) -> str:
        assert doc_id == test_doc_id
        return SAMPLE_TRACKER_MD

    settings = make_settings(isolated_data_dir)
    app = create_app(settings=settings, deps={"tracker_fetch_fn": fake_fetch})
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
    ):
        await login_admin(client)

        # GET /catalog/tracker-feed MUST be strictly read-only (INV-08)
        ver_before = sqlite_data_version(settings.db_path)
        r0 = await client.get("/api/admin/catalog/tracker-feed")
        assert r0.status_code == 200, r0.text
        assert sqlite_data_version(settings.db_path) == ver_before
        assert r0.json()["config"]["auto_import_policy"] == "auto_safe_only"
        assert r0.json()["config"]["doc_id"] == ""
        assert r0.json()["items"] == []

        # Sync without configured doc_id returns clear 400
        r_unset = await client.post("/api/admin/catalog/tracker-sync")
        assert r_unset.status_code == 400
        assert r_unset.json()["error"]["code"] == "tracker_doc_not_configured"

        # Configure doc_id first, then run sync
        r_init = await client.put(
            "/api/admin/catalog/tracker-config",
            json={"enabled": True, "doc_id": test_doc_id},
        )
        assert r_init.status_code == 200, r_init.text

        # First sync with default auto_safe_only: only safe-native-image-comfy auto-imported
        r1 = await client.post("/api/admin/catalog/tracker-sync")
        assert r1.status_code == 200, r1.text
        body1 = r1.json()
        assert body1["unchanged"] is False
        assert body1["total_parsed"] == 5
        assert body1["new_count"] == 5
        assert body1["auto_imported_ids"] == ["safe-native-image-comfy"]
        catalog_ids = {m["id"] for m in body1["catalog"]["models"]}
        assert "safe-native-image-comfy" in catalog_ids
        assert "restricted-h3-video" not in catalog_ids
        assert "qwen3-35b-a3b-gsq-gguf" not in catalog_ids

        # Second sync without force skips via SHA-256 dedup
        r2 = await client.post("/api/admin/catalog/tracker-sync")
        assert r2.status_code == 200
        assert r2.json()["unchanged"] is True

        # Manually import a staged LLM item
        r_imp = await client.post(
            "/api/admin/catalog/tracker-feed/qwen3-35b-a3b-gsq-gguf/import"
        )
        assert r_imp.status_code == 200, r_imp.text
        assert r_imp.json()["item"]["status"] == "imported"
        assert r_imp.json()["item"]["in_catalog"] is True

        # Dismiss restricted item and verify forced re-sync keeps it dismissed
        r_dis = await client.post("/api/admin/catalog/tracker-feed/restricted-h3-video/dismiss")
        assert r_dis.status_code == 200
        assert r_dis.json()["item"]["status"] == "dismissed"

        r_force = await client.post("/api/admin/catalog/tracker-sync?force=true")
        assert r_force.status_code == 200
        feed = (await client.get("/api/admin/catalog/tracker-feed")).json()
        by_id = {it["id"]: it for it in feed["items"]}
        assert by_id["restricted-h3-video"]["status"] == "dismissed"
        assert by_id["qwen3-35b-a3b-gsq-gguf"]["in_catalog"] is True

        # Restore dismissed item
        r_rest = await client.post(
            "/api/admin/catalog/tracker-feed/restricted-h3-video/dismiss?restore=true"
        )
        assert r_rest.status_code == 200
        assert r_rest.json()["item"]["status"] == "new"

        # Config update accepts full Google Doc URL and normalizes doc_id
        doc_url = f"https://docs.google.com/document/d/{test_doc_id}/edit"
        r_cfg = await client.put(
            "/api/admin/catalog/tracker-config",
            json={
                "enabled": False,
                "doc_id": doc_url,
                "sync_hour_utc": 3,
                "auto_import_policy": "manual_review",
            },
        )
        assert r_cfg.status_code == 200, r_cfg.text
        assert r_cfg.json()["enabled"] is False
        assert r_cfg.json()["sync_hour_utc"] == 3
        assert r_cfg.json()["auto_import_policy"] == "manual_review"


@pytest.mark.asyncio
async def test_tracker_sync_records_error_when_doc_not_public(isolated_data_dir: Path) -> None:
    async def failing_fetch(_doc_id: str) -> str:
        raise AppError(
            status_code=502,
            code="tracker_doc_not_public",
            message="Google Doc 未开启链接只读权限",
        )

    settings = make_settings(isolated_data_dir)
    app = create_app(settings=settings, deps={"tracker_fetch_fn": failing_fetch})
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
    ):
        await login_admin(client)
        r_unconfigured = await client.post("/api/admin/catalog/tracker-sync")
        assert r_unconfigured.status_code == 400
        assert r_unconfigured.json()["error"]["code"] == "tracker_doc_not_configured"

        await client.put(
            "/api/admin/catalog/tracker-config",
            json={"doc_id": "1TestTrackerDocIdExample00000000000000000002"},
        )
        r = await client.post("/api/admin/catalog/tracker-sync")
        assert r.status_code == 502
        feed = (await client.get("/api/admin/catalog/tracker-feed")).json()
        assert "未开启链接只读" in (feed["config"]["last_error"] or "")


def test_is_due_now_daily_schedule_logic() -> None:
    svc = GDriveTrackerService(db=None, event_bus=None)  # type: ignore[arg-type]

    cfg_never = TrackerSyncConfigDTO(enabled=True, sync_hour_utc=1, last_synced_at=None)
    assert svc._is_due_now(cfg_never, datetime(2026, 12, 8, 0, 30, tzinfo=UTC)) is True

    cfg_today = TrackerSyncConfigDTO(
        enabled=True, sync_hour_utc=1, last_synced_at="2026-12-08T01:05:00Z"
    )
    assert svc._is_due_now(cfg_today, datetime(2026, 12, 8, 12, 0, tzinfo=UTC)) is False
    assert svc._is_due_now(cfg_today, datetime(2026, 12, 9, 0, 59, tzinfo=UTC)) is False
    assert svc._is_due_now(cfg_today, datetime(2026, 12, 9, 1, 0, tzinfo=UTC)) is True

    cfg_disabled = cfg_never.model_copy(update={"enabled": False})
    assert svc._is_due_now(cfg_disabled, datetime(2026, 12, 9, 2, 0, tzinfo=UTC)) is False
