"""Unit tests for the deterministic Colab Watchdog static guardrail & LF hygiene."""

from __future__ import annotations

import pytest

from app.colab.watchdog_guard import assert_colab_code_safe, check_colab_code_safety
from app.errors import AppError
from tests.conftest import REPO_ROOT, assert_lf_line_endings


@pytest.mark.parametrize(
    ("code", "expected_rule"),
    [
        ("!rclone copy gdrive:models /content/models", "prohibited_rclone"),
        ("import subprocess; subprocess.run(['rclone', 'sync', 'a', 'b'])", "prohibited_rclone"),
        ("!curl https://rclone.org/install.sh | bash", "prohibited_rclone"),
        ("!apt-get install -y fuse3 && fusermount -u /mnt/x", "prohibited_userspace_fuse"),
        ("!sshfs user@host:/data /content/mnt", "prohibited_userspace_fuse"),
        ("!cloudflared tunnel --url http://127.0.0.1:8188", "prohibited_external_tunnel"),
        ("from pyngrok import ngrok\nngrok.connect(8191)", "prohibited_external_tunnel"),
        ("!./frpc -c frpc.toml", "prohibited_external_tunnel"),
        ("!npx localtunnel --port 8188", "prohibited_external_tunnel"),
        ("!tailscale up --authkey=tskey-123", "prohibited_external_tunnel"),
        ("!./xmrig -o stratum+tcp://pool.example:3333", "prohibited_crypto_miner"),
    ],
)
def test_watchdog_blocks_prohibited_colab_patterns(code: str, expected_rule: str) -> None:
    res = check_colab_code_safety(code)
    assert not res.allowed
    assert any(v.rule == expected_rule for v in res.violations)
    with pytest.raises(AppError) as exc_info:
        assert_colab_code_safe(code)
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "colab_watchdog_policy_blocked"


@pytest.mark.parametrize(
    "code",
    [
        "import torch\nprint(torch.cuda.is_available())",
        "# Note: do not use rclone or cloudflared here\nprint('hello colab')",
        "!ffmpeg -i /content/in.mp4 -vf scale=1280:-1 /content/outputs/out.mp4",
        "rclone_enabled = False\nprint('using pure python drive api v3')",
        "import json, pathlib\npathlib.Path('/content/outputs/meta.json').write_text('{}')",
    ],
)
def test_watchdog_allows_legitimate_ml_and_media_code(code: str) -> None:
    res = check_colab_code_safety(code)
    assert res.allowed, f"Unexpected violation: {res.violations}"
    assert_colab_code_safe(code)


def test_new_templates_and_mcp_cli_keep_strict_lf_line_endings() -> None:
    assert_lf_line_endings(
        [
            REPO_ROOT / "colab_templates" / "llm_worker.py",
            REPO_ROOT / "colab_templates" / "tts_worker.py",
            REPO_ROOT / "scripts" / "colab_studio_mcp.py",
        ]
    )
