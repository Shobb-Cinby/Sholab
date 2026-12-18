---
name: colab-studio-ops
description: Orchestrate Colab Model Studio GPU runtimes, multimodal models, workflows, VRAM hot-swapping, GDrive checkpoints, and safe idle-resource scavenging via colab-studio-mcp.
version: 1.0.0
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [colab, gpu, mcp, llm, comfyui, tts, workflow, vram, gdrive]
    category: devops
---

# Colab Model Studio Operations Skill

Use `colab-studio-mcp` to discover, invoke, chain, and hot-swap models and workflows across all active Google Colab GPU instances.

## Operating Rules

1. **Discover before acting**: Call `studio_list_runtimes(only_active=true)`, `studio_list_models`, or `studio_list_workflows` first to inspect live VRAM, `disk_free_gb`, `inflight_requests`, attached ports (`llm`, `comfyui`, `tts`), and online models. Never hardcode runtime IDs or model IDs.
2. **CPU / RAM scavenging without disrupting VRAM**: For pure CPU/RAM tasks (`ffmpeg`, slicing, preprocessing, data jobs), call `studio_run_safe_python` directly on an idle runtime without unloading resident GPU weights.
3. **Graceful GPU VRAM hot-swapping**:
   - Prefer `studio_switch_workload(runtime_id, target, models=...)` to hot-swap between `llm`, `comfyui`, and `tts` on the same GPU while preserving local NVMe SSD weights and avoiding redundant SSH tunnel reconnects.
   - Never pass `force=true` while `inflight_requests > 0` unless explicitly approved by the operator.
4. **GDrive Cold/Hot Storage & Checkpoint Persistence (Zero Watchdog Risk)**:
   - Never run `rclone`, user-space FUSE (`fusermount`/`fuse3`/`sshfs`), third-party tunnels (`cloudflared`/`ngrok`/`frpc`/`tailscale`/`localtunnel`), or miners inside Colab.
   - Always use pure-Python Google Drive API v3 tools: `studio_mount_drive`, `studio_analyze_and_stage_comfy_models`, `studio_save_checkpoint` / `studio_load_checkpoint`, `studio_sync_drive_now`, and `studio_sync_runtime_outputs`.
5. **Auto-snag & 7x24h Cost Hygiene**:
   - For unattended long-running GPUs, pass `provision_retry_mode="until_success"`, `keep_alive_policy="auto_respawn"`, `gdrive_enabled=true`, and a sensible `min_balance_cu_floor`.
   - Check `studio_get_quota` before provisioning extra GPUs and stop temporary instances with `studio_stop_runtime` once finished.
