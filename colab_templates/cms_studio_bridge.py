"""Built-in ComfyUI telemetry & hot downloader extension with DNS-pinned SSRF protection."""

from __future__ import annotations

import asyncio
import contextlib
import http.client
import importlib.util
import ipaddress
import mimetypes
import os
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib import error as uerr
from urllib import parse as uparse
from urllib import request as ureq

NODE_CLASS_MAPPINGS: dict[str, Any] = {}
NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {}
_ALLOWED_SUBDIRS = (
    "checkpoints", "diffusion_models", "unet", "text_encoders", "clip", "vae", "loras",
    "controlnet", "upscale_models", "audio_encoders", "clip_vision", "ultralytics/bbox",
    "ultralytics/segm", "sams", "background_removal")
_SUBDIR_TO_FOLDER_KEYS: dict[str, tuple[str, ...]] = {
    "checkpoints": ("checkpoints",),
    "diffusion_models": ("diffusion_models",),
    "unet": ("diffusion_models", "unet"),
    "text_encoders": ("text_encoders",),
    "clip": ("text_encoders", "clip"),
    "vae": ("vae",),
    "loras": ("loras",),
    "controlnet": ("controlnet",),
    "upscale_models": ("upscale_models",),
    "audio_encoders": ("audio_encoders",),
    "clip_vision": ("clip_vision",),
    "sams": ("sams",),
    "ultralytics/bbox": ("ultralytics_bbox",),
    "ultralytics/segm": ("ultralytics_segm",),
    "background_removal": ("background_removal",),
}
_BLOCKED_HOSTS = frozenset({"localhost", "metadata.google.internal"})
_NAT64_NETS = (
    ipaddress.ip_network("64:ff9b::/96"),
    ipaddress.ip_network("64:ff9b:1::/48"),
)
_MIN_DOWNLOAD_FREE_BYTES = 512 * 1024 * 1024
_CPU_LOCK, _TASKS_LOCK = threading.Lock(), threading.Lock()
_PREV_CPU: tuple[int, int] | None = None
_DOWNLOAD_TASKS: dict[str, dict[str, Any]] = {}
_ROUTES_REGISTERED = False
_WRAPPED_ADD_ROUTES: set[int] = set()

def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _load_gdrive_sync_mod() -> Any | None:
    cached = sys.modules.get("cms_gdrive_sync")
    if cached is not None:
        return cached
    candidates = [
        Path(__file__).resolve().with_name("cms_gdrive_sync.py"),
        Path("/content/cms_gdrive_sync.py"),
    ]
    for cand in candidates:
        if not cand.is_file():
            continue
        spec = importlib.util.spec_from_file_location("cms_gdrive_sync", str(cand))
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        sys.modules["cms_gdrive_sync"] = mod
        spec.loader.exec_module(mod)
        return mod
    return None
def _comfy_root() -> Path:
    try:
        import folder_paths  # type: ignore[import-not-found]
        base = getattr(folder_paths, "base_path", None)
        if isinstance(base, (str, Path)) and Path(base).is_dir():
            return Path(base)
    except Exception:
        pass
    for base_file in (Path(os.path.abspath(__file__)), Path(__file__).resolve()):
        for parent in base_file.parents:
            if (parent / "main.py").is_file():
                return parent
    resolved = Path(__file__).resolve()
    return resolved.parents[1] if resolved.parent.name == "custom_nodes" else resolved.parents[2]
def _models_root() -> Path:
    return _comfy_root() / "models"
def _local_models_root() -> Path:
    override = os.environ.get("CMS_LOCAL_MODELS_DIR", "").strip()
    if override:
        return Path(override)
    content_dir = Path("/content")
    if content_dir.is_dir():
        with contextlib.suppress(OSError):
            if _comfy_root().resolve().is_relative_to(content_dir.resolve()):
                return content_dir / "local_models"
    return _comfy_root() / "_cms_local_models"
def _is_gdrive_path(path: Path) -> bool:
    gdrive_root = os.environ.get("CMS_GDRIVE_ROOT", "/content/drive").strip().rstrip("/")
    if not gdrive_root:
        return False
    try:
        real = os.path.realpath(str(path))
    except OSError:
        real = str(path)
    return real == gdrive_root or real.startswith(gdrive_root + "/")
def _register_local_model_paths(subdirs: tuple[str, ...] | list[str] | None = None) -> int:
    """Prepend Colab local SSD model dirs in ComfyUI folder_paths for fast_disk=True loading."""
    try:
        import folder_paths  # type: ignore[import-not-found]
    except Exception:
        return 0
    fmap = getattr(folder_paths, "folder_names_and_paths", None)
    if not isinstance(fmap, dict):
        return 0
    lroot = _local_models_root()
    targets = tuple(subdirs) if subdirs is not None else _ALLOWED_SUBDIRS
    updated = 0
    for subdir in targets:
        local_dir = lroot / subdir
        if not local_dir.is_dir():
            continue
        local_str = str(local_dir)
        for key in _SUBDIR_TO_FOLDER_KEYS.get(subdir, (subdir,)):
            entry = fmap.get(key)
            if not (isinstance(entry, tuple) and entry and isinstance(entry[0], list)):
                continue
            plist: list[str] = entry[0]
            if not plist or plist[0] != local_str:
                while local_str in plist:
                    plist.remove(local_str)
                plist.insert(0, local_str)
                updated += 1
        if subdir.startswith("ultralytics/"):
            u_entry = fmap.get("ultralytics")
            u_str = str(lroot / "ultralytics")
            if isinstance(u_entry, tuple) and u_entry and isinstance(u_entry[0], list):
                up: list[str] = u_entry[0]
                if not up or up[0] != u_str:
                    while u_str in up:
                        up.remove(u_str)
                    up.insert(0, u_str)
                    updated += 1
    cache = getattr(folder_paths, "filename_list_cache", None)
    if isinstance(cache, dict):
        cache.clear()
    return updated
def _parse_float(raw: str) -> float | None:
    cleaned = raw.strip()
    if not cleaned or "N/A" in cleaned.upper() or "NOT SUPPORTED" in cleaned.upper():
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None

def _read_gpu_metrics() -> dict[str, float | None]:
    keys = (
        "gpu_util_pct", "vram_used_gb", "vram_total_gb",
        "gpu_temp_c", "gpu_power_w", "gpu_power_limit_w",
    )
    res: dict[str, float | None] = dict.fromkeys(keys)
    q = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"
    try:
        cmd = ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=2.0)
        if proc.returncode == 0 and proc.stdout.strip():
            p = [x.strip() for x in proc.stdout.strip().splitlines()[0].split(",")]
            vals = [_parse_float(x) for x in p[:6]] + [None] * max(0, 6 - len(p))
            res["gpu_util_pct"], u, t = vals[0], vals[1], vals[2]
            res["vram_used_gb"] = round(u / 1024.0, 2) if u is not None else None
            res["vram_total_gb"] = round(t / 1024.0, 2) if t is not None else None
            res["gpu_temp_c"], res["gpu_power_w"], res["gpu_power_limit_w"] = vals[3:6]
    except (OSError, subprocess.SubprocessError):
        pass
    return res
def _read_ram_metrics() -> tuple[float | None, float | None]:
    meminfo, tk, ak = Path("/proc/meminfo"), None, None
    if not meminfo.is_file():
        return None, None
    try:
        for ln in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("MemTotal:"):
                tk = int(ln.split()[1])
            elif ln.startswith("MemAvailable:") or (ln.startswith("MemFree:") and ak is None):
                ak = int(ln.split()[1])
    except (OSError, ValueError, IndexError):
        return None, None
    if not tk or tk <= 0:
        return None, None
    gb = 1024.0**2
    return round(max(0, tk - (ak or 0)) / gb, 2), round(tk / gb, 2)
def _read_cpu_metrics() -> tuple[float | None, int | None]:
    global _PREV_CPU
    cores, stat_path = os.cpu_count() or 1, Path("/proc/stat")
    if stat_path.is_file():
        try:
            first_line = stat_path.read_text(encoding="utf-8", errors="replace").splitlines()[0]
            if first_line.startswith("cpu "):
                nums = [int(x) for x in first_line.split()[1:]]
                idle, total = nums[3] + (nums[4] if len(nums) > 4 else 0), sum(nums)
                with _CPU_LOCK:
                    prev, _PREV_CPU = _PREV_CPU, (idle, total)
                if prev is not None and (total - prev[1]) > 0:
                    pct = (1.0 - (idle - prev[0]) / (total - prev[1])) * 100.0
                    return round(max(0.0, min(100.0, pct)), 1), cores
        except (OSError, ValueError, IndexError):
            pass
    try:
        return round(max(0.0, min(100.0, (os.getloadavg()[0] / cores) * 100.0)), 1), cores
    except (OSError, AttributeError):
        return None, cores
def _read_disk_metrics() -> dict[str, float | None]:
    target, gb = Path("/content") if Path("/content").exists() else _comfy_root(), 1024.0**3
    try:
        u = shutil.disk_usage(str(target))
        du, dt, df = round(u.used / gb, 2), round(u.total / gb, 2), round(u.free / gb, 2)
    except OSError:
        du = dt = df = None
    mbytes, seen, mroot = 0, set(), _models_root()
    if mroot.is_dir():
        for rdir, _dirs, files in os.walk(mroot, followlinks=True):
            for fn in files:
                try:
                    st = (Path(rdir) / fn).stat()
                    if (st.st_dev, st.st_ino) not in seen:
                        seen.add((st.st_dev, st.st_ino))
                        mbytes += st.st_size
                except OSError:
                    continue
    m_gb = round(mbytes / gb, 2)
    return {"disk_used_gb": du, "disk_total_gb": dt, "disk_free_gb": df, "models_disk_gb": m_gb}
def _read_queue_counts(prompt_server: Any) -> tuple[int, int]:
    try:
        q = prompt_server.prompt_queue.get_current_queue()
        if isinstance(q, (list, tuple)) and len(q) >= 2:
            return len(q[0]), len(q[1])
    except Exception:
        pass
    return 0, 0
def _collect_installed_folders() -> dict[str, list[dict[str, Any]]]:
    mroot, lroot = _models_root(), _local_models_root()
    models_on_gdrive = _is_gdrive_path(mroot)
    gds = _load_gdrive_sync_mod()
    sync_cfg = gds.load_sync_config() if gds is not None else None
    drive_cold_map: dict[str, list[dict[str, Any]]] = (
        gds.list_comfy_drive_models(sync_cfg, ttl_sec=60.0)
        if (gds is not None and sync_cfg is not None)
        else {}
    )
    folders: dict[str, list[dict[str, Any]]] = {}
    for subdir in _ALLOWED_SUBDIRS:
        sdir, ldir = mroot / subdir, lroot / subdir
        drive_by_lower: dict[str, dict[str, Any]] = {
            str(item.get("filename") or "").lower(): item
            for item in drive_cold_map.get(subdir, [])
            if item.get("filename")
        }
        local_files: dict[str, tuple[str, int]] = {}
        if ldir.is_dir():
            for child in sorted(ldir.iterdir(), key=lambda p: p.name.lower()):
                name = child.name
                if not child.is_file() or name.startswith(".") or name.endswith(".part"):
                    continue
                try:
                    lsz = int(child.stat().st_size)
                except OSError:
                    lsz = 0
                local_files[name.lower()] = (name, lsz)
        entries: list[dict[str, Any]] = []
        seen_lower: set[str] = set()
        if sdir.is_dir():
            for child in sorted(sdir.iterdir(), key=lambda p: p.name.lower()):
                name = child.name
                if not child.is_file() or name.startswith(".") or name.endswith(".part"):
                    continue
                try:
                    sz = int(child.stat().st_size)
                except OSError:
                    sz = 0
                low = name.lower()
                seen_lower.add(low)
                on_gdrive = models_on_gdrive or _is_gdrive_path(child)
                loc_info = local_files.get(low)
                is_staged_local = loc_info is not None and (sz <= 0 or loc_info[1] == sz)
                storage_loc = "local" if (is_staged_local or not on_gdrive) else "gdrive"
                entries.append({
                    "filename": name,
                    "size_bytes": sz,
                    "storage_location": storage_loc,
                    "gdrive_backed": bool(on_gdrive or (low in drive_by_lower)),
                })
        for low, (name, lsz) in sorted(local_files.items()):
            if low in seen_lower:
                continue
            seen_lower.add(low)
            entries.append({
                "filename": name,
                "size_bytes": lsz,
                "storage_location": "local",
                "gdrive_backed": bool(low in drive_by_lower),
            })
        for low, item in sorted(drive_by_lower.items()):
            if low in seen_lower:
                continue
            seen_lower.add(low)
            entries.append({
                "filename": str(item["filename"]),
                "size_bytes": int(item.get("size_bytes") or 0),
                "storage_location": "gdrive",
                "gdrive_backed": True,
            })
        entries.sort(key=lambda e: str(e["filename"]).lower())
        folders[subdir] = entries
    return folders
def _is_non_public_ip(ip_str: str) -> bool:
    ip_obj = ipaddress.ip_address(ip_str.split("%", 1)[0])
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    ):
        return True
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if any(ip_obj in net for net in _NAT64_NETS):
            return True
        embedded_v4 = (
            ip_obj.ipv4_mapped,
            ip_obj.sixtofour,
            ip_obj.teredo[0] if ip_obj.teredo else None,
            ip_obj.teredo[1] if ip_obj.teredo else None,
        )
        for v4 in embedded_v4:
            if v4 is not None and _is_non_public_ip(str(v4)):
                return True
    return False


def validate_and_resolve_public_url_candidates(
    url: str,
) -> tuple[str, str, int, tuple[str, ...]]:
    """Validate URL scheme/host and resolve all candidate public IPs with AI_ADDRCONFIG."""
    cleaned = url.strip()
    parsed = uparse.urlsplit(cleaned)
    scheme, host = parsed.scheme.lower(), parsed.hostname
    if scheme not in {"http", "https"}:
        raise ValueError("Only http:// and https:// download URLs are permitted.")
    if not host:
        raise ValueError("Download URL missing hostname.")
    if host.lower() in _BLOCKED_HOSTS:
        raise ValueError(f"Blocked internal host: {host}")
    port = parsed.port or (443 if scheme == "https" else 80)
    addr_flags = int(getattr(socket, "AI_ADDRCONFIG", 0))
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=addr_flags)
    except OSError as exc:
        raise ValueError(f"Unable to resolve host {host}: {exc}") from exc
    if not infos:
        raise ValueError(f"Host {host} resolved to zero addresses.")
    candidates: list[str] = []
    for info in infos:
        ip_str = str(info[4][0]).split("%", 1)[0]
        if _is_non_public_ip(ip_str):
            raise ValueError(f"Blocked non-public address for {host}: {ip_str}")
        if ip_str not in candidates:
            candidates.append(ip_str)
    return cleaned, host, port, tuple(candidates)


def validate_and_resolve_public_url(url: str) -> tuple[str, str, int, str]:
    """Validate URL scheme/host and resolve to a pinned public IP (prevents DNS rebinding)."""
    cleaned, host, port, candidates = validate_and_resolve_public_url_candidates(url)
    return cleaned, host, port, candidates[0]


def _normalize_pinned_ips(pinned_ip: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    if isinstance(pinned_ip, str):
        return (pinned_ip,)
    ips = tuple(str(x) for x in pinned_ip if str(x))
    if not ips:
        raise ValueError("Pinned IP candidate tuple cannot be empty.")
    return ips


def _attach_pin(
    req: ureq.Request,
    host: str,
    port: int,
    pinned_ip: str | tuple[str, ...] | list[str],
) -> None:
    ips = _normalize_pinned_ips(pinned_ip)
    req._cms_pinned = (host, port, ips)  # type: ignore[attr-defined]
    if not req.has_header("Host"):
        default_port = 443 if req.type == "https" else 80
        req.add_unredirected_header("Host", host if port == default_port else f"{host}:{port}")


def _get_or_resolve_pin_candidates(req: ureq.Request) -> tuple[str, int, tuple[str, ...]]:
    pin = getattr(req, "_cms_pinned", None)
    if isinstance(pin, tuple) and len(pin) == 3:
        return str(pin[0]), int(pin[1]), _normalize_pinned_ips(pin[2])
    _, host, port, pinned_ips = validate_and_resolve_public_url_candidates(req.full_url)
    _attach_pin(req, host, port, pinned_ips)
    return host, port, pinned_ips


def _get_or_resolve_pin(req: ureq.Request) -> tuple[str, int, str]:
    host, port, ips = _get_or_resolve_pin_candidates(req)
    return host, port, ips[0]


def _connect_pinned_candidates(
    pinned_ips: tuple[str, ...], port: int | None, timeout: Any, source_address: Any
) -> Any:
    last_err: OSError | None = None
    for ip in pinned_ips:
        try:
            return socket.create_connection((ip, port), timeout, source_address)
        except OSError as exc:
            last_err = exc
            continue
    if last_err is not None:
        raise last_err
    raise OSError("No pinned candidate IPs available")


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(
        self,
        host: str,
        port: int | None = None,
        *,
        pinned_ip: str | tuple[str, ...] | list[str],
        **kw: Any,
    ) -> None:
        super().__init__(host, port=port, **kw)
        self._pinned_ips = _normalize_pinned_ips(pinned_ip)
        self._pinned_ip = self._pinned_ips[0]

    def connect(self) -> None:
        self.sock = _connect_pinned_candidates(
            self._pinned_ips, self.port, self.timeout, self.source_address
        )


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(
        self,
        host: str,
        port: int | None = None,
        *,
        pinned_ip: str | tuple[str, ...] | list[str],
        original_host: str,
        **kw: Any,
    ) -> None:
        super().__init__(host, port=port, **kw)
        self._pinned_ips = _normalize_pinned_ips(pinned_ip)
        self._pinned_ip = self._pinned_ips[0]
        self._original_host = original_host

    def connect(self) -> None:
        sock = _connect_pinned_candidates(
            self._pinned_ips, self.port, self.timeout, self.source_address
        )
        if self._tunnel_host:
            self.sock = sock
            self._tunnel()
        self.sock = self._context.wrap_socket(sock, server_hostname=self._original_host)


class PinnedHTTPHandler(ureq.HTTPHandler):
    def http_open(self, req: ureq.Request) -> http.client.HTTPResponse:
        o, p, ips = _get_or_resolve_pin_candidates(req)
        return self.do_open(
            lambda _h, **kw: _PinnedHTTPConnection(o, p, pinned_ip=ips, **kw), req
        )


class PinnedHTTPSHandler(ureq.HTTPSHandler):
    def __init__(self, context: ssl.SSLContext | None = None) -> None:
        super().__init__(context=context or ssl.create_default_context())

    def https_open(self, req: ureq.Request) -> http.client.HTTPResponse:
        o, p, ips = _get_or_resolve_pin_candidates(req)

        def _conn(_h: Any, **kw: Any) -> _PinnedHTTPSConnection:
            return _PinnedHTTPSConnection(o, port=p, pinned_ip=ips, original_host=o, **kw)

        return self.do_open(_conn, req, context=self._context)


class PinnedRedirectHandler(ureq.HTTPRedirectHandler):
    def __init__(self, max_redirects: int = 5) -> None:
        self.max_redirects = max_redirects

    def redirect_request(
        self, req: ureq.Request, fp: Any, code: int, msg: str, headers: Any, newurl: str,
    ) -> ureq.Request | None:
        count = int(getattr(req, "_cms_redirect_count", 0)) + 1
        if count > self.max_redirects:
            m = f"Too many redirects (max {self.max_redirects})"
            raise uerr.HTTPError(req.full_url, code, m, headers, fp)
        prev_split = uparse.urlsplit(req.full_url)
        prev_scheme = (prev_split.scheme or "").lower()
        prev_host = (prev_split.hostname or "").lower()
        prev_port = prev_split.port or (443 if prev_scheme == "https" else 80)
        joined = uparse.urljoin(req.full_url, newurl)
        safe_url, next_host, next_port, pinned_ips = validate_and_resolve_public_url_candidates(
            joined
        )
        next_scheme = (uparse.urlsplit(safe_url).scheme or "").lower()
        next_req = super().redirect_request(req, fp, code, msg, headers, safe_url)
        if next_req is not None:
            next_req._cms_redirect_count = count  # type: ignore[attr-defined]
            _attach_pin(next_req, next_host, next_port, pinned_ips)
            scheme_downgrade = prev_scheme == "https" and next_scheme != "https"
            origin_changed = prev_host != next_host.lower() or prev_port != next_port
            if scheme_downgrade or origin_changed:
                for hdr_map in (next_req.headers, next_req.unredirected_hdrs):
                    for hk in [k for k in hdr_map if k.lower() == "authorization"]:
                        del hdr_map[hk]
        return next_req
def build_pinned_opener(max_redirects: int = 5) -> ureq.OpenerDirector:
    handlers = (PinnedHTTPHandler(), PinnedHTTPSHandler(), PinnedRedirectHandler(max_redirects))
    return ureq.build_opener(*handlers)
def _update_task(task_id: str, **updates: Any) -> None:
    with _TASKS_LOCK:
        if task_id in _DOWNLOAD_TASKS:
            _DOWNLOAD_TASKS[task_id].update(updates)
def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src)
    except OSError:
        shutil.copy2(src, dst)
def _check_download_disk_space(
    target_dir: Path, required_bytes: int = 0
) -> tuple[bool, int, int]:
    probe = target_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    headroom = _MIN_DOWNLOAD_FREE_BYTES
    raw_env = os.environ.get("CMS_BRIDGE_MIN_FREE_BYTES", "").strip()
    if raw_env.isdigit():
        headroom = int(raw_env)
    needed = max(0, int(required_bytes)) + max(0, int(headroom))
    try:
        free_bytes = int(shutil.disk_usage(str(probe)).free)
    except OSError:
        return True, 0, needed
    return free_bytes >= needed, free_bytes, needed


def _run_download_worker(
    task_id: str, target_subdir: str, filename: str,
    repo_id: str | None, repo_filename: str | None, url: str | None,
) -> None:
    dest_dir = _models_root() / target_subdir
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file, part_file = dest_dir / filename, dest_dir / f".{filename}.{task_id}.part"
    _update_task(task_id, status="downloading", started_at=_utc_now_iso())
    try:
        ok_space, free_b, need_b = _check_download_disk_space(dest_dir, 0)
        if not ok_space:
            raise OSError(
                f"Insufficient local SSD space ({free_b // (1024 * 1024)} MiB free "
                f"< {need_b // (1024 * 1024)} MiB required)"
            )
        gds = _load_gdrive_sync_mod()
        if repo_id:
            from huggingface_hub import hf_hub_download
            cached = Path(hf_hub_download(repo_id=repo_id, filename=repo_filename or filename))
            _link_or_copy(cached, dest_file)
            sz = int(dest_file.stat().st_size) if dest_file.exists() else 0
            if gds is not None:
                with contextlib.suppress(Exception):
                    gds.enqueue_comfy_model_backup(
                        dest_file, target_subdir, filename, repo_id=repo_id
                    )
            _update_task(
                task_id, status="completed", downloaded_bytes=sz,
                total_bytes=sz or None, progress=100.0, finished_at=_utc_now_iso(),
            )
            return
        if not url:
            raise ValueError("Missing both repo_id and url.")
        safe_url, host, port, pinned_ips = validate_and_resolve_public_url_candidates(url)
        req = ureq.Request(safe_url, headers={"User-Agent": "ColabModelStudio/1.0"})
        _attach_pin(req, host, port, pinned_ips)
        hf_tok, h_low = os.environ.get("HF_TOKEN", "").strip(), host.lower()
        if hf_tok and (h_low == "huggingface.co" or h_low.endswith(".huggingface.co")):
            req.add_header("Authorization", f"Bearer {hf_tok}")
        dl = 0
        with build_pinned_opener().open(req, timeout=60.0) as resp:
            raw_len = resp.headers.get("Content-Length")
            total = int(raw_len) if raw_len and raw_len.isdigit() else None
            if total is not None and total > 0:
                ok_tot, free_tot, need_tot = _check_download_disk_space(dest_dir, total)
                if not ok_tot:
                    raise OSError(
                        f"Insufficient local SSD space ({free_tot // (1024 * 1024)} MiB free "
                        f"< {need_tot // (1024 * 1024)} MiB required)"
                    )
            _update_task(task_id, total_bytes=total)
            with part_file.open("wb") as out_f:
                while chunk := resp.read(1024 * 1024):
                    out_f.write(chunk)
                    dl += len(chunk)
                    pct = round(min(99.9, (dl / total) * 100.0), 1) if total and total > 0 else 0.0
                    _update_task(task_id, downloaded_bytes=dl, progress=pct)
        if total is not None and total > 0 and dl < total:
            part_file.unlink(missing_ok=True)
            raise OSError(f"Incomplete download: {dl}/{total} bytes")
        os.replace(part_file, dest_file)
        if gds is not None:
            with contextlib.suppress(Exception):
                gds.enqueue_comfy_model_backup(
                    dest_file, target_subdir, filename, source_url=safe_url
                )
        _update_task(
            task_id, status="completed", downloaded_bytes=dl,
            total_bytes=total or dl, progress=100.0, finished_at=_utc_now_iso(),
        )
    except Exception as exc:
        part_file.unlink(missing_ok=True)
        _update_task(task_id, status="failed", error=str(exc)[:400], finished_at=_utc_now_iso())
def _run_stage_local_worker(
    task_id: str,
    target_subdir: str,
    filename: str,
    *,
    gdrive_relpath: str | None = None,
    remote_size: int = 0,
) -> None:
    src_file = _models_root() / target_subdir / filename
    dest_dir = _local_models_root() / target_subdir
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file = dest_dir / filename
    part_file = dest_dir / f".{filename}.{task_id}.part"
    _update_task(task_id, status="downloading", started_at=_utc_now_iso())
    try:
        # Zero-FUSE rclone_sync path: pull single model from Drive cold warehouse to local SSD
        gds = _load_gdrive_sync_mod()
        sync_cfg = gds.load_sync_config() if gds is not None else None
        if sync_cfg is not None and gds is not None and (gdrive_relpath or not src_file.is_file()):
            def _on_prog(done_bytes: int, total_bytes: int | None) -> None:
                tot = total_bytes or remote_size or None
                pct = round(min(99.9, (done_bytes / tot) * 100.0), 1) if tot and tot > 0 else 0.0
                _update_task(
                    task_id, downloaded_bytes=done_bytes, total_bytes=tot, progress=pct
                )

            staged = gds.stage_comfy_model_from_drive(
                sync_cfg,
                target_subdir,
                filename,
                dest_file,
                gdrive_relpath=gdrive_relpath,
                expected_size=remote_size,
                min_free_gb=0.5,
                progress_cb=_on_prog,
            )
            final_sz = int(staged.stat().st_size) if staged.is_file() else remote_size
            _register_local_model_paths([target_subdir])
            _update_task(
                task_id,
                status="completed",
                downloaded_bytes=final_sz,
                total_bytes=remote_size or final_sz or None,
                progress=100.0,
                finished_at=_utc_now_iso(),
            )
            return

        if not src_file.is_file():
            raise FileNotFoundError(f"Source model not found: models/{target_subdir}/{filename}")
        total = int(src_file.stat().st_size)
        _update_task(task_id, total_bytes=total or None)
        if not _is_gdrive_path(src_file) or (
            dest_file.is_file() and total > 0 and int(dest_file.stat().st_size) == total
        ):
            _register_local_model_paths([target_subdir])
            _update_task(
                task_id, status="completed", downloaded_bytes=total,
                total_bytes=total or None, progress=100.0, finished_at=_utc_now_iso(),
            )
            return
        copied = 0
        with src_file.open("rb") as in_f, part_file.open("wb") as out_f:
            while chunk := in_f.read(4 * 1024 * 1024):
                out_f.write(chunk)
                copied += len(chunk)
                pct = round(min(99.9, (copied / total) * 100.0), 1) if total > 0 else 0.0
                _update_task(task_id, downloaded_bytes=copied, progress=pct)
        if total > 0 and copied < total:
            part_file.unlink(missing_ok=True)
            raise OSError(f"Incomplete download: {copied}/{total} bytes")
        os.replace(part_file, dest_file)
        _register_local_model_paths([target_subdir])
        _update_task(
            task_id, status="completed", downloaded_bytes=copied,
            total_bytes=total or copied, progress=100.0, finished_at=_utc_now_iso(),
        )
    except Exception as exc:
        part_file.unlink(missing_ok=True)
        _update_task(task_id, status="failed", error=str(exc)[:400], finished_at=_utc_now_iso())
def _output_roots(content_outputs_dir: Path | None = None) -> list[tuple[str, Path]]:
    candidates = [
        ("comfy_output", _comfy_root() / "output"),
        ("outputs", content_outputs_dir or Path("/content/outputs")),
    ]
    roots: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for name, path in candidates:
        if not path.is_dir():
            continue
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved not in seen:
            seen.add(resolved)
            roots.append((name, path))
    return roots
def _resolve_safe_output_path(
    raw_path: str, content_outputs_dir: Path | None = None
) -> Path | None:
    cleaned = str(raw_path or "").strip()
    if not cleaned or cleaned.startswith("/") or "\\" in cleaned or ".." in cleaned.split("/"):
        return None
    if "/" not in cleaned:
        return None
    root_name, rel = cleaned.split("/", 1)
    if not rel or rel.startswith("/") or any(seg in {"", ".", ".."} for seg in rel.split("/")):
        return None
    for name, root in _output_roots(content_outputs_dir):
        if name != root_name:
            continue
        try:
            base = root.resolve()
            cand = (base / rel).resolve()
        except OSError:
            return None
        if cand.is_relative_to(base) and cand.is_file() and not cand.name.startswith("."):
            return cand
    return None
def _collect_output_items(
    *, limit: int = 200, min_age_sec: float = 1.5, content_outputs_dir: Path | None = None
) -> list[dict[str, Any]]:
    now, items = time.time(), []
    mydrive = Path("/content/drive/MyDrive")
    for root_name, root in _output_roots(content_outputs_dir):
        try:
            base = root.resolve()
        except OSError:
            continue
        for rdir, dirs, files in os.walk(base, followlinks=False):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for fn in files:
                if fn.startswith(".") or fn.endswith((".tmp", ".part")):
                    continue
                fp = Path(rdir) / fn
                if fp.is_symlink():
                    continue
                try:
                    st = fp.stat()
                except OSError:
                    continue
                if st.st_size <= 0 or (min_age_sec > 0 and (now - st.st_mtime) < min_age_sec):
                    continue
                try:
                    rel_sub = fp.resolve().relative_to(base).as_posix()
                except ValueError:
                    continue
                mime_t, _ = mimetypes.guess_type(fn)
                gdrive_p: str | None = None
                with contextlib.suppress(ValueError, OSError):
                    gdrive_p = f"MyDrive/{fp.resolve().relative_to(mydrive.resolve()).as_posix()}"
                items.append({
                    "rel_path": f"{root_name}/{rel_sub}", "filename": fn,
                    "size_bytes": int(st.st_size), "mtime": float(st.st_mtime),
                    "mime_type": mime_t or "application/octet-stream", "gdrive_path": gdrive_p,
                })
    items.sort(key=lambda x: float(x["mtime"]), reverse=True)
    return items[: max(1, min(500, int(limit)))]
def _resolve_extension_web_dirs() -> int:
    """Resolve symlinks in ComfyUI nodes.EXTENSION_WEB_DIRS so aiohttp web.static serves them."""
    try:
        import nodes  # type: ignore[import-not-found]
    except Exception:
        return 0
    web_dirs = getattr(nodes, "EXTENSION_WEB_DIRS", None)
    if not isinstance(web_dirs, dict):
        return 0
    resolved = 0
    for name, raw_dir in list(web_dirs.items()):
        if not isinstance(raw_dir, str) or not raw_dir:
            continue
        real_dir = os.path.realpath(raw_dir)
        if real_dir != raw_dir and os.path.isdir(real_dir):
            web_dirs[name] = real_dir
            resolved += 1
    return resolved
def _install_extension_web_dir_hook(prompt_server_cls: Any) -> None:
    """Ensure EXTENSION_WEB_DIRS and local SSD model paths are active before PromptServer routes."""
    _resolve_extension_web_dirs()
    _register_local_model_paths()
    orig_add_routes = getattr(prompt_server_cls, "add_routes", None)
    if not callable(orig_add_routes) or id(orig_add_routes) in _WRAPPED_ADD_ROUTES:
        return
    def _wrapped_add_routes(self: Any, *args: Any, **kwargs: Any) -> Any:
        _resolve_extension_web_dirs()
        _register_local_model_paths()
        return orig_add_routes(self, *args, **kwargs)
    _WRAPPED_ADD_ROUTES.add(id(_wrapped_add_routes))
    prompt_server_cls.add_routes = _wrapped_add_routes
def _register_routes() -> None:
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    _install_extension_web_dir_hook(PromptServer)
    prompt_server = getattr(PromptServer, "instance", None)
    if prompt_server is None or getattr(prompt_server, "routes", None) is None:
        return
    routes = prompt_server.routes
    def _err(msg: str, status: int = 400) -> Any:
        return web.json_response({"error": msg}, status=status)
    @routes.get("/cms_internal/telemetry")
    async def cms_telemetry(_request: Any) -> Any:
        ru, rt = _read_ram_metrics()
        cpu, cores = _read_cpu_metrics()
        qr, qp = _read_queue_counts(prompt_server)
        return web.json_response({
            **_read_gpu_metrics(), "ram_used_gb": ru, "ram_total_gb": rt, "cpu_util_pct": cpu,
            "cpu_cores": cores, **_read_disk_metrics(), "queue_running": qr,
            "queue_pending": qp, "source": "bridge", "collected_at": _utc_now_iso()})
    @routes.get("/cms_internal/models/list")
    async def cms_models_list(_request: Any) -> Any:
        d = _read_disk_metrics()
        with _TASKS_LOCK:
            tasks = sorted(
                _DOWNLOAD_TASKS.values(), key=lambda t: str(t.get("started_at") or ""), reverse=True
            )
        gds = _load_gdrive_sync_mod()
        drive_sync_active = bool(gds is not None and gds.is_drive_sync_active())
        return web.json_response({
            "folders": _collect_installed_folders(),
            "models_on_gdrive": _is_gdrive_path(_models_root()) or drive_sync_active,
            "disk_free_gb": d.get("disk_free_gb"),
            "models_disk_gb": d.get("models_disk_gb"),
            "downloads": tasks[:30],
        })
    @routes.post("/cms_internal/models/stage-local")
    async def cms_models_stage_local(request: Any) -> Any:
        try:
            body = await request.json()
        except Exception:
            return _err("Invalid JSON body")
        if not isinstance(body, dict):
            return _err("JSON object expected")
        tsub = str(body.get("target_subdir") or "").strip()
        fn = str(body.get("filename") or "").strip()
        if tsub not in _ALLOWED_SUBDIRS:
            return _err(f"Invalid target_subdir: {tsub}")
        if not fn or "/" in fn or "\\" in fn or ".." in fn:
            return _err(f"Invalid filename: {fn}")
        src_file = _models_root() / tsub / fn
        gdrive_relpath: str | None = None
        src_size = 0
        if src_file.is_file():
            try:
                src_size = int(src_file.stat().st_size)
            except OSError:
                src_size = 0
        else:
            gds = _load_gdrive_sync_mod()
            sync_cfg = gds.load_sync_config() if gds is not None else None
            found = (
                gds.find_comfy_model_on_drive(sync_cfg, tsub, fn)
                if (gds is not None and sync_cfg is not None)
                else None
            )
            if found is None:
                return _err(f"Source model not found: models/{tsub}/{fn}", 404)
            gdrive_relpath, src_size = found
        lroot = _local_models_root()
        lroot.mkdir(parents=True, exist_ok=True)
        try:
            free_bytes = shutil.disk_usage(str(lroot)).free
            if src_size > 0 and free_bytes < src_size + 512 * 1024 * 1024:
                return _err("Insufficient local SSD space on Colab instance", 400)
        except OSError:
            pass
        with _TASKS_LOCK:
            for existing in _DOWNLOAD_TASKS.values():
                if (
                    existing.get("source") == "gdrive_stage"
                    and existing.get("status") in {"queued", "downloading"}
                    and existing.get("target_subdir") == tsub
                    and str(existing.get("filename") or "").lower() == fn.lower()
                ):
                    return web.json_response(dict(existing), status=202)
            task_id = f"stg_{uuid.uuid4().hex[:10]}"
            record = {
                "task_id": task_id, "filename": fn, "target_subdir": tsub,
                "source": "gdrive_stage", "status": "queued",
                "downloaded_bytes": 0, "total_bytes": src_size or None, "progress": 0.0,
                "error": None, "started_at": _utc_now_iso(), "finished_at": None,
            }
            _DOWNLOAD_TASKS[task_id] = record
            snapshot = dict(record)
        threading.Thread(
            target=_run_stage_local_worker,
            args=(task_id, tsub, fn),
            kwargs={"gdrive_relpath": gdrive_relpath, "remote_size": src_size},
            daemon=True,
        ).start()
        return web.json_response(snapshot, status=202)
    @routes.get("/cms_internal/gdrive/sync-status")
    async def cms_gdrive_sync_status(_request: Any) -> Any:
        gds = _load_gdrive_sync_mod()
        if gds is None:
            has_native = await asyncio.to_thread(os.path.isdir, "/content/drive/MyDrive")
            return web.json_response({
                "mode": "colab_native" if has_native else "disabled",
                "active": has_native,
                "pending_model_backups": 0,
                "completed_model_backups": 0,
            })
        return web.json_response(await asyncio.to_thread(gds.read_sync_status))
    @routes.post("/cms_internal/gdrive/flush")
    async def cms_gdrive_flush(request: Any) -> Any:
        body: dict[str, Any] = {}
        with contextlib.suppress(Exception):
            parsed = await request.json()
            if isinstance(parsed, dict):
                body = parsed
        gds = _load_gdrive_sync_mod()
        if gds is None:
            return web.json_response({"mode": "disabled", "synced": False, "synced_dirs": []})
        cfg = await asyncio.to_thread(gds.load_sync_config)
        if cfg is None:
            has_native = await asyncio.to_thread(os.path.isdir, "/content/drive/MyDrive")
            return web.json_response({
                "mode": "colab_native" if has_native else "disabled",
                "synced": has_native,
                "synced_dirs": [],
                "pending_model_backups": 0,
                "completed_model_backups": 0,
                "synced_at": _utc_now_iso(),
            })
        # Optional explicit local model archive request -> enqueue into organized folder
        arch = body.get("archive_model")
        if isinstance(arch, dict):
            a_sub = str(arch.get("target_subdir") or "").strip()
            a_fn = str(arch.get("filename") or "").strip()
            a_repo = str(arch.get("repo_id") or "").strip() or None
            if a_sub in _ALLOWED_SUBDIRS and a_fn and "/" not in a_fn and ".." not in a_fn:
                cand = _local_models_root() / a_sub / a_fn
                if not cand.is_file():
                    cand = _models_root() / a_sub / a_fn
                if cand.is_file():
                    gds.enqueue_comfy_model_backup(cand, a_sub, a_fn, repo_id=a_repo)
        include_models = bool(body.get("include_models", False))
        timeout_sec = max(5.0, min(120.0, float(body.get("timeout_sec") or 25.0)))

        def _do_flush() -> dict[str, Any]:
            if hasattr(gds, "flush_drive_sync"):
                return dict(
                    gds.flush_drive_sync(
                        cfg,
                        comfy_dir=_comfy_root(),
                        include_models=include_models,
                        timeout_sec=timeout_sec,
                    )
                )
            t0 = time.monotonic()
            res = gds.push_hot_dirs(
                cfg,
                comfy_dir=_comfy_root(),
                include_custom_nodes_snapshot=True,
                min_age_sec=0,
                timeout_sec=timeout_sec,
            )
            completed_now = 0
            qdir = gds._backup_queue_dir()
            if include_models and qdir.is_dir():
                for tf in sorted(qdir.glob("bk_*.json")):
                    rem = timeout_sec - (time.monotonic() - t0)
                    if rem <= 3.0:
                        break
                    bres = gds.process_backup_task(cfg, tf, timeout_sec=rem)
                    if bres.get("status") in {"completed", "skipped_exists"}:
                        completed_now += 1
            st = gds.read_sync_status()
            return {
                "mode": str(cfg.get("mode") or "gdrive_api"),
                "synced": not bool(res.get("errors")),
                "gdrive_folder": cfg.get("gdrive_folder"),
                "synced_dirs": list(res.get("synced_dirs") or []),
                "errors": list(res.get("errors") or []),
                "pending_model_backups": int(st.get("pending_model_backups") or 0),
                "completed_model_backups": int(st.get("completed_model_backups") or 0)
                + completed_now,
                "synced_at": res.get("synced_at") or _utc_now_iso(),
            }

        out = await asyncio.to_thread(_do_flush)
        return web.json_response(out)
    @routes.post("/cms_internal/models/download")
    async def cms_models_download(request: Any) -> Any:
        try:
            body = await request.json()
        except Exception:
            return _err("Invalid JSON body")
        if not isinstance(body, dict):
            return _err("JSON object expected")
        tsub = str(body.get("target_subdir") or "").strip()
        fn = str(body.get("filename") or "").strip()
        repo_id = str(body.get("repo_id") or "").strip() or None
        repo_fn = str(body.get("repo_filename") or "").strip() or None
        url = str(body.get("url") or "").strip() or None
        err = None
        if tsub not in _ALLOWED_SUBDIRS:
            err = f"Invalid target_subdir: {tsub}"
        elif not fn or "/" in fn or "\\" in fn or ".." in fn:
            err = f"Invalid filename: {fn}"
        elif repo_id and ("/" not in repo_id or ".." in repo_id or "\\" in repo_id):
            err = f"Invalid repo_id: {repo_id}"
        elif repo_fn and (repo_fn.startswith(("/", "\\")) or ".." in repo_fn or "\\" in repo_fn):
            err = f"Invalid repo_filename: {repo_fn}"
        elif not repo_id and not url:
            err = "Either repo_id or url is required"
        if err:
            return _err(err)
        if url:
            try:
                url, _, _, _ = validate_and_resolve_public_url_candidates(url)
            except ValueError as exc:
                return _err(str(exc))
        dest_dir = _models_root() / tsub
        expected_bytes = 0
        with contextlib.suppress(TypeError, ValueError):
            expected_bytes = max(
                0, int(body.get("expected_bytes") or body.get("size_bytes") or 0)
            )
        ok_space, free_bytes, needed_bytes = _check_download_disk_space(dest_dir, expected_bytes)
        if not ok_space:
            free_mb = free_bytes // (1024 * 1024)
            need_mb = needed_bytes // (1024 * 1024)
            return _err(
                f"Insufficient local SSD space on Colab instance "
                f"({free_mb} MiB free < {need_mb} MiB required)",
                507,
            )
        task_id = f"dl_{uuid.uuid4().hex[:10]}"
        record = {
            "task_id": task_id, "filename": fn, "target_subdir": tsub,
            "source": "huggingface" if repo_id else "url", "status": "queued",
            "downloaded_bytes": 0, "total_bytes": None, "progress": 0.0,
            "error": None, "started_at": _utc_now_iso(), "finished_at": None}
        with _TASKS_LOCK:
            _DOWNLOAD_TASKS[task_id] = record
            snapshot = dict(record)
        args = (task_id, tsub, fn, repo_id, repo_fn, url)
        threading.Thread(target=_run_download_worker, args=args, daemon=True).start()
        return web.json_response(snapshot, status=202)
    @routes.get("/cms_internal/models/downloads/{task_id}")
    async def cms_models_download_status(request: Any) -> Any:
        task_id = str(request.match_info.get("task_id") or "")
        with _TASKS_LOCK:
            snapshot = dict(_DOWNLOAD_TASKS[task_id]) if task_id in _DOWNLOAD_TASKS else None
        return web.json_response(snapshot) if snapshot else _err("Download task not found", 404)
    @routes.get("/cms_internal/outputs/list")
    async def cms_outputs_list(request: Any) -> Any:
        try:
            lim = int(request.query.get("limit", "200"))
        except ValueError:
            lim = 200
        return web.json_response({
            "items": _collect_output_items(limit=lim),
            "roots": [name for name, _ in _output_roots()],
        })
    @routes.get("/cms_internal/outputs/file")
    async def cms_outputs_file(request: Any) -> Any:
        fp = _resolve_safe_output_path(str(request.query.get("path") or ""))
        if fp is None:
            return _err("Output file not found or invalid path", 404)
        mime_t, _ = mimetypes.guess_type(fp.name)
        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": mime_t or "application/octet-stream",
                "Content-Length": str(fp.stat().st_size),
            },
        )
        await resp.prepare(request)
        with fp.open("rb") as f:
            while chunk := f.read(65536):
                await resp.write(chunk)
        await resp.write_eof()
        return resp
    _ROUTES_REGISTERED = True
_register_routes()
