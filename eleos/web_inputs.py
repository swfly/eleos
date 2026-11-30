"""Read-only inputs for the local console; no contract execution or inference."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_DOCUMENT_BYTES = 512 * 1024


def pick_native_folder(kind: str) -> str | None:
    """Open the host folder picker for a local Web console request.

    Browsers intentionally hide absolute filesystem paths from directory inputs.
    Because Eleos is a local server, Windows can safely use its native dialog and
    return only the selected path to this process. Other platforms retain the
    editable path field and report that native picking is unavailable.
    """
    if os.name != "nt":
        raise ValueError("当前平台没有可用的本地文件夹选择器，请手写路径。")
    titles = {
        "project": "选择 Eleos 工作目录（待优化项目）",
        "kit": "选择 Eleos 优化包目录",
    }
    if kind not in titles:
        raise ValueError("未知的文件夹选择类型。")
    script = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "[System.Windows.Forms.Application]::EnableVisualStyles(); "
        "$dialog = New-Object System.Windows.Forms.FolderBrowserDialog; "
        f"$dialog.Description = {titles[kind]!r}; "
        "$dialog.ShowNewFolderButton = $false; "
        "if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) "
        "{ [Console]::Out.Write($dialog.SelectedPath) }"
    )
    powershell = r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
    try:
        result = subprocess.run(
            [powershell, "-NoProfile", "-STA", "-WindowStyle", "Hidden", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError("无法打开系统文件夹选择器。") from error
    if result.returncode != 0:
        raise ValueError("系统文件夹选择器启动失败。")
    selected = result.stdout.strip()
    return selected or None


def load_baseline_kit(raw_path: str) -> dict:
    """Read a skill handoff in place, preserving paths and all command semantics.

    Existing skill manifests are free-form JSON. Their contents are evidence for
    Init, never an executable SessionContract supplied by this importer.
    """
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("请填写优化包目录、manifest.json 或初始化说明文件的路径。")
    path = Path(raw_path.strip()).expanduser().resolve()
    if path.is_dir():
        path = path / "manifest.json"
    if path.suffix.lower() not in {".json", ".md", ".txt"}:
        raise ValueError("请选择已解压的优化包目录、JSON 清单或 Markdown / TXT 初始化说明。")
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_DOCUMENT_BYTES + 1)
    except OSError as error:
        raise ValueError("无法读取优化包，请检查路径和文件权限。") from error
    if len(raw) > MAX_DOCUMENT_BYTES:
        raise ValueError("优化包清单或说明不能超过 512 KiB；大型数据请通过清单引用。")
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("优化包清单或说明必须使用 UTF-8 编码。") from error
    if not content.strip():
        raise ValueError("优化包文件为空。")
    metadata = {}
    if path.suffix.lower() == ".json":
        try:
            metadata = json.loads(content)
        except ValueError as error:
            raise ValueError("优化包清单不是有效 JSON。") from error
        if not isinstance(metadata, dict):
            raise ValueError("优化包清单必须是 JSON 对象。")
    # These fields are optional display hints, not schema requirements or policy.
    project_hint = metadata.get("project_root")
    if isinstance(project_hint, str) and project_hint.strip():
        project_path = Path(project_hint).expanduser()
        if not project_path.is_absolute():
            project_path = path.parent / project_path
        project_hint = str(project_path.resolve())
    else:
        project_hint = ""
    digest = hashlib.sha256(raw).hexdigest()
    handoff = ""
    if metadata.get("handoff_file"):
        if not isinstance(metadata["handoff_file"], str):
            raise ValueError("handoff_file 必须是文件路径。")
        handoff_path = (path.parent / metadata["handoff_file"]).resolve()
        try:
            handoff_path.relative_to(path.parent)
        except ValueError:
            raise ValueError("初始化说明 handoff_file 必须位于优化包目录内。") from None
        try:
            with handoff_path.open("rb") as handle:
                handoff_raw = handle.read(MAX_DOCUMENT_BYTES + 1)
            if len(raw) + len(handoff_raw) > MAX_DOCUMENT_BYTES:
                raise ValueError("清单和初始化说明合计不能超过 512 KiB。")
            handoff = f"\n\nInitialization handoff from {handoff_path}:\n" + handoff_raw.decode("utf-8-sig")
        except (OSError, UnicodeDecodeError) as error:
            raise ValueError("无法读取 handoff_file 指定的 UTF-8 初始化说明。") from error
    context = (
        f"User-selected Baseline Kit source: {path}\n"
        f"SHA-256 of imported document: {digest}\n"
        f"Resolve document-relative references against: {path.parent}\n"
        "Preserve the kit's goal, workload scope, exact command entries, oracle, "
        "integrity validation and protected artifact locations. Inspect referenced "
        "files in place. Do not copy protected acceptance files into the project. "
        "Import only establishes readability, not trust or readiness. Verify the "
        "evidence and commands using Init tools, then submit an LLM-authored contract "
        "for automatic preflight. Never substitute a default optimization objective "
        "for a repair goal. If the kit lacks a goal or measurable objective, ask.\n\n"
        + content + handoff
    )
    return {
        "path": str(path), "sha256": digest, "project_dir": project_hint,
        "goal": metadata.get("goal") if isinstance(metadata.get("goal"), str) else "",
        "status": metadata.get("status") if isinstance(metadata.get("status"), str) else "",
        "limitations": json.dumps(metadata.get("unresolved_limitations"), ensure_ascii=False) if metadata.get("unresolved_limitations") else "",
        "context": context,
    }


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def available_models(api_base: str, api_key: str) -> list[str]:
    """Query an OpenAI-compatible model list without persisting credentials."""
    base = api_base.strip().rstrip("/")
    parsed = urlsplit(base)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("API 地址应为 http(s) 地址，例如 https://api.openai.com/v1。")
    if "\n" in api_key or "\r" in api_key:
        raise ValueError("API key 不能包含换行。")
    request = Request(base + "/models", headers={
        "Accept": "application/json",
        **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
    })
    try:
        with build_opener(_NoRedirect()).open(request, timeout=15) as response:
            raw = response.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError("模型列表响应过大。")
        payload = json.loads(raw)
    except HTTPError as error:
        # Provider error bodies/URLs may echo credentials; never return them.
        raise ValueError(f"获取模型失败（HTTP {error.code}），请检查 API 地址和 key。") from None
    except (URLError, TimeoutError, OSError):
        raise ValueError("无法连接模型服务或请求超时，请检查 API 地址和网络。") from None
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("服务返回的不是有效 JSON 模型列表。") from None
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("服务未返回兼容的模型列表（data 数组）。可手动填写模型名。")
    return sorted({row["id"] for row in rows if isinstance(row, dict)
                   and isinstance(row.get("id"), str) and row["id"].strip()})
