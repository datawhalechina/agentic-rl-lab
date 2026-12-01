import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from transformers import AutoConfig
from transformers.utils.hub import cached_file, extract_commit_hash


def resolve_revision(model: str, revision: str | None) -> str | None:
    """从真实配置及 Hub 缓存解析版本，保留离线缓存读取能力。"""
    config = AutoConfig.from_pretrained(model, revision=revision)
    commit = getattr(config, "_commit_hash", None)
    if commit is None:
        commit = extract_commit_hash(cached_file(model, "config.json", revision=revision), None)
    if Path(model).is_dir():
        directory = Path(model).resolve()
        stored = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        commit = commit or stored.get("_commit_hash")
        if directory.parent.name == "snapshots" and len(directory.name) == 40:
            commit = directory.name
        if revision is not None and revision != commit:
            origin = stored.get("_name_or_path")
            if not origin or Path(origin).is_dir() or not commit:
                raise ValueError("本地配置不能核对请求的 revision")
            resolved = AutoConfig.from_pretrained(origin, revision=revision)
            resolved_commit = getattr(resolved, "_commit_hash", None)
            if resolved_commit is None:
                resolved_commit = extract_commit_hash(
                    cached_file(origin, "config.json", revision=revision), None
                )
            if resolved_commit != commit:
                raise ValueError("本地配置与请求的 revision 不一致")
        return commit
    if not commit:
        raise ValueError("Hub 配置缺少解析后的 commit")
    return commit


def evaluation_identity(args: argparse.Namespace) -> dict[str, Any]:
    """记录实际加载来源；本地只读 config 和文件元信息，不扫描权重字节。"""
    source = args.base_model
    revision = args.revision
    if args.model_path:
        adapter = Path(args.model_path) / "adapter_config.json"
        if adapter.is_file():
            config = json.loads(adapter.read_text(encoding="utf-8"))
            source = config["base_model_name_or_path"]
            revision = revision if revision is not None else config.get("revision")
        else:
            source = args.model_path
    if not Path(source).is_dir():
        commit = resolve_revision(source, revision)
        args.revision = commit
        return {"kind": "hub", "model": source, "commit": commit}
    directory = Path(source).resolve()
    config_bytes = (directory / "config.json").read_bytes()
    weights = sorted(
        {*directory.glob("model*.safetensors"), *directory.glob("pytorch_model*.bin"),
         *directory.glob("*.index.json")}
    )
    if not weights:
        raise ValueError(f"本地基座缺少完整模型权重: {directory}")
    return {
        "kind": "local",
        "model": str(directory),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "files": [[path.name, path.stat().st_size, path.stat().st_mtime_ns]
                  for path in weights],
    }


def check_base_identity(base: dict[str, Any], trained: dict[str, Any]) -> None:
    """只比较可核对的实际来源；不能从本地导出恢复 Hub 来源时明确拒绝。"""
    identities = [item.get("base_source_identity") for item in (base, trained)]
    for identity in identities:
        if not isinstance(identity, dict) or not identity.get("model"):
            raise ValueError("结果缺少实际基座来源，请用当前入口重新评测")
        if identity.get("kind") == "hub":
            commit = identity.get("commit")
            if not isinstance(commit, str) or len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
                raise ValueError("Hub 基座缺少解析后的 commit")
        elif identity.get("kind") == "local":
            if not identity.get("config_sha256") or not identity.get("files"):
                raise ValueError("本地基座缺少 config 或权重文件元信息")
        else:
            raise ValueError("未知基座来源")
    if identities[0] != identities[1]:
        raise ValueError(
            "实际基座来源不一致；无法确认 Hub 与本地导出同源时，"
            "请用 checkpoint 实际加载的同一本地基座目录重新进行 Base 评测"
        )
