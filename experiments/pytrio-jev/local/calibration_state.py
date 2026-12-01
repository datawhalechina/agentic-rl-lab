import hashlib
import json
import math
from pathlib import Path


def weight_digest(directory: Path, adapter: bool = False) -> str:
    """按文件名与内容计算模型摘要；只包含配置和推理权重，不包含优化器。"""
    patterns = ("adapter_config.json", "adapter_model.*") if adapter else (
        "config.json", "*.safetensors", "pytorch_model*.bin", "*.index.json"
    )
    files = sorted({p for pattern in patterns for p in directory.glob(pattern) if p.is_file()})
    if not files or not any(p.suffix in {".safetensors", ".bin"} for p in files):
        raise ValueError(f"缺少模型权重：{directory}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode() + b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def model_identity(base_model: str, revision: str | None, weights: str | None) -> dict:
    """返回固定版本或本地权重摘要，以及可选 adapter 内容摘要，允许目录迁移。"""
    base = Path(base_model)
    if base.is_dir():
        identity = {"base_sha256": weight_digest(base)}
    else:
        if not revision:
            raise ValueError("远端基座必须解析到固定 revision")
        identity = {"base_model": base_model, "revision": revision}
    identity["adapter_sha256"] = weight_digest(Path(weights), adapter=True) if weights else None
    return identity


def read_calibration(path: Path) -> dict:
    """读取本地校准 JSON；结构或温度无效时在加载模型前失败。"""
    state = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(state, dict) or type(state.get("format_version")) is not int
            or state["format_version"] != 1):
        raise ValueError("校准文件必须使用 format_version=1 的对象结构")
    temperature = state.get("temperature")
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("校准 temperature 必须是有限正数")
    identity = state.get("model_identity")
    if not isinstance(identity, dict) or "adapter_sha256" not in identity:
        raise ValueError("校准文件缺少 model_identity")
    base_keys = {"base_sha256", "adapter_sha256"}
    remote_keys = {"base_model", "revision", "adapter_sha256"}
    if set(identity) not in (base_keys, remote_keys):
        raise ValueError("校准文件的模型身份结构无效")
    for key, value in identity.items():
        if key == "adapter_sha256" and value is None:
            continue
        if not isinstance(value, str) or not value:
            raise ValueError(f"校准文件的模型身份字段无效：{key}")
        if key.endswith("sha256") and (len(value) != 64 or any(c not in "0123456789abcdef" for c in value)):
            raise ValueError(f"校准文件的内容摘要无效：{key}")
    return state


def checked_temperature(state: dict, identity: dict) -> float:
    """核对完整基座版本和 adapter 内容身份，匹配后返回标量温度。"""
    if state["model_identity"] != identity:
        raise ValueError("校准文件的模型身份与当前基座或 adapter 不一致")
    return float(state["temperature"])
