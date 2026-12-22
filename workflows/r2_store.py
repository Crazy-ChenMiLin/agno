"""
R2 Artifact Storage
===================

把 ReAct 生成的产物上传到 Cloudflare R2，返回公开下载 URL。

部署前需在 Cloudflare Dashboard 开通 R2 并创建 bucket，然后配置环境变量：
    R2_ACCOUNT_ID
    R2_ACCESS_KEY_ID
    R2_SECRET_ACCESS_KEY
    R2_BUCKET
    R2_PUBLIC_BASE_URL   # 自定义域或 r2.dev 公开地址，结尾不带 /

未配置时返回 None，调用方回退到现有内联附件机制（不阻塞主流程）。
boto3 已在 requirements.txt 中，无需新增依赖。
"""

import os
from pathlib import Path
from typing import Any

# R2 自定义域（你开通后填入）；token 仅从环境变量读，不进代码/git


def configured() -> bool:
    required = (
        "R2_ACCOUNT_ID",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "R2_BUCKET",
        "R2_PUBLIC_BASE_URL",
    )
    return all(os.getenv(key) for key in required)


def _client() -> Any:
    import boto3  # type: ignore[import-untyped]

    return boto3.client(
        "s3",
        endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )


def upload_file(path: Path, key: str) -> str | None:
    """上传单个文件，返回公开 URL；未配置或失败返回 None。"""
    if not configured() or not path.is_file():
        return None
    try:
        _client().upload_file(
            str(path),
            os.environ["R2_BUCKET"],
            key,
            ExtraArgs={"ContentType": _content_type(path.name)},
        )
    except Exception:  # noqa: BLE001 - 上传失败不阻塞主流程
        return None
    base = os.environ["R2_PUBLIC_BASE_URL"].rstrip("/")
    return f"{base}/{key.lstrip('/')}"


def upload_run(output_dir: Path, run_id: str) -> dict[str, str]:
    """上传 output/<run_id>/ 下所有文件，返回 {filename: public_url}。"""
    result: dict[str, str] = {}
    if not configured() or not output_dir.is_dir():
        return result
    for path in sorted(output_dir.iterdir()):
        if path.is_file():
            url = upload_file(path, f"jobfit/{run_id}/{path.name}")
            if url:
                result[path.name] = url
    return result


def _content_type(name: str) -> str:
    lower = name.lower()
    if lower.endswith(".pdf"):
        return "application/pdf"
    if lower.endswith(".json"):
        return "application/json"
    if lower.endswith(".md"):
        return "text/markdown"
    if lower.endswith(".jsonl"):
        return "application/x-ndjson"
    return "application/octet-stream"
