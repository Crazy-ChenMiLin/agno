"""
AgentOS Entrypoint
==================
"""

from os import getenv
from pathlib import Path

from agno.job_queue import QueueConfig
from agno.os import AgentOS, CompanyConfig, OSManager
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from agents.analytics import post_analytics
from agents.sql_reviewer import sql_reviewer
from agents.zhiguang import zhiguang_agent

# from agents.engineers import create_claude_engineer
# from agents.engineers import create_codex_engineer
from app.company import products
from app.interfaces import attach_interfaces, mcp_auth
from app.registry import registry, shared_knowledge, shared_learning
from app.settings import manager_model
from db import get_postgres_db
from workflows.resume import resume_workflow

runtime_env = getenv("RUNTIME_ENV", "prd")
agentos_url = getenv("AGENTOS_URL", "http://127.0.0.1:8000")
agentos_root = Path(__file__).resolve().parent.parent
db = get_postgres_db()

agent_os = AgentOS(
    db=db,
    mcp=True,
    tracing=True,
    scheduler=True,
    user_isolation=True,
    user_directory=True,
    scheduler_base_url=agentos_url,
    mcp_auth=mcp_auth(agentos_url),
    authorization=runtime_env != "dev",
    manager=OSManager(
        root=agentos_root,
        model=manager_model(),
        learning=shared_learning,
    ),
    company=CompanyConfig(products=products, model=manager_model()),
    queue=QueueConfig(durable=True, db=db),
    knowledge=[shared_knowledge],
    agents=[
        post_analytics,
        sql_reviewer,
        zhiguang_agent,
        # create_claude_engineer(),
        # create_codex_engineer(),
    ],
    workflows=[
        resume_workflow,
    ],
    registry=registry,
    config=str(agentos_root / "app" / "config.yaml"),
)
attach_interfaces(agent_os)
app = agent_os.get_app()

# 生成产物（fit_report / resume PDF / trace）通过现有 Cloudflare Tunnel 暴露，
# 让聊天里返回的链接可直接点开下载。路径限定在 output/<run_id>/ 内。
OUTPUT_DIR = agentos_root / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/files/{run_id}")
def list_run_files(run_id: str) -> JSONResponse:
    run_dir = (OUTPUT_DIR / run_id).resolve()
    if not str(run_dir).startswith(str(OUTPUT_DIR.resolve())) or not run_dir.is_dir():
        return JSONResponse(status_code=404, content={"error": "run not found"})
    files = [
        {
            "name": path.name,
            "size": path.stat().st_size,
            "url": f"/files/{run_id}/{path.name}",
        }
        for path in sorted(run_dir.iterdir())
        if path.is_file()
    ]
    return JSONResponse(content={"run_id": run_id, "files": files})


app.mount("/files", StaticFiles(directory=str(OUTPUT_DIR)), name="generated-files")

if __name__ == "__main__":
    agent_os.serve(app="app.main:app", host="127.0.0.1", port=8000, reload=False)
