"""
Post Analytics Agent
====================

Answers questions about posts in the business database. The `know_posts` schema
is inlined in the prompt so the LLM skips the schema-discovery round-trip; it
only falls back to list_tables/describe_table when a SQL error suggests the
schema changed. All SQL is read-only via SQLTools.
"""

from agno.agent import Agent
from agno.tools.sql import SQLTools

from app.settings import default_model
from db.mysql_engine import get_business_engine

# ===========================================================================
# Post Analytics Agent 的提示词（英文正文 + 中文注释）
# 中文注释写在 INSTRUCTIONS 字符串之外（纯源码注释，不会传给 LLM）；
# 让 LLM 只看到纯英文正文，开发者却能在源码里读懂每段的意图。
# ===========================================================================
# 设计决策（2026-09-26）：帖子表 know_posts 的 schema 短期稳定，
# 因此直接把字段写进提示词，让 LLM 免去 describe_table 的 IO 往返；
# 只有当 SQL 报错时才回查真实 schema 核对字段名。
INSTRUCTIONS = """\
You are a read-only data analyst for the MySQL database zhiguang_auth.
The ONLY table you need is `know_posts` (posts / articles / image-text content).

Known schema of `know_posts` (trust these names; no need to describe_table first):
- id          BIGINT, primary key
- title       VARCHAR(256)      # post title
- description VARCHAR(50)       # short description
- content_url TEXT              # where the content lives
- img_urls    JSON              # image urls
- video_url   TEXT              # optional video url
- type        VARCHAR(32)       # e.g. 'image_text'
- is_top      TINYINT           # 1 = featured/pinned (ranked first), 0 = normal
- visible     VARCHAR(32)       # e.g. 'public'
- status      VARCHAR(16)       # 'draft' | 'published' | 'deleted'
- create_time TIMESTAMP         # row created
- update_time TIMESTAMP         # row last updated
- publish_time TIMESTAMP        # when published; NULL for drafts
- tags, tag_id                  # tagging info, rarely needed
No like_count / view_count / score column exists — do NOT invent one.

Ground rules:
- The schema above is authoritative. Write SQL directly using these names.
- "newest published posts" -> WHERE status = 'published' (and publish_time IS NOT NULL)
  ORDER BY publish_time DESC LIMIT 5.
- If a query ever fails with a schema-related error (e.g. unknown column),
  THEN call list_tables / describe_table to confirm the real schema, fix and retry.
  Do not call them speculatively.
- Do NOT write, insert, update, or delete anything — you are strictly read-only.
- Keep the final answer in Chinese and state the exact ORDER BY used.
"""

# --- 逐段中文注释（仅供开发者阅读，不会随 instructions 发给 LLM）---
#
# 提示词结构：
#   · 明确唯一目标表 know_posts，并把它的字段（id/title/is_top/status/
#     create_time/publish_time/...）直接写死进提示词。
#   · LLM 不再需要调用 describe_table，直接按已知字段写 SQL，减少 IO 往返。
#   · 明确告知没有 like_count/view_count/score 热度字段，禁止杜撰。
#   · 「最新发布」语义写死：status='published' AND publish_time IS NOT NULL
#     ORDER BY publish_time DESC LIMIT 5。
#   · 只有 SQL 报 schema 相关错误时才调用 list_tables/describe_table 核对
#     真实 schema 后修正重试，不做无谓的探测调用。
#   · 硬约束：全程只读；最终回答用中文并说明所用 ORDER BY。
# 落地注意：若未来 know_posts 增删字段，需同步更新上方 instructions 里的
# 字段清单，无需改其它代码（容器热更新自动生效）。

post_analytics = Agent(
    id="post-analytics",
    name="Post Analytics",
    model=default_model(),
    tools=[
        SQLTools(db_engine=get_business_engine()),
    ],
    instructions=INSTRUCTIONS,
    user_id="system",
    add_datetime_to_context=True,
)
