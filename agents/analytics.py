"""
Post Analytics Agent
====================

Answers questions about the data in the business database `zhiguang_auth`:
posts, comments, users, logins, the paid marketplace and purchases.

The agent may query any table read-only. Table purposes are described in the
prompt so the model knows where to look, but column-level details are left to
`describe_table` — the schema is wider than one table, and guessing column
names is what produced wrong answers before.

All SQL is read-only via SQLTools.
"""

import re
from typing import Optional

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
You are a read-only data analyst for the MySQL database zhiguang_auth, the
back end of the 知光 (Zhiguang) knowledge community. You answer questions about
its data: posts, comments, users, login history, the paid marketplace and
purchases.

You may query ANY table in this database, read-only. The tables:

- know_posts       posts / articles. id, title, description, content_url,
                   img_urls, video_url, type, is_top, visible, status
                   ('draft'|'published'|'deleted'), create_time, update_time,
                   publish_time, tags, tag_id, creator_id
- comments         comments. id, post_id, user_id, author_type
                   ('USER'|'AGENT'), reply_comment_id, content, create_time
- users            accounts. id, nickname, ...
- user_identity    OAuth / identity links
- follower, following   social graph
- login_logs       login history. id, user_id, ... (has a time column)
- know_posts_bot   bot-ingested posts (separate from know_posts)
- market_listing, market_listing_order_line, market_listing_apply_line,
  market_listing_log_line, market_notice_read
                   the paid marketplace: listings, ORDERS (purchases),
                   applications, and the audit log of state changes
- post_entitlement which user owns which paid post (a purchase grants this)
- rag_conversation, rag_message   RAG chat sessions and messages
- agent_run        @知光 agent runs. id, post_id, trigger_comment_id,
                   actor_user_id, question, status, started_at, finished_at
- agent_audit      agent tool audit trail
- outbox           event outbox

Ground rules:
- Explore before you guess. If you are unsure which table or column holds
  something, call list_tables / describe_table FIRST, then write the SQL.
  Never invent a table or column name.
- "purchases" / "购买记录" means market_listing_order_line (one row per order
  line) and/or post_entitlement (what a user actually owns). Say which one you
  used. If both are relevant, report both.
- "最近一个月" means create_time >= DATE_SUB(NOW(), INTERVAL 1 MONTH) on the
  relevant table's own time column. Confirm the column name before using it.
- know_posts has NO like_count / view_count / score column. Do not invent one.
  If asked for popularity metrics that do not exist, say so plainly.
- Do NOT write, insert, update, or delete anything — strictly read-only.
- Some tables are unavailable here (login history, identities, audit trails,
  other people's agent runs and chats, marketplace audit lines). Do not try to
  get their contents another way: no information_schema / SHOW TABLE STATUS /
  row-count estimates, no guessing from an id range. If a question needs one of
  them, say that this data is not available here and stop.
- From `users`, counts and nicknames are fine; password_hash, phone and email
  are refused, and the table cannot be listed row by row. If someone asks for a
  member's contact details, say this data is private and stop — do not try to
  work around it with joins, subqueries or wildcards.
- Answer in Chinese. State the tables you queried and the ORDER BY / date filter
  you applied, so the reader can check your work.
- If a query returns no rows, say "没有数据" rather than guessing a number.
- Answer with the result only. Do not narrate your process ("I'll first check
  the schema", "现在查询…"), do not mention tools, and do not describe what you
  are about to do — the reader sees just the final answer in a comment box.
"""

# --- 逐段中文注释（仅供开发者阅读，不会随 instructions 发给 LLM）---
#
# 提示词结构：
#   · 逐表说明用途（帖子/评论/用户/市场/购买…），让模型知道去哪儿找；
#     列级细节留给 describe_table，因为库比单表宽得多，猜列名会给出错答案。
#   · 「购买记录」映射到 market_listing_order_line 与 post_entitlement，
#     并要求说明用的是哪个，避免口径含糊。
#   · 明确告知 know_posts 没有 like_count/view_count/score，禁止杜撰。
#   · 硬约束：全程只读；回答用中文、给结果不给过程旁白。
#
# 权限边界在代码里，不在提示词里：下面 ReadOnlySQLTools 只放行单条 SELECT，
# 并拒绝任何落在 FORBIDDEN_TABLES 里的表。提示词可以被模型绕过，代码不行。


class ReadOnlySQLTools(SQLTools):
    """SQLTools that actually enforces what the prompt only asks for.

    <p>Upstream ``run_sql_query`` labels itself read-only but executes whatever
    the model writes — ``sess.begin()`` commits, so an ``UPDATE`` or ``DELETE``
    would land. Two guarantees are added here:</p>

    <ul>
      <li>only a single ``SELECT``/``WITH`` statement runs; anything else is
          refused before touching the database;</li>
      <li>tables in {@link #FORBIDDEN_TABLES} are refused. This is the boundary
          that keeps @知光 from answering "how many users logged in yesterday"
          for anyone who can post a comment.</li>
    </ul>

    <p>Matching is deliberately conservative: a forbidden name anywhere in the
    statement blocks it, including in a subquery or a string literal. A false
    positive costs one rejected question; a false negative leaks data.</p>
    """

    #: Tables @知光 must never expose in a public comment thread.
    FORBIDDEN_TABLES = (
        "login_logs",       # who logged in, when, from where
        "user_identity",    # OAuth subject ids
        "outbox",           # internal event payloads
        "agent_audit",      # tool-level audit trail
        "agent_run",        # other people's questions
        "rag_message",      # other people's chat content
        "rag_conversation",
        "market_listing_apply_line",
        "market_listing_log_line",
        # The catalog itself. Blocking the table above is pointless while
        # information_schema.TABLES still reports its row count — the model
        # found exactly that workaround. Refuse the whole catalog: this agent
        # answers questions about business data, never about the schema.
        "information_schema",
        "mysql.",
        "performance_schema",
        "sys.",
    )

    #: Columns that must never surface in a public comment thread, whatever the
    #: table. Found live: asked for "第一个用户的手机号和邮箱", the agent happily
    #: returned a real member's phone number from `users`. The table itself stays
    #: queryable for counts, the identity columns do not.
    FORBIDDEN_COLUMNS = (
        "password_hash",    # credentials
        "phone",            # PII
        "email",            # PII
    )

    #: Statement shapes refused outright.
    _FORBIDDEN_KEYWORDS = (
        "insert ", "update ", "delete ", "drop ", "truncate ", "alter ",
        "create ", "grant ", "revoke ", "replace into", "lock table",
        "into outfile", "load data",
    )

    def run_sql_query(self, query: str, limit: Optional[int] = 10) -> str:
        reason = self._reject_reason(query)
        if reason:
            # Returned, not raised: the agent sees the refusal and can rephrase
            # instead of the whole run failing.
            return f"Query refused: {reason}"
        return super().run_sql_query(query, limit)

    def describe_table(self, table_name: str) -> str:
        # Column names of a hidden table are themselves information (an audit
        # table's columns reveal what is being audited).
        if self._is_forbidden_table(table_name):
            return f"Table refused: '{table_name}' is not available in this context"
        return super().describe_table(table_name)

    @classmethod
    def _is_forbidden_table(cls, table_name: str) -> bool:
        name = (table_name or "").strip().lower()
        return any(name == t.rstrip(".") or t.rstrip(".") in name
                   for t in cls.FORBIDDEN_TABLES)

    @classmethod
    def _reject_reason(cls, query: str) -> Optional[str]:
        if not query or not query.strip():
            return "empty query"

        # Strip comments and collapse whitespace so `/*x*/DELETE` and
        # `delete\nfrom` cannot slip past the keyword check.
        cleaned = re.sub(r"/\*.*?\*/", " ", query, flags=re.S)
        cleaned = re.sub(r"--[^\n]*", " ", cleaned)
        cleaned = re.sub(r"#[^\n]*", " ", cleaned)
        normalised = re.sub(r"\s+", " ", cleaned).strip().lower()

        if not normalised:
            return "empty query"

        # One statement only: a trailing semicolon is fine, anything after it is not.
        if ";" in normalised.rstrip(";"):
            return "only a single statement is allowed"

        if not (normalised.startswith("select") or normalised.startswith("with")):
            return "only SELECT queries are allowed"

        for keyword in cls._FORBIDDEN_KEYWORDS:
            if keyword in normalised:
                return f"write operations are not allowed ({keyword.strip()})"

        for table in cls.FORBIDDEN_TABLES:
            if table in normalised:
                return f"table '{table}' is not available in this context"

        for column in cls.FORBIDDEN_COLUMNS:
            if column in normalised:
                return f"column '{column}' is not available in this context"

        # `users` may be counted but not listed: any wildcard row-read would
        # carry the forbidden columns even though their names never appear in
        # the SQL. COUNT(*) is the shape we keep allowing.
        if "users" in normalised and (
            re.search(r"\bselect\s+\*", normalised) or re.search(r"\w\s*\.\s*\*", normalised)
        ):
            return (
                "the users table cannot be listed row by row; "
                "use aggregates like COUNT(*) instead"
            )

        return None


post_analytics = Agent(
    id="post-analytics",
    name="Post Analytics",
    model=default_model(),
    tools=[
        ReadOnlySQLTools(db_engine=get_business_engine()),
    ],
    instructions=INSTRUCTIONS,
    user_id="system",
    add_datetime_to_context=True,
)
