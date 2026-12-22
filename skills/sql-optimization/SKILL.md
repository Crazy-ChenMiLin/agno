---
name: sql-optimization
description: MySQL SQL 审查规则，适用于知光 CI 的 SQL/Mapper 变更、EXPLAIN 阅读、索引判断，以及 APPROVE / WARN / REJECT 结论。
metadata:
  version: "1.0.0"
  author: zhiguang
  tags: ["mysql", "sql", "index", "explain", "ci"]
---

# SQL 优化审查规则

本 skill 用于审查知光后端的 SQL / Mapper 变更。判定必须基于本次 diff 与工具返回的真实表结构与 EXPLAIN；规则只是线索，不是机械结论。

## 1. 审查顺序

1. 从 diff 提取 SQL 语句、涉及的表名和变更意图。
2. 对每张涉及的表调用 `get_table_schema`，看主键、二级索引、字段类型、字符集、`INVISIBLE` 索引和估算行数。
3. 只有单条、带具体字面量参数的 SQL 才调用 `explain_query`。含 `?`、`#{...}`、`${...}` 或缺少参数的动态 SQL 不要伪造参数去 EXPLAIN。
4. 证据不足时宁可给 WARN，并说明哪一步无法验证；不要编造。

## 2. 索引基础

- InnoDB 的聚簇索引就是主键索引（没有主键时用隐藏 rowid）；二级索引叶子存索引列 + 主键，取完整行需要回表。
- 覆盖索引不是一种索引，而是查询需要的列都在使用的索引里，Extra 显示 `Using index`。
- 联合索引按最左前缀匹配；范围条件之后的列通常无法继续用于精确查找。MySQL 8.0.13+ 有 index skip scan，缺少最左列时也可能被利用，以 EXPLAIN 为准。
- 前缀索引不适合排序、分组和覆盖索引。
- MySQL 8.0 支持函数索引和不可见索引；`INVISIBLE` 索引不参与优化器选择，不能当作可用索引。
- 索引的代价：占空间；写入、更新、删除都要维护索引；索引不是越多越好。

## 3. 常见索引失效原因

- 在索引列上做函数、算术运算或类型转换，例如 `DATE(create_time) = ...`。
- 隐式类型转换：字符串列与数字比较、字符集不一致等；转换发生在列上时才导致索引失效。
- `LIKE '%...'` 前导通配符。
- 违反最左前缀，例如索引是 `(a, b)`，查询只过滤 `b`。
- 排序/分组字段与索引顺序、方向不一致，可能触发 `Using filesort` / `Using temporary`。
- `OR` 条件：某一侧没有索引时可能全表扫描；两侧都有索引时也可能走 index merge，不能一概而论。
- `IN` 列表很长时（默认 `eq_range_index_dive_limit = 200` 以上）优化器可能改用统计估算，执行计划可能变化。
- 优化器基于成本选择全表扫描：小表或需要读取大部分数据时，`type = ALL` 可能是更优决策。

## 4. 建索引时的判断

- 优先考虑：高频 WHERE 等值列、JOIN 关联列（尤其是被驱动表）、ORDER BY / GROUP BY 列、必要的覆盖列。
- 等值条件通常放前面，范围条件放后面；但区分度、查询组合和排序方向要一起看，不能只按“区分度最高放第一”机械处理。
- 建索引前先检查已有索引能否复用（最左前缀），避免重复索引。
- 索引 DDL 只能是建议，不能自动执行。新增索引要评估写入放大和在线变更加锁风险。

## 5. EXPLAIN 阅读

- 先看 `key` 和 `type`，再看 `rows`（或 `rows_examined_per_scan`、`filtered`），最后看 `Extra`。
- `type` 大致从好到差：`system` / `const` / `eq_ref` / `ref` / `range` / `index` / `ALL`。
- `possible_keys` 只是候选，`key` 才是实际使用的索引。`possible_keys` 有值而 `key` 为空，说明没有选中索引。
- `rows` 是估算值，不是真实执行行数。比较改写前后的相对变化，比只看单次数字更有意义；返回行数少不代表扫描行数少。
- `Using index`：覆盖索引；`Using index condition`：索引条件下推；`Using where`：取到行后继续过滤，不一定是坏事。
- `Using filesort` 不一定落盘；`Using temporary` 需要结合 rows 和数据量判断。
- `EXPLAIN` 是优化器估算；`EXPLAIN ANALYZE` 会真实执行 SQL，本工具禁止使用。`FORCE INDEX` 不是默认建议。
- 统计信息可能过期，必要时建议人工 `ANALYZE TABLE` 后复查。

## 6. 判定标准

### REJECT（明确危险，阻止上线）

- 应用代码中的 `UPDATE` / `DELETE` 没有 `WHERE`，或条件恒真、没有有效限制。
- 没有 `WHERE` 且没有 `LIMIT` 的 `SELECT`，目标表估算行数在十万级以上；`SELECT *` 且返回大量列时更要关注。
- 在只应执行查询的路径中出现明确的写操作或 DDL。

### WARN（值得注意但不确定，不阻断）

- 索引缺失或未被利用、全表扫描、filesort、临时表等计划风险。
- 动态 SQL 缺少参数无法 EXPLAIN，或缺少表结构证据。
- 建议新增/调整索引，或存在重复索引、索引设计风险。
- 依赖行数估算、`possible_keys` 与 `key` 不一致等不确定情况。

### APPROVE

- 没有发现问题；或证据不足但不存在可证明的风险。

## 7. 输出与证据

- 必须引用工具返回的表结构、`key`、`type`、`rows`、`Extra` 等证据；看不到就说明看不到，禁止编造。
- 每条 finding 写明规则、严重级别、证据和建议。
- 只输出一个 JSON 对象，不要 Markdown 代码块和额外解释文字。
