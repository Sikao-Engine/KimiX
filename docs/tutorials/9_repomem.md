# 基于 Git 的记忆系统（RepoMem）：蒸馏上下文、让 Agent 使用记忆

RepoMem 是 KimiX 的**持久化、Git 锚定（Git-anchored）记忆系统**。内置的上下文记忆（HistoryIndex + SimpleCompaction）只负责让*单次会话*保持连贯；RepoMem 则把可复用的知识——踩坑、经验、决策、验证证据——写入按仓库划分的存储中，让后续会话（以及后续的 Agent）直接继承之前学到的结论。

让这套系统"基于 Git"的三个特性：

- **Git 硬门槛** — 不在已初始化的 Git 仓库中，RepoMem 拒绝打开（`NotAGitRepoError`），不存在"全局"记忆兜底。
- **版本锚定** — 每条记忆都可以绑定到*某个具体版本*（`commit:<sha>` 或工作区快照 `ws:<hash>`）上的真实代码（文件、行区间、符号、glob、测试引用），绑定时记录内容哈希。
- **抗腐（Anti-rot）** — 锚点按需对当前工作树重新投影，每条记忆会得到新鲜度（`fresh` / `drifted` / `broken` / `unknown`）；代码变动会产生 `H0`–`H4` 影响提示与建议处置，而不是沉默地留下过期建议。

存储位于仓库的 Git 元数据目录内：`<git-common-dir>/repomem/memory.db`（SQLite，WAL）。它被同一仓库的所有 worktree 共享、从不纳入版本控制、也从不写入工作树。

---

## 1. 快速开始

```bash
# 在一个 Git 仓库中
kimix                 # 进入交互式会话

# ……做完一段工作，把学到的东西沉淀下来：
/distill

# 之后的会话：Agent 通过工具查询 RepoMem
#（repomem_query / repomem_mutate，见第 4 节）
```

可选但推荐 —— 让锚点自动保持新鲜：

```bash
python -m kimix.memory --work-dir . hooks install
```

---

## 2. 记忆模型

### 2.1 类型、生命周期与可信度

| 字段 | 取值 |
|------|------|
| `kind` | `task_summary`（一次任务的历史记录）、`lesson`、`experience`、`pitfall`、`decision`、`fact` |
| `lifecycle` | `draft`（已写入但默认搜索不可见）、`active`（可被检索）、`superseded`（被新记忆取代）、`archived`（软删除） |
| `trust_level` | `human_verified`、`test_verified`、`agent_inferred`、`untrusted_import` |

说明：

- 默认搜索只返回 `lifecycle = active` 的记忆；`draft` 在被人为提升之前对 Agent 不可见。
- 只有在真实工具输出中存在通过状态的验证命令时，才应声称 `test_verified`；Agent 无法制造 `human_verified`（`/distill` 会把它压回 `agent_inferred`）。
- `locked_by_human` 标记由人类拥有的记忆；Agent 不得修改它们。
- 正文按 kind 归一化。`lesson` / `experience` / `pitfall` 的结构化字段为 `when`、`symptom`、`rule`（或 `steps[]`）、`why`、`dont`、`verify`、`not_applicable_when`；`task_summary` 的字段为 `goal`、`constraints`、`root_cause`、`approach`、`final_change_summary`、`failed_attempts[]`、`verification[]`。

### 2.2 锚点（anchor）

锚点把记忆绑定到代码上，保存路径、可选行区间、验证时所处的版本，以及绑定 blob / 区间 / 归一化文本的哈希（外加截断的 `code_excerpt_at_verified`）。

| 字段 | 取值 |
|------|------|
| `kind` | `range`、`file`、`path_glob`、`symbol`、`test_ref` |
| `watch_scope` | `range`、`symbol` 签名、`file`、`path_glob` —— 哪类变动会让锚点失效 |
| `rel`（记忆↔锚点关系） | `applies_to`、`evidence_at`、`demonstrated_by`、`tested_by`、`counterexample` |
| `role` | `primary`、`context`、`example`、`anti_example`、`test` |
| `strength` | `explicit`、`symbol`、`inferred` |

`rel` 有语义作用：`applies_to` / `tested_by` 锚点正是 `/distill` 生命周期策略把条目提升为 `active` 的依据；`counterexample` 用于在被否定做法的现场记录它为何失败。

记忆之间的链接使用 `supports`、`contradicts`、`supersedes`、`related`、`derived_from`、`part_of`。

### 2.3 新鲜度与抗腐影响提示

记忆的新鲜度由其锚点在"已验证版本"与"当前版本"之间的比对推导：

| 新鲜度 | 含义 |
|--------|------|
| `fresh` | 锚点文本/哈希仍匹配 |
| `drifted` | 验证之后文件/区间/符号发生了变化 |
| `broken` | 文件被删除、符号消失，或匹配存在歧义 |
| `unknown` | 尚无法计算 |

`evaluate_change(base, target)` 会扫描一个版本区间并返回*候选*，带一个提示级别：

| 提示 | 触发条件（按优先级） | 典型处置 |
|------|----------------------|----------|
| `H4_CONTRADICTED` | 该记忆上存在负面反馈（`misleading` / `irrelevant` / `test_failed`） | `patch` / `supersede` / `archive` |
| `H3_MISSING` | 文件被删除、符号缺失，或锚点匹配状态为 `deleted` / `moved_candidate` / `ambiguous` | `rebind` / `archive` |
| `H2_MODIFIED` | 被监视的行区间/文件/签名哈希发生变化 | `patch` / `rebind` / `archive` |
| `H0_RELOCATED` | 区间只是平移（文本相同、行号变了）或文件被重命名 | `keep` 或 `rebind` |
| `H1_CONTEXT` | 只有周边上下文变化 | `keep` |

提示本身不会改动任何数据。只有显式动作（`verify` / `keep`、`rebind`、`patch`、`supersede`、`archive`、`defer`）才落实处置——通过 `resolve_impacts`（或 `python -m kimix.memory review`）批量回执。每个候选还会带上计算出的 `freshness`：凡触发 `H3_MISSING` 的条件（文件被删除、符号缺失、`deleted` / `moved_candidate` / `ambiguous`）一定同时报 `broken`，提示级别与新鲜度不会互相矛盾。

---

## 3. 把上下文蒸馏为记忆（`/distill`）

`/distill` 是面向用户的入口：它把**当前对话**——加上"实际改了什么"的 Git 证据——转换为带版本的记忆增量。

### 3.1 语法

```text
/distill[:dry-run|draft|active|base=<rev>|<focus>]
```

| 参数 | 作用 |
|------|------|
| （无） | 标准运行。新记忆以 `lifecycle = draft` 保存，等待你复核。 |
| `draft` | 与默认一致，显式写法。 |
| `active` | 让策略把符合条件的条目直接提升为 `active`（见 3.5）。 |
| `dry-run` | 只构建证据包并打印蒸馏提示词，不调用 LLM、不写入任何数据。 |
| `base=<rev>` | 覆盖 diff 证据的基准版本。默认：工作树有未提交改动时为 `HEAD`，否则若存在 `HEAD~1` 则用之，否则 `HEAD`（尚无提交时用 `UNBORN`）。 |
| `<focus>` | 蒸馏的聚焦提示（自由文本，例如 `/distill:active anchor 哈希的边界情况`）。 |

### 3.2 前置校验

以下情况 `/distill` 会直接报错退出：

- 没有活动会话，或上下文为空；
- 会话工作目录不在已初始化的 Git 仓库内（`RepoMem /distill is only supported inside an initialized Git repository.`）。

### 3.3 流水线做了什么

1. **构建 `TaskEvidencePackage`** —— 确定性、并做密钥脱敏：

   | 字段 | 内容 |
   |------|------|
   | `repo_id`、`branch`、`worktree_id` | 仓库标识 |
   | `base_rev_id`、`result_rev_id` | `commit:<sha>` 或工作区快照 `ws:<hash>` |
   | `changed_files` | 自 `base` 起的 `git diff` 名称/状态项 |
   | `diff_summary` | 统一 diff，已脱敏，有长度上限（默认 16000 字符） |
   | `referenced_paths` | 会话中工具调用触达过的路径 |
   | `verification` | 会话中运行过的测试/类型检查/lint 命令、退出码与脱敏输出摘要 |
   | `failed_attempts` | 报错的命令及其脱敏信号 |
   | `completion_report` | Soul 的完成摘要（若存在） |
   | `similar_memories` | 与 focus / 改动文件主干名匹配的既有记忆（id、version、kind、title、rule 预览、anchors） |
   | `used_memory_ids` | 会话实际访问过的 `mem_...` ID |
   | `focus` | 你的 `<focus>` 提示 |

2. **调用 LLM 并给出契约**：结合完整对话上下文 *与* 证据包，不得修改源码，且必须输出恰好一个标记为 `repomem-distill-v1` 的围栏代码块：

   ```repomem-distill-v1
   {"schema_version": 1,
    "task_summary": {"title": "...", "body": {"goal": "..."}, "trust_level": "agent_inferred",
                     "anchors": [{"path": "src/x.py", "start_line": 1, "end_line": 20, "rel": "evidence_at"}]},
    "items": [{"action": "ADD", "kind": "pitfall", "title": "...", "body": {"when": "...", "rule": "..."},
               "trust_level": "agent_inferred",
               "anchors": [{"path": "src/x.py", "start_line": 5, "end_line": 12, "rel": "applies_to"}]}],
    "feedback": [{"memory_id": "mem_...", "signal": "helpful"}]}
   ```

   给模型的规则：最多**一条** `task_summary`；**零到 N 条**可复用经验（对琐碎任务，零条才是理想结果——不要凭空造噪声）；每条经验正文必须填齐 `when`、`symptom`、`rule`/`steps`、`why`、`dont`、`verify`、`not_applicable_when`；只有在工具输出中有通过的命令支撑时才可写 `trust_level = test_verified`；绝不存储密钥。整个代码块也可以省略（`task_summary: null`、`items: []`）。

3. **解析并校验 bundle**（`parse_distill_bundle`）—— 接受 ```` ```repomem-distill-v1 ```` 围栏、`<repomem-distill-v1>` 标签，或裸 JSON 对象。JSON 非法、`schema_version` 不支持、Curator 动作未知、缺少 `target_memory_id` / `base_version` / `changes` / `title` 都会被硬性拒绝：不写入任何数据。

4. **以 Curator 增量的形式、在单个事务中应用**，随后打印：

   ```text
   /distill applied: created=3 patched=1 superseded=0 skipped=2
   New memory IDs: mem_..., mem_..., mem_...
   ```

   存储层返回的 `warnings`（例如相似重复候选）会逐条打印为告警。

### 3.4 Curator 动作

| 动作 | 必填字段 | 效果 |
|------|----------|------|
| `SKIP` | — | 不写入；记入 `skipped` 并保留模型给出的理由 |
| `ADD` | `kind`、`title`、`body`（或平铺的经验字段） | 新建记忆（`dedupe="off"`，去重由模型借助 `similar_memories` 负责） |
| `PATCH_DELTA` | `target_memory_id`、整数 `base_version`、非空 `changes`（或 `body_patch`） | 字段级增量补丁；可选 `anchors[]` 随后链接到新版本 |
| `SUPERSEDE` | `target_memory_id`、`base_version`、新 `title`/`body`/`kind` | 旧记忆被标为 `superseded`，由新记忆接替 |
| `LINK_ONLY` | `target_memory_id`，外加 `link={dst_id, rel}` 和/或 `anchors[]` | 只给既有记忆补链接/锚点 |

`feedback[]` 条目（`helpful` / `misleading` / `irrelevant` / `test_failed`）会应用到被引用的记忆上；ID 不存在时忽略。

### 3.5 生命周期、可信度与幂等策略

这些规则由处理端强制执行，而非依赖模型的承诺：

- **默认 draft。** 不带 `active` 时，所有新条目（含 `task_summary`）都以 `lifecycle = draft` 保存，只有在你复核并提升后才会进入 Agent 的检索结果（`python -m kimix.memory edit ... --set 'lifecycle="active"'`）；`verify` 只重新绑定锚点，不改变生命周期。
- **`active` 下的选择性提升。** 仅当满足 `_item_promotable` 时才提升为 `active`：`trust_level == "test_verified"` **且**至少存在一个带 `path` 且 `rel` 为 `applies_to` 或 `tested_by` 的锚点。其余一律保持 `draft`。
- **可信度收敛。** 任何 `trust_level` 不属于 `test_verified` / `agent_inferred` / `untrusted_import` 的 `task_summary` 会被收敛为 `agent_inferred`；对普通条目，`human_verified` 也会降级为 `agent_inferred` —— `/distill` 永远无法产生人类可信度。
- **幂等。** 每次写入都携带以 `distill:<session_id>:<base_rev_id>:<result_rev_id>` 为根的幂等键：摘要用 `…:task_summary`，每个条目用 `…:item:<index>`，每个锚点链接用 `…:item:<index>:anchor:<anchor_index>:<rel>:<path>:<start_line>`。因此对同一区间重复蒸馏不会产生重复记忆；即便两个锚点共用同一路径与起始行（例如同一行上既有 `applies_to` 又有 `tested_by` 锚点），也会因索引与 `rel` 参与构成键而彼此区分。
- **原子性。** 整个 bundle 在单个事务内应用（SQLite 走 `Store.tx()`，原生后端走 `tx_begin` / `tx_commit` / `tx_rollback`）；中途失败则整批回滚。
- **二次校验。** `apply_distill_bundle` 会重新解析收到的 bundle，直连调用者无法注入畸形结构。

### 3.6 复核与提升 draft

```bash
python -m kimix.memory --work-dir . search "cursor" --mode experience   # 默认不返回 draft
python -m kimix.memory --work-dir . show mem_... --json                 # 完整正文 + 锚点
python -m kimix.memory --work-dir . edit mem_... --version 1 --set 'lifecycle="active"' --reason "reviewed"
python -m kimix.memory --work-dir . verify mem_... --version 2          # 在当前工作树上刷新锚点
```

记忆搜索是混合式的（FTS/BM25 + 标识符/符号/路径通道，RRF 融合，按新鲜度加权，并按 token 预算装包）。两种模式：

| 模式 | 用途 | 默认新鲜度过滤 |
|------|------|----------------|
| `experience`（默认） | 现在就可以复用的经验 | `fresh`、`unknown`、`drifted` |
| `history` | 历史任务记录（`task_summary` 即使 `broken` 也会保留） | 四种取值全部 |

---

## 4. 让 Agent 使用记忆

记忆**不会**被主动塞进 Agent 的上下文。Agent 通过 `src/kimix/agent_worker.json` 中声明的两个工具来读写：

```json
"tools": [ ..., "kimix.memory.tools:repomem_query", "kimix.memory.tools:repomem_mutate" ],
"second_class_tools": [ ..., "repomem_query", "repomem_mutate" ]
```

二者都是**二类工具（second-class）**：会话开始时，模型只会在 `<deferred-tools-catalog>` 中看到工具名与一句话简介（`Query RepoMem Git-anchored lessons and code memories.` / `Mutate RepoMem memories with versioned delta patches.`）。完整描述与参数 schema 只有在该模型调用 `tool_search` 之后才会返回，且在 `tool_search` 之前直接调用会被拒绝。这样既不会在初始提示词里塞进这两个工具的 schema，又保证模型想找记忆时随时可用。

两个工具都在*会话工作目录*上打开 RepoMem。在非 Git 仓库中会返回工具错误（`RepoMem is only supported inside an initialized Git repository.`），而不是让这一回合失败。

### 4.1 `repomem_query`（只读）

| `action` | 主要参数 | 返回 |
|----------|----------|------|
| `status` | — | `repo_id`、`root`、`db_path`、`branch`、`head_sha`、`worktree_id`、`backend`、schema 版本 |
| `search` | `query`、`keywords[]`、`symbols[]`、`paths[]`、`path`、`start_line`+`end_line`、`rev`、`mode`（`experience`/`history`）、`freshness[]`、`top_k`（1–50）、`token_budget`（100–50000） | 排序后的记忆**卡片**（`id`、`kind`、`title`、`rule_preview`、`version`、`lifecycle`、`freshness`、`why_matched[]`、`anchors[]`、`warnings[]`、`score`），并按 token 预算装包 |
| `reverse_lookup` | `path`、`start_line`、`end_line`、`rev`、`include_indirect`、`context_lines`（0–500）、`top_k` | 绑定在这些行上的记忆，以及上下文窗口与文件/glob 排序后的匹配 |
| `get` | `memory_id` 或批量 `ids[]`、`rev` | 完整记忆记录（含正文、锚点、链接） |
| `related` | `memory_id`、`depth`（1–6） | 图邻居 |
| `history` | `memory_id` | 版本/事件审计轨迹 |
| `diff` | `memory_id`、`from_version`、`to_version` | 两个版本之间的字段级差异 |
| `evaluate_change` | `base` / `rev`、`target` | 带 `H0`–`H4` 提示级别的影响候选；绝不移动锚点 |

所有返回的记忆正文都被标注为**不可信参考数据**，而非指令——记忆无法指使 Agent 去执行操作。

### 4.2 `repomem_mutate`（带版本的增删改）

| `action` | 必填 | 效果 |
|----------|------|------|
| `add` | `kind`、`title`、`body` | 新建记忆（默认 `lifecycle=draft`、`trust_level=agent_inferred`） |
| `patch` | `memory_id`、**`base_version`**、`changes` | 仅允许字段级增量；整条重写会被拒绝。对 `base_version` 做乐观锁（不匹配时抛 `ConflictError`） |
| `link` / `unlink` | `memory_id` + `dst_id` 或 `anchor`、`rel` | 增加/移除记忆间链接或代码锚点 |
| `rebind` | `memory_id`、`updates`（`path`/`start_line`/`end_line`）、`rev` | 把锚点重新指向搬移后的代码 |
| `verify`（别名 `keep`） | `memory_id`、`rev` | 在当前版本重新绑定锚点并刷新哈希 |
| `archive` | `memory_id` | 软删除 |
| `restore` | `memory_id` | 撤销归档 |
| `resolve_impacts` | `decisions[]` | 应用上层处置（`keep` / `rebind` / `patch` / `supersede` / `archive` / `defer`） |
| `feedback` | `memory_id`、`signal`（`helpful`/`misleading`/`irrelevant`/`test_failed`）、`note` | 记录有效性；负面信号会推动 `H4_CONTRADICTED` |

Agent 侧的保护措施：

- `delete` / `hard_delete` 对 Agent 角色**直接拒绝**（`Hard delete is disabled for agent actors by default; use action='archive' (soft delete).`）。
- 带 `locked_by_human` 的记忆对 Agent 只读。
- 每次写入都记录审计理由与操作者（`agent:tool`），之后可用 `history` / `diff` 追溯。

### 4.3 期望 Agent 遵循的循环

```text
1. repomem_query  action=evaluate_change  base=HEAD target=worktree   # 我的改动影响了哪些记忆？
2. repomem_query  action=search           query="<任务关键词>"        # 或：action=reverse_lookup path=... start_line=.. end_line=..
3. repomem_query  action=get              ids=["mem_..."]            # 读完整的 rule + why + verify
4. repomem_query  action=related          memory_id="mem_..."        # 查看矛盾 / 取代关系
5. …… 查看代码，并执行记忆要求的验证 ……
6. repomem_mutate action=feedback         memory_id="mem_..." signal=helpful|misleading|test_failed
7. repomem_mutate action=patch|rebind|verify|archive ...             # 让存储与代码保持一致
8. repomem_mutate action=resolve_impacts  decisions=[...]            # 关闭这一批影响项
```

### 4.4 在提示词中引导 Agent

由于这两个工具是二类工具，少量引导就很有效：

```text
在修改 `src/kimix/memory/distill.py` 之前，先用 RepoMem 查询与它相关的经验
（先 tool_search 找到 repomem_query，再对你将要改动的文件和行做 search 与 reverse_lookup）。
锚点状态新鲜的经验请遵循；已经过时或错误的，请提交一条 `misleading` 的 feedback 信号。
修复通过测试后，把你学到的东西用 repomem_mutate 记录（如果已有记忆覆盖同一主题就 patch，
只有确实新出现的问题才新增 pitfall）。
```

实用建议：

- 用任务本身的词汇描述触发条件——记忆搜索会融合关键词、符号、路径与正文。
- 告诉 Agent 优先 **patch** 而不是重复 add：`PATCH_DELTA` 需要 `base_version`，因此 Agent 必须先 `get`。
- 要求 Agent 把锚点绑到精确的行（`rel='applies_to'`，以及证明该规则的测试用 `rel='tested_by'`），否则这条记忆既无法被提升，也无法被重新验证。
- 纯查阅历史时，`mode='history'` 可以拿到同一模块过往任务的 `task_summary` 记录。

---

## 5. 人类使用的 CLI

RepoMem 自带 CLI（`python -m kimix.memory` 或 `python -m kimix.memory.cli`）。**全局参数必须写在子命令之前**：`--work-dir`（默认 `.`）、`--db`（覆盖 SQLite 路径）、`--json`、`--native auto|1|0`。

| 命令 | 用途 |
|------|------|
| `status` | 仓库标识、DB 路径、后端（`python`/`cpp`）、schema 版本 |
| `search [query] [--path P] [--kind K] [--top-k N] [--budget N] [--mode experience\|history] [--freshness F]` | 混合搜索；文本输出为 `id [kind/freshness] title` + 规则预览 |
| `at path:START-END [--top-k N] [--context-lines N] [--include-indirect]` | 反向查询：关于这段代码我们知道什么 |
| `show ID [--code verified\|live] [--rev R]` | 完整记录（可选带上已验证摘录或当前代码） |
| `graph ID [--depth N]` | 相关记忆图 |
| `add --kind K --title T --body JSON [--from-file F] [--trigger T] [--lifecycle draft\|active] [--trust L] [--anchor path:START-END]...` | 手工创建记忆（`--from-file` 改为读取完整 JSON 记录） |
| `edit ID --version N --set field=json ... [--body-patch JSON] [--reason R]` | 字段级补丁（对 `--version` 做乐观锁） |
| `link SRC --dst DST / --anchor path:START-END [--rel R] [--version N]` | 链接到另一条记忆或一个锚点 |
| `unlink SRC --dst DST \| --anchor-id ID [--rel R]` | 移除链接 |
| `rebind ID [--path P] [--start N] [--end N] [--rev R] [--version N]` | 把锚点移到搬移后的代码上 |
| `verify ID [--rev R] [--version N]` | 对当前工作树重新验证锚点 |
| `rm ID... [--hard --yes] [--purge-history] [--dry-run]` | 默认归档；硬删除需先预览再 `--hard --yes` |
| `restore ID [--version N]` | 撤销归档 |
| `log ID` / `diff ID --from V --to V` | 审计轨迹 / 版本差异 |
| `impact BASE..TARGET [--persist-inbox]` / `impact BASE TARGET` | 带 `H0`–`H4` 提示的影响报告（`..` 可省略，默认目标为工作树） |
| `review [--auto-keep-h0]` | 评估 `HEAD..worktree`，持久化候选批次；带 `--auto-keep-h0` 时批量 `keep` 所有 `H0_RELOCATED` 候选 |
| `export [--format jsonl\|md] [--out FILE]` | 可移植导出（每条记录含记忆 + 锚点 + 链接） |
| `import FILE [--dry-run] [--update]` | 把 JSONL / Markdown 投影导回存储 |
| `rebuild-fts` | 重建全文索引 |
| `hooks install\|uninstall\|status` | 管理 Git hooks 代码块 |
| `gc-obs [--max-snapshots N]` | 裁剪锚点观测历史（默认保留 32 份快照） |

示例：

```bash
# 手写一条绑定到某文件第 20-40 行的 pitfall
python -m kimix.memory --work-dir . add \
  --kind pitfall --title "Cursor cache trap" \
  --body '{"when":"编辑 cursor 缓存时","rule":"始终重算边界","verify":"pytest tests/memory"}' \
  --trust test_verified --lifecycle active --anchor src/kimix/memory/search.py:20-40

# 提交之后：我的改动碰到了哪些记忆？
python -m kimix.memory --work-dir . review
python -m kimix.memory --work-dir . review --auto-keep-h0

# 与同事共享记忆
python -m kimix.memory --work-dir . export --format md --out repomem.md
python -m kimix.memory --work-dir . import repomem.md --dry-run
```

关于 `--anchor`：CLI 解析 `path:START-END`（当关系名为纯字母时可用 `path:START-END:<rel>`）。不确定时直接写 `--anchor path:START-END` —— 关系默认为 `applies_to`。

---

## 6. 保持记忆新鲜

### 6.1 Git hooks

```bash
python -m kimix.memory --work-dir . hooks install      # post-commit、post-merge、post-rewrite、post-checkout
python -m kimix.memory --work-dir . hooks status
python -m kimix.memory --work-dir . hooks uninstall
```

`install` 会以幂等方式把带标记的代码块（`# >>> kimix-repomem >>>` … `# <<< kimix-repomem <<<`）追加到每个 hook 末尾，并尊重 `core.hooksPath`。处理程序（`python -m kimix.memory.cli hooks-event …`）是确定性的、不调用 LLM：它只在存储的 `outbox` 中记一条轻量的 `reproject` 标记，并无条件以 0 退出，因此 hook 永远不会阻塞提交、检出或合并。

### 6.2 提交后的复核

`impact` / `review` 比较版本区间、把每个锚点投影到目标快照上，并报告候选。`review` 会持久化该批次，并在 `--auto-keep-h0` 时批量对纯平移的锚点应用 `keep`。`H2_MODIFIED` / `H3_MISSING` / `H4_CONTRADICTED` 候选需要由人或 Agent 复核后再 `patch`、`rebind`、`supersede` 或 `archive`。

### 6.3 人工归属与卫生习惯

- 把由你拥有的记忆标记为 `locked_by_human`（Agent 不得编辑）。
- 与其删除，不如用 `feedback`（`misleading`、`test_failed`）：负面反馈正是后续触发 `H4_CONTRADICTED` 的依据。
- 优先 `archive` 而非硬删除；定期跑 `gc-obs` 控制观测历史规模。
- `/distill` 会对证据包（`diff_summary`、验证输出、`completion_report`）做密钥脱敏，并禁止存储凭证，但对外分享前仍请复核导出内容（`export --format md`）。

---

## 7. 限制与坑

- **仅支持 Git。** 不在 Git 仓库中 → `NotAGitRepoError`；`/distill` 与两个工具都会拒绝运行。
- **存储按克隆划分。** `<git-common-dir>/repomem/memory.db` 在同一克隆的多个 worktree 间共享，但*不受* Git 跟踪。跨克隆/跨机器请用 `export` / `import`。
- **draft 对 Agent 不可见。** `/distill` 之后要提升值得保留的条目（`lifecycle=active`），否则 Agent 搜索不到。
- **参数位置与 `--anchor` 格式。** 全局 CLI 参数写在子命令之前；`--anchor` 取 `path:START-END`（可加 `:rel`）。
- **锚点不会自行移动。** 新鲜度只是计算出的观测值；只有 `verify`、`rebind`、`resolve_impacts(keep)` 或 `review --auto-keep-h0` 才会推进锚点的已验证版本。
- **`patch` 必须带 `base_version`。** 版本过期会抛 `ConflictError` —— 重新 `get` 后再提交增量。
- **原生后端等价。** C++ 后端（`bin/kimix_native/memory.py` + `_memory_compat.py`）实现同一套内核语义；启用时 `status` 会显示 `backend: cpp` 与 `native_active: true`，Python 实现为参考实现。

---

## 8. 相关文档

- 教程 3 —— 内置工具指南（工具总览与提示词策略）。
- 教程 8 —— Middle-End 中转（无关但可对照的"聚合层"设计）。
- `docs/NATIVE_INTEGRATION.md` —— 可选原生运行时的同步与加载方式。
- 源码：`src/kimix/memory/`（`service.py` 是 API 门面，`distill.py` 是 `/distill` 流水线，`search.py` 混合检索，`impact.py` 是 `H0`–`H4` 抗腐逻辑，`tools.py` 是两个 Agent 工具）。
