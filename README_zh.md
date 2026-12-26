# Kimi-CLI-X

## 安装

```bash
python install.py
```

`install.py` 会完成全部安装流程：同步依赖、下载原生运行时、注册命令行工具等。在 Windows 上还会检查 PowerShell 7.x（`pwsh`）：优先通过 `winget` 安装，失败则下载 GitHub 最新版并解压到 `~/.kimi/bin`。

如果 `uv sync` 无法访问包索引（镜像返回 `403 Forbidden`，或 `pypi.org` 的 TLS 握手被中断），安装脚本会自动探测常用的 PyPI 镜像，并依次用可用索引重试依赖同步与工具安装，最后还会退回到仅用 lock 文件、以及仅用本地缓存的同步方式。如果你知道自己网络下哪个索引可用，可以直接指定：

```bash
python install.py --index-url https://pypi.tuna.tsinghua.edu.cn/simple  # 别名: --mirror
python install.py --offline                 # 只用 uv 本地缓存，不联网
python install.py --insecure-host mirrors.aliyun.com  # 公司 MITM 代理环境
python install.py --no-index-fallback       # 不探测/重试其他镜像
```

注意！这个仓库不止支持 KIMI LLM，支持各类 API Key! 如 OpenAI, Anthropic 等。各类默认 config 模板在 `docs/`, 配置后通过 `kimix --config=xx.json` 即可使用 !

![teasor](kimix_zh.png)
## 为什么选择 Kimi-CLI-X？

Kimi-CLI-X 在原版 Kimi-CLI 基础上，围绕**提示词效率**、**工具可靠性**与**可扩展性**进行了深度优化，并补充了多款面向实际开发场景的工具。

### 优化

1. **精简系统提示词** — 压缩初始提示词与工具说明的篇幅，保证信息完整的同时让上下文更干净，覆盖几乎全部内置工具的同时，将初始化 token 降到 2000 左右。
2. **强化权限与校验** — 妥善处理 Shell、Glob 等工具的校验和权限问题，减少因失败导致的反复修正。
3. **优化子进程输出** — 主动将大量输出重定向到临时文件，过滤冗余日志，便于后端检索。
4. **简化并发架构** — 理顺子进程、子代理与后台多任务的设计，使多任务调度更直观可控。
5. **可编程提示词** — 支持在上层自定义、注入系统提示词，灵活适配不同场景。
6. **显式对话管理** — 提供更清晰的多任务编排与对话状态追踪，降低复杂交互的隐晦性。
7. **写入即校验** — 对格式严格的配置文件自动触发格式检查和警告，防止因模型幻觉产生错误。
8. **兼容多种 API** — 支持直接导入自定义配置，兼容 OpenAI、Anthropic 等多种 API 格式。
9. **快速兼容多家API Key** — 已覆盖测试验证的全部后端（kimi、xai、anthropic、openai_legacy、openai_responses、google_genai/gemini、vertexai/vertex 等），并支持 25+ 个 Hermes 移植的 OpenAI 兼容 Provider（deepseek、openrouter、xiaomi、zai、minimax、bedrock 等），详见 `kimi-cli\tests\core\test_create_llm.py` 与 [支持的 Provider](docs/tutorials/1_quick_start.md#支持的-provider) 列表。

### 新增

| 能力 | 说明 |
|------|------|
| **交互式 Shell 工具** | 通过 `task_id` 启动并继续 `Bash`/`Powershell`/`Run` 会话，支持 `wait_for_pattern` 等待提示。 |
| **Docx / PDF 转换** | 内置文档格式转换，无需外部依赖。 |
| **Python 脚本执行** | 允许 Agent 直接执行 Python 脚本。 |
| **错误记录** | 记录工具调用错误，供模型回溯与改进。 |
| **脚本系统** | 将提示词与 Python 逻辑结合，编排复杂任务。 |
| **增强网页抓取 (fetch_url)** | 基于无头浏览器输出 Markdown（而非纯文本），支持 `output_path` 直接落盘与超长内容自动截断；零外部服务依赖，更稳更轻。 |
| **Best-of-N 采样（`AgentSwarm` `parallel_sample` 模式）** | 将同一任务在隔离工作区（git worktree / 临时拷贝）中并行跑 N 次，通过 `self_eval` 或 `majority` 策略选出最佳结果，应用胜出 diff 并执行验证——绝不静默接受失败。 |
| **Middle-End 多 Provider 中转** | 通过 `kimix --middle --config=middle.json` 启动独立的 OpenAI Chat Completions 端点，聚合 N 个 `openai_legacy` 上游 provider，支持环队列轮换、会话 pin、冷却、流式热切换和持久化 auto 状态；与多 API Key 轮换完全独立。详见 [教程 8](docs/tutorials/8_middle.md)。 |
| **基于 Git 的记忆（RepoMem）** | `/distill` 把当前对话与 Git 证据蒸馏为按版本锚定、抗腐的记忆，存入 `.git/repomem/memory.db`；Agent 通过二类工具 `repomem_query` / `repomem_mutate` 读写维护，Git hooks 负责保持锚点新鲜。详见 [教程 9](docs/tutorials/9_repomem.md)。 |


### 脚本化工作流（核心优势）

与需要人工逐条输入命令的 CLI 交互不同，**Kimi-CLI-X 允许你直接编写 Python 脚本来编排整个工作流**。你可以将提示词、循环、条件判断和工具调用组合在一起，实现全自动、可复现的任务编排：

```python
from kimix import *
from pathlib import Path

# clear cli session, make an empty context.
clear_default_context()

for i in Path('docs').glob('*.md'):
    prompt(f'''
according to the new git commits, update document `{i}`
''')
```

这种方式的优势在于：

- **批量自动化**：结合 Python 的原生语法（如 `for` 循环、文件遍历），一次性向多个目标文件发起任务，无需人工等待和重复输入。
- **编排复杂流程**：在脚本中自由组合模式切换、工具调用与逻辑判断，构建多阶段、多分支的复杂工作流。
- **可复现与可维护**：工作流以脚本形式保存，可纳入版本控制，随时复用、修改和分享，而不是依赖临时的对话历史。

---

### 上下文记忆架构

Kimi-CLI-X 在 `KimiSoul` 核心循环中内建了一套**自动上下文记忆系统**，无需用户手动干预即可在长对话中保持连贯性。其核心由三层机制协同构成：

#### 1. 对话历史索引（HistoryIndex）

根会话、子代理、临时、分叉与 SDK 会话均使用 dense、append-only 的 `context.jsonl`，并在同目录维护 `history.jsonl` 归档。每条消息或控制记录独占一行。提示词变更、checkpoint、revert、reset 与压缩均通过追加记录并重放得到活动视图，不重写旧字节。因此，清空或压缩只隐藏旧内容，**并不安全擦除**；物理删除会话才是安全擦除路径。

每条 user/assistant/tool 消息都会增量加入内存 **BM25 倒排索引**，支持 Latin/代码词元、CJK bigram 与短查询字面量回退。持久历史不再限制为 500 轮。重启时仅流式读取一次 `history.jsonl` 以重建索引；热搜索只访问内存，不再扫描磁盘文件。

#### 2. 上下文自动压缩（SimpleCompaction）

当上下文 token 占比触及 `compaction_trigger_ratio` 或剩余空间不足 `reserved_context_size` 时，自动触发压缩：

- **保留策略**：最近 N 轮对话原样保留（深度由 `adaptive_preserve_depth` 自适应决定——检测到错误、thinking、多文件编辑等信号时自动加深）；同时始终保留首条消息（首因效应）。
- **LLM 摘要**：旧消息通过一次轻量 LLM 调用压缩为结构化摘要，丢弃 thinking 部分。
- **级联处理**：当已压缩内容再次被压缩（深度 ≥3），自动切换为 `COMPACT_CASCADE` 提示词防止信息退化。
- 压缩后，所有轮次在 HistoryIndex 中标记为 `is_compacted`，供后续检索。

#### 3. 持久化 Git 锚定记忆（RepoMem）

上下文记忆让单次会话保持连贯；RepoMem 则让知识跨会话、跨克隆留存。它存放在仓库的 Git 元数据内（`.git/repomem/memory.db`，同一仓库的所有 worktree 共享，从不纳入版本控制），并要求工作目录是已初始化的 Git 仓库。`/distill[:dry-run|draft|active|base=<rev>|<focus>]` 会基于 Git diff 与会话工具输出构建经过密钥脱敏的 TaskEvidencePackage，让模型以 `repomem-distill-v1` 代码块返回 Curator 增量（SKIP / ADD / PATCH_DELTA / SUPERSEDE / LINK_ONLY）与 feedback 信号，再在单个事务中整批应用。新记忆默认保持 `draft`；`active` 只会提升 `trust_level = test_verified` 且带有 `applies_to`/`tested_by` 锚点的条目，可信度另做收敛——蒸馏永远不会凭空生成人类可信度。锚点记录验证版本与内容哈希，因此新鲜度是计算得出的（`fresh` / `drifted` / `broken`），代码变动会产生 `H0`–`H4` 影响提示，而不是默默留下过期建议。Agent 通过两个二类工具使用记忆：`repomem_query`（search、reverse_lookup、get、related、history、diff、evaluate_change、status）与 `repomem_mutate`（add、需 `base_version` 的 patch、link/unlink、rebind、verify、archive/restore、resolve_impacts、feedback；对 Agent 禁用硬删除），并通过 `tool_search` 发现它们的完整 schema。`python -m kimix.memory hooks install` 安装的 Git hooks 会在 commit/merge/checkout/rewrite 时写入不调用 LLM 的 reproject 标记。详见 [教程 9](docs/tutorials/9_repomem.md)。

---

### Agent 自律与提醒框架

普通提示由模型自行决定何时结束。需要验证时，使用 `/goal` 输入多行任务，以 `/end` 结束。也可以在一次 `/txt` 输入中排入多个 `/goal` 任务。

- **目标验证** 会针对未完成的待办、尚未满足的验收条件和修改后未通过检查的代码发出有限次数的提醒。下一个普通提示自动恢复默认行为。
- **循环保护** 在普通模式和 `/goal` 中默认开启，检测重复调用工具、连续相同失败以及推理或文本的异常重复。仅因本轮调用总数较多而发出的提醒只在 `/goal` 中启用。
- **会话上下文** 在两种模式下均默认开启。KimiX 会在会话开始时提供 Git 状态，提示工具和技能的变化，并在上下文压缩时保留用户约束、未完成的待办事项和工作状态证据。自动检索记忆、向模型发送后台任务通知和添加额外的工作流程指令仍需手动开启。
- **待办提醒** 在目标收尾时提醒 Agent 处理未完成的事项。
- **预算提醒**（可选开启）：回合步数/时间预算将尽时分级提醒收尾，让 Agent 体面收尾而非被强行中断。
- **决策感知压缩**：压缩摘要保留 `Decisions & Conclusions` 与 `Verification Status` 两节，早期决策与已验证的工作不丢失。
- **上下文剪枝**：自动清理过期工具输出、thinking 块与近似重复内容，回收上下文空间。

### 可执行验证的 todo_list

### todo_list
`todo_list` 工具用于跟踪多步计划（一个工具、一种条目结构）：
- 支持增量更新（append/overwrite 模式）、标题模糊匹配与逐项备注。
- 通过 `parent=`/`scope=` 支持嵌套子任务；`complete=true` 可一次完成整个子树，`rename_to` 就地重命名。

### Best-of-N 采样

`AgentSwarm` 的 `parallel_sample` 模式将**同一任务**在隔离工作区（git worktree / 临时拷贝）中并行运行 N 次，经模型自评或多数投票选出最佳结果，应用胜出 diff 并验证。失败显式报错——绝不静默接受。

---

## 文档索引

### 教程系列

| 文档 | 简介 |
|------|------|
| [`docs/tutorials/1_quick_start.md`](docs/tutorials/1_quick_start.md) | **快速入门指南**。涵盖一键安装、CLI 启动参数与交互命令的完整说明。 |
| [`docs/tutorials/2_long_task.md`](docs/tutorials/2_long_task.md) | **Long Task**。KimiX 对于长任务的策略。 |
| [`docs/tutorials/3_builtin_tools.md`](docs/tutorials/3_builtin_tools.md) | **内置工具完全指南**。系统介绍 Agent 的全部内置工具（文件 I/O、搜索、代码执行、进程管理、文档转换、计划模式、子代理等），并给出提示词引导策略与最佳实践。 |
| [`docs/tutorials/4_skills.md`](docs/tutorials/4_skills.md) | **自定义 Skill 编写教程**。讲解 Skill 的设计原则、目录结构、`SKILL.md` 编写规范、附属资源组织方式、测试打包流程及安装使用方法。 |
| [`docs/tutorials/5_server.md`](docs/tutorials/5_server.md) | **JSON-RPC 服务端教程**。介绍基于 TCP 的 JSON-RPC 2.0 协议格式、错误码、服务端接口、WebSocket 桥接及命令行启动参数。 |
| [`docs/tutorials/6_multi_provider.md`](docs/tutorials/6_multi_provider.md) | **多 Provider 配置**。通过带 `role` 标签的 `sub_providers` 将子代理和 Planner 路由到不同 LLM Provider。 |
| [`docs/tutorials/7_builtin_tool_injection.md`](docs/tutorials/7_builtin_tool_injection.md) | **内置工具注入**。通过 `.kimix/config.json` 声明的 per-session JSON-RPC 服务器扩展 `read`/`write`/`edit`，附 `tools/kimix_lsp.py` 参考实现详解。 |
| [`docs/tutorials/8_middle.md`](docs/tutorials/8_middle.md) | **Middle-End 多 Provider 中转**。介绍如何用 `kimix --middle` 把 N 个 `openai_legacy` Provider 聚合为一个 OpenAI 兼容端点，涵盖配置、轮换、流式热切换、状态持久化、管理接口与远程安全。 |
| [`docs/tutorials/9_repomem.md`](docs/tutorials/9_repomem.md) | **基于 Git 的记忆系统（RepoMem）**。用 `/distill` 蒸馏对话上下文，说明记忆模型（kind、lifecycle、trust、锚点、新鲜度、`H0`–`H4` 影响提示）、人工 CLI，以及如何让 Agent 通过 `repomem_query` / `repomem_mutate` 使用与维护记忆。 |

### 配置参考

| 文件 | 简介 |
|------|------|
| [`docs/config.json`](docs/config.json) | 模型配置示例文件，包含 `model`、`url`、`api_key`、`capabilities` 等字段，可供编写自定义配置时参考。 |
| [`docs/middle.json`](docs/middle.json) | Middle-End 配置示例：由别名到 Provider 的映射与 `_middle` 全局设置组成，用于 `kimix --middle --config=middle.json`。 |
| [`docs/middle_frontend.json`](docs/middle_frontend.json) | 指向本地 Middle-End 的前端配置示例（`model: "auto"`、回环 URL + `port`，回环地址可省略 `api_key`）。 |
| [`docs/sub_provider_link.json`](docs/sub_provider_link.json) | 通过 `{"role": "sub_agent", "json": "subagent.json"}` 从其他 JSON 文件引入子 Provider 的示例配置（会向上逐级查找父目录；链接不递归）。 |
| [`docs/subagent.json`](docs/subagent.json) | 被 `docs/sub_provider_link.json` 引用的子 Provider 配置文件（其根级字段作为一个子 Provider；文件内部声明的 sub_provider 会被忽略）。 |
| [`.kimix/config.json`](.kimix/config.json) | 工作区行为配置文件，包含 `protected_write_paths`、`protected_read_paths`、`forbidden_commands` 等字段，可限制当前工作目录下 Agent 的读写与执行权限。 |
| [`.kimix/skill.json`](.kimix/skill.json) | 工作区 Skill 目录配置文件，通过 `skill_dir` 字段（字符串或字符串数组）为当前工作目录指定额外的 Skill 目录，相对路径基于工作目录解析。 |

