# Middle-End：多 Provider OpenAI 中转层

`kimix --middle` 会启动一个独立的 OpenAI Chat Completions 中间层，把 N 个 `openai_legacy` 上游 provider 聚合到同一个模型端点上。前端 Agent（Kimix 或任意 OpenAI 兼容客户端）只需要请求 `auto` 或某个 provider 别名；中间层会在失败时自动切换上游，并完成请求、流式响应和错误格式的翻译。

该功能与「单 provider 多 API Key」轮换**完全独立**：middle 配置中每个别名只接受单个 `api_key` 字符串，不读取、不写入，也不复用多账号轮换与 usage ledger 代码。

## 快速开始

1. 复制 `docs/middle.json` 为 `middle.json`，填入你的上游 provider。
2. 启动中间层：

   ```bash
   kimix --middle --config=middle.json
   ```

   默认监听 `127.0.0.1:4098`，启动时会打印可直接粘贴到前端配置的片段：

   ```text
   kimix middle listening on http://127.0.0.1:4098
     ring: first_model, second_model (auto -> round_robin)
     paste into your FRONTEND config:
       { "model": "auto", "type": "openai_legacy",
         "url": "http://127.0.0.1/v1", "port": 4098 }
   ```

3. 复制 `docs/middle_frontend.json`，或创建指向中间层的普通 Kimix Provider 配置：

   ```json
   {
     "model": "auto",
     "capabilities": ["thinking"],
     "url": "http://127.0.0.1/v1",
     "port": 4098,
     "type": "openai_legacy"
   }
   ```

   然后照常运行 `kimix --config=frontend.json`。如果想固定使用某个别名，把 `"model": "auto"` 改成 `"first_model"` 即可。

4. 直接检查中间层：

   ```bash
   curl http://127.0.0.1:4098/v1/models
   curl http://127.0.0.1:4098/middle/health
   curl http://127.0.0.1:4098/middle/providers
   ```

## 命令行参数

```bash
kimix --middle --config=middle.json [options]
```

| 参数 | 说明 |
|------|------|
| `--middle` | 启动 middle-end 中转层而不是交互式 Agent；必须搭配 `--config` 指定 middle 别名映射配置。 |
| `--config <path>` | middle 配置文件路径（相对当前工作目录解析）。 |
| `--host <host>` | 监听地址，覆盖 `_middle.host`（默认 `127.0.0.1`）。 |
| `--port <port>` | 监听端口（1–65535），覆盖 `_middle.port`（默认 `4098`）。 |
| `--token <token>` | 要求所有请求携带 `Authorization: Bearer <token>`。 |
| `--allow-remote` | 允许绑定到非回环地址；同时必须提供 `--token`。 |
  | `--doctor` | 按配置中的 host/port 探测已运行的 middle，打印版本、端口、别名和配置哈希。 |
  | `--reset-state` | 启动前删除磁盘状态缓存。 |
  | `--analyze` | 启用 analyze 模式（Agent 研究分析，默认关闭）。 |
  | `--analyze-output <path>` | 把分析报告写入目标文件（等价于同时启用 `--analyze`）。 |
  | `--analyze-format <auto\|json\|markdown>` | 报告格式；`auto` 根据输出文件扩展名推断（`.md`/`.markdown` → markdown，否则 json），默认 `auto`。 |

监听地址优先级：**CLI 参数 > `_middle.host`/`_middle.port` > 默认值**。

远程监听示例：

```bash
kimix --middle --config=middle.json \
  --host 0.0.0.0 --port 4098 --token "my-secret-token" --allow-remote
```

非回环地址必须同时提供 `--allow-remote` 和 `--token`，否则拒绝启动；成功启用时会打印醒目警告。远程前端配置还需要设置 `"api_key": "my-secret-token"`（作为 Bearer Token 发送）以及带正确端口的非回环 `url`。

## Middle 配置格式

```json
{
  "first_model": {
    "type": "openai_legacy",
    "model": "deepseek-v4.1-flash",
    "url": "https://api.example.com/v1",
    "api_key": "sk-xxx-first",
    "max_context_size": 1000000,
    "max_tokens": 384000,
    "capabilities": ["thinking", "image_in"],
    "thinking_effort": "high",
    "reasoning_key": "reasoning_content",
    "reasoning_echo": "auto",
    "token_field": "auto",
    "fallback": false,
    "weight": 1
  },
  "second_model": { "...": "..." },
  "_middle": {
    "host": "127.0.0.1",
    "port": 4098,
    "ring": "round_robin"
  }
}
```

除 `_middle` 外，顶层每个 key 都是一个 provider 别名。校验规则：

- 上游 `type` 必须是 `openai_legacy`，其它协议会直接报错。
- `model` 与 `url`（或 `base_url`）必填。`api_key` 只接受单个字符串，不接受数组（多账号请拆成多个别名，例如 `first_model_a` / `first_model_b`）。
- 别名 `auto` 和以下划线 `_` 开头的别名是保留字；根对象若包含 `model`/`url`/`api_key` 会被视为单 provider 配置并报错。
- 回环上游（`127.0.0.1`、`localhost`、`::1`）允许省略或留空 `api_key`，会使用占位符 `"local"` 并给出警告；非回环上游必须提供 key。
- 缺失 `max_context_size` 时先按内置模型表推导，未知模型使用 `_middle.default_context_size` 并告警；缺失 `max_tokens` 时使用模型默认值，否则取 `max_context_size // 4`。
- 未知字段会告警并忽略；`services` 字段会告警并忽略（middle 只代理模型）。JSON 重复 key 取最后一个值并告警。

### Provider 字段

| 字段 | 默认值 | 说明 |
|------|--------|------|
| `type` | `openai_legacy` | 唯一支持的上游协议。 |
| `model` | — | 翻译后发给上游的真实模型名。 |
| `url` / `base_url` | — | 上游基础 URL；middle 会拼接 `/chat/completions`。 |
| `api_key` | — | 单个字符串 Bearer key（回环地址可用占位符 `local`）。 |
| `max_context_size` | 推导 / `128000` | `/v1/models` 展示的上下文长度，并用于默认值。 |
| `max_tokens` | 推导 / `ctx // 4` | `/v1/models` 展示的输出上限。 |
| `capabilities` | `[]` | 输入能力列表：`thinking`、`image_in`（`image_url` / `input_image`）、`video_in`（`video_url` / `input_video` / `video`）、`audio_in`（`input_audio` / `audio_url` / `audio`）。缺少对应输入能力时本地返回 `400 capability_mismatch`。 |
| `thinking_effort` | `null` | 客户端未给思考提示时的默认等级（`low`、`medium`、`high`、`xhigh`、`max`、`no_think` 等）。 |
| `reasoning_key` | `reasoning_content` | 响应中思考文本的字段名，也用于回显历史；空字符串表示禁用。 |
| `reasoning_echo` | `auto` | `auto` / `always` / `never`，控制 assistant 历史是否携带思考文本。`auto` 会按模型/URL 猜测，并从上游 400 提示中学习。 |
| `token_field` | `auto` | `auto` / `max_tokens` / `max_completion_tokens`，决定把客户端 token 上限映射到哪个上游字段。 |
| `headers` | `{}` | 额外上游请求头，最后合并。 |
| `fallback` | `false` | 显式固定到该别名失败后，是否允许继续尝试环上的其它 provider；`auto` 模式始终轮换。 |
| `support_params` | `null` | 可选参数白名单，不在白名单中的字段会被剥除。 |
| `deny_params` | `[]` | 参数黑名单，优先于 `support_params`；`model`、`messages`、`stream` 受保护，永不被剥除。 |
| `weight` | `1` | 在环顺序中重复出现的次数。 |
| `prompt_cache_key` | `false` | 仅当为 `true` 时转发客户端的 `prompt_cache_key`。 |
| `thinking_style` | `null` | `null` 镜像 Kimix OpenAI-legacy 三件套（`thinking`、`reasoning`、`chat_template_kwargs`、`reasoning_effort`）；`effort` 只发 `reasoning_effort`；`toggle` 发布尔字段。 |
| `thinking_field` | `enable_thinking` | `thinking_style: "toggle"` 时使用的布尔字段名。 |
| `thinking_split` | `false` | 把流式 content 开头以 `<think>...</think>` 包裹的内容拆分为思考文本。 |
| `system_only_start` | `false` | 把多条 system 消息合并为开头的一条 system 消息。 |
| `disabled` | `false` | 在选择时跳过该 provider。 |

### `_middle` 全局设置

| 设置 | 默认值 | 说明 |
|------|--------|------|
| `host` / `port` | `127.0.0.1` / `4098` | 监听地址（可被 `--host`/`--port` 覆盖）。 |
| `ring` | `round_robin` | `round_robin` 推进游标；`priority` 每次从声明顺序开头选择。 |
| `session_pinning` | `true` | 将 auto 会话固定到上次成功服务的 provider。 |
| `pin_ttl_s` | `3600` | pin 过期时间（秒）。 |
| `pin_max_entries` | `4096` | pin 表 LRU 容量。 |
| `cooldown_base_s` / `cooldown_max_s` | `30` / `600` | 服务端/网络/超时失败的冷却基数与上限（连续失败指数退避）。 |
| `auto_rotate_on` | 全部六类 | 允许轮换的失败类型：`auth`、`quota`、`rate_limit`、`server`、`network`、`timeout`。 |
| `max_attempts` | `2 × provider 数` | 单请求最多尝试的 provider 次数。 |
| `first_byte_timeout_s` | `180` | 上游连接/响应头以及流式首包超时。 |
| `idle_timeout_s` | `0` | 上游流空闲超时（`0` 关闭）。 |
| `connect_timeout_s` | `10` | HTTP 连接超时。 |
| `heartbeat_s` | `15` | SSE 保活注释帧间隔（`: keep-alive`）。 |
| `persist_state` | `true` | 持久化 auto 游标、pin、冷却和学习结果。 |
| `state_path` | `.kimix_cache/middle_state.json` | 状态文件路径，相对当前工作目录。 |
| `state_flush_ms` | `1000` | 状态写入防抖窗口。 |
| `default_context_size` | `128000` | 无法推导模型上下文时的兜底值。 |
| `error_detail` | `true` | 是否在错误响应中附加 `error.middle` 诊断块。 |
| `passthrough_unknown` | `false` | 是否透传未知顶层请求字段（否则告警并丢弃）。 |
| `max_request_bytes` | `67108864` | 请求体大小上限（64 MiB）。 |
  | `max_connections` / `max_keepalive_connections` | `100` / `20` | 上游 HTTP 连接池上限。 |
  | `analyze` | `false` | 是否启用 analyze 模式（CLI `--analyze` 可覆盖）。 |
  | `analyze_output` | `""` | 分析报告输出路径；为空时使用 `.kimix_cache/middle_analyze.json`（markdown 时为 `.md`）。 |
  | `analyze_format` | `auto` | `auto` / `json` / `markdown`；`auto` 按扩展名推断。 |
  | `analyze_max_requests` | `200` | 报告中保留的最近请求明细条数（聚合计数不受限制）。 |
  ## 前端配置（Kimix 作为客户端）
## 前端配置（Kimix 作为客户端）

| `url` | `port` | 结果 |
|-------|--------|------|
| `http://127.0.0.1` | `4098` | `http://127.0.0.1:4098`（推荐把 `url` 写成带 `/v1` 的形式） |
| `http://127.0.0.1:4098` | 省略 | `http://127.0.0.1:4098` |
| `http://127.0.0.1:4098` | `4098` | 保持不变（两处一致） |
| `http://127.0.0.1:4098` | `5000` | 报错：端口不一致 |
| `http://127.0.0.1` | 省略 | 保持原样，并警告：回环 URL 未写端口会访问 80/443 端口 |
| `https://host` | 省略 | 保持原样，不告警 |

说明：

- `port` 已被纳入可识别的 provider 字段，不会触发 “Unrecognized keys” 警告。
- 回环 URL 缺少 `api_key` 时自动使用占位符 `local`（仅 debug 日志）；非回环地址仍要求 `KIMI_API_KEY`、`KIMIX_API_KEY` 或配置中的 key。
- middle 同时提供 `/v1/...` 与根路径路由，因此 `url` 带不带 `/v1` 都可以工作。
- 当 `model` 未知（例如 `auto`）且省略 `max_context_size` 时，回环 URL 会用 1.5 秒超时探测 `GET {base_url}/models`，读取 `context_length` 与 `max_output_tokens`，并按 URL/model 缓存结果（包括失败）。探测失败时回退到 `128000` / `32000` 并只警告一次。非回环的未知模型仍按原有校验报错。
- 探测只用于辅助诊断：缺少 `X-Kimix-Middle` 响应头会告警；`/middle/version` 端口不一致只记录 debug 日志，不阻断请求。

## 选择、轮换与失败处理

- **`auto` 模式**：从环中选择下一个未冷却的 provider；如果剩余候选都在冷却，则选择冷却最早结束的那个。
- 多模态路由：包含图片、视频或音频内容块的请求需要 provider 具备对应能力（`image_in`、`video_in`、`audio_in`）。在 `auto` 模式（或显式 `fallback: true`）下，缺少所需能力的 provider 会在本地直接跳过（不发起上游请求、不计冷却），继续使用下一个具备能力的 provider（流式热切换时同样适用）。如果所有启用的 provider 都不支持该模态，则返回 400 `capability_mismatch` 且不会调用上游；显式指定别名且 `fallback: false` 时直接返回错误，不尝试其它 provider。内容块（URL、`data:` base64 URI、`detail`、`format` 等）原样透传；顶层输出音频字段（`audio`、`modalities`）在 v1 中仍会丢弃。
- **会话 pin**：让同一会话尽量留在上次成功服务的 provider 上。会话 key 按顺序取：`body.user` → 请求头 `x-kimix-session`、`x-session-id`、`x-opencode-session` → system 提示词与首条 user 消息的 xxhash 指纹。pin 在 `pin_ttl_s` 后过期，状态中不保存原始 session id 或提示词。
- **显式别名模式**：先固定尝试该 provider（首次尝试即使正在冷却也照常尝试）。`fallback: false` 时失败直接返回，不尝试其它 provider；`fallback: true` 时沿环继续。
- **冷却**：auth/quota 使用 `cooldown_max_s`；rate-limit 优先使用上游 `Retry-After`，否则用 `cooldown_base_s`；server/network/timeout 使用 `base × 2^n` 指数退避并受 `cooldown_max_s` 限制。成功后清除该 provider 的冷却与连续失败计数。
- **流式热切换**：中间层先打开上游请求，拿到成功状态后再返回 HTTP 200/SSE 响应。在尚未向前端吐出任何 content/reasoning/tool_calls 之前，流中途允许切换一次 provider；一旦已经吐出内容则不再重试，而是发送 SSE 错误帧并以 `data: [DONE]` 结束。客户端取消会静默关闭上游，不计冷却、不写错误帧。
- **参数自适应重试**：上游返回 400/422 参数不支持时，middle 会剥除该参数、记入持久化 `param_memo`，并在同一个 provider 上重试（每 provider/请求最多 3 个参数）。受保护的 `model`/`messages`/`stream` 永不剥除。
- **推理回显学习**：`reasoning_echo: auto` 时，若 400/422 提示历史必须带 `reasoning_content`，学习为 `always`；若提示未知/多余推理字段，则学习为 `never`，重试一次并持久化。

### 错误映射

| 上游情况 | 返回给客户端 |
|----------|--------------|
| 鉴权失败且配置了 ≥2 个别名 | `502 upstream_auth_failed` |
| 鉴权失败且只有 1 个别名，或显式 `fallback: false` | `401 invalid_api_key` |
| 额度失败 | `429 insufficient_quota`，`Retry-After` = 最早冷却剩余时间 |
| 限流失败 | `429 rate_limit_exceeded`，带 `Retry-After` |
| 服务端/网络/超时失败 | `503 upstream_unavailable` |
| 确定性 4xx 参数/请求错误 | 保持 4xx，消息前置 `[provider]`，保留 `code`/`param` |
| 上下文超限 | `400 context_length_exceeded`（不轮换） |
| 上游 3xx | `502 upstream_redirect_refused`，包含脱敏后的 `Location`（从不跟随重定向） |
| 上游 200 但 JSON 非法 | 视为网络失败并轮换 |
| 上游 200 但 `choices` 为空 | 视为服务端失败并轮换；绝不直接返回给客户端 |

错误响应始终是 OpenAI 形状。默认 `error_detail: true` 时，`error.middle` 中包含掩码后的 `attempts`、环状态快照 `ring`、`available` 别名列表，以及显式 `fallback: false` 时的 `skipped_reason`。所有日志、错误、`/middle/providers` 和状态文件都不会出现明文 key。

## HTTP 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/v1/chat/completions`、`/chat/completions` | Chat Completions（流式与非流式）。 |
| `GET` | `/v1/models`、`/models` | OpenAI 模型列表：`auto` 加上所有别名，附带 `context_length` / `max_output_tokens` 与 `capabilities`；`auto` 取所有 provider 的上下文/输出最小值与启用 provider 的能力并集。 |
| `POST` | `/v1/completions` | `501 not_implemented`（请使用 chat completions）。 |
| `POST` | `/v1/responses`、`/v1/messages`、`/v1/embeddings` | `404 not_supported`；其它未实现的 `/v1/*` 路径同样返回 404。 |
| `GET` | `/health`、`/middle/health` | 存活、版本、配置哈希、各 provider 冷却摘要。 |
| `GET` | `/middle/version` | 版本、实际监听端口、配置哈希、别名、环顺序、`default_stream: true`。 |
| `GET` | `/middle/state` | 游标、冷却、pin、参数 memo、学习到的 reasoning echo、最近失败、落盘时间戳。 |
| `GET` | `/middle/providers` | 别名映射：上游模型、host、掩码 key、健康状态、冷却、fallback、weight 等。 |
| `POST` | `/middle/rotate` | 手动移动游标：`{"to": "second_model"}` 或 `{"advance": 1}`。 |
  | `DELETE` | `/middle/state` | 删除状态文件并重置内存中的 auto 状态。 |
  | `GET` | `/middle/analyze` | 返回当前 analyze 报告 JSON；`?format=markdown` 返回 Markdown 文本；未启用时返回 `{"enabled": false}`。 |
  | `DELETE` | `/middle/analyze` | 清空内存中的分析计数并重写报告文件（研究实验之间方便重置）。 |

所有响应都带 `X-Kimix-Middle: <config_hash[:8]>`；成功的 chat 响应还带 `middle-provider` 和 `middle-upstream-model`。请求省略 `stream` 时默认 `stream: true`。

流式响应头包含 `Content-Type: text/event-stream; charset=utf-8`、`Cache-Control: no-cache`、`X-Accel-Buffering: no`，等待期间会周期性发送 `: keep-alive` 注释帧。

  ## Analyze 模式（Agent 研究分析）
  analyze 模式是**默认关闭**的被动观测层：它只统计经过 middle 的 Chat Completions 流量，不改变路由、请求/响应翻译或错误处理。每次请求完成（成功或失败）后都会原子写一次目标文件；analyzer 内部异常被隔离，不会影响中转。

  ### 启用方式
  命令行参数优先于 `_middle` 配置：
  ```bash
  # JSON 报告
  kimix --middle --config=middle.json --analyze --analyze-output=reports/run1.json

  # Markdown 报告（按 .md 扩展名自动推断格式）
  kimix --middle --config=middle.json --analyze-output=reports/run1.md

  # 显式指定格式；只给 --analyze 时默认写入 .kimix_cache/middle_analyze.json
  kimix --middle --config=middle.json --analyze --analyze-format=markdown
  ```
  也可以写在 `_middle` 中：
  ```json
  "_middle": {
    "analyze": true,
    "analyze_output": "reports/run1.json",
    "analyze_format": "json",
    "analyze_max_requests": 200
  }
  ```
  启动时会打印 `analyze: enabled -> <path> (<format>)`。研究过程中可随时读取：
  ```bash
  curl http://127.0.0.1:4098/middle/analyze
  curl "http://127.0.0.1:4098/middle/analyze?format=markdown"
  curl -X DELETE http://127.0.0.1:4098/middle/analyze   # 清空并重写报告
  ```

  ### 报告内容
  报告 schema 为 `1`，顶层包含 `summary`、`tools`、`sessions`、`requests`、`notes`。核心指标（`summary`）：

  - **requests**：总请求数、成功/失败、进行中、流式/非流式数量，以及按请求保留的明细（`requests[]`：model、provider、stream、status、error_kind/status、finish_reason、latency_ms、usage、估算输入/输出 token、reasoning_blocks、tool_calls、tool_results、new_messages、session）。
  - **agent**：`agent_loops`（模型回合数 = 成功完成的响应次数）、`tool_call_rounds`（包含至少一个 tool call 的回合数）、`tool_calls`（总工具调用数，也是每个工具计数之和）、`tool_calls_pending`（尚未配对到 tool 结果的调用）、`avg_tool_calls_per_loop`。
  - **tokens**：
    - `upstream_usage`：上游返回的 `prompt_tokens` / `completion_tokens` / `total_tokens` / `reasoning_tokens` / `cached_tokens` 累计值（上游未返回 usage 时为 0）。
    - `estimated.unique_conversation`：按会话去重后的对话内容估算 token，按类别拆分：`system`、`user`、`assistant_text`、`reasoning`、`tool_arguments`、`tool_result`、`tool_definitions`。同一个消息在后续请求历史中回显不会重复计数（response 已由 analyzer 记录）。
    - `estimated.context_total`：每次请求发送的完整上下文（历史重复计入）按类别累计，可观察上下文膨胀/压缩。
    - `estimated.output_total`：每次响应生成内容按类别累计。
  - **tools**：每个工具独立统计 `calls`、`completed`、`success`、`failure`、`pending`、`success_rate`、`failure_rate`、`failure_causes`、`schema_errors`、`result_error_kinds`、`argument_tokens_estimated`、`result_tokens_estimated`。失败原因分为：
    - `llm_schema_error`：LLM 生成的调用不合法。`schema_errors` 细分 `unknown_tool`、`invalid_json`、`arguments_not_object`、`missing_required_argument`、`invalid_argument_type`、`invalid_enum_value`（依据请求里声明的 `tools` JSON Schema 做基础校验）。
    - `tool_error`：工具自身返回错误。`result_error_kinds` 细分 `tool_error_marker`（`<system>ERROR:` 或 `ERROR:` 前缀）、`tool_error_result`（JSON 里 `is_error: true` / `ok: false` / `success: false`）、`tool_error_exit_code`（JSON 非零 `exit_code`/`returncode`）、`tool_error_traceback`。
    - 当两者同时出现时优先归类为 `llm_schema_error`。
  - **reasoning**：`blocks`（含非空 reasoning/thinking 的 assistant 响应块数）、`estimated_tokens`、`usage_reasoning_tokens`。
  - **other**：`orphan_tool_results`（找不到对应调用的 tool 结果，例如中途接入已有会话）、`providers_used`、`sessions` 数。

  ### 如何查看单个会话

  在 Markdown 中先看 **Sessions**，在 JSON 中查看 `sessions[session_id]`。每条请求明细都带有对应的会话哈希 ID。多次基准测试使用相同的开场提示时，可以为每次测试设置不同的 `x-kimix-session` 请求头，并在同一次测试的各轮请求中保持一致。如果设置了 `body.user`，它会优先于会话头生效。两者都没有时，系统会按 system 消息和首条 user 消息分组。

  | 想了解的问题 | 查看哪些指标 |
  |---|---|
  | 请求是否正常结束？ | `request_stats` 统计成功、失败、进行中、流式和非流式请求数。成功率只计算已结束的请求。即使请求成功，也可以检查 `finish_reasons` 中是否出现 `length` 或 `content_filter`。 |
  | 哪个提供商实际响应？ | `models` 统计请求的模型别名（含 `auto`），`providers_used` 统计各提供商成功响应的次数。`request_stats` 中的 `fallback_successes` 统计某个候选提供商失败或被跳过后由其他提供商成功响应的请求数。`error_providers`、`error_kinds`、`error_statuses` 分别统计最终失败请求中已知的提供商、错误类型和状态码。 |
  | 时间花在哪里？ | `duration_ms` 从首次请求算到最近一次请求开始或结束，包含请求间隔。`latency_ms` 统计已结束的请求耗时，包含失败请求。`first_output_ms` 统计从请求开始到首次流式输出正文、推理或工具调用的耗时。两类耗时都有样本数、总和、最小值、均值、最大值和最慢请求序号 `slowest_request_index`。 |
  | 上游用量覆盖了多少响应？ | 比较 `tokens.responses_with_usage` 和 `request_stats.ok`。例如 5 次成功响应中只有 2 次上报用量，那么上游合计值仅覆盖这 2 次。`cached_prompt_fraction` 为缓存 token 数除以输入 token 数。`completion_tokens_per_second` 为上报的输出 token 总数除以这些请求的端到端总耗时（秒）。分母缺失或为零时，JSON 返回 `null`，Markdown 显示短横线。 |
  | 上下文是否增长？ | `context` 给出首次、最近一次和峰值输入 token 估算，以及新增用户消息数和历史改写次数。前一次输入历史被缩短或修改都会记为改写，可能来自编辑或压缩。对比 `tokens.estimated.context_total` 和 `unique_conversation` 可了解各类内容的重复输入情况。 |
  | 哪些工具有问题？ | `tools` 提供与全局报告相同的逐工具统计。对照 `tool_call_rounds` 与调用总数，检查待配对调用和 `orphan_tool_results`，再通过 **Tokens and tools by request** 定位带回各工具结果的请求。 |

  上游省略缓存或推理 token 数时，中转层会将其补为零。因此缓存占比为零也可能是上游没有提供缓存明细。

  请求明细超过保留上限后，会话统计仍会保留，最慢请求的序号可能已经没有对应的明细行。`DELETE /middle/analyze` 会同时清空两者。

  ### 说明与限制
  - token 估算使用语言感知字符启发式（ASCII ≈ 4 字符/token，CJK ≈ 1 字符/token，混合 ≈ 3.5 字符/token），不是分词器精确值；计费/配额请参考 `upstream_usage`。
  - 同一会话内通过消息指纹做前缀 diff 去重；历史被大幅重写（如上下文压缩）时，已统计过的消息指纹不会重复计数。
  - 报告不保存原始提示词、模型输出正文、工具参数原文或 key，只保存统计值与少量元数据（消息角色/类别/估算 token）。
  - 请求明细只保留最近 `analyze_max_requests` 条（默认 200），聚合统计不受影响。
  - analyze 相关设置不参与 `config_hash` 计算，因此开启/关闭分析不会让既有 `middle_state.json` 失效。
  - 流式响应的 assistant 消息（content / reasoning / tool_calls 分片与末尾 usage）会被重组后再统计。
  ## 状态持久化

auto 模式状态写入 `_middle.state_path`（默认 `.kimix_cache/middle_state.json`），schema 版本为 `1`，包含游标、pin 表（key 为哈希）、冷却、参数 memo 与学习到的 reasoning-echo 策略。不会持久化提示词、消息、响应体、明文 key 或 Authorization 头。

- 仅在启动时读取一次状态文件，请求热路径不读盘。
- 写入经过防抖（`state_flush_ms`）、原子写，并校验 `config_hash` 与 `saved_at`，避免旧快照或其它配置的进程互相覆盖。
- 状态文件损坏时会重命名为 `middle_state.json.bak-<时间戳>`，启动继续并以空状态运行。
- `persist_state: false` 时只保存在内存。
- `--reset-state` 在启动前删除状态文件；`DELETE /middle/state` 在运行时清空磁盘与内存状态。

## Doctor 与常见问题

```bash
kimix --middle --doctor --config=middle.json
```

`--doctor` 会以 2 秒超时请求 `GET /middle/version`（如配置了 token 会附带 Bearer 头），打印对端版本、端口、别名和配置哈希；连接失败或端口不一致时退出码为 `1`，仅配置哈希不同则告警但返回 `0`。

排查建议：

- **端口被占用**：启动时会明确输出 `port <n> already in use (try --port <n+1>)` 并以非零退出，不打印 traceback。
- **连接失败 / 端口错误**：确认 middle 配置、CLI `--port` 与前端 `url`/`port` 一致；回环 URL 不写端口会访问 80/443。
- **模型不存在**：查看 `GET /v1/models`；`error.middle.available` 会列出 `auto` 和全部别名。
- **确认对端身份**：比对响应头 `X-Kimix-Middle`、`GET /middle/version` 与 `GET /middle/state`。
- **重置自动选择状态**：`kimix --middle --config=middle.json --reset-state`，或 `curl -X DELETE http://127.0.0.1:4098/middle/state`。

## 与多 API Key 轮换的关系

两个独立特性：

- **多 API Key**：一个 provider 端点配置多个 key（`api_key` 数组），在客户端进程内轮换并记录 usage ledger。
- **Middle-End**：一个 OpenAI 端点后面挂多个 provider/URL/模型，在独立进程的 HTTP 层轮换。

middle 不读取、不修改、不 import 多 API Key 相关模块。如果某个上游确实要多账号，请拆成多个别名：

```json
{
  "first_model_a": { "url": "https://api.example.com/v1", "model": "model-x", "api_key": "sk-a" },
  "first_model_b": { "url": "https://api.example.com/v1", "model": "model-x", "api_key": "sk-b" }
}
```

## v1 限制

- 上游必须支持 OpenAI Chat Completions（`openai_legacy`）；不代理 Messages、Responses、Embeddings 或 legacy Completions。
- `n > 1` 会被压成 `1` 并告警。
- 中间层不保存对话状态，客户端每轮仍需发送完整历史。
- 回环绑定时强制校验 Host/Origin；上游重定向一律拒绝。
- 单次流式响应最多只允许一次中途热切换。
