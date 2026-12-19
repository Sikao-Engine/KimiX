# Review — bottom-of-loop API-key rotation guard

Scope: `src/kimix/utils/api_key_guard.py`, `kimi-cli/src/kimi_cli/llm.py`,
`kimi-cli/src/kimi_cli/config.py`, `src/kimix/utils/config.py`,
`src/kimix/utils/api_keys.py` (tail), `tests/test_api_key_guard.py`,
`tests/test_api_key_cmdcode2_e2e.py`.

Method: read-only. `uv run pytest tests/test_api_key_guard.py -q` → 28 passed.
Also ran `tests/test_api_key_{rotation,review_regressions,failover,server_rotation,usage}.py`
(93 passed) and `kimi-cli/tests/core/test_create_llm.py` (60 passed, 1 skipped).
Every claim below was reproduced with a throwaway script under `/tmp` (no repo
files modified, no paid network calls).

Legend: **BLOCKER** = the stated goal is not met / can corrupt state;
**MAJOR** = real defect with visible impact; **MINOR** = latent or cosmetic;
**NIT** = taste.

---

## BLOCKER 1 — The rotation is not sticky: `_api_key` goes stale, so after one
successful switch the *next* step goes back to the spent account and the guard
alternates forever (`api_key_guard.py:115-132`, `api_keys.py:453-477`)

`install_api_key_on_provider` mutates **only** `client.api_key`. It never
touches `provider._api_key`, which is the value `OpenAICompatibleProviderMixin`
(and `Anthropic`, `XAI`, `GoogleGenAI`) uses to **construct a fresh client**:

```python
# kosong/chat_provider/openai_common.py:236-247 (client property)
if self._client_instance is None:
    self._client_instance = create_openai_client(api_key=self._api_key, ...)
```

The guard mutates `self.inner`, but `KimiSoul` never calls `generate` on that
object. It calls it on a **per-step clone** produced by
`with_output_budget_cap` → `clone_provider_with_generation_kwargs` →
`copy.copy` (`kimisoul.py:2617`, `llm.py:166-233`, `openai_common.py:650-663`).
`copy.copy` copies the `_client_instance` *slot*, which, for the very first
request, is still `None`. So:

1. step 0: the clone lazily builds `AsyncOpenAI(api_key=self._api_key)` — the
   spent key — the guard rotates the clone's client to the good key, request
   succeeds, `_cached_index = 1`, `_api_key` still `"spent"`.
2. step 1: a **new** clone is made from the same parent, whose
   `_client_instance` is still `None` and whose `_api_key` is still `"spent"`.
   A brand-new client is built on the **spent** key. `_cached_index` is 1, so
   `_next_index` returns 0 → the guard rotates to the *other* (already known
   spent) key, and `_cached_index` goes back to 0.

Reproduced end-to-end through the real `create_llm` + real `OpenAILegacy`
(client factory patched, everything else production code):

```
step 0: attempts=['spent', 'good'] cached_index=1 -> OK
step 1: attempts=['spent', 'spent'] cached_index=0 -> APIStatusError
step 2: attempts=['spent', 'good'] cached_index=1 -> OK
step 3: attempts=['spent', 'spent'] cached_index=0 -> APIStatusError
```

So **every other step of a live session fails**, and the failure is a 429 the
soul will retry with backoff — i.e. exactly the "the top level must not feel it"
guarantee this increment was written for is broken on step 1, not step 0. It
also thrashes the persisted `_cached_index` between 0 and 1 once per step
(see MINOR 4), so the *next process* can start on the spent account again.

Note the guard's `tried` set cannot save it: it is created fresh per
`generate` call, and it starts by recording the *current* `_cached_index` (1),
so index 0 is "untried" from its point of view.

Fix (verified working, alternation disappears):

```python
# api_keys.install_api_key_on_provider: also sync the constructor field
try:
    if hasattr(chat_provider, "_api_key"):
        chat_provider._api_key = api_key      # copy.copy clones read this
except Exception:
    pass
```

plus, at the top of `ApiKeyRotationGuard.generate`, re-assert the key the
*shared* dict now points at before every attempt (this also fixes BLOCKER 2):

```python
keys = api_keys(self.provider_dict)
idx = resolve_index(self.provider_dict)
if 0 <= idx < len(keys) and keys[idx]:
    install_api_key_on_provider(self.inner, keys[idx])
```

With both applied the trace becomes `['spent','good']`, then `['good']`,
`['good']`, `['good']`.

---

## BLOCKER 2 — Two sessions sharing one provider dict fight over `_cached_index`;
the winner's key is never installed on the loser's client
(`api_key_guard.py:102-150`)

`_cached_index` is process-global (it lives on the shared `provider_dict` that
`base._default_provider`, the planner deep-copy source, and every session's
`custom_config["provider_dict"]` point at), but each `ChatProvider` has its own
`client`. `_next_index` computes candidates from `resolve_index(provider_dict)`,
i.e. from whatever *another* session last did — not from the key the wrapped
client is actually using.

Reproduced: sub-agent (own client, same dict) rotates 0→1 and succeeds; the main
session, still holding the spent key, then fails **without ever trying the good
key**:

```
sub:  OK:keyB  | dict index: 1
main: APIStatusError: You've reached your 5-hour usage limit.
      calls: ['keyA', 'keyA']   dict index: 0
```

The guard tried index 0 twice and never touched index 1, because after
`tried.add(resolve_index(...))` (=1) `_next_index` starts at `(1+1)%2 = 0` and
stops there. `_apply(0)` re-installs the *spent* key and returns True →
"rotated". A correct implementation must (a) always install the dict's current
good index first (fix in BLOCKER 1) and (b) seed `tried` from the **live client
key**, not from the shared index.

This is not hypothetical: `subagent`, planner (`build_planner_provider_dict` is a
deep-copy of the same dict), supervisor, and background compaction all share the
provider dict by design; that is exactly the scenario the feature exists for.

---

## BLOCKER 3 — A streamed quota error is NOT caught by the guard; the "silent
switch" fails for the most likely Command Code failure mode
(`api_key_guard.py:152-169`)

This was flagged as "the most important question". Answer: the guarantee holds
for errors raised **inside** `chat_provider.generate` and does **not** hold for
errors raised while the returned stream is iterated.

Verified in `kosong/_generate.py:167-235`: `stream = await chat_provider.generate(...)`
is wrapped in the guard's `try`. The `async for part in stream:` loop at line
180 is **not**. Errors raised there propagate to the caller with no rotation.

Two concrete paths raise from inside the stream:

1. `openai_common._convert_stream_response` (line 1237-1243) converts
   `OpenAIError`/`httpx.HTTPError` → `ChatProviderError`, and the tolerant
   chunk iterator turns an SSE `{"error": {...}}` payload into
   `openai.APIError` → `ChatProviderError("Error: …")` (lines 480-497, 519-534).
2. `anthropic.AnthropicStreamedMessage._convert_stream_response`
   (line 882-885) does the same.

Command Code documents exhaustion as a *message* in the body, so a spent
mid-stream account surfaces as `ChatProviderError("Error: You've reached your
5-hour usage limit…")` **after** `generate` already returned a stream object.
Reproduced with a stream that yields one part then raises:

```
escaped: ChatProviderError  Error: You've reached your 5-hour usage limit…
guard calls: 1   index: 0        <- guard never ran
```

It is worse than "not caught": `should_rotate_api_key` returns **False** for
that exact error, so even a guard placed correctly would decline to rotate:

```
should_rotate(ChatProviderError("Error: You've reached your 5-hour usage limit.")) -> False
should_rotate(ChatProviderError("Error: Insufficient credits."))                    -> False
should_rotate(ChatProviderError("Error: rate limit exceeded"))                      -> False
```

Cause: `_THROTTLE_MARKERS` is only consulted for `APIStatusError` with a status
in `_THROTTLE_MARKER_STATUS_CODES` (`api_keys.py:324-334`); a bare
`ChatProviderError` (no status) falls through all branches. Note the parallel
`kimi_cli.soul.kimisoul.is_rate_limit_error` *does* classify the message-only
case — the two classifiers disagree.
(Tangent worth flagging: for "rate limit" it returns **True** in kimisoul but
**False** in `should_rotate_api_key`, so the same error retries without rotating,
and the retry burns the same spent account with backoff.)

Fix: (a) wrap the returned stream too — return a proxy whose `__aiter__`
retries `generate` on a rotate-worthy mid-stream error (needs care: parts
already emitted; at minimum catch it for the *first* part or when no complete
tool call was delivered), and (b) add a marker branch for
`ChatProviderError`/non-status errors that have no `status_code`:

```python
message = str(candidate).lower()
if not isinstance(candidate, APIStatusError) and any(m in message for m in _THROTTLE_MARKERS):
    return True
```

---

## MAJOR 4 — `isinstance(provider, RetryableChatProvider)` is now `False`, which
silently disables connection recovery for every guarded provider
(`api_key_guard.py:68-88`, `kimisoul.py:3543`)

`ApiKeyRotationGuard` uses `__getattr__`, which CPython's
`runtime_checkable` `Protocol.__instancecheck__` does **not** consult
(it walks static attributes). Measured against the real classes:

```
isinstance(inner OpenAILegacy, ChatProvider)            -> True
isinstance(guard,            ChatProvider)              -> False
isinstance(inner, RetryableChatProvider)                -> True
isinstance(guard, RetryableChatProvider)                -> False
isinstance(guard, Kimi)                                 -> False
```

Consequences:

* `kimisoul.py:3543` `if not isinstance(chat_provider, RetryableChatProvider): raise`
  now always raises, so `on_retryable_error` (client rebuild after a dropped
  connection) never runs on a multi-key provider. A single dropped connection
  becomes a step failure instead of a silent reconnect. This is a **behavioural
  regression for multi-key configs only**, which is the worst possible split.
* `kimi_cli/auth/oauth.py:1526/1532` `assert isinstance(runtime.llm.chat_provider, Kimi)`
  now fires whenever the provider is both guarded and OAuth-backed. Whether it
  can happen depends on the config (OAuth providers are normally single-key and
  `wrap_chat_provider` returns the original for `api_key_count <= 1`), but a
  `kimi` OAuth config with a two-element `api_key` array trips a hard
  `AssertionError` inside `ensure_fresh` during a 401.
* `wire/server.py:618`, `read_media.py:486` silently take the non-`Kimi` branch
  (user-agent header patch and video upload are skipped) rather than crashing.

The docstring at `api_key_guard.py:70-74` claims "drop-in replacement"; that is
false for every `isinstance` probe in the codebase.

Fix: give the guard a `__class__` property delegating to the inner provider
(verified: `isinstance(proxy, RetryableChatProvider)` and
`isinstance(proxy, Kimi)` then become `True`, while `type(proxy)` stays the
guard), or (safer for the `isinstance(..., Kimi)` call sites) do not wrap at all
and instead install the rotation on the provider instance via a `generate`
closure the way `_wrap_generate_with_loop_detection` already does — the codebase
already has that pattern and it is `isinstance`-transparent.

Note: `_GUARDED_ATTR` / `_GUARD_PROVIDER_ID_ATTR` (`api_key_guard.py:61-65`) are
declared and documented as the double-wrap markers, but **nothing ever reads or
writes them**; the real check is `isinstance(chat_provider, ApiKeyRotationGuard)`.
Dead constants (NIT-level on their own, but the comment describes a mechanism
that does not exist).

---

## MAJOR 5 — `except BaseException` retries `asyncio.CancelledError`, so one
`interrupt_agent` / Ctrl-C burns the whole account list and rewinds the index
(`api_key_guard.py:167`)

`BaseException` covers `CancelledError`, `KeyboardInterrupt`, `GeneratorExit`.
`should_rotate_api_key` walks the `__context__`/`__cause__` chain
(`api_keys.py:251-268`), so it happily classifies a cancellation that was raised
*while handling* a connection error as retry-worthy:

```
should_rotate(CancelledError with __context__=APIConnectionError) -> True
```

Reproduced with a 4-key dict whose provider raises
`CancelledError` from inside an `except APIConnectionError` block:

```
CancelledError propagated after 4 attempts: ['k0','k1','k2','k3']
dict index: 3      # and 4 writes to the config file
```

So a single user cancel issues 4 HTTP requests and lands the persisted index on
the last account — a good account can be skipped and, because of BLOCKER 1, the
next step starts from a key that was never proven to work. Also `except
BaseException` + `raise` is fine for `KeyboardInterrupt` only by accident; if a
future account ever "succeeds" at swallowing cancellation, `generate` would
return normally from a cancelled task.

Fix:

```python
except (asyncio.CancelledError, KeyboardInterrupt, GeneratorExit):
    raise
except Exception as error:
    ...
```

and drop the `TimeoutError`→rotate equivalence for pure cancellations (see NIT 2).

No infinite loop exists once that is done: `_rotate` adds one index to `tried`
per iteration and `_next_index` returns `None` when all `count` indices are
tried, so the loop is bounded by `api_key_count` extra attempts. Verified with
`_cached_index` values `-3, 7, "2", None, True` and with duplicate keys
`["a","a"]`: exactly 3 / 2 calls, no hang. The duplicate-key case is *harmless
but wasteful* — the same credential is retried once (`calls == 2`) because
identity is by index, not by key; dedupe on the key string if you care.

---

## MAJOR 6 — The per-step clone drops the guard's parent, so the guard rotates a
provider whose kwargs are *not* the ones in the request
(`llm.py:166-233`, `api_key_guard.py:177-185`)

`with_output_budget_cap` is called on **every** step
(`kimisoul.py:2617`). With the guard in place the sequence is
`guard.with_generation_kwargs(max_tokens=…)` → `inner.with_generation_kwargs`
→ `clone_provider_with_generation_kwargs` rebinding loop detection. Measured
invariants on the resulting object:

```
rp type                ApiKeyRotationGuard
rp.inner is llm_provider.inner   False
rp.inner.__dict__['_client_instance'] is None        # parent has never run
```
(`llm.py:204-233` already documents that a naive `copy.copy` leaves `generate`
bound to the *original* provider; the same class of bug now applies to the key.)

Two real effects:

* `install_api_key_on_provider` mutates the clone's client; the parent's client
  (and `_api_key`) are untouched, which is the root cause of BLOCKER 1.
* the loop-detection wrapper on the clone is re-installed **by
  `clone_provider_with_generation_kwargs`**, and its `_loop_detection_state`
  holds a *bound method of the clone*; that path is fine, but note that
  `guard.with_generation_kwargs` bypasses `clone_provider_with_generation_kwargs`
  entirely, so `_loop_detection_state` is preserved only because the inner
  provider's `with_generation_kwargs` is the low-level `apply_generation_kwargs`.
  Any provider whose `with_generation_kwargs` is not `apply_generation_kwargs`
  (e.g. `compat` subclasses that rebuild kwargs, `Kimi.with_extra_body`) will
  silently lose the guard's rotation or the loop detection.

Also inconsistent: the guard overrides `with_thinking` and
`with_generation_kwargs` but **not** `with_parallel_tool_calls` or
`with_extra_body`. Measured: `guard.with_parallel_tool_calls(True)` returns a
bare `OpenAILegacy` — unguarded. `create_llm` calls
`.with_parallel_tool_calls(enabled=True)` *before* wrapping, so today it does
not bite; but `kimi_cli/llm.py:1104` calls `with_extra_body` after
`with_thinking` and before the wrap, and `subagents/builder.py` →
`clone_llm_with_model_alias` → `create_llm` re-enters `create_llm` with the
*same* `provider` object, so the guard is rebuilt — consistent, but a future
`.with_parallel_tool_calls()` on `runtime.llm.chat_provider` would drop it.

Fix: implement `with_parallel_tool_calls` / `with_extra_body` on the guard the
same way as `with_thinking`, or delegate generically:

```python
def __getattr__(self, name):
    attr = getattr(self.inner, name)
    if callable(attr) and name.startswith("with_"):
        return lambda *a, **k: ApiKeyRotationGuard(attr(*a, **k), self.provider_dict)
    return attr
```

---

## MAJOR 7 — `_cached_index` is persisted on *every* switch with no
compare-and-swap, so an unused / stale dict silently overwrites a working one
(`api_key_guard.py:128-131`, `api_keys.py:210-245`)

`persist_cached_index` reads the file, sets `_cached_index`, atomically
replaces. It never checks that the file's `api_key` array is the one this
in-memory dict came from, and it holds only a **threading** lock — no
cross-process lock (unlike `auth/oauth.py`, which does use a cross-process lock
for exactly this reason).

Reproduced — main session reaches index 2, then a planner copy (index 1, same
`_source_path`) writes 1 back:

```
file after main -> 2 | root: 2
planner persisted: True -> file now 1  (main thinks 2)
```

Because `build_planner_provider_dict()` (`prompting.py:1457`) and
`compaction_provider.build_compaction_llm()` (`compaction_provider.py:52`) hand
out **copies that keep `_source_path`/`_source_root`** (verified: the deep copy
and the shallow `dict()` copy both keep both keys), a planner or compaction
session on the *same* file will rewrite the main session's index. Two `kimix`
processes doing the same is a plain lost update. Combined with BLOCKER 1's
alternation this file is rewritten on essentially every step.

Fix: write only if `data.get("api_key") == provider_dict.get("api_key")`, keep a
per-`(path)` cross-process lock (reuse `_CrossProcessLock`), and debounce (skip
the write when the on-disk value already equals the target — it does have that
check, but it does not help the last-writer-wins case).

Positive finding: the write itself **is** crash-safe — `atomic_write_bytes`
does temp-sibling + `os.replace` with a bounded Windows sharing-violation retry
(`kimi_cli/utils/io.py:83-115`, `:63-80`), and a missing/unwritable file costs
only the write (`except OSError … return False`), verified by
`test_rotation_survives_an_unwritable_config_file`. The array cannot "shrink"
under it in the dangerous sense: `set_cached_index` applies `% count` against
the *current* in-memory count, and `_apply` bounds-checks `0 <= index < len(keys)`
before installing, so a shrunk array yields `False` rather than a wrong index.

---

## MINOR 8 — `_kimix_provider_dict` breaks `==` on `Config`/`LLMProvider`; it is
otherwise correctly private (`config.py:90`, `utils/config.py:1110`)

Verified good: it does **not** appear in `model_dump`, `model_dump_json`,
`model_json_schema`, or `repr` (the secret stays `'**********'`), so it is not
leaked into `error_log._llm_section` (which uses `_model_dump`) or into
`save_config`. It survives `model_copy()` and `copy.copy()` (same object) but
not `model_copy(deep=True)` (a deep copy), and `model_validate(model_dump())`
loses it silently — which is the *intended* "plain file configs have `None`"
behaviour.

What does break: pydantic v2 includes private attributes in `__eq__`.

```
LLMProvider(...) == LLMProvider(...)                                  -> True
a._kimix_provider_dict = {...}                                        -> a == b is False
Config.model_validate(cfg.model_dump()) == cfg (private set)          -> False
```

`kimi-cli/tests/core/test_config.py:15,20` assert `config == get_default_config()`;
they pass today only because those configs are loaded from a plain file. Any
kimix-side test or future assertion comparing a `_create_config()` result with a
round-tripped `Config` will fail for a confusing reason. There is no `__eq__`
customisation or `# noqa` documenting this. Consider storing the dict on the
`LLM`/`Runtime` instead of on the pydantic model, or add
`model_config = ConfigDict(private_attribute_equality=False)` semantics via a
custom `__eq__` — or at minimum a comment on the field and a test pinning it.

Everything else about item 4 of the brief checks out: `getattr(provider,
"_kimix_provider_dict", None)` returns `None` for providers built by
`acp/server.py` and `auth/oauth.py` (they never set it), so
`_wrap_generate_with_api_key_rotation` is a no-op there. Confirmed by running
`create_llm` with a plain `LLMProvider` — the returned provider is the
unwrapped `OpenAILegacy`.

---

## MINOR 9 — Google GenAI / Vertex providers are silently unrotatable
(`api_keys.py:436-450`)

`_provider_client` probes `client` then `_client` and requires
`hasattr(candidate, "api_key")`. Measured:

```
_provider_client(GoogleGenAI(...)) -> None
GoogleGenAI instance has attribute `api_key`?      False
genai.Client has attribute `api_key`?              False
```

So `install_api_key_on_provider` returns `False`, `_apply` returns `False`, and
`_rotate` marks the index tried and moves on; with two Gemini accounts no
rotation ever happens and the original error propagates — i.e. the feature is
silently inert for `google_genai`/`vertexai`/`gemini`. `wrap_chat_provider`
still wraps them (it only checks `api_key_count`), which also costs them the
`RetryableChatProvider` path (MAJOR 4). Either teach `install_api_key_on_provider`
the genai field name (the client keeps the key in `_api_key` on the
`google.genai.Client`, not `api_key`) or skip wrapping when
`_provider_client(chat_provider) is None`.

---

## MINOR 10 — A failed install still mutates nothing but still reports "rotated"
never; but an *empty* entry does skip a live account silently
(`api_key_guard.py:115-132`)

`_apply` returns `False` for `not key` (a blank array element) and `_rotate`
then marks that index tried. `normalize_api_keys` already drops blanks from
`api_keys()`, so `keys[index]` can never be `""` for an index produced by
`_next_index` (which counts the normalised list) — the branch is dead, but it
is dead in a way that *looks* like it protects against a hole it cannot see. Not
a bug today; it becomes one the moment `api_keys()` and `len(keys)` diverge.

More importantly: `_rotate` returns `True` as soon as `_apply` succeeds, i.e. as
soon as the *key was written on the client* — never as soon as the account is
*proven good*. That is correct for retry semantics, but it means the persisted
`_cached_index` records "the account we are about to try", not "the account that
last worked", contradicting the module docstring
(`api_keys.py:16-17`: "starts on the account that last worked"). With BLOCKER 1
that difference is exactly what makes the next process start spent.

---

## MINOR 11 — `_next_index` / `_rotate` ignore the live client key, and the
`while index is not None and index not in tried` guard is redundant
(`api_key_guard.py:134-150`)

`_next_index` never returns an index already in `tried`, so the extra
`and index not in tried` is dead. Harmless, but it hides the real invariant
("`tried` only ever grows inside `_rotate`"). Also, the guard's notion of
"current" comes from `resolve_index(provider_dict)` rather than from
`provider_api_key(self.inner)` — `provider_api_key` is written for exactly this
(`api_keys.py:480-492`) and is otherwise **unused by production code** (only the
unit tests call it). Dead API + wrong source of truth is the same defect as
BLOCKER 2.

---

## MINOR 12 — `TimeError`-shaped false positives in `should_rotate_api_key`
(`api_keys.py:337`)

`isinstance(candidate, (asyncio.TimeoutError, TimeoutError))` — on Python 3.11+
`asyncio.TimeoutError is TimeoutError`, so the tuple is redundant; more
importantly `asyncio.TimeoutError` is *also* what an `asyncio.timeout()` context
raises for an unrelated slow *tool*, so any timeout anywhere in the chain is
treated as "the account is spent". Given the guard only ever sees errors from
`generate`, the practical risk is low — flagged for completeness.

Related, and worth an explicit "suspicion checked, unfounded" note: I could not
find a path where a *non*-key-related error gets classified as rotate-worthy and
then permanently burns the account list, because `_rotate` only persists on a
successful `_apply` and every candidate is tried at most once per `generate`
call. The `400/404/422` exclusions in `_THROTTLE_MARKER_STATUS_CODES` are
correct and are pinned by tests.

---

## MINOR 13 — `install_api_key_on_provider` / `provider_api_key` are missing
from `__all__` (`api_keys.py:38-55`)

Measured: `"install_api_key_on_provider" in api_keys.__all__` → `False`,
`"provider_api_key" in __all__` → `False`. Every other public helper in that
module is exported; `from kimix.utils.api_keys import *` (used in tests and
plausibly downstream) silently loses them.

---

## NIT 14 — `PrivateAttr` import churn and dead code

* `kimi_cli/config.py` now imports `Any` and `PrivateAttr` only for the new
  field; fine, but the field is `dict[str, Any] | None` while the docstring says
  the schema "cannot represent" the array — it can, it just does not. Consider
  `_kimix_provider_dict: dict[str, Any] | None = PrivateAttr(default_factory=dict)`
  or a small `MultiAccount` model so the *type* documents the shape.
* `api_key_guard.py:58-65`: two module constants, a comment each, zero users.
* `api_key_guard.py:145` `self.provider_dict.get("url", "")` — every other call
  site accepts `base_url` too; a provider dict built from a `base_url` config
  logs `""`. Trivial, but it is the only place the two keys diverge.

---

## NIT 15 — Import direction is fine; plain `kimi-cli` still works

Checked item 5 of the brief explicitly: `_wrap_generate_with_api_key_rotation`
imports `kimix.utils.api_key_guard` **inside** the function (lazy), and
`kimix.utils.api_key_guard` imports only `kimix.utils.api_keys` at module level,
which imports `kosong.chat_provider` (already loaded by `kimi_cli.llm`). No
cycle. Simulated "kimix not installed" by making `import kimix*` raise: the
function returns the provider unchanged, no exception. Safe.

One asymmetry worth noting: `llm.py:400-403` swallows **any** `Exception` from
the import, including a genuine `ImportError` inside kimix (a broken release
would silently disable rotation for everyone with no log line). Add
`logger.debug(..., exc_info=True)` like `wrap_chat_provider` does.

---

## Test quality (item 8)

**Good.** `tests/test_api_key_guard.py` (28 tests, all pass) is not tautological:
`test_generate_switches_account_silently` asserts a concrete return value,
`provider.calls == 2` and the resulting index; `test_generate_reraises...`
asserts exactly 2 calls so an infinite loop would fail it;
`test_generate_does_not_retry_a_deterministic_error` proves the 400 policy;
`test_rotation_persists_the_new_index` reads the file back;
`test_rotation_survives_an_unwritable_config_file` proves failure isolation. The
fake provider models the real `copy.copy`-based `with_generation_kwargs`, which
is the right shape.

**Gaps that let the blockers through.**

1. Every guard test drives `guard.generate(...)` **directly**. No test builds
   the provider through `create_llm` and then calls it the way `KimiSoul` does
   (`with_output_budget_cap` → `generate`). That single missing test is why
   BLOCKER 1, BLOCKER 2 and MAJOR 6 are all invisible.

   Suggested test: build via `create_llm`, then run two consecutive steps
   through `with_output_budget_cap`, asserting the *second* step makes exactly
   one HTTP call on the good key.
2. `_FakeProvider.client` is a plain attribute that is **never** rebuilt, so the
   stale-`_api_key` / lazy-client mechanism cannot be represented. Make the fake
   mimic `openai_common`: `_api_key` + a `client` property that constructs from
   `_api_key` on first access.
3. `test_guard_survives_the_sdk_copy_path` asserts only
   `isinstance(clone, ApiKeyRotationGuard)`; it does not assert that the clone's
   *client* is the one that gets the new key.
4. No test asserts `isinstance(guard, RetryableChatProvider)` — the property that
   MAJOR 4 silently breaks.
5. No test covers a `CancelledError` (MAJOR 5) or a mid-stream error
   (BLOCKER 3). `test_generate_rotates_on_connection_failure` uses
   `APIConnectionError` raised from `generate`, which is the easy case.

**Identity bug — verified fixed.** `test_api_key_cmdcode2_e2e.py` no longer
copies defensively on the rotate path: `_two_account_copy` builds the dict,
`_provider_dict_for` returns `orjson.loads(path.read_bytes())` and passes that
same object into `_run_turn` → `_create_session_async(provider_dict=...)` →
`_create_config`, which stores the *identical* object on
`cfg.provider._kimix_provider_dict`; the assertions then read
`api_keys_mod.resolve_index(provider_dict)` and the file. The docstring at
lines 99-102 documents the requirement. **This specific bug is gone.**
The one place a copy survives is `test_guard_is_not_installed_for_a_single_account_config`
(`single = dict(data)`, line 296) — correct there, since it asserts the
single-key no-wrap path.

**Meaningfulness of the dead-key simulation — questionable.** `_DEAD_KEY =
"user_not_a_real_account_" + "0"*48` and the comment claims "Command Code answers
an unknown token with 401 or a dropped connection, both of which the guard
treats as switch-worthy". That is an *assumption about a third party*, never
asserted by a test, and it is the load-bearing assumption of the whole e2e
suite: if the gateway answers a bogus token with `400 invalid_api_key` — which
the very next test (`test_provider_serves_usage_only_per_completion`) shows is a
well-travelled code path on this endpoint — the guard correctly refuses to
rotate and `test_spent_account_is_switched_silently_inside_the_loop` fails for
the wrong reason. Worse, the dead-key path is exactly the one that would need
`should_rotate_api_key` to say `True` for an *unauthenticated* error, and the
suite never pins the observed status/message. Add
`test_dead_key_is_retry_worthy_and_live_key_is_not`: one real request with
`_DEAD_KEY`, assert the resulting `APIStatusError.status_code` is in
`_ROTATE_STATUS_CODES` (or the message matches a throttle marker).

Also: `test_spent_account_is_switched_silently_inside_the_loop` asserts
`resolve_index(provider_dict) == 1` after the turn, but `prompt_async` runs the
**turn-level** failover too (`prompting.py:1096` `while await
_rotate_api_key_after_failure(...)`), which also sets `_cached_index`. So the
assertion cannot distinguish "the guard rotated" from "the guard failed and the
old turn-level path rotated". It is not tautological (the file write is checked
too) but it is *not* a proof of the new increment. The only assertion that really
belongs to this feature is `outcome["guard"] is True` in
`test_real_session_is_guarded_and_uses_the_active_account`. Consider asserting on
a call count / a captured exception instead, or run the turn on a path where
turn-level rotation is disabled.

**Cost/CI concern.** `test_api_key_cmdcode2_e2e.py` has `test_both_real_accounts_authenticate`,
`test_provider_serves_usage_only_per_completion`, `test_models_route_is_public_so_it_cannot_authenticate`
and three live turns that are **not** marked `slow` and only skip when the config
file is missing or `KIMIX_E2E_REAL_PROVIDER=0`. On this machine `D:/cmdcode2.json`
exists, so a bare `uv run pytest tests/` will make **paid network calls** —
`test_usage_ledger_...` and the sub-agent turn even make two. `test_models_route_is_public...`
issues an unauthenticated GET with the fake key on every run. Compare
`tests/test_api_key_real_provider.py:106`, which uses `@pytest.mark.skipif`.
`pytest.ini_options` in `pyproject.toml` defines the `slow` marker but nothing
in the new file uses it. Recommend `@pytest.mark.slow` + an explicit opt-in env
(`KIMIX_E2E=1`), not opt-out.

**Hygiene.** `tests/test_api_key_cmdcode2_e2e.py` hard-codes an absolute
Windows path (`Path("D:/cmdcode2.json")`, line 47); an env override exists but
the default is machine-specific. `_provider_dict_for` calls the private
`config_mod._load_and_set_provider`, which mutates the module-global
`base._default_provider` / `base._default_sub_providers` and is **never
restored** — a live test therefore leaks a two-account provider into every later
test in the session. That also means a failure in one live test can change the
`api_key_count` seen by an unrelated unit test.

---

## Explicitly-unfounded suspicions (checked, nothing wrong)

* **`model_dump` / logs / ORJSON leak of `_kimix_provider_dict`** — no. Private
  attrs are excluded from `model_dump`, `model_dump_json`, JSON schema and
  `repr`; `error_log` and `llm_request_recorder` read named attributes only.
  Verified by running all of them.
* **Key leakage into logs/errors** — no. `persist_cached_index` logs nothing;
  the guard logs only the index and `url[:]`; `mask_api_key` exists and is used
  by the report path; `_ledger_key` hashes `(url, key)` with xxhash rather than
  storing the key. The installed-key marker `_kimix_installed_api_key` is a
  plain str on the provider but is never logged.
* **`on_retryable_error` broken by the guard** — the *method* is reachable
  through `__getattr__` and works if called; what is broken is the `isinstance`
  gate in front of it (MAJOR 4), not the method.
* **`model_parameters` broken** — no; `__getattr__` reaches it and it returns
  the same dict. Verified on a real `OpenAILegacy`.
* **Loop detection lost through the guard** — no; verified end-to-end that a
  600-part stream still raises `LoopDetectedError` through the guard.
* **`_cached_index` out of bounds / negative / non-int** — handled correctly;
  `cached_index()` normalises `bool`/`str`/garbage and `resolve_index` mods by
  count. Exercised with `-3, 7, "2", None, True`.
* **Empty `api_key` array / single key** — `wrap_chat_provider` returns the
  provider unchanged, so single-account configs are byte-identical. Verified
  `is provider` on the object identity, not just equality.
* **Circular import at call time** — none (NIT 15).
* **Unbounded resource use** — none; the retry loop is bounded by
  `api_key_count`, and the config write is a single small JSON.
* **Windows-specific file issues** — the only write path goes through
  `atomic_write_bytes`, which retries `os.replace` on `winerror 5/32/33` with
  backoff (NIT: no `os.fsync` on the temp file before replace, unlike
  `atomic_json_write` in the same module, so a hard power loss can leave a
  zero-length file — low risk for a 3-key config, but the sibling helper in the
  same file does fsync and this one does not).

---

## Suggested order of work

1. BLOCKER 1 + 2 (same fix: sync `_api_key`, re-assert the shared index at the
   top of `generate`, seed `tried` from the live client key). Add the
   `create_llm` + `with_output_budget_cap` + two-consecutive-steps test.
2. BLOCKER 3 (stream-time rotation + `ChatProviderError` marker classification).
3. MAJOR 4 (`__class__` property or a `generate`-closure wrap).
4. MAJOR 5 (`except Exception` + explicit re-raise of the three control-flow
   exceptions).
5. MAJOR 7 (compare-and-swap on the `api_key` array + cross-process lock).
6. MAJOR 6 (`with_*` passthrough), MINOR 8 (`__eq__`), MINOR 9 (genai),
   then the test/CI hygiene items.