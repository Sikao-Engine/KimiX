"""AST-sandboxed async browser program runner (``browser_use(action="run_script")``).

Executes multi-step browser automation programs against a curated Playwright-style
``page`` facade whose live locators auto-wait and re-resolve against the live DOM,
keeping intermediate DOM reads out of conversation history.
"""

from __future__ import annotations

import ast
import asyncio
import textwrap
from typing import Any

import orjson

from kimi_cli.tools.browser_use.policy import (
    BrowserPolicyError,
    enforce_origin_policy,
    url_for_output,
    validate_navigation_url,
)

_MAX_AST_NODES = 1_500
_MAX_LOG_LINES = 100
_MAX_RESULT_BYTES = 32 * 1024
_MAX_SLEEP_SECONDS = 10.0

_FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "__builtins__",
        "__loader__",
        "__spec__",
        "__package__",
        "__file__",
        "__name__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "type",
        "object",
        "super",
        "memoryview",
        "classmethod",
        "staticmethod",
        "property",
    }
)


class BrowserScriptError(RuntimeError):
    """Raised when a browser program violates sandbox rules or fails at runtime."""

    def __init__(self, message: str, code: str = "script_error") -> None:
        super().__init__(message)
        self.code = code


def _wrap_script_as_coro(source: str) -> str:
    dedented = textwrap.dedent(source).strip()
    if not dedented:
        raise BrowserScriptError("Script must not be empty.", "empty_script")
    body = textwrap.indent(dedented, "    ")
    return f"async def __browser_program__(page, args):\n{body}\n"


def validate_browser_script_ast(source: str) -> ast.Module:
    """Parse and AST-validate *source* under strict browser-program sandbox rules."""
    wrapped = _wrap_script_as_coro(source)
    try:
        tree = ast.parse(wrapped, filename="<browser_program>", mode="exec")
    except SyntaxError as exc:
        raise BrowserScriptError(
            f"Browser script syntax error: {exc}", "script_syntax_error"
        ) from exc

    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > _MAX_AST_NODES:
            raise BrowserScriptError(
                f"Browser script exceeds maximum AST size ({_MAX_AST_NODES} nodes).",
                "script_too_large",
            )
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise BrowserScriptError(
                "Imports are not allowed in browser_use run_script.", "script_sandbox_violation"
            )
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("__") or node.attr.endswith("__")
        ):
            raise BrowserScriptError(
                f"Access to dunder attribute `{node.attr}` is not allowed in run_script.",
                "script_sandbox_violation",
            )
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            raise BrowserScriptError(
                f"Use of `{node.id}` is not allowed in run_script.",
                "script_sandbox_violation",
            )
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise BrowserScriptError(
                "global/nonlocal statements are not allowed in run_script.",
                "script_sandbox_violation",
            )
    return tree


class ScriptLocator:
    """Safe Playwright-style auto-waiting locator facade supporting snake_case and camelCase."""

    __slots__ = ("_loc",)

    def __init__(self, loc: Any) -> None:
        self._loc = loc

    async def click(self, **kwargs: Any) -> None:
        allowed = {k: v for k, v in kwargs.items() if k in {"button", "click_count", "delay", "force", "timeout"}}
        await self._loc.click(**allowed)

    async def fill(self, value: str, *, timeout: float | None = None) -> None:
        kw = {"timeout": timeout} if timeout is not None else {}
        await self._loc.fill(str(value), **kw)

    async def type(self, text: str, *, delay: float = 0.0, timeout: float | None = None) -> None:
        kw: dict[str, Any] = {"delay": delay}
        if timeout is not None:
            kw["timeout"] = timeout
        await self._loc.type(str(text), **kw)

    async def press(self, key: str, *, timeout: float | None = None) -> None:
        kw = {"timeout": timeout} if timeout is not None else {}
        await self._loc.press(str(key), **kw)

    async def check(self, *, timeout: float | None = None) -> None:
        kw = {"timeout": timeout} if timeout is not None else {}
        await self._loc.check(**kw)

    async def uncheck(self, *, timeout: float | None = None) -> None:
        kw = {"timeout": timeout} if timeout is not None else {}
        await self._loc.uncheck(**kw)

    async def select_option(self, values: str | list[str]) -> list[str]:
        res = await self._loc.select_option(values)
        return list(res) if isinstance(res, list) else [str(res)]

    selectOption = select_option

    async def inner_text(self, *, timeout: float | None = None) -> str:
        kw = {"timeout": timeout} if timeout is not None else {}
        return str(await self._loc.inner_text(**kw))

    innerText = inner_text

    async def text_content(self, *, timeout: float | None = None) -> str | None:
        kw = {"timeout": timeout} if timeout is not None else {}
        res = await self._loc.text_content(**kw)
        return str(res) if res is not None else None

    textContent = text_content

    async def get_attribute(self, name: str, *, timeout: float | None = None) -> str | None:
        kw = {"timeout": timeout} if timeout is not None else {}
        res = await self._loc.get_attribute(str(name), **kw)
        return str(res) if res is not None else None

    getAttribute = get_attribute

    async def input_value(self, *, timeout: float | None = None) -> str:
        kw = {"timeout": timeout} if timeout is not None else {}
        return str(await self._loc.input_value(**kw))

    inputValue = input_value

    async def is_visible(self) -> bool:
        return bool(await self._loc.is_visible())

    isVisible = is_visible

    async def is_checked(self) -> bool:
        return bool(await self._loc.is_checked())

    isChecked = is_checked

    async def count(self) -> int:
        return int(await self._loc.count())

    async def all_inner_texts(self) -> list[str]:
        return [str(t) for t in await self._loc.all_inner_texts()]

    allInnerTexts = all_inner_texts

    async def wait_for(self, *, state: str = "visible", timeout: float | None = None) -> None:
        kw: dict[str, Any] = {"state": state}
        if timeout is not None:
            kw["timeout"] = timeout
        await self._loc.wait_for(**kw)

    waitFor = wait_for

    def nth(self, index: int) -> ScriptLocator:
        return ScriptLocator(self._loc.nth(int(index)))

    @property
    def first(self) -> ScriptLocator:
        return ScriptLocator(self._loc.first)

    @property
    def last(self) -> ScriptLocator:
        return ScriptLocator(self._loc.last)

    def locator(self, selector: str) -> ScriptLocator:
        return ScriptLocator(self._loc.locator(str(selector)))

    def get_by_role(self, role: str, *, name: str | None = None, exact: bool = False) -> ScriptLocator:
        kw: dict[str, Any] = {"exact": exact}
        if name is not None:
            kw["name"] = name
        return ScriptLocator(self._loc.get_by_role(role, **kw))

    getByRole = get_by_role

    def get_by_label(self, text: str, *, exact: bool = False) -> ScriptLocator:
        return ScriptLocator(self._loc.get_by_label(text, exact=exact))

    getByLabel = get_by_label

    def get_by_text(self, text: str, *, exact: bool = False) -> ScriptLocator:
        return ScriptLocator(self._loc.get_by_text(text, exact=exact))

    getByText = get_by_text

    def get_by_placeholder(self, text: str, *, exact: bool = False) -> ScriptLocator:
        return ScriptLocator(self._loc.get_by_placeholder(text, exact=exact))

    getByPlaceholder = get_by_placeholder


class ScriptPage:
    """Safe Playwright-style ``page`` facade enforcing URL/origin security policy."""

    __slots__ = ("_page", "_allowed_origins", "_blocked_origins", "_default_timeout_ms")

    def __init__(
        self,
        page: Any,
        *,
        allowed_origins: tuple[str, ...] = (),
        blocked_origins: tuple[str, ...] = (),
        default_timeout_ms: int = 30_000,
    ) -> None:
        self._page = page
        self._allowed_origins = allowed_origins
        self._blocked_origins = blocked_origins
        self._default_timeout_ms = default_timeout_ms

    def get_by_role(self, role: str, *, name: str | None = None, exact: bool = False) -> ScriptLocator:
        kw: dict[str, Any] = {"exact": exact}
        if name is not None:
            kw["name"] = name
        return ScriptLocator(self._page.get_by_role(role, **kw))

    getByRole = get_by_role

    def get_by_label(self, text: str, *, exact: bool = False) -> ScriptLocator:
        return ScriptLocator(self._page.get_by_label(text, exact=exact))

    getByLabel = get_by_label

    def get_by_text(self, text: str, *, exact: bool = False) -> ScriptLocator:
        return ScriptLocator(self._page.get_by_text(text, exact=exact))

    getByText = get_by_text

    def get_by_placeholder(self, text: str, *, exact: bool = False) -> ScriptLocator:
        return ScriptLocator(self._page.get_by_placeholder(text, exact=exact))

    getByPlaceholder = get_by_placeholder

    def locator(self, selector: str) -> ScriptLocator:
        return ScriptLocator(self._page.locator(str(selector)))

    async def goto(self, url: str, *, wait_until: str = "domcontentloaded") -> str:
        normalized = await validate_navigation_url(str(url))
        enforce_origin_policy(
            normalized,
            allowed=self._allowed_origins,
            blocked=self._blocked_origins,
        )
        await self._page.goto(
            normalized,
            wait_until=wait_until,
            timeout=self._default_timeout_ms,
        )
        return url_for_output(str(self._page.url))

    def url(self) -> str:
        return url_for_output(str(self._page.url))

    async def title(self) -> str:
        return str(await self._page.title())

    async def wait_for_load_state(
        self, state: str = "domcontentloaded", *, timeout: float | None = None
    ) -> None:
        kw: dict[str, Any] = {"timeout": timeout if timeout is not None else self._default_timeout_ms}
        await self._page.wait_for_load_state(state, **kw)

    waitForLoadState = wait_for_load_state

    async def wait_for_selector(
        self, selector: str, *, state: str = "visible", timeout: float | None = None
    ) -> None:
        kw: dict[str, Any] = {
            "state": state,
            "timeout": timeout if timeout is not None else self._default_timeout_ms,
        }
        await self._page.wait_for_selector(str(selector), **kw)

    waitForSelector = wait_for_selector

    async def wait_for_url(self, url_pattern: str, *, timeout: float | None = None) -> None:
        kw: dict[str, Any] = {"timeout": timeout if timeout is not None else self._default_timeout_ms}
        await self._page.wait_for_url(str(url_pattern), **kw)

    waitForURL = wait_for_url

    async def sleep(self, seconds: float) -> None:
        clamped = max(0.0, min(float(seconds), _MAX_SLEEP_SECONDS))
        await asyncio.sleep(clamped)


def _safe_builtins(logs: list[str]) -> dict[str, Any]:
    def _safe_print(*args: Any, sep: str = " ") -> None:
        if len(logs) < _MAX_LOG_LINES:
            logs.append(sep.join(str(a) for a in args)[:1000])

    return {
        "len": len,
        "range": range,
        "min": min,
        "max": max,
        "sum": sum,
        "sorted": sorted,
        "reversed": reversed,
        "enumerate": enumerate,
        "zip": zip,
        "map": map,
        "filter": filter,
        "dict": dict,
        "list": list,
        "set": set,
        "frozenset": frozenset,
        "tuple": tuple,
        "str": str,
        "int": int,
        "float": float,
        "bool": bool,
        "any": any,
        "all": all,
        "abs": abs,
        "round": round,
        "isinstance": isinstance,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "IndexError": IndexError,
        "RuntimeError": RuntimeError,
        "Exception": Exception,
        "True": True,
        "False": False,
        "None": None,
        "print": _safe_print,
    }


def _sanitize_result_value(value: Any) -> Any:
    """Ensure the returned script value is JSON-serializable and bounded."""
    try:
        raw = orjson.dumps(value)
    except TypeError:
        raw = orjson.dumps(str(value))
        value = str(value)
    if len(raw) > _MAX_RESULT_BYTES:
        preview = raw[:_MAX_RESULT_BYTES].decode("utf-8", errors="ignore")
        return {"truncated": True, "preview": preview, "original_bytes": len(raw)}
    return value


async def run_browser_script(
    page: Any,
    script: str,
    *,
    args: Any = None,
    timeout: float = 45.0,
    allowed_origins: tuple[str, ...] = (),
    blocked_origins: tuple[str, ...] = (),
    default_timeout_ms: int = 30_000,
) -> dict[str, Any]:
    """Compile and execute *script* in the restricted async browser-program sandbox."""
    tree = validate_browser_script_ast(script)
    code = compile(tree, "<browser_program>", "exec")
    logs: list[str] = []
    namespace: dict[str, Any] = {"__builtins__": _safe_builtins(logs)}
    exec(code, namespace, namespace)  # noqa: S102 - AST-validated restricted builtins sandbox
    fn = namespace["__browser_program__"]

    script_page = ScriptPage(
        page,
        allowed_origins=allowed_origins,
        blocked_origins=blocked_origins,
        default_timeout_ms=default_timeout_ms,
    )
    try:
        raw_result = await asyncio.wait_for(fn(script_page, args), timeout=timeout)
    except BrowserPolicyError:
        raise
    except TimeoutError:
        raise
    except Exception as exc:
        raise BrowserScriptError(
            f"Browser script failed ({type(exc).__name__}): {exc}",
            "script_runtime_error",
        ) from exc

    payload: dict[str, Any] = {
        "result": _sanitize_result_value(raw_result),
        "url": script_page.url(),
        "title": await script_page.title(),
    }
    if logs:
        payload["logs"] = logs
    return payload
