lazy from .extract import WebExtract
lazy from .fetch import fetch_url
lazy from .search import SearchWeb

_TOOL_CLASS_BY_NAME: dict[str, str] = {
    "web_search": "SearchWeb",
    "web_extract": "WebExtract",
    "fetch_url": "fetch_url",
}

__all__ = ("SearchWeb", "WebExtract", "fetch_url")
