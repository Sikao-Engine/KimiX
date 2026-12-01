"""Helpers for parsing HTML/XML markup without ``XMLParsedAsHTMLWarning``."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import regex as re

if TYPE_CHECKING:
    from bs4 import BeautifulSoup, Tag

# BeautifulSoup's HTMLParser emits XMLParsedAsHTMLWarning when an ``<?xml ...?>``
# processing instruction appears before a root tag other than ``html``.
_COMMENT_RE = re.compile(r"<!--[\s\S]*?-->")
_XML_PI_RE = re.compile(r"<\?xml\s", re.IGNORECASE)
_FIRST_START_TAG_RE = re.compile(r"<([A-Za-z][A-Za-z0-9_.:-]*)")


def looks_like_non_html_xml(markup: str) -> bool:
    """Return True if *markup* starts with an XML declaration for non-HTML XML."""
    head = _COMMENT_RE.sub("", markup[:65536])
    pi_match = _XML_PI_RE.search(head)
    if pi_match is None:
        return False
    tag_match = _FIRST_START_TAG_RE.search(head)
    if tag_match is not None and tag_match.start() < pi_match.start():
        return False
    return tag_match is None or tag_match.group(1).lower() != "html"


def parse_markup(markup: str) -> BeautifulSoup:
    """Parse HTML or XML markup into a BeautifulSoup tree without XML warnings."""
    from bs4 import BeautifulSoup, FeatureNotFound, ProcessingInstruction, XMLParsedAsHTMLWarning

    if looks_like_non_html_xml(markup):
        try:
            soup = BeautifulSoup(markup, "xml")
        except FeatureNotFound:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
                soup = BeautifulSoup(markup, "html.parser")
    else:
        soup = BeautifulSoup(markup, "html.parser")

    # Strip XML processing instructions (e.g. ``<?xml version="1.0"?>`` in XHTML
    # or during an html.parser fallback) so markdownify does not emit them as text.
    for node in list(soup.descendants):
        if isinstance(node, ProcessingInstruction):
            node.extract()

    return soup


def soup_to_markdown(node: Tag, *, heading_style: str = "ATX") -> str:
    """Convert an already-parsed BeautifulSoup document or tag to Markdown."""
    from markdownify import MarkdownConverter

    return str(MarkdownConverter(heading_style=heading_style).convert_soup(node))


def markup_to_markdown(markup: str, *, heading_style: str = "ATX") -> str:
    """Parse HTML or XML markup and convert it to Markdown without XML warnings."""
    return soup_to_markdown(parse_markup(markup), heading_style=heading_style)
