"""arXiv handling utilities for Slack bot."""

import time
import requests
import xml.etree.ElementTree as ET
from typing import Dict, List

from src.config import ARXIV_ID_RE, ARXIV_TTL_SEC


# arXiv metadata cache
_arxiv_cache: Dict[str, tuple[float, dict]] = {}


def extract_arxiv_ids(text: str) -> List[str]:
    """Extract unique arXiv IDs from text."""
    return list(dict.fromkeys(m.group("id") for m in ARXIV_ID_RE.finditer(text)))


def fetch_arxiv_meta(arxiv_id: str) -> dict:
    """Fetch and cache arXiv metadata."""
    now = time.time()
    if arxiv_id in _arxiv_cache:
        ts, meta = _arxiv_cache[arxiv_id]
        if now - ts < ARXIV_TTL_SEC:
            return meta

    url = f"https://export.arxiv.org/api/query?id_list={arxiv_id}"
    r = requests.get(url, timeout=20, headers={"User-Agent": "kototoi-slack-bot/1.0"})
    r.raise_for_status()

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(r.text)
    entry = root.find("atom:entry", ns)
    if entry is None:
        meta = {}
    else:
        title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
        summary = (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip()
        authors = [
            (a.findtext("atom:name", default="", namespaces=ns) or "").strip()
            for a in entry.findall("atom:author", ns)
        ]
        meta = {"id": arxiv_id, "title": title, "authors": authors, "summary": summary}

    _arxiv_cache[arxiv_id] = (now, meta)
    return meta


def build_arxiv_context(user_text: str, add_abstract: bool = False, max_papers: int = 2) -> str:
    """Build arXiv context from extracted paper IDs."""
    ids = extract_arxiv_ids(user_text)
    if not ids:
        return ""

    blocks = []
    for arxiv_id in ids[:max_papers]:
        meta = fetch_arxiv_meta(arxiv_id)
        if not meta:
            blocks.append(f"[arXiv:{arxiv_id}] (metadata not found)")
            continue
        authors = ", ".join(meta["authors"][:8]) + (" et al." if len(meta["authors"]) > 8 else "")
        abstract_part = f"Abstract:\n{meta['summary']}\n" if add_abstract else ""
        blocks.append(
            f"[arXiv:{arxiv_id}]\n"
            f"Title: {meta['title']}\n"
            f"Authors: {authors}\n"
            f"{abstract_part}"
        )
    return "\n\n".join(blocks)


def is_only_arxiv_links(text: str) -> bool:
    """Check if text contains only arXiv URLs (and optional Slack invisible separators)."""
    ids = extract_arxiv_ids(text)
    if not ids:
        return False
    rest = ARXIV_ID_RE.sub("", text).strip()
    return rest == "<|>" or rest == "<>" or rest == ""
