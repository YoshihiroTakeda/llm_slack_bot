"""arXiv handling utilities for Slack bot."""

import random
import threading
import time
import requests
import xml.etree.ElementTree as ET
from typing import Dict, List

from src.config import (
    ARXIV_ID_RE,
    ARXIV_MIN_INTERVAL_SEC,
    ARXIV_RETRY_ATTEMPTS,
    ARXIV_TTL_SEC,
)


# arXiv metadata cache
_arxiv_cache: Dict[str, tuple[float, dict]] = {}
_arxiv_request_lock = threading.Lock()
_last_arxiv_request_at = 0.0


class ArxivRateLimitError(Exception):
    """Raised when arXiv API rate limiting persists after retries."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def extract_arxiv_ids(text: str) -> List[str]:
    """Extract unique arXiv IDs from text."""
    return list(dict.fromkeys(m.group("id") for m in ARXIV_ID_RE.finditer(text)))


def _arxiv_id_base(arxiv_id: str) -> str:
    """Return arXiv ID without version suffix for fallback matching."""
    return arxiv_id.rsplit("v", 1)[0] if "v" in arxiv_id.rsplit("/", 1)[-1] else arxiv_id


def _parse_retry_after(value: str | None) -> float | None:
    """Parse Retry-After seconds if present."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _wait_for_arxiv_slot() -> None:
    """Apply a process-wide minimum interval between arXiv API calls."""
    global _last_arxiv_request_at

    with _arxiv_request_lock:
        now = time.monotonic()
        wait_sec = ARXIV_MIN_INTERVAL_SEC - (now - _last_arxiv_request_at)
        if wait_sec > 0:
            time.sleep(wait_sec)
        _last_arxiv_request_at = time.monotonic()


def _request_arxiv_api(id_list: List[str]) -> requests.Response:
    """Request arXiv API with global pacing and 429-specific retry/backoff."""
    url = "https://export.arxiv.org/api/query"
    headers = {"User-Agent": "kototoi-slack-bot/1.0"}
    params = {"id_list": ",".join(id_list)}
    last_retry_after: float | None = None

    for attempt in range(1, ARXIV_RETRY_ATTEMPTS + 1):
        _wait_for_arxiv_slot()
        response = requests.get(url, params=params, timeout=20, headers=headers)

        if response.status_code != 429:
            response.raise_for_status()
            return response

        last_retry_after = _parse_retry_after(response.headers.get("Retry-After"))
        if attempt >= ARXIV_RETRY_ATTEMPTS:
            break

        backoff = last_retry_after
        if backoff is None:
            backoff = ARXIV_MIN_INTERVAL_SEC * (2 ** (attempt - 1))
            backoff += random.uniform(0.0, 0.5)
        time.sleep(backoff)

    raise ArxivRateLimitError(
        "arXiv API rate limit exceeded.",
        retry_after=last_retry_after,
    )


def _extract_entry_arxiv_id(entry: ET.Element, ns: dict) -> str:
    """Extract arXiv ID from an Atom entry."""
    entry_id = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
    if "/abs/" in entry_id:
        return entry_id.rsplit("/abs/", 1)[-1]
    return ""


def _parse_arxiv_feed(xml_text: str, requested_ids: List[str]) -> Dict[str, dict]:
    """Parse arXiv Atom response into metadata keyed by requested ID."""
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_text)
    parsed_by_id: Dict[str, dict] = {}
    parsed_by_base: Dict[str, dict] = {}

    for index, entry in enumerate(root.findall("atom:entry", ns)):
        parsed_id = _extract_entry_arxiv_id(entry, ns)
        if not parsed_id and index < len(requested_ids):
            parsed_id = requested_ids[index]
        title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
        summary = (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip()
        authors = [
            (a.findtext("atom:name", default="", namespaces=ns) or "").strip()
            for a in entry.findall("atom:author", ns)
        ]
        meta = {"id": parsed_id, "title": title, "authors": authors, "summary": summary}
        if parsed_id:
            parsed_by_id[parsed_id] = meta
            parsed_by_base[_arxiv_id_base(parsed_id)] = meta

    results: Dict[str, dict] = {}
    for arxiv_id in requested_ids:
        meta = parsed_by_id.get(arxiv_id) or parsed_by_base.get(_arxiv_id_base(arxiv_id)) or {}
        if meta:
            meta = {**meta, "id": arxiv_id}
        results[arxiv_id] = meta

    return results


def fetch_arxiv_meta_batch(arxiv_ids: List[str]) -> Dict[str, dict]:
    """Fetch and cache arXiv metadata for multiple IDs in one API request."""
    unique_ids = list(dict.fromkeys(arxiv_ids))
    now = time.time()
    results: Dict[str, dict] = {}
    missing_ids: List[str] = []

    for arxiv_id in unique_ids:
        cached = _arxiv_cache.get(arxiv_id)
        if cached is not None:
            ts, meta = cached
            if now - ts < ARXIV_TTL_SEC:
                results[arxiv_id] = meta
                continue
        missing_ids.append(arxiv_id)

    if missing_ids:
        response = _request_arxiv_api(missing_ids)
        fetched = _parse_arxiv_feed(response.text, missing_ids)
        cache_ts = time.time()
        for arxiv_id in missing_ids:
            meta = fetched.get(arxiv_id, {})
            _arxiv_cache[arxiv_id] = (cache_ts, meta)
            results[arxiv_id] = meta

    return results


def fetch_arxiv_meta(arxiv_id: str) -> dict:
    """Fetch and cache arXiv metadata."""
    return fetch_arxiv_meta_batch([arxiv_id]).get(arxiv_id, {})


def build_arxiv_context(user_text: str, add_abstract: bool = False, max_papers: int = 2) -> str:
    """Build arXiv context from extracted paper IDs."""
    ids = extract_arxiv_ids(user_text)
    if not ids:
        return ""

    blocks = []
    selected_ids = ids[:max_papers]
    metadata = fetch_arxiv_meta_batch(selected_ids)
    for arxiv_id in selected_ids:
        meta = metadata.get(arxiv_id, {})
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
