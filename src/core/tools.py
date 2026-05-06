
from __future__ import annotations

import io
import re
import os
import tarfile
import time
import threading
import ipaddress
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse, unquote

import httpx
from bs4 import BeautifulSoup
from pylatexenc.latex2text import LatexNodes2Text

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever, RePhraseQueryRetriever

from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from ddgs import DDGS

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_EMBEDDING_MODEL, DDGS_MIN_INTERVAL_SEC

# Minimum interval (seconds) between consecutive DDGS requests to avoid rate limiting
_DDGS_MIN_INTERVAL_SEC = DDGS_MIN_INTERVAL_SEC


class _DDGSRateLimiter:
    """Ensure a minimum wait between consecutive DDGS calls (thread-safe)."""

    def __init__(self, min_interval: float) -> None:
        self._min_interval = min_interval
        self._last_call: float = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            wait_sec = self._min_interval - elapsed
            if wait_sec > 0:
                time.sleep(wait_sec)
            self._last_call = time.monotonic()


_ddgs_rate_limiter = _DDGSRateLimiter(_DDGS_MIN_INTERVAL_SEC)

# Text processing constants
MAX_TEXT_CHARS = 60_000
MIN_CHUNK_LENGTH = 200
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
DEFAULT_RETRIEVER_K = 6
DEFAULT_WEIGHTS = (0.5, 0.3, 0.2)

# --- HTML cleanup helpers (LLM-friendly) ---
_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_STYLE_RE = re.compile(r"<(script|style|noscript|svg|canvas)(.|\n)*?</\\1>", re.IGNORECASE)
_COMMENTS_RE = re.compile(r"<!--(.|\n)*?-->")
_WHITESPACE_RE = re.compile(r"[ \t\f\v]+")
_LATEX_COMMENT_RE = re.compile(r"(?<!\\)%.*$")
_LATEX_COMMAND_RE = re.compile(r"\\[a-zA-Z@]+\*?(?:\[[^\]]*\])?")
_URL_RE = re.compile(r'https?://[^\s<>"]+', re.IGNORECASE)
_SLACK_URL_RE = re.compile(r"<((?:https?://)[^>|]+)(?:\|[^>]+)?>", re.IGNORECASE)


def _sanitize_problematic_latex(tex: str) -> str:
    """Normalize malformed LaTeX patterns that commonly crash pylatexenc."""
    sanitized = tex or ""

    # Some arXiv sources contain malformed \href with only one argument.
    # pylatexenc expects two arguments and can raise IndexError while expanding it.
    sanitized = re.sub(
        r"\\href\s*\{([^{}]+)\}(?!\s*\{)",
        r"\\url{\1}",
        sanitized,
    )
    return sanitized


def _fallback_latex_to_text(tex: str) -> str:
    """Best-effort LaTeX to text conversion used when pylatexenc fails."""
    text = tex or ""
    text = _LATEX_COMMENT_RE.sub("", text)
    text = re.sub(r"\\href\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\2 <\1>", text)
    text = re.sub(r"\\url\s*\{([^{}]+)\}", r"\1", text)
    text = re.sub(r"\\(?:label|ref|eqref|cite|citep|citet|footnote)\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\(?:begin|end)\s*\{[^{}]*\}", "\n", text)

    for _ in range(3):
        updated = re.sub(r"\\[a-zA-Z@]+\*?(?:\[[^\]]*\])?\s*\{([^{}]*)\}", r"\1", text)
        if updated == text:
            break
        text = updated

    text = _LATEX_COMMAND_RE.sub(" ", text)
    text = text.replace("{", "").replace("}", "")
    text = text.replace("~", " ")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = _WHITESPACE_RE.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = text.strip()

    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS] + "\n\n[...truncated...]"

    return text


def _latex_to_text_with_fallback(tex: str) -> Tuple[str, str]:
    """Convert LaTeX to text, falling back to a regex-based extractor on parser errors."""
    sanitized = _sanitize_problematic_latex(tex)
    try:
        return LatexNodes2Text().latex_to_text(sanitized), "pylatexenc"
    except Exception:
        return _fallback_latex_to_text(sanitized), "regex-fallback"


def _html_to_text_llm_friendly(html: str, url: str = "") -> str:
    """Convert HTML to readable plain text / Markdown for LLM consumption.

    Strategy:
    1) Try to extract main article with readability-lxml (best signal, removes nav/ads).
    2) Convert HTML -> Markdown with markdownify.
    3) Fallback to regex-based stripping as last resort.

    The function never raises; it returns a (possibly) cleaned string.
    """
    raw = (html or "")
    if not raw:
        return ""

    # 1) readability-lxml
    try:
        from readability import Document  # type: ignore

        doc = Document(raw)
        raw = doc.summary(html_partial=True) or raw
    except Exception:
        pass

    # Remove heavy/irrelevant blocks early
    try:
        raw = _COMMENTS_RE.sub(" ", raw)
        raw = _SCRIPT_STYLE_RE.sub(" ", raw)
    except Exception:
        pass

    # 2) HTML -> Markdown
    try:
        from markdownify import markdownify as md  # type: ignore

        text = md(raw, heading_style="ATX")
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    except Exception:
        # 3) Regex strip fallback
        try:
            text = _TAG_RE.sub(" ", raw)
        except Exception:
            text = raw

    # Normalize whitespace
    text = _WHITESPACE_RE.sub(" ", text)
    # Keep line breaks but collapse excessive blank lines
    text = re.sub(r"\n{2,}", "\n", text)

    # Trim and cap extremely large pages (avoid blowing up context)
    text = (text or "").strip()

    # NOTE: LLM/Slackへ投入するサイズを抑えるため、強めに上限を設ける
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS] + "\n\n[...truncated...]"

    # If the result is suspiciously empty, fall back to plain-text strip
    if len(text) < 200:
        try:
            fallback = _TAG_RE.sub(" ", raw)
            fallback = _WHITESPACE_RE.sub(" ", fallback)
            fallback = re.sub(r"\n{3,}", "\n\n", fallback)
            fallback = fallback.strip()
            if len(fallback) > len(text):
                text = fallback
        except Exception:
            pass

    return text


def _extract_first_url(text: str) -> str:
    """Extract the first HTTP(S) URL from plain text or Slack link markup."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("URL is required.")

    slack_match = _SLACK_URL_RE.search(raw)
    if slack_match:
        return unquote(slack_match.group(1).strip())

    direct_match = _URL_RE.search(raw)
    if direct_match:
        return unquote(direct_match.group(0).strip())

    raise ValueError("No HTTP(S) URL found in input.")


def _validate_public_url(url: str) -> str:
    """Allow only public HTTP(S) URLs to avoid local/private network access."""
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise ValueError("Only http/https URLs are supported.")

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise ValueError("URL hostname is missing.")

    if hostname in {"localhost", "127.0.0.1", "::1"} or hostname.endswith(".local"):
        raise ValueError("Local/private URLs are not allowed.")

    try:
        ip = ipaddress.ip_address(hostname)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError("Local/private URLs are not allowed.")
    except ValueError as exc:
        if str(exc) == "Local/private URLs are not allowed.":
            raise
        # Not an IP literal; treat as hostname.

    return parsed.geturl()


def _fetch_url_content(url: str) -> Tuple[str, Dict[str, str]]:
    """Fetch a URL and convert it into compact LLM-friendly text."""
    response = _http_get(url)
    content_type = (response.headers.get("content-type") or "").lower()
    meta: Dict[str, str] = {
        "url": str(response.url),
        "content_type": content_type or "unknown",
    }

    if "text/plain" in content_type:
        text = response.text.strip()
    else:
        html = response.text
        text = _html_to_text_llm_friendly(html, str(response.url))
        try:
            soup = BeautifulSoup(html, "lxml")
            title = soup.title.get_text(" ", strip=True) if soup.title else ""
            if title:
                meta["title"] = title
        except Exception:
            pass

    if not text:
        raise ValueError("The URL did not contain readable text content.")

    meta["length"] = str(len(text))
    return text, meta



@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Perform web search via DuckDuckGo.
    
    Args:
        query: Search query string.
        max_results: Maximum number of search results to return.
        
    Returns:
        Formatted string with search results including titles, URLs, and snippets.
    """
    results: List[Dict] = []
    _ddgs_rate_limiter.wait()
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title"),
                    "url": r.get("href") or r.get("url"),
                    "snippet": _html_to_text_llm_friendly(r.get("body") or ""),
                })
    except Exception as e:
        return f"Web search failed for query '{query}': {e}. Please answer based on your own knowledge or try again later."

    if not results:
        return f"No web search results found for query '{query}'. Please answer based on your own knowledge."

    # LLMが引用・要約しやすい形に整形（長すぎる JSON を避ける）
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] {r['title']}\n{r['url']}\n{r['snippet']}")
    return "\n\n".join(lines)


@tool
def open_url_context(url_or_text: str) -> str:
    """Open a user-provided HTTP(S) URL and return readable page context for answering.

    Use this when the user message includes a URL and you need the linked page's content
    as evidence or context. Input may be a raw URL or Slack link markup such as
    <https://example.com|label>.

    Args:
        url_or_text: URL string or text containing a single target URL.

    Returns:
        URL, optional title, content type, and extracted page text.
    """
    try:
        url = _extract_first_url(url_or_text)
        safe_url = _validate_public_url(url)
        text, meta = _fetch_url_content(safe_url)

        lines = [f"URL: {meta['url']}"]
        title = meta.get("title")
        if title:
            lines.append(f"Title: {title}")
        lines.append(f"Content-Type: {meta['content_type']}")
        lines.append(f"Content-Length: {meta['length']} chars")
        lines.append("")
        lines.append(text)
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {str(e)}"





ARXIV_ID_RE = re.compile(
    r"""(?x)
    (?:
      arxiv\.org/(?:abs|pdf|html|e-print|src)/  # URL forms
    )?
    (?P<id>
      (?:\d{4}\.\d{4,5})(?:v\d+)?              # new style
      |
      (?:[a-zA-Z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?  # old style
    )
    """
)

@dataclass
class ArxivFetchResult:
    arxiv_id: str
    source_kind: str  # "html" or "tex"
    text: str
    meta: Dict


def resolve_arxiv_id(text: str) -> str:
    """Extract arXiv ID from text or URL.
    
    Args:
        text: String containing arXiv ID or URL.
        
    Returns:
        Extracted arXiv ID.
        
    Raises:
        ValueError: If no arXiv ID found in text.
    """
    m = ARXIV_ID_RE.search(text)
    if not m:
        raise ValueError("arXiv ID or URL not found in text.")
    return m.group("id")


def _http_get(url: str, timeout: float = 30.0) -> httpx.Response:
    """Perform HTTP GET request with custom headers.
    
    Args:
        url: Target URL.
        timeout: Request timeout in seconds.
        
    Returns:
        HTTP response object.
        
    Raises:
        httpx.HTTPError: If request fails.
    """
    # arXiv は User-Agent を入れると安定しやすい
    headers = {"User-Agent": "slack-arxiv-bot/0.1"}
    with httpx.Client(headers=headers, follow_redirects=True, timeout=timeout) as client:
        r = client.get(url)
        r.raise_for_status()
        return r


def fetch_arxiv_html(arxiv_id: str) -> Optional[str]:
    """Fetch HTML version of arXiv paper if available.
    
    Args:
        arxiv_id: arXiv paper ID.
        
    Returns:
        HTML content as string, or None if not available.
    """
    # 変換されていれば arXiv 公式 HTML が取れる
    url = f"https://arxiv.org/html/{arxiv_id}"
    try:
        r = _http_get(url)
        return r.text
    except Exception:
        return None


def html_to_text(html: str) -> Tuple[str, Dict]:
    """Convert HTML to plain text with metadata.
    
    Args:
        html: HTML content string.
        
    Returns:
        Tuple of (text content, metadata dict).
    """
    soup = BeautifulSoup(html, "lxml")

    # 余計な要素を除去（必要なら調整）
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()

    # 見出しを残しつつテキスト化
    lines: List[str] = []
    for el in soup.find_all(["h1", "h2", "h3", "p", "li"]):
        t = el.get_text(" ", strip=True)
        if not t:
            continue
        if el.name in ("h1", "h2", "h3"):
            lines.append(f"\n## {t} ")
        else:
            lines.append(t)

    text = "\n".join(lines)
    meta = {
        "parser": "bs4+lxml",
        "length": len(text),
    }
    return text, meta


def fetch_arxiv_source_tar(arxiv_id: str) -> bytes:
    """Fetch arXiv paper source code as tarball.
    
    Args:
        arxiv_id: arXiv paper ID.
        
    Returns:
        Tarball content as bytes.
    """
    # e-print はソース（tar.gz 等）が返ることが多い
    url = f"https://arxiv.org/e-print/{arxiv_id}"
    r = _http_get(url)
    return r.content


def extract_main_tex_text(tar_bytes: bytes) -> Tuple[str, Dict]:
    """Extract and convert main LaTeX file from tarball to plain text.
    
    Args:
        tar_bytes: Tarball content as bytes.
        
    Returns:
        Tuple of (text content, metadata dict).
        
    Raises:
        ValueError: If no .tex files found in tarball.
    """
    # tar.gz を展開して .tex 群から main を推定し、テキスト化
    tf = tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*")
    tex_files = []
    for m in tf.getmembers():
        if m.isfile() and m.name.lower().endswith(".tex"):
            tex_files.append(m)

    if not tex_files:
        raise ValueError("No .tex files in source tarball.")

    # main tex 推定: \documentclass を含むファイル優先、なければ最大サイズ
    def score(member: tarfile.TarInfo) -> Tuple[int, int]:
        f = tf.extractfile(member)
        if not f:
            return (0, member.size)
        raw = f.read()
        s = raw.decode("utf-8", errors="ignore")
        has_docclass = 1 if "\\documentclass" in s else 0
        return (has_docclass, member.size)

    best = max(tex_files, key=score)
    f = tf.extractfile(best)
    assert f is not None
    tex = f.read().decode("utf-8", errors="ignore")

    # ざっくり LaTeX -> text。pylatexenc が壊れたソースで落ちる場合はフォールバックする。
    text, converter = _latex_to_text_with_fallback(tex)

    meta = {
        "picked_main_tex": best.name,
        "num_tex_files": len(tex_files),
        "length": len(text),
        "converter": converter,
    }
    return text, meta


def _merge_small_chunks(chunks: List[str], min_length: int = MIN_CHUNK_LENGTH) -> List[str]:
    """Merge small chunks with adjacent chunks to improve density.
    
    Args:
        chunks: List of text chunks.
        min_length: Minimum chunk length before merging.
        
    Returns:
        List of merged chunks.
    """
    merged: List[str] = []
    idx = 0
    while idx < len(chunks):
        cur = chunks[idx]
        if len(cur) < min_length and idx + 1 < len(chunks):
            cur = cur + "\n" + chunks[idx + 1]
            idx += 2
        else:
            idx += 1
        merged.append(cur)
    return merged


def _create_text_chunks(text: str) -> List[str]:
    """Split text into chunks with overlap.
    
    Args:
        text: Input text to split.
        
    Returns:
        List of text chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n\n", "\n", " ", ""],
    )
    raw_chunks = splitter.split_text(text)
    return _merge_small_chunks(raw_chunks)


def _create_documents(chunks: List[str], arxiv_id: str, source_kind: str) -> List[Document]:
    """Create Document objects from text chunks.
    
    Args:
        chunks: List of text chunks.
        arxiv_id: arXiv paper ID.
        source_kind: Source type ('html' or 'tex').
        
    Returns:
        List of Document objects.
    """
    return [
        Document(
            page_content=chunk,
            metadata={
                "arxiv_id": arxiv_id,
                "source_kind": source_kind,
                "chunk_id": i,
            },
        )
        for i, chunk in enumerate(chunks)
    ]


def build_vectorstore(text: str, arxiv_id: str, source_kind: str) -> FAISS:
    """Build FAISS vector store from text.
    
    Args:
        text: Input text to index.
        arxiv_id: arXiv paper ID.
        source_kind: Source type ('html' or 'tex').
        
    Returns:
        FAISS vector store.
    """
    merged_chunks = _create_text_chunks(text)

    for i, chunk in enumerate(merged_chunks):
        print(f"Chunk {i} length: {len(chunk)}")
        print(f"Chunk {i} preview: {chunk[:100]!r}...")
    
    docs = _create_documents(merged_chunks, arxiv_id, source_kind)
    embeddings = OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
    vs = FAISS.from_documents(docs, embeddings)
    return vs


def build_hybrid_retriever(
    text: str,
    arxiv_id: str,
    source_kind: str,
    k: int = DEFAULT_RETRIEVER_K,
    weights: Tuple[float, float, float] = DEFAULT_WEIGHTS,
) -> EnsembleRetriever:
    """Create a hybrid retriever combining BM25, vector similarity, and HyDE.
    
    Args:
        text: Input text to index.
        arxiv_id: arXiv paper ID.
        source_kind: Source type ('html' or 'tex').
        k: Number of documents to retrieve.
        weights: Weights for (BM25, vector, HyDE) retrievers.
        
    Returns:
        EnsembleRetriever combining multiple retrieval strategies.
    """
    merged_chunks = _create_text_chunks(text)
    docs = _create_documents(merged_chunks, arxiv_id, source_kind)

    embeddings = OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
    vs = FAISS.from_documents(docs, embeddings)
    vec_retriever = vs.as_retriever(search_kwargs={"k": k})

    bm25 = BM25Retriever.from_documents(docs)
    bm25.k = k

    # Create Hyde retriever with LLM for query rephrasing
    llm = ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL)
    hyde_retriever = RePhraseQueryRetriever.from_llm(
        retriever=vec_retriever,
        llm=llm,
        prompt=ChatPromptTemplate.from_template(
            "Please write a passage to support/answer the following question.\n"
            "Question: {QUESTION}\n"
            "Passage:"
        ),
    )

    hybrid = EnsembleRetriever(
        retrievers=[bm25, vec_retriever, hyde_retriever],
        weights=list(weights)
    )
    return hybrid


@tool
def arxiv_rag_answer(query: str, arxiv_url_or_id: str) -> str:
    """
    Search arXiv paper by URL or ID and return context blocks relevant to the query in English with hybrid retrieval (BM25 + vector similarity).
    1) Try to fetch HTML version first.
    2) If HTML not available, fetch source tarball and extract main .tex text.
    3) Build vector store and retrieve top-k relevant chunks.
    4) Return context blocks with metadata for further processing.
    
    Args:
        query: The user query in English.
        arxiv_url_or_id: The arXiv paper URL or ID.
    """
    try:
        arxiv_id = resolve_arxiv_id(arxiv_url_or_id)


        # 1) HTML 優先
        html = fetch_arxiv_html(arxiv_id)
        if html:
            text, meta = html_to_text(html)
            source_kind = "html"
        else:
            # 2) TeX フォールバック
            tar_bytes = fetch_arxiv_source_tar(arxiv_id)
            text, meta = extract_main_tex_text(tar_bytes)
            source_kind = "tex"

        # 3) ハイブリッド検索（BM25 + ベクトル類似）
        retriever = build_hybrid_retriever(text, arxiv_id, source_kind, k=6)
        hits = retriever.invoke(query)

        context_blocks = []
        for d in hits:
            m = d.metadata
            context_blocks.append(
                f"[chunk arxiv_id={m['arxiv_id']} kind={m['source_kind']} chunk_id={m['chunk_id']}]\n{d.page_content}"
            )
        context = "\n\n".join(context_blocks)
        return context
    except ValueError as e:
        return f"Error: {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    from langchain_ollama import ChatOllama
    from langchain.agents import create_agent

    llm = ChatOllama(
        # model="gpt-oss:20b",
        model="qwen3-vl:30b",
        base_url="http://ollama:11434",
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        # 環境によっては初期チェック有効が便利（失敗時に理由が出やすい）
        validate_model_on_init=True,
    )

    # agent = create_agent(
    #     model=llm,
    #     tools=[web_search],
    #     system_prompt="You are a helpful assistant. Use web_search for up-to-date info.",
    # )

    # result = agent.invoke({
    #     "messages": [{"role": "user", "content": "LangChainでgpt-ossにweb検索させる方法は？最新の方法を教えて。"}]
    # })
    # print(result)

    agent = create_agent(
        model=llm,
        tools=[arxiv_rag_answer],
        system_prompt="You are a helpful assistant. Use arxiv_rag_answer to read arXiv papers with English query.",
    )

    result = agent.invoke({
        "messages": [{"role": "user", "content": "https://arxiv.org/abs/2506.03242 のFigure 7の内容について日本語で説明してください"}]
    })
    print(result)
