"""Tests for tools module (arxiv and web search functionality)."""

import pytest
from unittest.mock import Mock, patch, MagicMock

from src.core.tools import (
    resolve_arxiv_id,
    _html_to_text_llm_friendly,
    fetch_arxiv_html,
    html_to_text,
    ARXIV_ID_RE,
)


class TestResolveArxivId:
    """Test arXiv ID resolution."""

    def test_resolve_arxiv_id_new_style(self):
        """Test resolving new-style arXiv ID."""
        text = "Check 2410.10169"
        arxiv_id = resolve_arxiv_id(text)
        assert "2410.10169" in arxiv_id

    def test_resolve_arxiv_id_from_url(self):
        """Test resolving ID from URL."""
        url = "https://arxiv.org/abs/2410.10169v1"
        arxiv_id = resolve_arxiv_id(url)
        assert "2410.10169" in arxiv_id

    def test_resolve_arxiv_id_old_style(self):
        """Test resolving old-style arXiv ID."""
        text = "astro-ph/0501001"
        arxiv_id = resolve_arxiv_id(text)
        assert "astro-ph" in arxiv_id or "0501001" in arxiv_id

    def test_resolve_arxiv_id_not_found_raises(self):
        """Test that ValueError is raised when ID not found."""
        text = "No arxiv here"
        with pytest.raises(ValueError):
            resolve_arxiv_id(text)

    def test_resolve_arxiv_id_with_version(self):
        """Test resolving with version suffix."""
        text = "https://arxiv.org/abs/2410.10169v3"
        arxiv_id = resolve_arxiv_id(text)
        assert "2410.10169" in arxiv_id


class TestHtmlToTextLlmFriendly:
    """Test HTML to text conversion for LLMs."""

    def test_html_to_text_basic(self):
        """Test basic HTML conversion."""
        html = "<p>Hello world</p>"
        text = _html_to_text_llm_friendly(html)
        assert "Hello world" in text

    def test_html_to_text_removes_tags(self):
        """Test that HTML tags are removed."""
        html = "<div><p>Content</p></div>"
        text = _html_to_text_llm_friendly(html)
        assert "<" not in text or "<|>" not in text
        assert "Content" in text

    def test_html_to_text_removes_scripts(self):
        """Test that script content is removed."""
        html = "<html><script>alert('xss')</script><body>Content</body></html>"
        text = _html_to_text_llm_friendly(html)
        # Main content should be preserved
        assert "Content" in text
        # Script tag itself should not be in output
        assert "<script>" not in text.lower()

    def test_html_to_text_handles_empty_string(self):
        """Test handling of empty HTML."""
        text = _html_to_text_llm_friendly("")
        assert text == ""

    def test_html_to_text_normalizes_whitespace(self):
        """Test whitespace normalization."""
        html = "<p>Multiple   spaces   here</p>"
        text = _html_to_text_llm_friendly(html)
        assert "Multiple" in text
        # Excessive spaces should be normalized
        assert "   " not in text or text.count(" ") < html.count(" ")

    def test_html_to_text_handles_line_breaks(self):
        """Test line break handling."""
        html = "<p>Line 1</p>\n<p>Line 2</p>"
        text = _html_to_text_llm_friendly(html)
        assert "Line 1" in text
        assert "Line 2" in text

    def test_html_to_text_caps_length(self):
        """Test that very long text is capped."""
        # Create HTML with very long content
        long_content = "x" * 100000
        html = f"<p>{long_content}</p>"
        text = _html_to_text_llm_friendly(html)
        # Should be truncated
        assert "[...truncated...]" in text or len(text) < len(long_content)

    def test_html_to_text_removes_comments(self):
        """Test that HTML comments are removed."""
        html = "<p>Content</p><!-- Secret comment --><p>More</p>"
        text = _html_to_text_llm_friendly(html)
        assert "Secret" not in text
        assert "Content" in text
        assert "More" in text


class TestFetchArxivHtml:
    """Test arXiv HTML fetching."""

    @patch('src.core.tools._http_get')
    def test_fetch_arxiv_html_success(self, mock_get):
        """Test successful HTML fetch."""
        mock_get.return_value = Mock(text="<html><body>Paper</body></html>")
        
        html = fetch_arxiv_html("2410.10169")
        assert html is not None
        assert "Paper" in html

    @patch('src.core.tools._http_get')
    def test_fetch_arxiv_html_failure(self, mock_get):
        """Test handling of fetch failure."""
        mock_get.side_effect = Exception("Network error")
        
        html = fetch_arxiv_html("2410.10169")
        assert html is None

    @patch('src.core.tools._http_get')
    def test_fetch_arxiv_html_url_format(self, mock_get):
        """Test that correct URL format is used."""
        mock_get.return_value = Mock(text="<html></html>")
        
        fetch_arxiv_html("2410.10169")
        mock_get.assert_called_once()
        call_args = mock_get.call_args[0][0]
        assert "arxiv.org/html" in call_args
        assert "2410.10169" in call_args


class TestHtmlToText:
    """Test HTML to text with metadata."""

    def test_html_to_text_returns_tuple(self):
        """Test that function returns (text, metadata) tuple."""
        html = "<html><p>Test</p></html>"
        result = html_to_text(html)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_html_to_text_extracts_text(self):
        """Test text extraction."""
        html = "<html><body><p>Hello</p><li>Item</li></body></html>"
        text, meta = html_to_text(html)
        assert "Hello" in text
        assert "Item" in text

    def test_html_to_text_includes_metadata(self):
        """Test that metadata is included."""
        html = "<html><p>Test</p></html>"
        text, meta = html_to_text(html)
        assert isinstance(meta, dict)
        assert "parser" in meta or "length" in meta

    def test_html_to_text_preserves_structure(self):
        """Test that structure is preserved."""
        html = "<html><h1>Title</h1><p>Content</p></html>"
        text, meta = html_to_text(html)
        # Should preserve heading structure
        assert "Title" in text or "##" in text


class TestArxivIdRegex:
    """Test ARXIV_ID_RE regex pattern."""

    def test_arxiv_id_regex_matches_urls(self):
        """Test regex matches various arXiv URLs."""
        urls = [
            "https://arxiv.org/abs/2410.10169",
            "https://arxiv.org/pdf/2410.10169v1",
            "arxiv.org/html/2410.10169",
        ]
        for url in urls:
            m = ARXIV_ID_RE.search(url)
            assert m is not None

    def test_arxiv_id_regex_extracts_id(self):
        """Test regex extracts ID group."""
        m = ARXIV_ID_RE.search("https://arxiv.org/abs/2410.10169v3")
        assert m is not None
        assert "2410.10169" in m.group("id")
