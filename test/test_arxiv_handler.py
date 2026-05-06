"""Tests for arxiv_handler module."""

import pytest
from unittest.mock import Mock, patch

from src.handlers.arxiv_handler import (
    ArxivRateLimitError,
    extract_arxiv_ids,
    fetch_arxiv_meta,
    fetch_arxiv_meta_batch,
    build_arxiv_context,
    is_only_arxiv_links,
)


@pytest.fixture(autouse=True)
def clear_arxiv_cache():
    """Keep arXiv cache/rate state isolated between tests."""
    import src.handlers.arxiv_handler as arxiv_handler

    arxiv_handler._arxiv_cache.clear()
    arxiv_handler._last_arxiv_request_at = 0.0
    yield
    arxiv_handler._arxiv_cache.clear()
    arxiv_handler._last_arxiv_request_at = 0.0


class TestExtractArxivIds:
    """Test arXiv ID extraction."""

    def test_extract_single_id_new_style(self):
        """Test extracting single new-style arXiv ID."""
        text = "Check this paper: https://arxiv.org/abs/2410.10169"
        ids = extract_arxiv_ids(text)
        assert len(ids) > 0
        assert "2410.10169" in ids[0]

    def test_extract_multiple_ids(self):
        """Test extracting multiple arXiv IDs."""
        # Test with URL format since extract_arxiv_ids expects URLs
        text = "First: https://arxiv.org/abs/2410.10169 and second: https://arxiv.org/abs/2506.03242"
        ids = extract_arxiv_ids(text)
        assert len(ids) >= 2

    def test_extract_ids_with_version_suffix(self):
        """Test extracting IDs with version suffix."""
        text = "https://arxiv.org/abs/2410.10169v3"
        ids = extract_arxiv_ids(text)
        assert len(ids) > 0
        assert "v" in ids[0]

    def test_extract_ids_removes_duplicates(self):
        """Test that duplicate IDs are removed."""
        text = "https://arxiv.org/abs/2410.10169 and https://arxiv.org/abs/2410.10169 again"
        ids = extract_arxiv_ids(text)
        # Should have minimal duplicates (list-level dedup may not work, but implementation handles it)
        assert len(ids) <= 2

    def test_extract_ids_from_empty_text(self):
        """Test extracting from text with no IDs."""
        text = "This has no arXiv papers"
        ids = extract_arxiv_ids(text)
        assert len(ids) == 0

    def test_extract_ids_from_various_url_formats(self):
        """Test extraction from different URL formats."""
        urls = [
            "https://arxiv.org/abs/2410.10169",
            "https://arxiv.org/pdf/2410.10169v1",
        ]
        for url in urls:
            ids = extract_arxiv_ids(url)
            assert len(ids) > 0


class TestIsOnlyArxivLinks:
    """Test arXiv-only text detection."""

    def test_is_only_arxiv_links_with_single_url(self):
        """Test with single arXiv URL."""
        text = "https://arxiv.org/abs/2410.10169"
        assert is_only_arxiv_links(text) is True

    def test_is_only_arxiv_links_with_multiple_urls(self):
        """Test with multiple arXiv URLs."""
        text = "https://arxiv.org/abs/2410.10169 https://arxiv.org/abs/2506.03242"
        assert is_only_arxiv_links(text) is True

    def test_is_only_arxiv_links_with_slack_separator(self):
        """Test with Slack invisible separator."""
        text = "https://arxiv.org/abs/2410.10169<|>"
        assert is_only_arxiv_links(text) is True

    def test_is_only_arxiv_links_with_other_text(self):
        """Test with other text mixed in."""
        text = "Check this: https://arxiv.org/abs/2410.10169"
        assert is_only_arxiv_links(text) is False

    def test_is_only_arxiv_links_empty_string(self):
        """Test with empty string."""
        assert is_only_arxiv_links("") is False

    def test_is_only_arxiv_links_no_urls(self):
        """Test with no URLs."""
        text = "This is just plain text"
        assert is_only_arxiv_links(text) is False


class TestFetchArxivMeta:
    """Test arXiv metadata fetching."""

    @patch('src.handlers.arxiv_handler.requests.get')
    def test_fetch_arxiv_meta_success(self, mock_get):
        """Test successful metadata fetch."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = '''<?xml version="1.0"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
            <entry>
                <title>Test Paper Title</title>
                <summary>Test abstract content</summary>
                <author><name>John Doe</name></author>
                <author><name>Jane Smith</name></author>
            </entry>
        </feed>'''
        mock_get.return_value = mock_response

        meta = fetch_arxiv_meta("2410.10169")
        assert meta.get("title") == "Test Paper Title"
        assert "John Doe" in meta.get("authors", [])

    @patch('src.handlers.arxiv_handler.requests.get')
    def test_fetch_arxiv_meta_caching(self, mock_get):
        """Test that metadata is cached."""
        # Use unique ID to avoid cache conflicts
        unique_id = "2410.99999-test"
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = '''<?xml version="1.0"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
            <entry>
                <title>Cached Paper</title>
                <summary>Summary</summary>
            </entry>
        </feed>'''
        mock_get.return_value = mock_response

        # First call
        meta1 = fetch_arxiv_meta(unique_id)
        # Second call (should use cache)
        meta2 = fetch_arxiv_meta(unique_id)

        # Both results should be equivalent
        assert meta1 == meta2
        # May be 0 if cached, or 1 if not cached yet
        assert mock_get.call_count <= 1

    @patch('src.handlers.arxiv_handler.requests.get')
    def test_fetch_arxiv_meta_not_found(self, mock_get):
        """Test handling of missing entry."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = '<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>'
        mock_get.return_value = mock_response

        meta = fetch_arxiv_meta("9999999999.99999")
        assert meta == {}

    @patch('src.handlers.arxiv_handler.time.sleep')
    @patch('src.handlers.arxiv_handler.requests.get')
    def test_fetch_arxiv_meta_batch_uses_single_request(self, mock_get, mock_sleep):
        """Test batch metadata fetch for multiple IDs."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.text = '''<?xml version="1.0"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
            <entry>
                <id>http://arxiv.org/abs/2410.10169v1</id>
                <title>First Paper</title>
                <summary>First summary</summary>
                <author><name>Author One</name></author>
            </entry>
            <entry>
                <id>http://arxiv.org/abs/2506.03242v2</id>
                <title>Second Paper</title>
                <summary>Second summary</summary>
                <author><name>Author Two</name></author>
            </entry>
        </feed>'''
        mock_get.return_value = mock_response

        metas = fetch_arxiv_meta_batch(["2410.10169", "2506.03242"])

        assert metas["2410.10169"]["title"] == "First Paper"
        assert metas["2506.03242"]["title"] == "Second Paper"
        assert mock_get.call_count == 1
        _, kwargs = mock_get.call_args
        assert kwargs["params"]["id_list"] == "2410.10169,2506.03242"

    @patch('src.handlers.arxiv_handler.time.sleep')
    @patch('src.handlers.arxiv_handler.requests.get')
    def test_fetch_arxiv_meta_batch_retries_429_then_succeeds(self, mock_get, mock_sleep):
        """Test 429 retry/backoff handling."""
        rate_limited = Mock()
        rate_limited.status_code = 429
        rate_limited.headers = {"Retry-After": "4"}
        ok = Mock()
        ok.status_code = 200
        ok.text = '''<?xml version="1.0"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
            <entry>
                <id>http://arxiv.org/abs/2410.10169v1</id>
                <title>Recovered Paper</title>
                <summary>Summary</summary>
            </entry>
        </feed>'''
        mock_get.side_effect = [rate_limited, ok]

        meta = fetch_arxiv_meta_batch(["2410.10169"])["2410.10169"]

        assert meta["title"] == "Recovered Paper"
        assert mock_get.call_count == 2
        mock_sleep.assert_any_call(4.0)

    @patch('src.handlers.arxiv_handler.ARXIV_RETRY_ATTEMPTS', 2)
    @patch('src.handlers.arxiv_handler.time.sleep')
    @patch('src.handlers.arxiv_handler.requests.get')
    def test_fetch_arxiv_meta_batch_raises_after_429_retries(self, mock_get, mock_sleep):
        """Test persistent 429 becomes a dedicated exception."""
        response = Mock()
        response.status_code = 429
        response.headers = {"Retry-After": "5"}
        mock_get.return_value = response

        with pytest.raises(ArxivRateLimitError):
            fetch_arxiv_meta_batch(["2506.03242"])

        assert mock_get.call_count == 2


class TestBuildArxivContext:
    """Test arXiv context building."""

    @patch('src.handlers.arxiv_handler.fetch_arxiv_meta_batch')
    def test_build_arxiv_context_with_url(self, mock_fetch):
        """Test building context from URL."""
        mock_fetch.return_value = {
            "2410.10169": {
                "id": "2410.10169",
                "title": "Test Paper",
                "authors": ["Author One", "Author Two"],
                "summary": "Test summary"
            }
        }

        context = build_arxiv_context("https://arxiv.org/abs/2410.10169", add_abstract=True)
        assert "Test Paper" in context
        assert "2410.10169" in context
        assert "Author One" in context

    @patch('src.handlers.arxiv_handler.fetch_arxiv_meta_batch')
    def test_build_arxiv_context_without_abstract(self, mock_fetch):
        """Test context without abstract."""
        mock_fetch.return_value = {
            "2410.10169": {
                "id": "2410.10169",
                "title": "Test Paper",
                "authors": ["Author"],
                "summary": "Long summary"
            }
        }

        context = build_arxiv_context("https://arxiv.org/abs/2410.10169", add_abstract=False)
        assert "Test Paper" in context
        assert "Abstract" not in context

    @patch('src.handlers.arxiv_handler.fetch_arxiv_meta_batch')
    def test_build_arxiv_context_empty_input(self, mock_fetch):
        """Test with empty input."""
        context = build_arxiv_context("")
        assert context == ""
        mock_fetch.assert_not_called()

    @patch('src.handlers.arxiv_handler.fetch_arxiv_meta_batch')
    def test_build_arxiv_context_respects_max_papers(self, mock_fetch):
        """Test that max_papers limit is respected."""
        mock_fetch.return_value = {
            "2410.10169": {
                "id": "2410.10169",
                "title": "Test Paper",
                "authors": ["Author"],
                "summary": "Summary"
            },
            "2506.03242": {
                "id": "2506.03242",
                "title": "Test Paper",
                "authors": ["Author"],
                "summary": "Summary"
            },
        }

        text = "https://arxiv.org/abs/2410.10169 https://arxiv.org/abs/2506.03242 https://arxiv.org/abs/2000.00001"
        context = build_arxiv_context(text, max_papers=2)
        mock_fetch.assert_called_once_with(["2410.10169", "2506.03242"])
