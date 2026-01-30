"""Tests for config module."""

import pytest
from src.config import (
    FLAG_TO_LANG,
    FLAG_RE,
    ARXIV_ID_RE,
    MAX_INLINE_IMAGES,
    MAX_IMAGE_BYTES,
    ARXIV_TTL_SEC,
    THREAD_COMPRESSION_THRESHOLD,
)


class TestFlagMapping:
    """Test flag to language mapping."""

    def test_flag_to_lang_contains_common_languages(self):
        """Test that common language flags are present."""
        assert FLAG_TO_LANG["jp"] == "Japanese"
        assert FLAG_TO_LANG["us"] == "English"
        assert FLAG_TO_LANG["de"] == "German"

    def test_flag_to_lang_keys_are_lowercase(self):
        """Test that all flag keys are lowercase."""
        for key in FLAG_TO_LANG.keys():
            assert key.islower()

    def test_flag_to_lang_values_are_strings(self):
        """Test that all language values are non-empty strings."""
        for value in FLAG_TO_LANG.values():
            assert isinstance(value, str)
            assert len(value) > 0


class TestFlagRegex:
    """Test FLAG_RE regex pattern."""

    def test_flag_regex_matches_flag_prefix(self):
        """Test regex matches flag- prefix."""
        assert FLAG_RE.match("flag-jp") is not None
        assert FLAG_RE.match("flag-us") is not None

    def test_flag_regex_matches_country_code_alone(self):
        """Test regex matches country code without prefix."""
        assert FLAG_RE.match("jp") is not None
        assert FLAG_RE.match("de") is not None

    def test_flag_regex_extracts_country_code(self):
        """Test regex extracts country code correctly."""
        m = FLAG_RE.match("flag-jp")
        assert m is not None
        assert m.group(1) == "jp"

        m = FLAG_RE.match("fr")
        assert m is not None
        assert m.group(1) == "fr"

    def test_flag_regex_rejects_uppercase(self):
        """Test regex rejects uppercase."""
        assert FLAG_RE.match("FLAG-JP") is None
        assert FLAG_RE.match("JP") is None

    def test_flag_regex_rejects_invalid_patterns(self):
        """Test regex rejects invalid patterns."""
        assert FLAG_RE.match("flag-") is None
        assert FLAG_RE.match("flag") is None
        assert FLAG_RE.match("abc") is None


class TestArxivIdRegex:
    """Test ARXIV_ID_RE regex pattern."""

    def test_arxiv_id_regex_matches_abs_url(self):
        """Test regex matches abs/ URLs."""
        m = ARXIV_ID_RE.search("https://arxiv.org/abs/2410.10169")
        assert m is not None
        assert m.group("id") == "2410.10169"

    def test_arxiv_id_regex_matches_pdf_url(self):
        """Test regex matches pdf/ URLs."""
        m = ARXIV_ID_RE.search("https://arxiv.org/pdf/2506.03242")
        assert m is not None
        assert m.group("id") == "2506.03242"

    def test_arxiv_id_regex_extracts_id_from_url(self):
        """Test regex extracts ID from URL."""
        m = ARXIV_ID_RE.search("https://arxiv.org/abs/2410.10169v1")
        assert m is not None
        assert m.group("id") == "2410.10169v1"

    def test_arxiv_id_regex_matches_with_version(self):
        """Test regex matches URLs with version suffix."""
        m = ARXIV_ID_RE.search("https://arxiv.org/pdf/2410.10169v5")
        assert m is not None
        assert "2410.10169v5" in m.group("id")


class TestConstants:
    """Test configuration constants."""

    def test_max_inline_images_is_positive(self):
        """Test max inline images is positive integer."""
        assert MAX_INLINE_IMAGES > 0
        assert isinstance(MAX_INLINE_IMAGES, int)

    def test_max_image_bytes_is_positive(self):
        """Test max image bytes is positive."""
        assert MAX_IMAGE_BYTES > 0
        assert isinstance(MAX_IMAGE_BYTES, int)

    def test_vision_cache_ttl_is_positive(self):
        """Test vision cache TTL is positive."""
        assert ARXIV_TTL_SEC > 0
        assert isinstance(ARXIV_TTL_SEC, int)

    def test_thread_compression_threshold_is_positive(self):
        """Test thread compression threshold is positive."""
        assert THREAD_COMPRESSION_THRESHOLD > 0
        assert isinstance(THREAD_COMPRESSION_THRESHOLD, int)
