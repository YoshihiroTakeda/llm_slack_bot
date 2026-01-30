"""Tests for image_handler module."""

import pytest
from unittest.mock import Mock, patch, MagicMock

from src.handlers.image_handler import (
    _is_vision_model,
    _extract_image_urls,
    message_has_image_files,
    _download_slack_image_as_data_url,
)


class TestIsVisionModel:
    """Test vision model detection."""

    @patch('src.handlers.image_handler.requests.post')
    def test_is_vision_model_with_vision_capability(self, mock_post):
        """Test detection of vision capability."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "details": {"capabilities": ["vision", "text"]},
        }
        mock_post.return_value = mock_response

        result = _is_vision_model("test-model")
        assert result is True

    @patch('src.handlers.image_handler.requests.post')
    def test_is_vision_model_without_vision(self, mock_post):
        """Test model without vision capability."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "details": {"capabilities": ["text"]},
        }
        mock_post.return_value = mock_response

        result = _is_vision_model("text-model")
        assert result is False

    @patch('src.handlers.image_handler.requests.post')
    def test_is_vision_model_caching(self, mock_post):
        """Test that vision capability is cached."""
        # Patch the cache to ensure clean test
        with patch('src.handlers.image_handler._vision_cache', {}):
            mock_response = Mock()
            mock_response.json.return_value = {
                "details": {"capabilities": ["vision"]},
            }
            mock_post.return_value = mock_response

            # First call
            result1 = _is_vision_model("test-model-unique", cache_ttl=3600)
            # Second call (should use cache)
            result2 = _is_vision_model("test-model-unique", cache_ttl=3600)

            assert result1 == result2
            # API should be called only once due to caching
            assert mock_post.call_count == 1

    @patch('src.handlers.image_handler.requests.post')
    def test_is_vision_model_modalities_field(self, mock_post):
        """Test detection via modalities field."""
        mock_response = Mock()
        mock_response.json.return_value = {
            "model_info": {"modalities": ["vision", "text"]},
        }
        mock_post.return_value = mock_response

        result = _is_vision_model("vision-model")
        assert result is True


class TestExtractImageUrls:
    """Test image URL extraction from messages."""

    def test_extract_image_urls_single_file(self):
        """Test extracting single image URL."""
        messages = [
            {
                "files": [
                    {
                        "mimetype": "image/png",
                        "url_private_download": "https://example.com/image.png"
                    }
                ]
            }
        ]

        urls = _extract_image_urls(messages)
        assert len(urls) == 1
        assert "image.png" in urls[0]

    def test_extract_image_urls_multiple_files(self):
        """Test extracting multiple image URLs."""
        messages = [
            {
                "files": [
                    {"mimetype": "image/png", "url_private_download": "https://example.com/1.png"},
                    {"mimetype": "image/jpeg", "url_private_download": "https://example.com/2.jpg"},
                ]
            }
        ]

        urls = _extract_image_urls(messages)
        assert len(urls) == 2

    def test_extract_image_urls_ignores_non_images(self):
        """Test that non-image files are ignored."""
        messages = [
            {
                "files": [
                    {"mimetype": "application/pdf", "url_private_download": "https://example.com/doc.pdf"},
                    {"mimetype": "image/png", "url_private_download": "https://example.com/image.png"},
                ]
            }
        ]

        urls = _extract_image_urls(messages)
        assert len(urls) == 1
        assert "image.png" in urls[0]

    def test_extract_image_urls_respects_max_images(self):
        """Test that max_images limit is respected."""
        messages = [
            {
                "files": [
                    {"mimetype": "image/png", "url_private_download": f"https://example.com/{i}.png"}
                    for i in range(10)
                ]
            }
        ]

        urls = _extract_image_urls(messages, max_images=3)
        assert len(urls) == 3

    def test_extract_image_urls_no_duplicates(self):
        """Test that duplicate URLs are removed."""
        messages = [
            {
                "files": [
                    {"mimetype": "image/png", "url_private_download": "https://example.com/image.png"},
                    {"mimetype": "image/png", "url_private_download": "https://example.com/image.png"},
                ]
            }
        ]

        urls = _extract_image_urls(messages)
        assert len(urls) == 1

    def test_extract_image_urls_from_multiple_messages(self):
        """Test extracting images from multiple messages."""
        messages = [
            {"files": [{"mimetype": "image/png", "url_private_download": "https://example.com/1.png"}]},
            {"files": [{"mimetype": "image/jpeg", "url_private_download": "https://example.com/2.jpg"}]},
        ]

        urls = _extract_image_urls(messages)
        assert len(urls) == 2

    def test_extract_image_urls_empty_messages(self):
        """Test with empty messages."""
        urls = _extract_image_urls([])
        assert urls == []

    def test_extract_image_urls_no_files(self):
        """Test with messages without files."""
        messages = [{"text": "hello"}]
        urls = _extract_image_urls(messages)
        assert urls == []


class TestMessageHasImageFiles:
    """Test image file detection in messages."""

    def test_message_has_image_files_with_image(self):
        """Test detection of image files."""
        message = {
            "files": [
                {"mimetype": "image/png", "url": "https://example.com/image.png"}
            ]
        }

        result = message_has_image_files(message)
        assert result is True

    def test_message_has_image_files_without_image(self):
        """Test message without images."""
        message = {
            "files": [
                {"mimetype": "application/pdf", "url": "https://example.com/doc.pdf"}
            ]
        }

        result = message_has_image_files(message)
        assert result is False

    def test_message_has_image_files_no_files(self):
        """Test message with no files."""
        message = {"text": "hello"}
        result = message_has_image_files(message)
        assert result is False

    def test_message_has_image_files_empty_files(self):
        """Test message with empty files list."""
        message = {"files": []}
        result = message_has_image_files(message)
        assert result is False

    def test_message_has_image_files_none_files(self):
        """Test message with None files."""
        message = {"files": None}
        result = message_has_image_files(message)
        assert result is False

    def test_message_has_image_files_multiple_images(self):
        """Test message with multiple images."""
        message = {
            "files": [
                {"mimetype": "image/png", "url": "https://example.com/1.png"},
                {"mimetype": "image/jpeg", "url": "https://example.com/2.jpg"},
            ]
        }

        result = message_has_image_files(message)
        assert result is True
