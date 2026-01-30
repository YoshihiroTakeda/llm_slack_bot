"""Pytest configuration and fixtures."""

import pytest
import sys
import os

# Ensure Slack tokens are not set during tests to avoid auth errors
os.environ.pop("SLACK_BOT_TOKEN", None)
os.environ.pop("SLACK_APP_TOKEN", None)
os.environ.pop("SLACK_SIGNING_SECRET", None)

# Add parent directory to path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def mock_slack_client():
    """Create a mock Slack client."""
    from unittest.mock import Mock
    client = Mock()
    client.auth_test.return_value = {"user_id": "U123456"}
    return client


@pytest.fixture
def sample_message():
    """Create a sample Slack message."""
    return {
        "type": "message",
        "user": "U123456",
        "text": "Hello world",
        "ts": "1234567890.000100",
    }


@pytest.fixture
def sample_thread_messages():
    """Create sample thread messages."""
    return [
        {
            "type": "message",
            "user": "U111111",
            "text": "Thread starter",
            "ts": "1234567890.000100",
        },
        {
            "type": "message",
            "user": "U222222",
            "text": "Reply 1",
            "ts": "1234567890.000200",
        },
        {
            "type": "message",
            "user": "U111111",
            "text": "Reply 2",
            "ts": "1234567890.000300",
        },
    ]


@pytest.fixture
def sample_arxiv_metadata():
    """Create sample arXiv metadata."""
    return {
        "id": "2410.10169",
        "title": "Test Paper Title",
        "authors": ["John Doe", "Jane Smith"],
        "summary": "This is a test paper abstract.",
    }


@pytest.fixture
def sample_message_with_image():
    """Create a sample message with image file."""
    return {
        "type": "message",
        "user": "U123456",
        "text": "Check this image",
        "ts": "1234567890.000100",
        "files": [
            {
                "id": "F123",
                "name": "image.png",
                "mimetype": "image/png",
                "url_private": "https://slack.com/image.png",
                "url_private_download": "https://slack.com/image.png",
            }
        ],
    }
