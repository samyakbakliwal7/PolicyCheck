"""Offline retrieval check using a synthetic policy excerpt."""

from deepeval.metrics import ExactMatchMetric
from deepeval.test_case import LLMTestCase
from langchain_core.documents import Document

from ai_security.store import format_docs


def test_policy_excerpt_keeps_source_and_page():
    excerpt = Document(
        page_content="See the renewal terms.",
        metadata={"insurer": "Example", "product": "Basic", "source": "policy.pdf", "page": 7},
    )
    case = LLMTestCase(
        input="Format the retrieved policy excerpt for the agent.",
        actual_output=format_docs([excerpt]),
        expected_output="[Example – Basic | policy.pdf, page 7]\nSee the renewal terms.",
    )
    assert ExactMatchMetric().measure(case) == 1
