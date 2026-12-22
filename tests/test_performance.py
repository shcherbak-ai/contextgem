# SPDX-FileCopyrightText: Shcherbak AI AS
# SPDX-License-Identifier: Apache-2.0

"""
Module defining tests for extraction benchmarks.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from contextgem.public import DocumentLLM, ModelAPIError
from tests.base import BaseTest
from tests.benchmark.core import _judge_target, run_benchmark_for_module


class TestPerformance(BaseTest):
    """
    Tests that execute the extraction benchmarks.
    """

    @pytest.mark.vcr
    def test_benchmarks(self):
        """
        Executes extraction benchmarks to evaluate the accuracy and reliability
        of the extraction pipeline.

        This test runs a suite of benchmark scenarios and asserts that the total benchmark
        scores meet or exceed a set minimum score.

        The benchmarks are particularly important for validating the impact of prompt changes
        and ensuring that extraction quality remains high as the system evolves. If a benchmark
        score falls below the threshold, the test fails, signaling a potential regression in
        extraction performance.
        """

        # The benchmark unsets the system message of the judge LLM, so the judge
        # is a new LLM with the settings of the reasoner, not the shared reasoner
        judge_llm = DocumentLLM(**self._llm_reasoner_kwargs_openai)

        run_benchmark_for_module(
            llm=self.llm_extractor,
            judge_llm=judge_llm,
            module_name="tests.benchmark.configs.dev_contract",
            benchmark_name="Dev Contract (Text Only)",
        )

    def test_judge_target(self):
        """
        Tests that an answer of the judge LLM without a valid rating scores 0 and is
        given as the justification, and that the error of a failed request to the judge
        LLM is raised, instead of scoring the extracted items 0 for it.

        The chat with the judge LLM is stubbed, i.e. no cassette is required.
        """

        def judge() -> tuple[int, str]:
            """
            Judges the items of an aspect.
            """
            return _judge_target(self.llm_reasoner, "aspect", "Term", "2 years", "Text")

        for answer, expected in [
            ('{"rating": 5, "justification": ""}', (5, "")),
            ('{"rating": 5, "justification": null}', (5, "")),
            (' {"rating": 3, "justification": " Incomplete. "} ', (3, "Incomplete.")),
        ]:
            with patch.object(DocumentLLM, "chat", return_value=answer):
                assert judge() == expected

        for answer in [
            "Rating: 5",
            "[5]",
            '{"justification": ""}',
            '{"rating": 50, "justification": ""}',
            '{"rating": "high", "justification": ""}',
        ]:
            with patch.object(DocumentLLM, "chat", return_value=answer):
                rating, justification = judge()
            assert rating == 0
            assert justification.endswith(f"no valid rating: {answer}")

        error = ModelAPIError("The request failed")
        with (
            patch.object(DocumentLLM, "chat", side_effect=error),
            pytest.raises(ModelAPIError) as exc_info,
        ):
            judge()
        assert exc_info.value is error
