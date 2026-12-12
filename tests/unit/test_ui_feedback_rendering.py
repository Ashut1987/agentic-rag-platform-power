"""UI feedback-rendering regression test (UAT fix).

Each assistant answer must render its own sources expander and its
own helpful/not-helpful controls inside its chat bubble, in turn
order — regression: controls for every unrated answer used to be
dumped once at the end of the script (clustering at the bottom
after repeated questions), and earlier answers lost their sources
on rerun because they were never stored in chat history.
"""

import importlib.util
import time
import unittest
from pathlib import Path

if importlib.util.find_spec("streamlit") is None:
    # Lean [test] installs (Milestone 11 #6) are torch/streamlit-free;
    # this AppTest case only runs where the UI stack is present ([dev]).
    raise unittest.SkipTest("streamlit not installed (lean [test] install)")

from streamlit.testing.v1 import AppTest

UI_PATH = Path(__file__).resolve().parents[2] / "src" / "agentic_rag_platform" / "ui.py"


def _seeded_history(turns=3):
    history = []
    for i in range(turns):
        history.append({"role": "user", "text": f"Question {i}?"})
        history.append(
            {
                "role": "assistant",
                "text": f"Answer {i}.",
                "request_id": f"req-{i}",
                "sources": [{"title": f"Doc {i}", "source": f"doc{i}.txt", "chunk_index": i}],
            }
        )
    return history


class UiFeedbackRenderingTests(unittest.TestCase):
    def test_each_answer_renders_own_sources_and_feedback_in_order(self):
        at = AppTest.from_file(str(UI_PATH), default_timeout=60)
        at.session_state["access_token"] = "test-token"
        at.session_state["auth_validated_at"] = time.time()
        at.session_state["tenant_slug"] = "acme"
        at.session_state["chat_history"] = _seeded_history()
        at.run()

        self.assertEqual(len(at.exception), 0)

        expected_tokens = []
        for i in range(3):
            expected_tokens += [
                f"Question {i}?",
                f"Answer {i}.",
                f"- Doc {i} (doc{i}.txt, chunk {i})",
                "Was this answer helpful?",
                "👍 Helpful",
                "👎 Not helpful",
            ]

        sequence = []
        for element in at.main:
            value = getattr(element, "value", None) or getattr(element, "label", None)
            if value in expected_tokens:
                sequence.append(value)
        self.assertEqual(sequence, expected_tokens)

        button_keys = [button.key for button in at.button if button.key]
        self.assertEqual(
            button_keys,
            [key for i in range(3) for key in (f"rating_up_req-{i}", f"rating_down_req-{i}")],
        )


if __name__ == "__main__":
    unittest.main()
