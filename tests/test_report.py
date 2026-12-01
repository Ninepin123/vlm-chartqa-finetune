"""README results-block injection keeps hand-written text intact."""

from chartqa_vlm.report import RESULTS_END, RESULTS_START, inject_results_block


def test_placeholder_expanded_into_markers():
    text = "## 實驗結果\n\n<!-- RESULTS -->\n\n## Next\n"
    out = inject_results_block(text, "TABLE")
    assert out == f"## 實驗結果\n\n{RESULTS_START}\nTABLE\n{RESULTS_END}\n\n## Next\n"


def test_only_marked_block_is_replaced():
    text = f"intro\n{RESULTS_START}\nOLD\n{RESULTS_END}\n\nmy analysis stays\n"
    out = inject_results_block(text, "NEW")
    assert out == f"intro\n{RESULTS_START}\nNEW\n{RESULTS_END}\n\nmy analysis stays\n"


def test_no_markers_returns_none():
    assert inject_results_block("no markers here", "X") is None
