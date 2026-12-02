"""Quote answers: the model picks line numbers, the app copies the lines. Nothing the model writes reaches the reader."""
import json

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver

from rag_lab.config import settings
from rag_lab.pipeline import ollama, quotes
from rag_lab.pipeline.graph import workflow
from rag_lab.pipeline.state import ABSTAIN_MESSAGE, SERVICE_UNAVAILABLE_MESSAGE
from conftest import token_for

# The real functions, taken before the autouse stand-ins replace them.
_REAL_CHAT, _REAL_OLLAMA, _REAL_VERIFY = quotes._chat, ollama.chat, ollama.verify_chat_model

PASSAGE = ("# File: closing\n# Closing the shop\n## Checklist\n1. Count the till twice.\n2. Set the alarm.\n\n"
           "The keys stay with the duty manager. Nobody takes them\nhome overnight.")
PRICES = "# File: prices\n## Sheet 2026\nService | Price EUR\nService: Brake bleed | Price EUR: 35"


def test_units_are_list_items_rows_and_whole_sentences_without_headings():
    headings, lines = quotes.units(PASSAGE)
    assert headings == ["File: closing", "Closing the shop", "Checklist"]
    assert lines == ["1. Count the till twice.", "2. Set the alarm.", "The keys stay with the duty manager.",
                     "Nobody takes them home overnight."], "a sentence wrapped over two lines is one unit"
    assert quotes.units(PRICES)[1] == ["Service | Price EUR", "Service: Brake bleed | Price EUR: 35"]


def _model(monkeypatch, lines, prompt_tokens=100, seen=None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": json.dumps({"lines": lines})}, "prompt_eval_count": prompt_tokens})

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(ollama, "chat", _REAL_OLLAMA)
    monkeypatch.setattr(quotes, "_chat", lambda system, user, _t=None: _REAL_CHAT(system, user, transport))


def test_picked_lines_come_back_word_for_word_in_document_order(monkeypatch):
    seen: list[dict] = []
    _model(monkeypatch, [6, 2, 2, 99, -1, 0], seen=seen)  # repeats and numbers that were never shown are ignored
    selection = quotes.select_quotes("How do I close?", [PASSAGE, PRICES])
    assert selection.quotes == ["2. Set the alarm.", "Service: Brake bleed | Price EUR: 35"]
    assert selection.passages == [0, 1] and not selection.truncated and selection.skipped == 0
    sent = seen[0]
    assert sent["options"] == {"temperature": 0, "seed": settings.ollama_seed, "num_ctx": settings.ollama_num_ctx}
    assert sent["think"] is False and sent["format"]["required"] == ["lines"]
    assert "[1] 1. Count the till twice." in sent["messages"][1]["content"]


@pytest.mark.parametrize("installed, reason", [
    ([{"name": "qwen3:8b", "digest": "other-weights"}], "not the pinned model"), ([], "not installed")])
def test_a_model_that_is_not_the_pinned_one_is_never_asked(installed, reason, monkeypatch):
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        return httpx.Response(200, json={"models": installed})

    monkeypatch.setattr(ollama, "verify_chat_model", _REAL_VERIFY)
    with pytest.raises(ollama.ModelUnavailableError, match=reason):
        _REAL_OLLAMA("system", "user", transport=httpx.MockTransport(handler))
    assert asked == ["/api/tags"], "the question was never sent"


def test_the_pinned_model_is_asked_and_only_on_this_machine(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b", "digest": settings.chat_model_digest}]})
        return httpx.Response(200, json={"message": {"content": "ok"}})

    monkeypatch.setattr(ollama, "verify_chat_model", _REAL_VERIFY)
    assert _REAL_OLLAMA("s", "u", transport=httpx.MockTransport(handler)).content == "ok"
    monkeypatch.setattr(settings, "ollama_base_url", "http://models.example.com:11434")
    with pytest.raises(ollama.ModelUnavailableError, match="loopback"):
        _REAL_OLLAMA("s", "u", transport=httpx.MockTransport(handler))


@pytest.mark.parametrize("installed, pulled, code", [
    (["pinned"], 0, 0),            # already the measured weights: nothing to fetch
    (["other"], 0, 1),             # other weights are reported, never overwritten
    (["", "pinned"], 1, 0),        # absent: fetched once, then checked
    (["", "other"], 1, 1)])        # the registry tag moved
def test_setup_pulls_only_a_missing_model(installed, pulled, code, monkeypatch):
    answers = iter([settings.chat_model_digest if d == "pinned" else d for d in installed])
    last = [""]

    def digest(*args):
        last[0] = next(answers, last[0])
        return last[0]

    runs: list[list[str]] = []
    monkeypatch.setattr(ollama, "model_digest", digest)
    monkeypatch.setattr(ollama, "verify_chat_model", _REAL_VERIFY)
    monkeypatch.setattr(ollama.subprocess, "run", lambda command, check: runs.append(command))
    assert ollama.main() == code
    assert runs == [["ollama", "pull", settings.chat_model]] * pulled


def test_a_passage_that_does_not_fit_is_left_out_whole_and_counted(monkeypatch):
    monkeypatch.setattr(settings, "ollama_num_ctx", 1100)  # room for about 300 characters
    context, index, skipped = quotes.numbered_context([PASSAGE, "word " * 200 + "end.", PRICES])
    assert skipped == 1 and "word word" not in context and {p for p, _, _ in index} == {0, 2}


@pytest.mark.parametrize("reply", [httpx.Response(500), httpx.Response(200, json={"message": {"content": "not json"}}),
                                   httpx.Response(200, json={"message": {"content": '{"lines": "1"}'}})])
def test_a_broken_reply_is_an_error_not_an_answer(reply, monkeypatch):
    monkeypatch.setattr(ollama, "chat", _REAL_OLLAMA)
    monkeypatch.setattr(quotes, "_chat", _REAL_CHAT)
    with pytest.raises(quotes.SelectorUnavailableError):
        quotes.select_quotes("q", [PASSAGE], transport=httpx.MockTransport(lambda request: reply))


@pytest.fixture
def quoting(monkeypatch, rollback_index):
    return rollback_index


def _ask(question: str, user: str = "dave"):
    engine = workflow.compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": f"q-{question[:8]}-{user}"}}
    for _ in engine.stream({"workspace_id": "default", "session_id": "s", "principal_token": token_for(user),
                            "question": question, "history": []}, config=config):
        pass
    return engine.get_state(config)


def test_a_quoted_answer_is_released_without_graders_or_masking(quoting, monkeypatch):
    (quoting / "contacts.md").write_text("The on-call address for the rollback SLA is oncall@shop.example.", encoding="utf-8")
    from rag_lab.ingestion.ingest import ingest_workspace

    assert ingest_workspace("default", str(quoting.parent)).ok
    monkeypatch.setattr(quotes, "_chat", lambda system, user, _t=None: {
        "lines": [int(line.split("]")[0][1:]) for line in user.splitlines() if "oncall@" in line], "prompt_tokens": 50})
    state = _ask("What is the on-call address for the rollback SLA?")
    assert not state.next
    assert state.values["generation"] == "The on-call address for the rollback SLA is oncall@shop.example."
    assert [c.split("] ", 1)[1] for c in state.values["citations"]] == ["everyone/contacts.md"]


def test_the_audit_log_records_which_passages_were_used_never_their_text(quoting):
    from rag_lab.security.audit import export_events

    state = _ask("What is the rollback SLA?")
    assert state.values["quotes"]
    recorded = json.dumps(export_events())
    assert "company_policy.md" in recorded
    assert "under 5 minutes" not in recorded


def test_nothing_picked_is_not_found_and_released(quoting, monkeypatch):
    monkeypatch.setattr(quotes, "_chat", lambda *a, **k: {"lines": [], "prompt_tokens": 50})
    state = _ask("What is the rollback SLA?")
    assert not state.next and state.values["generation"] == ABSTAIN_MESSAGE and state.values["citations"] == []


def test_without_the_model_server_there_is_no_answer_and_no_queue(quoting, monkeypatch):
    def down(*a, **k):
        raise quotes.SelectorUnavailableError("ConnectError")

    monkeypatch.setattr(quotes, "_chat", down)
    state = _ask("What is the rollback SLA?", user="dave")
    assert not state.next and state.values["generation"] == SERVICE_UNAVAILABLE_MESSAGE
    assert state.values["citations"] == [] and any(d.startswith("answer_unavailable") for d in state.values["degraded"])


def test_a_possibly_cut_prompt_waits_for_a_person(quoting, monkeypatch):
    monkeypatch.setattr(quotes, "_chat", lambda *a, **k: {"lines": [1], "prompt_tokens": settings.ollama_num_ctx})
    state = _ask("What is the rollback SLA?", user="dave")
    assert state.next == ("human_approval",)


def test_a_follow_up_is_selected_on_the_users_words_beside_the_earlier_question(monkeypatch):
    from rag_lab.pipeline.generation import generate_node

    asked: list[str] = []
    monkeypatch.setattr(quotes, "_chat", lambda system, user, _t=None: asked.append(user) or {"lines": [], "prompt_tokens": 1})
    generate_node({"documents": [PASSAGE], "citations": ["[a] closing.md"], "asked_question": "And the alarm?",
                "original_question": "And the alarm? (till count)", "telemetry": {"contextualized": True},
                "history": [{"question": "How is the till counted?", "released": True}]})
    assert asked[0].endswith("Question: And the alarm? (a follow-up to: How is the till counted?)")


# --- conflicting versions --------------------------------------------------------------------------------

def _chunk(file: str, line: str) -> str:
    name = file.rsplit(".", 1)[0].replace("_", " ")
    return f"# File: {name}\n# {name.title()}\n## Allowance\n{line}"


def test_versions_that_differ_only_in_figures_are_flagged_and_nothing_else():
    from rag_lab.ingestion.conflicts import find_conflicts

    rule = "Staff receive {} days of paid holiday per year."
    files = {"holiday_2024.docx": rule.format(22), "holiday_2026.md": rule.format(25),
             "holiday_2027.md": "Holiday is {} days.".format(26),      # reworded: not detected, by design
             "bike_small.md": "It has 8 gears.", "bike_large.md": "It has 11 gears.",  # different things
             "sick_2024.md": "Phone before 08:30.", "sick_2026.md": "Phone before 08:30."}  # same figure
    chunks = [_chunk(f, line) for f, line in files.items()]
    metas = [{"source": f, "clearance": "public"} for f in files]
    found = {(metas[p]["source"], other) for p, _, other in find_conflicts(chunks, metas)}
    assert found == {("holiday_2024.docx", "holiday_2026.md"), ("holiday_2026.md", "holiday_2024.docx")}
    secret = [dict(metas[0], clearance="secret"), metas[1]]
    assert find_conflicts(chunks[:2], secret) == [], "a warning must never name a file its reader may not see"


def test_quoting_a_conflicting_sentence_waits_for_review_and_says_why(quoting, monkeypatch):
    from rag_lab.ingestion.ingest import ingest_workspace

    for year, days in ((2024, 22), (2026, 25)):
        (quoting / f"holiday_policy_{year}.md").write_text(
            f"# Holiday policy {year}\n\nFull-time staff receive {days} days of paid holiday per year.\n", encoding="utf-8")
    result = ingest_workspace("default", str(quoting.parent))
    assert any("everyone/holiday_policy_2024.md and everyone/holiday_policy_2026.md state different figures" in w for w in result.warnings)
    monkeypatch.setattr(quotes, "_chat", lambda system, user, _t=None: {
        "lines": [int(line.split("]")[0][1:]) for line in user.splitlines() if "25 days" in line], "prompt_tokens": 50})

    state = _ask("How many days of paid holiday do full-time staff receive?")

    assert state.next == ("human_approval",)
    assert any(d.startswith("conflicting_versions:") and "2024" in d for d in state.values["degraded"])
    quote = state.values["quotes"][0]
    assert quote["source"] == "everyone/holiday_policy_2026.md" and quote["section"] == "Holiday policy 2026" and quote["modified"]


def test_quotes_are_shown_as_plain_text_with_their_source():
    from pathlib import Path

    source = (Path(__file__).resolve().parent.parent / "rag_lab" / "ui" / "streamlit_app.py").read_text(encoding="utf-8")
    body = source.split("def render_answer(")[1].split("\ndef ")[0]
    assert 'st.text(quote.get("text", ""))' in body and "markdown(" not in body


FIRST = ("# File: refunds\n# Refunds\n1. Open the till.\n2. Scan the receipt:\n   hold it flat.\n"
         "\nManagers may watch.\n\n3. Choose the reason\nfrom the list.")
SECOND = "# File: refunds\n# Refunds\n4. Staple the slip.\n1. A new list starts here.\n- A bullet stands alone.\n- So does this."
OTHER = "# File: opening\n# Opening\n5. Unlock the door."


@pytest.mark.parametrize("picked", [[1, 2], [3, 5], [1, 7]])  # neighbours, a wrapped half, the next passage
def test_picking_two_steps_of_a_numbered_list_quotes_the_whole_list(picked, monkeypatch):
    _model(monkeypatch, picked)
    selection = quotes.select_quotes("How do I refund?", [FIRST, SECOND, OTHER])
    assert selection.quotes == ["1. Open the till.", "2. Scan the receipt:", "hold it flat.", "3. Choose the reason",
                                "from the list.", "4. Staple the slip."]
    assert selection.passages == [0, 1]


@pytest.mark.parametrize("picked, quoted", [
    ([1], ["1. Open the till."]),                        # one step is a single fact
    ([2, 3], ["2. Scan the receipt:", "hold it flat."]),  # a step and its wrapped line are still one step
    ([1, 4], ["1. Open the till.", "Managers may watch."]),  # prose between steps is not a step
    ([1, 8], ["1. Open the till.", "1. A new list starts here."]),  # numbering that starts again is another list
    ([9, 10], ["A bullet stands alone.", "So does this."]),
    ([7, 11], ["4. Staple the slip.", "5. Unlock the door."])])  # another section never joins
def test_anything_less_is_quoted_as_picked(picked, quoted, monkeypatch):
    _model(monkeypatch, picked)
    assert quotes.select_quotes("What?", [FIRST, SECOND, OTHER]).quotes == quoted


def test_setup_shows_the_lines_that_pin_another_model(monkeypatch, capsys):
    monkeypatch.setattr(settings, "chat_model", "bigger:32b")
    monkeypatch.setattr(settings, "chat_model_digest", "")
    monkeypatch.setattr(ollama, "model_digest", lambda *args: "abc123")
    monkeypatch.setattr(ollama.subprocess, "run", lambda *a, **k: pytest.fail("an installed model is not pulled again"))
    assert ollama.main() == 1, "nothing is pinned until the reader sets it"
    out = capsys.readouterr().out
    assert "OLLAMA_MODEL=bigger:32b\nOLLAMA_MODEL_DIGEST=abc123\n" in out


def test_a_repeated_step_is_quoted_each_time(monkeypatch):
    _model(monkeypatch, [1, 2])
    procedure = "# File: reset\n## Reset\n1. Switch off the power.\n2. Replace the fuse.\n3. Switch off the power."
    assert quotes.select_quotes("q", [procedure]).quotes == [
        "1. Switch off the power.", "2. Replace the fuse.", "3. Switch off the power."]


def test_the_same_sentence_in_two_files_keeps_both_sources(monkeypatch):
    _model(monkeypatch, [1, 2])
    selection = quotes.select_quotes("q", ["# File: uk\n## Leave\nYou get 25 days.", "# File: de\n## Leave\nYou get 25 days."])
    assert selection.quotes == ["You get 25 days.", "You get 25 days."]
    assert selection.passages == [0, 1] and [position for position, _ in selection.origins] == [0, 1]


def test_two_numbered_lists_separated_by_prose_do_not_merge(monkeypatch):
    _model(monkeypatch, [4, 5])
    passage = (
        "# File: travel\n## Rules\n"
        "1. Keep all receipts.\n\n"
        "Expenses need approval.\n\n"
        "1. Request pre-approval.\n"
        "2. Book economy flights.\n"
        "3. Submit within 14 days."
    )
    assert quotes.select_quotes("q", [passage]).quotes == [
        "1. Request pre-approval.",
        "2. Book economy flights.",
        "3. Submit within 14 days.",
    ]


def test_files_whose_names_differ_by_a_small_number_are_different_things():
    from rag_lab.ingestion.conflicts import find_conflicts

    files = {"room_1.md": "The room seats 10 people.", "room_2.md": "The room seats 20 people."}
    chunks = [_chunk(f, line) for f, line in files.items()]
    metas = [{"source": f, "clearance": "public"} for f in files]
    assert find_conflicts(chunks, metas) == []


def test_the_rule_line_under_a_table_header_is_not_a_quotable_unit():
    _, lines = quotes.units("# File: prices\n## Prices\nItem | Price\n--- | ---\n|:---|---:|\nTea | 3\n")
    assert lines == ["Item | Price", "Tea | 3"]
