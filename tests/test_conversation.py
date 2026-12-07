import json

from eleos.core.conversation import (
    Conversation,
    RUNTIME_CONTEXT_PREFIX,
    ToolCall,
    _MAX_API_CONTEXT_CHARS,
    _MAX_LIVE_TOOL_RESULT_CHARS,
    bound_api_messages,
)


def test_compact_preserves_system_and_replaces_phase_history() -> None:
    conversation = Conversation()
    conversation.add_system("permanent constraints", cache=True)
    conversation.add_user("large phase prompt")
    conversation.add_assistant(
        tool_calls=[ToolCall(id="call-1", name="read_file", arguments={"path": "x"})]
    )
    conversation.add_tool_result("call-1", "read_file", "large tool output")

    conversation.compact("accepted evidence")

    messages = conversation.to_api_messages()
    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[0]["content"] == "permanent constraints"
    assert messages[1]["content"] == "accepted evidence"
    assert messages[1]["cache_control"] == {"type": "ephemeral"}


def test_tool_results_are_bounded_before_the_next_provider_request() -> None:
    conversation = Conversation()
    full = "result head\n" + "x" * 1_230_000 + "\nfailure tail"

    bounded = conversation.add_tool_result("call-large", "search", full)
    messages = conversation.to_api_messages()

    assert len(bounded) == _MAX_LIVE_TOOL_RESULT_CHARS
    assert "result head" in bounded
    assert "failure tail" in bounded
    assert "rerun a narrower search/read" in bounded
    assert len(messages[0]["content"]) == _MAX_LIVE_TOOL_RESULT_CHARS


def test_phase_handoff_retains_newest_unique_read_evidence_across_compactions() -> None:
    conversation = Conversation()
    conversation.add_system("contract")
    first = ToolCall(id="first", name="read_file", arguments={"path": "source.cpp"})
    conversation.add_assistant("inspect", [first])
    conversation.add_tool_result(first.id, first.name, "old exact source")

    first_stats = conversation.compact_with_tool_evidence(
        "selected hypothesis one",
        tool_names=frozenset({"read_file"}),
    )
    repeated = ToolCall(
        id="repeated",
        name="read_file",
        arguments={"path": "source.cpp"},
    )
    conversation.add_assistant("confirm current source", [repeated])
    conversation.add_tool_result(repeated.id, repeated.name, "new exact source")

    second_stats = conversation.compact_with_tool_evidence(
        "selected hypothesis two",
        tool_names=frozenset({"read_file"}),
    )
    rendered = "\n".join(
        str(message.get("content") or "")
        for message in conversation.to_api_messages()
    )

    assert first_stats["retained_interactions"] == 1
    assert second_stats["prior_interactions"] == 1
    assert second_stats["duplicate_interactions"] == 1
    assert second_stats["retained_interactions"] == 1
    assert "new exact source" in rendered
    assert "old exact source" not in rendered


def test_phase_handoff_excludes_mutation_tools_and_enforces_total_budget() -> None:
    conversation = Conversation()
    conversation.add_system("contract")
    edit = ToolCall(
        id="edit",
        name="edit_file",
        arguments={"path": "source.cpp", "search": "a", "replace": "b"},
    )
    conversation.add_assistant("edit", [edit])
    conversation.add_tool_result(edit.id, edit.name, "OK")
    for index in range(8):
        read = ToolCall(
            id=f"read-{index}",
            name="read_file",
            arguments={"path": f"source-{index}.cpp"},
        )
        conversation.add_assistant("inspect", [read])
        conversation.add_tool_result(
            read.id,
            read.name,
            f"evidence-{index}-head\n" + ("x" * 7_900) + f"\nevidence-{index}-tail",
        )

    stats = conversation.compact_with_tool_evidence(
        "selected hypothesis",
        tool_names=frozenset({"read_file"}),
        max_evidence_chars=28_000,
    )
    rendered = "\n".join(
        str(message.get("content") or "")
        for message in conversation.to_api_messages()
    )

    assert stats["available_interactions"] == 8
    assert stats["retained_interactions"] < 8
    assert stats["evidence_chars"] <= 28_000
    assert '"tool":"edit_file"' not in rendered
    assert "evidence-7-tail" in rendered
    assert "evidence-0-tail" not in rendered


def test_phase_handoff_evidence_survives_checkpoint_restore_and_fork() -> None:
    conversation = Conversation()
    conversation.add_system("contract")
    call = ToolCall(id="read", name="read_file", arguments={"path": "source.cpp"})
    conversation.add_assistant("inspect", [call])
    conversation.add_tool_result(call.id, call.name, "durable exact source")
    conversation.compact_with_tool_evidence(
        "selected hypothesis",
        tool_names=frozenset({"read_file"}),
    )

    restored = Conversation.from_list(conversation.as_list())
    restored.restore_retained_tool_evidence(conversation.retained_tool_evidence())
    restored.compact_with_tool_evidence(
        "next selected hypothesis",
        tool_names=frozenset(),
    )
    branch = restored.fork("implement selected hypothesis")
    rendered = "\n".join(
        str(message.get("content") or "")
        for message in branch.to_api_messages()
    )

    assert "durable exact source" in rendered
    assert branch.retained_tool_evidence() == restored.retained_tool_evidence()


def test_strategy_carries_selected_prior_reads_and_fresh_reads_across_restore() -> None:
    conversation = Conversation()
    for path in ("retired", "useful"):
        call = ToolCall(path, "read_file", {"path": path})
        conversation.add_assistant(tool_calls=[call])
        conversation.add_tool_result(path, "read_file", path + " evidence")
    conversation.compact_with_tool_evidence("choose", tool_names=frozenset({"read_file"}))
    restored = Conversation.from_list(conversation.as_list())
    records = conversation.retained_tool_evidence()
    restored.restore_retained_tool_evidence(records)
    selected = "E-" + records[1]["key"][:12]
    assert selected in restored.messages[-1].content
    call = ToolCall("fresh", "read_file", {"path": "fresh"})
    restored.add_assistant(tool_calls=[call])
    restored.add_tool_result("fresh", "read_file", "fresh exact evidence")
    restored.compact_with_tool_evidence("act", tool_names=frozenset({"read_file"}), carry_refs={selected})
    context = restored.messages[-1].content
    assert "useful evidence" in context and "fresh exact evidence" in context
    assert "retired evidence" not in context


def test_user_steering_survives_window_eviction_and_phase_compaction() -> None:
    conversation = Conversation()
    conversation.add_system("contract")
    conversation.add_assistant("already started")
    conversation.add_user("User-provided runtime context:\nKeep the full workload.")
    for i in range(20):
        conversation.add_assistant(f"observation {i}: " + "x" * 200)
    messages, stats = bound_api_messages(conversation.as_list(), max_chars=1000, worker_window=True)
    assert stats["dropped_groups"] > 0
    assert any("Keep the full workload." in m["content"] for m in messages)
    conversation.compact("completed branch")
    assert any("Keep the full workload." in m["content"] for m in conversation.as_list())


def test_checkpoint_tool_evidence_accepts_exact_handoff_limit() -> None:
    values = [
        {"key": f"{index:064x}", "content": "x" * length}
        for index, length in enumerate((7_000, 7_000, 7_000, 6_994), 1)
    ]
    conversation = Conversation()

    conversation.restore_retained_tool_evidence(values)

    assert conversation.retained_tool_evidence() == values


def test_provider_request_compacts_old_tool_history_to_total_budget() -> None:
    conversation = Conversation()
    conversation.add_system("permanent contract")
    conversation.add_user("current branch task")
    for index in range(60):
        call = ToolCall(
            id=f"call-{index}",
            name="read_file",
            arguments={"path": f"source-{index}.cpp", "context": "a" * 2_000},
        )
        conversation.add_assistant("investigating " + "n" * 600, [call])
        conversation.add_tool_result(
            call.id,
            call.name,
            f"result-{index}-head\n" + "x" * 7_900 + f"\nresult-{index}-tail",
        )

    messages = conversation.to_api_messages()

    import json

    rendered = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
    assert len(rendered) <= _MAX_API_CONTEXT_CHARS
    assert conversation.last_api_compaction["dropped_groups"] > 0
    assert "permanent contract" in rendered
    assert "current branch task" in rendered
    assert "result-59-tail" in rendered
    assert "_compacted_history" not in rendered


def test_bounded_api_messages_does_not_mutate_audit_source() -> None:
    source = [
        {"role": "system", "content": "contract"},
        {"role": "user", "content": "branch task"},
        {
            "role": "assistant",
            "content": "inspect",
            "tool_calls": [{
                "id": "large",
                "type": "function",
                "function": {"name": "search", "arguments": "{}"},
            }],
        },
        {"role": "tool", "tool_call_id": "large", "content": "x" * 120_000},
    ]

    bounded, stats = bound_api_messages(source, max_chars=10_000)

    assert len(source[3]["content"]) == 120_000
    assert all(message.get("tool_call_id") != "large" for message in bounded)
    assert stats["dropped_groups"] == 1
    assert stats["final_chars"] <= 10_000


def test_focused_branch_can_recover_evicted_evidence_and_keeps_parallel_batch() -> None:
    conversation = Conversation()
    conversation.add_system("verified contract")
    conversation.add_user("compare two implementations")
    first = ToolCall("probe", "run_diagnostic", {"probe": "instrumented run"})
    conversation.add_assistant(tool_calls=[first])
    observation = "historical-marker" + "x" * 6500 + " timing invalid"
    conversation.add_tool_result(first.id, first.name, observation)
    conversation.add_user(RUNTIME_CONTEXT_PREFIX + "keep both outputs")
    for i in range(10):
        read = ToolCall(str(i), "read_file", {"path": f"part-{i}"})
        conversation.add_assistant(tool_calls=[read])
        conversation.add_tool_result(read.id, read.name, "source " * 900)
    parallel = [ToolCall(f"parallel-{i}", "read_file", {"path": str(i)}) for i in range(12)]
    conversation.add_assistant(tool_calls=parallel)
    for call in parallel:
        conversation.add_tool_result(call.id, call.name, "recent " * 1000)
    conversation.add_user("follow up on the batch")

    messages = conversation.to_api_messages(focused_branch=True, focused_limit=90_000)
    assert conversation.last_api_compaction["dropped_groups"] > 0
    assert observation not in str(messages)
    assert "verified contract" in str(messages) and "keep both outputs" in str(messages)
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == [c.id for c in parallel]
    matches = json.loads(conversation.recall_tool_result(query="historical-MARKER"))["matches"]
    index = matches[0]["result_index"]
    assert f"run_diagnostic result_index={index}" in str(messages)
    pages = []
    offset = 0
    while offset is not None:
        page = json.loads(conversation.recall_tool_result(result_index=index, offset=offset))
        pages.append(page["text"])
        offset = page["next_offset"]
    assert "".join(pages).endswith(observation)


def test_branch_handoff_is_anchored_to_a_complete_worker_exchange() -> None:
    conv = Conversation()
    conv.add_system("preserve exact output")
    conv.add_user("isolate the cost")
    finding = "Finding: phase A failed before measurement.\r\nNext check: measure phase B alone."
    failed = ToolCall("trial", "run_target", {})
    conv.add_assistant(tool_calls=[failed])
    conv.add_tool_result(failed.id, failed.name, json.dumps({
        "exit_code": 9, "stdout": "irrelevant" * 2000, "failure_phase": "prepare",
        "verification_passed": False,
    }))
    probe = ToolCall("probe", "read_file", {"path": "observation"})
    conv.add_assistant("Finding: unfinished note", [probe])
    conv.add_tool_result(probe.id, probe.name, finding)
    assert conv.to_api_messages(focused_branch=True) == conv.as_list()
    conv.add_user(RUNTIME_CONTEXT_PREFIX + "preserve both measurements")
    edit = ToolCall("change", "edit_file", {"path": "app", "search": "A", "replace": "B"})
    conv.add_assistant(finding, [edit])
    conv.add_tool_result(edit.id, edit.name, "OK")
    status = "Current run_target verification: unverified."
    messages = conv.to_api_messages(focused_branch=True, branch_status=status)
    assert conv.last_api_compaction["milestone_handoff"] == 1
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["change"]
    context = "\n".join(m.get("content") or "" for m in messages)
    assert "preserve both measurements" in context and "preserve exact output" in context
    assert status in context and '"failure_phase": "prepare"' in context
    assert "irrelevant" not in context
    # Once the handoff exchange itself ages out, the decision survives and
    # the original tool response remains inspectable via its stable index.
    for i in range(14):
        call = ToolCall(str(i), "read_file", {"path": str(i)})
        conv.add_assistant(tool_calls=[call])
        conv.add_tool_result(call.id, call.name, "source " * 1000)
    later = conv.to_api_messages(focused_branch=True, focused_limit=90_000)
    assert finding in "\n".join(m.get("content") or "" for m in later)
    assert "change" not in [m.get("tool_call_id") for m in later]
    assert json.loads(conv.recall_tool_result(query="measure phase B"))["matches"]


def test_new_turns_reuse_compacted_provider_prefix() -> None:
    source = [{"role": "system", "content": "contract"}]
    for index in range(20):
        source.append({"role": "assistant", "content": f"{index}: " + "x" * 470})
    previous, stats = bound_api_messages(source, max_chars=10_000)
    assert stats["dropped_groups"] > 0
    for _ in range(2):
        source.append({"role": "user", "content": "new observation " * 35})
        current, stats = bound_api_messages(source, max_chars=10_000)
        assert current == [*previous, source[-1]]
        assert stats["final_chars"] <= 10_000
        previous = current


def test_large_history_keeps_recent_complete_tool_groups_without_fake_calls() -> None:
    source: list[dict] = [
        {"role": "system", "content": "typed permanent contract"},
        {"role": "user", "content": "current branch task"},
    ]
    for index in range(350):
        call_id = f"call-{index}"
        source.extend([
            {
                "role": "assistant",
                "content": f"investigation-{index}",
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "edit_file" if index % 3 == 0 else "read_file",
                        "arguments": (
                            '{"path":"source.cpp","search":"' + "s" * 900
                            + '","replace":"' + "r" * 900 + '"}'
                        ),
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": "tool-result",
                "content": f"evidence-{index}-head\n" + "x" * 1_500
                + f"\nevidence-{index}-tail",
            },
        ])

    bounded, stats = bound_api_messages(source)

    import json

    rendered = json.dumps(bounded, ensure_ascii=False, separators=(",", ":"))
    assert len(rendered) <= _MAX_API_CONTEXT_CHARS
    assert stats["final_chars"] == len(rendered)
    assert stats["dropped_groups"] > 0
    assert "typed permanent contract" in rendered
    assert "current branch task" in rendered
    assert "evidence-349-tail" in rendered
    assert "_compacted_history" not in rendered

    pending: set[str] = set()
    for message in bounded:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            assert not pending
            pending = {call["id"] for call in message["tool_calls"]}
        elif message.get("role") == "tool":
            assert message["tool_call_id"] in pending
            pending.remove(message["tool_call_id"])
        else:
            assert not pending
    assert not pending


def test_branch_handoff_does_not_wipe_history_on_read_only_turns() -> None:
    conv = Conversation()
    conv.add_system("preserve exact output")
    conv.add_user("inspect and optimize")
    first = ToolCall("read-1", "read_file", {"path": "hot.cpp"})
    conv.add_assistant("inspect hot file", [first])
    conv.add_tool_result(first.id, first.name, "important_hot_loop_body")
    second = ToolCall("read-2", "read_file", {"path": "other.cpp"})
    conv.add_assistant("Finding: hot loop found.\nNext check: read other.cpp.", [second])
    conv.add_tool_result(second.id, second.name, "other_file_body")

    messages = conv.to_api_messages(focused_branch=True)
    assert conv.last_api_compaction.get("milestone_handoff", 0) == 0
    assert "important_hot_loop_body" in str(messages)
    assert "other_file_body" in str(messages)


def test_branch_status_change_preserves_compacted_prompt_cache_prefix() -> None:
    conv = Conversation()
    conv.add_system("preserve exact output", cache=True)
    conv.add_user("optimize target")
    read = ToolCall("read-1", "read_file", {"path": "hot.cpp"})
    conv.add_assistant("inspect hot.cpp", [read])
    conv.add_tool_result(read.id, read.name, "hot loop source")
    edit = ToolCall("edit-1", "edit_file", {"path": "hot.cpp", "search": "a", "replace": "b"})
    conv.add_assistant("Finding: hot loop found.\nNext check: edit hot.cpp.", [edit])
    conv.add_tool_result(edit.id, edit.name, "OK")
    first = conv.to_api_messages(focused_branch=True, branch_status="Current source generation 1. Current run_target verification: unverified.")
    second = conv.to_api_messages(focused_branch=True, branch_status="Current source generation 2. Current run_target verification: passed.")
    assert first[:-1] == second[:-1]
    assert "generation 2" in second[-1]["content"]


def test_trailing_status_appended_without_breaking_prompt_cache_prefix() -> None:
    conv = Conversation()
    conv.add_system("preserve exact output", cache=True)
    conv.add_user("optimize target")
    # Uncompacted path: trailing status appears at the tail and never mutates Conversation.
    uncompacted_a = conv.to_api_messages(trailing_status="Ledger A: v0 50.0s")
    uncompacted_b = conv.to_api_messages(trailing_status="Ledger B: v1 40.0s")
    assert uncompacted_a[:-1] == uncompacted_b[:-1] == conv.as_list()
    assert uncompacted_a[-1]["content"] == "Ledger A: v0 50.0s"
    assert uncompacted_b[-1]["content"] == "Ledger B: v1 40.0s"

    # Compacted path (ultra-long history): prefix stays identical while trailing status updates.
    source = [{"role": "system", "content": "contract"}, {"role": "user", "content": "kickoff"}]
    for index in range(30):
        source.append({"role": "assistant", "content": f"turn {index}: " + "x" * 450})
    first, stats1 = bound_api_messages(source, max_chars=10_000, trailing_status="Ledger 1: v1")
    second, stats2 = bound_api_messages(source, max_chars=10_000, trailing_status="Ledger 2: v2")
    assert stats1["dropped_groups"] > 0 and stats2["dropped_groups"] == stats1["dropped_groups"]
    assert stats1["final_chars"] <= 10_000 and stats2["final_chars"] <= 10_000
    assert first[:-1] == second[:-1]
    assert first[-1]["content"] == "Ledger 1: v1"
    assert second[-1]["content"] == "Ledger 2: v2"
