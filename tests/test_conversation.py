from eleos.core.conversation import Conversation, ToolCall, bound_api_messages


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

    assert len(bounded) == 8_000
    assert "result head" in bounded
    assert "failure tail" in bounded
    assert "rerun a narrower search/read" in bounded
    assert len(messages[0]["content"]) == 8_000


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
    for index in range(30):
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
    assert len(rendered) <= 200_000
    assert conversation.last_api_compaction["dropped_groups"] > 0
    assert "permanent contract" in rendered
    assert "current branch task" in rendered
    assert "result-29-tail" in rendered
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
    assert len(rendered) <= 200_000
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
