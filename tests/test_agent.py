import pytest

from agent import JavaAgent, fit_history
from memory import MAX_SESSIONS, ProjectMemory
from tools import MAX_RESULT_CHARS, NEEDS_APPROVAL, TOOL_REGISTRY, ToolExecutor


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "app"
    (root / "src/main/java/com/shop/order").mkdir(parents=True)
    (root / "src/main/java/com/shop/order/Order.java").write_text("package com.shop.order;\nclass Order {}")
    (root / "pom.xml").write_text(
        "<project><groupId>com.shop</groupId><artifactId>shop</artifactId>"
        "<dependencies><dependency><artifactId>spring-kafka</artifactId></dependency></dependencies></project>"
    )
    secret = tmp_path / "app-secret"
    secret.mkdir()
    (secret / "f.txt").write_text("outside")
    return root


@pytest.mark.parametrize("path", ["../app-secret/f.txt", "../../etc/passwd", "/etc/passwd"])
def test_files_outside_project_are_refused(project, path):
    tools = ToolExecutor(project, approve=lambda tool, args: True)
    assert "escapes project root" in tools.execute("read_file", {"path": path})
    assert "escapes project root" in tools.execute("write_file", {"path": path, "content": "x"})


def test_symlink_out_of_project_is_refused(project):
    (project / "link").symlink_to(project.parent / "app-secret")
    assert "escapes project root" in ToolExecutor(project).read_file("link/f.txt")


@pytest.mark.parametrize("tool,args", [
    ("run_shell", {"command": "touch ran"}),
    ("run_build", {"args": "; touch ran"}),
    ("write_file", {"path": "ran", "content": "x"}),
    ("edit_file", {"path": "pom.xml", "old_text": "shop", "new_text": "x"}),
    ("call_api", {"url": "http://127.0.0.1:1/"}),
])
def test_risky_tools_do_nothing_without_approval(project, tool, args):
    assert tool in NEEDS_APPROVAL
    assert ToolExecutor(project).execute(tool, args).startswith("DENIED")
    assert not (project / "ran").exists()


def test_approved_command_runs_and_user_sees_exact_args(project):
    seen = []
    tools = ToolExecutor(project, approve=lambda tool, args: seen.append((tool, args)) or True)
    assert tools.execute("run_shell", {"command": "echo hello"}) == "hello"
    assert seen == [("run_shell", {"command": "echo hello"})]


def test_every_advertised_tool_exists(project):
    tools = ToolExecutor(project)
    for name in TOOL_REGISTRY:
        assert hasattr(tools, name)


def test_memory_keeps_only_recent_sessions_and_notes(tmp_path):
    memory = ProjectMemory(tmp_path)
    memory.bootstrap("Build tool: maven")
    for i in range(MAX_SESSIONS + 10):
        memory.update(f"question-{i}.", "answer", 1)
    text = memory.path.read_text()
    assert text.count("**Q:**") == MAX_SESSIONS
    assert "question-9." not in text and "question-10." in text
    assert "Permanent Notes" in text


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def chat_json(self, messages, schema):
        return self.replies.pop(0)


def test_agent_reads_a_file_then_answers(project):
    agent = JavaAgent(project)
    assert "spring-kafka" in agent.messages[0]["content"]
    agent.llm = ScriptedLLM([
        {"thought": "look", "action": "read_file", "args": {"path": "src/main/java/com/shop/order/Order.java"}},
        {"thought": "done", "action": "final_answer", "args": {"answer": "Order is empty."}},
    ])
    assert agent.run("What is Order?") == "Order is empty."
    assert any("class Order {}" in m["content"] for m in agent.messages)
    assert "Order is empty." in agent.memory.load()


def test_agent_survives_malformed_args(project):
    agent = JavaAgent(project)
    agent.llm = ScriptedLLM([
        {"thought": "x", "action": "read_file", "args": None},
        {"thought": "ok", "action": "final_answer", "args": "oops"},
    ])
    assert agent.run("hi") == "ok"


def test_edit_changes_only_the_matching_text(project):
    target = project / "Windows.java"
    target.write_bytes(b"class A {\r\n  int x = 1;\r\n  int y = 1;\r\n}\r\n")
    tools = ToolExecutor(project, approve=lambda tool, args: True)
    edit = lambda old, new: tools.execute("edit_file", {"path": "Windows.java", "old_text": old, "new_text": new})
    assert "appears 2 times" in edit("= 1", "= 2")
    assert "appears 0 times" in edit("missing", "x")
    assert "appears 0 times" in edit("", "x")
    assert edit("x = 1", "x = 5").startswith("OK")
    assert target.read_bytes() == b"class A {\r\n  int x = 5;\r\n  int y = 1;\r\n}\r\n"
    outside = {"path": "../app-secret/f.txt", "old_text": "outside", "new_text": "x"}
    assert "escapes project root" in tools.execute("edit_file", outside)


def test_long_files_can_be_read_in_parts(project):
    (project / "Long.java").write_text("\n".join(f"line {i} {'x' * 40}" for i in range(1, 501)))
    tools = ToolExecutor(project)
    seen, start = [], 1
    while start:
        part = tools.execute("read_file", {"path": "Long.java", "start_line": start})
        assert len(part) <= MAX_RESULT_CHARS
        seen += [int(l.split()[1]) for l in part.splitlines() if l.startswith("line ")]
        start = int(part.rsplit("start_line=", 1)[1].split()[0]) if "start_line=" in part else 0
    assert seen == list(range(1, 501))


def test_long_command_output_keeps_the_end(project):
    tools = ToolExecutor(project, approve=lambda tool, args: True)
    out = tools.execute("run_shell", {"command": "seq 1 5000; echo BUILD FAILURE"})
    assert out.endswith("BUILD FAILURE") and len(out) < MAX_RESULT_CHARS + 100


def test_history_fits_but_keeps_the_question_and_latest_result():
    messages = [{"role": "system", "content": "rules"}]
    for i in range(20):
        messages += [{"role": "assistant", "content": f"old answer {i} " + "a" * 200}]
    messages += [{"role": "user", "content": "THE QUESTION"}]
    for i in range(10):
        messages += [{"role": "assistant", "content": f"step {i}"},
                     {"role": "user", "content": f"Observation from read_file:\nresult {i} " + "b" * 900}]
    fitted = fit_history(messages, limit=3000)
    text = [m["content"] for m in fitted]
    assert sum(map(len, text)) <= 3000
    assert text[0] == "rules" and "THE QUESTION" in text
    assert text[-1] == messages[-1]["content"]
    assert len(messages[-3]["content"]) > 900  # the caller's list is not changed


def test_one_refusal_blocks_other_ways_to_make_the_change(project):
    asked = []

    def approve(tool, args):
        asked.append(tool)
        return tool != "edit_file"

    tools = ToolExecutor(project, approve=approve)
    before = (project / "pom.xml").read_text()
    assert tools.execute("edit_file", {"path": "pom.xml", "old_text": "shop", "new_text": "x"}).startswith("DENIED")
    assert tools.execute("write_file", {"path": "pom.xml", "content": "x"}).startswith("DENIED")
    assert asked == ["edit_file"]
    assert (project / "pom.xml").read_text() == before
    assert not tools.execute("read_file", {"path": "pom.xml"}).startswith("DENIED")


def test_a_refusal_ends_with_the_question(project):
    agent = JavaAgent(project, approve=lambda tool, args: True)
    agent.executor.denied = True
    agent.llm = type("Scripted", (), {"chat_json": lambda self, messages, schema: {
        "thought": "", "action": "final_answer", "args": {"answer": "ok"}}})()
    agent.run("Next question")
    assert agent.executor.denied is False
