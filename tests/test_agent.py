import pytest

from agent import JavaAgent
from memory import MAX_SESSIONS, ProjectMemory
from tools import NEEDS_APPROVAL, TOOL_REGISTRY, ToolExecutor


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

    def chat_json(self, messages):
        return self.replies.pop(0) if self.replies else {"facts": ["Order lives in com.shop.order"]}


def test_agent_reads_a_file_then_answers(project):
    agent = JavaAgent(project)
    assert "spring-kafka" in agent.messages[0]["content"]
    agent.llm = ScriptedLLM([
        {"thought": "look", "action": "read_file", "args": {"path": "src/main/java/com/shop/order/Order.java"}},
        {"thought": "done", "action": "final_answer", "args": {"answer": "Order is empty."}},
    ])
    assert agent.run("What is Order?") == "Order is empty."
    assert any("class Order {}" in m["content"] for m in agent.messages)
    assert "Order lives in com.shop.order" in agent.memory.load()


def test_agent_survives_malformed_args(project):
    agent = JavaAgent(project)
    agent.llm = ScriptedLLM([
        {"thought": "x", "action": "read_file", "args": None},
        {"thought": "ok", "action": "final_answer", "args": "oops"},
    ])
    assert agent.run("hi") == "ok"
