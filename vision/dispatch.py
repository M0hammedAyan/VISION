"""Deterministic task dispatch to isolated stub agents."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Literal, Mapping, Protocol

from vision.audit import append_event
from vision.messages import IncomingMessage, MessageSource, is_user_source
from vision.voice import speak

TaskStatus = Literal["pending", "running", "completed", "cancelled", "blocked", "error"]
STUB_ROLES: Mapping[str, str] = {
    "jarvis": "planning and coordination stub",
    "friday": "research and summarization stub",
    "edith": "explanation and accessibility stub",
    "dume": "organization and routine-task stub",
    "u": "creative and general-task stub",
    "ultron": "coding and testing stub",
}
TASK_ROUTING = {
    "jarvis": ("plan", "schedule", "calendar", "coordinate"),
    "friday": ("research", "search", "news", "sources"),
    "edith": ("explain", "describe", "accessibility"),
    "dume": ("organize", "tidy", "clean up"),
    "ultron": ("code", "build", "test", "debug"),
    "u": ("poster", "design", "creative", "image"),
}


class DispatchDenied(PermissionError):
    """Raised when a non-user source tries to initiate agent work."""


class AgentMemory(Protocol):
    def remember(
        self,
        agent_id: str,
        text: str,
        namespace: str | None = None,
    ) -> str: ...

    def recall(self, agent_id: str, memory_id: str): ...

    def search_memory(self, agent_id: str, query: str, limit: int = 5) -> list: ...


@dataclass(frozen=True)
class TaskMessage:
    task_id: str
    from_agent: str
    to_agent: str
    instruction: str
    source: MessageSource
    status: TaskStatus = "pending"
    result: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "task_id": self.task_id,
            "from": self.from_agent,
            "to": self.to_agent,
            "instruction": self.instruction,
            "source": self.source,
            "status": self.status,
            "result": self.result,
            "error": self.error,
        }


@dataclass(frozen=True)
class ResultMessage:
    task_id: str
    from_agent: str
    to_agent: str
    instruction: str
    source: MessageSource
    status: TaskStatus
    result: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "task_id": self.task_id,
            "from": self.from_agent,
            "to": self.to_agent,
            "instruction": self.instruction,
            "source": self.source,
            "status": self.status,
            "result": self.result,
            "error": self.error,
        }


class StubAgent:
    """A fake agent that uses the shared per-agent voice and memory helpers."""

    def __init__(
        self,
        agent_id: str,
        memory: AgentMemory,
        *,
        speak_fn=speak,
        work_delay_seconds: float = 0,
    ) -> None:
        if agent_id not in STUB_ROLES:
            raise ValueError(f"Unknown stub agent: {agent_id!r}.")
        if work_delay_seconds < 0:
            raise ValueError("work_delay_seconds cannot be negative.")
        self.agent_id = agent_id
        self.role = STUB_ROLES[agent_id]
        self.memory = memory
        self.speak_fn = speak_fn
        self.work_delay_seconds = work_delay_seconds

    def run_task(self, task: TaskMessage, cancel_event=None) -> ResultMessage:
        if task.to_agent != self.agent_id:
            raise ValueError("Task recipient does not match this stub agent.")
        if task.source != "agent":
            raise ValueError("Stub tasks must be sent from an agent source.")
        running = ResultMessage(
            task.task_id,
            self.agent_id,
            task.from_agent,
            task.instruction,
            "agent",
            "running",
        )
        if cancel_event is not None and cancel_event.wait(self.work_delay_seconds):
            return ResultMessage(
                running.task_id,
                running.from_agent,
                running.to_agent,
                running.instruction,
                running.source,
                "cancelled",
                error="Task cancelled.",
            )
        result = f"{self.agent_id} stub received: {task.instruction}"
        return ResultMessage(
            running.task_id,
            running.from_agent,
            running.to_agent,
            running.instruction,
            running.source,
            "completed",
            result=result,
        )

    def remember(self, category: str, text: str, source: MessageSource) -> str:
        if not is_user_source(source):
            raise PermissionError("Only user messages can create stub-agent memories.")
        if category not in {"goal", "project", "preference"}:
            raise ValueError("Stub memory category must be goal, project, or preference.")
        if not text.strip():
            raise ValueError("Memory text cannot be empty.")
        return self.memory.remember(
            self.agent_id,
            f"{category.title()}: {text.strip()}",
            namespace=self.agent_id,
        )

    def recall(self, memory_id: str):
        return self.memory.recall(self.agent_id, memory_id)

    def search_memory(self, query: str) -> list:
        return self.memory.search_memory(self.agent_id, query)

    def speak(self, text: str) -> None:
        self.speak_fn(self.agent_id, text)


class TaskDispatcher:
    """Select and run stub agents; only user-originated requests dispatch."""

    def __init__(
        self,
        memory: AgentMemory,
        *,
        agents: Mapping[str, StubAgent] | None = None,
        audit_fn=append_event,
    ) -> None:
        self.agents = dict(agents) if agents is not None else {
            agent_id: StubAgent(agent_id, memory)
            for agent_id in STUB_ROLES
        }
        if set(self.agents) != set(STUB_ROLES):
            raise ValueError("Stub registry must contain every configured stub agent.")
        self.audit_fn = audit_fn

    @staticmethod
    def choose_agent(instruction: str) -> str:
        normalized = instruction.casefold()
        for agent_id, keywords in TASK_ROUTING.items():
            if any(keyword in normalized for keyword in keywords):
                return agent_id
        return "u"

    def dispatch(
        self,
        instruction: str,
        requester_source: MessageSource,
    ) -> ResultMessage:
        target = self.choose_agent(instruction)
        return self.dispatch_to(target, instruction, requester_source)

    def dispatch_to(
        self,
        target: str,
        instruction: str,
        requester_source: MessageSource,
    ) -> ResultMessage:
        if not is_user_source(requester_source):
            self._audit(
                agent="vision",
                model="dispatcher",
                result="blocked",
                reason=f"Blocked task request from source={requester_source}.",
            )
            raise DispatchDenied("Only user voice or text can initiate an agent task.")
        if not instruction.strip():
            raise ValueError("Task instruction cannot be empty.")
        if target not in self.agents:
            raise ValueError(f"Unknown stub agent: {target!r}.")
        task = TaskMessage(
            task_id=str(uuid.uuid4()),
            from_agent="vision",
            to_agent=target,
            instruction=instruction.strip(),
            source="agent",
        )
        self._audit(
            agent="vision",
            model=f"dispatcher-to-{target}",
            result="success",
            reason="Agent task dispatched; task content omitted.",
        )
        result = self.agents[target].run_task(task)
        audit_result = "success" if result.status == "completed" else "blocked"
        self._audit(
            agent=target,
            model=f"stub-{target}",
            result=audit_result,
            reason=f"Agent task returned status={result.status}; content omitted.",
        )
        return result

    def message_between_agents(
        self,
        from_agent: str,
        to_agent: str,
        instruction: str,
    ) -> ResultMessage:
        if from_agent not in self.agents or to_agent not in self.agents:
            raise ValueError("Agent-to-agent messages must use configured stub agents.")
        if not instruction.strip():
            raise ValueError("Agent message cannot be empty.")
        task = TaskMessage(
            task_id=str(uuid.uuid4()),
            from_agent=from_agent,
            to_agent=to_agent,
            instruction=instruction.strip(),
            source="agent",
        )
        self._audit(
            agent=from_agent,
            model=f"stub-{from_agent}-to-{to_agent}",
            result="success",
            reason="Agent-to-agent message sent; content omitted.",
        )
        result = self.agents[to_agent].run_task(task)
        self._audit(
            agent=to_agent,
            model=f"stub-{to_agent}",
            result="success" if result.status == "completed" else "blocked",
            reason=f"Agent message returned status={result.status}; content omitted.",
        )
        return result

    def _audit(self, *, agent: str, model: str, result: str, reason: str) -> None:
        self.audit_fn(
            agent=agent,
            action="agent_message",
            route="local",
            model=model,
            result=result,
            reason=reason,
        )
