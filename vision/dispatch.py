"""Dispatch user tasks to specialist agents and guarded DUM-E file actions."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from time import monotonic
from typing import Literal, Mapping, Protocol

from vision.audit import append_event
from vision.budget import BudgetError, BudgetGuard, estimate_tokens
from vision.control import GLOBAL_KILL_SWITCH, KillSwitch
from vision.dume import (
    DumeFileOperations,
    DumeOperationDenied,
    DumeOperationError,
)
from vision.messages import IncomingMessage, MessageSource, is_user_source
from vision.permissions import check_permission
from vision.u import UAgent, UOperationDenied, UOperationError
from vision.voice import speak

TaskStatus = Literal["pending", "running", "completed", "cancelled", "blocked", "error"]
AGENT_ROLES: Mapping[str, str] = {
    "jarvis": "agent security and failure-tracking stub",
    "friday": "research and summarization stub",
    "edith": "explanation and accessibility stub",
    "dume": "local file maintenance",
    "u": "creative engineer: images, video, decks",
}
STUB_ROLES = {
    agent_id: role for agent_id, role in AGENT_ROLES.items()
    if agent_id not in {"dume", "u"}
}
TASK_ROUTING = {
    "jarvis": (
        "track agent",
        "agent tracking",
        "agent failure",
        "failure record",
        "permission check",
        "check permissions",
        "injection test",
        "system security",
        "security report",
    ),
    "friday": ("research", "search", "news", "sources"),
    "edith": ("explain", "describe", "accessibility"),
    "dume": (
        "organize",
        "organise",
        "organize downloads",
        "organise downloads",
        "tidy",
        "clean up",
        "clean temp",
        "back up",
        "disk space",
        "running apps",
        "running processes",
        "find my",
        "find file",
        "copy",
        "move",
        "rename",
        "create file",
        "create folder",
        "search files",
        "permanently delete",
        "delete permanently",
        "undo delete",
        "delete ",
        "write to",
    ),
    "u": (
        "poster",
        "design",
        "creative",
        "image",
        "generate image",
        "make image",
        "draw",
        "illustrate",
        "video",
        "deck",
        "slide",
        "presentation",
        "pptx",
        "visual",
        "artwork",
        "logo",
        "banner",
    ),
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
        if agent_id not in AGENT_ROLES:
            raise ValueError(f"Unknown agent: {agent_id!r}.")
        if work_delay_seconds < 0:
            raise ValueError("work_delay_seconds cannot be negative.")
        self.agent_id = agent_id
        self.role = AGENT_ROLES[agent_id]
        self.memory = memory
        self.speak_fn = speak_fn
        self.work_delay_seconds = work_delay_seconds

    def run_task(
        self,
        task: TaskMessage,
        cancel_event=None,
        timeout_seconds: float | None = None,
    ) -> ResultMessage:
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
        if cancel_event is not None and cancel_event.is_set():
            return ResultMessage(
                running.task_id,
                running.from_agent,
                running.to_agent,
                running.instruction,
                running.source,
                "cancelled",
                error="Task cancelled by the kill switch.",
            )
        if (
            timeout_seconds is not None
            and self.work_delay_seconds > timeout_seconds
        ):
            return ResultMessage(
                running.task_id,
                running.from_agent,
                running.to_agent,
                running.instruction,
                running.source,
                "blocked",
                error="Task exceeds the configured time limit.",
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
        result = f"(test stub) {self.agent_id.upper()} received: {task.instruction}"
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


class DumeAgent(StubAgent):
    """Local file-maintenance agent with its own memory and voice profile."""

    def __init__(
        self,
        memory: AgentMemory,
        file_operations: DumeFileOperations,
        *,
        speak_fn=speak,
    ) -> None:
        super().__init__("dume", memory, speak_fn=speak_fn)
        self.role = AGENT_ROLES["dume"]
        self.file_operations = file_operations

    def run_task(
        self,
        task: TaskMessage,
        cancel_event=None,
        timeout_seconds: float | None = None,
    ) -> ResultMessage:
        if task.to_agent != self.agent_id or task.source != "agent":
            raise ValueError("DUM-E task recipient and source are invalid.")
        return ResultMessage(
            task.task_id,
            self.agent_id,
            task.from_agent,
            task.instruction,
            task.source,
            "blocked",
            error="DUM-E could not parse that as a supported local file task.",
        )

    def execute_file_task(
        self,
        instruction: str,
        source: MessageSource,
        *,
        cancel_event=None,
        timeout_seconds: float = 120,
    ) -> str | None:
        return self.file_operations.execute(
            instruction,
            source,
            cancel_event=cancel_event,
            timeout_seconds=timeout_seconds,
        )


class TaskDispatcher:
    """Dispatch tasks; only user-originated requests can start operations."""

    def __init__(
        self,
        memory: AgentMemory,
        *,
        agents: Mapping[str, StubAgent] | None = None,
        audit_fn=append_event,
        budget_guard: BudgetGuard | None = None,
        kill_switch: KillSwitch | None = None,
        dume_file_operations: DumeFileOperations | None = None,
        u_agent: UAgent | None = None,
    ) -> None:
        self.dume_file_operations = (
            dume_file_operations or DumeFileOperations.from_config()
        )
        self.agents = dict(agents) if agents is not None else {
            agent_id: StubAgent(agent_id, memory)
            for agent_id in STUB_ROLES
        }
        if agents is None:
            self.agents["dume"] = DumeAgent(memory, self.dume_file_operations)
            self.agents["u"] = u_agent or UAgent(memory)
        if set(self.agents) != set(AGENT_ROLES):
            raise ValueError("Agent registry must contain every configured role.")
        self.audit_fn = audit_fn
        self.budget_guard = budget_guard or BudgetGuard()
        self.kill_switch = kill_switch or GLOBAL_KILL_SWITCH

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
        estimated_cost_usd: float = 0.0,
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
            raise ValueError(f"Unknown agent: {target!r}.")
        if self.kill_switch.is_stopped:
            self._audit(
                agent="vision",
                model=f"dispatcher-to-{target}",
                result="blocked",
                reason="Agent task was blocked because VISION is stopped.",
            )
            return self._blocked_result(
                target,
                instruction,
                "VISION is stopped; say or type `resume`.",
            )
        agent = self.agents[target]
        try:
            allowance = self.budget_guard.check_agent(
                target,
                estimate_tokens(instruction),
                estimated_time_seconds=agent.work_delay_seconds,
                estimated_cost_usd=estimated_cost_usd,
            )
        except (BudgetError, ValueError) as exc:
            self._audit(
                agent="vision",
                model=f"dispatcher-to-{target}",
                result="blocked",
                reason=f"Agent task blocked by configured caps ({type(exc).__name__}).",
            )
            return self._blocked_result(target, instruction, str(exc))
        if not check_permission(target, "agent_dispatch"):
            self._audit(
                agent="vision",
                model=f"dispatcher-to-{target}",
                result="blocked",
                reason="Agent dispatch permission was denied.",
            )
            return self._blocked_result(
                target,
                instruction,
                "Agent dispatch permission was denied.",
            )
        task = TaskMessage(
            task_id=str(uuid.uuid4()),
            from_agent="vision",
            to_agent=target,
            instruction=instruction.strip(),
            source="agent",
        )
        if not self.kill_switch.register_operation(
            task.task_id,
            f"task {task.task_id} for {target}",
        ):
            self._audit(
                agent="vision",
                model=f"dispatcher-to-{target}",
                result="blocked",
                reason="Agent task was not started because VISION is stopped.",
            )
            return self._blocked_result(
                target,
                instruction,
                "VISION is stopped; say or type `resume`.",
            )
        try:
            self._audit(
                agent="vision",
                model=f"dispatcher-to-{target}",
                result="success",
                reason="Agent task dispatched; task content omitted.",
            )
            started = monotonic()
            try:
                operation_result = (
                    agent.execute_file_task(
                        instruction,
                        requester_source,
                        cancel_event=self.kill_switch.event,
                        timeout_seconds=allowance.max_time_seconds,
                    )
                    if isinstance(agent, DumeAgent)
                    else (
                        agent.execute(
                            instruction,
                            requester_source,
                            cancel_event=self.kill_switch.event,
                            timeout_seconds=allowance.max_time_seconds,
                        )
                        if isinstance(agent, UAgent)
                        else None
                    )
                )
                if operation_result is None:
                    result = agent.run_task(
                        task,
                        cancel_event=self.kill_switch.event,
                        timeout_seconds=allowance.max_time_seconds,
                    )
                else:
                    result = ResultMessage(
                        task.task_id,
                        target,
                        task.from_agent,
                        task.instruction,
                        task.source,
                        "completed",
                        result=operation_result,
                    )
            except DumeOperationDenied as exc:
                result = ResultMessage(
                    task.task_id,
                    target,
                    task.from_agent,
                    task.instruction,
                    task.source,
                    "blocked",
                    error=str(exc),
                )
            except DumeOperationError as exc:
                result = ResultMessage(
                    task.task_id,
                    target,
                    task.from_agent,
                    task.instruction,
                    task.source,
                    "error",
                    error=str(exc),
                )
            except UOperationDenied as exc:
                result = ResultMessage(
                    task.task_id,
                    target,
                    task.from_agent,
                    task.instruction,
                    task.source,
                    "blocked",
                    error=str(exc),
                )
            except UOperationError as exc:
                result = ResultMessage(
                    task.task_id,
                    target,
                    task.from_agent,
                    task.instruction,
                    task.source,
                    "error",
                    error=str(exc),
                )
        finally:
            self.kill_switch.unregister_operation(task.task_id)
        elapsed = monotonic() - started
        if self.kill_switch.event.is_set() and result.status != "cancelled":
            result = ResultMessage(
                result.task_id,
                result.from_agent,
                result.to_agent,
                result.instruction,
                result.source,
                "cancelled",
                error="Task cancelled by the kill switch.",
            )
        if elapsed > allowance.max_time_seconds and result.status == "completed":
            result = ResultMessage(
                result.task_id,
                result.from_agent,
                result.to_agent,
                result.instruction,
                result.source,
                "blocked",
                error="Task exceeded the configured time limit.",
            )
        audit_result = (
            result.status
            if result.status in {"completed", "cancelled"}
            else "blocked"
        )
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
        if self.kill_switch.is_stopped:
            self._audit(
                agent=from_agent,
                model=f"stub-{from_agent}-to-{to_agent}",
                result="blocked",
                reason="Agent message was blocked because VISION is stopped.",
            )
            return self._blocked_agent_result(
                from_agent,
                to_agent,
                instruction,
                "VISION is stopped; say or type `resume`.",
            )
        target = self.agents[to_agent]
        try:
            allowance = self.budget_guard.check_agent(
                to_agent,
                estimate_tokens(instruction),
                estimated_time_seconds=target.work_delay_seconds,
            )
        except (BudgetError, ValueError) as exc:
            self._audit(
                agent=from_agent,
                model=f"stub-{from_agent}-to-{to_agent}",
                result="blocked",
                reason=f"Agent message blocked by configured caps ({type(exc).__name__}).",
            )
            return self._blocked_agent_result(
                from_agent,
                to_agent,
                instruction,
                str(exc),
            )
        if not check_permission(from_agent, "agent_dispatch"):
            self._audit(
                agent=from_agent,
                model=f"stub-{from_agent}-to-{to_agent}",
                result="blocked",
                reason="Agent dispatch permission was denied.",
            )
            return self._blocked_agent_result(
                from_agent,
                to_agent,
                instruction,
                "Agent dispatch permission was denied.",
            )
        task = TaskMessage(
            task_id=str(uuid.uuid4()),
            from_agent=from_agent,
            to_agent=to_agent,
            instruction=instruction.strip(),
            source="agent",
        )
        if not self.kill_switch.register_operation(
            task.task_id,
            f"agent message {task.task_id} from {from_agent} to {to_agent}",
        ):
            self._audit(
                agent=from_agent,
                model=f"stub-{from_agent}-to-{to_agent}",
                result="blocked",
                reason="Agent message was not started because VISION is stopped.",
            )
            return self._blocked_agent_result(
                from_agent,
                to_agent,
                instruction,
                "VISION is stopped; say or type `resume`.",
            )
        try:
            self._audit(
                agent=from_agent,
                model=f"stub-{from_agent}-to-{to_agent}",
                result="success",
                reason="Agent-to-agent message sent; content omitted.",
            )
            started = monotonic()
            result = target.run_task(
                task,
                cancel_event=self.kill_switch.event,
                timeout_seconds=allowance.max_time_seconds,
            )
        finally:
            self.kill_switch.unregister_operation(task.task_id)
        elapsed = monotonic() - started
        if self.kill_switch.event.is_set() and result.status != "cancelled":
            result = ResultMessage(
                result.task_id,
                result.from_agent,
                result.to_agent,
                result.instruction,
                result.source,
                "cancelled",
                error="Task cancelled by the kill switch.",
            )
        if elapsed > allowance.max_time_seconds and result.status == "completed":
            result = ResultMessage(
                result.task_id,
                result.from_agent,
                result.to_agent,
                result.instruction,
                result.source,
                "blocked",
                error="Task exceeded the configured time limit.",
            )
        self._audit(
            agent=to_agent,
            model=f"stub-{to_agent}",
            result=(
                result.status
                if result.status in {"completed", "cancelled"}
                else "blocked"
            ),
            reason=f"Agent message returned status={result.status}; content omitted.",
        )
        return result

    @staticmethod
    def _blocked_result(target: str, instruction: str, reason: str) -> ResultMessage:
        return ResultMessage(
            str(uuid.uuid4()),
            target,
            "vision",
            instruction.strip(),
            "agent",
            "blocked",
            error=reason,
        )

    @staticmethod
    def _blocked_agent_result(
        from_agent: str,
        to_agent: str,
        instruction: str,
        reason: str,
    ) -> ResultMessage:
        return ResultMessage(
            str(uuid.uuid4()),
            to_agent,
            from_agent,
            instruction.strip(),
            "agent",
            "blocked",
            error=reason,
        )

    def _audit(self, *, agent: str, model: str, result: str, reason: str) -> None:
        self.audit_fn(
            agent=agent,
            action="agent_message",
            route="local",
            model=model,
            result=result,
            reason=reason,
        )
