"""Voice-teachable self-learning command plugins (learn, list, forget)."""

from __future__ import annotations

import logging
import re
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.memory.demo_recorder import DemoRecorder, format_steps_as_instruction
from jarvis.memory.learner import LearningStore

logger = logging.getLogger(__name__)

_LEARN_RE = re.compile(
    r"^(?:learn\s+that|always\s+remember(?:\s+to|\s+that)?|from\s+now\s+on|next\s+time\s+remember(?:\s+to|\s+that)?)\s+(.+)$"
)
_LIST_LEARNED_RE = re.compile(
    r"^(?:what\s+have\s+you\s+learned|list\s+(?:my\s+|your\s+)?learned\s+(?:rules|lessons|skills)|show\s+what\s+i\s+taught\s+you)$"
)
_LIST_ABOUT_RE = re.compile(r"^what\s+did\s+i\s+teach\s+you\s+about\s+(.+)$")
_FORGET_RE = re.compile(
    r"^(?:forget\s+(?:the\s+)?(?:lesson|rule|workflow)(?:\s+about)?|unlearn)\s+(.+)$"
)
_WATCH_START_RE = re.compile(
    r"^(?:watch\s+(?:me|how\s+i)\s+do\s+(?:this|it)|record\s+my\s+steps|start\s+watching\s+me)$"
)
_WATCH_STOP_RE = re.compile(
    r"^(?:stop\s+watching|done\s+showing\s+you|save\s+what\s+i\s+showed\s+you)$"
)


class LearnLessonPlugin(CommandPlugin):
    """Permanently saves a user-taught rule, correction, or workflow."""

    def __init__(self, store: LearningStore) -> None:
        self._store = store
        self._spec = CommandSpec(
            name="learn_lesson",
            description=(
                "Permanently learn and remember a user-taught rule, preference, mistake correction, "
                "or step-by-step app workflow. Call this immediately whenever the user teaches you "
                "how to do something or corrects a mistake."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "title": "Short clear name for the rule or workflow (e.g. 'Open WhatsApp group accurately').",
                "instruction": "Exact rule, preference, or step-by-step instructions to follow every time.",
                "category": "One of 'rule', 'workflow', or 'correction'.",
                "app": "Relevant app name in lowercase (e.g. 'whatsapp', 'brave') or 'general'.",
                "trigger": "Optional situation when this lesson applies.",
                "mistake": "Optional specific mistake to avoid repeating.",
            },
            examples=[
                "learn that my browser is Brave not Chrome",
                "always remember to not press enter when typing messages",
            ],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_LEARN_RE,
                extractor=lambda m: {"instruction": m.group(1).strip()},
            )
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        instruction = str(args.get("instruction") or "").strip()
        if not instruction:
            return CommandResult(
                success=False,
                spoken_response="What rule or workflow would you like me to learn, sir?",
            )
        title = str(args.get("title") or "").strip()
        category = str(args.get("category") or "rule").strip()
        app = str(args.get("app") or "general").strip()
        trigger = str(args.get("trigger") or "").strip()
        mistake = str(args.get("mistake") or "").strip()
        try:
            lesson, created = self._store.learn(
                title=title,
                instruction=instruction,
                category=category,
                app=app,
                trigger=trigger,
                mistake=mistake,
            )
        except Exception as exc:
            logger.warning("Failed to save learned lesson: %s", exc)
            return CommandResult(
                success=False,
                spoken_response="I wasn't able to save that lesson right now, sir.",
            )
        if created:
            spoken = f"Understood, sir. I've learned and saved '{lesson.title}'."
        else:
            spoken = f"Updated my learned rule for '{lesson.title}', sir."
        return CommandResult(
            success=True,
            spoken_response=spoken,
            data={
                "lesson_id": lesson.id,
                "created": created,
                "title": lesson.title,
                "category": lesson.category,
                "app": lesson.app,
            },
        )


class ListLearnedLessonsPlugin(CommandPlugin):
    """Lists or filters rules and workflows taught by the user."""

    def __init__(self, store: LearningStore) -> None:
        self._store = store
        self._spec = CommandSpec(
            name="list_learned_lessons",
            description="List rules, corrections, and workflows that the user has taught you.",
            risk=RiskLevel.SAFE,
            parameters={
                "app": "Optional app name filter (e.g. 'whatsapp', 'general').",
                "query": "Optional keyword filter.",
            },
            examples=["what have you learned", "what did i teach you about whatsapp"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(regex=_LIST_LEARNED_RE, extractor=lambda _m: {}),
            CommandPattern(
                regex=_LIST_ABOUT_RE,
                extractor=lambda m: {"query": m.group(1).strip()},
            ),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        app = str(args.get("app") or "").strip()
        query = str(args.get("query") or "").strip()
        lessons = self._store.list_lessons(app=app, query=query)
        if not lessons:
            if query or app:
                topic = query or app
                return CommandResult(
                    success=True,
                    spoken_response=f"I haven't been taught any rules about {topic} yet, sir.",
                    data={"lessons": [], "count": 0},
                )
            return CommandResult(
                success=True,
                spoken_response="I don't have any learned rules saved yet, sir.",
                data={"lessons": [], "count": 0},
            )
        titles = ", ".join(item.title for item in lessons[:5])
        return CommandResult(
            success=True,
            spoken_response=f"I remember {len(lessons)} learned rules, including {titles}, sir.",
            data={
                "count": len(lessons),
                "lessons": [item.to_dict() for item in lessons],
            },
        )


class ForgetLessonPlugin(CommandPlugin):
    """Deletes a previously taught rule or workflow by ID or keyword."""

    def __init__(self, store: LearningStore) -> None:
        self._store = store
        self._spec = CommandSpec(
            name="forget_lesson",
            description="Forget and delete a previously learned rule, correction, or workflow.",
            risk=RiskLevel.SAFE,
            parameters={
                "query": "Lesson ID (like L001) or keywords of the learned rule/workflow to forget."
            },
            examples=["forget lesson L001", "forget rule about Brave"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_FORGET_RE,
                extractor=lambda m: {"query": m.group(1).strip()},
            )
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        query = str(args.get("query") or "").strip()
        if not query:
            return CommandResult(
                success=False,
                spoken_response="Which learned rule should I forget, sir?",
            )
        removed = self._store.forget(query)
        if removed is None:
            return CommandResult(
                success=False,
                spoken_response=f"I couldn't find a learned rule matching {query}, sir.",
                data={"removed": None},
            )
        return CommandResult(
            success=True,
            spoken_response=f"Forgotten '{removed.title}', sir.",
            data={"removed": removed.to_dict()},
        )


class WatchDemoPlugin(CommandPlugin):
    """Records a live user demonstration ('watch me do this') and saves it as a learned workflow."""

    def __init__(self, recorder: DemoRecorder, store: LearningStore) -> None:
        self._recorder = recorder
        self._store = store
        self._spec = CommandSpec(
            name="watch_demo",
            description=(
                "Watch the user perform clicks and keyboard shortcuts on screen ('watch me do this'), "
                "then stop and automatically save the recorded workflow into learned rules."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'start', 'stop', or 'cancel'.",
                "title": "Optional workflow title (e.g. 'Delete WhatsApp message').",
                "app": "Optional app name (e.g. 'whatsapp', 'brave').",
            },
            examples=["watch how i do this", "stop watching"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(regex=_WATCH_START_RE, extractor=lambda _m: {"action": "start"}),
            CommandPattern(regex=_WATCH_STOP_RE, extractor=lambda _m: {"action": "stop"}),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "start").strip().lower()
        title = str(args.get("title") or "").strip()
        app = str(args.get("app") or "").strip().lower()

        if action == "start":
            ok = self._recorder.start(title=title, app=app)
            if not ok:
                return CommandResult(
                    success=False,
                    spoken_response="I'm already watching your steps, sir. Say 'stop watching' when done.",
                )
            return CommandResult(
                success=True,
                spoken_response="Watching now, sir. Go ahead and show me, then say 'stop watching'.",
                data={"recording": True},
            )

        if action == "cancel":
            self._recorder.cancel()
            return CommandResult(
                success=True,
                spoken_response="Stopped watching and discarded the recording, sir.",
                data={"recording": False, "cancelled": True},
            )

        if action == "stop":
            meta_title, meta_app = self._recorder.pending_meta
            steps = self._recorder.stop()
            if not steps:
                return CommandResult(
                    success=False,
                    spoken_response="I didn't capture any clicks or shortcuts while watching, sir.",
                    data={"recording": False, "step_count": 0},
                )
            inferred_app, instruction = format_steps_as_instruction(steps)
            final_app = app or meta_app or inferred_app
            final_title = title or meta_title or f"Demonstrated {final_app.title()} workflow"
            lesson, created = self._store.learn(
                title=final_title,
                instruction=instruction,
                category="workflow",
                app=final_app,
            )
            return CommandResult(
                success=True,
                spoken_response=(
                    f"Got it, sir. I recorded {len(steps)} steps and saved '{lesson.title}'."
                ),
                data={
                    "recording": False,
                    "lesson_id": lesson.id,
                    "created": created,
                    "title": lesson.title,
                    "app": lesson.app,
                    "step_count": len(steps),
                },
            )

        return CommandResult(
            success=False,
            spoken_response="Please specify start, stop, or cancel for watch_demo, sir.",
        )
