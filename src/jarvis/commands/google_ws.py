"""Gmail and Google Calendar command plugins (read=SAFE, send/create=CONFIRM)."""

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
from jarvis.integrations.google_workspace import (
    GoogleNotConfiguredError,
    GoogleWorkspaceClient,
)

logger = logging.getLogger(__name__)

_CHECK_EMAIL_RE = re.compile(
    r"^(?:check|read|show)(?:\s+my)?(?:\s+unread|\s+new)?\s+emails?$|^any\s+new\s+emails?$"
)
_SEARCH_EMAIL_RE = re.compile(r"^search(?:\s+my)?\s+emails?\s+for\s+(.+)$")
_CHECK_CAL_RE = re.compile(
    r"^(?:check|show|read)(?:\s+my)?\s+calendar$|^what(?:'s| is)\s+on\s+my\s+calendar(?:\s+today)?$|^(?:my\s+)?schedule(?:\s+today)?$|^upcoming\s+events$"
)

_NOT_SETUP_REPLY = (
    "Gmail and Calendar aren't connected yet. Place your OAuth client JSON in "
    "secrets/google_credentials.json and run scripts/setup_google.py."
)


class CheckEmailPlugin(CommandPlugin):
    """Lists unread or matching Gmail messages."""

    def __init__(self, client: GoogleWorkspaceClient) -> None:
        self._client = client
        self._spec = CommandSpec(
            name="check_email",
            description="Check unread emails or search Gmail messages.",
            risk=RiskLevel.SAFE,
            parameters={
                "query": "Gmail search query (default 'is:unread').",
                "max_results": "Optional integer 1-10 (default 5).",
            },
            examples=["check my emails", "any new emails", "search my emails for invoice"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_CHECK_EMAIL_RE,
                extractor=lambda _m: {"query": "is:unread", "max_results": 5},
            ),
            CommandPattern(
                regex=_SEARCH_EMAIL_RE,
                extractor=lambda m: {"query": m.group(1).strip(), "max_results": 5},
            ),
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        query = str(args.get("query") or "is:unread").strip()
        try:
            max_results = int(args.get("max_results", 5))
        except (TypeError, ValueError):
            max_results = 5
        try:
            emails = self._client.list_emails(query=query, max_results=max_results)
        except GoogleNotConfiguredError:
            return CommandResult(success=False, spoken_response=_NOT_SETUP_REPLY)
        except Exception as exc:
            logger.warning("check_email failed: %s", exc)
            return CommandResult(
                success=False,
                spoken_response="I couldn't reach Gmail right now.",
            )
        if not emails:
            return CommandResult(
                success=True,
                spoken_response="No matching emails found.",
                data={"emails": []},
            )
        summaries = [f"{e['subject']} from {e['from'].split('<')[0].strip()}" for e in emails[:3]]
        return CommandResult(
            success=True,
            spoken_response=f"You have {len(emails)} matching emails. Top ones: {'; '.join(summaries)}.",
            data={"emails": emails},
        )


class SendEmailPlugin(CommandPlugin):
    """Sends an email via Gmail (always requires verbal confirmation)."""

    def __init__(self, client: GoogleWorkspaceClient) -> None:
        self._client = client
        self._spec = CommandSpec(
            name="send_email",
            description="Send an email via Gmail. Always requires explicit user confirmation first.",
            risk=RiskLevel.CONFIRM,
            parameters={
                "to": "Recipient email address.",
                "subject": "Email subject line.",
                "body": "Email body text.",
            },
            examples=["send an email"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def confirm_prompt(self, args: dict[str, Any]) -> str:
        to = str(args.get("to") or "that recipient").strip()
        subject = str(args.get("subject") or "(no subject)").strip()
        return f"Shall I send an email to {to} with subject '{subject}'?"

    def execute(self, args: dict[str, Any]) -> CommandResult:
        to = str(args.get("to") or "").strip()
        subject = str(args.get("subject") or "").strip()
        body = str(args.get("body") or "").strip()
        if not to or not body:
            return CommandResult(
                success=False,
                spoken_response="I need a recipient email address and message body before sending.",
            )
        try:
            resp = self._client.send_email(to=to, subject=subject, body=body)
        except GoogleNotConfiguredError:
            return CommandResult(success=False, spoken_response=_NOT_SETUP_REPLY)
        except Exception as exc:
            logger.warning("send_email failed: %s", exc)
            return CommandResult(
                success=False,
                spoken_response="I wasn't able to send that email.",
            )
        return CommandResult(
            success=True,
            spoken_response=f"Email sent to {to}.",
            data={"id": resp.get("id", "")},
        )


class CheckCalendarPlugin(CommandPlugin):
    """Reads upcoming primary Google Calendar events."""

    def __init__(self, client: GoogleWorkspaceClient) -> None:
        self._client = client
        self._spec = CommandSpec(
            name="check_calendar",
            description="Check today's or upcoming Google Calendar events.",
            risk=RiskLevel.SAFE,
            parameters={
                "days": "Optional integer number of days ahead to check (default 1).",
                "max_results": "Optional integer max events (default 8).",
            },
            examples=["check my calendar", "my schedule today", "upcoming events"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return [
            CommandPattern(
                regex=_CHECK_CAL_RE,
                extractor=lambda _m: {"days": 1, "max_results": 8},
            )
        ]

    def execute(self, args: dict[str, Any]) -> CommandResult:
        try:
            days = int(args.get("days", 1))
        except (TypeError, ValueError):
            days = 1
        try:
            max_results = int(args.get("max_results", 8))
        except (TypeError, ValueError):
            max_results = 8
        try:
            events = self._client.list_upcoming_events(days=days, max_results=max_results)
        except GoogleNotConfiguredError:
            return CommandResult(success=False, spoken_response=_NOT_SETUP_REPLY)
        except Exception as exc:
            logger.warning("check_calendar failed: %s", exc)
            return CommandResult(
                success=False,
                spoken_response="I couldn't reach Google Calendar right now.",
            )
        if not events:
            return CommandResult(
                success=True,
                spoken_response="Your calendar is clear for that window.",
                data={"events": []},
            )
        titles = [f"{ev['summary']} ({ev['start']})" for ev in events[:4]]
        return CommandResult(
            success=True,
            spoken_response=f"You have {len(events)} upcoming events: {'; '.join(titles)}.",
            data={"events": events},
        )


class CreateCalendarEventPlugin(CommandPlugin):
    """Creates a Google Calendar event (always requires verbal confirmation)."""

    def __init__(self, client: GoogleWorkspaceClient) -> None:
        self._client = client
        self._spec = CommandSpec(
            name="create_calendar_event",
            description="Create a new Google Calendar event. Always requires explicit user confirmation first.",
            risk=RiskLevel.CONFIRM,
            parameters={
                "summary": "Event title.",
                "start_iso": "Start timestamp in RFC3339 ISO format (e.g. '2026-12-21T15:00:00+05:30').",
                "end_iso": "End timestamp in RFC3339 ISO format (e.g. '2026-12-21T16:00:00+05:30').",
                "description": "Optional event description.",
            },
            examples=["create a calendar event"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def confirm_prompt(self, args: dict[str, Any]) -> str:
        summary = str(args.get("summary") or "that event").strip()
        return f"Shall I add '{summary}' to your calendar?"

    def execute(self, args: dict[str, Any]) -> CommandResult:
        summary = str(args.get("summary") or "").strip()
        start_iso = str(args.get("start_iso") or "").strip()
        end_iso = str(args.get("end_iso") or "").strip()
        description = str(args.get("description") or "").strip()
        if not summary or not start_iso or not end_iso:
            return CommandResult(
                success=False,
                spoken_response="I need an event title, start time, and end time to schedule that.",
            )
        try:
            resp = self._client.create_event(
                summary=summary,
                start_iso=start_iso,
                end_iso=end_iso,
                description=description,
            )
        except GoogleNotConfiguredError:
            return CommandResult(success=False, spoken_response=_NOT_SETUP_REPLY)
        except Exception as exc:
            logger.warning("create_calendar_event failed: %s", exc)
            return CommandResult(
                success=False,
                spoken_response="I couldn't create that calendar event.",
            )
        return CommandResult(
            success=True,
            spoken_response=f"Added '{summary}' to your calendar.",
            data={"id": resp.get("id", ""), "htmlLink": resp.get("htmlLink", "")},
        )
