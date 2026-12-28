"""Gmail & Google Calendar OAuth client (optional, strictly local credentials)."""

from __future__ import annotations

import base64
import logging
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

GOOGLE_SCOPES: tuple[str, ...] = (
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/calendar.readonly",
    "https://www.googleapis.com/auth/calendar.events",
)


class GoogleNotConfiguredError(RuntimeError):
    """Raised when Gmail/Calendar OAuth credentials or token are missing."""


class GoogleWorkspaceClient:
    """Thin wrapper over Gmail v1 and Google Calendar v3 APIs."""

    def __init__(
        self,
        credentials_path: Path,
        token_path: Path,
        gmail_service: Any = None,
        calendar_service: Any = None,
    ) -> None:
        self.credentials_path = Path(credentials_path)
        self.token_path = Path(token_path)
        self._gmail_service = gmail_service
        self._calendar_service = calendar_service

    def is_configured(self) -> bool:
        return (
            self._gmail_service is not None
            or self._calendar_service is not None
            or self.credentials_path.exists()
            or self.token_path.exists()
        )

    def _load_credentials(self):
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials

        if not self.token_path.exists():
            if not self.credentials_path.exists():
                raise GoogleNotConfiguredError(
                    "Google Workspace is not set up yet. Place your OAuth Desktop JSON at "
                    f"{self.credentials_path} and run scripts/setup_google.py."
                )
            raise GoogleNotConfiguredError(
                "Google sign-in token is missing. Run scripts/setup_google.py once to sign in."
            )

        creds = Credentials.from_authorized_user_file(str(self.token_path), list(GOOGLE_SCOPES))
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
            self.token_path.parent.mkdir(parents=True, exist_ok=True)
            self.token_path.write_text(creds.to_json(), encoding="utf-8")
        if not creds or not creds.valid:
            raise GoogleNotConfiguredError(
                "Google sign-in token is expired or invalid. Re-run scripts/setup_google.py."
            )
        return creds

    def is_authenticated(self) -> bool:
        if self._gmail_service is not None or self._calendar_service is not None:
            return True
        try:
            self._load_credentials()
            return True
        except Exception:
            return False

    def authorize_interactive(self) -> bool:
        """Open browser OAuth consent flow and store refreshable token locally."""
        if not self.credentials_path.exists():
            raise GoogleNotConfiguredError(
                f"Missing OAuth client file: {self.credentials_path}"
            )
        from google_auth_oauthlib.flow import InstalledAppFlow

        flow = InstalledAppFlow.from_client_secrets_file(
            str(self.credentials_path), list(GOOGLE_SCOPES)
        )
        creds = flow.run_local_server(port=0)
        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        self.token_path.write_text(creds.to_json(), encoding="utf-8")
        self._gmail_service = None
        self._calendar_service = None
        return True

    def _get_gmail(self) -> Any:
        if self._gmail_service is None:
            from googleapiclient.discovery import build

            self._gmail_service = build("gmail", "v1", credentials=self._load_credentials())
        return self._gmail_service

    def _get_calendar(self) -> Any:
        if self._calendar_service is None:
            from googleapiclient.discovery import build

            self._calendar_service = build("calendar", "v3", credentials=self._load_credentials())
        return self._calendar_service

    def list_emails(self, query: str = "is:unread", max_results: int = 5) -> list[dict[str, str]]:
        svc = self._get_gmail()
        resp = (
            svc.users()
            .messages()
            .list(userId="me", q=query, maxResults=max(1, min(15, int(max_results))))
            .execute()
        )
        items = resp.get("messages", []) or []
        results: list[dict[str, str]] = []
        for item in items:
            msg_id = item.get("id")
            if not msg_id:
                continue
            detail = (
                svc.users()
                .messages()
                .get(
                    userId="me",
                    id=msg_id,
                    format="metadata",
                    metadataHeaders=["From", "Subject", "Date"],
                )
                .execute()
            )
            headers = {
                h["name"].lower(): h["value"]
                for h in detail.get("payload", {}).get("headers", [])
                if "name" in h and "value" in h
            }
            results.append(
                {
                    "id": str(msg_id),
                    "from": headers.get("from", "Unknown sender"),
                    "subject": headers.get("subject", "(no subject)"),
                    "date": headers.get("date", ""),
                    "snippet": str(detail.get("snippet", ""))[:200],
                }
            )
        return results

    def send_email(self, to: str, subject: str, body: str) -> dict[str, Any]:
        svc = self._get_gmail()
        msg = EmailMessage()
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content(body)
        encoded = base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii")
        return svc.users().messages().send(userId="me", body={"raw": encoded}).execute()

    def list_upcoming_events(
        self, days: int = 1, max_results: int = 8
    ) -> list[dict[str, str]]:
        svc = self._get_calendar()
        now_utc = datetime.now(timezone.utc)
        end_utc = now_utc + timedelta(days=max(1, min(30, int(days))))
        resp = (
            svc.events()
            .list(
                calendarId="primary",
                timeMin=now_utc.isoformat(),
                timeMax=end_utc.isoformat(),
                maxResults=max(1, min(25, int(max_results))),
                singleEvents=True,
                orderBy="startTime",
            )
            .execute()
        )
        events = []
        for ev in resp.get("items", []) or []:
            start_obj = ev.get("start", {})
            end_obj = ev.get("end", {})
            events.append(
                {
                    "summary": str(ev.get("summary", "(Untitled event)")),
                    "start": str(start_obj.get("dateTime") or start_obj.get("date") or ""),
                    "end": str(end_obj.get("dateTime") or end_obj.get("date") or ""),
                    "location": str(ev.get("location", "")),
                }
            )
        return events

    def create_event(
        self,
        summary: str,
        start_iso: str,
        end_iso: str,
        description: str = "",
    ) -> dict[str, Any]:
        svc = self._get_calendar()
        body: dict[str, Any] = {
            "summary": summary,
            "start": {"dateTime": start_iso},
            "end": {"dateTime": end_iso},
        }
        if description.strip():
            body["description"] = description.strip()
        return svc.events().insert(calendarId="primary", body=body).execute()
