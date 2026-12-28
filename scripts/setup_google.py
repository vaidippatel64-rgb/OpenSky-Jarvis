"""One-time Google OAuth setup wizard for Gmail & Google Calendar skills."""

from __future__ import annotations

from pathlib import Path

from jarvis.config import load_config
from jarvis.integrations.google_workspace import GoogleWorkspaceClient


def main() -> int:
    cfg = load_config("config.yaml")
    cred_path = Path(cfg.google.credentials_path)
    token_path = Path(cfg.google.token_path)

    print("Jarvis — Gmail & Google Calendar OAuth Setup")
    print("=" * 48)
    if not cred_path.exists():
        print(
            f"\nMissing OAuth client file: {cred_path}\n\n"
            "To connect Gmail & Google Calendar (100% free, local token only):\n"
            "  1. Open Google Cloud Console -> APIs & Services -> Library.\n"
            "     Enable 'Gmail API' and 'Google Calendar API'.\n"
            "  2. Go to Credentials -> Create Credentials -> OAuth client ID\n"
            "     Choose 'Desktop app' and download the JSON file.\n"
            f"  3. Save that file as:\n       {cred_path.resolve()}\n"
            "  4. Re-run: .\\.venv\\Scripts\\python.exe scripts\\setup_google.py\n"
        )
        return 1

    client = GoogleWorkspaceClient(cred_path, token_path)
    print(f"\nFound credentials at {cred_path}. Opening browser to sign in...")
    client.authorize_interactive()
    print(f"\n[ok] Authorized! Local token saved to {token_path}")
    print("Restart Jarvis and try: 'Check my emails' or 'What's on my calendar?'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
