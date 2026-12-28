"""Tests for cloud privacy scrubbing and open-source repository hygiene."""

from __future__ import annotations

import re
from pathlib import Path

from jarvis.security.scrubber import scrub_sensitive_text


def test_scrub_sensitive_text_redacts_secrets_otps_and_cards() -> None:
    # Build dummy tokens dynamically so static scanners never mistake them for live keys.
    gkey = "AIza" + "Sy" + ("A1b2C3d4E5" * 4)
    okey = "sk-" + "or-v1-" + ("9f8e7d6c5b" * 3)
    gh_tok = "ghp_" + ("AbCdEf123456" * 3)
    aws_key = "AKIA" + ("1234ABCD" * 2)
    sample = (
        f"Google {gkey} OpenRouter {okey} GH {gh_tok} AWS {aws_key} "
        "Bearer " + ("xyz123abc456" * 2) + " "
        "Your OTP is 482910 and card 4111 1111 1111 1111 "
        "Price is ₹2,00,000 and non-card 1234 5678 9012 3456."
    )
    cleaned = scrub_sensitive_text(sample)

    assert gkey not in cleaned
    assert okey not in cleaned
    assert gh_tok not in cleaned
    assert aws_key not in cleaned
    assert "482910" not in cleaned
    assert "4111 1111 1111 1111" not in cleaned
    assert "[REDACTED:api_key]" in cleaned
    assert "[REDACTED:github_token]" in cleaned
    assert "[REDACTED:aws_key]" in cleaned
    assert "[REDACTED:bearer_token]" in cleaned
    assert "[REDACTED:otp]" in cleaned
    assert "[REDACTED:card]" in cleaned
    # Normal prices and non-Luhn numbers are preserved.
    assert "₹2,00,000" in cleaned
    assert "1234 5678 9012 3456" in cleaned


def test_gitignore_and_required_oss_files_present() -> None:
    gi = Path(".gitignore").read_text(encoding="utf-8")
    gi_lines = {ln.strip() for ln in gi.splitlines()}
    for entry in (
        ".venv/",
        ".env",
        "config.yaml",
        "mcp_servers.json",
        "memory/",
        "secrets/",
        "credentials.json",
        "token.json",
        "models/",
        "logs/",
        "Jarvis.exe",
    ):
        assert entry in gi_lines or f"/{entry}" in gi_lines, f"Missing .gitignore entry: {entry}"

    for rel in (
        "README.md",
        "LICENSE",
        "SECURITY.md",
        ".env.example",
        "config.example.yaml",
        "mcp_servers.example.json",
        "setup.bat",
        ".github/workflows/ci.yml",
    ):
        assert Path(rel).exists(), f"Missing open-source file: {rel}"


def test_publishable_files_contain_no_personal_leaks() -> None:
    forbidden_words = (
        "vai" + "di",
        "jay" + "ambe",
        "mmi" + "iii",
        "suj" + "al",
        "vih" + "ang",
        "yash " + "darji",
        "niy" + "ati",
        "gvi" + "ps",
    )
    real_google_key_re = re.compile(r"AIzaSy(?!DUMMY)[0-9A-Za-z\-_]{20,}")

    roots = [
        Path("src"),
        Path("scripts"),
        Path("tests"),
        Path("extension"),
        Path(".github"),
    ]
    singles = [
        Path("README.md"),
        Path("LICENSE"),
        Path("SECURITY.md"),
        Path(".env.example"),
        Path("config.example.yaml"),
        Path("mcp_servers.example.json"),
        Path("setup.bat"),
        Path("pyproject.toml"),
    ]
    files: list[Path] = [p for p in singles if p.exists()]
    for root in roots:
        if root.exists():
            files.extend(
                p
                for p in root.rglob("*")
                if p.is_file()
                and "__pycache__" not in p.parts
                and p.suffix in {".py", ".cs", ".js", ".json", ".md", ".yaml", ".yml", ".bat", ".toml"}
            )

    hits: list[str] = []
    for path in files:
        if path.name == "test_opensource_hygiene.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        low = text.lower().replace("vaidippatel64-rgb", "")
        for word in forbidden_words:
            if word in low:
                hits.append(f"{path}: contains '{word}'")
        if real_google_key_re.search(text):
            hits.append(f"{path}: contains possible real Google API key")

    assert not hits, "Personal data found in publishable files:\n" + "\n".join(hits)
