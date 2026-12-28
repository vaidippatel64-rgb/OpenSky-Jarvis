"""Entry point for `python -m jarvis` (`doctor`, `backup`, or GUI launch)."""

from __future__ import annotations

import sys


def main() -> None:
    cmd = sys.argv[1].strip().lower() if len(sys.argv) > 1 else ""
    if cmd == "doctor":
        from jarvis.services.maintenance import run_doctor

        report = run_doctor()
        print(f"Jarvis Doctor: {report['passed']}/{report['total']} checks passed")
        for c in report["checks"]:
            mark = "OK" if c["ok"] else "WARN"
            print(f"  [{mark}] {c['name']}: {c['detail']}")
        raise SystemExit(0 if report["ok"] else 1)
    if cmd == "backup":
        from jarvis.services.maintenance import backup_brain

        zip_path = backup_brain()
        print(f"Backup created: {zip_path}")
        raise SystemExit(0)

    from jarvis.app import run_app

    raise SystemExit(run_app())


if __name__ == "__main__":
    main()
