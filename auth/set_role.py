"""Make an account an admin or a regular user.

Run from the project folder:
    .venv/bin/python -m auth.set_role USERNAME admin
"""
import sys

from .db import connect, init_db


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[2] not in ("user", "admin"):
        sys.exit("Usage: python -m auth.set_role USERNAME user|admin")
    username, role = sys.argv[1:]
    init_db()
    with connect() as db:
        updated = db.execute("UPDATE users SET role = ? WHERE username = ?", (role, username)).rowcount
    if not updated:
        sys.exit(f"No account named {username!r}")
    print(f"{username} is now: {role}")


if __name__ == "__main__":
    main()
