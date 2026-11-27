"""Password hashing and JWT authentication."""
import os
from datetime import datetime, timedelta, timezone
from typing import Annotated

import bcrypt
import jwt
from dotenv import load_dotenv
from fastapi import Depends, HTTPException, Response
from fastapi.security import APIKeyCookie

from .db import connect

load_dotenv()

JWT_SECRET = os.getenv("JWT_SECRET", "")
if len(JWT_SECRET) < 32:
    raise RuntimeError("Set JWT_SECRET in .env to a random value of at least 32 characters")

ALGORITHM = "HS256"
TOKEN_LIFETIME = timedelta(hours=1)

COOKIE_NAME = "rag_access_token"  # cookies are shared across ports, so keep it app-specific
# Set COOKIE_SECURE=true wherever the app is served over HTTPS
COOKIE_OPTIONS = {
    "httponly": True,  # JavaScript cannot read the cookie
    "samesite": "strict",  # not sent with requests started by other sites
    "secure": os.getenv("COOKIE_SECURE", "false").lower() == "true",
    "path": "/",
}

token_cookie = APIKeyCookie(name=COOKIE_NAME, auto_error=False)


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


# Checked when the username is unknown, so both failures take similar time
DUMMY_HASH = hash_password("not-a-real-password")


def verify_password(password: str, password_hash: str | None) -> bool:
    encoded = password.encode()
    if len(encoded) > 72:  # bcrypt's limit; such a password cannot be registered
        return False
    matches = bcrypt.checkpw(encoded, (password_hash or DUMMY_HASH).encode())
    return matches and password_hash is not None


def create_token(user_id: str, lifetime: timedelta = TOKEN_LIFETIME) -> str:
    expires = datetime.now(timezone.utc) + lifetime
    return jwt.encode({"sub": user_id, "exp": expires}, JWT_SECRET, algorithm=ALGORITHM)


def set_token_cookie(response: Response, user_id: str) -> None:
    response.set_cookie(
        COOKIE_NAME,
        create_token(user_id),
        max_age=int(TOKEN_LIFETIME.total_seconds()),
        **COOKIE_OPTIONS,
    )


def clear_token_cookie(response: Response) -> None:
    response.delete_cookie(COOKIE_NAME, **COOKIE_OPTIONS)


def user_from_token(token: str | None) -> dict | None:
    """Return the account a valid token belongs to, or None."""
    if token is None:
        return None
    try:
        claims = jwt.decode(token, JWT_SECRET, algorithms=[ALGORITHM], options={"require": ["sub", "exp"]})
    except jwt.InvalidTokenError:
        return None
    with connect() as db:
        row = db.execute(
            "SELECT id, username, full_name, email, role FROM users WHERE id = ?", (claims["sub"],)
        ).fetchone()
    return dict(row) if row else None  # None if the account was deleted after the token was issued


def get_current_user(token: Annotated[str | None, Depends(token_cookie)]) -> dict:
    """Return the logged-in user, or reject the request with 401."""
    user = user_from_token(token)
    if user is None:
        raise HTTPException(status_code=401, detail="Please log in")
    return user


CurrentUser = Annotated[dict, Depends(get_current_user)]


def require_admin(current_user: CurrentUser) -> dict:
    """Allow only admins; other logged-in users get 403."""
    if current_user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Only an admin can do this")
    return current_user


AdminUser = Annotated[dict, Depends(require_admin)]
