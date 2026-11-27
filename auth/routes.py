"""Login, logout, and registering, listing and deleting users."""
import sqlite3
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response

import workspaces

from .db import connect
from .schemas import LoginRequest, UserCreate
from .security import (
    AdminUser, CurrentUser, clear_token_cookie, hash_password, require_admin,
    set_token_cookie, token_cookie, user_from_token, verify_password,
)

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login")
def login(credentials: LoginRequest, response: Response):
    with connect() as db:
        row = db.execute(
            "SELECT id, username, full_name, email, role, password_hash FROM users WHERE username = ?",
            (credentials.username,),
        ).fetchone()
    user = dict(row) if row else {}
    if not verify_password(credentials.password, user.pop("password_hash", None)):
        raise HTTPException(status_code=401, detail="Wrong username or password")
    # Checked after the password, so roles aren't revealed to strangers
    if user["role"] != credentials.role:
        kind = "an admin" if user["role"] == "admin" else "a user"
        raise HTTPException(status_code=403, detail=f"This account is {kind} account")
    set_token_cookie(response, user["id"])
    return user


@router.post("/logout")
def logout(response: Response, token: Annotated[str | None, Depends(token_cookie)]):
    """Delete the caller's documents and end the session."""
    user = user_from_token(token)
    if user:
        workspaces.remove(user["id"])
    clear_token_cookie(response)
    # False when the session had already ended, so nobody could be identified
    return {"documents_removed": user is not None}


@router.get("/me")
def read_current_user(current_user: CurrentUser):
    return current_user


@router.get("/users", dependencies=[Depends(require_admin)])
def list_users():
    with connect() as db:
        rows = db.execute("SELECT id, username, full_name, email, role FROM users ORDER BY created_at, rowid")
        return [dict(row) for row in rows]


@router.post("/users", status_code=201)
def create_user(user: UserCreate):
    """Register a new account. Open to everyone; the role is always 'user'."""
    account = {"id": str(uuid.uuid4()), **user.model_dump(exclude={"password"})}
    try:
        with connect() as db:
            db.execute(
                "INSERT INTO users (id, username, full_name, email, password_hash) "
                "VALUES (:id, :username, :full_name, :email, :password_hash)",
                {**account, "password_hash": hash_password(user.password)},
            )
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="That username is already taken")
    return {**account, "role": "user"}


@router.delete("/users/{user_id}", status_code=204)
def delete_user(user_id: uuid.UUID, admin: AdminUser):
    target = str(user_id)
    if target == admin["id"]:
        raise HTTPException(status_code=403, detail="You can't delete your own account")
    with connect() as db:
        deleted = db.execute("DELETE FROM users WHERE id = ?", (target,)).rowcount
    if not deleted:
        raise HTTPException(status_code=404, detail="User not found")
    workspaces.remove(target)
