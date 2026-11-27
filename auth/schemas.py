"""Request bodies for the account routes."""
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class UserCreate(BaseModel):
    # There is deliberately no "role" field: nobody can register as an admin
    username: str = Field(..., min_length=3, max_length=50)
    full_name: str = Field(..., min_length=1, max_length=255)
    email: str | None = Field(None, max_length=255)
    password: str = Field(..., min_length=8)

    @field_validator("password")
    @classmethod
    def password_fits_bcrypt(cls, value: str) -> str:
        if len(value.encode()) > 72:
            raise ValueError("Password must be at most 72 bytes")
        return value


class LoginRequest(BaseModel):
    username: str
    password: str
    role: Literal["user", "admin"] = "user"  # which kind of login was chosen
