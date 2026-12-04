"""
RBAC: API-key authentication + role-based and per-document access control.

Roles form a strict hierarchy (admin > editor > viewer). Authentication is a
single `X-API-Key` header looked up against the `users` table -- deliberately
simple (no OAuth/JWT/session infra) since this is a single-service API, but
it is real, enforced access control: every document-touching endpoint in
app/main.py depends on get_current_user (or require_role) and, for a specific
document, on an explicit ownership/ACL/role check via can_access_document.

A fresh database always has at least one bootstrap admin (seeded in
app/database.py:init_db -> _seed_default_admin) whose API key is
settings.default_admin_api_key, so RBAC can be exercised without a
chicken-and-egg "who creates the first admin" problem.
"""

from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException

from app import database

ROLE_RANK = {"viewer": 1, "editor": 2, "admin": 3}


@dataclass(frozen=True)
class CurrentUser:
    id: str
    username: str
    role: str

    def has_role(self, minimum: str) -> bool:
        return ROLE_RANK.get(self.role, 0) >= ROLE_RANK.get(minimum, 99)


def get_current_user(x_api_key: str | None = Header(default=None)) -> CurrentUser:
    if not x_api_key:
        raise HTTPException(status_code=401, detail="Missing X-API-Key header")
    user = database.get_user_by_api_key(x_api_key)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return CurrentUser(**user)


def require_role(minimum_role: str):
    """FastAPI dependency factory: 403s unless the caller's role is at least
    `minimum_role` in the admin > editor > viewer hierarchy."""

    async def _dependency(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
        if not user.has_role(minimum_role):
            raise HTTPException(
                status_code=403,
                detail=f"Requires role '{minimum_role}' or higher (you are '{user.role}')",
            )
        return user

    return _dependency


def can_access_document(user: CurrentUser, document_id: str, *, require_write: bool = False) -> bool:
    """Admins can touch anything. Otherwise the caller must own the document,
    or hold an explicit ACL grant of sufficient permission."""
    if user.has_role("admin"):
        return True

    doc = database.get_document(document_id)
    if doc is None:
        return False
    if doc["owner_id"] == user.id:
        return True

    permission = database.get_document_acl_permission(document_id, user.id)
    if permission is None:
        return False
    if require_write:
        return permission == "write"
    return permission in ("read", "write")


def require_document_access(document_id: str, user: CurrentUser, *, require_write: bool = False) -> None:
    if not can_access_document(user, document_id, require_write=require_write):
        raise HTTPException(status_code=403, detail="You do not have access to this document")
