"""Loads the synthetic records and the demo API keys."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import TypeAdapter

from app.schemas import DocumentIn, Principal, Role, StrictModel
from app.store import DocumentStore

PRINCIPALS_FILE = "principals.json"


class _PrincipalRecord(StrictModel):
    api_key: str
    user_id: str
    tenant_id: str
    role: Role


class _TenantRecords(StrictModel):
    tenant_id: str
    tenant_name: str
    documents: list[DocumentIn]


def hash_key(api_key: str) -> str:
    """Lookups use a digest, so the running service holds no usable keys."""
    return hashlib.sha256(api_key.encode()).hexdigest()


def load_principals(seed_dir: Path) -> dict[str, Principal]:
    records = TypeAdapter(list[_PrincipalRecord]).validate_python(_read(seed_dir / PRINCIPALS_FILE))
    return {
        hash_key(r.api_key): Principal(user_id=r.user_id, tenant_id=r.tenant_id, role=r.role)
        for r in records
    }


def load_seed(store: DocumentStore, seed_dir: Path) -> None:
    for path in sorted(seed_dir.glob("*.json")):
        if path.name == PRINCIPALS_FILE:
            continue
        tenant = _TenantRecords.model_validate(_read(path))
        loader = Principal(user_id="seed-loader", tenant_id=tenant.tenant_id, role=Role.ADMIN)
        store.add(loader, tenant.documents)


def _read(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))
