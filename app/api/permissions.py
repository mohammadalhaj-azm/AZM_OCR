"""API permissions: which client may call which /v1 endpoint.

Every /v1 endpoint declares exactly one permission (`deps.require_permission`); `create_app` refuses to start if one
doesn't. A client's permissions come from the client registry (CLIENTS_FILE or the admin dashboard):

    permissions: [documents.create, jobs.read]    # individual permissions
    groups: [sync-processing]                     # and/or whole groups

A client with neither keeps its legacy `scopes` (`LEGACY_SCOPES` maps them), so existing registries behave as before.
API_KEYS clients have every permission. Changes in the dashboard apply on every replica within CONFIG_POLL_S, without
a restart. An endpoint can also be switched off for everyone with the DISABLED_APIS setting (503 `api_disabled`).

A new endpoint: add its permission to PERMISSIONS (and to a group), then `Depends(require_permission("..."))`.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Permission:
    id: str
    label: str
    method: str
    path: str
    kind: str  # async | sync | status
    group: str
    experimental: bool = False
    billable: bool = True  # counts towards request quotas (processing work), see app/api/limits.py
    explicit: bool = False  # not ticked for a new client in the dashboard, and in no legacy scope: grant it by name


PERMISSIONS: dict[str, Permission] = {p.id: p for p in (
    Permission("documents.create", "Upload a document (OCR + ID detection)", "POST", "/v1/documents", "async",
               "async-processing"),
    Permission("answer.create", "Extract and answer (printed + handwritten)", "POST", "/v1/extract-and-answer",
               "async", "async-processing", experimental=True),
    Permission("printed_answer.create", "Printed Arabic/English extract and answer", "POST",
               "/v1/printed/extract-and-answer", "async", "async-processing", experimental=True),
    Permission("jobs.read", "Job status and result", "GET", "/v1/jobs/{job_id}", "status", "jobs", billable=False),
    Permission("jobs.delete", "Delete a job", "DELETE", "/v1/jobs/{job_id}", "status", "jobs", billable=False),
    Permission("jobs.cancel", "Cancel a queued job", "POST", "/v1/jobs/{job_id}/cancel", "status", "jobs",
               billable=False),
    Permission("extract.run", "Extract text (synchronous)", "POST", "/v1/extract", "sync", "sync-processing"),
    Permission("handwriting.run", "Read handwriting (synchronous)", "POST", "/v1/handwriting", "sync",
               "sync-processing", experimental=True),
    Permission("arbitrator.eligibility", "Arbitrator eligibility (synchronous)", "POST", "/v1/arbitrator/eligibility",
               "sync", "sync-processing", experimental=True),
    Permission("llm.chat", "LLM gateway: chat completions", "POST", "/v1/llm/chat/completions", "sync",
               "llm-gateway", experimental=True, explicit=True),
    Permission("llm.models", "LLM gateway: model and context length", "GET", "/v1/llm/models", "status",
               "llm-gateway", experimental=True, billable=False, explicit=True),
)}

GROUPS: dict[str, str] = {
    "async-processing": "Asynchronous processing (jobs)",
    "jobs": "Job status, results, deletion and cancellation",
    "sync-processing": "Synchronous processing",
    "llm-gateway": "LLM gateway (direct access to the text LLM)",
}

# Before per-endpoint permissions, a client had scopes. A client without `permissions`/`groups` gets these.
LEGACY_SCOPES: dict[str, frozenset[str]] = {
    "documents": frozenset({"documents.create", "answer.create", "printed_answer.create"}),
    "extract": frozenset({"extract.run", "handwriting.run", "arbitrator.eligibility"}),
}
# Job endpoints needed no scope at all before: every legacy client keeps them.
LEGACY_ALWAYS = frozenset({"jobs.read", "jobs.delete", "jobs.cancel"})
ALL = frozenset(PERMISSIONS)


def in_group(group: str) -> frozenset[str]:
    return frozenset(p.id for p in PERMISSIONS.values() if p.group == group)


def effective(scopes, permissions, groups) -> frozenset[str]:
    """A client's permissions: `permissions` + `groups` when either is given, else the legacy scopes."""
    if permissions is None and not groups:
        out = set(LEGACY_ALWAYS)
        for s in scopes or ():
            out |= LEGACY_SCOPES.get(s, frozenset())
        return frozenset(out)
    out = set(permissions or ())
    for g in groups or ():
        out |= in_group(g)
    return frozenset(out)


def unknown(permissions, groups) -> list[str]:
    """Names that are neither a permission nor a group (configuration errors)."""
    return sorted({p for p in permissions or () if p not in PERMISSIONS} | {g for g in groups or () if g not in GROUPS})


def catalog() -> dict:
    """For the dashboard: every permission with its endpoint, grouped."""
    return {"groups": [{"id": g, "label": label, "permissions": sorted(in_group(g))} for g, label in GROUPS.items()],
            "permissions": [{"id": p.id, "label": p.label, "method": p.method, "path": p.path, "kind": p.kind,
                             "group": p.group, "experimental": p.experimental, "explicit": p.explicit}
                            for p in PERMISSIONS.values()],
            "legacyScopes": {s: sorted(v | LEGACY_ALWAYS) for s, v in LEGACY_SCOPES.items()}}
