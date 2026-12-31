"""HTTP layer: authentication, routes and one error format."""

import logging
import uuid
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from starlette.exceptions import HTTPException

from app.audit import security_event
from app.config import Settings
from app.errors import NotAuthenticated, ServiceError, SourceNotFound
from app.llm import ModelRuntime, ModelUnavailable, OllamaRuntime
from app.pipeline import SupportAssistant
from app.schemas import (
    AskRequest,
    AskResponse,
    Attachment,
    DocumentIn,
    ErrorBody,
    ErrorResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    Principal,
    SourceResponse,
)
from app.seed import hash_key, load_principals, load_seed
from app.store import DocumentStore

logger = logging.getLogger("app")

_FIELD_NAMES = {"body", "[key]"}.union(
    *(model.model_fields for model in (AskRequest, Attachment, DocumentIn, IngestRequest))
)


def create_app(settings: Settings | None = None, runtime: ModelRuntime | None = None) -> FastAPI:
    settings = settings or Settings()
    runtime = runtime or OllamaRuntime(settings)
    store = DocumentStore()
    load_seed(store, settings.seed_dir)
    principals = load_principals(settings.seed_dir)
    assistant = SupportAssistant(store, runtime, settings)

    app = FastAPI(title="Tenant-safe IT support assistant", version="1.0.0")
    _add_error_handling(app)

    def current_principal(
        api_key: Annotated[str | None, Depends(APIKeyHeader(name="X-API-Key", auto_error=False))],
    ) -> Principal:
        """The only place where a tenant and a role come from."""
        principal = principals.get(hash_key(api_key)) if api_key else None
        if principal is None:
            raise NotAuthenticated()
        return principal

    Caller = Annotated[Principal, Depends(current_principal)]

    @app.get("/health")
    def health() -> HealthResponse:
        try:
            installed = {_with_tag(name) for name in runtime.list_models()}
            reachable = True
        except ModelUnavailable:
            installed, reachable = set(), False
        needed = (settings.chat_model, settings.embed_model)
        missing = [name for name in needed if _with_tag(name) not in installed]
        return HealthResponse(
            status="degraded" if missing else "ok",
            runtime_reachable=reachable,
            chat_model=settings.chat_model,
            embed_model=settings.embed_model,
            missing_models=missing,
        )

    @app.post("/ingest", status_code=201, responses=_errors(401, 403, 409, 422))
    def ingest(body: IngestRequest, caller: Caller, request: Request) -> IngestResponse:
        """Add tickets and logs (agent) or policies and guides (admin) to the caller's tenant."""
        request_id = request.state.request_id
        try:
            ingested = store.add(caller, body.documents)
        except ServiceError as error:
            security_event(
                "ingest_denied",
                request_id,
                reason=error.code,
                user_id=caller.user_id,
                source_ids=[doc.doc_id for doc in body.documents],
            )
            raise
        flagged = [doc.source_id for doc in ingested if doc.flagged_sections]
        if flagged:
            security_event("flagged_record_ingested", request_id, source_ids=flagged)
        return IngestResponse(ingested=ingested)

    @app.post("/ask", responses=_errors(401, 422, 503))
    def ask(body: AskRequest, caller: Caller, request: Request) -> AskResponse:
        """Answer from the caller's current records, or say that they give no clear answer."""
        return assistant.ask(caller, body, request.state.request_id)

    @app.get("/sources/{doc_id}", responses=_errors(401, 404))
    def source(doc_id: str, caller: Caller) -> SourceResponse:
        """The stored text of one record, to check a citation against."""
        stored = store.get(caller, doc_id)
        if stored is None:
            raise SourceNotFound()
        return SourceResponse(
            source_id=stored.source_id,
            title=stored.doc.title,
            doc_type=stored.doc.doc_type,
            version=stored.doc.version,
            effective_date=stored.doc.effective_date,
            outdated=stored.outdated,
            sections=stored.sections,
        )

    return app


def _with_tag(model: str) -> str:
    return model if ":" in model else f"{model}:latest"


def _errors(*statuses: int) -> dict[int, dict]:
    """Documents the error format in the OpenAPI schema."""
    return {status: {"model": ErrorResponse} for status in statuses}


def _add_error_handling(app: FastAPI) -> None:
    def error(
        request: Request,
        status: int,
        code: str,
        message: str,
        details: list[dict] | None = None,
        headers: dict[str, str] | None = None,
    ) -> JSONResponse:
        request_id = request.state.request_id
        body = ErrorResponse(
            error=ErrorBody(
                code=code, message=message, request_id=request_id, details=details or []
            )
        )
        headers = {**(headers or {}), "X-Request-ID": request_id}
        return JSONResponse(body.model_dump(), status_code=status, headers=headers)

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        request.state.request_id = uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError) -> JSONResponse:
        return error(request, exc.status, exc.code, exc.message)

    @app.exception_handler(ModelUnavailable)
    async def model_unavailable(request: Request, exc: ModelUnavailable) -> JSONResponse:
        return error(request, 503, "model_unavailable", str(exc))

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return error(request, exc.status_code, code, str(exc.detail), headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        """Says which field is wrong and why, but repeats nothing that was submitted."""
        details = [
            {
                "field": ".".join(
                    str(part) if isinstance(part, int) or part in _FIELD_NAMES else "(unknown)"
                    for part in problem["loc"]
                ),
                "problem": problem["msg"],
            }
            for problem in exc.errors()
        ]
        return error(request, 422, "invalid_request", "The request is not valid.", details)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.error("unexpected_error request_id=%s", request.state.request_id)
        return error(request, 500, "internal_error", "Something went wrong on our side.")


app = create_app()
