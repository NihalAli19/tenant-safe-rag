"""Security events. IDs and fixed labels only: never record text, model output or API keys."""

import logging

logger = logging.getLogger("app.security")


def security_event(event: str, request_id: str, **fields: object) -> None:
    details = " ".join(f"{name}={value}" for name, value in fields.items())
    logger.warning("%s request_id=%s %s", event, request_id, details)
