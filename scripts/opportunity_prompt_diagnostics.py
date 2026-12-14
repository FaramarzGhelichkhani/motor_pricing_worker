"""Bounded, opt-in test diagnostics; never serialize raw exceptions or headers."""
from importlib.metadata import PackageNotFoundError, version
import re

STATUSES = frozenset({
    'CANCELLED', 'UNKNOWN', 'INVALID_ARGUMENT', 'DEADLINE_EXCEEDED', 'NOT_FOUND',
    'ALREADY_EXISTS', 'PERMISSION_DENIED', 'RESOURCE_EXHAUSTED', 'FAILED_PRECONDITION',
    'ABORTED', 'OUT_OF_RANGE', 'UNIMPLEMENTED', 'INTERNAL', 'UNAVAILABLE',
    'DATA_LOSS', 'UNAUTHENTICATED',
})
# Only exact, known generic provider phrases may be emitted. Arbitrary error
# text can echo credentials, URLs or submitted data; explicitly omit it.
MESSAGES = frozenset({
    'The model is overloaded. Please try again later.',
    'The service is currently unavailable.',
    'Service unavailable.',
    'Internal error encountered.',
    'Resource has been exhausted (e.g. check quota).',
    'Deadline expired before operation could complete.',
    'Deadline exceeded.',
})
REASONS = frozenset({
    'SERVICE_UNAVAILABLE', 'MODEL_OVERLOADED', 'BACKEND_ERROR',
    'RATE_LIMIT_EXCEEDED', 'RESOURCE_EXHAUSTED', 'QUOTA_EXCEEDED',
})
REQUEST_HEADERS = ('x-request-id', 'x-goog-request-id', 'x-google-request-id', 'request-id')
SAFE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z')


def sdk_version():
    try:
        return version('google-genai')
    except PackageNotFoundError:
        return None


def safe_error(exc, *, secret=''):
    """Read allowlisted scalar diagnostics only; never str(exc)/repr(exc)."""
    code = getattr(exc, 'code', None)
    if type(code) is not int or not 100 <= code <= 599:
        code = None
    details = getattr(exc, 'details', None)
    error = details.get('error', details) if isinstance(details, dict) else {}
    error = error if isinstance(error, dict) else {}
    status = error.get('status', getattr(exc, 'status', None))
    if not isinstance(status, str) or status not in STATUSES:
        status = None
    message = error.get('message', getattr(exc, 'message', None))
    allowed_message = message if isinstance(message, str) and message in MESSAGES else None
    reasons = set()
    rows = error.get('details')
    if isinstance(rows, list):
        for row in rows[:20]:
            if isinstance(row, dict) and row.get('@type') == 'type.googleapis.com/google.rpc.ErrorInfo':
                reason = row.get('reason')
                if isinstance(reason, str) and reason in REASONS:
                    reasons.add(reason)
    request_id = None
    headers = getattr(getattr(exc, 'response', None), 'headers', None)
    if hasattr(headers, 'get'):
        for name in REQUEST_HEADERS:
            value = headers.get(name)
            if isinstance(value, str) and SAFE_ID.fullmatch(value) and not (secret and secret in value):
                # Do not log strings resembling known API key or token formats.
                if not value.startswith(('AIza', 'ya29.', 'Bearer', 'sk-')):
                    request_id = value
                    break
    cls = type(exc).__name__
    return dict(exception_type=cls if SAFE_ID.fullmatch(cls) and not (secret and secret in cls) else 'UNKNOWN',
                http_status=code, provider_status=status,
                provider_message=allowed_message if not (secret and allowed_message and secret in allowed_message) else None,
                provider_message_omitted=bool(message) and (allowed_message is None or bool(secret and secret in allowed_message)),
                provider_error_reasons=sorted(reasons), provider_request_id=request_id)
