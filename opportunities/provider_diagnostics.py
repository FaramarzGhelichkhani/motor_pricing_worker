"""Bounded provider diagnostics; never serialize raw exceptions or headers."""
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
    'This model is currently experiencing high demand.',
    'This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.',
    'API key not valid. Please pass a valid API key.',
    'The caller does not have permission.',
})
REASONS = frozenset({
    'SERVICE_UNAVAILABLE', 'MODEL_OVERLOADED', 'BACKEND_ERROR',
    'RATE_LIMIT_EXCEEDED', 'RESOURCE_EXHAUSTED', 'QUOTA_EXCEEDED',
    'API_KEY_INVALID', 'API_KEY_SERVICE_BLOCKED', 'API_KEY_HTTP_REFERRER_BLOCKED',
})
REQUEST_HEADERS = ('x-request-id', 'x-goog-request-id', 'x-google-request-id', 'request-id')
SAFE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z')


def sdk_version():
    try:
        return version('google-genai')
    except PackageNotFoundError:
        return None


def error_body(exc):
    details = getattr(exc, 'details', None)
    if isinstance(details, dict):
        body = details.get('error', details)
        return body if isinstance(body, dict) else {}
    if isinstance(details, list):
        return dict(status=getattr(exc, 'status', None), details=details,
                    message=getattr(exc, 'message', None))
    return {}


def structured_quota(exc, model):
    if getattr(exc, 'code', None) != 429:
        return None
    body = error_body(exc)
    if not isinstance(model, str) or body.get('status') != 'RESOURCE_EXHAUSTED' or not isinstance(body.get('details'), list):
        return 'RATE_LIMIT'
    ids, token_ids = set(), set()
    for detail in body['details']:
        if not isinstance(detail, dict) or detail.get('@type') not in (
                'type.googleapis.com/google.rpc.QuotaFailure', 'QuotaFailure'):
            continue
        violations = detail.get('violations')
        if not isinstance(violations, list):
            continue
        for item in violations:
            if not isinstance(item, dict):
                continue
            dims = item.get('quotaDimensions')
            if not isinstance(dims, dict) or dims.get('model') not in (model, 'models/'+model):
                continue
            qid, metric = item.get('quotaId'), item.get('quotaMetric')
            if not isinstance(qid, str) or not isinstance(metric, str):
                continue
            if metric in ('generate_content_free_tier_requests',
                          'generativelanguage.googleapis.com/generate_content_free_tier_requests'):
                ids.add(qid)
            if metric in ('generate_content_free_tier_input_token_count',
                          'generativelanguage.googleapis.com/generate_content_free_tier_input_token_count',
                          'generate_content_free_tier_input_tokens',
                          'generativelanguage.googleapis.com/generate_content_free_tier_input_tokens'):
                token_ids.add(qid)
    if 'GenerateRequestsPerDayPerProjectPerModel-FreeTier' in ids:
        return 'REQUEST_DAILY_QUOTA'
    if 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier' in ids:
        return 'REQUEST_MINUTE_QUOTA'
    if 'GenerateContentInputTokensPerModelPerMinute-FreeTier' in token_ids:
        return 'TOKEN_QUOTA_EXCEEDED'
    return 'RATE_LIMIT'


def classify_api_error(exc, model):
    quota = structured_quota(exc, model)
    if quota:
        return quota
    body = error_body(exc)
    code = getattr(exc, 'code', None)
    if type(code) is not int:
        return 'TRANSPORT_UNKNOWN'
    message = body.get('message', getattr(exc, 'message', None))
    normalized = message.lower() if isinstance(message, str) else ''
    details = body.get('details')
    reasons = {d.get('reason') for d in details if isinstance(d, dict)
               and d.get('@type') == 'type.googleapis.com/google.rpc.ErrorInfo'
               and isinstance(d.get('reason'), str)} if isinstance(details, list) else set()
    if code in (400, 401, 403) and ('API_KEY_INVALID' in reasons or
            'api key not valid' in normalized or 'invalid api key' in normalized):
        return 'INVALID_API_KEY'
    if code == 503 and ('high demand' in normalized or 'model is overloaded' in normalized
                        or 'MODEL_OVERLOADED' in reasons):
        return 'HIGH_DEMAND'
    return {400:'BAD_REQUEST', 401:'UNAUTHENTICATED', 403:'FORBIDDEN',
            404:'MODEL_NOT_FOUND', 408:'TIMEOUT', 500:'INTERNAL_SERVER_ERROR',
            502:'BAD_GATEWAY', 503:'UNAVAILABLE', 504:'GATEWAY_TIMEOUT'}.get(code, 'TRANSPORT_UNKNOWN')


def diagnostic_code(status):
    return {'UNAVAILABLE':'SERVICE_UNAVAILABLE', 'REQUEST_DAILY_QUOTA':'DAILY_QUOTA_EXCEEDED',
            'REQUEST_MINUTE_QUOTA':'MINUTE_QUOTA_EXCEEDED', 'TRUNCATED':'OUTPUT_TOKEN_LIMIT',
            'TRANSPORT_UNKNOWN':'UNKNOWN_ERROR'}.get(status, status)


def safe_error(exc, *, secret='', model=None, status=None):
    """Read allowlisted scalar diagnostics only; never str(exc)/repr(exc)."""
    code = getattr(exc, 'code', None)
    if type(code) is not int or not 100 <= code <= 599:
        code = None
    error = error_body(exc)
    classified = status or classify_api_error(exc, model)
    provider_status = error.get('status', getattr(exc, 'status', None))
    if not isinstance(provider_status, str) or provider_status not in STATUSES:
        provider_status = None
    message = error.get('message', getattr(exc, 'message', None))
    allowed_message = message if isinstance(message, str) and message in MESSAGES else None
    # Retain only the known provider phrase, not surrounding arbitrary text.
    if allowed_message is None and isinstance(message, str):
        for phrase in sorted(MESSAGES, key=len, reverse=True):
            if phrase.lower() in message.lower():
                allowed_message = phrase
                break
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
                http_status=code, provider_status=provider_status,
                diagnostic_code=diagnostic_code(classified),
                provider_message=allowed_message if not (secret and allowed_message and secret in allowed_message) else None,
                provider_message_omitted=bool(message) and (allowed_message != message or bool(secret and allowed_message and secret in allowed_message)),
                provider_error_reasons=sorted(reasons), provider_request_id=request_id)
