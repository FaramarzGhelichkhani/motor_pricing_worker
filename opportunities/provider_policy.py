"""Bounded provider-access retry policy. No I/O or scientific decisions."""
PRIMARY_ATTEMPTS = 3
MAX_ATTEMPTS = PRIMARY_ATTEMPTS + 1
POLICY_VERSION = 'primary-three-v1'
ACCESS_FAILURES = frozenset({
    'REQUEST_DAILY_QUOTA', 'REQUEST_MINUTE_QUOTA', 'TOKEN_QUOTA_EXCEEDED',
    'RATE_LIMIT', 'TIMEOUT', 'UNAVAILABLE', 'HIGH_DEMAND',
    'FORBIDDEN', 'INVALID_API_KEY', 'UNAUTHENTICATED', 'BAD_REQUEST',
    'MODEL_NOT_FOUND', 'INTERNAL_SERVER_ERROR', 'BAD_GATEWAY', 'GATEWAY_TIMEOUT',
    'CONNECTION_ERROR', 'PROXY_ERROR', 'TRANSPORT_UNKNOWN',
})


def next_model(current, primary, reserve, reason, attempts):
    if current != primary or reason not in ACCESS_FAILURES:
        return None
    if reason == 'REQUEST_DAILY_QUOTA' or attempts >= PRIMARY_ATTEMPTS:
        return reserve
    return primary


def retry_delay(reason, attempts):
    if reason in ('REQUEST_MINUTE_QUOTA', 'TOKEN_QUOTA_EXCEEDED', 'RATE_LIMIT'):
        return 61
    return min(4, 2 * attempts)


def valid_attempt_order(models, approved):
    """Read both historical v2 (1+1) and bounded new (3+1) reservations."""
    if not models or len(models) > MAX_ATTEMPTS or any(not isinstance(m, str) or m not in approved for m in models):
        return False
    first = models[0]
    n = 0
    while n < len(models) and models[n] == first:
        n += 1
    return n <= PRIMARY_ATTEMPTS and (n == len(models) or n == len(models)-1)
