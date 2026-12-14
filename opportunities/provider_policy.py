"""Bounded provider-access retry policy. No I/O or scientific decisions."""
PRIMARY_ATTEMPTS = 3
RESERVE_ATTEMPTS = 2
MAX_ATTEMPTS = PRIMARY_ATTEMPTS + RESERVE_ATTEMPTS
LEGACY_POLICY_VERSION = 'primary-three-v1'
POLICY_VERSION = 'primary-three-reserve-two-v2'
ACCESS_FAILURES = frozenset({
    'REQUEST_DAILY_QUOTA', 'REQUEST_MINUTE_QUOTA', 'TOKEN_QUOTA_EXCEEDED',
    'RATE_LIMIT', 'TIMEOUT', 'UNAVAILABLE', 'HIGH_DEMAND',
    'FORBIDDEN', 'INVALID_API_KEY', 'UNAUTHENTICATED', 'BAD_REQUEST',
    'MODEL_NOT_FOUND', 'INTERNAL_SERVER_ERROR', 'BAD_GATEWAY', 'GATEWAY_TIMEOUT',
    'CONNECTION_ERROR', 'PROXY_ERROR', 'TRANSPORT_UNKNOWN',
})


def next_model(current, primary, reserve, reason, attempts):
    """attempts is the count for the current model, not the batch total."""
    if reason not in ACCESS_FAILURES:
        return None
    if current == primary:
        if reason == 'REQUEST_DAILY_QUOTA' or attempts >= PRIMARY_ATTEMPTS:
            return reserve
        return primary
    if current == reserve and reason != 'REQUEST_DAILY_QUOTA' and attempts < RESERVE_ATTEMPTS:
        return reserve
    return None


def retry_delay(reason, attempts):
    if reason in ('REQUEST_MINUTE_QUOTA', 'TOKEN_QUOTA_EXCEEDED', 'RATE_LIMIT'):
        return 61
    return min(4, 2 * attempts)


def valid_attempt_order(models, primary, reserve, *, policy=POLICY_VERSION):
    """Validate persisted model roles; old 3+1 and new 3+2 are distinct."""
    if (not models or not isinstance(primary, str) or not isinstance(reserve, str)
            or primary == reserve or policy not in (POLICY_VERSION, LEGACY_POLICY_VERSION)):
        return False
    reserve_limit = 1 if policy == LEGACY_POLICY_VERSION else RESERVE_ATTEMPTS
    n_primary = models.count(primary)
    n_reserve = models.count(reserve)
    return (n_primary <= PRIMARY_ATTEMPTS and n_reserve <= reserve_limit
            and models == [primary]*n_primary + [reserve]*n_reserve)
