"""Bale Bot API transport. No import-time I/O, automatic retry or logging."""
from dataclasses import dataclass
import time

import requests

MAX_TEXT = 4096


def text_units(value):
    return len(value.encode('utf-16-le')) // 2


@dataclass(frozen=True)
class DeliveryResult:
    status: str
    message_id: str | None = None
    retryable: bool = False
    retry_after: int | None = None
    error_code: str | None = None
    latency_ms: int | None = None


class BaleClient:
    def __init__(self, token, *, connect_timeout=5, read_timeout=15, post=None):
        if not isinstance(token, str) or not token or any(c.isspace() or c in '/?#' for c in token):
            raise ValueError('BALE_TOKEN_INVALID')
        if not 0 < connect_timeout <= 10 or not 0 < read_timeout <= 30:
            raise ValueError('BALE_TIMEOUT_INVALID')
        self._base = f'https://tapi.bale.ai/bot{token}/'
        self._url = self._base + 'sendMessage'
        self._timeout = (connect_timeout, read_timeout)
        self._post = post if post is not None else requests.post

    def verify_group(self, chat_id):
        """Read-only destination binding; no message or secret logging."""
        if not isinstance(chat_id, str) or not chat_id.removeprefix('-').isascii() or not chat_id.removeprefix('-').isdigit():
            return False
        try:
            response = self._post(self._base + 'getChat', json={'chat_id': chat_id},
                                  timeout=self._timeout, allow_redirects=False)
            body = response.json()
            chat = body.get('result') if isinstance(body, dict) else None
            return bool(200 <= response.status_code < 300 and body.get('ok') is True
                        and isinstance(chat, dict) and str(chat.get('id')) == chat_id
                        and chat.get('type') in ('group', 'supergroup'))
        except Exception:
            return False

    def send_message(self, chat_id, text):
        if not isinstance(chat_id, str) or not chat_id or not chat_id.removeprefix('-').isascii() or not chat_id.removeprefix('-').isdigit():
            return DeliveryResult('FAILED', error_code='DESTINATION_INVALID')
        if not isinstance(text, str) or not 1 <= text_units(text) <= MAX_TEXT:
            return DeliveryResult('FAILED', error_code='PAYLOAD_INVALID')
        started = time.monotonic()

        def result(status, **kw):
            return DeliveryResult(status, latency_ms=int(1000 * (time.monotonic()-started)), **kw)

        try:
            response = self._post(self._url, json={'chat_id': chat_id, 'text': text},
                                  timeout=self._timeout, allow_redirects=False)
            body = response.json()
            code = response.status_code
        except Exception:
            return result('UNKNOWN', error_code='TRANSPORT_UNKNOWN')
        if not isinstance(body, dict):
            return result('UNKNOWN', error_code='RESPONSE_INVALID')
        if 200 <= code < 300 and body.get('ok') is True:
            message = body.get('result')
            mid = message.get('message_id') if isinstance(message, dict) else None
            if type(mid) is int and mid > 0:
                return result('SENT', message_id=str(mid))
            return result('UNKNOWN', error_code='MESSAGE_ID_UNVERIFIED')
        # Retry ONLY an explicit matching provider refusal, not a bare HTTP 429.
        if body.get('ok') is False and type(body.get('error_code')) is int and body['error_code'] == code:
            if code == 429:
                params = body.get('parameters')
                delay = params.get('retry_after') if isinstance(params, dict) else None
                if type(delay) is int and 1 <= delay <= 300:
                    return result('FAILED', retryable=True, retry_after=delay, error_code='RATE_LIMIT')
                return result('FAILED', error_code='RATE_LIMIT_NO_RETRY_AFTER')
            if code in (400, 401, 403, 404):
                return result('FAILED', error_code=f'PROVIDER_{code}')
        return result('UNKNOWN', error_code='RESPONSE_UNCONFIRMED')
