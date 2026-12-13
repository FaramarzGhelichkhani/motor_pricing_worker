"""Small Gemini Developer API adapter; no keys, calls or imports at module load."""
import json
import os

from . import reranker as llm


def quota_error(exc, model):
    """Only structured, model-specific free-tier request-count rejection."""
    if getattr(exc, 'code', None) != 429:
        return 'UNAVAILABLE' if getattr(exc, 'code', None) in (500, 502, 503, 504) else 'TRANSPORT_UNKNOWN'
    body = getattr(exc, 'details', None)
    if not isinstance(body, dict):
        return 'RATE_LIMIT'
    error = body.get('error', body)
    if not isinstance(error, dict) or error.get('status') != 'RESOURCE_EXHAUSTED':
        return 'RATE_LIMIT'
    details = error.get('details', [])
    if not isinstance(details, list):
        return 'RATE_LIMIT'
    ids = set()
    for detail in details:
        if not isinstance(detail, dict) or detail.get('@type') not in (
                'type.googleapis.com/google.rpc.QuotaFailure', 'QuotaFailure'):
            continue
        violations = detail.get('violations', [])
        if not isinstance(violations, list):
            continue
        for v in violations:
            if not isinstance(v, dict):
                continue
            dimensions = v.get('quotaDimensions', {})
            if (not isinstance(dimensions, dict) or dimensions.get('model') not in (model, 'models/'+model)
                    or v.get('quotaMetric') not in ('generate_content_free_tier_requests',
                        'generativelanguage.googleapis.com/generate_content_free_tier_requests')):
                continue
            qid = v.get('quotaId')
            if isinstance(qid, str):
                ids.add(qid)
    if 'GenerateRequestsPerDayPerProjectPerModel-FreeTier' in ids:
        return 'REQUEST_DAILY_QUOTA'
    if 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier' in ids:
        return 'REQUEST_MINUTE_QUOTA'
    return 'RATE_LIMIT'


def _usage(response):
    meta = getattr(response, 'usage_metadata', None)
    prompt = getattr(meta, 'prompt_token_count', None)
    total = getattr(meta, 'total_token_count', None)
    prompt = prompt if type(prompt) is int and prompt >= 0 else None
    # Include hidden thinking tokens, not just returned JSON tokens.
    output = total-prompt if prompt is not None and type(total) is int and total >= prompt else None
    return prompt, output


def make_transport(api_key):
    """Same Developer API project, no key rotation. SDK retry explicitly off."""
    def transport(request, model, config):
        from google import genai
        from google.genai import types, errors
        import httpx
        if model not in (config.model, config.reserve_model):
            return llm.Reply('TRANSPORT_UNKNOWN')
        try:
            options = types.HttpOptions(
                api_version='v1beta', base_url='https://generativelanguage.googleapis.com',
                timeout=config.timeout_seconds*1000,
                retry_options=types.HttpRetryOptions(attempts=1),
                client_args={'follow_redirects': False})
            with genai.Client(api_key=api_key, vertexai=False, http_options=options) as client:
                response = client.models.generate_content(
                    model=model,
                    contents=json.dumps({k: v for k, v in request.items() if k != 'instruction'},
                                        ensure_ascii=False, allow_nan=False),
                    config=types.GenerateContentConfig(
                        system_instruction=request['instruction'],
                        response_mime_type='application/json',
                        response_json_schema=llm.RankingResult.model_json_schema(),
                        candidate_count=1, max_output_tokens=config.output_tokens,
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)))
                usage = _usage(response)
                candidates = response.candidates or []
                if len(candidates) != 1:
                    return llm.Reply('REFUSED', None, *usage)
                finish = getattr(candidates[0], 'finish_reason', None)
                finish = getattr(finish, 'value', finish)
                if finish != 'STOP':
                    return llm.Reply('TRUNCATED' if finish == 'MAX_TOKENS' else 'REFUSED', None, *usage)
                return llm.Reply('OK', response.text, *usage)
        except (TimeoutError, httpx.TimeoutException):
            return llm.Reply('TIMEOUT')
        except errors.APIError as exc:
            return llm.Reply(quota_error(exc, model))
        except Exception:
            return llm.Reply('TRANSPORT_UNKNOWN')
    return transport


def run_configured_shadow(db, context):
    from . import llm_tracking as tr, runner as op
    # Development approval is not permission to call a live API. Explicitly
    # assert an approved non-billed project before enabling real Shadow calls.
    if not op._enabled('OPPORTUNITY_LLM_PROVIDER_APPROVED'):
        return tr._blocked('PROVIDER_NOT_APPROVED')
    try:
        config = llm.Config.from_env()
        from core.config import GEMINI_API_KEY, MODEL_NAME
        if not GEMINI_API_KEY or MODEL_NAME in (config.model, config.reserve_model):
            return tr._blocked('PROVIDER_CONFIGURATION_INVALID')
        return tr.run_shadow_reranking(db, context, config=config, transport=make_transport(GEMINI_API_KEY))
    except (ValueError, llm.RerankUnavailable):
        return tr._blocked('PROVIDER_CONFIGURATION_INVALID')
