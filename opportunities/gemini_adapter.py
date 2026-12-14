"""Small Gemini Developer API adapter; no keys, calls or imports at module load."""
import json
import os

from . import reranker as llm
from .provider_diagnostics import classify_api_error, safe_error


def quota_error(exc, model):
    """Structured quota evidence and distinct provider access errors."""
    return classify_api_error(exc, model)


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
    def failure(exc, status, model):
        try:
            diagnostics = safe_error(exc, secret=api_key, model=model, status=status)
        except Exception:
            diagnostics = None
        return llm.Reply(status, diagnostics=diagnostics)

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
        except (TimeoutError, httpx.TimeoutException) as exc:
            return failure(exc, 'TIMEOUT', model)
        except errors.APIError as exc:
            try:
                status = quota_error(exc, model)
            except Exception:
                status = 'TRANSPORT_UNKNOWN'
            return failure(exc, status, model)
        except httpx.ProxyError as exc:
            return failure(exc, 'PROXY_ERROR', model)
        except httpx.NetworkError as exc:
            return failure(exc, 'CONNECTION_ERROR', model)
        except Exception as exc:
            return failure(exc, 'TRANSPORT_UNKNOWN', model)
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
