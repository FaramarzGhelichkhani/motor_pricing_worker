"""Opt-in mixed-cohort Gemini driver. Shadow only; no Bale transport.

Preparation is not authorization. Rebuild the originally ready scientific
scope (including non-selected members), reuse prepared prices, and compare
the exact canonical snapshot again under locks before any reservation/result.
Only this invocation's confirmed commit permits a network dispatch.
"""
from datetime import datetime, timezone
from copy import deepcopy
from uuid import UUID
import time

from . import (continuation_cohort as cohort, continuation_ledger as ledger,
               continuation_reference as ref, continuation_recovery as recovery,
               provider_budget as budget, provider_policy as policy)
from .continuation_state import ContinuationUnavailable as Error


def now_utc():
    return datetime.now(timezone.utc)


def blocked(reason):
    return dict(status='BLOCKED',reason=reason,mode='SHADOW',
                evaluation_authorized=False,delivery_authorized=False,fallback_authorized=False)


def _configuration_allowed():
    return (recovery.enabled()
            and recovery.enabled('WORKER_ENRICHMENT_ENABLED')
            and recovery.enabled('OPPORTUNITY_LLM_ENABLED')
            and recovery.enabled('OPPORTUNITY_LLM_PROVIDER_APPROVED')
            and not recovery.enabled('OPPORTUNITY_MATH_FALLBACK_ENABLED'))


def _prepared(db, context, expected=None):
    ledger.begin_write(db)
    try:
        row = dict(ledger._host(db,context.run_id,context.attempt_id))
        if (not context.valid or row['trigger_type'] != context.trigger_type
                or row['schedule_version'] != context.schedule_version):
            raise Error('EVALUATION_HOST_NOT_VERIFIED')
        metrics = row['metrics']
        if (budget.FIELD in metrics and expected is None):
            return row,None
        if expected is not None and metrics.get(budget.FIELD) != expected:
            raise Error('EVALUATION_RESERVATION_CHANGED')
        report = metrics.get(cohort.FIELD)
        if (not isinstance(report,dict) or report.get('version') != cohort.VERSION
                or report.get('status') != 'COMPLETE' or report.get('mode') != 'SHADOW'
                or any(report.get(k) is not False for k in
                       ('evaluation_authorized','delivery_authorized','fallback_authorized'))
                or metrics.get(recovery.RECOVERY_FIELD,{}).get('status') != 'COMPLETE'
                or 'opportunity' in metrics):
            raise Error('PREPARATION_NOT_VERIFIED')
        return row,report
    finally:
        db.rollback()


def _verify_states(snapshot, report, row, expected, now):
    tokens = report['science_tokens']
    original = {c['token'] for c in report['shortlist']}
    submitted = original if expected is None else set(expected['candidate_ids'].values())
    if not submitted.issubset(original):
        raise Error('PREPARATION_CANDIDATES_CHANGED')
    if (list(snapshot.frame['token']) != tokens or set(snapshot.states) != set(tokens)
            or snapshot.stopped or cohort.input_contract(snapshot.frame) != report['input_contract']
            or not submitted.issubset(tokens)):
        raise Error('MIXED_SCIENTIFIC_COHORT_CHANGED')
    for t,state in snapshot.states.items():
        reserved = expected is not None and t in submitted
        if (snapshot.origins[t] != report['origins'][t]
                or state.revision != report['member_revisions'][t]+int(reserved)):
            raise Error('PREPARATION_MEMBER_CHANGED')
        if t in submitted and (state.stage != 'RANKING'
                or state.status != ('RESERVED' if reserved else 'PENDING')
                or (reserved and state.evaluation_id != row['run_id'])
                or (not reserved and state.reason != 'SHORTLISTED')):
            raise Error('PREPARATION_MEMBER_NOT_READY')


def _verified(db, context, config, expected=None):
    from . import enrichment as en, runner as op, market as m, detector as d, reranker as llm
    row,report = _prepared(db,context,expected)
    if report is None:
        raise Error('EVALUATION_ALREADY_RECORDED')
    tokens = report['science_tokens']
    if (not isinstance(tokens,list) or not tokens or len(tokens)>recovery.MAX_MEMBERS
            or tokens != sorted(set(tokens)) or report['max_candidates'] != config.max_candidates
            or not 1 <= len(report['shortlist']) <= config.max_candidates):
        raise Error('PREPARATION_SCOPE_INVALID')
    now = now_utc()
    cutoff = ref.stamp(report['observation_cutoff'])
    m.begin_read(db)
    try:
        snapshot = cohort.load_snapshot(db,row,(),cutoff,exact_tokens=tokens)
    finally:
        db.rollback()
    _verify_states(snapshot,report,row,expected,now)
    bundle,publication = en._load_reference(now)
    _,evidence = cohort.scientific_inputs(snapshot,bundle)
    if cohort.science_hash(snapshot,evidence) != report['science_sha256']:
        raise Error('MIXED_SCIENTIFIC_INPUT_CHANGED')
    candidates,_,watch_hash = op._verified_candidates(snapshot.frame,{},snapshot.provenance,
        snapshot.extras,evidence,snapshot.health,bundle)
    if watch_hash != report['watchlist_hash']:
        raise Error('WATCHLIST_CHANGED')
    allowed = [c for c in candidates if c['token'] in report['remaining_models']]
    if {c['token'] for c in allowed} != set(report['remaining_models']):
        raise Error('PREPARATION_CANDIDATES_CHANGED')
    for c in allowed:
        t = c['token']
        proof = ref.digest(dict(science=evidence[t],health=snapshot.health[t],
                   extras={k:en._scalar(v) for k,v in snapshot.extras[t].items()}))
        if proof != report['evidence_hashes'][t]:
            raise Error('PREPARATION_MEMBER_EVIDENCE_CHANGED')
    frozen = ref.reference_metadata(bundle, publication, evaluation_day=row['operational_day'],
                                    cutoff=ref.stamp(report['reference']['evaluation_cutoff']), now=now)
    ref.require_same_frozen(report['reference'], frozen, now)
    selected = report['shortlist']
    by_token = {c['token']: c for c in allowed}
    for stored in selected:
        candidate = by_token.get(stored['token'])
        if not op.matches_recorded_candidate(candidate, stored):
            raise Error('SHORTLIST_CHANGED')
    if expected is None:
        m.begin_read(db)
        try:
            market = m.read_comparable_market(db,selected,row['run_id'],
                ref.stamp(frozen['evaluation_cutoff']),exclude_tokens=tuple(report['origins']))
        finally:
            db.rollback()
    else:
        market = expected['market_context']
    # A reservation may contain a strict subset of the original shortlist.
    # Retry/reply rechecks must reconstruct that exact immutable subset.
    scoped = report if expected is None else dict(report, shortlist=[
        c for c in report['shortlist'] if c['token'] in set(expected['candidate_ids'].values())])
    request,mapping = llm.build_request(scoped,snapshot.frame,snapshot.extras,market,config)
    if expected is not None and (ref.digest(request) != expected['input_sha256']
            or mapping != expected['candidate_ids'] or ref.digest(report) != expected['preparation_sha256']):
        raise Error('EVALUATION_REQUEST_CHANGED')
    bindings = [ledger.Binding(UUID(snapshot.origins[t]),t,snapshot.states[t],
                report['evidence_hashes'][t]) for t in mapping.values()]
    return row,report,snapshot,request,mapping,market,bindings,frozen


def _locked(db,context,verified,expected=None):
    """Lock and compare canonical evidence; prices stay as observed at preparation."""
    row,report,snapshot,_,_,_,_,frozen = verified
    current = ledger._host(db,context.run_id,context.attempt_id)
    if current['metrics'] != row['metrics']:
        raise Error('PREPARATION_HOST_CHANGED')
    now = now_utc()
    locked = cohort.load_snapshot(db,current,(),ref.stamp(report['observation_cutoff']),
                    lock=True,exact_tokens=report['science_tokens'])
    cohort.compare_snapshots(snapshot,locked)
    _verify_states(locked,report,row,expected,now)
    return current,frozen


def dispatch_deadline(marker, now):
    """Check durable original deadlines and provider day before dispatch."""
    ref.validate_metadata(marker['reference'],now)
    if (now.astimezone(budget.PACIFIC).date() !=
            ref.stamp(marker['attempts'][-1]['requested_at']).astimezone(budget.PACIFIC).date()
            or any(ref.stamp(o['first_seen_at']) > now for o in marker['origins'].values())
            or not any(now <= ref.stamp(o['expires_at']) for o in marker['origins'].values())):
        raise Error('DISPATCH_DEADLINE_EXPIRED')


def _preview(db,row,report,final,now):
    try:
        from .notification_shadow import mixed_opportunity_preview
        with db.begin_nested():
            return mixed_opportunity_preview(db,row,report,final,now=now)
    except Exception:
        return dict(status='UNAVAILABLE',delivery_authorized=False)


def run_shadow(db,context,*,config,transport,sleep=time.sleep):
    """Dispatch only newly committed reservations in this invocation."""
    from . import reranker as llm
    if not _configuration_allowed() or not isinstance(config,llm.Config) or not callable(transport):
        return blocked('CONTINUATION_PROVIDER_NOT_APPROVED')
    try:
        row,report = _prepared(db,context)
        if report is None:
            prior = row['metrics'].get(budget.FIELD)
            if isinstance(prior,dict) and prior.get('continuation_version') == ledger.VERSION and prior.get('status') in ('VALID','FAILED'):
                return prior
            return blocked('REQUEST_OUTCOME_UNKNOWN')
        if report.get('ranking_configuration_status') == 'UNAVAILABLE':
            return blocked('PROVIDER_CONFIGURATION_INVALID')
        if not report.get('shortlist') or config.max_per_run == 0:
            return dict(status='SKIPPED_EMPTY' if not report.get('shortlist') else 'SKIPPED_LIMIT',
                        delivery_authorized=False)
        verified = _verified(db,context,config)
        _,report,_,request,mapping,market,bindings,_ = verified
        ledger.begin_write(db)
        current,frozen = _locked(db,context,verified)
        reserve_at = now_utc()
        active = [b for b in bindings if b.state.first_seen_at <= reserve_at <= b.state.expires_at]
        if not active:
            db.rollback()
            return dict(status='SKIPPED_EMPTY',reason='SHORTLIST_EXPIRED',delivery_authorized=False)
        if len(active) != len(bindings):
            tokens = {b.token for b in active}
            scoped = dict(report, shortlist=[c for c in report['shortlist'] if c['token'] in tokens])
            request,mapping = llm.build_request(scoped,verified[2].frame,verified[2].extras,market,config)
            bindings = active
        marker = ledger.reserve(db,context.run_id,context.attempt_id,bindings,
                    request,mapping,frozen,config,reserve_at,extra_attempts=ledger.APPROVED_EXTRA_ATTEMPTS)
        marker.update(preparation_sha256=ref.digest(report),market_context=market,
                      report_evidence=llm.report_evidence(report,verified[2].extras,mapping))
        # Optional delivery metadata must never prevent Gemini evaluation.
        if recovery.enabled('OPPORTUNITY_SEND_ENABLED') and not recovery.enabled('OPPORTUNITY_SHADOW_MODE','true'):
            try:
                from .notification_live import delivery_intent
                intent = delivery_intent(context)
                if intent is not None:
                    marker['delivery_intent'] = intent
            except Exception:
                print('BALE: delivery intent unavailable; evaluation continues',flush=True)
        ledger._save(db,ledger._host(db,context.run_id,context.attempt_id),marker,now_utc())
        db.commit()  # uncertain ACK -> no transport, no automatic replay
        for _ in range(policy.MAX_ATTEMPTS):
            if db.in_transaction():
                raise Error('OPEN_TRANSACTION_BEFORE_TRANSPORT')
            try:
                dispatch_deadline(marker,now_utc())
            except Error:
                # The durable reservation is charged but was not dispatched.
                ledger.begin_write(db)
                outcome = dict(status='FAILED',reason='DISPATCH_DEADLINE_EXPIRED',decision=None,
                               usage_status='UNKNOWN',usage=dict(input_tokens=None,output_tokens=None))
                end = now_utc()
                final = ledger._complete(db,context.run_id,context.attempt_id,marker,outcome,
                    request,None,config,end,end,latency_seconds=0,retry=False)
                db.commit()
                return final
            from tasks.extraction_health import log_summary
            log_summary(f"CONTINUATION LLM REQUEST: candidates={len(mapping)} attempt={len(marker['attempts'])}")
            started = time.monotonic()
            try:
                reply = transport(deepcopy(request),marker['model'],config)
            except TimeoutError:
                reply = llm.Reply('TIMEOUT')
            except Exception:
                reply = llm.Reply('TRANSPORT_UNKNOWN')
            elapsed = time.monotonic()-started
            finished = now_utc()
            assessed = llm.assess(reply,request,config)
            reason = 'TIMEOUT' if elapsed > config.timeout_seconds else assessed['reason']
            n = sum(a['model']==marker['model'] for a in marker['attempts'])
            target = policy.next_model(marker['model'],config.model,config.reserve_model,reason,n)
            retry = target is not None and reason != 'TRANSPORT_UNKNOWN'
            if retry and target == marker['model']:
                sleep(policy.retry_delay(reason,n))
            # Do not accept a valid decision or reserve a retry with changed
            # canonical/scientific evidence. Still record completed usage.
            checked = None
            try:
                verified = _verified(db,context,config,expected=marker)
                ledger.begin_write(db)
                current,checked = _locked(db,context,verified,expected=marker)
            except Exception:
                db.rollback()
                ledger.begin_write(db)
                current = ledger._host(db,context.run_id,context.attempt_id)
                retry = False
            final = ledger.complete_reply(db,context.run_id,context.attempt_id,marker,
                    reply,request,checked,config,finished,now_utc(),latency_seconds=elapsed,retry=retry)
            if final['status'] != 'REQUEST_RESERVED':
                if final['status'] == 'VALID':
                    final['notification_preview'] = _preview(db,current,report,final,now_utc())
                    # No queue/network under the scientific transaction. A new
                    # notification authorization is sealed only on this valid reply.
                    if checked is not None and final.get('delivery_intent') is not None:
                        try:
                            from .notification_live import seal_delivery
                            seal_delivery(final, context, verified[2])
                        except Exception:
                            final.pop('delivery_ready',None)
                            print('BALE: delivery evidence unavailable', flush=True)
                    ledger._save(db,ledger._host(db,context.run_id,context.attempt_id),final,now_utc())
                db.commit()
                return final
            db.commit()  # a subsequent reservation also requires confirmed ACK
            marker = final
        return blocked('REQUEST_OUTCOME_UNKNOWN')
    except Exception:
        db.rollback()
        # Never resume a rediscovered reservation or log provider payloads.
        return blocked('CONTINUATION_EVALUATION_NOT_CONFIRMED')


def run_configured_shadow(db,context):
    from . import reranker as llm
    if not _configuration_allowed():
        return blocked('CONTINUATION_PROVIDER_NOT_APPROVED')
    try:
        from core.config import GEMINI_API_KEY,MODEL_NAME
        from .gemini_adapter import make_transport
        config = llm.Config.from_env()
        if not GEMINI_API_KEY or MODEL_NAME in (config.model,config.reserve_model):
            return blocked('PROVIDER_CONFIGURATION_INVALID')
        return run_shadow(db,context,config=config,transport=make_transport(GEMINI_API_KEY))
    except Exception:
        db.rollback()
        return blocked('PROVIDER_CONFIGURATION_INVALID')
