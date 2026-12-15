"""Opt-in mixed-cohort Gemini driver. Shadow only; no Bale transport.

Preparation is not authorization. Rebuild the originally ready scientific
scope (including non-selected members), reuse prepared prices, and compare
the exact canonical snapshot again under locks before any reservation/result.
Only this invocation's confirmed commit permits a network dispatch.
"""
from datetime import datetime, timezone
from copy import deepcopy
from uuid import UUID
import os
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
            and recovery.enabled('OPPORTUNITY_LLM_PROVIDER_APPROVED'))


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


def _verified_science(db, context, config, expected=None, *, prepared=None):
    from . import enrichment as en, runner as op, market as m
    row,report = prepared if prepared is not None else _prepared(db,context,expected)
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
    return row,report,snapshot,frozen


def _verified(db, context, config, expected=None):
    from . import market as m, reranker as llm
    row,report,snapshot,frozen = _verified_science(db,context,config,expected)
    selected = report['shortlist']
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


def _fallback_ids(report, mapping):
    """Use mathematical shortlist order; only its strictly reliable cells."""
    by_token = {token:cid for cid,token in mapping.items()}
    return [by_token[c['token']] for c in report['shortlist']
            if c['token'] in by_token and c.get('economics',{}).get('strict') is True
            and c['economics'].get('paths')]


def _capture_intent(result, context):
    if recovery.enabled('OPPORTUNITY_SEND_ENABLED') and not recovery.enabled('OPPORTUNITY_SHADOW_MODE','true'):
        try:
            from .notification_live import delivery_intent
            intent = delivery_intent(context)
            if intent is not None:
                result['delivery_intent'] = intent
        except Exception:
            print('BALE: delivery intent unavailable; evaluation continues',flush=True)


def _notification(db, current, report, final, context, snapshot):
    if final['status'] != 'VALID' and not final.get('fallback_ids'):
        return
    final['notification_preview'] = _preview(db,current,report,final,now_utc())
    if snapshot is not None and final.get('delivery_intent') is not None:
        try:
            from .notification_live import seal_delivery
            seal_delivery(final,context,snapshot)
        except Exception:
            final.pop('delivery_ready',None)
            print('BALE: delivery evidence unavailable',flush=True)


def _recheck(db, context, marker, verified, watchlist):
    """Recheck exact inputs and reference, not the deterministic science again."""
    from . import enrichment as en
    try:
        row,report,before = verified[:3]
        now = now_utc()
        if os.getenv('OPPORTUNITY_WATCHLIST','[]') != watchlist:
            raise Error('WATCHLIST_CHANGED')
        bundle,publication = en._load_reference(now)
        checked = ref.reference_metadata(bundle,publication,evaluation_day=row['operational_day'],
            cutoff=ref.stamp(marker['reference']['evaluation_cutoff']),now=now)
        del bundle
        ref.require_same_frozen(marker['reference'],checked,now)
        ledger.begin_write(db)
        current = ledger._host(db,context.run_id,context.attempt_id)
        if (not context.valid or current['trigger_type'] != context.trigger_type
                or current['schedule_version'] != context.schedule_version
                or current['metrics'].get(budget.FIELD) != marker
                or ref.digest(current['metrics'].get(cohort.FIELD)) != marker['preparation_sha256']):
            raise Error('EVALUATION_RESERVATION_CHANGED')
        snapshot = cohort.load_snapshot(db,current,(),ref.stamp(report['observation_cutoff']),
            lock=True,exact_tokens=report['science_tokens'])
        cohort.compare_inputs(before,snapshot)
        _verify_states(snapshot,report,current,marker,now_utc())
        return current,checked,snapshot
    except Exception:
        db.rollback()
        ledger.begin_write(db)
        return ledger._host(db,context.run_id,context.attempt_id),None,None


def _math_without_request(db, context, reason):
    """Same-run math result when no provider request could be reserved."""
    from . import reranker as llm
    if not recovery.enabled() or not recovery.enabled('WORKER_ENRICHMENT_ENABLED'):
        return blocked('CONTINUATION_PROVIDER_NOT_APPROVED')
    try:
        row,report = _prepared(db,context)
        if report is None:
            prior = row['metrics'].get(budget.FIELD)
            if isinstance(prior,dict) and prior.get('continuation_version') == ledger.VERSION and prior.get('status') in ('VALID','FAILED','SKIPPED_PROVIDER'):
                return prior
            return blocked('REQUEST_OUTCOME_UNKNOWN')
        config,_ = cohort._ranking_config()
        if not report.get('shortlist') or config.max_per_run == 0:
            return dict(status='SKIPPED_EMPTY' if not report.get('shortlist') else 'SKIPPED_LIMIT',
                        delivery_authorized=False)
        row,report,snapshot,frozen = _verified_science(db,context,config,prepared=(row,report))
        ledger.begin_write(db)
        current,_ = _locked(db,context,(row,report,snapshot,None,None,None,None,frozen))
        now = now_utc()
        eligible = [c['token'] for c in report['shortlist']
                    if snapshot.states[c['token']].first_seen_at <= now <= snapshot.states[c['token']].expires_at
                    and c['economics']['strict'] is True and c['economics']['paths']]
        if not eligible:
            db.rollback()
            return dict(status='SKIPPED_EMPTY',reason='NO_STRICT_MATH_CANDIDATES',delivery_authorized=False)
        mapping = {f'c{i:02d}':token for i,token in enumerate(eligible,1)}
        bindings = [ledger.Binding(UUID(snapshot.origins[t]),t,snapshot.states[t],
                    report['evidence_hashes'][t]) for t in eligible]
        final = dict(version=budget.LEDGER_VERSION,continuation_version=ledger.VERSION,
            evaluation_id=str(row['run_id']),mode='SHADOW',status='SKIPPED_PROVIDER',reason=reason,
            evaluation_authorized=False,delivery_authorized=False,fallback_authorized=False,
            attempts=[],decision=None,model=None,max_per_run=config.max_per_run,
            candidate_ids=mapping,fallback_ids=list(mapping),preparation_sha256=ref.digest(report),
            origins={b.token:dict(source_run_id=str(b.source_run_id),
                     first_seen_at=b.state.first_seen_at.isoformat(),expires_at=b.state.expires_at.isoformat(),
                     member_revision=b.state.revision) for b in bindings},
            report_evidence=llm.report_evidence(report,snapshot.extras,mapping),
            market_context={},finished_at=now.isoformat())
        _capture_intent(final,context)
        _notification(db,current,report,final,context,snapshot)
        ledger.finish_math(db,current,bindings,final,now)
        db.commit()
        return final
    except Exception:
        db.rollback()
        return blocked('MATH_FALLBACK_NOT_CONFIRMED')


def run_shadow(db,context,*,config,transport,sleep=time.sleep):
    """Dispatch only newly committed reservations in this invocation."""
    from . import reranker as llm
    if not _configuration_allowed() or not isinstance(config,llm.Config) or not callable(transport):
        return blocked('CONTINUATION_PROVIDER_NOT_APPROVED')
    try:
        row,report = _prepared(db,context)
        if report is None:
            prior = row['metrics'].get(budget.FIELD)
            if isinstance(prior,dict) and prior.get('continuation_version') == ledger.VERSION and prior.get('status') in ('VALID','FAILED','SKIPPED_PROVIDER'):
                return prior
            return blocked('REQUEST_OUTCOME_UNKNOWN')
        if report.get('ranking_configuration_status') == 'UNAVAILABLE':
            return _math_without_request(db,context,'PROVIDER_CONFIGURATION_INVALID')
        if not report.get('shortlist') or config.max_per_run == 0:
            return dict(status='SKIPPED_EMPTY' if not report.get('shortlist') else 'SKIPPED_LIMIT',
                        delivery_authorized=False)
        watchlist = os.getenv('OPPORTUNITY_WATCHLIST','[]')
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
        _capture_intent(marker,context)
        ledger._save(db,ledger._host(db,context.run_id,context.attempt_id),marker,now_utc())
        db.commit()  # uncertain ACK -> no transport, no automatic replay
        for _ in range(policy.MAX_ATTEMPTS):
            if db.in_transaction():
                raise Error('OPEN_TRANSACTION_BEFORE_TRANSPORT')
            try:
                dispatch_deadline(marker,now_utc())
            except Error:
                # The durable reservation is charged but was not dispatched.
                current,checked,snapshot = _recheck(db,context,marker,verified,watchlist)
                outcome = dict(status='FAILED',reason='DISPATCH_DEADLINE_EXPIRED',decision=None,
                               usage_status='UNKNOWN',usage=dict(input_tokens=None,output_tokens=None))
                end = now_utc()
                final = ledger._complete(db,context.run_id,context.attempt_id,marker,outcome,
                    request,checked,config,end,end,latency_seconds=0,retry=False,
                    fallback_ids=_fallback_ids(report,mapping) if checked is not None else ())
                _notification(db,current,report,final,context,snapshot)
                if final.get('fallback_ids'):
                    ledger._save(db,ledger._host(db,context.run_id,context.attempt_id),final,end)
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
            current,checked,snapshot = _recheck(db,context,marker,verified,watchlist)
            final = ledger.complete_reply(db,context.run_id,context.attempt_id,marker,
                    reply,request,checked,config,finished,now_utc(),latency_seconds=elapsed,
                    retry=retry and checked is not None,
                    fallback_ids=_fallback_ids(report,mapping) if checked is not None else ())
            if final['status'] != 'REQUEST_RESERVED':
                if final['status'] == 'VALID' or final.get('fallback_ids'):
                    _notification(db,current,report,final,context,snapshot)
                    ledger._save(db,ledger._host(db,context.run_id,context.attempt_id),final,now_utc())
                db.commit()
                return final
            db.commit()  # a subsequent reservation also requires confirmed ACK
            marker = final
            del snapshot
        return blocked('REQUEST_OUTCOME_UNKNOWN')
    except (llm.RerankUnavailable,budget.QuotaUnavailable) as exc:
        db.rollback()
        return _math_without_request(db,context,'PROVIDER_REQUEST_UNAVAILABLE')
    except Error as exc:
        db.rollback()
        if str(exc) == 'EVALUATION_BUDGET_EXHAUSTED':
            return _math_without_request(db,context,'EVALUATION_BUDGET_EXHAUSTED')
        return blocked('CONTINUATION_EVALUATION_NOT_CONFIRMED')
    except Exception:
        db.rollback()
        # Never resume a rediscovered reservation or log provider payloads.
        return blocked('CONTINUATION_EVALUATION_NOT_CONFIRMED')


def run_configured_shadow(db,context):
    from . import reranker as llm
    if not _configuration_allowed():
        return _math_without_request(db,context,'CONTINUATION_PROVIDER_NOT_APPROVED')
    try:
        from core.config import GEMINI_API_KEY,MODEL_NAME
        from .gemini_adapter import make_transport
        config = llm.Config.from_env()
        if not GEMINI_API_KEY or MODEL_NAME in (config.model,config.reserve_model):
            return _math_without_request(db,context,'PROVIDER_CONFIGURATION_INVALID')
        transport = make_transport(GEMINI_API_KEY)
    except Exception:
        db.rollback()
        return _math_without_request(db,context,'PROVIDER_CONFIGURATION_INVALID')
    return run_shadow(db,context,config=config,transport=transport)
