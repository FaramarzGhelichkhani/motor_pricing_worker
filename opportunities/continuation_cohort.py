"""Stages 5/6 preparation: one mixed cohort, original scientific functions.

No ranking dispatch or delivery. Stage 7 must revalidate this preparation and
reserve the shared ledger. Preserve the actual source Run's canonical status.
"""
from datetime import datetime, timezone, timedelta
from collections import Counter
from dataclasses import dataclass
import json
import os
import pandas as pd
from sqlalchemy import select, update, inspect, literal
from core.operational_models import cycle_runs as runs, cycle_members as members
from . import continuation_recovery as recovery, continuation_ledger as ledger
from .continuation_members import M, read_state, advance, _stamp
from .continuation_state import OPEN, ContinuationUnavailable as Error
from .continuation_reference import digest, stamp, validate_metadata, reference_metadata, REF_FIELDS

FIELD = 'continuation_preparation'
VERSION = 'mixed-cohort-preparation-v2'
CRITICAL_SIGNALS = {'price_source', 'brand_model_raw', 'production_year', 'title', 'extraction_errors'}


@dataclass
class Snapshot:
    states: dict
    origins: dict
    frame: pd.DataFrame
    extras: dict
    health: dict
    provenance: tuple
    stopped: dict


def load_snapshot(db, host, old_tokens, now, *, lock=False, exact_tokens=None):
    """One canonical SELECT, not concatenated per-Run frames (dtype drift)."""
    from core.models import ProcessedListing
    from . import enrichment as en, runner as op
    scope = (M.c.run_id == host['run_id']) | M.c.token.in_(tuple(old_tokens))
    if exact_tokens is None:
        stmt = select(M).where(scope, M.c.opportunity_status.in_(tuple(sorted(OPEN))),
            M.c.first_seen_at <= now, M.c.opportunity_updated_at <= now,
            M.c.opportunity_expires_at >= now)
    else:
        # Exact originally ready scope, including finalized non-shortlisted
        # and currently reserved members. Reading is not replay authorization.
        if len(exact_tokens) > recovery.MAX_MEMBERS or len(set(exact_tokens)) != len(exact_tokens):
            raise Error('MIXED_CANONICAL_COHORT_INVALID')
        stmt = select(M).where(M.c.token.in_(tuple(exact_tokens)))
    stmt = stmt.order_by(M.c.token).limit(recovery.MAX_MEMBERS+1)
    selected = list(db.execute(stmt.with_for_update() if lock else stmt).mappings())
    if len(selected) > recovery.MAX_MEMBERS:
        raise Error('MEMBER_COHORT_LIMIT')
    sources = recovery.source_rows(db, host, selected, lock=lock)
    canonical = recovery.canonical_rows(db, [r['token'] for r in selected], lock=lock)
    states, origins, health, stopped, ready = {}, {}, {}, {}, []
    for r in selected:
        token, rid, state = r['token'], r['run_id'], read_state(db, r)
        states[token] = state
        origins[token] = str(rid)
        if rid not in sources:
            stopped[token] = 'SOURCE_EVIDENCE_UNVERIFIED'
            continue
        row, outcome = canonical[token]
        if outcome == 'PENDING' and state.stage == 'PROCESSING':
            stopped[token] = 'PROCESSING_PENDING'
            continue
        if outcome not in recovery.TERMINAL:
            stopped[token] = 'CANONICAL_OUTCOME_UNVERIFIED'
            continue
        evidence = recovery.member_health(db, r, sources[rid], row, outcome)
        if evidence is None:
            stopped[token] = 'MEMBER_HEALTH_UNVERIFIED'
            continue
        if outcome != 'PROCESSED_OK':
            stopped[token] = outcome if state.stage == 'PROCESSING' else 'CANONICAL_OUTCOME_CHANGED'
            continue
        if set(evidence['last_signals']) & CRITICAL_SIGNALS:
            stopped[token] = 'MEMBER_HEALTH_UNVERIFIED'
            continue
        if row['is_real_price'] != 1:
            stopped[token] = 'OUTSIDE_CANONICAL_FILTER'
            continue
        ready.append(token)
        health[token] = evidence
    frame = en._read_canonical_frame(db, (members.c.token.in_(ready),), now)
    if frame['token'].duplicated().any() or not set(frame['token']).issubset(ready):
        raise Error('MIXED_CANONICAL_COHORT_INVALID')
    included = list(frame['token'])
    for t in set(ready)-set(included):
        stopped[t] = 'OUTSIDE_CANONICAL_FILTER'
        del health[t]
    extras = {}
    if included:
        p = ProcessedListing.__table__
        available = {c['name'] for c in inspect(db.connection()).get_columns('processed_listings')}
        stmt = select(p.c.token, *(p.c[k] if k in available else literal(None).label(k) for k in op.EXTRA)).where(
            p.c.token.in_(included)).order_by(p.c.token)
        extras = {r['token']: dict(r) for r in db.execute(stmt).mappings()}
    if set(extras) != set(included) or included != sorted(included):
        raise Error('MIXED_CANONICAL_COHORT_INVALID')
    provenance = tuple((t, states[t].first_seen_at, 'PROCESSED_OK') for t in included)
    return Snapshot(states, origins, frame, extras, health, provenance, stopped)


def compare_snapshots(before, after):
    pd.testing.assert_frame_equal(before.frame, after.frame, check_exact=True)
    if any(getattr(before, k) != getattr(after, k) for k in
           ('states', 'origins', 'extras', 'health', 'provenance', 'stopped')):
        raise Error('MIXED_CANONICAL_COHORT_CHANGED')


def scientific_inputs(snapshot, bundle):
    from . import enrichment as en
    canonical = en.canonical_input(snapshot.frame)
    pd.testing.assert_frame_equal(snapshot.frame, canonical, check_exact=True)
    labeled, evidence = en.enrich_listings(canonical, bundle)
    if list(labeled['token']) != list(canonical['token']) or set(evidence) != set(canonical['token']):
        raise Error('MIXED_SCIENTIFIC_COHORT_CHANGED')
    return labeled, evidence


def input_contract(frame):
    return dict(columns=list(frame.columns), dtypes={str(k): str(v) for k,v in frame.dtypes.items()},
                row_order='TOKEN_ASC')


def science_hash(snapshot, evidence):
    """Hash exact scientific inputs plus all trusted extraction/display inputs."""
    from . import enrichment as en
    return digest(dict(contract=input_contract(snapshot.frame), evidence=evidence,
        origins={t:snapshot.origins[t] for t in snapshot.frame['token']},
        first_seen={t:snapshot.states[t].first_seen_at.isoformat() for t in snapshot.frame['token']},
        health=snapshot.health,
        extras={t:{k:en._scalar(v) for k,v in x.items()} for t,x in snapshot.extras.items()}))


def _base_report(snapshot):
    return dict(version=VERSION, status='COMPLETE', mode='SHADOW', evaluation_authorized=False,
                delivery_authorized=False, fallback_authorized=False, reference=None,
                input_contract=input_contract(snapshot.frame), origins=snapshot.origins,
                members={t:{'reason':r} for t,r in snapshot.stopped.items()}, shortlist=[],
                groups={}, local_samples={}, counts={}, evidence_hashes={}, remaining_models={})


def submission_scope(selected, priced, counts, models, config):
    """Preserve mathematical top-N; defer only incompatible model budgets.

    One request has one model. Choose the model covering most of the top-N
    when there is no common one, preferring primary on a tie. Never promote
    a lower economic rank past the configured top-N or reset member attempts.
    """
    for c in selected[config.max_candidates:]:
        priced[c['token']]['status'] = 'SHORTLIST_LIMIT'
    top = selected[:config.max_candidates]
    if top:
        common = set.intersection(*(set(models[c['token']]) for c in top))
        if not common:
            target = max((config.model,config.reserve_model),
                key=lambda model:sum(model in models[c['token']] for c in top))
            deferred = [c for c in top if target not in models[c['token']]]
            for c in deferred:
                priced[c['token']]['status'] = 'MODEL_BUDGET_DEFERRED'
            counts['MODEL_BUDGET_DEFERRED'] = len(deferred)
            top = [c for c in top if target in models[c['token']]]
    counts['SHORTLIST'] = len(top)
    return top


def _ranking_config():
    """Keep the math shortlist available even with invalid provider settings."""
    from . import reranker as llm
    try:
        return llm.Config.from_env(), True
    except (ValueError, llm.RerankUnavailable):
        # Preserve a valid mathematical shortlist limit independently of the
        # provider model/selection limit. Defaults here authorize no requests.
        try:
            limit = int(os.getenv('OPPORTUNITY_MAX_CANDIDATES', '30'))
        except ValueError:
            limit = 30
        if not 1 <= limit <= 30:
            limit = 30
        try:
            send_limit = int(os.getenv('OPPORTUNITY_MAX_PER_RUN', '15'))
        except ValueError:
            send_limit = 0
        if not 0 <= send_limit <= 15:
            send_limit = 0  # invalid delivery cap must not authorize delivery
        return llm.Config(max_candidates=limit, max_per_run=send_limit), False


def compute(db, host, snapshot, now):
    """One unchanged enrichment and detector evaluation over the ready union."""
    from . import enrichment as en, runner as op, detector as d, market as m
    report = _base_report(snapshot)
    if snapshot.frame.empty:
        return report
    cutoff = _stamp(db, host['started_at'])
    try:
        bundle, publication = en._load_reference(now)
        if stamp(bundle['created_at']) > cutoff:
            raise Error('REFERENCE_CREATED_AFTER_CUTOFF')
        _, evidence = scientific_inputs(snapshot, bundle)
        report['science_tokens'] = list(snapshot.frame['token'])
        report['science_sha256'] = science_hash(snapshot, evidence)
        candidates, decisions, watch_hash = op._verified_candidates(snapshot.frame, {}, snapshot.provenance,
            snapshot.extras, evidence, snapshot.health, bundle)
        report['members'].update(decisions)
        report['watchlist_hash'] = watch_hash
        report['enrichment_reference'] = dict({k:bundle[k] for k in REF_FIELDS}, publication_id=publication)
        config, ranking_config_valid = _ranking_config()
        if not ranking_config_valid:
            report['ranking_configuration_status'] = 'UNAVAILABLE'
        allowed = []
        for c in candidates:
            t = c['token']
            state = snapshot.states[t]
            proof = digest(dict(science=evidence[t], health=snapshot.health[t],
                                extras={k:en._scalar(v) for k,v in snapshot.extras[t].items()}))
            report['evidence_hashes'][t] = proof
            models = (config.model,config.reserve_model)
            if state.stage == 'RANKING':
                from uuid import UUID
                try:
                    models = ledger.remaining_models(db, ledger.Binding(UUID(snapshot.origins[t]), t, state, proof),
                                                     config, now, extra_attempts=ledger.APPROVED_EXTRA_ATTEMPTS)
                except Error:
                    models = ()
            if not models:
                report['members'][t] = {'reason':'RETRY_BUDGET_EXHAUSTED_OR_UNVERIFIED'}
                continue
            report['remaining_models'][t] = list(models)
            allowed.append(c)
        db.rollback()
        if not allowed:
            return report
        keys = [c['key'] for c in allowed]
        frozen = reference_metadata(bundle, publication, evaluation_day=host['operational_day'],
                                    cutoff=cutoff, now=now)
        m.begin_read(db)
        try:
            cells = m.read_prices(db, keys)
        finally:
            db.rollback()
        selected, priced, counts = d.shortlist(allowed, cells)
        selected = submission_scope(selected,priced,counts,report['remaining_models'],config)
        report['max_candidates'] = config.max_candidates
        report['hard_filter_pass_count'] = len(candidates)
        report.update(reference=frozen, counts=counts)
        report['members'].update(priced)
        report['groups'] = m.read_shortlist_groups(db, selected)
        for rank,c in enumerate(selected,1):
            c.update(rank=rank,group_id=m.shortlist_group_id(c),key=list(c['key']))
        if selected and recovery.enabled('OPPORTUNITY_LOCAL_MARKET_ENABLED'):
            local = m.read_local_market(db, selected, host['run_id'], cutoff,
                                         exclude_tokens=tuple(snapshot.states))
        else:
            local = {c['token']:{'status':'UNAVAILABLE','reason':'LOCAL_MARKET_DISABLED',
                     'strict_confirmation_authorized':False} for c in selected}
        for c in selected:
            summary = local[c['token']]
            sample = summary.pop('sample_evidence',None)
            if sample is not None:
                sid = d.digest(sample)
                report['local_samples'].setdefault(sid,sample)
                summary['sample_id'] = sid
            c['local_market'] = summary
        report['shortlist'] = selected
        return report
    except Exception:
        db.rollback()
        # Do not keep provisional negative decisions when scientific or
        # reference evidence as a whole could not be established.
        report = _base_report(snapshot)
        report.update(status='BLOCKED',reason='MIXED_SCIENCE_OR_REFERENCE_UNAVAILABLE')
        for t in snapshot.frame['token']:
            report['members'][t] = {'reason':'MIXED_SCIENCE_OR_REFERENCE_UNAVAILABLE'}
        return report


def _advance_member(db, rid, token, state, decision, now, ready, report_status):
    from uuid import UUID
    reason = decision.get('status') or decision.get('reason')
    rid = UUID(rid)
    if now > state.expires_at:
        return advance(db,rid,token,state,'EXPIRE',now)
    if reason == 'PROCESSING_PENDING':
        return state
    if reason in ('LOCAL_REJECTED','INVALID_AD','QUARANTINE') and state.stage == 'PROCESSING':
        return advance(db,rid,token,state,'PROCESSING_REJECTED',now,reason=reason)
    if not ready:
        return advance(db,rid,token,state,'BLOCKED',now,reason=reason)
    if state.stage == 'PROCESSING':
        state = advance(db,rid,token,state,'PROCESSING_OK',now)
    if report_status != 'COMPLETE':
        if state.evaluation_id is None:
            return advance(db,rid,token,state,'RETRY_WAIT',now,reason=reason)
        return state  # retain predecessor, never erase its recorded outcome
    if state.stage == 'ENRICHMENT':
        state = advance(db,rid,token,state,'ENRICHMENT_OK',now)
    if state.stage == 'RANKING':
        return advance(db,rid,token,state,'REASSESS_RESULT',now,reason=reason,
                       predecessor_id=state.evaluation_id)
    return advance(db,rid,token,state,'DETECTOR_RESULT',now,reason=reason)


def prepare(db, context, old_tokens, *, now=None):
    """Persist one preparation + non-provider decisions atomically; no replay."""
    from . import market as m
    now = now or datetime.now(timezone.utc)
    ledger.begin_write(db)
    host = recovery.pass_host(db,context)
    marker = host['metrics'].get(recovery.RECOVERY_FIELD)
    if (not isinstance(marker,dict) or marker.get('status') != 'STARTED'
            or marker.get('old_tokens') != list(old_tokens) or marker.get('attempt_id') != str(context.attempt_id)
            or FIELD in host['metrics'] or 'llm_reranking' in host['metrics'] or 'opportunity' in host['metrics']):
        recovery.rollback_pass(db)
        raise recovery.UnsafePass('PREPARATION_ALREADY_RECORDED')
    recovery.rollback_pass(db)
    m.begin_read(db)
    try:
        snapshot = load_snapshot(db,host,old_tokens,now)
    finally:
        recovery.rollback_pass(db)
    report = compute(db,host,snapshot,now)
    if set(report['members']) != set(snapshot.states):
        raise Error('MIXED_DECISION_COVERAGE_INVALID')
    ledger.begin_write(db)
    current = recovery.pass_host(db,context)
    if current['metrics'] != host['metrics']:
        raise recovery.UnsafePass('PREPARATION_HOST_CHANGED')
    locked = load_snapshot(db,current,old_tokens,now,lock=True)
    try:
        compare_snapshots(snapshot,locked)
    except (Error, AssertionError) as exc:
        raise recovery.UnsafePass('PREPARATION_COHORT_CHANGED') from exc
    finish = datetime.now(timezone.utc)
    if report['reference'] is not None:
        validate_metadata(report['reference'],finish)
    # Expiry affects that member only; do not promote lower-ranked candidates.
    expired = {c['token'] for c in report['shortlist']
               if finish > snapshot.states[c['token']].expires_at}
    if expired:
        report['shortlist'] = [c for c in report['shortlist'] if c['token'] not in expired]
        for rank, candidate in enumerate(report['shortlist'], 1):
            candidate['rank'] = rank
        for token in expired:
            report['members'][token] = {'reason':'REVIEW_EXPIRED'}
        report['counts']['SHORTLIST'] = len(report['shortlist'])
    ready = set(snapshot.frame['token'])
    final = {}
    for t,state in snapshot.states.items():
        try:
            final[t] = _advance_member(db,snapshot.origins[t],t,state,report['members'][t],finish,
                                        t in ready,report['status'])
        except Error as exc:
            # CAS/transition failure is not an ordinary price/reference read error.
            raise recovery.UnsafePass('PREPARATION_MEMBER_CHANGED') from exc
    report.update(recorded_at=finish.isoformat(),member_revisions={t:s.revision for t,s in final.items()},
        state_counts=dict(Counter(s.status for s in final.values())),cohort_count=len(final),
        scientific_input_count=len(snapshot.frame),observation_cutoff=now.isoformat())
    if len(json.dumps(report,ensure_ascii=False,allow_nan=False).encode()) > 16*1024*1024:
        raise Error('PREPARATION_EVIDENCE_SIZE_LIMIT')
    changed = db.execute(update(runs).where(runs.c.run_id==context.run_id,runs.c.attempt_id==context.attempt_id,
        runs.c.run_status==current['run_status'],runs.c.evaluation_status=='BLOCKED').values(
        metrics=dict(current['metrics'],**{FIELD:report, recovery.RECOVERY_FIELD:dict(marker,status='COMPLETE')}),
        updated_at=finish))
    if changed.rowcount != 1:
        raise recovery.UnsafePass('PREPARATION_HOST_CHANGED')
    recovery.commit_pass(db, 'PREPARATION_COMMIT_UNCONFIRMED')
    return report


def prepare_cycle(db, context, processor, *, batch_size, pause=None, stats=None):
    """Isolate ordinary opportunity failures after confirmed canonical finalization."""
    from tasks.cycle_tracking import TrackingAbort, RollbackUnconfirmed
    from tasks.processing_selection import verify_backlog_owner
    backlog_exclude = set()
    if stats is not None:
        stats['recovery_status'] = 'STARTED'
    progress = {}
    try:
        try:
            old, attempted = recovery.recover_pending(db,context,processor,batch_size=batch_size,
                                max_batches=recovery.batch_limit(),pause=pause,
                                backlog_exclude=backlog_exclude, stats=stats, progress=progress)
        except (TrackingAbort, recovery.UnsafePass):
            raise
        except Exception:
            recovery.rollback_pass(db)
            verify_backlog_owner(db,context)
            if stats is not None:
                stats['recovery_status'] = 'UNAVAILABLE'
            recovery.start_fresh_only(db,context,progress.get('marker'))
            old = ()
            from tasks.extraction_health import log_summary
            log_summary('RECOVERY: unavailable; preparing current members only')
        else:
            if stats is not None:
                stats['recovery_status'] = 'COMPLETE'
            backlog_exclude.update(old)
            backlog_exclude.update(attempted)
        report = prepare(db,context,old)
        return report, backlog_exclude
    except RollbackUnconfirmed:
        # The rollback helper already attempted to invalidate the session.
        # Never retry cleanup or authorize fresh preparation/backlog.
        raise
    except (TrackingAbort, recovery.UnsafePass):
        recovery.rollback_pass(db)
        raise  # uncertain commit, ownership, replay or proof: stop the child
    except Exception:
        # All potentially ambiguous Recovery/Preparation commits and escaping
        # processor errors are fenced above. Roll back remaining work, then
        # positively verify the canonical owner before permitting generic backlog.
        recovery.rollback_pass(db)
        verify_backlog_owner(db,context)
        # Recheck the full terminal/health-independent host contract too.
        # An invalid source must not gain permission to drain generic backlog.
        try:
            ledger.begin_write(db)
            recovery.pass_host(db,context)
        finally:
            recovery.rollback_pass(db)
        if stats is not None and stats.get('recovery_status') != 'COMPLETE':
            stats['recovery_status'] = 'UNAVAILABLE'
        print('CONTINUATION: pass unavailable; canonical outcome unchanged; backlog may continue', flush=True)
        return dict(status='BLOCKED',reason='CONTINUATION_PASS_UNAVAILABLE'), backlog_exclude
