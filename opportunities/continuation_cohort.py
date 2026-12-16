"""Stages 5/6 preparation: one mixed cohort, original scientific functions.

No ranking dispatch or delivery. Stage 7 must revalidate this preparation and
reserve the shared ledger. Preserve the actual source Run's canonical status.
"""
from datetime import datetime, timezone, timedelta
from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import json
import os
import pandas as pd
from sqlalchemy import select, update, inspect, literal
from core.operational_models import cycle_runs as runs, cycle_members as members
from . import continuation_recovery as recovery, continuation_ledger as ledger
from .continuation_members import M, read_state, _persist_state, _stamp
from .continuation_state import CODE, OPEN, transition, ContinuationUnavailable as Error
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
    available = {c['name'] for c in inspect(db.connection()).get_columns('processed_listings')}
    frame = en._read_canonical_frame(db, (members.c.token.in_(ready),), now, available=available)
    if frame['token'].duplicated().any() or not set(frame['token']).issubset(ready):
        raise Error('MIXED_CANONICAL_COHORT_INVALID')
    # PostgreSQL collation can order mixed-case Divar tokens differently
    # from Python. Use one canonical order for preparation and dispatch.
    frame = frame.sort_values('token').reset_index(drop=True)
    included = list(frame['token'])
    for t in set(ready)-set(included):
        stopped[t] = 'OUTSIDE_CANONICAL_FILTER'
        del health[t]
    extras = {}
    if included:
        p = ProcessedListing.__table__
        stmt = select(p.c.token, *(p.c[k] if k in available else literal(None).label(k) for k in op.EXTRA)).where(
            p.c.token.in_(included)).order_by(p.c.token)
        extras = {r['token']: dict(r) for r in db.execute(stmt).mappings()}
    if set(extras) != set(included) or included != sorted(included):
        raise Error('MIXED_CANONICAL_COHORT_INVALID')
    provenance = tuple((t, states[t].first_seen_at, 'PROCESSED_OK') for t in included)
    return Snapshot(states, origins, frame, extras, health, provenance, stopped)


def compare_inputs(before, after):
    """The scientific inputs stay unchanged even when ranking state advances."""
    pd.testing.assert_frame_equal(before.frame, after.frame, check_exact=True)
    if any(getattr(before, k) != getattr(after, k) for k in
           ('origins', 'extras', 'health', 'provenance', 'stopped')):
        raise Error('MIXED_CANONICAL_COHORT_CHANGED')


def compare_snapshots(before, after):
    compare_inputs(before, after)
    if before.states != after.states:
        raise Error('MIXED_CANONICAL_COHORT_CHANGED')


def _watchlist_frame(frame, bundle, raw_watchlist):
    """Match only the stored brand/model before applying scientific labels."""
    from tasks.update_processed_listings import _identity_key
    from . import detector as d

    def normalize(value):
        return _identity_key(pd.Series([value])).iloc[0]

    by_pair, by_id = d.identity_maps(bundle['identity_snapshot'], normalize)
    rules, watch_hash = d.parse_watchlist(raw_watchlist, by_pair, by_id, normalize)
    # Keep support for existing ID-only rules; resolve their names in the catalog.
    pairs = {pair for rule in rules for pair in by_id[rule['motorcycle_model_id']]}
    brands = _identity_key(frame['real_brand'])
    models = _identity_key(frame['real_model'])
    mask = [(brand, model) in pairs for brand, model in zip(brands, models)]
    return frame.loc[mask].reset_index(drop=True), watch_hash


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


def canonical_hash(snapshot):
    """Fingerprint the ordered raw science and display inputs, not computed labels.

    Use scalar repr for SQL/Pandas values: it retains float precision, type
    and null distinctions. Preparation and dispatch use the same runtime.
    Hash each row separately so no second full frame or giant JSON is needed.
    """
    result = hashlib.sha256()
    result.update(digest(input_contract(snapshot.frame)).encode())
    for row in snapshot.frame.itertuples(index=False, name=None):
        token = row[0]  # canonical_columns always starts with token
        result.update(digest(dict(row=[repr(v) for v in row],
            extras={k:repr(v) for k,v in snapshot.extras[token].items()},
            health=snapshot.health[token], source=snapshot.origins[token],
            first_seen=snapshot.states[token].first_seen_at.isoformat())).encode())
    return result.hexdigest()


def _base_report(snapshot):
    return dict(version=VERSION, status='COMPLETE', mode='SHADOW', evaluation_authorized=False,
                delivery_authorized=False, fallback_authorized=False, reference=None,
                input_contract=input_contract(snapshot.frame), origins=snapshot.origins,
                members={t:{'reason':r} for t,r in snapshot.stopped.items()}, shortlist=[],
                groups={}, local_samples={}, counts={}, evidence_hashes={}, scientific_input_count=0)


def submission_scope(selected, priced, counts, config):
    """The mathematical top-N is independent of provider attempt budgets."""
    for c in selected[config.max_candidates:]:
        priced[c['token']]['status'] = 'SHORTLIST_LIMIT'
    top = selected[:config.max_candidates]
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
        raw_watchlist = os.getenv('OPPORTUNITY_WATCHLIST','[]')
        scoped, watch_hash = _watchlist_frame(snapshot.frame, bundle, raw_watchlist)
        # Keep the original ready scope for dispatch's canonical recheck, even
        # though only the matching brand/model pairs need scientific labels.
        report['science_tokens'] = list(snapshot.frame['token'])
        report['canonical_sha256'] = canonical_hash(snapshot)
        report['watchlist_input_sha256'] = digest(raw_watchlist)
        report['watchlist_hash'] = watch_hash
        report['scientific_input_count'] = len(scoped)
        excluded = set(snapshot.frame['token']) - set(scoped['token'])
        report['members'].update({t: {'reason':'WATCHLIST_NO_MATCH'} for t in excluded})
        if scoped.empty:
            return report
        evidence = scientific_inputs(replace(snapshot, frame=scoped), bundle)[1]
        candidates, decisions, final_watch_hash = op._verified_candidates(scoped, {}, snapshot.provenance,
            snapshot.extras, evidence, snapshot.health, bundle)
        if final_watch_hash != watch_hash:
            raise Error('WATCHLIST_CHANGED')
        report['members'].update(decisions)
        report['enrichment_reference'] = dict({k:bundle[k] for k in REF_FIELDS}, publication_id=publication)
        report['reference_file_sha256'] = bundle['file_sha256']
        config, ranking_config_valid = _ranking_config()
        if not ranking_config_valid:
            report['ranking_configuration_status'] = 'UNAVAILABLE'
        allowed, predecessor_cache = [], {}
        for c in candidates:
            t = c['token']
            state = snapshot.states[t]
            proof = digest(dict(science=evidence[t], health=snapshot.health[t],
                                extras={k:en._scalar(v) for k,v in snapshot.extras[t].items()}))
            report['evidence_hashes'][t] = proof
            if state.evaluation_id is not None:
                from uuid import UUID
                try:
                    ledger.remaining_models(db, ledger.Binding(UUID(snapshot.origins[t]), t, state, proof),
                        config, now, extra_attempts=ledger.APPROVED_EXTRA_ATTEMPTS, cache=predecessor_cache)
                except Error:
                    # An unverified predecessor is not safe to evaluate again.
                    report['members'][t] = {'reason':'RETRY_BUDGET_EXHAUSTED_OR_UNVERIFIED'}
                    continue
            # A verified but exhausted model budget does not disqualify a
            # mathematical candidate. The ledger controls actual requests.
            allowed.append(c)
        db.rollback()
        if not allowed:
            return report
        keys = [c['key'] for c in allowed]
        frozen = reference_metadata(bundle, publication, evaluation_day=host['operational_day'],
                                    cutoff=cutoff, now=now)
        del bundle, evidence  # price/market queries no longer need the scientific data
        m.begin_read(db)
        try:
            cells = m.read_prices(db, keys)
        finally:
            db.rollback()
        selected, priced, counts = d.shortlist(allowed, cells)
        selected = submission_scope(selected,priced,counts,config)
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
    original = state
    if now > state.expires_at:
        state = transition(state,'EXPIRE',now)
    elif reason == 'PROCESSING_PENDING':
        return state
    elif reason in ('LOCAL_REJECTED','INVALID_AD','QUARANTINE') and state.stage == 'PROCESSING':
        state = transition(state,'PROCESSING_REJECTED',now,reason=reason)
    elif not ready:
        state = transition(state,'BLOCKED',now,reason=reason)
    else:
        if state.stage == 'PROCESSING':
            state = transition(state,'PROCESSING_OK',now)
        if report_status != 'COMPLETE':
            if state.evaluation_id is None:
                state = transition(state,'RETRY_WAIT',now,reason=reason)
            # Otherwise retain the predecessor and its recorded outcome.
        else:
            if state.stage == 'ENRICHMENT':
                state = transition(state,'ENRICHMENT_OK',now)
            if state.stage == 'RANKING':
                state = transition(state,'REASSESS_RESULT',now,reason=reason,
                                   predecessor_id=state.evaluation_id)
            else:
                state = transition(state,'DETECTOR_RESULT',now,reason=reason)
    # All stages were already in one transaction. Preserve their exact final
    # state/revision with one compare-and-swap against the original member.
    if state != original:
        _persist_state(db,rid,token,original,state)
    return state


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
        del locked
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
        observation_cutoff=now.isoformat())
    if len(json.dumps(report,ensure_ascii=False,allow_nan=False).encode()) > 16*1024*1024:
        raise Error('PREPARATION_EVIDENCE_SIZE_LIMIT')
    changed = db.execute(update(runs).where(runs.c.run_id==context.run_id,runs.c.attempt_id==context.attempt_id,
        runs.c.run_status==current['run_status'],runs.c.evaluation_status=='BLOCKED').values(
        metrics=dict(current['metrics'],**{FIELD:report, recovery.RECOVERY_FIELD:dict(marker,status='COMPLETE',
            preparation_sha256=digest(report))}),
        updated_at=finish))
    if changed.rowcount != 1:
        raise recovery.UnsafePass('PREPARATION_HOST_CHANGED')
    recovery.commit_pass(db, 'PREPARATION_COMMIT_UNCONFIRMED')
    return report


def _log_pass_failure(message, stage, exc):
    """Report the failure site and safe code, never SQL, payloads or secrets."""
    from tasks.extraction_health import log_summary, optional_error_code
    reason = optional_error_code(exc)
    if type(exc) is Error and len(exc.args) == 1 and isinstance(exc.args[0], str) and CODE.fullmatch(exc.args[0]):
        reason = exc.args[0]
    tb = exc.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    location = 'unknown'
    if tb is not None:
        code = tb.tb_frame.f_code
        location = f'{os.path.basename(code.co_filename)}:{tb.tb_lineno}:{code.co_name}'
    log_summary(f'{message}; stage={stage} error_type={type(exc).__name__} reason={reason} location={location}')


def prepare_cycle(db, context, processor, *, batch_size, pause=None, stats=None):
    """Isolate ordinary opportunity failures after confirmed canonical finalization."""
    from tasks.cycle_tracking import TrackingAbort, RollbackUnconfirmed
    from tasks.processing_selection import verify_backlog_owner
    backlog_exclude = set()
    if stats is not None:
        stats['recovery_status'] = 'STARTED'
    progress = {}
    stage = 'RECOVERY'
    try:
        try:
            old, attempted = recovery.recover_pending(db,context,processor,batch_size=batch_size,
                                max_batches=recovery.batch_limit(),pause=pause,
                                backlog_exclude=backlog_exclude, stats=stats, progress=progress)
        except (TrackingAbort, recovery.UnsafePass):
            raise
        except Exception as exc:
            recovery.rollback_pass(db)
            verify_backlog_owner(db,context)
            if stats is not None:
                stats['recovery_status'] = 'UNAVAILABLE'
            recovery.start_fresh_only(db,context,progress.get('marker'))
            old = ()
            _log_pass_failure('RECOVERY: unavailable; preparing current members only', stage, exc)
        else:
            if stats is not None:
                stats['recovery_status'] = 'COMPLETE'
            backlog_exclude.update(old)
            backlog_exclude.update(attempted)
        stage = 'PREPARATION'
        report = prepare(db,context,old)
        return report, backlog_exclude
    except RollbackUnconfirmed:
        # The rollback helper already attempted to invalidate the session.
        # Never retry cleanup or authorize fresh preparation/backlog.
        raise
    except (TrackingAbort, recovery.UnsafePass):
        recovery.rollback_pass(db)
        raise  # uncertain commit, ownership, replay or proof: stop the child
    except Exception as exc:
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
        _log_pass_failure('CONTINUATION: pass unavailable; canonical outcome unchanged; backlog may continue', stage, exc)
        return dict(status='BLOCKED',reason='CONTINUATION_PASS_UNAVAILABLE'), backlog_exclude
