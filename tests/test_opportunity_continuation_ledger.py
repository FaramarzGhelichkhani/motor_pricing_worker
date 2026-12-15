"""Synthetic SQLite ledger and reference tests. No project DB or network.

Private transaction primitives receive synthetic assessed results here; the
production wrapper calls the unchanged reranker.assess. Scientific parity and
real PostgreSQL locks/migration are separate integration gates.
"""
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from uuid import uuid4, UUID
from unittest import TestCase
from sqlalchemy import create_engine, insert, select, update, text
from sqlalchemy.orm import Session
from core.operational_models import operational_metadata, cycle_runs as runs
from core.crawl_schedule import JOB_NAME, SCHEDULE_VERSION
from opportunities import continuation_ledger as ledger, continuation_reference as ref, provider_budget as budget
from opportunities.continuation_members import M, read_state, values, advance, registration_values
from opportunities.continuation_state import ContinuationUnavailable as Error, new_member, transition

NOW = datetime(2026,12,14,9,tzinfo=timezone.utc)
PRIMARY = 'gemini-4-hydrogen'
RESERVE = 'gemini-3.8-flash'
KEY = (7,'Honda','Click 150',False,'DEFAULT',1402,2,1,'مشکی')
HASH = 'a'*64


@dataclass(frozen=True)
class Config:
    model: str = PRIMARY
    reserve_model: str = RESERVE
    max_candidates: int = 30
    max_per_run: int = 15
    timeout_seconds: int = 150
    input_byte_limit: int = 120000
    rpd: int = 20
    rpm: int = 5
    tpm: int = 250000


CONFIG = Config()


def reference(now=NOW, *, cut=None, version='bundle-a', checksum=HASH, day=None):
    cut = cut or now
    day = day or now.date()
    bundle = dict(reference_version=version, checksum=checksum, source_git_commit=None,
        cutoff=(cut-timedelta(hours=1)).isoformat(), created_at=(cut-timedelta(minutes=40)).isoformat(),
        effective_jalali_year=1405, identity_hash='b'*64)
    return ref.reference_metadata(bundle, version, evaluation_day=day, cutoff=cut, now=now)


def ready(first=NOW, now=NOW):
    state = new_member(first,now,ttl_minutes=1440)
    for event in ('PROCESSING_OK','ENRICHMENT_OK'):
        state = transition(state,event,now)
    return transition(state,'DETECTOR_RESULT',now,reason='SHORTLISTED')


def failure(reason='UNAVAILABLE'):
    return dict(status='FAILED',reason=reason,decision=None,usage_status='UNKNOWN',
                usage=dict(input_tokens=None,output_tokens=None))


def success(mapping):
    return dict(status='VALID',reason=None,decision={'ranked_candidates':[
        {'candidate_id':cid,'rank':i,'score':100-i,'risk_level':'LOW',
         'opportunity_reason':'اختلاف قیمت','ranking_reason':'مقایسه قیمت','warnings':[]}
        for i,cid in enumerate(mapping,1)]},usage_status='KNOWN',usage=dict(input_tokens=100,output_tokens=32000))


class ReferenceTests(TestCase):
    def test_member_projection_honors_postgres_schema_map(self):
        from sqlalchemy.dialects import postgresql
        sql=str(select(M).compile(dialect=postgresql.dialect(),
                schema_translate_map={'public':'phase1a_fixture'},render_schema_translate=True))
        self.assertIn('FROM phase1a_fixture.worker_cycle_members',sql)
        self.assertNotIn('public.worker_cycle_members',sql)

    def test_new_day_is_new_evaluation_not_retry(self):
        prior = reference()
        tomorrow = NOW+timedelta(days=1)
        renewed = reference(tomorrow,version='bundle-b',checksum='e'*64)
        self.assertNotEqual(prior['reference'], renewed['reference'])
        self.assertEqual(renewed['evaluation_day'],tomorrow.date().isoformat())
        with self.assertRaisesRegex(Error,'FROZEN_REFERENCE_CHANGED'):
            ref.require_same_frozen(prior,renewed,tomorrow)

    def test_scientific_reference_change_still_detected(self):
        prior = reference()
        later = NOW+timedelta(minutes=1)
        ref.require_same_frozen(prior,reference(later,cut=NOW),later)
        for changed in (reference(later,cut=NOW,version='new'),
                        reference(later,cut=NOW,checksum='f'*64)):
            with self.assertRaisesRegex(Error,'FROZEN_REFERENCE_CHANGED'):
                ref.require_same_frozen(prior,changed,later)

    def test_reference_has_no_age_or_price_release_deadline(self):
        prior = reference()
        self.assertEqual(ref.validate_metadata(prior,NOW+timedelta(days=7)),prior)
        for key,value in (('evaluation_cutoff',(NOW+timedelta(seconds=1)).isoformat()),
                          ('evaluation_day','invalid'),('reference_deadline',(NOW+timedelta(days=7)).isoformat())):
            with self.subTest(key=key),self.assertRaises(Error):
                ref.validate_metadata(dict(prior,**{key:value}),NOW)
        with self.assertRaises(Error):
            ref.validate_metadata(dict(prior,reference=dict(prior['reference'],checksum='bad')),NOW)


class LedgerTests(TestCase):
    def setUp(self):
        self.engine = create_engine('sqlite:///:memory:')
        self.addCleanup(self.engine.dispose)
        with self.engine.begin() as conn:
            conn.execute(text("ATTACH DATABASE ':memory:' AS public"))
            operational_metadata.create_all(conn)
            # SQLite projection of additive PG migration, not an execution of PG DDL.
            for col,kind in [('opportunity_expires_at','DATETIME'),('opportunity_updated_at','DATETIME'),
                ('opportunity_stage','TEXT'),('opportunity_status','TEXT'),('opportunity_reason','TEXT'),
                ('opportunity_revision','INTEGER'),('opportunity_evaluation_id','CHAR(32)')]:
                conn.execute(text(f'ALTER TABLE public.worker_cycle_members ADD COLUMN {col} {kind}'))
        self.db = Session(self.engine)
        self.addCleanup(self.db.close)

    def host(self,now=NOW, *, partial=False, metrics=None, started=None):
        run,owner = uuid4(),uuid4()
        proc = dict(recovered=False,crawl_evidence_valid=True,member_count_verified=True)
        self.db.execute(insert(runs).values(run_id=run,attempt_id=owner,job_name=JOB_NAME,
            trigger_type='MANUAL',schedule_version=SCHEDULE_VERSION,operational_day=now.date(),
            tracking_integrity='VALID',run_status='PARTIAL' if partial else 'SUCCESS',crawl_status='COMPLETE',
            processing_status='PARTIAL' if partial else 'COMPLETE',evaluation_status='BLOCKED',
            started_at=started or now-timedelta(minutes=5),crawl_finished_at=now,process_finished_at=now,
            finished_at=now,updated_at=now,metrics=dict(processing=proc,**(metrics or {}))))
        self.db.commit()
        return run,owner

    def member(self,host,token,state):
        self.db.execute(insert(M).values(run_id=host[0],token=token,first_seen_at=state.first_seen_at,
            processing_status='PROCESSED_OK',**values(state)))
        self.db.commit()
        return ledger.Binding(host[0],token,state,HASH)

    def state(self,token):
        s=read_state(self.db,self.db.execute(select(M).where(M.c.token==token)).mappings().one())
        self.db.rollback()
        return s

    def marker(self,host):
        result=self.db.execute(select(runs.c.metrics).where(runs.c.run_id==host[0])).scalar_one().get(budget.FIELD)
        self.db.rollback()
        return result

    def reserve(self,host,bindings,now=NOW, *, extra=0,config=CONFIG,reference_value=None,commit=True):
        req={'instruction':'synthetic fixture','candidates':[{'candidate_id':f'c{i:02d}'} for i in range(1,len(bindings)+1)]}
        mapping={c['candidate_id']:b.token for c,b in zip(req['candidates'],bindings)}
        reference_value=reference_value or reference(now)
        ledger.begin_write(self.db)
        marker=ledger._reserve(self.db,*host,bindings,req,mapping,reference_value,config,now,size=100,extra_attempts=extra)
        if commit:self.db.commit()
        return marker,req,reference_value

    def complete(self,host,marker,req,reference_value,now, *, outcome=None,retry=False,config=CONFIG,commit=True):
        ledger.begin_write(self.db)
        result=ledger._complete(self.db,*host,marker,outcome or failure(),req,reference_value,config,
            now-timedelta(seconds=4),now,latency_seconds=1,retry=retry)
        if commit:self.db.commit()
        return result

    def reassess(self,binding,now):
        state=self.state(binding.token)
        changed=advance(self.db,binding.source_run_id,binding.token,state,'REASSESS_RESULT',now,
                        reason='SHORTLISTED',predecessor_id=state.evaluation_id)
        self.db.commit()
        return replace(binding,state=changed)

    def test_mixed_source_and_atomic_reservation_rollback(self):
        old=self.host(NOW-timedelta(hours=3),partial=True)
        current=self.host(partial=True)
        a=self.member(old,'old',ready(NOW-timedelta(hours=3),NOW))
        b=self.member(current,'fresh',ready())
        marker,req,rf=self.reserve(current,[a,b],commit=False)
        self.assertEqual(marker['origins']['old']['source_run_id'],str(old[0]))
        self.assertEqual(marker['origins']['fresh']['source_run_id'],str(current[0]))
        self.db.rollback()
        self.assertIsNone(self.marker(current))
        self.assertEqual(self.state('old'),a.state)
        self.assertEqual(self.state('fresh'),b.state)
        marker,req,rf=self.reserve(current,[a,b])
        self.assertEqual(self.state('old').status,'RESERVED')
        self.assertEqual(self.state('fresh').evaluation_id,current[0])
        self.assertEqual(self.marker(current),marker)
        with self.assertRaisesRegex(Error,'EVALUATION_ALREADY_RECORDED'):
            self.reserve(current,[a,b])
        self.db.rollback()

    def test_partial_crawl_can_reserve_and_finish_mixed_evaluation(self):
        old = self.host(NOW-timedelta(hours=3),partial=True)
        host = self.host(partial=True)
        proc = dict(recovered=False,crawl_evidence_valid=False,member_count_verified=True,
                    member_scope_verified=True)
        for rid,_ in (old,host):
            self.db.execute(update(runs).where(runs.c.run_id==rid).values(
                crawl_status='PARTIAL',completion_reason='PAGE_LIMIT',metrics={'processing':proc}))
        self.db.commit()
        a=self.member(old,'old',ready(NOW-timedelta(hours=3),NOW))
        b=self.member(host,'fresh',ready())
        marker,req,rf=self.reserve(host,[a,b])
        result=self.complete(host,marker,req,rf,NOW+timedelta(seconds=5),
                             outcome=success(marker['candidate_ids']))
        self.assertEqual(result['status'],'VALID')
        self.assertEqual(self.state('old').status,'DECIDED')
        self.assertEqual(self.state('fresh').status,'DECIDED')
        row=self.db.execute(select(runs).where(runs.c.run_id==host[0])).mappings().one()
        self.assertEqual(row['crawl_status'],'PARTIAL')
        self.assertEqual(row['run_status'],'PARTIAL')
        self.db.rollback()

    def test_valid_decision_all_members_and_real_usage_no_replay(self):
        host=self.host()
        a=self.member(host,'a',ready())
        marker,req,rf=self.reserve(host,[a])
        result=self.complete(host,marker,req,rf,NOW+timedelta(seconds=5),outcome=success(marker['candidate_ids']))
        self.assertEqual(result['status'],'VALID')
        self.assertEqual(result['usage']['output_tokens'],32000)
        self.assertFalse(result['delivery_authorized'])
        self.assertEqual(self.state('a').status,'DECIDED')
        with self.assertRaisesRegex(Error,'EVALUATION_RESERVATION_CHANGED'):
            self.complete(host,marker,req,rf,NOW+timedelta(seconds=6))
        self.db.rollback()

    def test_three_plus_two_and_no_budget_reset(self):
        host=self.host()
        a=self.member(host,'a',ready())
        marker,req,rf=self.reserve(host,[a])
        for i in range(1,6):
            marker=self.complete(host,marker,req,rf,NOW+timedelta(seconds=i*10),retry=True)
        self.assertEqual(marker['status'],'FAILED')
        self.assertEqual([x['model'] for x in marker['attempts']],[PRIMARY]*3+[RESERVE]*2)
        later=NOW+timedelta(hours=3)
        newhost=self.host(later)
        a=self.reassess(a,later)
        with self.assertRaisesRegex(Error,'EVALUATION_BUDGET_EXHAUSTED'):
            self.reserve(newhost,[a],later,extra=2)  # cannot grant a new budget to an existing member
        self.db.rollback()
        self.assertIsNone(self.marker(newhost))
        self.assertEqual(self.state('a').evaluation_id,host[0])

    def test_successor_preserves_cumulative_counts_and_new_reference(self):
        host=self.host()
        a=self.member(host,'a',ready())
        marker,req,rf=self.reserve(host,[a])
        self.complete(host,marker,req,rf,NOW+timedelta(seconds=10))
        later=NOW+timedelta(hours=3)
        newhost=self.host(later)
        a=self.reassess(a,later)
        renewed=reference(later,version='bundle-b',checksum='e'*64)
        next_marker,req2,rf2=self.reserve(newhost,[a],later,reference_value=renewed)
        origin=next_marker['origins']['a']
        self.assertEqual(origin['predecessor'],str(host[0]))
        self.assertEqual(origin['prior_attempts'],{PRIMARY:1,RESERVE:0})
        self.assertEqual(origin['first_seen_at'],NOW.isoformat())
        self.assertEqual(origin['expires_at'],(NOW+timedelta(days=1)).isoformat())
        self.assertNotEqual(next_marker['reference'],rf)
        self.assertEqual(self.marker(host)['status'],'FAILED')

    def test_mixed_batch_with_previous_attempts_and_fresh(self):
        old=self.host()
        a=self.member(old,'old',ready())
        marker,req,rf=self.reserve(old,[a])
        self.complete(old,marker,req,rf,NOW+timedelta(seconds=10))
        later=NOW+timedelta(hours=3)
        current=self.host(later)
        a=self.reassess(a,later)
        b=self.member(current,'new',ready(later,later))
        marker,req,rf=self.reserve(current,[a,b],later)
        self.assertEqual(marker['origins']['old']['prior_attempts'][PRIMARY],1)
        self.assertEqual(marker['origins']['new']['prior_attempts'][PRIMARY],0)
        self.assertEqual(len(marker['candidate_ids']),2)

    def test_changed_reference_blocks_retry_and_valid_result(self):
        host=self.host()
        a=self.member(host,'a',ready())
        marker,req,rf=self.reserve(host,[a])
        changed=reference(NOW+timedelta(seconds=10),cut=NOW,version='new')
        result=self.complete(host,marker,req,changed,NOW+timedelta(seconds=10),retry=True,
            outcome=success(marker['candidate_ids']))
        self.assertEqual(result['reason'],'INPUT_CHANGED_AFTER_REQUEST')
        self.assertEqual(result['attempts'][0]['status'],'OK')
        self.assertEqual(self.state('a').status,'BLOCKED')
        self.assertEqual(len(result['attempts']),1)

    def test_unknown_reservation_never_replayed(self):
        host=self.host()
        a=self.member(host,'a',ready())
        marker,req,rf=self.reserve(host,[a])
        later=NOW+timedelta(hours=3)
        ledger.begin_write(self.db)
        with self.assertRaisesRegex(Error,'STOPPED_OWNER_REQUIRED'):
            ledger.mark_unknown(self.db,*host,marker,later)
        result=ledger.mark_unknown(self.db,*host,marker,later,stopped_owner_confirmed=True)
        self.db.commit()
        self.assertEqual(result['reason'],'REQUEST_OUTCOME_UNKNOWN')
        self.assertEqual(self.state('a').status,'OUTCOME_UNKNOWN')
        with self.assertRaises(Error):
            self.reassess(a,later)
        self.db.rollback()

    def test_shared_daily_minute_token_budget_old_and_new(self):
        old_record=dict(version=budget.LEDGER_VERSION,status='REQUEST_RESERVED',attempts=[
            dict(model=PRIMARY,requested_at=(NOW-timedelta(seconds=10)).isoformat(),input_bytes=100,status='RESERVED')])
        self.host(NOW-timedelta(seconds=10),metrics={budget.FIELD:old_record})
        host=self.host()
        a=self.member(host,'a',ready())
        marker,req,rf=self.reserve(host,[a],config=replace(CONFIG,rpd=1))
        self.assertEqual(marker['model'],RESERVE)
        self.assertEqual(budget.quota(self.db,replace(CONFIG,rpd=1),NOW,100),{PRIMARY:'RPD',RESERVE:'RPD'})
        self.assertEqual(budget.quota(self.db,replace(CONFIG,rpm=1),NOW,100),{PRIMARY:'RPM',RESERVE:'RPM'})
        self.assertEqual(budget.quota(self.db,replace(CONFIG,tpm=199),NOW,100),{PRIMARY:'TPM',RESERVE:'TPM'})
        self.db.rollback()

    def test_old_started_at_recent_ledger_update_is_charged(self):
        host=self.host(started=NOW-timedelta(hours=8))
        a=self.member(host,'a',ready())
        marker,req,rf=self.reserve(host,[a])
        q=budget.quota(self.db,replace(CONFIG,rpd=1),NOW,100)
        self.assertEqual(q[PRIMARY],'RPD')
        self.db.rollback()

    def test_bad_predecessor_counters_and_duplicate_source_rejected(self):
        old=self.host()
        a=self.member(old,'a',ready())
        marker,req,rf=self.reserve(old,[a])
        prior=self.complete(old,marker,req,rf,NOW+timedelta(seconds=10))
        row=self.db.execute(select(runs.c.metrics).where(runs.c.run_id==old[0])).scalar_one()
        corrupted=deepcopy(row);corrupted[budget.FIELD]['origins']['a']['prior_attempts'][PRIMARY]=2
        self.db.execute(update(runs).where(runs.c.run_id==old[0]).values(metrics=corrupted))
        self.db.commit()
        later=NOW+timedelta(hours=3)
        current=self.host(later)
        a=self.reassess(a,later)
        with self.assertRaisesRegex(Error,'EVALUATION_PREDECESSOR_UNVERIFIED'):
            self.reserve(current,[a],later)
        self.db.rollback()
        with self.assertRaisesRegex(Error,'EVALUATION_MEMBER_COVERAGE_INVALID'):
            self.reserve(current,[a,a],later)
        self.db.rollback()

    def test_ledger_required_and_fresh_transaction_required(self):
        host=self.host()
        a=self.member(host,'a',ready())
        with self.assertRaisesRegex(Error,'EVALUATION_LEDGER_REQUIRED'):
            advance(self.db,*[host[0],'a',a.state],'RESERVE',NOW,evaluation_id=host[0])
        with self.assertRaisesRegex(Error,'LEDGER_WRITE_TRANSACTION_REQUIRED'):
            ledger._reserve(self.db,*host,[a],{'candidates':[{'candidate_id':'c01'}]}, {'c01':'a'},
                reference(),CONFIG,NOW,size=100)

    def test_extra_policy_simulated_preserves_seven_total(self):
        host=self.host()
        a=self.member(host,'a',ready())
        marker,req,rf=self.reserve(host,[a],extra=2)
        for i in range(1,6):
            marker=self.complete(host,marker,req,rf,NOW+timedelta(seconds=i*10),retry=True)
        later=NOW+timedelta(hours=3)
        host2=self.host(later)
        a=self.reassess(a,later)
        marker,req,rf=self.reserve(host2,[a],later)
        for i in range(1,3):
            marker=self.complete(host2,marker,req,rf,later+timedelta(seconds=i*10),retry=True)
        self.assertEqual(marker['status'],'FAILED')
        self.assertEqual(len(marker['attempts']),2)
        later2=later+timedelta(hours=3)
        host3=self.host(later2)
        a=self.reassess(a,later2)
        with self.assertRaisesRegex(Error,'EVALUATION_BUDGET_EXHAUSTED'):
            self.reserve(host3,[a],later2,extra=2)
        self.db.rollback()

    def test_extra_attempts_only_after_five_in_prior_evaluations(self):
        host=self.host()
        a=self.member(host,'a',ready())
        marker,req,rf=self.reserve(host,[a],extra=ledger.APPROVED_EXTRA_ATTEMPTS)
        # One failed primary call in the first evaluation.
        self.complete(host,marker,req,rf,NOW+timedelta(seconds=10))
        later=NOW+timedelta(hours=3)
        host2=self.host(later)
        a=self.reassess(a,later)
        marker,req,rf=self.reserve(host2,[a],later)
        for i in range(1,5):
            marker=self.complete(host2,marker,req,rf,later+timedelta(seconds=i*10),retry=True)
        self.assertEqual(marker['status'],'FAILED')
        self.assertEqual([x['model'] for x in marker['attempts']],[PRIMARY]*2+[RESERVE]*2)
        later2=later+timedelta(hours=3)
        host3=self.host(later2)
        a=self.reassess(a,later2)
        self.assertEqual(ledger.remaining_models(self.db,a,CONFIG,later2),(PRIMARY,RESERVE))
        marker,req,rf=self.reserve(host3,[a],later2)
        self.assertEqual(marker['origins']['a']['prior_attempts'],{PRIMARY:3,RESERVE:2})
        for i in range(1,3):
            marker=self.complete(host3,marker,req,rf,later2+timedelta(seconds=i*10),retry=True)
        self.assertEqual(marker['status'],'FAILED')
        self.assertEqual(len(marker['attempts']),2)
        later3=later2+timedelta(hours=3)
        host4=self.host(later3)
        a=self.reassess(a,later3)
        self.assertEqual(ledger.remaining_models(self.db,a,CONFIG,later3),())
        with self.assertRaisesRegex(Error,'EVALUATION_BUDGET_EXHAUSTED'):
            self.reserve(host4,[a],later3)
        self.db.rollback()

    def test_budget_preselection_and_no_retry_on_invalid(self):
        host=self.host()
        a=self.member(host,'a',ready())
        self.assertEqual(ledger.remaining_models(self.db,a,CONFIG,NOW),(PRIMARY,RESERVE))
        marker,req,rf=self.reserve(host,[a])
        result=self.complete(host,marker,req,rf,NOW+timedelta(seconds=10),
                             outcome=failure('RESPONSE_SCHEMA_INVALID'),retry=True)
        self.assertEqual(len(result['attempts']),1)
        self.assertEqual(self.state('a').status,'BLOCKED')
        self.assertEqual(ledger.remaining_models(self.db,replace(a,state=self.state('a')),CONFIG,NOW+timedelta(seconds=10)),())

    def test_expired_member_cannot_reserve_or_extend_ttl(self):
        host=self.host()
        old=NOW-timedelta(days=1,seconds=1)
        state=ready(old,old)
        a=self.member(host,'a',state)
        with self.assertRaisesRegex(Error,'EVALUATION_MEMBER_NOT_READY'):
            self.reserve(host,[a])
        self.db.rollback()
        self.assertEqual(self.state('a').expires_at,old+timedelta(days=1))

    def test_same_request_hash_change_and_stale_owner_refused(self):
        host=self.host()
        a=self.member(host,'a',ready())
        marker,req,rf=self.reserve(host,[a])
        with self.assertRaisesRegex(Error,'EVALUATION_REQUEST_CHANGED'):
            self.complete(host,marker,dict(req,instruction='changed'),rf,NOW+timedelta(seconds=10))
        self.db.rollback()
        with self.assertRaisesRegex(Error,'EVALUATION_HOST_NOT_VERIFIED'):
            self.complete((host[0],uuid4()),marker,req,rf,NOW+timedelta(seconds=10))
        self.db.rollback()
        self.assertEqual(self.marker(host),marker)
        self.assertEqual(self.state('a').status,'RESERVED')

    def test_daily_quota_rejection_charges_and_selects_reserve(self):
        host=self.host()
        a=self.member(host,'a',ready())
        marker,req,rf=self.reserve(host,[a])
        marker=self.complete(host,marker,req,rf,NOW+timedelta(seconds=10),
                             outcome=failure('REQUEST_DAILY_QUOTA'),retry=True)
        self.assertEqual([x['model'] for x in marker['attempts']],[PRIMARY,RESERVE])
        self.assertEqual(budget.quota(self.db,CONFIG,NOW+timedelta(seconds=10),100)[PRIMARY],'RPD')
        self.db.rollback()
        result=self.complete(host,marker,req,rf,NOW+timedelta(seconds=20),
                             outcome=failure('REQUEST_DAILY_QUOTA'),retry=True)
        self.assertEqual(len(result['attempts']),2)
        self.assertEqual(result['status'],'FAILED')

    def test_retry_backoff_and_rolling_budget(self):
        host=self.host()
        a=self.member(host,'a',ready())
        marker,req,rf=self.reserve(host,[a])
        ledger.begin_write(self.db)
        with self.assertRaisesRegex(Error,'EVALUATION_BACKOFF_NOT_ELAPSED'):
            ledger._complete(self.db,*host,marker,failure(),req,rf,CONFIG,
                NOW+timedelta(seconds=1),NOW+timedelta(seconds=1),latency_seconds=1,retry=True)
        self.db.rollback()
        # Provider minute-quota response blocks the same-model retry even when
        # local RPM is not otherwise exhausted.
        result=self.complete(host,marker,req,rf,NOW+timedelta(seconds=10),
                             outcome=failure('REQUEST_MINUTE_QUOTA'),retry=True)
        self.assertEqual(result['status'],'FAILED')
        self.assertEqual(len(result['attempts']),1)
        self.assertEqual(budget.quota(self.db,CONFIG,NOW+timedelta(seconds=10),100)[PRIMARY],'RPM')
        self.db.rollback()

    def test_registration_values_and_reference_rejection_preserve_predecessor(self):
        initialized=registration_values(NOW,NOW,ttl_minutes=1440)
        self.assertEqual(initialized['opportunity_expires_at'],NOW+timedelta(days=1))
        host=self.host()
        a=self.member(host,'a',ready())
        marker,req,rf=self.reserve(host,[a])
        self.complete(host,marker,req,rf,NOW+timedelta(seconds=10))
        later=NOW+timedelta(hours=3)
        state=self.state('a')
        changed=advance(self.db,a.source_run_id,a.token,state,'REASSESS_RESULT',later,
                        reason='SHORTLIST_LIMIT',predecessor_id=state.evaluation_id)
        self.db.commit()
        self.assertEqual(changed.status,'NOT_SHORTLISTED')
        self.assertEqual(changed.evaluation_id,host[0])
        self.assertEqual(changed.expires_at,state.expires_at)

    def test_shared_budget_pacific_reset_and_malformed_pending_completion(self):
        # December PST: provider midnight is 08:00 UTC.
        prev=NOW.replace(hour=7,minute=59,second=30)
        self.host(prev,metrics={budget.FIELD:dict(version=budget.LEDGER_VERSION,
            status='REQUEST_RESERVED',attempts=[dict(model=PRIMARY,requested_at=prev.isoformat(),
                input_bytes=100,status='RESERVED')])})
        self.assertEqual(budget.quota(self.db,replace(CONFIG,rpd=1),prev+timedelta(seconds=10),100)[PRIMARY],'RPD')
        self.assertIsNone(budget.quota(self.db,replace(CONFIG,rpd=1),prev+timedelta(minutes=2),100)[PRIMARY])
        with self.assertRaisesRegex(budget.QuotaUnavailable,'QUOTA_LEDGER_UNVERIFIED'):
            budget.quota(self.db,CONFIG,prev+timedelta(minutes=2),100,pending_completion=('missing',{}))
        self.db.rollback()
