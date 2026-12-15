"""Synthetic Shadow dispatch: actual ledger, fake transport and prepared science.

The real scientific recheck is a separate full-checkout integration gate.
No provider key, network, production schema or Bale call.
"""
from datetime import timedelta
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from sqlalchemy import select
from core.crawl_schedule import SCHEDULE_VERSION
from core.operational_models import cycle_runs as runs
from opportunities import (continuation_dispatch as dispatch, continuation_cohort as cohort,
    continuation_ledger as ledger, continuation_recovery as recovery, reranker as llm,
    notification_outbox as outbox, notification_render as render)
from opportunities.continuation_state import ContinuationUnavailable as Error
import test_opportunity_continuation_ledger as base

ENV = dict(OPPORTUNITY_ENABLED='true',
           WORKER_ENRICHMENT_ENABLED='true', OPPORTUNITY_LLM_ENABLED='true',
           OPPORTUNITY_LLM_PROVIDER_APPROVED='true', OPPORTUNITY_SHADOW_MODE='true',
           WORKER_CRAWL_EIGHT_SLOTS_ENABLED='false')


class DispatchContracts(TestCase):
    def test_single_master_flag_and_independent_provider_gate(self):
        with patch.dict('os.environ', ENV, clear=True):
            self.assertTrue(dispatch._configuration_allowed())
            # The removed flag cannot override the master switch.
            with patch.dict('os.environ', {'WORKER_OPPORTUNITY_PREPARATION_ENABLED': 'false'}):
                self.assertTrue(dispatch._configuration_allowed())
            with patch.dict('os.environ', {'OPPORTUNITY_ENABLED': 'false',
                                          'WORKER_OPPORTUNITY_PREPARATION_ENABLED': 'true'}):
                self.assertFalse(dispatch._configuration_allowed())
            with patch.dict('os.environ', {'OPPORTUNITY_LLM_ENABLED': 'false'}):
                self.assertFalse(dispatch._configuration_allowed())
            with patch.dict('os.environ', {'OPPORTUNITY_LLM_PROVIDER_APPROVED': 'false'}):
                self.assertFalse(dispatch._configuration_allowed())

    def test_invalid_preparation_config_cannot_reserve_or_dispatch(self):
        db = Mock()
        transport = Mock()
        report = {'shortlist':[{'token':'a'}], 'ranking_configuration_status':'UNAVAILABLE'}
        with patch.dict('os.environ', ENV, clear=True), \
                patch.object(dispatch, '_prepared', return_value=({}, report)), \
                patch.object(dispatch, '_verified') as verify, \
                patch.object(dispatch, '_math_without_request',return_value=dispatch.blocked('PROVIDER_CONFIGURATION_INVALID')) as fallback:
            result = dispatch.run_shadow(db, None, config=llm.Config(), transport=transport)
        fallback.assert_called_once_with(db,None,'PROVIDER_CONFIGURATION_INVALID')
        self.assertEqual(result['reason'], 'PROVIDER_CONFIGURATION_INVALID')
        self.assertFalse(result['delivery_authorized'])
        verify.assert_not_called()
        transport.assert_not_called()
        db.commit.assert_not_called()

    def test_shared_caps_and_original_expiry(self):
        first = base.NOW-timedelta(hours=4)
        cards = [render.Candidate('legacy',first,'legacy'),
                 render.Candidate('mixed',first,'mixed',first+timedelta(hours=24))]
        selected,meta = outbox.select_opportunities(cards,[],0,base.NOW)
        self.assertEqual([c.token for c in selected],['mixed'])
        self.assertEqual(meta['expired_or_future'],1)
        parts = render.opportunity_parts(selected,base.NOW.date(),'09:00',None,'fixture')
        self.assertEqual(parts[0].expires_at,first+timedelta(hours=24))
        many = [render.Candidate(str(i),base.NOW,'card') for i in range(30)]
        self.assertEqual(len(outbox.select_opportunities(many,[],0,base.NOW)[0]),15)
        prior = [str(i) for i in range(29)]
        selected,meta = outbox.select_opportunities(many,prior,29,base.NOW)
        self.assertEqual([c.token for c in selected],['29'])
        self.assertEqual(meta['duplicate'],29)
        with self.assertRaises(outbox.OutboxUnavailable):
            outbox.select_opportunities(many,['x','x'],2,base.NOW)

    def test_independent_cards_preserve_each_review_deadline(self):
        first = base.NOW-timedelta(hours=1)
        cards = [render.Candidate('old',first,'old card',base.NOW),
                 render.Candidate('new',first,'new card',base.NOW+timedelta(hours=1))]
        parts = render.opportunity_parts(cards,base.NOW.date(),'09:00',2,'fixture',independent=True)
        self.assertEqual([p.tokens for p in parts],[('old',),('new',)])
        self.assertEqual([p.expires_at for p in parts],[base.NOW,base.NOW+timedelta(hours=1)])

    def test_expired_unsubmitted_member_does_not_break_reserved_subset_recheck(self):
        from uuid import uuid4
        import pandas as pd
        from opportunities.continuation_state import transition
        now=base.NOW
        run_id=uuid4()
        old=base.ready(now-timedelta(days=1),now)
        new=base.ready(now-timedelta(hours=1),now)
        frame=pd.DataFrame({'token':['old','new']})
        snapshot=SimpleNamespace(frame=frame,states={'old':old,'new':new},
            origins={'old':str(run_id),'new':str(run_id)},stopped={})
        report=dict(science_tokens=['old','new'],shortlist=[{'token':'old'},{'token':'new'}],
            input_contract=cohort.input_contract(frame),origins=snapshot.origins,
            member_revisions={'old':old.revision,'new':new.revision})
        later=now+timedelta(seconds=1)
        dispatch._verify_states(snapshot,report,{'run_id':run_id},None,later)
        snapshot.states['new']=transition(new,'RESERVE',later,evaluation_id=run_id)
        dispatch._verify_states(snapshot,report,{'run_id':run_id},{'candidate_ids':{'c01':'new'}},later)

    def test_math_shortlist_is_independent_of_model_budgets(self):
        cfg = SimpleNamespace(max_candidates=3)
        rows = [dict(token=t) for t in 'abcd']
        priced = {t:{'status':'SHORTLISTED'} for t in 'abcd'}
        counts = {}
        selected = cohort.submission_scope(rows,priced,counts,cfg)
        self.assertEqual([c['token'] for c in selected],['a','b','c'])
        self.assertEqual(priced['b']['status'],'SHORTLISTED')
        self.assertEqual(priced['d']['status'],'SHORTLIST_LIMIT')
        self.assertEqual(counts['SHORTLIST'],3)

    def test_initial_dispatch_reuses_preparation_and_rejects_changed_inputs(self):
        from uuid import uuid4
        import pandas as pd
        from opportunities import continuation_reference as ref, enrichment as en, runner as op, market as m
        now=base.NOW
        run_id=uuid4()
        state=base.ready()
        frame=pd.DataFrame({'token':['a'],'price':[180000000]})
        snapshot=cohort.Snapshot({'a':state},{'a':str(run_id)},frame,
            {'a':{'url':'original'}},{'a':{'outcome':'PROCESSED_OK'}},(),{})
        frozen=base.reference(now)
        report=dict(science_tokens=['a'],shortlist=[{'token':'a'}],max_candidates=30,
            input_contract=cohort.input_contract(frame),origins=snapshot.origins,
            member_revisions={'a':state.revision},observation_cutoff=now.isoformat(),
            canonical_sha256=cohort.canonical_hash(snapshot),watchlist_input_sha256=ref.digest('[]'),
            reference=frozen,reference_file_sha256=base.HASH)
        row=dict(run_id=run_id,operational_day=now.date())
        db=Mock()
        config=llm.Config()
        with patch.dict('os.environ',{'OPPORTUNITY_WATCHLIST':'[]'},clear=True), \
                patch.object(dispatch,'now_utc',return_value=now), \
                patch.object(m,'begin_read'),patch.object(cohort,'load_snapshot',return_value=snapshot), \
                patch.object(ref,'verify_current_reference',return_value=frozen) as verify, \
                patch.object(cohort,'scientific_inputs') as science, \
                patch.object(op,'_verified_candidates') as detector, \
                patch.object(en,'_load_reference') as load:
            prepared=(row,report)
            self.assertEqual(dispatch._verified_science(db,None,config,prepared=prepared)[3],frozen)
            snapshot.frame.loc[0,'price']+=1
            with self.assertRaisesRegex(Error,'MIXED_SCIENTIFIC_INPUT_CHANGED'):
                dispatch._verified_science(db,None,config,prepared=prepared)
            snapshot.frame.loc[0,'price']-=1
            snapshot.extras['a']['url']='changed'
            with self.assertRaisesRegex(Error,'MIXED_SCIENTIFIC_INPUT_CHANGED'):
                dispatch._verified_science(db,None,config,prepared=prepared)
            snapshot.extras['a']['url']='original'
            with patch.dict('os.environ',{'OPPORTUNITY_WATCHLIST':'[{}]'}), \
                    self.assertRaisesRegex(Error,'WATCHLIST_CHANGED'):
                dispatch._verified_science(db,None,config,prepared=prepared)
            verify.side_effect=Error('REFERENCE_FILE_CHANGED')
            with self.assertRaisesRegex(Error,'REFERENCE_FILE_CHANGED'):
                dispatch._verified_science(db,None,config,prepared=prepared)
            science.assert_not_called()
            detector.assert_not_called()
            load.assert_not_called()

    def test_recheck_uses_exact_inputs_without_repeating_science(self):
        from uuid import uuid4
        import pandas as pd
        from opportunities import enrichment as en, continuation_reference as ref
        from opportunities.continuation_state import transition
        now=base.NOW
        run_id=uuid4()
        state=base.ready()
        frame=pd.DataFrame({'token':['a'],'price':[180000000]})
        before=cohort.Snapshot({'a':state},{'a':str(run_id)},frame,{'a':{}},{'a':{}},(),{})
        after=cohort.Snapshot({'a':transition(state,'RESERVE',now,evaluation_id=run_id)},
            before.origins,frame.copy(),before.extras,before.health,(),{})
        report=dict(science_tokens=['a'],shortlist=[{'token':'a'}],input_contract=cohort.input_contract(frame),
            origins=before.origins,member_revisions={'a':state.revision},observation_cutoff=now.isoformat())
        frozen=base.reference(now)
        marker=dict(reference=frozen,candidate_ids={'c01':'a'},preparation_sha256=ref.digest(report))
        row=dict(run_id=run_id,operational_day=now.date(),trigger_type='MANUAL',schedule_version=SCHEDULE_VERSION,
            metrics={cohort.FIELD:report,'llm_reranking':marker})
        ctx=SimpleNamespace(valid=True,run_id=run_id,attempt_id=uuid4(),trigger_type='MANUAL',schedule_version=SCHEDULE_VERSION)
        db=Mock()
        with patch.dict('os.environ',{'OPPORTUNITY_WATCHLIST':'[]'},clear=True), \
                patch.object(dispatch,'now_utc',return_value=now), \
                patch.object(ref,'verify_current_reference',return_value=frozen), \
                patch.object(en,'_load_reference',side_effect=AssertionError('reference decoded again')), \
                patch.object(ledger,'begin_write'),patch.object(ledger,'_host',return_value=row), \
                patch.object(cohort,'load_snapshot',return_value=after) as read, \
                patch.object(cohort,'scientific_inputs') as science:
            self.assertEqual(dispatch._recheck(db,ctx,marker,(row,report,before),'[]')[1],frozen)
            read.assert_called_once()
            science.assert_not_called()
            after.frame.loc[0,'price']=181000000
            self.assertIsNone(dispatch._recheck(db,ctx,marker,(row,report,before),'[]')[1])
            science.assert_not_called()

    def test_deadline_and_no_extension(self):
        now = base.NOW
        m = dict(reference=base.reference(now),attempts=[{'requested_at':now.isoformat()}],
                 origins={'a':{'first_seen_at':(now-timedelta(hours=24)).isoformat(),
                               'expires_at':now.isoformat()}})
        dispatch.dispatch_deadline(m,now)
        with self.assertRaises(Error):
            dispatch.dispatch_deadline(m,now+timedelta(seconds=1))


    def test_reserved_batch_one_expired_member_does_not_block_live_members(self):
        now = base.NOW
        m = dict(reference=base.reference(now),attempts=[{'requested_at':now.isoformat()}],
                 origins={'old':{'first_seen_at':(now-timedelta(hours=24)).isoformat(),
                                 'expires_at':now.isoformat()},
                          'new':{'first_seen_at':(now-timedelta(hours=1)).isoformat(),
                                 'expires_at':(now+timedelta(minutes=1)).isoformat()}})
        dispatch.dispatch_deadline(m,now+timedelta(seconds=1))
        with self.assertRaises(Error):
            dispatch.dispatch_deadline(m,now+timedelta(minutes=2))


class ShadowDispatchTests(TestCase):
    setUp = base.LedgerTests.setUp
    host = base.LedgerTests.host
    member = base.LedgerTests.member
    state = base.LedgerTests.state
    marker = base.LedgerTests.marker

    def setup_driver(self, *, changed=False, strict=False):
        self.now = base.NOW
        self.config = llm.Config()
        self.report = dict(version=cohort.VERSION,status='COMPLETE',mode='SHADOW',
            evaluation_authorized=False,delivery_authorized=False,fallback_authorized=False,
            shortlist=[{'token':'a','economics':{'strict':strict,'paths':['RELATIVE']}}],
            evidence_hashes={'a':base.HASH})
        self.origin = self.host(metrics={cohort.FIELD:self.report,
                                          recovery.RECOVERY_FIELD:{'status':'COMPLETE',
                                              'preparation_sha256':dispatch.ref.digest(self.report)}})
        self.binding = self.member(self.origin,'a',base.ready())
        self.context = SimpleNamespace(run_id=self.origin[0],attempt_id=self.origin[1],
            valid=True,trigger_type='MANUAL',schedule_version=SCHEDULE_VERSION)
        self.request = dict(instruction=llm.PROMPT,candidates=[{'candidate_id':'c01'}])
        self.frozen = base.reference()
        def verify(db,context,config,*,prepared):
            row,report = prepared
            return row,report,SimpleNamespace(extras={}),self.request,{'c01':'a'}, {}, [self.binding], None
        def lock(db,context,verified,expected=None):
            return ledger._host(db,context.run_id,context.attempt_id),self.frozen
        def recheck(db,context,marker,verified,watchlist):
            ledger.begin_write(db)
            row = ledger._host(db,context.run_id,context.attempt_id)
            return (row,None,None) if changed else (row,self.frozen,verified[2])
        for p in (patch.dict('os.environ',ENV,clear=True),
                  patch.object(dispatch,'now_utc',side_effect=lambda:self.now),
                  patch.object(dispatch,'_verified',side_effect=verify),
                  patch.object(dispatch,'_locked',side_effect=lock),
                  patch.object(dispatch,'_recheck',side_effect=recheck),
                  patch.object(llm,'report_evidence',return_value={})):
            p.start()
            self.addCleanup(p.stop)

    def sleep(self, seconds):
        self.now += timedelta(seconds=seconds)

    def invoke(self, transport):
        return dispatch.run_shadow(self.db,self.context,config=self.config,transport=transport,sleep=self.sleep)

    def test_real_ledger_five_attempts_no_replay(self):
        self.setup_driver(strict=False)
        seen = []
        def transport(request,model,config):
            self.assertFalse(self.db.in_transaction())
            current = self.marker(self.origin)
            self.assertEqual(current['status'],'REQUEST_RESERVED')
            self.assertEqual(current['model'],model)
            self.assertEqual(current['origins']['a']['extra_attempts'],2)
            self.assertEqual(request,self.request)
            seen.append(model)
            return llm.Reply('UNAVAILABLE')
        result = self.invoke(transport)
        self.assertEqual(result['status'],'FAILED',result)
        self.assertEqual(seen,[base.PRIMARY]*3+[base.RESERVE]*2)
        self.assertEqual(result['fallback_ids'],['c01'])
        self.assertIsNone(result['decision'])
        self.assertEqual(self.state('a').status,'DECIDED')
        self.assertEqual(self.state('a').reason,'MATH_FALLBACK')
        self.assertEqual(self.invoke(transport),result)
        self.assertEqual(len(seen),5)

    def test_no_provider_request_records_math_and_does_not_consume_quota(self):
        from opportunities import provider_budget as budget
        self.setup_driver(strict=False)
        snapshot = SimpleNamespace(states={'a':self.binding.state},
            origins={'a':str(self.origin[0])},extras={})
        def science(db,context,config,expected=None,*,prepared=None):
            row,report = prepared
            return row,report,snapshot,self.frozen
        with patch.dict('os.environ',{'OPPORTUNITY_LLM_ENABLED':'false'}), \
                patch.object(dispatch,'_verified_science',side_effect=science), \
                patch.object(dispatch,'run_shadow') as provider:
            result = dispatch.run_configured_shadow(self.db,self.context)
            self.assertEqual(result['status'],'SKIPPED_PROVIDER',result)
            self.assertEqual(result['attempts'],[])
            self.assertEqual(result['fallback_ids'],['c01'])
            self.assertEqual(self.state('a').reason,'MATH_FALLBACK')
            self.assertEqual(dispatch.run_configured_shadow(self.db,self.context),result)
            provider.assert_not_called()
        self.assertEqual(budget.quota(self.db,self.config,self.now,100),
                         {self.config.model:None,self.config.reserve_model:None})
        self.db.rollback()

    def test_unknown_transport_can_fallback_without_replaying_provider(self):
        self.setup_driver(strict=False)
        provider = Mock(side_effect=RuntimeError('synthetic unknown transport'))
        result = self.invoke(provider)
        self.assertEqual(result['status'],'FAILED',result)
        self.assertEqual(result['fallback_ids'],['c01'])
        self.assertEqual(self.state('a').reason,'MATH_FALLBACK')
        self.assertEqual(self.invoke(provider),result)
        provider.assert_called_once()

    def test_unknown_transport_is_not_replayed(self):
        self.setup_driver(changed=True)
        provider = Mock(side_effect=RuntimeError('synthetic unknown transport'))
        result = self.invoke(provider)
        self.assertEqual(result['status'],'FAILED',result)
        self.assertEqual(self.state('a').status,'OUTCOME_UNKNOWN')
        self.assertEqual(self.invoke(provider),result)
        provider.assert_called_once()

    def test_unknown_reservation_commit_never_dispatches(self):
        self.setup_driver()
        provider = Mock()
        commit = self.db.commit
        def lose_ack():
            commit()
            raise OSError('synthetic lost ACK')
        with patch.object(self.db,'commit',side_effect=lose_ack):
            self.assertEqual(self.invoke(provider)['status'],'BLOCKED')
        self.assertEqual(self.marker(self.origin)['status'],'REQUEST_RESERVED')
        self.assertEqual(self.invoke(provider)['reason'],'REQUEST_OUTCOME_UNKNOWN')
        provider.assert_not_called()

    def test_reference_change_after_valid_reply_blocks_acceptance(self):
        self.setup_driver(changed=True,strict=True)
        response = json.dumps(base.success({'c01':'a'})['decision'],ensure_ascii=False)
        provider = Mock(return_value=llm.Reply('OK',response,100,32000))
        result = self.invoke(provider)
        self.assertEqual(result['status'],'FAILED',result)
        self.assertEqual(result['reason'],'INPUT_CHANGED_AFTER_REQUEST')
        self.assertEqual(result['fallback_ids'],[])
        self.assertEqual(result['usage']['output_tokens'],32000)
        self.assertIsNone(result['decision'])
        provider.assert_called_once()

    def test_valid_reply_is_terminal_and_manual_preview_skipped(self):
        self.setup_driver(strict=False)
        response = json.dumps(base.success({'c01':'a'})['decision'],ensure_ascii=False)
        provider = Mock(return_value=llm.Reply('OK',response,100,32000))
        result = self.invoke(provider)
        self.assertEqual(result['status'],'VALID',result)
        self.assertEqual(result['notification_preview']['status'],'SKIPPED')
        self.assertEqual(result['fallback_ids'],[])
        self.assertEqual(self.state('a').status,'DECIDED')
        self.assertEqual(self.invoke(provider),result)
        provider.assert_called_once()

    def test_delivery_metadata_failure_cannot_block_valid_evaluation(self):
        from opportunities import notification_live as live
        self.setup_driver()
        reply = json.dumps(base.success({'c01':'a'})['decision'],ensure_ascii=False)
        provider = Mock(return_value=llm.Reply('OK',reply,100,32000))
        with patch.dict('os.environ',{'OPPORTUNITY_SEND_ENABLED':'true','OPPORTUNITY_SHADOW_MODE':'false'}), \
                patch.object(live,'delivery_intent',side_effect=RuntimeError('synthetic notification failure')):
            result = self.invoke(provider)
        self.assertEqual(result['status'],'VALID',result)
        self.assertNotIn('delivery_ready',result)
        self.assertEqual(self.state('a').status,'DECIDED')
        provider.assert_called_once()

    def test_delivery_seal_failure_keeps_scientific_result(self):
        from opportunities import notification_live as live
        self.setup_driver()
        reply = json.dumps(base.success({'c01':'a'})['decision'],ensure_ascii=False)
        provider = Mock(return_value=llm.Reply('OK',reply,100,32000))
        def fail(final,*args):
            final['delivery_ready']={'incomplete':True}
            raise RuntimeError('synthetic seal error')
        with patch.dict('os.environ',{'OPPORTUNITY_SEND_ENABLED':'true','OPPORTUNITY_SHADOW_MODE':'false'}), \
                patch.object(live,'delivery_intent',return_value={'synthetic':True}), \
                patch.object(live,'seal_delivery',side_effect=fail):
            result = self.invoke(provider)
        self.assertEqual(result['status'],'VALID',result)
        self.assertNotIn('delivery_ready',result)
        self.assertEqual(self.state('a').status,'DECIDED')
        provider.assert_called_once()
