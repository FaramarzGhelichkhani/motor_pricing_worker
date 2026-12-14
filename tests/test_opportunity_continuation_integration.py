"""Repository integration gates for the draft, synthetic and offline only.

Uses the actual request builder/Validator, legacy quota entry point and market
SQL reader. The signed-bundle loader is deliberately mocked with synthetic
metadata here; its HMAC/file tests remain in the existing reference suite.
"""
from datetime import timedelta
import json
import os
import unittest
from unittest.mock import patch
from sqlalchemy import create_engine, update
from sqlalchemy.orm import Session
from opportunities import continuation_ledger as ledger, continuation_reference as ref
from opportunities import reranker as llm, llm_tracking as tr, enrichment as en, market as m
from opportunities.continuation_state import ContinuationUnavailable as Error
from opportunities import provider_budget as budget
import test_opportunity_continuation_ledger as base
from test_llm_reranker import fixture as request_fixture, response
from test_opportunity_market import create_market_tables, fixture as market_fixture, seed


class RealContractTests(unittest.TestCase):
    setUp = base.LedgerTests.setUp
    host = base.LedgerTests.host
    member = base.LedgerTests.member
    state = base.LedgerTests.state
    marker = base.LedgerTests.marker

    def prepare(self):
        now = base.NOW
        current = self.host(now)
        earlier = self.host(now-timedelta(hours=3),partial=True)
        config = llm.Config()
        req,mapping = llm.build_request(*request_fixture(2),config)
        tokens = list(mapping.values())
        members = [self.member(earlier,tokens[0],base.ready(now-timedelta(hours=3),now)),
                   self.member(current,tokens[1],base.ready(now,now))]
        rf = base.reference(now)
        ledger.begin_write(self.db)
        marker = ledger.reserve(self.db,*current,members,req,mapping,rf,config,now)
        self.db.commit()
        return current,marker,req,rf,config

    def test_existing_validator_and_legacy_quota_share_new_record(self):
        host,marker,req,rf,config = self.prepare()
        now = base.NOW+timedelta(seconds=5)
        self.assertEqual(tr._quota(self.db,config,now,100),budget.quota(self.db,config,now,100))
        self.db.rollback()
        ledger.begin_write(self.db)
        result = ledger.complete_reply(self.db,*host,marker,llm.Reply('OK',response(req),100,32000),
                                        req,rf,config,now,now,latency_seconds=2)
        self.db.commit()
        self.assertEqual(result['status'],'VALID')
        self.assertEqual(result['usage']['output_tokens'],32000)
        self.assertTrue(all(self.state(t).status=='DECIDED' for t in marker['candidate_ids'].values()))
        self.assertFalse(result['delivery_authorized'])

    def test_real_validator_rejects_invalid_even_with_retry_requested(self):
        host,marker,req,rf,config = self.prepare()
        now = base.NOW+timedelta(seconds=5)
        ledger.begin_write(self.db)
        result = ledger.complete_reply(self.db,*host,marker,llm.Reply('OK','{}',100,32000),
            req,rf,config,now,now,latency_seconds=2,retry=True)
        self.db.commit()
        self.assertEqual(result['status'],'FAILED')
        self.assertEqual(len(result['attempts']),1)
        self.assertTrue(all(self.state(t).status=='BLOCKED' for t in marker['candidate_ids'].values()))


class RealMarketReaderTests(unittest.TestCase):
    def test_actual_market_fingerprint_and_no_silent_reference_switch(self):
        engine = create_engine('sqlite:///:memory:')
        self.addCleanup(engine.dispose)
        create_market_tables(engine)
        db = Session(engine)
        self.addCleanup(db.close)
        now = base.NOW
        history,cell,pin = market_fixture(base.KEY,now.date(),now-timedelta(minutes=10),now+timedelta(hours=1))
        seed(db,history,cell)
        bundle = base.reference()['reference'].copy()
        publication_id = bundle.pop('publication_id')
        env = dict(WORKER_ENRICHMENT_MAX_AGE_MINUTES='180',OPPORTUNITY_RELEASE_PIN=json.dumps(pin))
        with patch.dict(os.environ,env),patch.object(en,'_load_pin',return_value=(bundle,publication_id)):
            frozen,_,_,cells,_,pinned = ref.load_current(db,evaluation_day=now.date(),cutoff=now,now=now,keys=[base.KEY])
            self.assertEqual(cells[base.KEY][0]['price_mid'],200000000)
            self.assertEqual(pinned,{base.KEY})
            self.assertEqual(ref.reload_frozen(db,frozen,now=now+timedelta(seconds=1),keys=[base.KEY])[0],frozen)
            self.assertFalse(db.in_transaction())
            db.execute(update(m.S).where(m.S.c.id==cell['id']).values(price_mid=201000000))
            db.commit()
            with self.assertRaisesRegex(Error,'REFERENCE_UNAVAILABLE_OR_UNVERIFIED'):
                ref.reload_frozen(db,frozen,now=now+timedelta(seconds=2),keys=[base.KEY])
            self.assertFalse(db.in_transaction())
