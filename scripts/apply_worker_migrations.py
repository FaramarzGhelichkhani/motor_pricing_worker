"""Manual Worker SQL migration runner. Place in repository scripts/.

Default is read-only inspection; application requires explicit endpoint,
observed starting version, stopped writers and --apply. Never run at startup.
"""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MIGRATIONS = (
    '001_worker_cycle_tracking.sql',
    '002_worker_processing_completion.sql',
    '003_notification_outbox.sql',
    '004_opportunity_continuation_members.sql',
    '005_continuation_shortlist_state.sql',
)
RUNS = 'worker_cycle_runs'
MEMBERS = 'worker_cycle_members'
OUTBOX = 'notification_outbox'
MANAGED = (RUNS, MEMBERS, OUTBOX)
COLUMNS = {
    RUNS: set('run_id job_name scheduled_slot trigger_type schedule_version operational_day attempt_id tracking_integrity run_status crawl_status processing_status evaluation_status started_at crawl_finished_at finished_at completion_reason failure_stage error_code metrics created_at updated_at'.split()),
    MEMBERS: set('run_id token first_seen_at registered_at processing_status'.split()),
    OUTBOX: set('id event_key event_type run_id operational_day destination_key part_number total_parts opportunity_count candidate_tokens selection_metadata payload payload_hash archived_at delivery_attempt_id status attempt_count next_attempt_at lease_until expires_at provider_message_id last_error_code created_at sent_at updated_at'.split()),
}
OPP_COLUMNS = set('opportunity_expires_at opportunity_updated_at opportunity_stage opportunity_status opportunity_reason opportunity_revision opportunity_evaluation_id'.split())
BASE_CONSTRAINTS = {
    RUNS: set('worker_cycle_runs_pkey uq_worker_cycle_slot ck_worker_cycle_trigger ck_worker_cycle_integrity ck_worker_cycle_run_status ck_worker_cycle_crawl_status ck_worker_cycle_times'.split()),
    MEMBERS: set('worker_cycle_members_pkey worker_cycle_members_run_id_fkey uq_worker_cycle_member_token'.split()),
    OUTBOX: set('notification_outbox_pkey notification_outbox_event_key_key notification_outbox_run_id_fkey'.split()),
}
BASE_INDEXES = {RUNS: {'idx_worker_cycle_day_job'}, MEMBERS: set(), OUTBOX: {'idx_notification_day', 'idx_notification_dispatch'}}
LOCK_KEY = 730052  # Serialize instances of this manual runner only.


class Refused(RuntimeError):
    pass


def expected(version):
    tables = set() if version == 0 else {RUNS, MEMBERS}
    if version >= 3:
        tables.add(OUTBOX)
    columns = {t: COLUMNS[t].copy() for t in tables}
    constraints = {t: BASE_CONSTRAINTS[t].copy() for t in tables}
    indexes = {t: BASE_INDEXES[t].copy() for t in tables}
    if version >= 2:
        columns[RUNS].add('process_finished_at')
        constraints[RUNS].update({'ck_worker_cycle_processing_status', 'ck_worker_cycle_success_evidence'})
        constraints[MEMBERS].add('ck_worker_cycle_member_processing_status')
    if version >= 4:
        columns[MEMBERS].update(OPP_COLUMNS)
        indexes[MEMBERS].add('idx_worker_member_opportunity_due')
        constraints[MEMBERS].add('ck_worker_member_opportunity_state_v2' if version == 5 else 'ck_worker_member_opportunity_state')
    return tables, columns, constraints, indexes


def classify(tables, columns, constraints, indexes):
    """Recognize migration prefix by catalog markers, not full DDL equivalence."""
    for v in range(6):
        ts, cs, ks, ix = expected(v)
        if tables != ts or columns != cs:
            continue
        if not all(ks[t] <= constraints.get(t, set()) and ix[t] <= indexes.get(t, set()) for t in ts):
            continue
        if MEMBERS in ts:
            actual = constraints.get(MEMBERS, set())
            known = {'ck_worker_member_opportunity_state', 'ck_worker_member_opportunity_state_v2', 'ck_worker_cycle_member_processing_status'}
            if actual & known != ks[MEMBERS] & known:
                continue
        if RUNS in ts:
            actual = constraints.get(RUNS, set())
            known = {'ck_worker_cycle_processing_status', 'ck_worker_cycle_success_evidence'}
            if actual & known != ks[RUNS] & known:
                continue
        return v
    raise Refused('SCHEMA_PREFIX_UNRECOGNIZED: inspect catalog; no automatic repair')


def inspect_version(cur):
    cur.execute("""SELECT c.relname, c.relkind FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                   WHERE n.nspname='public' AND c.relname=ANY(%s)""", (list(MANAGED),))
    table_rows = cur.fetchall()
    if any(kind != 'r' for _, kind in table_rows):
        raise Refused('UNEXPECTED_RELATION_TYPE')
    tables = {name for name, _ in table_rows}
    columns = {t: set() for t in tables}
    constraints = {t: set() for t in tables}
    indexes = {t: set() for t in tables}
    cur.execute("""SELECT c.relname, a.attname FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                   JOIN pg_attribute a ON a.attrelid=c.oid
                   WHERE n.nspname='public' AND c.relname=ANY(%s) AND a.attnum>0 AND NOT a.attisdropped""", (list(tables),))
    for t, name in cur.fetchall():
        columns[t].add(name)
    cur.execute("""SELECT c.relname, k.conname, k.convalidated FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                   JOIN pg_constraint k ON k.conrelid=c.oid WHERE n.nspname='public' AND c.relname=ANY(%s)""", (list(tables),))
    for t, name, valid in cur.fetchall():
        if not valid:
            raise Refused('UNVALIDATED_CONSTRAINT: ' + t + '.' + name)
        constraints[t].add(name)
    cur.execute("""SELECT c.relname, i.relname, x.indisvalid, x.indisready FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                   JOIN pg_index x ON x.indrelid=c.oid JOIN pg_class i ON i.oid=x.indexrelid
                   WHERE n.nspname='public' AND c.relname=ANY(%s)""", (list(tables),))
    for t, name, valid, ready in cur.fetchall():
        if not valid or not ready:
            raise Refused('UNVALIDATED_INDEX: ' + t + '.' + name)
        indexes[t].add(name)
    return classify(tables, columns, constraints, indexes)


def connection_args(args):
    from dotenv import dotenv_values
    from sqlalchemy.engine import make_url
    variable = 'PHASE1A_TEST_DATABASE_URL' if args.test_database else 'DATABASE_URL'
    value = os.environ.get(variable)
    if value is None:
        value = dotenv_values(ROOT / '.env', interpolate=False).get(variable)
    try:
        url = make_url(value)
        if (url.drivername not in ('postgresql', 'postgresql+psycopg2') or
                url.database != args.expected_db or url.host != args.expected_host or
                (url.port or 5432) != args.expected_port or not url.username or not url.password or
                set(url.query) - {'sslmode'} or
                ('sslmode' in url.query and url.query['sslmode'] not in ('disable', 'allow', 'prefer', 'require', 'verify-ca', 'verify-full'))):
            raise ValueError
        kw = dict(host=url.host, port=url.port or 5432, dbname=url.database,
                  user=url.username, password=url.password, connect_timeout=10)
        if 'sslmode' in url.query:
            kw['sslmode'] = url.query['sslmode']
        return kw
    except Exception:
        raise Refused('DSN_ENDPOINT_OR_OPTIONS_MISMATCH') from None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--expected-host', required=True)
    p.add_argument('--expected-port', required=True, type=int)
    p.add_argument('--expected-db', required=True, choices=('workerdbtzf_db', 'phase1a_test'))
    p.add_argument('--test-database', action='store_true')
    p.add_argument('--apply', action='store_true')
    p.add_argument('--from-version', type=int, choices=range(6))
    p.add_argument('--all-writers-stopped', action='store_true')
    args = p.parse_args(argv)
    if args.test_database != (args.expected_db == 'phase1a_test'):
        p.error('Test database requires --test-database and the dedicated test DSN')
    if not 1 <= args.expected_port <= 65535:
        p.error('Invalid port')
    if args.apply and (args.from_version is None or not args.all_writers_stopped):
        p.error('--apply requires --from-version and --all-writers-stopped')
    conn = None
    phase = 'preflight'
    try:
        kw = connection_args(args)
        import psycopg2
        conn = psycopg2.connect(**kw)
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute('SELECT current_database(), current_user')
            database, user = cur.fetchone()
            if database != args.expected_db or user != kw['user']:
                raise Refused('CONNECTED_DATABASE_OR_ROLE_MISMATCH')
            if args.apply:
                cur.execute('SELECT pg_try_advisory_lock(%s)', (LOCK_KEY,))
                if not cur.fetchone()[0]:
                    raise Refused('MIGRATION_LOCK_BUSY')
            if not args.test_database:
                cur.execute("SELECT to_regclass('public.raw_listings') IS NOT NULL, to_regclass('public.processed_listings') IS NOT NULL")
                if not all(cur.fetchone()):
                    raise Refused('WORKER_CANONICAL_TABLES_MISSING')
            version = inspect_version(cur)
            print(f'Database: {database} | migration marker version: {version:03d}')
            for i, name in enumerate(MIGRATIONS, 1):
                print(f'{name}: {"PRESENT (markers)" if i <= version else "PENDING"}')
            if not args.apply:
                print('CHECK ONLY: no schema changes; marker check is not a full drift audit')
                return 0
            if version != args.from_version:
                raise Refused('START_VERSION_MISMATCH')
            # Read all pending scripts before the first schema change.
            scripts = [(i, name, (ROOT / 'migrations' / name).read_text(encoding='utf-8'))
                       for i, name in enumerate(MIGRATIONS, 1) if i > version]
            for i, name, sql in scripts:
                phase = name
                print(f'Applying {name}', flush=True)
                cur.execute(sql)  # Existing reviewed script owns BEGIN/COMMIT and timeouts.
                if inspect_version(cur) != i:
                    raise Refused('POST_MIGRATION_MARKER_MISMATCH')
                print(f'{name}: COMMITTED; catalog markers verified', flush=True)
            print('Migration marker version 005 verified; no scheduler enabled')
            return 0
    except Refused as exc:
        print(f'REFUSED [{phase}]: {exc}', file=sys.stderr)
        return 1
    except Exception as exc:
        # Avoid dumping connection strings or server errors that may include secrets.
        print(f'UNCONFIRMED [{phase}]: {type(exc).__name__}; SQLSTATE={getattr(exc, "pgcode", None)}', file=sys.stderr)
        print('Do not replay automatically. Recheck schema and server logs first.', file=sys.stderr)
        return 1
    finally:
        if conn is not None:
            conn.close()  # Rolls back an open transaction and releases session lock.


if __name__ == '__main__':
    sys.exit(main())
