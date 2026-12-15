"""Read existing metrics only. Missing observations are never invented as zero."""
from collections import Counter
from datetime import date, datetime, timedelta, time
from core.crawl_schedule import SLOTS, SCHEDULE_VERSION, active_version, slots_for
from .notification_render import TEHRAN, aware, safe
from .bale import MAX_TEXT, text_units


def expected_slots(day, version=None):
    return {s: datetime.combine(day + timedelta(days=s == '00:00'),
                                time.fromisoformat(s), tzinfo=TEHRAN) for s in slots_for(version or active_version())}


def report_version(rows):
    versions = {r['schedule_version'] for r in rows if r['trigger_type'] == 'SCHEDULED'}
    if len(versions) > 1:
        raise ValueError('MIXED_SCHEDULE_DAY')
    version = next(iter(versions), active_version())
    slots_for(version)
    return version


def slot_rows(day, rows):
    version = report_version(rows)
    slots = expected_slots(day, version)
    result = {}
    for row in rows:
        if row['trigger_type'] != 'SCHEDULED':
            continue
        if row['schedule_version'] != version or row['operational_day'] != day:
            raise ValueError('SCHEDULE_CONTRACT_CHANGED')
        stamp = aware(row['scheduled_slot']).astimezone(TEHRAN)
        slot = stamp.strftime('%H:%M')
        if slot not in slots or stamp != slots[slot] or slot in result:
            raise ValueError('SLOT_EVIDENCE_INVALID')
        result[slot] = row
    return result


def lookup(row, *path):
    value = row
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def number(value):
    return str(round(value, 2)) if type(value) in (int, float) and 0 <= value < 1e15 else 'نامشخص'


def total(rows, *path):
    values = [lookup(r, *path) for r in rows]
    valid = [v for v in values if type(v) in (int, float) and 0 <= v < 1e15]
    if not valid:
        return 'نامشخص'
    return number(sum(valid)) + (f' ({len(valid)}/{len(rows)} نوبت دارای داده)' if len(valid) != len(rows) else '')


def critical_text(assessment, slot):
    if not isinstance(assessment, dict) or assessment.get('severity') != 'CRITICAL':
        return None
    lines = [' *هشدار بحرانی سلامت استخراج دیوار* ', f'نوبت: {safe(slot, 16)}',
             'اختلال محتمل؛ تغییر ساختار دیوار هنوز قطعی نیست.',
             'اثر: ارزیابی فرصت متکی به داده آسیب‌دیده متوقف شود.']
    for code in assessment.get('reason_codes', [])[:8]:
        lines.append(safe(code, 100))
    for field in ('extraction_errors', 'price_source'):
        r = lookup(assessment, 'rates', field)
        if isinstance(r, dict):
            lines.append(f'{field}: {number(r.get("affected"))}/{number(r.get("n"))}؛ '
                         f'baseline: {number(r.get("baseline_n"))}')
    lines.append('اقدام: بررسی پاسخ‌های لیست و جزئیات و سلامت Collector.')
    return '\n'.join(lines)


def _report_metrics(row):
    """Project mixed preparation into the report's existing statistics fields."""
    metrics = row.get('metrics', {})
    if not isinstance(metrics,dict):
        return {}
    mixed = metrics.get('continuation_preparation')
    if 'opportunity' not in metrics and isinstance(mixed,dict):
        frozen = mixed.get('reference') or {}
        opp = dict(mixed,release=frozen.get('release'),
            reference=frozen.get('reference') or mixed.get('enrichment_reference'))
        origins = mixed.get('origins')
        shortlist = mixed.get('shortlist')
        if row.get('run_id') is not None and isinstance(origins,dict) and isinstance(shortlist,list) and all(
                isinstance(c,dict) and c.get('token') in origins for c in shortlist):
            host = str(row['run_id'])
            opp['fresh_shortlist'] = sum(origins[c['token']]==host for c in shortlist)
            opp['recovered_shortlist'] = len(shortlist)-opp['fresh_shortlist']
        llm = metrics.get('llm_reranking') or {}
        mapping = llm.get('candidate_ids')
        if row.get('run_id') is not None and llm.get('status')=='VALID' and isinstance(mapping,dict) and isinstance(origins,dict) and all(
                token in origins for token in mapping.values()):
            opp['fresh_ranked'] = sum(origins[token]==str(row['run_id']) for token in mapping.values())
            opp['recovered_ranked'] = len(mapping)-opp['fresh_ranked']
        return dict(metrics,opportunity=opp)
    return metrics


def _snapshot_dates(opportunity):
    """Use only the dates actually recorded on shortlisted price cells."""
    shortlist = lookup(opportunity, 'shortlist')
    if not isinstance(shortlist, list) or not shortlist:
        return 'بدون shortlist' if shortlist == [] and opportunity.get('status') == 'COMPLETE' else 'نامشخص'
    dates, unknown = set(), False
    for candidate in shortlist:
        value = lookup(candidate, 'economics', 'cell', 'snapshot_date')
        try:
            dates.add(date.fromisoformat(value).isoformat())
        except (ValueError, TypeError):
            unknown = True
    values = sorted(dates)
    if unknown:
        values.append('نامشخص')
    return '، '.join(values)


def daily_text(day, rows, outbox_rows, *, shadow, late_previous=None):
    slots = slot_rows(day, rows)
    schedule_slots = slots_for(report_version(rows))
    metrics = [_report_metrics(slots[s]) for s in schedule_slots if s in slots and isinstance(slots[s].get('metrics'), dict)]
    statuses = Counter()
    summaries = []
    health_lines = []
    for slot in schedule_slots:
        r = slots.get(slot)
        status = r['run_status'] if r else 'MISSED'
        if r and (r.get('finished_at') is None or status == 'RUNNING'):
            status = 'UNFINISHED'
        statuses[status] += 1
        m = _report_metrics(r) if r else {}
        llm = lookup(m, 'llm_reranking') or {}
        opp = lookup(m, 'opportunity') or {}
        severity = lookup(m, 'health', 'assessment', 'severity') or 'نامشخص'
        summaries.append(f'{slot}: {status} | جدید {number(m.get("inserted_tokens"))} | '
                         f'ریاضی {number(lookup(opp, "counts", "QUALIFIED"))} | '
                         f'LLM {safe(llm.get("status") or lookup(m,"post_processing","ranking_status"), 24)} | {safe(severity, 24)}'
                         + (f' | جایگزین علمی و ریاضی {len(llm["fallback_ids"])}' if llm.get('fallback_ids') else ''))
        if (lookup(m,'post_processing','recovery_status') == 'UNAVAILABLE'
                or lookup(m,'continuation_recovery','recovery_status') == 'UNAVAILABLE'
                or lookup(m,'post_processing','backlog_status') == 'UNAVAILABLE'):
            summaries.append(f'{slot}: Recovery/Backlog ناقص؛ آمار ناقص قطعی تلقی نشود')
        if severity in ('WARNING', 'CRITICAL'):
            a = lookup(m, 'health', 'assessment')
            health_lines.append(f'{slot}: {safe(severity)}؛ ' +
                                '، '.join(safe(x, 65) for x in a.get('reason_codes', [])[:4]))
            for k, v in (a.get('rates') or {}).items():
                if isinstance(v, dict) and (k.upper() in ' '.join(a.get('reason_codes', []))):
                    rate = v.get('rate')
                    br = v.get('baseline_rate')
                    health_lines.append(f'{safe(k, 24)}: {number(v.get("affected"))}/{number(v.get("n"))}؛ '
                                        f'نرخ {number(rate*100 if type(rate) in (int,float) else None)}٪ / '
                                        f'پایه {number(br*100 if type(br) in (int,float) else None)}٪ '
                                        f'(n={number(v.get("baseline_n"))})')
    deliveries = Counter()
    messages = Counter()
    selection = Counter()
    for e in outbox_rows:
        if e['event_type'] == 'OPPORTUNITY':
            deliveries[e['status']] += e['opportunity_count']
            selection.update(e.get('selection_metadata') or {})
        if e['event_type'] != 'DAY_CLOSED':
            messages[e['status']] += 1
    reserved_runs = {e.get('run_id') for e in outbox_rows if e['event_type']=='OPPORTUNITY'}
    unreserved = sum(r.get('run_id') not in reserved_runs
                     and isinstance(lookup(r,'metrics','llm_reranking','delivery_ready'),dict)
                     for r in slots.values())
    attempts = [a for m in metrics for a in (lookup(m, 'llm_reranking', 'attempts') or [])]
    models = Counter(a.get('model', 'UNKNOWN') for a in attempts)
    usage = {k: total([a.get('usage', {}) for a in attempts], k) for k in ('input_tokens', 'output_tokens')}
    rss = [lookup(m, 'health', 'stages', stage, 'process_peak_rss_bytes')
           for m in metrics for stage in ('crawl', 'processing')]
    rss += [lookup(m,'post_processing','peak_rss_bytes') for m in metrics]
    rss = [v for v in rss if type(v) is int and v >= 0]
    lines = [' *گزارش روزانه همراه موتور* ', f'روز عملیاتی تهران: {day.isoformat()}',
             'پیش‌نمایش Shadow؛ هیچ ارسال واقعی انجام نشده' if shadow else 'وضعیت تحویل در لحظه بستن گزارش',
             'وضعیت: ' + ('نیازمند بررسی' if health_lines or statuses['SUCCESS'] != len(schedule_slots) else 'همه نوبت‌ها موفق؛ سلامت جداگانه بررسی شود')]
    if health_lines:
        lines += ['هشدار سلامت؛ بررسی داده و توقف ارزیابی آسیب‌دیده:'] + health_lines
    lines += ['────────────────', f'نوبت‌ها ({len(schedule_slots)} مورد مورد انتظار)'] + summaries
    lines += ['────────────────', 'کرال',
              f'صفحات کامل: {total(metrics, "pages_completed")} | آگهی جدید: {total(metrics, "inserted_tokens")}',
              f'جزئیات حل‌نشده: {total(metrics, "detail_transient_unresolved")} | retry: {total(metrics, "retry_attempts")}',
              f'خطای صفحه: {total(metrics, "page_failures")} | schema: {total(metrics, "schema_failures")}',
              'پردازش (اعضای نوبت‌ها)',
              f'نهایی: {total(metrics, "processing", "member_finalized")} | معتبر: {total(metrics, "processing", "member_outcomes", "PROCESSED_OK")}',
              f'رد محلی: {total(metrics, "processing", "member_outcomes", "LOCAL_REJECTED")} | نامعتبر: {total(metrics, "processing", "member_outcomes", "INVALID_AD")}',
              f'قرنطینه: {total(metrics, "processing", "member_outcomes", "QUARANTINE")} | DB failed: {total(metrics, "processing", "member_outcomes", "DB_FAILED")}',
              f'Backlog داخل پردازش اصلی: {total(metrics, "processing", "backlog_finalized")}',
              f'Backlog عمومی بعد از چرخه: تلاش {total(metrics, "post_processing", "backlog_attempted")} | نهایی {total(metrics, "post_processing", "backlog_finalized")}',
              f'Recovery: انتخاب {total(metrics, "post_processing", "recovery_selected")} | تلاش {total(metrics, "post_processing", "recovery_attempted")} | نهایی با شاهد {total(metrics, "post_processing", "recovery_finalized")}',
              f'صف باقی‌مانده (آخرین snapshot): {number(lookup(metrics[-1], "processing", "global_pending_at_finalization") if metrics else None)}',
              f'پاسخ خالی AI (تعداد تلاش آگهی): {total(metrics, "processing", "attempt_metrics", "attempts", "ai_empty_response")}',
              'فرصت‌های خرید',
              f'عبور فیلتر اولیه: {total(metrics, "opportunity", "hard_filter_pass_count")} | تطبیق معتبر: {total(metrics, "opportunity", "counts", "BASE")}',
              f'ریاضی: {total(metrics, "opportunity", "counts", "QUALIFIED")} | shortlist: {total(metrics, "opportunity", "counts", "SHORTLIST")}',
              f'Shortlist جدید: {total(metrics, "opportunity", "fresh_shortlist")} | بازیابی‌شده: {total(metrics, "opportunity", "recovered_shortlist")}',
              f'LLM معتبر جدید: {total(metrics, "opportunity", "fresh_ranked")} | بازیابی‌شده: {total(metrics, "opportunity", "recovered_ranked")}',
              f'رزروشده: {sum(deliveries.values())}/30 | ارسال‌شده: {deliveries["SENT"]} | نامشخص: {deliveries["UNKNOWN"]}',
              f'ناموفق: {deliveries["FAILED"]} | منقضی: {deliveries["EXPIRED"]} | لغو: {deliveries["CANCELLED"]}',
              f'حذف سهمیه: {selection["quota_excluded"]} | سقف نوبت: {selection["run_limit_excluded"]} | تکراری: {selection["duplicate"]}',
              f'کاندیدای LLM: {total(metrics, "llm_reranking", "notification_preview", "ranked_count")} | پیش‌نمایش: {total(metrics, "llm_reranking", "notification_preview", "selected_count")}',
              'Fallback ریاضی: فعال نیست',
              'LLM فرصت‌ها',
              'درخواست رزروشده: ' + (', '.join(f'{safe(k,50)}={v}' for k,v in sorted(models.items())) if models else 'داده ثبت نشده'),
              f'ورودی: {usage["input_tokens"]} | خروجی: {usage["output_tokens"]}',
              'هزینه واقعی و توکن Processor: نامشخص',
              'سلامت و عملکرد',
              f'خطای استخراج: {total(metrics, "health", "members", "unique_affected", "extraction_errors")} | فقدان قیمت: {total(metrics, "health", "members", "unique_affected", "price_source")}',
              f'مدل: {total(metrics, "health", "members", "unique_affected", "brand_model_raw")} | کارکرد: {total(metrics, "health", "members", "unique_affected", "mileage")} | سال: {total(metrics, "health", "members", "unique_affected", "production_year")}',
              f'برابری تاریخ با پیش‌فرض (صرفاً نشانه): {total(metrics, "health", "members", "unique_affected", "default_date_signal")}',
              f'کرال wall: {total(metrics, "health", "stages", "crawl", "wall_seconds")}s | پردازش wall: {total(metrics, "health", "stages", "processing", "wall_seconds")}s',
              f'کرال CPU: {total(metrics, "health", "stages", "crawl", "cpu_seconds")}s | پردازش CPU: {total(metrics, "health", "stages", "processing", "cpu_seconds")}s',
              f'پس از پردازش اصلی (Recovery/LLM/Backlog) wall: {total(metrics, "post_processing", "wall_seconds")}s | CPU: {total(metrics, "post_processing", "cpu_seconds")}s',
              f'Peak RSS فرایند: {number(max(rss)/1048576 if rss else None)} MiB',
              f'پیام‌های SENT/UNKNOWN/FAILED: {messages["SENT"]}/{messages["UNKNOWN"]}/{messages["FAILED"]}',
              'تاریخ Snapshot قیمت‌های shortlist / Reference:']
    if not shadow and unreserved:
        lines.append(f'نتیجه معتبر ارسال‌پذیر بدون رزرو: {unreserved} نوبت')
    for slot in schedule_slots:
        m = _report_metrics(slots.get(slot, {}))
        opportunity = lookup(m, 'opportunity')
        snapshots = _snapshot_dates(opportunity)
        ref = lookup(opportunity, 'reference', 'reference_version')
        lines.append(f'{slot}: snapshot {snapshots} | reference {safe(ref,40)}')
    if late_previous is not None:
        lines.append(f'نوبت‌های روز قبل که پس از بستن گزارش تمام شدند: {number(late_previous)}')
    lines.append('داده نامشخص به معنی صفر یا سلامت نیست.')
    # Preserve all sections; split only on line boundary if required.
    parts = []
    group = []
    for line in lines:
        if text_units('\n'.join(group+[line])+'\nبخش 99/99') > MAX_TEXT:
            if not group:
                raise ValueError('REPORT_LINE_TOO_LONG')
            parts.append('\n'.join(group))
            group = []
        group.append(line)
    if group:
        parts.append('\n'.join(group))
    return [p + (f'\nبخش {i}/{len(parts)}' if len(parts)>1 else '') for i,p in enumerate(parts,1)]
