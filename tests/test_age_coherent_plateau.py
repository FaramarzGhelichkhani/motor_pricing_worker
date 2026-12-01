"""Complete-age plateau and sparse adjacent age regression tests."""
import numpy as np
import pandas as pd

from motorcycle_surface.publication_policy import (
    CURVE, GROUP, PublicationConfig, apply_publication,
    unsupported_adjacent_plateau_curves,
)


def pair(mode='sparse', support=(4, 11), recent=(1, 2), variant='DEFAULT'):
    rows = []
    for age, n120, n30 in zip((1, 2), support, recent):
        for condition in (1, 2, 3):
            start = 0 if condition == 1 else 1
            for bucket in range(start, 6):
                price = 800.0 - 100.0 * (condition - 1) - 10.0 * (bucket-start)
                if age == 2:
                    if mode == 'sparse':
                        # 13/16 shared (condition,bucket) points near; each
                        # condition individually has fewer than 90% near.
                        if (condition, bucket) in [(1,0),(2,1),(3,1)]:
                            price += 40
                    elif mode == 'one_condition':
                        if condition != 3:
                            price += 100
                    elif mode == 'identical':
                        pass
                    else:
                        raise ValueError(mode)
                rows.append(dict(
                    motorcycle_model_id='203', real_brand='Honda',
                    real_model='Click 150', is_copy='0',
                    model_variant=variant, age=age,
                    condition_tier=condition, mileage_bucket=bucket,
                    price_center=price, adjusted_price=price,
                    reference_price=500., production_year=1405-age,
                    max_grid_bucket=5, n120=n120, n30=n30,
                    n_group_all=100, motorcycle_n30=40, group_n30=40,
                    is_factory=False, isotonic_change_pct=0,
                    publication_allowed=True, is_reliable=True,
                    publication_status='PUBLISH_OOF_CHECKED',
                    publication_reason_code='PUBLISH_OOF_CHECKED',
                ))
    return pd.DataFrame(rows)


def held_ages(frame, **kwargs):
    held=unsupported_adjacent_plateau_curves(
        frame, pd.DataFrame(), '2026-12-01', **kwargs)
    return {(key[-2], key[-1]) for key in held}


def test_one_exact_duplicate_condition_holds_all_three_conditions_both_ages():
    s=pair(mode='one_condition')
    blocked=held_ages(s)
    assert blocked == {(1,1),(1,2),(1,3),(2,1),(2,2),(2,3)}
    assert len(unsupported_adjacent_plateau_curves(
        s,pd.DataFrame(),'2026-12-01')) == 6


def test_stronger_age_kept_whole_when_market_winner_is_independently_proven():
    s=pair(mode='one_condition',support=(30,4),recent=(9,1))
    held=unsupported_adjacent_plateau_curves(s,pd.DataFrame(),'2026-12-01')
    assert {(key[-2],key[-1]) for key in held} == {(2,1),(2,2),(2,3)}
    assert len(held) == 3


def test_sparse_global_80_percent_flags_both_even_without_90_percent_condition():
    s=pair(mode='sparse')
    held=unsupported_adjacent_plateau_curves(s,pd.DataFrame(),'2026-12-01')
    assert len(held) == 6
    assert unsupported_adjacent_plateau_curves(
        s,pd.DataFrame(),'2026-12-01',sparse_enabled=False) == set()


def test_sparse_minimum_ten_shared_coordinates_is_required():
    s=pair(mode='sparse')
    # One condition has only 5 common buckets: no 10-cell sparse certificate,
    # and <90% identical by that condition.
    s=s[s.condition_tier.eq(3)].copy()
    assert unsupported_adjacent_plateau_curves(
        s,pd.DataFrame(),'2026-12-01') == set()


def test_sparse_requires_both_ages_to_have_fewer_than_fifteen_ads():
    s=pair(mode='sparse',support=(4,15))
    assert unsupported_adjacent_plateau_curves(
        s,pd.DataFrame(),'2026-12-01') == set()


def test_sparse_does_not_borrow_oof_from_another_variant_or_age():
    s=pair(mode='sparse')
    h=pd.DataFrame([{
        'motorcycle_model_id':203,'real_brand':'Honda','real_model':'Click 150',
        'is_copy':0,'model_variant':'DEFAULT','age':1,
        'condition_tier':1,'mileage_bucket':1,
        'asof':'2026-11-14','price_center':790.,
        'actual_independent':795.,'future_unique_ads':3,
        'future_observed_days':2,'future_iqr_pct':10.,
    }])
    # Even one qualified direct target means this is not a no-OOF sparse pair.
    assert unsupported_adjacent_plateau_curves(s,h,'2026-12-01') == set()
    h['model_variant']='ABS'
    assert len(unsupported_adjacent_plateau_curves(s,h,'2026-12-01')) == 6


def test_sparse_ignores_future_or_incomplete_oof_targets():
    s=pair(mode='sparse')
    h=pd.DataFrame([{
        'motorcycle_model_id':203,'real_brand':'Honda','real_model':'Click 150',
        'is_copy':0,'model_variant':'DEFAULT','age':1,
        'condition_tier':1,'mileage_bucket':1,
        'asof':'2026-11-30','price_center':790.,
        'actual_independent':795.,'future_unique_ads':3,
        'future_observed_days':2,'future_iqr_pct':10.,
    }])
    assert len(unsupported_adjacent_plateau_curves(s,h,'2026-12-01')) == 6
    h['asof']='2026-11-14'
    h['future_unique_ads']=2
    assert len(unsupported_adjacent_plateau_curves(s,h,'2026-12-01')) == 6


def test_publication_pipeline_blocks_entire_year_without_partial_conditions():
    s=pair(mode='sparse')
    out=apply_publication(s,'2026-12-01',pd.DataFrame(),PublicationConfig())
    assert len(out) == len(s)
    assert not out.publication_allowed.any()
    assert out.age_plateau_held.all()
    assert out.publication_reason_code.eq(
        'HOLD_DUPLICATE_AGE_WEAKER_OR_TIED_QUALITY').all()
    assert out.groupby(GROUP+['age']).publication_allowed.nunique().max()==1


def test_publication_pipeline_keeps_strong_year_and_vetoes_all_weak_year_rows():
    s=pair(mode='one_condition',support=(30,4),recent=(9,1))
    out=apply_publication(s,'2026-12-01',pd.DataFrame(),PublicationConfig())
    assert out.loc[out.age.eq(1),'publication_allowed'].all()
    assert not out.loc[out.age.eq(2),'publication_allowed'].any()
    assert out.loc[out.age.eq(2),'age_plateau_held'].all()


def test_original_model_prices_unchanged_by_plateau_veto():
    s=pair(mode='sparse')
    before=s.price_center.copy()
    out=apply_publication(s,'2026-12-01',pd.DataFrame(),PublicationConfig())
    pd.testing.assert_series_equal(before,out.price_center,check_names=True)
