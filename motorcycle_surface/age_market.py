"""Past-only age-market reference and direct adjacent-year rate reconstruction.

AgeMarketBuilder keeps the existing historical price anchor unchanged.
AgeRatePredictor integrates CatBoost-predicted age-to-age log-price ratios
and anchors the reconstructed curve using ONLY past market support.
"""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

GROUP = ['motorcycle_model_id', 'real_brand', 'real_model', 'is_copy', 'model_variant']


def _expand_age_span(span):
    """Vectorized equivalent of building age lists and DataFrame.explode()."""
    if span.empty:
        expanded = span.iloc[0:0].copy()
        expanded['age'] = pd.Series(dtype='int64')
        return expanded
    starts = span['grid_min_age'].to_numpy(dtype=int)
    stops = span['max'].to_numpy(dtype=int)
    lengths = stops - starts + 1
    row_offsets = np.cumsum(lengths) - lengths
    row_indices = np.repeat(np.arange(len(span)), lengths)
    age_offsets = np.arange(int(lengths.sum())) - np.repeat(row_offsets, lengths)
    expanded = span.iloc[row_indices].reset_index(drop=True)
    expanded['age'] = np.repeat(starts, lengths) + age_offsets
    return expanded


class AgeMarketBuilder:
    def __init__(self, ads, extend_parent_supported_min_age=True, min_parent_support=2,
                 include_age_zero=True, include_diagnostic_profiles=True):
        self.ads = ads.copy()
        self.include_age_zero = bool(include_age_zero)
        # Diagnostic blend/ISO profiles are not consumed by the production
        # surface or residual features. Keep them available for explicit audits.
        self.include_diagnostic_profiles = bool(include_diagnostic_profiles)
        self.ads['gid'] = self.ads.groupby(GROUP, sort=False, dropna=False).ngroup()
        self.gids = self.ads[['gid'] + GROUP + ['segment']].drop_duplicates('gid')
        self.extend_parent_supported_min_age = bool(extend_parent_supported_min_age)
        self.min_parent_support = int(min_parent_support)

    def build_snapshot(self, cutoff):
        cutoff = pd.Timestamp(cutoff)
        h = self.ads[(self.ads.date < cutoff) & (self.ads.date >= cutoff - pd.Timedelta(days=120))]
        if h.empty:
            return pd.DataFrame()

        span = h.groupby('gid').age.agg(['min', 'max', 'size']).reset_index()
        span['grid_min_age'] = span['min'].astype(int)
        if self.include_age_zero:
            span['grid_min_age'] = 0
        span['parent_age_support'] = 0

        if self.extend_parent_supported_min_age:
            parent = ['motorcycle_model_id', 'real_brand', 'real_model', 'is_copy']
            candidates = span[['gid', 'min']].merge(
                self.gids[['gid'] + parent], on='gid', how='left', validate='one_to_one'
            )
            candidates['candidate_age'] = candidates['min'].astype(int) - 1
            counts = (h.groupby(parent + ['age'], dropna=False)
                      .size().rename('parent_age_support').reset_index()
                      .rename(columns={'age': 'candidate_age'}))
            candidates = candidates.merge(
                counts, on=parent + ['candidate_age'], how='left', validate='many_to_one'
            )
            candidates['parent_age_support'] = candidates['parent_age_support'].fillna(0).astype(int)
            candidates = candidates.set_index('gid')
            span['parent_age_support'] = span['gid'].map(candidates['parent_age_support']).fillna(0).astype(int)
            eligible = (span['min'].gt(1) & span['parent_age_support'].ge(self.min_parent_support))
            if not self.include_age_zero:
                span.loc[eligible, 'grid_min_age'] -= 1

        z = _expand_age_span(span).rename(
            columns={'min': 'min_age', 'max': 'max_age', 'size': 'n_group_all'}
        )
        z['age'] = z.age.astype(int)
        z['parent_boundary_extrapolated'] = z['age'].lt(z['min_age'])
        z = z.merge(self.gids, on='gid', how='left', validate='many_to_one')
        for days in [14, 30, 60, 120]:
            sub = h[h.date >= cutoff - pd.Timedelta(days=days)]
            t = sub.groupby(['gid', 'age']).price.agg(['median', 'size']).rename(
                columns={'median': f'med{days}', 'size': f'n{days}'}).reset_index()
            z = z.merge(t, on=['gid', 'age'], how='left', validate='one_to_one')
            z[f'n{days}'] = z[f'n{days}'].fillna(0).astype('int32')
            if days in [14, 30, 120]:
                p = sub.groupby('gid').price.agg(['median', 'size']).rename(
                    columns={'median': f'group_med{days}', 'size': f'group_n{days}'}).reset_index()
                z = z.merge(p, on='gid', how='left', validate='many_to_one')
            if days == 120:
                b = sub.groupby(['real_model', 'is_copy', 'age']).price.agg(['median', 'size']).rename(
                    columns={'median': 'pool_age_median', 'size': 'pool_age_n'}).reset_index()
                z = z.merge(b, on=['real_model', 'is_copy', 'age'], how='left', validate='many_to_one')
        segment_slopes = []; model_slopes = []
        observed = z[z.n120.gt(0)].copy()
        for gid, t in observed.groupby('gid', sort=False):
            t = t.sort_values('age')
            a = t.age.to_numpy(float); y = np.log(t.med120.to_numpy(float))
            if len(a) > 1:
                slopes = (np.diff(y) / np.diff(a))
                slopes = slopes[np.isfinite(slopes) & (slopes < .03) & (slopes > -.35)]
                if len(slopes):
                    s = float(np.median(slopes))
                    info = t.iloc[0]
                    segment_slopes.append((info['segment'], info['is_copy'], s))
                    model_slopes.append((info['real_model'], info['is_copy'], s))
        mdl = pd.DataFrame(model_slopes, columns=['model', 'is_copy', 'slope']).groupby(
            ['model', 'is_copy']).slope.median().to_dict() if model_slopes else {}
        seg = pd.DataFrame(segment_slopes, columns=['seg', 'is_copy', 'slope']).groupby(
            ['seg', 'is_copy']).slope.median().to_dict() if segment_slopes else {}
        z['curve_hist'] = np.nan; z['curve_offset'] = 0.; z['curve_anchor_n'] = 0; z['curve_slope'] = np.nan
        z['age_source'] = 'none'
        for gid, idx in z.groupby('gid', sort=False).groups.items():
            t = z.loc[idx].sort_values('age'); a = t.age.to_numpy(dtype=float)
            v = t.med120.to_numpy(float); nv = t.n120.to_numpy(int)
            obs = np.isfinite(v) & (v > 0)
            if not obs.any():
                continue
            ax = a[obs]; py = np.log(v[obs]); w = np.maximum(nv[obs].astype(float), 1.)
            if len(ax) > 1:
                py = IsotonicRegression(increasing=False).fit_transform(ax, py, sample_weight=np.minimum(w, 35))
                slopes = np.diff(py) / np.diff(ax)
                middle = slopes[np.isfinite(slopes)]
                s = float(np.clip(np.median(middle) if len(middle) else -.06, -.20, -.01))
                lo = float(np.clip(slopes[0], -.20, -.005)); hi = float(np.clip(slopes[-1], -.20, -.005))
            else:
                info = t.iloc[0]
                s = float(np.clip(mdl.get((info.real_model, info.is_copy), seg.get((info.segment, info.is_copy), -.065)), -.18, -.02))
                lo = hi = s
            logs = np.interp(a, ax, py)
            logs = np.where(a < ax[0], py[0] + lo * (a - ax[0]), logs)
            logs = np.where(a > ax[-1], py[-1] + hi * (a - ax[-1]), logs)
            recent = t.med30.to_numpy(float); rn = t.n30.to_numpy(int)
            hit = np.isfinite(recent) & (recent > 0) & np.isfinite(logs)
            if hit.any():
                dif = np.log(recent[hit]) - logs[hit]
                rw = np.minimum(rn[hit], 20)
                order = np.argsort(dif)
                ds = dif[order]; ws = rw[order]
                diff = ds[np.searchsorted(np.cumsum(ws), ws.sum() * .5, side='left')]
                shift = float(np.clip(diff, -.45, .45))
                anchor_n = int(np.sum(rn[hit]))
            else:
                shift = 0.; anchor_n = 0
            z.loc[t.index, 'curve_hist'] = np.exp(logs + shift)
            z.loc[t.index, 'curve_offset'] = shift
            z.loc[t.index, 'curve_anchor_n'] = anchor_n
            z.loc[t.index, 'curve_slope'] = s
            z.loc[t.index, 'age_source'] = np.where(nv > 0, 'observed120', 'interpolated_or_extrapolated')
        z.loc[z['parent_boundary_extrapolated'], 'age_source'] = 'parent_supported_boundary_extrapolation'
        z.loc[z.age.eq(0) & z.n120.eq(0), 'age_source'] = 'age0_age_curve_extrapolation'
        if self.include_diagnostic_profiles:
            for strength in [0, 1, 3, 7]:
                recent = z['med30'].to_numpy(float); curve = z['curve_hist'].to_numpy(float)
                n = z.n30.to_numpy(float)
                okay = np.isfinite(recent) & (recent > 0) & np.isfinite(curve) & (curve > 0)
                wt = n / (n + strength) if strength else np.where(n > 0, 1., 0.)
                pred = np.where(okay, np.exp(wt * np.log(np.where(okay, recent, 1)) +
                                (1 - wt) * np.log(np.where(np.isfinite(curve) & (curve > 0), curve, 1))), curve)
                z[f'blend{strength}'] = pred
                z[f'iso{strength}'] = np.nan
            for gid, idx in z.groupby('gid', sort=False).groups.items():
                t = z.loc[idx].sort_values('age'); a = t.age.to_numpy(float)
                for strength in [0, 1, 3, 7]:
                    p = t[f'blend{strength}'].to_numpy(float); valid = np.isfinite(p) & (p > 0)
                    if not valid.any():
                        continue
                    w = np.minimum(t.n30.to_numpy(float), 25) + 2
                    yy = IsotonicRegression(increasing=False).fit_transform(a[valid], np.log(p[valid]), sample_weight=w[valid]) if valid.sum() > 1 else np.log(p[valid])
                    z.loc[t.index[valid], f'iso{strength}'] = np.exp(yy)
            z['raw14'] = z.med14
            z['raw30'] = z.med30
            z['raw60'] = z.med60
            z['raw120'] = z.med120
        z['asof'] = cutoff
        return z
    

class AgeRatePredictor:
    """Adapter implementing the same ``predict(frame)`` API as CatBoost.

    CatBoost itself predicts supervised log(P_age / P_age+1), NOT the per-age
    correction. This adapter reconstructs a coherent log-price curve for
    each motorcycle/variant; returned values are corrections relative to
    the historical age reference, preserving ``core.py``'s data contract.

    No future medians, actual prices, or current-week labels are used here.
    This is the direct-rate implementation selected in reduced-iteration
    experiments; it does not force a minimum depreciation percentage.
    """

    def __init__(self, model, feature_columns):
        self.model = model
        self.feature_columns = list(feature_columns)

    def predict(self, frame, thread_count=-1):
        frame = frame.reset_index(drop=True).copy()
        predicted = np.asarray(
            self.model.predict(frame[self.feature_columns], thread_count=thread_count), dtype=float
        )
        # Keep the same caps and mixing as the evaluated direct-rate candidate.
        predicted = np.clip(predicted, -0.035, 0.22)
        correction = np.zeros(len(frame), dtype=float)

        # Grouping MUST include company identity, copy flag and model variant.
        for _, sub in frame.groupby(GROUP, sort=False, dropna=False):
            indices = sub.index.to_numpy()
            ages = sub.age.to_numpy(dtype=int)
            order = np.argsort(ages)
            ii = indices[order]
            sorted_ages = ages[order]
            historic = frame.loc[ii, 'curve_hist'].to_numpy(float)
            if len(ii) < 2 or not np.isfinite(historic).all():
                continue
            n120 = frame.loc[ii, 'n120'].to_numpy(float)
            n30 = frame.loc[ii, 'n30'].to_numpy(float)

            # Gradient is learned where there is little direct age support;
            # for well-supported years, preserve more of the historical slope.
            ratios = predicted[ii[:-1]]
            local = np.minimum(n120[:-1], n120[1:])
            strength = np.clip(0.82 - 0.33 * (local / (local + 12)), 0.49, 0.82)
            steps = np.maximum(np.diff(sorted_ages), 1)
            historic_rate = (historic[:-1] - historic[1:]) / steps
            annual = np.clip(
                (1 - strength) * historic_rate + strength * ratios,
                -0.03, 0.22,
            )

            # Integrate annual log-price differences across the age grid.
            cumulative = np.r_[0, -np.cumsum(annual * np.diff(sorted_ages))]
            # The level comes ONLY from past data, not future target prices.
            wt = np.clip(n120, 0, 30) + 2 + np.minimum(n30, 5)
            center = float(np.average(historic - cumulative, weights=wt))
            updated = cumulative + center
            correction[ii] = updated - historic
        return correction
