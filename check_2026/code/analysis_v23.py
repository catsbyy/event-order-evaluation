"""Усі числа розділу 5 і підрозділу 4.1. Результат - таблиці у results/. Час роботи - кілька хвилин.
Запуск: python code/01_analysis.py"""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import common as c

SHARED_CODE = {'Binance': 'Bin', 'BTC': 'xBTC', 'ETH': 'xETH', 'Coinbase': 'CB'}   # лише для початкових чисел генератора


def hours(mask):
    return mask.reshape(24, -1).sum(1)


def close_pairs(streams, trig, receipts, E):
    """Перші події двох потоків у вікні: проміжок до 20 мс, різниця затримок понад 5 мс.
    Повертає кількість пар і скільки разів довше затримано пізнішу подію."""
    d = []
    for s, (i, w), r in zip(streams, trig, receipts):
        u, k = np.unique(w, return_index=True)
        z = np.full(len(E[0]), np.nan)
        z[u] = r[i[k]] - s['t'][i[k]]
        d.append(z)
    k = np.isfinite(E[0]) & np.isfinite(E[1])
    gap, diff = E[1][k] - E[0][k], d[1][k] - d[0][k]
    m = (np.abs(gap) <= 20) & (gap != 0) & (np.abs(diff) > 5)
    return int(m.sum()), int((np.sign(gap[m]) * diff[m] > 0).sum())


def neighbours(streams, trig, receipts):
    """Перша й друга угоди потоку у вікні: чи різняться їхні затримки менш ніж на 1 мс."""
    near = tot = 0
    for s, (i, w), r in zip(streams, trig, receipts):
        l = r - s['t']
        same = w[1:] == w[:-1]
        start = np.r_[True, w[1:] != w[:-1]][:-1]
        k = same & start
        d = np.abs(l[i[:-1][k]] - l[i[1:][k]])
        near += int((d < 1).sum()); tot += len(d)
    return near, tot


def job(a):
    pair, day, fa, fb, ta, tb = a
    S = [c.load(fa), c.load(fb)]
    real = [s['r'] for s in S]
    rows, model, link, buf = [], [], [], []
    for L in (1000, 60_000):
        n = c.DAY // L
        # частка вікон із порушеним порядком: хоча б один запис прийшов після пізнішого запису того самого вікна
        t, r = np.r_[S[0]['t'], S[1]['t']], np.r_[S[0]['r'], S[1]['r']]
        k = (t >= 0) & (t < c.DAY); t, r = t[k], r[k]
        w = (t // L).astype(int); o = np.lexsort((r, w)); tt, ww = t[o], w[o]
        disorder = 100 * len(np.unique(ww[1:][(np.diff(tt) < 0) & (np.diff(ww) == 0)])) / n
        for rule in c.RULES:
            T = [c.triggers(s, L, rule, th) for s, th in zip(S, (ta, tb))]
            ans, E = c.four_answers(S, T, real, L)
            ch = c.changed(ans); ref, _, rel, act = ans
            rows.append((pair, day, L // 1000, rule, disorder, int(ch.sum()), int(np.isin(ref, (1, 2)).sum()),
                         int((ref == 9).sum()), int((ch & (rel == ref)).sum()), int((ch & (act == ref)).sum())))
            if L != 1000: continue
            H = {'real': hours(ch).astype(float), 'shuffled': np.zeros(24), 'restored': np.zeros(24), 'shared': np.zeros(24)}
            q = np.array([close_pairs(S, T, real, E)]); nb = np.array([neighbours(S, T, real)])
            qm, nm = np.zeros(2), np.zeros(2)
            rng = np.random.default_rng([556, int(day[5:7]), len(SHARED_CODE[pair]), ord(SHARED_CODE[pair][-1])])
            for sd in range(c.REP):
                m = c.shuffled(S, sd)
                H['shuffled'] += hours(c.changed(c.four_answers(S, T, m, L)[0])) / c.REP
                H['restored'] += hours(c.changed(c.four_answers(S, T, c.restored(m), L)[0])) / c.REP
                H['shared'] += hours(c.changed(c.four_answers(S, T, c.shared(S, T, n, rng), L)[0])) / c.REP
                qm += close_pairs(S, T, m, E); nm += neighbours(S, T, m)
            model += [(pair, day, rule, name, h.sum(), *h) for name, h in H.items()]
            link.append((pair, day, rule, *q[0], *(qm / c.REP), *nb[0], *(nm / c.REP)))
            if rule == 'size10':
                for B in (0, 50, 200):
                    (e, a_, v, f), _ = c.four_answers(S, T, real, L, wait=50, buffer=B)
                    g = (e != 9) & (a_ != 9) & (v != 9)
                    d2, d3, d4 = [int(((z != e) & g).sum()) for z in (a_, v, f)]
                    buf.append((pair, day, B, int(np.isin(e, (1, 2)).sum()), d4, d2, d3 - d2, d4 - d3))
    print(pair, day, 'готово', flush=True)
    return rows, model, link, buf


def main():
    os.makedirs(c.OUT, exist_ok=True)
    fs = c.files(); assert len(fs) == 20, 'у data/raw має бути 20 файлів, знайдено %d' % len(fs)
    thr = c.size_thresholds(fs)
    # 4.1: затримки
    D = []
    for (ex, sy, day), f in fs.items():
        s = c.load(f); l = s['r'] - s['t']
        D.append((ex, sy, day, s['rows'], np.median(l), l.max()))
    D = pd.DataFrame(D, columns='exchange symbol day trades median_delay_ms max_delay_ms'.split())
    D.round(3).to_csv(os.path.join(c.OUT, 'delays_4_1.csv'), index=False)
    J = [(p, d, fs[a + (d,)], fs[b + (d,)], thr[a], thr[b]) for p, (a, b) in c.PAIRS.items()
         for d in sorted({k[2] for k in fs}) if a + (d,) in fs and b + (d,) in fs]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as ex:
        R = list(ex.map(job, J))
    real = pd.DataFrame([r for x in R for r in x[0]], columns='pair day window_s rule disorder_pct changed decisions ties correct_before correct_after'.split())
    real['pct'] = 100 * real.changed / real.decisions
    real.round(4).to_csv(os.path.join(c.OUT, 'real_by_day.csv'), index=False)
    M = pd.DataFrame([r for x in R for r in x[1]], columns=['pair', 'day', 'rule', 'model', 'changed'] + ['h%02d' % h for h in range(24)])
    M.round(3).to_csv(os.path.join(c.OUT, 'models_by_day.csv'), index=False)
    link = pd.DataFrame([r for x in R for r in x[2]], columns='pair day rule pairs later_slower pairs_model later_slower_model near all near_model all_model'.split())
    link.round(2).to_csv(os.path.join(c.OUT, 'delay_links_5_3.csv'), index=False)
    buf = pd.DataFrame([r for x in R for r in x[3]], columns='pair day buffer_ms decisions errors nondelivery holding order'.split())
    buf.to_csv(os.path.join(c.OUT, 'buffer_by_day_5_4.csv'), index=False)

    chk = lambda d: d[d.day.isin(c.CHECK)]
    # таблиця 3
    t3 = chk(real[(real.window_s == 1)]).groupby(['pair', 'rule']).agg(disorder_min=('disorder_pct', 'min'), disorder_max=('disorder_pct', 'max'),
        changed=('changed', 'sum'), decisions=('decisions', 'sum'), day_min=('pct', 'min'), day_max=('pct', 'max')).reset_index()
    t3['pct'] = 100 * t3.changed / t3.decisions
    t3.round(3).to_csv(os.path.join(c.OUT, 'table3.csv'), index=False)
    # таблиця 4
    hcol = ['h%02d' % h for h in range(24)]; out = []
    for (p, ru), g in chk(M).groupby(['pair', 'rule']):
        H = {m: z.sort_values('day')[hcol].to_numpy(float) for m, z in g.groupby('model')}
        for m in ('shuffled', 'restored', 'shared'):
            out.append((p, ru, m, int(H['real'].sum()), H[m].sum(), H[m].sum() / H['real'].sum(), *c.interval(H[m], H['real'])))
    pd.DataFrame(out, columns='pair rule model changed_real changed_model K K_low K_high'.split()).round(3).to_csv(os.path.join(c.OUT, 'table4.csv'), index=False)
    # розклад помилок, чотири доби разом
    chk(buf).groupby(['pair', 'buffer_ms'])[['decisions', 'errors', 'nondelivery', 'holding', 'order']].sum().reset_index().to_csv(os.path.join(c.OUT, 'buffer_5_4.csv'), index=False)


if __name__ == '__main__':
    main()
