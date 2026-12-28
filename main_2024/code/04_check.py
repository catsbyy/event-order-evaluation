"""Перевірка: 1) порівнює results/ із числами у статті; 2) рахує реальні затримки другим, незалежним способом (через pandas).
Запуск після 01_analysis.py: python code/04_check.py"""
import os, sys
import numpy as np, pandas as pd
import common as c
rd = lambda f: pd.read_csv(os.path.join(c.OUT, f))
bad = 0


def say(name, got, want, tol=0.0):
    global bad
    ok = np.all(np.abs(np.atleast_1d(np.array(got, float)) - np.atleast_1d(np.array(want, float))) <= tol + 1e-9)
    bad += not ok
    print('%-4s %-62s отримано %s, у статті %s' % ('OK' if ok else '!!!', name, np.round(got, 3).tolist() if np.ndim(got) else round(float(got), 3), want))


t3, t4, R, M, B, D, N = [rd(f) for f in ('table3.csv', 'table4.csv', 'real_by_day.csv', 'models_by_day.csv', 'buffer_5_4.csv', 'delays_4_1.csv', 'delay_links_5_3.csv')]
print('--- 4.1')
say('угод, млн', D.trades.sum() / 1e6, 21, .5)
b, k = D[D.exchange == 'binance'].median_delay_ms, D[D.exchange == 'coinbase'].median_delay_ms
say('медіана затримки Binance, мс', [b.min(), b.max()], [2.9, 9.8], .05); say('медіана затримки Coinbase, мс', [k.min(), k.max()], [40.2, 41.8], .05)
say('найбільша затримка, с', D.max_delay_ms.max() / 1e3, 7.4, .05); say('вилучено вікон, не більше %', (100 * R.ties / (R.decisions + R.ties)).max(), 1.4, .05)
print('--- Таблиця 3')
for p, ru, ch, dec, lo, hi in (('Binance', 'size10', 126, 139813, .06, .12), ('Binance', 'move001', 43, 44601, .04, .14), ('BTC', 'size10', 506, 102140, .19, .77), ('BTC', 'move001', 727, 50264, .74, 1.66),
                               ('ETH', 'size10', 430, 92941, .24, .53), ('ETH', 'move001', 932, 82677, .48, 1.33), ('Coinbase', 'size10', 282, 44857, .28, 1.23), ('Coinbase', 'move001', 340, 93532, .17, .54)):
    z = t3[(t3.pair == p) & (t3.rule == ru)].iloc[0]; say(p + ' ' + ru + ': змінено, усіх', [z.changed, z.decisions], [ch, dec]); say(p + ' ' + ru + ': межі за добами, %', [z.day_min, z.day_max], [lo, hi], .0055)
for p, lo, hi in (('Binance', 2.6, 10.1), ('BTC', 10.9, 42.9), ('ETH', 6.5, 27.7), ('Coinbase', .6, 4.6)):
    z = t3[t3.pair == p].iloc[0]; say(p + ': порушено порядок, %', [z.disorder_min, z.disorder_max], [lo, hi], .055)
print('--- 5.1')
g = t3.set_index(['pair', 'rule']).pct
say('великі угоди: Coinbase / Binance', g['Coinbase', 'size10'] / g['Binance', 'size10'], 7, .1); say('рух ціни: Coinbase / Binance', g['Coinbase', 'move001'] / g['Binance', 'move001'], 3.8, .05)
z = R[(R.window_s == 60) & R.rule.isin(['size10', 'move001'])]; say('хвилинні вікна: найбільша частка змінених, %', z.pct.max(), 2.6, .05)
z = R[R.window_s == 60].groupby('pair').disorder_pct.agg(['min', 'max']); say('хвилинні вікна, порушено: Binance і між біржами', [z.drop('Coinbase')['min'].min(), z.drop('Coinbase')['max'].max()], [69, 100], .5); say('хвилинні вікна, порушено: Coinbase', z.loc['Coinbase'].tolist(), [24, 86], .5)
say('змінених рішень, правильних до зміни, %', 100 * R.correct_before.sum() / R.changed.sum(), 100); say('змінених рішень, що стали правильними', R.correct_after.sum(), 0)
print('--- Таблиця 4 (межі інтервалів: допуск 0,05 або 2 %)')
A = {('Binance', 'size10'): (569, (4.52, 3.86, 5.42), (4.85, 4.13, 5.81), (8.09, 6.92, 9.75)), ('Binance', 'move001'): (64, (1.48, 1.12, 2.10), (6.03, 4.70, 8.41), (6.93, 5.35, 9.74)),
     ('BTC', 'size10'): (507, (1.00, .96, 1.04), (.99, .95, 1.03), (1.04, 1.00, 1.07)), ('BTC', 'move001'): (767, (1.06, 1.02, 1.10), (1.02, .98, 1.05), (1.06, 1.03, 1.10)),
     ('ETH', 'size10'): (434, (1.01, .97, 1.05), (1.01, .97, 1.06), (1.10, 1.06, 1.14)), ('ETH', 'move001'): (974, (1.04, 1.02, 1.07), (1.04, 1.01, 1.07), (1.07, 1.05, 1.10)),
     ('Coinbase', 'size10'): (194, (.69, .61, .79), (.75, .65, .89), (.99, .89, 1.12)), ('Coinbase', 'move001'): (186, (.55, .46, .65), (.85, .72, .99), (1.06, .90, 1.24))}
for (p, ru), (n, *ks) in A.items():
    for m, w in zip(('shuffled', 'restored', 'shared'), ks):
        z = t4[(t4.pair == p) & (t4.rule == ru) & (t4.model == m)].iloc[0]
        if m == 'shuffled': say('%s %s: змінено за випадкових' % (p, ru), z.changed_model, n, .51)
        say('%s %s %s: K' % (p, ru, m), z.K, w[0], .0055); say('%s %s %s: інтервал' % (p, ru, m), [z.K_low, z.K_high], list(w[1:]), max(.05, .02 * w[2]))
print('--- 5.2')
P = M.pivot_table(index=['pair', 'rule', 'day'], columns='model', values='changed'); q = lambda p, ru: P.loc[p, ru]; r = lambda z: (z.shuffled / z.real)
z = r(q('Binance', 'size10')); say('Binance, січень і лютий: K', z[list(c.EXPLORE)].tolist(), [5.3, 12.2], .05); say('Binance, нові доби: K від і до', [z[list(c.CHECK)].min(), z[list(c.CHECK)].max()], [2, 10], .5)
z = q('Binance', 'move001').loc['2024-12-01']; say('Binance, грудень, рух ціни: модель і реальні', [z.shuffled, z.real], [2, 17], .5)
for p, ru, w in (('Coinbase', 'move002', (.32,)), ('Coinbase', 'size1', (.69, .48, 1.11)), ('Binance', 'size1', (4.26,))):
    z = t4[(t4.pair == p) & (t4.rule == ru) & (t4.model == 'shuffled')].iloc[0]; say(p + ' ' + ru + ': K', [z.K, z.K_low, z.K_high][:len(w)], list(w), .05)
say('Binance move002: змінених рішень', t4[(t4.pair == 'Binance') & (t4.rule == 'move002')].changed_real.iloc[0], 14)
print('--- 5.3')
N = N[N.day.isin(c.CHECK) & N.rule.isin(['size10', 'move001'])].groupby(['pair', 'rule']).sum(numeric_only=True); a, m = 100 * N.later_slower / N.pairs, 100 * N.later_slower_model / N.pairs_model
for p, w in (('Binance', [93, 98]), ('Coinbase', [61, 68])): say(p + ': довше затримано пізнішу подію, %', sorted(a[p]), w, .55)
say('Binance після перемішування, %', sorted(m['Binance']), [49, 50], .55)
a, m = 100 * N.near / N['all'], 100 * N.near_model / N.all_model; say('затримки сусідніх угод до 1 мс, реальні, %', [a.min(), a.max()], [78, 88], .55); say('те саме після перемішування, %', [m.min(), m.max()], [40, 48], .55)
u = D.set_index(['exchange', 'symbol', 'day']).median_delay_ms; e = [u['coinbase', y, d] - u['binance', x, d] for x, y in (('BTCUSDT', 'BTC-USD'), ('ETHUSDT', 'ETH-USD')) for d in c.CHECK]; say('Coinbase повільніша за Binance, мс', [min(e), max(e)], [31, 38], .55)
z = pd.concat([q('Coinbase', x) for x in ('size10', 'move001')]); z = z[z.index.isin(c.CHECK)]; z = z.shared / z.real; say('Coinbase, спільна затримка: K за добами', [z.min(), z.max()], [.45, 1.19], .01)
print('--- 5.4')
for p, b_, w in (('Binance', 0, (126, 0, 0, 126)), ('Binance', 50, (2, 0, 0, 2)), ('Binance', 200, (13743, 0, 13743, 0)), ('Coinbase', 0, (321, 39, 0, 282)), ('Coinbase', 50, (105, 39, 0, 66))):
    z = B[(B.pair == p) & (B.buffer_ms == b_)].iloc[0]; say('%s, буфер %d мс: усього, недоставка, утримання, порядок' % (p, b_), [z.errors, z.nondelivery, z.holding, z.order], list(w))

print('--- Другий спосіб (pandas, цілі мікросекунди): вікна 1 с, великі угоди, чотири доби')
fs = c.files(); thr = c.size_thresholds(fs); US = 86_400_000_000


def answer(d, key, win):
    m = d.groupby(['w', 's'])[key].min().unstack('s').reindex(index=win, columns=[0, 1]); a, b = m[0], m[1]
    o = pd.Series('none', index=win); o[a.notna() & (b.isna() | (a < b))] = 'A'; o[b.notna() & (a.isna() | (b < a))] = 'B'; o[a.notna() & (a == b)] = 'tie'; return o


for p, (x, y) in c.PAIRS.items():
    tot = np.zeros(4, int)
    for day in c.CHECK:
        G = []; base = int(pd.Timestamp(day).timestamp()) * 1_000_000
        for j, s in enumerate((x, y)):
            d = pd.read_csv(fs[s + (day,)], usecols=['timestamp', 'local_timestamp', 'amount']); d['t'], d['r'], d['s'] = d.timestamp - base, d.local_timestamp - base, j
            d = d[(d.t >= 0) & (d.t < US) & (d.amount >= thr[s][0])]; d['w'] = d.t // 1_000_000; G.append(d)
        d = pd.concat(G); win = np.sort(d.w.unique()); ref = answer(d, 't', win)
        for wait, col in ((250_000, 0), (50_000, 1)):
            k = d[d.r <= (d.w + 1) * 1_000_000 + wait]; v, f = answer(k, 't', win), answer(k, 'r', win); g = (ref != 'tie') & (v != 'tie')
            if col == 0: tot[0] += ((f != v) & g).sum(); tot[1] += ref.isin(['A', 'B']).sum()
            else: tot[2] += ((f != ref) & g).sum(); tot[3] += ((v != ref) & g).sum()
    z = t3[(t3.pair == p) & (t3.rule == 'size10')].iloc[0]; e = B[(B.pair == p) & (B.buffer_ms == 0)].iloc[0]
    say(p + ': змінено, усіх, помилок за 50 мс, недоставка', tot.tolist(), [int(z.changed), int(z.decisions), int(e.errors), int(e.nondelivery)])
print('\nРозбіжностей: %d' % bad); sys.exit(bad > 0)
