"""Спільні функції: читання журналів, правило «хто перший», чотири відповіді, моделі затримок.
Час усюди в мілісекундах від початку доби (UTC)."""
import os, glob
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw')
OUT = os.path.join(ROOT, 'results')
DAY = 86_400_000            # тривалість доби, мс
W = 250                     # очікування після кінця вікна, мс
REP = 20                    # повторів кожної моделі
EXPLORE = ('2024-01-01', '2024-02-01')                              # доби для пошуку
CHECK = ('2024-03-01', '2024-06-01', '2024-09-01', '2024-12-01')    # чотири спільні доби для перевірки
PAIRS = {'Binance': (('binance', 'BTCUSDT'), ('binance', 'ETHUSDT')),
         'BTC': (('binance', 'BTCUSDT'), ('coinbase', 'BTC-USD')),
         'ETH': (('binance', 'ETHUSDT'), ('coinbase', 'ETH-USD')),
         'Coinbase': (('coinbase', 'BTC-USD'), ('coinbase', 'ETH-USD'))}
# умова: (вид, параметр). size - обсяг не менший за процентиль; move - рух ціни щонайменше на стільки базисних пунктів
RULES = {'size10': ('size', 0), 'size1': ('size', 1), 'move001': ('move', 1), 'move002': ('move', 2)}


def files():
    """{(біржа, інструмент, доба): шлях}"""
    out = {}
    for f in sorted(glob.glob(os.path.join(RAW, '*.csv.gz'))):
        ex, sy, day = os.path.basename(f)[:-7].split('_')
        out[ex, sy, day] = f
    return out


def load(path):
    """Угоди однієї доби: t - біржовий час, r - час отримання, p - ціна, q - обсяг. Впорядковано за t."""
    d = pd.read_csv(path, usecols=['exchange', 'symbol', 'timestamp', 'local_timestamp', 'price', 'amount'])
    t0 = int(pd.Timestamp(os.path.basename(path)[:-7].split('_')[2]).timestamp()) * 1_000_000
    n = len(d)
    d = d[d.timestamp >= t0 - 5_000_000]
    t = (d.timestamp.values - t0) / 1e3
    r = (d.local_timestamp.values - t0) / 1e3
    o = np.argsort(t, kind='stable')
    return dict(t=t[o], r=r[o], p=d.price.values[o], q=d.amount.values[o], rows=n)


def size_thresholds(fs):
    """90-й і 99-й процентилі обсягу за першою наявною добою кожного потоку."""
    first = {}
    for (ex, sy, day) in sorted(fs, key=lambda k: k[2]):
        if (ex, sy) not in first:
            first[ex, sy] = np.quantile(load(fs[ex, sy, day])['q'], [.9, .99])
    return first


def triggers(s, L, rule, thr):
    """Номери угод, що виконали умову, і номери їхніх вікон. Вікно [w*L, (w+1)*L): початок входить, кінець ні."""
    kind, x = RULES[rule]
    n = DAY // L
    w = np.floor(s['t'] / L).astype(int)
    ok = (w >= 0) & (w < n)
    if kind == 'move':
        st = np.searchsorted(s['t'], np.arange(n) * L, side='left')
        last = s['p'][np.maximum(st - 1, 0)]                  # остання ціна перед вікном
        hit = ok.copy()
        hit[ok] = np.abs(s['p'][ok] / last[w[ok]] - 1) * 1e4 >= x
    else:
        hit = ok & (s['q'] >= thr[x])
    i = np.flatnonzero(hit)
    return i, w[i]


def earliest(w, v, n):
    o = np.full(n, np.inf)
    np.minimum.at(o, w, v)
    return o


def who_first(a, b):
    """0 - жоден, 1 - перший потік, 2 - другий, 9 - однаковий час."""
    return np.where(np.isinf(a) & np.isinf(b), 0, np.where(a < b, 1, np.where(b < a, 2, 9)))


def four_answers(streams, trig, receipts, L, wait=W, buffer=0):
    """Чотири відповіді для кожного вікна: еталон, доступна, випущена, фактична.
    buffer - статичний буфер, мс: запис передають у момент max(час отримання, час події + buffer)."""
    n = DAY // L
    deadline = (np.arange(n) + 1) * L + wait
    E, A, V, F = [], [], [], []
    for s, (i, w), r in zip(streams, trig, receipts):
        t, got = s['t'][i], r[i]
        rel = np.maximum(got, t + buffer) if buffer else got
        a, v = got <= deadline[w], rel <= deadline[w]
        E.append(earliest(w, t, n))
        A.append(earliest(w[a], t[a], n))
        V.append(earliest(w[v], t[v], n))
        F.append(earliest(w[v], rel[v], n))
    return tuple(who_first(*z) for z in (E, A, V, F)), E


def changed(ans):
    """Рішення змінене через порядок: випущена й фактична відповіді різняться.
    Вікна, де еталон або випущена відповідь мають однаковий час двох подій, вилучено."""
    ref, _, rel, act = ans
    return (act != rel) & (ref != 9) & (rel != 9)


def shuffled(streams, seed):
    """Випадкове перемішування: затримки кожного потоку переставлено між його записами."""
    rng = np.random.default_rng([12, seed])
    rng.uniform(1, 23)      # результат не потрібен; виклик лишено, щоб випадкові числа збігалися з використаними у статті
    return [s['t'] + rng.permutation(s['r'] - s['t']) for s in streams]


def restored(receipts):
    """Те саме перемішування, але моменти надходження в кожному потоці відсортовано."""
    return [np.sort(r) for r in receipts]


def shared(streams, trig, n, rng):
    """Спільна затримка: усі події потоку, що виконали умову в одному вікні, мають одну випадкову затримку."""
    out = []
    for s, (i, w) in zip(streams, trig):
        d = rng.choice(s['r'] - s['t'], n)
        r = s['t'].copy()
        r[i] = s['t'][i] + d[w]
        out.append(r)
    return out


def interval(model, real, seed=3, B=10_000):
    """95 % інтервал для K: 24 години кожної доби вибирають із поверненням, окремо в кожній добі.
    model, real - масиви (доби, 24)."""
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, 24, (B, len(real), 24))
    k = np.arange(len(real))[None, :, None]
    a, b = model[k, ix].sum((1, 2)), real[k, ix].sum((1, 2))
    return np.quantile(a[b > 0] / b[b > 0], [.025, .975])
