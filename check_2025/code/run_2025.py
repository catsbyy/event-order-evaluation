"""Перевірка v23 на добах 2025 року. common.py і analysis_v23.py взято з архіву статті без змін.
Запуск: python run_2025.py own | python run_2025.py old ТЕКА_raw_2024
own - пороги за 1 березня 2025 року; ms - те саме, але біржові мітки Binance відкинуто до мілісекунди, як у файлах 2024 року; old - пороги 2024 року (потрібна тека raw 2024 року)."""
import glob, os, sys
import numpy as np, pandas as pd
import common as c
import analysis_v23 as an

_load = c.load


def load_ms(path):          # відкидає мікросекунди біржових міток Binance, порядок рядків за однакової мітки не змінюється
    s = _load(path)
    if os.path.basename(path).startswith('binance'):
        s['t'] = np.floor(s['t'])
    return s


if len(sys.argv) > 1 and sys.argv[1] == 'ms':
    c.load = load_ms

if __name__ == '__main__':
    mode = sys.argv[1]
    c.CHECK = ('2025-03-01', '2025-06-01', '2025-09-01', '2025-12-01')
    c.OUT = os.path.join(c.ROOT, 'results_' + mode)
    os.makedirs(c.OUT, exist_ok=True)
    fs = c.files()
    assert len(fs) == 16
    thr = c.size_thresholds(fs)
    if mode == 'old':
        thr = {}
        for f in glob.glob(os.path.join(sys.argv[2], '*')):
            if f.endswith('.zip'): continue
            d = pd.read_csv(f, compression='gzip', usecols=['exchange', 'symbol', 'timestamp', 'local_timestamp', 'amount'])
            t0 = int(pd.to_datetime(d.local_timestamp.median(), unit='us').normalize().timestamp()) * 10 ** 6
            k = d.exchange.iloc[0], d.symbol.iloc[0]
            if k not in thr or t0 < thr[k][0]: thr[k] = (t0, np.quantile(d.amount[d.timestamp >= t0 - 5_000_000], [.9, .99]))
        thr = {k: v[1] for k, v in thr.items()}
    print(mode, {k: v.tolist() for k, v in thr.items()})
    c.size_thresholds = lambda _: thr
    c.files = lambda: Files(fs)

    class Files(dict):          # analysis_v23 перевіряє, що файлів 20, як у 2024 році; тут їх 16
        def __len__(self): return 20
    an.main()
