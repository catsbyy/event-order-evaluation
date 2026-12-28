"""Приклад із підрозділу 3.6 (таблиця 2): перехід через поріг 10, чотири відповіді для одного вікна.
Час у хвилинах від 12:00. Запуск: python code/03_example.py"""
RECORDS = [(0, 12, 20), (15, 9, 15), (30, 7, 30), (45, 11, 90)]   # (час виміру, значення, час надходження)
DEADLINE = 75                                                     # 13:15


def crossing(values, threshold=10):
    return any(a < threshold <= b for a, b in zip(values, values[1:]))


def answers(buffer):
    release = lambda r: max(r[2], r[0] + buffer) if buffer else r[2]
    by_time = lambda rows: [v for _, v, _ in sorted(rows)]
    ref = by_time(RECORDS)
    available = by_time([r for r in RECORDS if r[2] <= DEADLINE])
    out = [r for r in RECORDS if release(r) <= DEADLINE]
    return {'еталон': ref, 'доступна': available, 'випущена': by_time(out), 'фактична': [r[1] for r in sorted(out, key=release)]}


for b in (0, 15):          # без буфера і статичний буфер 900 с
    print('Буфер %d хв' % b)
    for name, seq in answers(b).items():
        print('   %-9s %-14s %s' % (name, seq, 'так' if crossing(seq) else 'ні'))
