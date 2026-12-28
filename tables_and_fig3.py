"""Таблиці 3-5 та рисунок 3 статті: зводить результати трьох років.
Запуск після розрахунків: python tables_and_fig3.py. Створює table3_by_year.csv, table4_by_year.csv, table5_by_buffer.csv, fig3_by_year.png."""
import os
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
DIRS = {'2024': 'main_2024/results', '2025': 'check_2025/results_own', '2026': 'check_2026/results_own'}
read = lambda f: pd.concat([pd.read_csv(os.path.join(H, p, f)).assign(year=y) for y, p in DIRS.items()])
t3, t4 = read('table3.csv'), read('table4.csv')
main = lambda t: t[t.rule.isin(['size10', 'move001'])]
main(t3)[['pair', 'year', 'rule', 'disorder_min', 'disorder_max', 'changed', 'decisions', 'pct']].sort_values(['pair', 'rule', 'year']).to_csv(os.path.join(H, 'table3_by_year.csv'), index=False)
main(t4).pivot_table(index=['pair', 'rule'], columns=['model', 'year'], values='K').to_csv(os.path.join(H, 'table4_by_year.csv'))
t5 = read('buffer_5_4.csv').groupby(['pair', 'buffer_ms'])[['decisions', 'errors', 'nondelivery', 'holding', 'order']].sum()
t5['errors_pct'] = (100 * t5.errors / t5.decisions).round(2)
t5.to_csv(os.path.join(H, 'table5_by_buffer.csv'))
S = main(t4)[main(t4).model == 'shuffled']
order = ['Binance', 'BTC', 'ETH', 'Coinbase']; lab = ['Binance:\nBTC і ETH', 'BTC:\nдві біржі', 'ETH:\nдві біржі', 'Coinbase:\nBTC і ETH']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.1), sharey=True, layout='constrained')
for a, (ru, t) in zip(axs, (('size10', 'Велика угода'), ('move001', 'Рух ціни 0,01 %'))):
    a.axvline(1, color='#6b6b6b', lw=1, ls='--')
    for y, dy, mk, col in (('2024', .24, 'D', '#b4441c'), ('2025', 0, 's', '#2f4b73'), ('2026', -.24, 'o', '#5b8db8')):
        for i, p in enumerate(order):
            q = S[(S.pair == p) & (S.rule == ru) & (S.year == y)].iloc[0]
            a.plot([q.K_low, q.K_high], [3 - i + dy] * 2, color=col, lw=1.6)
            a.plot(q.K, 3 - i + dy, mk, ms=5, color=col, ls='none', label=y if i == 0 else None)
    a.set_xscale('log'); a.set_xlim(.4, 6.5); a.set_xticks([.5, .7, 1, 1.5, 2, 3, 5], ['0,5', '0,7', '1', '1,5', '2', '3', '5']); a.minorticks_off()
    a.set_title(t, loc='left'); a.set_ylim(-.5, 3.5); a.set_yticks([3, 2, 1, 0], lab); a.grid(axis='x', lw=.4, color='#ddd'); a.set_axisbelow(True)
    a.set_xlabel('K: модель / реальні затримки')
fig.legend(*axs[0].get_legend_handles_labels(), loc='outside lower center', ncols=3, frameon=False)
fig.savefig(os.path.join(H, 'fig3_by_year.png'), dpi=250)
