"""Рисунки 1-3. Запуск після 01_analysis.py: python code/02_figures.py"""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.patches import FancyBboxPatch
import common as c
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
RED, GREY, BLUE = '#a8441f', '#596778', '#2f4b73'


def save(f, name):
    f.savefig(os.path.join(c.OUT, name), dpi=250, bbox_inches='tight'); plt.close(f)


def fig1():
    f, a = plt.subplots(figsize=(6.5, 2.5)); a.set_xlim(0, 100); a.set_ylim(0, 40); a.axis('off')
    def box(x, y, w, h, t, col='#eef1f5'):
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3', fc=col, ec=GREY)); a.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=6.8)
    def arrow(x1, y1, x2, y2): a.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='->', color='#333', lw=1, shrinkA=0, shrinkB=0))
    def bracket(x1, x2, y, t):
        a.plot([x1, x1, x2, x2], [y + 2, y, y, y + 2], color=RED, lw=1); a.text((x1 + x2) / 2, y - 3.5, t, ha='center', color=RED)
    box(1, 30, 22, 8, 'Усі записи вікна'); box(26, 30, 22, 8, 'Надійшли\nдо дедлайну'); box(51, 30, 47, 8, 'Випущені механізмом\nдо дедлайну')
    arrow(23.5, 34, 25.5, 34); arrow(48.5, 34, 50.5, 34)
    for x, t in ((1, 'Еталон\n(за часом виміру)'), (26, 'Доступна\n(за часом виміру)'), (51, 'Випущена\n(за часом виміру)'), (76, 'Фактична\n(за порядком випуску)')):
        box(x, 14, 22, 8, t, '#ffffff'); arrow(x + 11, 29.5, x + 11, 22.5)
    bracket(12, 36.3, 9, 'недоставка'); bracket(37.7, 61.3, 9, 'утримання'); bracket(62.7, 87, 9, 'порядок')
    save(f, 'fig1.png')


def fig2():
    f, a = plt.subplots(figsize=(6.5, 2.3)); a.axvspan(0, 60, color='#eef1f5', lw=0)
    for m, r, v in ((0, 20, 12), (15, 15, 9), (30, 30, 7), (45, 90, 11)):      # хвилини від 12:00: вимір, надходження, значення
        a.plot([m, r], [1, 0], color=GREY, lw=1); a.plot(m, 1, 'o', color=GREY); a.plot(r, 0, 'o', color=RED)
        a.text(m, 1.12, str(v), ha='center'); a.text(r, -.27, str(v), ha='center')
    a.axvline(75, ls='--', color='#333', lw=1); a.text(76.5, .72, 'дедлайн 13:15'); a.text(58.5, 1.12, 'вікно', ha='right', color=GREY)
    a.set_yticks([1, 0], ['Час виміру', 'Час надходження']); a.set_ylim(-.42, 1.38); a.set_xlim(-5, 97)
    a.set_xticks(range(0, 91, 15), ['12:00', '12:15', '12:30', '12:45', '13:00', '13:15', '13:30'])
    a.spines['left'].set_visible(False); a.tick_params(axis='y', length=0); save(f, 'fig2.png')


def fig3():
    T = pd.read_csv(os.path.join(c.OUT, 'table4.csv')); M = pd.read_csv(os.path.join(c.OUT, 'models_by_day.csv'))
    order = ['Binance', 'BTC', 'ETH', 'Coinbase']; lab = ['Binance:\nBTC і ETH', 'BTC:\nдві біржі', 'ETH:\nдві біржі', 'Coinbase:\nBTC і ETH']
    f, axs = plt.subplots(1, 2, figsize=(6.4, 3.2), sharey=True, layout='constrained')
    for a, (ru, title) in zip(axs, (('size10', 'Велика угода'), ('move001', 'Рух ціни 0,01 %'))):
        a.axvline(1, color='#6b6b6b', lw=1, ls='--')
        for i, p in enumerate(order):
            y = 3 - i; first = i == 0
            for m, dy, mk, col, t in (('shuffled', .12, 'D', '#b4441c', 'Випадкові затримки, чотири доби'), ('restored', -.1, 's', BLUE, 'Те саме, порядок у потоках відновлено')):
                q = T[(T.pair == p) & (T.rule == ru) & (T.model == m)].iloc[0]
                a.plot([q.K_low, q.K_high], [y + dy] * 2, color=col, lw=1.6); a.plot(q.K, y + dy, mk, ms=5, color=col, ls='none', label=t if first else None)
            z = M[(M.pair == p) & (M.rule == ru)].pivot(index='day', columns='model', values='changed'); z = z[z.real >= 10]
            k = (z.shuffled / z.real); old = k.index.isin(c.EXPLORE)
            a.plot(k[~old], [y - .32] * (~old).sum(), 'o', ms=3.3, color='#8a96a6', label='Окрема доба (перевірка)' if first else None)
            a.plot(k[old], [y - .32] * old.sum(), 'o', ms=3.3, mfc='white', color='#8a96a6', label='Окрема доба (січень, лютий)' if first else None)
        a.set_xscale('log'); a.set_xlim(.07, 18); a.set_xticks([.1, .2, .5, 1, 2, 5, 10], ['0,1', '0,2', '0,5', '1', '2', '5', '10']); a.minorticks_off()
        a.set_title(title, fontsize=8); a.set_ylim(-.6, 3.5); a.set_yticks([3, 2, 1, 0], lab); a.grid(axis='x', lw=.4, color='#ddd'); a.set_axisbelow(True)
        a.set_xlabel('K: модель / реальні затримки')
    f.legend(*axs[0].get_legend_handles_labels(), loc='outside lower center', ncols=2, frameon=False); save(f, 'fig3.png')


fig1(); fig2(); fig3(); print('рисунки збережено в results/')
