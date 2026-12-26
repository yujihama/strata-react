"""Phase comparison using measured non-overlapping intervals of the original P3 trials."""
import statistics as s
from pathlib import Path
from .tables import data,T,L
names=['最初の役の開始まで','各役の実行区間','最後の役の終了後']
out=['''<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>W5 全体の実測</title>
<style>
body{margin:0;color:var(--foreground,#172739);font:13px var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
header,section{display:flex;align-items:center;justify-content:space-between;gap:4px;flex-wrap:wrap}
header{margin:0 0 8px}small{font-size:12px;opacity:.8}section{font-weight:600;margin:17px 0 5px}
aside{display:flex;flex-wrap:wrap;gap:5px 14px;font-size:12px}
i{display:inline-block;height:10px;width:10px;border-radius:2px;margin-right:5px}
.row{display:grid;grid-template-columns:112px 1fr 59px 55px;align-items:center;height:30px;gap:7px}
.row strong,.row span{text-align:right}
.a{background:var(--chart-2,#296ca3)}.b{background:var(--chart-3,#209882)}.c{background:var(--chart-4,#ce8b26)}
.bar{display:flex;height:16px;overflow:hidden;border-radius:3px;background:color-mix(in srgb,var(--foreground,#333) 6%,transparent)}
footer{margin-top:10px;font-size:12px;opacity:.85;line-height:1.6}
@media(max-width:480px){.row{grid-template-columns:93px 1fr 50px 47px;font-size:12px;gap:4px}aside{font-size:11px}section{margin-top:12px}}
</style>
<header><b>W5 全体の平均所要時間</b><small>元の依頼文 · 各条件4回 · 秒</small></header><aside>''']
out.extend(f'<div><i class="{k}"></i>{n}</div>' for k,n in zip('abc',names))
out.append('</aside>')
for m in (T,L):
    out.append(f'<section>{m}<small>元の実行からの短縮率</small></section>')
    for mode,label in [('off','元の実行'),('ready','依存即時＋定型'),('combo','さらに検証先行')]:
        a=[r for r in data('phases') if (r['stage'],r['model'],r['mode'])==('main',m,mode)]
        assert len(a)==4
        phases=[s.mean(float(r[k]) for r in a) for k in ('first_s','team_s','finish_s')]
        t=sum(phases)
        if mode=='off':base=t
        pct='基準' if mode=='off' else f'{100*(1-t/base):.1f}%'
        bars=''.join(f'<div class="{c}" title="{n} {v:.3f}秒" style="width:{100*v/22:.4f}%"></div>' for c,n,v in zip('abc',names,phases))
        out.append(f'<div class="row">{label}<div class="bar">{bars}</div><strong>{t:.2f}秒</strong><span>{pct}</span></div>')
out.append('<footer>検証先行の開始はTerra 4/4回、Luna 0/4回。中央の区間は最初の役が始まってから最後の役が終わるまでで、途中の親の判断も含む。</footer></html>')
Path('whole/Overview.html').write_text(''.join(out),encoding='utf8')
