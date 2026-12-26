"""Build the per-run visual timeline from observed intervals. No reconstructed latencies."""
import html, json, csv
from pathlib import Path
from collections import Counter
from statistics import mean
D=Path('whole/data')
def load(stage):return [json.loads(s) for s in (D/(stage+'.jsonl')).read_text(encoding='utf8').splitlines()]
def build():
    data=load('main')
    if (D/'long.jsonl').exists():data+=load('long')
    if (D/'named.jsonl').exists():data+=load('named')
    index={(x['stage'],int(x['idx'])):x for x in csv.DictReader((D/'trials.csv').open(encoding='utf-8-sig'))}
    total=max(x['wall'] for x in data)
    order={'off':0,'ready':1,'combo':2}
    colors={'root':'#465677','explorer':'#19759b','analyzer':'#3b8576','patcher':'#aa6237','verifier':'#7a55aa'}
    page=['''<!doctype html><html lang="ja"><meta charset="utf-8"><title>W5 実測タイムライン</title>
    <style>body{background:#f7f8f7;color:#14283d;font:14px system-ui,sans-serif;margin:auto;padding:22px;max-width:1130px}h1{font-size:23px}h2{font-size:18px;margin:32px 0 8px}section{background:white;padding:14px 18px;border:1px solid #dbe1e5;border-radius:8px;margin:10px 0}summary{cursor:pointer;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}small,.hint{color:#496272}.line{display:grid;grid-template-columns:74px 1fr;align-items:center;height:22px}.track{height:100%;position:relative;border-left:1px solid #dadfe5}.track i,.track u{position:absolute;top:4px;height:14px;border-radius:3px}.track u{background:#dce4e9;top:0;height:22px;border-radius:0}.track b{position:absolute;bottom:0;border-left:1px dotted #a8b9c7;height:100%}.axis{font-size:11px;color:#637c89;position:absolute;transform:translate(-50%,0)}.s{font-size:18px;font-variant-numeric:tabular-nums}.note{font-size:12px;line-height:1.6}.badge{color:#344a69;background:#edf3f8;border-radius:4px;padding:4px 8px}pre{font:13px system-ui;white-space:pre-wrap;overflow-wrap:anywhere}em{color:#a84d23;font-style:normal}</style>
    <h1>W5　実APIの処理時間</h1><p class="hint">対象ごとに同じ試行番号を並べた。灰色は役の実行区間、色付きはHTTP要求から応答まで。斜線は隔離した検証役。各行の始点はグラフ作成開始。行を開くと実際の最終回答を表示。</p>''']
    key=None
    rows=[]
    for r in sorted(data,key=lambda x:(x['stage'],x['model'],x['pair'],order[x['mode']])):
        k=r['stage'],r['model'],r['pair']
        if k!=key:
            key=k
            page.append(f'<h2>{"P3" if k[0]=="main" else "Luna 4役明示" if k[0]=="named" else "35step"}　{k[1]}　#{k[2]}</h2>')
        t=index[r['stage'],r['idx']]
        flags=[]
        if t['bound']=='1':flags.append('実測値を束縛')
        if t['adopted']=='1':flags.append('先行検証を採用')
        if t['four']=='0':flags.append('4役未充足')
        if t['covered']=='0':flags.append('追加検査未達')
        if t['partial']!='0':flags.append('未完の役あり')
        if t['writes']!='1':flags.append('書込'+t['writes']+'回')
        label={'off':'元の実行','ready':'依存即時＋定型報告','combo':'先行検証も許可'}[r['mode']]
        page.append(f'<section><details><summary><strong>{label}</strong><span class="badge">{"　".join(flags) or "通常経路"}</span><span class="s">{r["wall"]/1000:.2f} 秒</span></summary><pre>{html.escape(r["final"])}</pre></details>')
        def pos(ms):return f'{100*ms/total:.3f}%'
        ticks=range(0,int(total/1000)+1,5)
        axis=''.join(f'<span class="axis" style="left:{pos(n*1000)}">{n}s</span>' for n in ticks)
        page.append('<div class="line"><small>経過</small><div class="track">'+axis+'</div></div>')
        for role,color in colors.items():
            page.append(f'<div class="line"><small>{role}</small><div class="track">')
            for n in ticks:page.append(f'<b style="left:{pos(n*1000)}"></b>')
            for group,tag in [('tasks','u'),('calls','i')]:
                for ev in r[group]:
                    if ev['role']!=role or 'end' not in ev:continue
                    start,end=ev['start'],ev['end']
                    bg='background:'+color if tag=='i' else ''
                    if tag=='i' and ev['scope']=='private':bg=f'background:repeating-linear-gradient(45deg,{color} 0 5px,#b69cd5 5px 8px)'
                    page.append(f'<{tag} title="{start/1000:.2f} → {end/1000:.2f}s" style="left:{pos(start)};width:{pos(end-start)};{bg}"></{tag}>')
            page.append('</div></div>')
        last=max(r['tasks'],key=lambda x:x.get('end',0),default={})
        v=t['verify_finish_s']
        remaining=(r['wall']/1000-float(v)) if v else None
        rows.append(dict(stage=k[0],model=k[1],pair=k[2],mode=r['mode'],last_role=last.get('role'),after_verify=remaining,
                    after_last=(r['wall']-last.get('end',0))/1000,root_calls=t['root_calls'],role_calls=len(r['calls'])-int(t['root_calls'])))
        page.append(f'<div class="note">API {len(r["calls"])} 回　費用推定 ${r["usd"]:.6f}　ログ等 {t["reads"]} 件　書込 {t["writes"]} 回　最終の役 {last.get("role","—")}　既存採点 {"合格" if r["strict"] else "不合格"}</div></section>')
    page.append('</html>')
    Path('whole/Timeline.html').write_text(''.join(page),encoding='utf8')
    with (D/'critical.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':build()
