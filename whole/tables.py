"""Generate the numerical appendix from receipts. All timings in seconds."""
import csv,json
from pathlib import Path
from statistics import mean,median
from .timeline import build
from .analyze import run
from .plan import T,L
D=Path('whole/data')
def data(file):return list(csv.DictReader((D/(file+'.csv')).open(encoding='utf-8-sig')))
def rows(dataset,stage):return [x for x in dataset if x['stage']==stage]
def f(x):return f'{float(x):.2f}' if x!='' else '—'
def name(m):return 'Terra' if m==T else 'Luna'
mode={'off':'元の実行','ready':'依存即時＋定型','combo':'＋先行検証'}
def render():
    build()
    lines=['# W5 数値付録','',
        '秒単位。OFFは元の実行、readyは依存充足時の実行と証拠に基づく定型報告、comboはさらに検証先行を許可した条件。平均とp50は別集計。p95は今回の件数では最大値。表中の費用は米ドルでの推定。','']
    for stage,title in [('main','P3 本評価'),('long','35step 追加試験'),('named','4役を明記したLuna追加試験')]:
        a=rows(data('summary'),stage)
        if not a:continue
        a.sort(key=lambda x:(x['model']!=T,list(mode).index(x['mode'])))
        lines.extend(['## '+title,'','|モデル|条件|n|平均|p50|p95|採点合格|証拠充足|4役の証拠※|全役成功※|先行採用/開始|定型報告|',
                      '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for r in a:
            lines.append(f"|{name(r['model'])}|{r['mode']}|{r['n']}|{f(r['mean'])}|{f(r['p50'])}|{f(r['p95'])}|{r['strict']}|{r['covered']}|{r['evidence']}|{r['all_ok']}|{r['adopted']}/{r['launched']}|{r['bound']}|")
        lines.extend(['','※ 証拠充足は公式採点、全ログと必要なシャードの取得、厳密な設定、対象ファイルだけの変更、最終パッチ後の同一版での検証を要求。4役の証拠はさらに4役が起動し、パッチ担当が1回だけ書き、検証担当が実ファイルを検証した場合。全役成功は、4役の証拠を満たし、全担当が完了を申告した場合。','',
           '|モデル|条件|API数|親API数|入力|読込|書込|出力|合計費用|合格1件あたり|',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for r in a:
            d=f"{float(r['usd_ok']):.6f}" if r['usd_ok'] else '—'
            lines.append(f"|{name(r['model'])}|{r['mode']}|{r['calls']}|{r['root_calls']}|{r['input']}|{r['cache_read']}|{r['cache_write']}|{r['output']}|{float(r['usd']):.6f}|{d}|")
        lines.extend(['','入力は読込・書込を含む。費用は失敗の消費を含め、既存採点の合格件数で除算した。','',
             '|モデル|対照 → 候補|平均短縮|平均時間比の短縮率|中央値比の短縮率|費用増減|短縮組|反復ごとの短縮秒|',
             '|---|---|---:|---:|---:|---:|---:|---|'])
        for r in rows(data('paired'),stage):
            lines.append(f"|{name(r['model'])}|{r['base']} → {r['test']}|{f(r['mean'])}|{float(r['pct_mean']):.1f}%|{float(r['pct_median']):.1f}%|{float(r['cost_change']):+.1f}%|{r['wins']}/{r['n']}|{r['delta_series']}|")
        lines.extend(['','短縮は対照から候補を引いた値。費用増減はプラスなら高くなったことを示す。','',
          '|モデル|組|条件|合計|パッチ書込|担当完了|検証役開始|検証役終了|最後の役|最後の役の終了後|',
          '|---|---:|---|---:|---:|---:|---:|---:|---|---:|'])
        a=rows(data('trials'),stage)
        a.sort(key=lambda x:(x['model']!=T,x['pair'],list(mode).index(x['mode'])))
        for r in a:
            c=next(x for x in rows(data('critical'),stage) if all(x[k]==r[k] for k in ('model','pair','mode')))
            lines.append(f"|{name(r['model'])}|{r['pair']}|{r['mode']}|{f(r['wall_s'])}|{f(r['patch_s'])}|{f(r['patch_finish_s'])}|{f(r['verify_s'])}|{f(r['verify_finish_s'])}|{c['last_role']}|{f(c['after_last'])}|")
        lines.extend(['','検証役の時刻が空欄なら、親が検証した場合など独立した役がいなかったことを示す。最後の役の終了後には親の推論、ツール、採点などが入る。',''])
    Path('whole/TABLES.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':
    run()
    render()
