"""Aggregate the archived checks. Never count forced predicate values as physical successes."""
from pathlib import Path
import json
import csv
import math
from yam_tasks import TASKS
from yam_rewards import write

ROOT = Path(__file__).resolve().parents[1]/'results'
OUT = ROOT/'reward_phase1'
signals = {
'03':'Reach, lift, carry toward box',
'05':'Reach, lift, carry toward holder',
'13':'Native cover and uncover sequence',
'17':'Native press and release sequence',
'20':'Reach, lift, carry, insertion',
'21':'Reach, lift, carry, insertion per tube',
'28':'Reach and lift only',
'34':'Reach, lift, carry toward stack base',
'35':'Tool pushes and alignment, forbidden lift veto',
'39':'Reach, lift, carry toward assigned basket'}
reference = {
'03':'Correct packing and a misplaced item',
'05':'Three supported mugs and a dropped mug',
'13':'Correct uncover order and an early reveal',
'17':'Correct counts and one extra press',
'20':'Seated upright charger and a shallow near miss',
'21':'All tubes seated and one missing tube',
'28':'Separated categories and a mixed basket',
'34':'Correct poles and one misplaced block',
'35':'Three tool pushes and a forbidden lift',
'39':'Assigned baskets and a swapped pair'}


def main():
    replay = list(csv.DictReader((OUT/'replay/summary.csv').open()))
    rows = []
    details = ''
    for task in TASKS:
        key = task.family
        native = json.loads((OUT/'native'/f'{task.name}.json').read_text())
        assert native['family']==key and native['task']==task.name
        assert native['controlled_rewards']==[0.]*(len(native['stages'])-1)+[1.]
        assert sum(native['stages'])==native['clauses']>0
        hold = native['hold']
        assert len(hold)==12 and all(math.isfinite(v) for v in hold)
        drift = max(abs(sum(hold[:i])) for i in range(1,len(hold)+1))
        episodes = [e for e in replay if e['family']==key]
        assert episodes and all(e['task']==task.name for e in episodes)
        wins = sum(e['native_success']=='True' for e in episodes)
        rows.append(dict(task=task.name,signal=signals[key],hold_max_drift=drift,
                         clauses=native['clauses'],stages=len(native['stages']),
                         replay_steps=sum(int(e['steps']) for e in episodes),episodes=len(episodes),
                         physical_wins=wins,needed=reference[key]))
        links = ' '.join(f'<a href="replay/{key}_{e["layout"]}.csv">Layout {e["layout"]}</a>' for e in episodes)
        details += f"""<tr><td><a href="native/{task.name}.json">{task.name.replace('_',' ')}</a><br>
        <small>{signals[key]}</small></td><td>{drift:.2g}</td><td>{native['clauses']}</td>
        <td>{wins} / {len(episodes)}<br>{links}</td><td>{reference[key]}</td></tr>"""
    write(OUT/'coverage.csv',rows)
    count = sum(r['clauses'] for r in rows)
    steps = sum(r['replay_steps'] for r in rows)
    wins = sum(r['physical_wins'] for r in rows)
    page = f"""<!doctype html><html lang=en><meta charset=utf-8><title>Reward validation · YAM</title>
    <style>body{{margin:5% auto;width:94%;max-width:1150px;color:#162d43;font:16px/1.55 system-ui}}
    th,td{{padding:13px;text-align:left;border-bottom:1px solid #ccd9df}}th{{background:#eef5f6}}
    table{{border-collapse:collapse;width:100%}}a{{color:#00675d}}small{{color:#425b70}}
    strong{{color:#913900}}section{{overflow:auto}}</style>
    <h1>Reward validation · 10 tasks</h1>
    <p><strong>Physical completion evidence pending.</strong> {wins} successes across {len(replay)} checkpoint trials.
    The controlled checks exercise scoring logic. They do not show that a robot can complete the task.</p>
    <p>Each live Isaac trial held the reset command for 12 ticks on layout 0. Drift measures the largest absolute
    cumulative reward during that hold. For each controlled test, we supplied synthetic predicate values
    to the native reward manager and withheld one required clause at a time. All {count} omissions prevented
    stage advancement. Supplying all conditions in order produced the final reward in all ten tasks.</p>
    <section><table><tr><th>Task and live progress signal</th><th>Hold drift</th><th>Omissions</th>
    <th>Checkpoint wins</th><th>Physical comparison needed</th></tr>{details}</table></section>
    <p>Checkpoint 11,000 · {steps:,} actions. Button and cover history was absent from the old logs.
    Only outcomes could be replayed for these tasks. Lift uses gripper proximity, aperture and height as a proxy.
    Transport uses the initial goal location. Neither guarantees a valid grasp or placement.</p>
    <p><a href="coverage.csv">Coverage</a> · <a href="replay/summary.csv">Episode metrics</a> ·
    <a href="../charger_validation/index.html">Scripted charger attempts</a></p></html>"""
    (OUT/'index.html').write_text(page,encoding='utf8')
    print(count,steps,wins,max(r['hold_max_drift'] for r in rows))


if __name__=='__main__':
    main()
