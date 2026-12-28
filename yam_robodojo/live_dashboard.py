"""Local live view of the robots: python live_dashboard.py, then open http://127.0.0.1:8767

The VM only sends a small log over one SSH connection. Scoring and drawing happen on this PC.
It never starts the VM or changes anything on it. Progress uses the PROPOSED score in reward_progress.py.
The final reward of each finished attempt is the live training reward, exactly as the collector saved it.
"""
import atexit, base64, json, shutil, subprocess, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
import reward_progress as rp

HERE = Path(__file__).resolve().parent
KEEP = HERE.parent/'results/live'
from vm_config import vm_args
VM = vm_args()
REMOTE = 'exec nice -n 19 python3 sim/skill/live_feed.py sim/skill'
PORT = 8767


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.link, self.vm, self.workers, self.done, self.images = 'connecting', {}, {}, [], {}

    def reset(self):
        # Each connection resends the logs from the start, so rebuild instead of double counting.
        self.workers, self.done = {}, []

    def ingest(self, message):
        with self.lock:
            self.vm = {k: message.get(k) for k in ('utc', 'up', 'off', 'load', 'gpu', 'stage', 'fit', 'speed')}
            for key, blob in message['cams'].items():
                self.images[key] = base64.b64decode(blob)
            for worker, text in message['new'].items():
                for line in text.splitlines():
                    self.row(worker, json.loads(line), message['utc'])
                w = self.workers[worker]
                for s in w['slots'].values():
                    if s.pop('dirty', False):
                        self.measure(s)

    def row(self, worker, r, utc):
        if r['k'] == 'start':
            self.workers[worker] = dict(began=r['utc'], seen=r['utc'], jobs=r['jobs'],
                slots={i: dict(rows=[], end=None, trace=[]) for i in range(len(r['jobs']))})
            return
        w = self.workers[worker]
        s = w['slots'][r['s']]
        if r['k'] == 'f':
            state = r.get('q') or [0.]*14
            if 'g' in r:
                state[6], state[13] = r['g']
            s['rows'].append(dict(family=r['y'], t=r['t'], hands=r['h'], state=state, objects=r['o'], events=dict(inserted=r['i'])))
            s['dirty'] = True
            w['seen'] = utc
        elif r['k'] == 'end':
            job = w['jobs'][r['s']]
            if not s['trace'] and s['rows']:
                self.measure(s)
            s['end'] = dict(name=job['name'], layout=job['layout'], net=r['net'], success=r['success'], steps=r['steps'], reason=r['reason'],
                            utc=r['utc'], task=s['rows'][0]['family'] if s['rows'] else '', best=max([p for _, p in s['trace']], default=0), worker=worker, slot=r['s'])
            self.done.append(s['end'])

    def measure(self, s):
        rows = s['rows']
        terms = rp.potential(rows)
        phi = sum(terms.values())
        s['trace'] = [[r['t'], round(float(p), 4)] for r, p in zip(rows, phi) if r['t'] % 25 == 0 or r is rows[-1]]
        now = {k: float(v[-1]) for k, v in terms.items()}
        charger = rows[0]['family'] == '20'
        full = rp.CHARGER if charger else rp.MUG
        names = ['charger'] if charger else ['mug0', 'mug1', 'mug2']
        rise = max(rows[-1]['objects'][k][2]-rows[0]['objects'][k][2] for k in names)
        share = {k: now[k]/full[k]*(1 if charger else 3) for k in full}
        if charger:
            did = ('Plugged in' if rows[-1]['events']['inserted'] else 'Entering the outlet' if share['insert'] > .05 else 'Lined up over an outlet' if share['align'] > .3 and share['lift'] > .1
                   else 'Carrying toward the socket' if share['carry'] > .15 else 'Holding it up' if share['lift'] > .3 else 'Reaching for the charger' if share['reach'] > .5 else 'Searching')
        else:
            hung = round(share['hung'])
            did = (f'{hung} of 3 mugs hung' if hung else 'Carrying toward the rack' if share['carry'] > .15 else 'Holding a mug up' if share['lift'] > .3
                   else 'Reaching for a mug' if share['reach'] > .8 else 'Searching')
        s.update(task='Charger' if charger else 'Mugs', now=round(float(phi[-1]), 4), most=round(sum(full.values()), 2), did=did, rise=round(100*rise, 1),
                 parts=[[k, round(now[k], 4), full[k]] for k in full])

    def view(self):
        with self.lock:
            robots, rate, busy, actions = [], 0, 0, 0
            newest = max([w['seen'] for w in self.workers.values()], default=0)
            for key, w in sorted(self.workers.items()):
                if w['seen'] < newest-240:      # an earlier run that has ended
                    continue
                ticks = [s['rows'][-1]['t'] if s['rows'] else 0 for s in w['slots'].values()]
                running = [s for s in w['slots'].values() if s['end'] is None]
                if running and w['seen'] > w['began']:
                    rate += sum(ticks)*3600/(w['seen']-w['began'])
                for i, s in w['slots'].items():
                    if s['end'] is None:
                        busy += 1
                        actions += ticks[i]
                    if s['trace']:
                        robots.append(dict(id=f'{key}_{i}', layout=w['jobs'][i]['layout'], attempt=w['jobs'][i]['name'], t=ticks[i], end=s['end'],
                            **{k: s[k] for k in ('task', 'now', 'most', 'did', 'rise', 'parts', 'trace')}))
            return dict(link=self.link, vm=self.vm, robots=robots, busy=busy, rate=round(rate), actions=actions+sum(d['steps'] for d in self.done),
                        done=self.done[::-1][:60], attempts=len(self.done), wins=sum(d['success'] for d in self.done))


STATE = State()
process = None


def stop_link():
    if process and process.poll() is None:
        subprocess.run(['taskkill', '/T', '/F', '/PID', str(process.pid)], capture_output=True)


def follow():
    global process
    gcloud = shutil.which('gcloud.cmd') or shutil.which('gcloud')
    hidden = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    while True:
        try:
            up = subprocess.run([gcloud, 'compute', 'instances', 'describe', *VM, '--format=value(status)'], capture_output=True, text=True, timeout=60, creationflags=hidden).stdout.strip()
            if up == 'RUNNING':
                process = subprocess.Popen([gcloud, 'compute', 'ssh', *VM, '--command', REMOTE], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                           stderr=subprocess.DEVNULL, text=True, encoding='utf-8', creationflags=hidden)
                first = True
                for line in process.stdout:
                    if line.startswith('FEED'):
                        if first:
                            with STATE.lock:
                                STATE.reset()
                            first = False
                        STATE.ingest(json.loads(line[4:]))
                        STATE.link = 'live'
                        keep()
                STATE.link = 'reconnecting'
            else:
                STATE.link = 'vm off' if up else 'cannot reach Google Cloud'
        except Exception as e:
            print('link problem:', repr(e), flush=True)
            STATE.link = 'reconnecting'
        time.sleep(20 if STATE.link == 'reconnecting' else 60)


def keep():
    """Last view, so the page still shows something after the VM is off."""
    if STATE.workers:
        KEEP.mkdir(exist_ok=True)
        tmp = KEEP/'last.tmp'
        tmp.write_text(json.dumps(STATE.view()))
        tmp.replace(KEEP/'last.json')
        for k, v in STATE.images.items():
            (KEEP/(k.replace('/', '-')+'.jpg')).write_bytes(v)


def project():
    """Hand-kept list of steps, results/live/project.json: {updated, summary, steps: [{name, state, note}]}."""
    try:
        return json.loads((KEEP/'project.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def current():
    v = dict(STATE.view(), project=project())
    if not v['robots'] and (KEEP/'last.json').exists():
        old = json.loads((KEEP/'last.json').read_text())
        v = dict(old, project=v['project'], link=v['link'], vm=v['vm'] or old['vm'], saved=True, busy=0, rate=0)
    return v


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.headers.get('Host') not in (f'127.0.0.1:{PORT}', f'localhost:{PORT}'):
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path == '/':
            data, kind = (HERE/'live_dashboard.html').read_bytes(), 'text/html; charset=utf-8'
        elif path == '/data':
            data, kind = json.dumps(current(), separators=(',', ':')).encode(), 'application/json'
        elif path.startswith('/cam/'):
            key = path[5:]
            name = key.replace('/', '-')
            data, kind = STATE.images.get(key), 'image/jpeg'
            if data is None and all(c.isalnum() or c in '-_' for c in name) and (KEEP/(name+'.jpg')).exists():
                data = (KEEP/(name+'.jpg')).read_bytes()
            if data is None:
                return self.send_error(404)
        else:
            return self.send_error(404)
        self.send_response(200)
        for k, v in (('Content-Type', kind), ('Content-Length', str(len(data))), ('Cache-Control', 'no-store'), ('X-Content-Type-Options', 'nosniff'),
                     ('Content-Security-Policy', "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'")):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)


if __name__ == '__main__':
    atexit.register(stop_link)
    threading.Thread(target=follow, daemon=True).start()
    print(f'Dashboard: http://127.0.0.1:{PORT}', flush=True)
    try:
        ThreadingHTTPServer(('127.0.0.1', PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
