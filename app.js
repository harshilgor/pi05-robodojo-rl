const $ = id => document.getElementById(id), NS = 'http://www.w3.org/2000/svg';
const el = (tag, attrs = {}, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; };
const signed = (v, digits) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(digits);
const percent = v => signed(Math.round(v * 100), 0) + '%';

// ---- The run, move by move
const file = i => `run/${String(i).padStart(2, '0')}.jpg`;
let at = 0, timer = null;
function show(i) {
  at = Math.max(0, Math.min(NOTES.length - 1, i));
  for (const v of ['v0', 'v1', 'v2']) $(v).style.backgroundImage = `url(${file(at)})`;
  $('note').textContent = NOTES[at]; $('seek').value = at; $('count').textContent = `${at + 1} of ${NOTES.length}`;
  $('seek').setAttribute('aria-valuetext', `Move ${at + 1} of ${NOTES.length}`);
  $('prev').disabled = at === 0; $('next').disabled = at === NOTES.length - 1;
  if (at + 1 < NOTES.length) new Image().src = file(at + 1);
}
function stop() { clearInterval(timer); timer = null; $('play').textContent = 'Play'; }
$('play').onclick = () => {
  if (timer) return stop();
  if (at === NOTES.length - 1) show(0);
  $('play').textContent = 'Pause';
  timer = setInterval(() => { show(at + 1); if (at === NOTES.length - 1) stop(); }, 2600);
};
$('prev').onclick = () => { stop(); show(at - 1); };
$('next').onclick = () => { stop(); show(at + 1); };
$('seek').oninput = e => { stop(); show(+e.target.value); };
$('seek').max = NOTES.length - 1; show(0);

// ---- Shared by both charts
const tip = $('tip');
function tell(x, y, text) { tip.textContent = text; tip.style.display = 'block'; tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - tip.offsetWidth - 8)) + 'px'; tip.style.top = Math.min(y + 16, innerHeight - tip.offsetHeight - 8) + 'px'; }
const hush = () => { tip.style.display = 'none'; };
function table(host, head, rows) {
  const t = document.createElement('table'), add = (cells, tag) => { const r = document.createElement('tr'); cells.forEach(c => { const d = document.createElement(tag); d.textContent = c; if (tag === 'td') d.className = 'num'; r.append(d); }); t.append(r); };
  add(head, 'th'); rows.forEach(r => add(r, 'td')); host.replaceChildren(t);
}

// ---- Skill bars
function skill() {
  const W = Math.max(300, $('skill').clientWidth), small = W < 560, L = small ? 8 : 250, R = small ? 58 : 64, row = small ? 52 : 38, T = 34, H = T + SKILL.length * row + 26, lo = -.05, hi = .25;
  const X = v => L + (v - lo) / (hi - lo) * (W - L - R), svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Skill after each change. The values are in the table below.' });
  for (const v of [0, .1, .2]) svg.append(el('line', { x1: X(v), x2: X(v), y1: T - 6, y2: H - 24, stroke: v ? 'var(--line)' : 'var(--soft)' }), el('text', { x: X(v), y: H - 6, 'text-anchor': 'middle' }, v.toFixed(1)));
  SKILL.forEach((s, i) => {
    const y = T + i * row + (small ? 22 : 9), h = 18, a = X(Math.min(0, s.value)), b = X(Math.max(0, s.value)), w = Math.max(1, b - a), r = Math.min(4, w), up = s.value >= 0;
    svg.append(el('text', small ? { x: L, y: y - 6, class: 'strong' } : { x: L - 14, y: y + 14, 'text-anchor': 'end', class: 'strong' }, s.name));
    const d = up ? `M${a} ${y}H${b - r}q${r} 0 ${r} ${r}V${y + h - r}q0 ${r} ${-r} ${r}H${a}Z` : `M${b} ${y}H${a + r}q${-r} 0 ${-r} ${r}V${y + h - r}q0 ${r} ${r} ${r}H${b}Z`;
    svg.append(el('path', { d, fill: s.last ? 'var(--s1)' : 'var(--mute)' }), el('text', { x: up ? b + 8 : X(0) + 8, y: y + 14, class: 'strong' }, signed(s.value, 3)));
    const hit = el('rect', { x: 0, y: T + i * row, width: W, height: row, fill: 'transparent' });
    hit.onpointermove = e => tell(e.clientX, e.clientY, `${signed(s.value, 3)} skill\n${s.name}`); hit.onpointerleave = hush; svg.append(hit);
  });
  svg.append(el('line', { x1: X(RULE), x2: X(RULE), y1: T - 8, y2: H - 24, stroke: 'var(--soft)', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }), el('text', { x: X(RULE) + (small ? 50 : 60), y: 16, 'text-anchor': 'end' }, `Best simple rule, no learning: +${RULE}`));
  $('skill').replaceChildren(svg);
}
table($('skillTable'), ['Version', 'Skill'], [...SKILL.map(s => [s.name, signed(s.value, 3)]), ['Best simple rule, no learning', '+' + RULE]]);

// ---- X5 error lines
const GROUPS = [['charger', 'Charger', 'var(--s1)'], ['mugs', 'Mugs', 'var(--s2)'], ['others', 'Other 33 tasks', 'var(--s3)']];
function x5() {
  const W = Math.max(300, $('x5').clientWidth), H = 300, L = 52, R = W < 560 ? 48 : 130, T = 14, B = 46, lo = -.55, hi = .15, max = CHECKS.at(-1).step;
  const X = s => L + s / max * (W - L - R), Y = v => T + (hi - v) / (hi - lo) * (H - T - B), svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Change in error by update. The values are in the table below.' });
  for (const v of [0, -.2, -.4]) svg.append(el('line', { x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: v ? 'var(--line)' : 'var(--soft)' }), el('text', { x: L - 8, y: Y(v) + 5, 'text-anchor': 'end' }, percent(v)));
  for (let s = 0; s <= max; s += W < 560 ? 2500 : 1000) svg.append(el('text', { x: X(s), y: H - 24, 'text-anchor': 'middle' }, s.toLocaleString('en-US')));
  svg.append(el('text', { x: (L + W - R) / 2, y: H - 4, 'text-anchor': 'middle' }, 'Training updates'));
  svg.append(el('line', { x1: X(KEPT), x2: X(KEPT), y1: T, y2: H - B, stroke: 'var(--soft)', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }), el('text', { x: X(KEPT) - 7, y: T + 10, 'text-anchor': 'end' }, 'Kept: update 3,500'));
  for (const [k, name, color] of GROUPS) {
    svg.append(el('polyline', { points: CHECKS.map(c => `${X(c.step).toFixed(1)},${Y(c[k]).toFixed(1)}`).join(' '), fill: 'none', stroke: color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
    const end = CHECKS.at(-1); svg.append(el('circle', { cx: X(max), cy: Y(end[k]), r: 4.5, fill: color, stroke: 'var(--page)', 'stroke-width': 2 }), el('text', { x: X(max) + 10, y: Y(end[k]) + 5, class: 'strong' }, W < 560 ? percent(end[k]) : `${percent(end[k])} ${name === 'Other 33 tasks' ? 'Other tasks' : name}`));
  }
  const hair = el('line', { y1: T, y2: H - B, stroke: 'var(--soft)', visibility: 'hidden' }); svg.append(hair);
  svg.onpointermove = e => {
    const b = svg.getBoundingClientRect(), s = ((e.clientX - b.left) / b.width * W - L) / (W - L - R) * max, c = CHECKS.reduce((p, q) => Math.abs(q.step - s) < Math.abs(p.step - s) ? q : p);
    hair.setAttribute('x1', X(c.step)); hair.setAttribute('x2', X(c.step)); hair.setAttribute('visibility', 'visible');
    tell(e.clientX, e.clientY, `Update ${c.step.toLocaleString('en-US')}\n` + GROUPS.map(([k, n]) => `${percent(c[k])}  ${n}`).join('\n'));
  };
  svg.onpointerleave = () => { hair.setAttribute('visibility', 'hidden'); hush(); };
  $('x5').replaceChildren(svg);
}
GROUPS.forEach(([, name, color]) => { const s = document.createElement('span'), i = document.createElement('i'); i.style.background = color; s.append(i, name); $('legend').append(s); });
table($('x5Table'), ['Update', ...GROUPS.map(g => g[1])], CHECKS.map(c => [c.step.toLocaleString('en-US') + (c.step === KEPT ? ' (kept)' : ''), ...GROUPS.map(g => percent(c[g[0]]))]));

const drawCharts = () => { skill(); x5(); };
drawCharts(); addEventListener('resize', drawCharts); addEventListener('scroll', hush, { passive: true });
