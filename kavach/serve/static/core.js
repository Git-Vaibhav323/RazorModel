/* Kavach risk console — the single-page app.
   ===========================================================================
   No framework, no bundler, no CDN. The console has to open on a laptop with
   no network, and a build step is one more thing that can be broken at the
   moment you need it working. Roughly: a hash router, a fetch wrapper, a small
   set of SVG chart primitives, and one render function per view.

   Conventions
   -----------
   * `h(tag, attrs, ...children)` builds DOM. Strings are text, never HTML, so
     a payment id or an analyst's note can never become markup.
   * Views are `async function(mount, params)` and own their subtree.
   * Server data is authoritative; nothing is derived twice. Where the UI shows
     a number that was recomputed rather than read from the committed report,
     it says so on screen — that rule is enforced in the markup, not in a
     comment.
*/
'use strict';

/* ======================================================== tiny DOM helpers */
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'html') el.innerHTML = v;              // only for trusted SVG
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat(4)) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}
const $ = (sel, root = document) => root.querySelector(sel);
const clear = (el) => { while (el.firstChild) el.removeChild(el.firstChild); return el; };

/** Append children to an existing node, skipping conditionals that came out
 *  null. `Element.append` stringifies null into the literal text "null", which
 *  is a silent way to print debris on a page; h() already filters, so this is
 *  the same guard for the cases where we are appending to a node h() did not
 *  build. */
function add(el, ...kids) {
  for (const kid of kids.flat(4)) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}
const svgEl = (tag, attrs) => {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined) continue;
    el.setAttribute(k, v);
  }
  return el;
};

/* ============================================================== formatting */
const INR = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 0 });
const INR2 = new Intl.NumberFormat('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 });

/** Paise -> rupees, Indian digit grouping. Amounts are paise everywhere in
 *  this system because that is how Razorpay's API carries them; converting at
 *  the edge keeps every internal number an integer. */
function inr(paise, opts = {}) {
  if (paise === null || paise === undefined) return '—';
  const r = paise / 100;
  if (opts.compact && Math.abs(r) >= 1e7) return '₹' + (r / 1e7).toFixed(2) + ' Cr';
  if (opts.compact && Math.abs(r) >= 1e5) return '₹' + (r / 1e5).toFixed(2) + ' L';
  if (opts.paisa && Math.abs(r) < 100) return '₹' + INR2.format(r);
  return '₹' + INR.format(r);
}
const num = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : Number(v).toFixed(d);
const pct = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : (v * 100).toFixed(d) + '%';
const int = (v) => (v === null || v === undefined) ? '—' : INR.format(v);

function when(ts) {
  const d = new Date(ts * 1000);
  return d.toLocaleString('en-IN', {
    day: '2-digit', month: 'short', year: 'numeric',
    hour: '2-digit', minute: '2-digit', hour12: false,
  });
}
function ago(ts) {
  const s = Date.now() / 1000 - ts;
  if (s < 90) return 'just now';
  const mins = s / 60, hrs = mins / 60, days = hrs / 24;
  if (mins < 60) return Math.round(mins) + 'm ago';
  if (hrs < 24) return Math.round(hrs) + 'h ago';
  if (days < 45) return Math.round(days) + 'd ago';
  return Math.round(days / 30) + 'mo ago';
}
const titleCase = (s) => String(s || '').replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase());

/* ==================================================================== HTTP */
async function api(path, opts = {}) {
  const res = await fetch('/api' + path, {
    headers: { 'content-type': 'application/json' },
    ...opts,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  let payload = null;
  try { payload = await res.json(); } catch (e) { /* non-JSON error page */ }
  if (!res.ok) {
    const err = new Error((payload && (payload.detail || payload.error)) || `HTTP ${res.status}`);
    err.status = res.status;
    err.warming = payload && payload.warming;
    throw err;
  }
  return payload;
}

/* ================================================================== toasts */
function toast(title, detail, kind = '') {
  const el = h('div', { class: 'toast ' + kind },
    h('div', { class: 't' }, title),
    detail ? h('div', { class: 'd' }, detail) : null);
  $('#toasts').append(el);
  setTimeout(() => { el.style.opacity = '0'; setTimeout(() => el.remove(), 250); }, 3600);
}

/* ================================================================ tooltips */
const TIP = () => $('#tip');
function showTip(evt, text) {
  const t = TIP();
  t.textContent = text;
  t.classList.add('on');
  const pad = 12;
  const x = Math.min(evt.clientX + pad, window.innerWidth - t.offsetWidth - 8);
  const y = Math.max(8, evt.clientY - t.offsetHeight - pad);
  t.style.left = x + 'px';
  t.style.top = y + 'px';
}
const hideTip = () => TIP().classList.remove('on');

/* ============================================================= app storage */
const store = {
  get(k, fallback) {
    try { const v = localStorage.getItem('kavach.' + k); return v === null ? fallback : JSON.parse(v); }
    catch (e) { return fallback; }
  },
  set(k, v) { try { localStorage.setItem('kavach.' + k, JSON.stringify(v)); } catch (e) { /* private mode */ } },
};

/* ============================================================ global state */
const APP = {
  boot: null,          // /api/bootstrap
  analyst: store.get('analyst', 'analyst'),
  queue: store.get('queue', {
    probe: 'any', scope: 'held-out', band: 'flagged', status: 'open',
    method: 'all', truth: 'all', q: '', min_amount: 0, sort: 'ratio',
    page: 1, page_size: 40,
  }),
  lastQueue: null,     // rows of the last queue render, for prev/next in a case
  cursor: 0,           // keyboard cursor into the queue
};

/* ======================================================================
   CHART PRIMITIVES
   Hand-rolled SVG. Three reasons over a charting library: no CDN, no build,
   and full control of the one thing that actually matters here — the cost
   curve is drawn against alert rate rather than threshold, because probe
   scores are bimodal and a threshold axis crushes the interesting region
   into a single pixel.
   ====================================================================== */
const CHART_COLORS = {
  total: 'var(--accent)', fp: 'var(--elevated)', fn: 'var(--flag)',
  precision: 'var(--accent)', recall: 'var(--clear)',
  train: 'var(--accent)', val: 'var(--flag)',
};

function lineChart(series, opts = {}) {
  const W = opts.width || 620, H = opts.height || 260;
  const m = Object.assign({ t: 14, r: 14, b: 34, l: 56 }, opts.margin);
  const iw = W - m.l - m.r, ih = H - m.t - m.b;

  const pts = series.flatMap((s) => s.points);
  if (!pts.length) return h('div', { class: 'empty small' }, 'No data to plot.');

  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = opts.xMin ?? Math.min(...xs), x1 = opts.xMax ?? Math.max(...xs);
  const y0 = opts.yMin ?? Math.min(0, Math.min(...ys));
  const y1 = opts.yMax ?? ((Math.max(...ys) * 1.06) || 1);
  const sx = (v) => m.l + (x1 === x0 ? 0 : (v - x0) / (x1 - x0)) * iw;
  const sy = (v) => m.t + ih - (y1 === y0 ? 0 : (v - y0) / (y1 - y0)) * ih;

  const svg = svgEl('svg', {
    class: 'chart', viewBox: `0 0 ${W} ${H}`,
    preserveAspectRatio: 'xMidYMid meet', role: 'img',
    'aria-label': opts.label || 'chart',
  });

  // horizontal gridlines + y axis
  const gy = svgEl('g', { class: 'grid' });
  const ticks = opts.yTicks || 5;
  for (let i = 0; i <= ticks; i++) {
    const v = y0 + (y1 - y0) * (i / ticks), y = sy(v);
    gy.append(svgEl('line', { x1: m.l, x2: m.l + iw, y1: y, y2: y }));
    const label = svgEl('text', { x: m.l - 7, y: y + 3.5, 'text-anchor': 'end' });
    label.textContent = (opts.yFormat || ((n) => n.toFixed(1)))(v);
    gy.append(label);
  }
  svg.append(gy);

  // x axis
  const gx = svgEl('g', { class: 'axis' });
  gx.append(svgEl('line', { x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih }));
  const xt = opts.xTicks || 5;
  for (let i = 0; i <= xt; i++) {
    const v = x0 + (x1 - x0) * (i / xt), x = sx(v);
    gx.append(svgEl('line', { x1: x, x2: x, y1: m.t + ih, y2: m.t + ih + 4 }));
    const label = svgEl('text', { x, y: m.t + ih + 16, 'text-anchor': 'middle' });
    label.textContent = (opts.xFormat || ((n) => n.toFixed(2)))(v);
    gx.append(label);
  }
  if (opts.xLabel) {
    const l = svgEl('text', { x: m.l + iw / 2, y: H - 2, 'text-anchor': 'middle' });
    l.textContent = opts.xLabel;
    gx.append(l);
  }
  svg.append(gx);

  for (const s of series) {
    if (!s.points.length) continue;
    const d = s.points.map((p, i) => `${i ? 'L' : 'M'}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(' ');
    if (s.area) {
      svg.append(svgEl('path', {
        d: `${d} L${sx(s.points.at(-1)[0]).toFixed(1)},${sy(y0)} L${sx(s.points[0][0]).toFixed(1)},${sy(y0)} Z`,
        fill: s.color, opacity: 0.10, stroke: 'none',
      }));
    }
    svg.append(svgEl('path', {
      d, fill: 'none', stroke: s.color, 'stroke-width': s.width || 2,
      'stroke-linejoin': 'round', 'stroke-dasharray': s.dash || null,
    }));
  }

  // vertical markers — where the detector actually operates
  for (const mk of opts.markers || []) {
    svg.append(svgEl('line', {
      class: 'marker', x1: sx(mk.x), x2: sx(mk.x), y1: m.t, y2: m.t + ih,
      stroke: mk.color || 'var(--flag)',
    }));
    if (mk.label) {
      const t = svgEl('text', {
        x: sx(mk.x) + 4, y: m.t + 10, fill: mk.color || 'var(--flag)',
        'font-size': 10, 'font-weight': 600,
      });
      t.textContent = mk.label;
      svg.append(t);
    }
  }

  // crosshair readout
  const cross = svgEl('line', {
    x1: 0, x2: 0, y1: m.t, y2: m.t + ih, stroke: 'var(--faint)',
    'stroke-width': 1, opacity: 0,
  });
  svg.append(cross);
  const hit = svgEl('rect', { class: 'hit', x: m.l, y: m.t, width: iw, height: ih });
  hit.addEventListener('mousemove', (ev) => {
    const box = svg.getBoundingClientRect();
    const px = (ev.clientX - box.left) / box.width * W;
    const xv = x0 + (px - m.l) / iw * (x1 - x0);
    cross.setAttribute('x1', px); cross.setAttribute('x2', px); cross.setAttribute('opacity', 0.6);
    const lines = [(opts.xLabel || 'x') + ': ' + (opts.xFormat || ((n) => n.toFixed(3)))(xv)];
    for (const s of series) {
      if (!s.points.length) continue;
      let best = s.points[0];
      for (const p of s.points) if (Math.abs(p[0] - xv) < Math.abs(best[0] - xv)) best = p;
      lines.push(s.name + ': ' + (opts.tipFormat || opts.yFormat || ((n) => n.toFixed(2)))(best[1]));
    }
    showTip(ev, lines.join('\n'));
  });
  hit.addEventListener('mouseleave', () => { cross.setAttribute('opacity', 0); hideTip(); });
  svg.append(hit);

  const wrap = h('div', {}, svg);
  if (opts.legend !== false && series.length > 1) {
    wrap.append(h('div', { class: 'legend' }, series.map((s) =>
      h('span', { class: 'item' },
        h('span', { class: 'swatch', style: { background: s.color, height: s.dash ? '2px' : '3px' } }),
        s.name))));
  }
  return wrap;
}

function histogramChart(bins, opts = {}) {
  const W = opts.width || 620, H = opts.height || 170;
  const m = { t: 10, r: 12, b: 30, l: 48 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const maxN = Math.max(1, ...bins.map((b) => b.n));
  // symlog: rare-class score distributions are extremely bimodal, and a linear
  // count axis renders the entire flagged tail as nothing at all.
  const scale = (n) => Math.log10(1 + n) / Math.log10(1 + maxN);

  const svg = svgEl('svg', {
    class: 'chart', viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: 'xMidYMid meet',
    role: 'img', 'aria-label': opts.label || 'score distribution',
  });
  svg.append(svgEl('line', {
    x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih, stroke: 'var(--line)',
  }));
  for (let i = 0; i <= 4; i++) {
    const x = m.l + iw * (i / 4);
    const t = svgEl('text', { x, y: m.t + ih + 15, 'text-anchor': 'middle' });
    t.textContent = (i / 4).toFixed(2);
    svg.append(t);
  }
  const yl = svgEl('text', { x: m.l - 7, y: m.t + 8, 'text-anchor': 'end' });
  yl.textContent = int(maxN);
  svg.append(yl);

  const bw = iw / bins.length;
  bins.forEach((b, i) => {
    const hgt = Math.max(b.n > 0 ? 1.5 : 0, scale(b.n) * ih);
    const flagged = opts.threshold !== undefined && b.x0 >= opts.threshold;
    const rect = svgEl('rect', {
      x: m.l + i * bw + 0.5, y: m.t + ih - hgt,
      width: Math.max(1, bw - 1), height: hgt,
      fill: flagged ? 'var(--flag)' : 'var(--accent)', opacity: flagged ? 0.85 : 0.55,
      rx: 1,
    });
    rect.addEventListener('mousemove', (ev) => showTip(ev,
      `score ${b.x0.toFixed(3)}–${b.x1.toFixed(3)}\n${int(b.n)} payments`));
    rect.addEventListener('mouseleave', hideTip);
    svg.append(rect);
  });

  if (opts.threshold !== undefined) {
    const x = m.l + (opts.threshold) * iw;
    svg.append(svgEl('line', {
      class: 'marker', x1: x, x2: x, y1: m.t, y2: m.t + ih, stroke: 'var(--ink-2)',
    }));
  }
  return svg;
}

/** Horizontal bars — attributions, per-field losses, arm comparisons.
 *
 *  `signed: false` (the default is true) draws left-aligned bars across the
 *  full track instead of diverging from a midline. Attribution values are
 *  genuinely signed and the midline carries meaning; reconstruction losses and
 *  PR-AUCs are not, and a midline there would throw away half the width and
 *  imply a zero point that does not exist. */
function attrBars(items, opts = {}) {
  const signed = opts.signed !== false;
  const max = Math.max(...items.map((i) => Math.abs(i.value)), 1e-9);
  return h('div', {},
    items.map((it) => {
      const pos = it.value >= 0;
      const frac = Math.abs(it.value) / max * (signed ? 50 : 100);
      const row = h('div', { class: 'attr' },
        h('div', { class: 'f trunc', title: it.label }, it.label),
        h('div', { class: 'track' },
          signed ? h('div', { class: 'mid' }) : null,
          h('div', {
            class: 'bar2 ' + (pos ? 'pos' : 'neg'),
            style: !signed ? { left: '0', width: frac + '%' }
              : pos ? { left: '50%', width: frac + '%' }
                : { right: '50%', width: frac + '%' },
          })),
        h('div', { class: 'v' },
          (signed && pos ? '+' : '') + it.value.toFixed(opts.digits ?? 3)));
      if (it.tip) {
        row.addEventListener('mousemove', (ev) => showTip(ev, it.tip));
        row.addEventListener('mouseleave', hideTip);
      }
      return row;
    }));
}

/** A tiny 128-bar strip: what one payment looks like to the frozen encoder. */
function embeddingStrip(values) {
  const W = 620, H = 74, mid = H / 2;
  const max = Math.max(...values.map(Math.abs), 1e-6);
  const bw = W / values.length;
  const svg = svgEl('svg', {
    class: 'chart', viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: 'none',
    role: 'img', 'aria-label': 'embedding',
  });
  svg.append(svgEl('line', { x1: 0, x2: W, y1: mid, y2: mid, stroke: 'var(--line)' }));
  values.forEach((v, i) => {
    const hgt = Math.abs(v) / max * (mid - 3);
    svg.append(svgEl('rect', {
      x: i * bw, y: v >= 0 ? mid - hgt : mid, width: Math.max(0.8, bw - 0.6),
      height: Math.max(0.6, hgt), rx: 0.5,
      fill: v >= 0 ? 'var(--accent)' : 'var(--elevated)', opacity: 0.8,
    }));
  });
  return svg;
}

/* ================================================================ widgets */
function statCard(label, value, detail, kind = '') {
  return h('div', { class: 'card stat ' + kind },
    h('div', { class: 'k' }, label),
    h('div', { class: 'v' + (String(value).length > 9 ? ' sm' : '') }, value),
    detail ? h('div', { class: 'd' }, detail) : null);
}

function bandChip(band) {
  return h('span', { class: 'chip ' + band }, h('span', { class: 'dot' }), titleCase(band));
}
function statusChip(status) {
  return h('span', { class: 'chip ' + status }, titleCase(status));
}

function scoreBar(score, threshold, band) {
  // The bar is scaled so the threshold always sits at 70% of the track. Scores
  // are bimodal and thresholds sit near 0.9+, so a raw 0..1 axis would put
  // every flagged row in the same two pixels and show nothing.
  const t = Math.max(threshold, 1e-9);
  const frac = score >= t
    ? 0.70 + Math.min(0.30, (score - t) / Math.max(1 - t, 1e-9) * 0.30)
    : (score / t) * 0.70;
  return h('div', { class: 'scorebar ' + band },
    h('div', { class: 'track' },
      h('div', { class: 'fill', style: { width: (frac * 100).toFixed(1) + '%' } }),
      h('div', { class: 'tick', style: { left: '70%' } })),
    h('div', { class: 'val' }, score.toFixed(4)));
}

function truthChip(label) {
  if (!label || label === 'benign') return h('span', { class: 'chip cleared' }, 'benign');
  if (label === 'unlabelled') return h('span', { class: 'chip neutral' }, 'unlabelled');
  return h('span', { class: 'chip flagged' }, label);
}

function skeletonRows(n = 6, cols = 5) {
  return h('div', { class: 'pad col' },
    Array.from({ length: n }, () => h('div', { class: 'row' },
      Array.from({ length: cols }, (_, i) =>
        h('div', { class: 'skeleton', style: { flex: i === 0 ? '2' : '1' } })))));
}

function emptyState(title, detail, action) {
  return h('div', { class: 'empty' },
    h('div', { class: 'ico' }, '◎'),
    h('div', { class: 't' }, title),
    detail ? h('div', { class: 'small' }, detail) : null,
    action ? h('div', { style: { marginTop: '12px' } }, action) : null);
}

/** Pretty-print JSON with light syntax colour. Escaped first — the payloads
 *  come from a captured stream and are not trusted as markup. */
function jsonBlock(obj, maxHeight) {
  const text = JSON.stringify(obj, null, 2);
  const escaped = text
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const coloured = escaped
    .replace(/"([^"\\]*(\\.[^"\\]*)*)"(\s*:)/g, '<span class="k">"$1"</span>$3')
    .replace(/:\s*"([^"\\]*(\\.[^"\\]*)*)"/g, ': <span class="s">"$1"</span>')
    .replace(/:\s*(-?\d+\.?\d*([eE][+-]?\d+)?)/g, ': <span class="n">$1</span>');
  const pre = h('pre', { class: 'code', html: coloured });
  if (maxHeight) pre.style.maxHeight = maxHeight;
  return pre;
}
