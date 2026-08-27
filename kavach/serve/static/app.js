/* Shell, router, and boot.
   ===========================================================================
   Loaded last. Owns the chrome (header, sidebar, keyboard shortcuts), the hash
   router, and the warm-up screen that stands between a cold process and the
   first usable click.

   The warm-up screen matters more than it looks: the encoder, the embedding
   cache and every probe load at process start, and a fresh clone with no
   embedding cache spends ~12 seconds rebuilding it. That has to be a visible,
   explained progress bar rather than a blank page — the failure mode this
   guards against is someone concluding the app is broken nine seconds in.
*/
'use strict';

/* ================================================================= routes */
const ROUTES = [
  { path: /^\/?$/,                     view: () => viewQueue,  nav: 'queue' },
  { path: /^\/queue$/,                 view: () => viewQueue,  nav: 'queue' },
  { path: /^\/case\/([^/?]+)$/,        view: () => viewCase,   nav: 'queue',
    params: (m) => ({ id: decodeURIComponent(m[1]) }) },
  { path: /^\/detectors$/,             view: () => viewDetectors, nav: 'detectors' },
  { path: /^\/detectors\/([^/?]+)$/,   view: () => viewDetectors, nav: 'detectors',
    params: (m) => ({ name: decodeURIComponent(m[1]) }) },
  { path: /^\/train$/,                 view: () => viewTrain,  nav: 'train' },
  { path: /^\/model$/,                 view: () => viewModel,  nav: 'model' },
  { path: /^\/log$/,                   view: () => viewLog,    nav: 'log' },
];

const NAV = [
  { key: 'queue', href: '#/queue', icon: '▤', label: 'Review queue',
    group: 'Operate' },
  { key: 'log', href: '#/log', icon: '⏱', label: 'Case log', group: 'Operate' },
  { key: 'detectors', href: '#/detectors', icon: '◎', label: 'Detectors',
    group: 'Model' },
  { key: 'train', href: '#/train', icon: '⚡', label: 'Train a detector',
    group: 'Model' },
  { key: 'model', href: '#/model', icon: '❄', label: 'Model & data',
    group: 'Model' },
];

/* ================================================================== shell */
function buildShell() {
  const app = clear($('#app'));

  const themeBtn = h('button', {
    class: 'btn sm ghost', title: 'Toggle light and dark',
    onclick: () => {
      const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      document.documentElement.dataset.theme = next;
      store.set('theme', next);
      themeBtn.textContent = next === 'dark' ? '☾' : '☀';
      route();   // charts read CSS variables at build time
    },
  }, document.documentElement.dataset.theme === 'dark' ? '☾' : '☀');

  const analystInput = h('input', {
    type: 'text', value: APP.analyst, title: 'Recorded against every decision',
    style: { width: '128px' },
    onchange: (e) => {
      APP.analyst = (e.target.value || 'analyst').trim() || 'analyst';
      store.set('analyst', APP.analyst);
      toast('Signed in as ' + APP.analyst, 'Recorded on every decision');
    },
  });

  const jump = h('input', {
    type: 'search', id: 'global-search',
    placeholder: 'Jump to a payment id…',
    onkeydown: (e) => {
      if (e.key !== 'Enter') return;
      const v = e.target.value.trim();
      if (v) { location.hash = '#/case/' + encodeURIComponent(v); e.target.value = ''; }
    },
  });

  const header = h('header', { class: 'top' },
    h('a', { class: 'brand', href: '#/queue' },
      h('span', { class: 'mark' }, '🛡'),
      h('span', {},
        h('span', { class: 'name' }, 'Kavach'),
        h('span', { class: 'sub' }, 'risk console'))),
    h('div', { class: 'searchbox' },
      h('span', { class: 'ico' }, '⌕'), jump),
    h('div', { class: 'spacer' }),
    h('span', { class: 'env ' + (APP.boot.live_mode ? '' : 'ok'), id: 'env-badge' },
      APP.boot.live_mode ? 'live test mode' : 'offline capture'),
    h('span', { class: 'muted tiny nowrap' }, 'analyst'),
    analystInput,
    themeBtn);

  const groups = [...new Set(NAV.map((n) => n.group))];
  const side = h('nav', { class: 'side' },
    groups.map((g) => h('div', { class: 'group' },
      h('div', { class: 'label' }, g),
      NAV.filter((n) => n.group === g).map((n) =>
        h('a', { href: n.href, dataset: { nav: n.key } },
          h('span', { class: 'ico' }, n.icon), n.label,
          n.key === 'queue' ? h('span', { class: 'count', id: 'nav-open' }, '·') : null,
          n.key === 'detectors'
            ? h('span', { class: 'count' }, String((APP.boot.probes || []).length))
            : null)))),
    h('div', { class: 'group desktop-only' },
      h('div', { class: 'label' }, 'Shortcuts'),
      h('div', { class: 'tiny faint', style: { padding: '0 9px', lineHeight: '1.9' } },
        h('div', {}, h('kbd', {}, '/'), ' search'),
        h('div', {}, h('kbd', {}, 'g'), ' ', h('kbd', {}, 'q'), ' queue'),
        h('div', {}, h('kbd', {}, 'g'), ' ', h('kbd', {}, 't'), ' train'),
        h('div', {}, h('kbd', {}, 'Esc'), ' back'))),
    APP.boot.consistency && APP.boot.consistency.length
      ? h('div', { class: 'note bad desktop-only',
                   style: { margin: '0 4px', fontSize: '11.5px' } },
        h('span', { class: 't' }, 'Numbers disagree'),
        APP.boot.consistency.join('; '))
      : h('div', { class: 'tiny faint desktop-only',
                   style: { padding: '10px 9px' } },
        '✓ every number on screen matches probe_report.json'));

  const main = h('main', { class: 'content', id: 'main' });
  app.append(h('div', { class: 'shell' }, header, side, main));
  return main;
}

function setNav(key) {
  for (const a of document.querySelectorAll('nav.side a[data-nav]')) {
    a.classList.toggle('active', a.dataset.nav === key);
  }
}

/** Keep the sidebar's open-alert count honest without a full page render. */
async function refreshOpenCount() {
  const badge = $('#nav-open');
  if (!badge) return;
  try {
    const s = await api('/queue/stats?probe='
      + encodeURIComponent(APP.queue.probe) + '&scope=' + APP.queue.scope);
    badge.textContent = int(s.open);
  } catch (e) { badge.textContent = '·'; }
}

async function refreshBoot() {
  APP.boot = await api('/bootstrap');
}

/* ================================================================= router */
let routeToken = 0;

async function route() {
  const hash = location.hash.replace(/^#/, '') || '/queue';
  const [path, qs] = hash.split('?');
  const query = Object.fromEntries(new URLSearchParams(qs || ''));

  const match = ROUTES.map((r) => ({ r, m: r.path.exec(path) })).find((x) => x.m);
  const main = $('#main');
  if (!main) return;

  const token = ++routeToken;
  clear(main);
  window.scrollTo(0, 0);

  if (!match) {
    main.append(emptyState('Page not found', path,
      h('a', { class: 'btn primary', href: '#/queue' }, 'Back to the queue')));
    return;
  }

  setNav(match.r.nav);
  const params = Object.assign(
    match.r.params ? match.r.params(match.m) : {}, query);

  try {
    await match.r.view()(main, params);
  } catch (err) {
    if (token !== routeToken) return;      // navigated away mid-render
    console.error(err);
    clear(main).append(h('div', { class: 'card' }, h('div', { class: 'bd' },
      h('div', { class: 'note bad' },
        h('span', { class: 't' }, 'Something went wrong rendering this page'),
        err.message),
      h('pre', { class: 'code' }, String(err.stack || err)))));
  }
  refreshOpenCount();
}

/* ============================================================== shortcuts */
function bindShortcuts() {
  let pending = null;
  document.addEventListener('keydown', (e) => {
    const tag = (e.target.tagName || '').toLowerCase();
    const typing = tag === 'input' || tag === 'textarea' || tag === 'select';

    if (e.key === 'Escape') {
      if (typing) { e.target.blur(); return; }
      if (location.hash.startsWith('#/case/')) location.hash = '#/queue';
      return;
    }
    if (typing || e.metaKey || e.ctrlKey || e.altKey) return;

    if (e.key === '/') {
      e.preventDefault();
      ($('#q-search') || $('#global-search')).focus();
      return;
    }
    if (pending === 'g') {
      pending = null;
      const to = { q: '#/queue', d: '#/detectors', t: '#/train', m: '#/model', l: '#/log' }[e.key];
      if (to) { e.preventDefault(); location.hash = to; }
      return;
    }
    if (e.key === 'g') { pending = 'g'; setTimeout(() => { pending = null; }, 900); }
  });
}

/* =================================================================== boot */
function warmScreen(stage, frac) {
  const app = clear($('#app'));
  app.append(h('div', { class: 'warming' },
    h('div', { class: 'box' },
      h('div', { class: 'mark' }, '🛡'),
      h('h1', {}, 'Kavach'),
      h('p', { class: 'muted' }, 'One frozen transaction encoder. Many risk probes.'),
      h('div', { class: 'bar', style: { margin: '18px 0 10px' } },
        h('i', { style: { width: Math.round((frac || 0) * 100) + '%' } })),
      h('p', { class: 'small muted' }, stage),
      h('p', { class: 'tiny faint', style: { marginTop: '14px' } },
        'The encoder, the embedding cache and every probe load once, now, so '
        + 'that no click after this is ever slow. A fresh clone with no cached '
        + 'embeddings rebuilds them from the committed encoder in about 12 '
        + 'seconds.'))));
}

function failScreen(message) {
  const app = clear($('#app'));
  app.append(h('div', { class: 'warming' },
    h('div', { class: 'box', style: { maxWidth: '620px', textAlign: 'left' } },
      h('div', { class: 'note bad' },
        h('span', { class: 't' }, 'The console could not start'), message),
      h('p', { class: 'small muted', style: { marginTop: '14px' } },
        'The console reads artifacts the pipeline produces. Build them with:'),
      h('pre', { class: 'code' },
        'python -m kavach.ingest.capture --fresh    # capture the webhook stream\n'
        + 'python -m kavach.data.featurize           # point-in-time features\n'
        + 'python -m kavach.model.pretrain           # the frozen encoder\n'
        + 'python -m kavach.probes.train_all         # the detectors\n'
        + 'python -m kavach.eval.ablation            # the encoder-vs-raw check'),
      h('button', {
        class: 'btn primary', style: { marginTop: '14px' },
        onclick: () => location.reload(),
      }, 'Retry'))));
}

async function boot() {
  warmScreen('starting…', 0.05);

  for (let attempt = 0; attempt < 600; attempt++) {
    let health;
    try {
      health = await api('/health');
    } catch (err) {
      warmScreen('waiting for the server…', 0.05);
      await new Promise((r) => setTimeout(r, 500));
      continue;
    }
    if (health.error) { failScreen(health.error); return; }
    if (health.ready) break;
    warmScreen(health.stage + '…', health.progress);
    await new Promise((r) => setTimeout(r, 400));
  }

  try {
    await refreshBoot();
  } catch (err) { failScreen(err.message); return; }

  buildShell();
  bindShortcuts();
  window.addEventListener('hashchange', route);
  await route();
}

boot();
