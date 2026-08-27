/* The review queue — the console's work surface.
   ===========================================================================
   An analyst opens here and, on a good day, never needs another screen: filter
   down to what matters, scan the signals, open the ones that need a human,
   decide, move on.

   The queue is deliberately ranked by *relative* risk — score divided by that
   detector's own threshold — rather than raw score. Thresholds across the five
   detectors span 0.72 to 0.98, so a raw-score ranking would let the loosest
   detector own the top of the queue regardless of whether its alerts mattered.
*/
'use strict';

const BANDS = [
  ['flagged', 'Flagged only'],
  ['elevated+', 'Flagged + elevated'],
  ['watch+', 'Everything worth a look'],
  ['all', 'All traffic'],
];

function queueFilters(onChange) {
  const q = APP.queue;
  const sel = (key, options) => h('select', {
    onchange: (e) => { q[key] = e.target.value; q.page = 1; onChange(); },
  }, options.map(([v, label]) =>
    h('option', { value: v, selected: String(q[key]) === String(v) }, label)));

  const probeOptions = [['any', 'Any detector']]
    .concat((APP.boot.probes || []).map((p) => [p.name, p.name]));

  const search = h('input', {
    type: 'search', id: 'q-search', placeholder: 'payment, order or identity id…',
    value: q.q,
    oninput: (e) => {
      q.q = e.target.value; q.page = 1;
      clearTimeout(search._t);
      search._t = setTimeout(onChange, 260);
    },
  });

  const amount = h('input', {
    type: 'number', min: '0', step: '100', value: q.min_amount,
    oninput: (e) => {
      q.min_amount = Number(e.target.value) || 0; q.page = 1;
      clearTimeout(amount._t);
      amount._t = setTimeout(onChange, 320);
    },
  });

  return h('div', { class: 'card' },
    h('div', { class: 'bd tight' },
      h('div', { class: 'filters' },
        h('div', { class: 'field wide' },
          h('label', {}, 'Search'),
          h('div', { class: 'searchbox', style: { maxWidth: 'none' } },
            h('span', { class: 'ico' }, '⌕'), search, h('kbd', {}, '/'))),
        h('div', { class: 'field' }, h('label', {}, 'Detector'),
          sel('probe', probeOptions)),
        h('div', { class: 'field' }, h('label', {}, 'Risk band'),
          sel('band', BANDS)),
        h('div', { class: 'field' }, h('label', {}, 'Case status'),
          sel('status', [['open', 'Open'], ['all', 'Any status'],
            ['blocked', 'Blocked'], ['allowed', 'Allowed'],
            ['escalated', 'Escalated']])),
        h('div', { class: 'field' }, h('label', {}, 'Method'),
          sel('method', [['all', 'Any method']]
            .concat((APP.methods || []).map((m) => [m, m])))),
        h('div', { class: 'field' }, h('label', {}, 'Window'),
          sel('scope', [['held-out', 'Held-out (test)'],
            ['validation', 'Validation'], ['all', 'All captured']])),
        h('div', { class: 'field' }, h('label', {}, 'Sort'),
          sel('sort', [['ratio', 'Risk (relative)'], ['score', 'Raw score'],
            ['amount', 'Amount'], ['recent', 'Most recent']])),
        h('div', { class: 'field', style: { width: '112px' } },
          h('label', {}, 'Min ₹'), amount),
        h('div', { class: 'field', style: { width: 'auto' } },
          h('label', {}, ' '),
          h('button', {
            class: 'btn ghost',
            onclick: () => {
              Object.assign(APP.queue, {
                probe: 'any', scope: 'held-out', band: 'flagged',
                status: 'open', method: 'all', truth: 'all', q: '',
                min_amount: 0, sort: 'ratio', page: 1,
              });
              onChange();
            },
          }, 'Reset')))));
}

function queueStats(s) {
  const hit = s.flagged_precision;
  return h('div', { class: 'grid k5' },
    statCard('Open alerts', int(s.open),
      int(s.flagged) + ' flagged of ' + int(s.in_scope) + ' in window', 'flag'),
    statCard('Exposure in queue', inr(s.exposure_paise, { compact: true }),
      'value sitting in undecided alerts'),
    statCard('Alert rate', pct(s.alert_rate),
      'share of traffic flagged here'),
    statCard('Hit rate in queue',
      (hit === null || hit === undefined) ? '—' : pct(hit, 1),
      int(s.flagged_true_positives) + ' are real, by ground truth'),
    statCard('Cases decided', int(s.decided_total),
      'all windows, all time', 'clear'));
}

/** Three signals at most, chosen for scannability rather than model weight. */
function signalPills(sig) {
  const out = [];
  if (sig.cust_distinct_cards_24h >= 4)
    out.push(['flagged', sig.cust_distinct_cards_24h + ' cards/24h']);
  if (sig.cust_txn_1h >= 6)
    out.push(['elevated', sig.cust_txn_1h + ' txn/1h']);
  if (sig.cust_secs_since_prev !== null && sig.cust_secs_since_prev < 60)
    out.push(['elevated', Math.round(sig.cust_secs_since_prev) + 's apart']);
  if (sig.cust_refund_ratio_30d >= 0.5)
    out.push(['watch', pct(sig.cust_refund_ratio_30d, 0) + ' refunded']);
  if (sig.cust_is_first_txn === 1) out.push(['watch', 'first txn']);
  if (sig.attempt_failed === 1) out.push(['neutral', 'declined']);
  if (!out.length) out.push(['neutral', 'no standout signal']);
  return h('div', { class: 'row tight' },
    out.slice(0, 3).map(([k, t]) => h('span', { class: 'chip ' + k }, t)));
}

async function viewQueue(mount) {
  const q = APP.queue;
  const selected = new Set();

  mount.append(h('div', { class: 'page-head' },
    h('div', { class: 'row' },
      h('h1', {}, 'Review queue'),
      h('span', { class: 'chip neutral' },
        q.scope === 'held-out' ? 'held-out window'
          : q.scope === 'validation' ? 'validation window'
            : 'all captured traffic')),
    h('div', { class: 'lede' },
      'Every payment the detectors scored, ranked by how far past its own '
      + 'operating threshold it got. Open a case to see why it was flagged, '
      + 'then block, allow or escalate — decisions are written to disk and '
      + 'survive a restart.')));

  const statsMount = h('div', {}, h('div', { class: 'grid k5' },
    Array.from({ length: 5 }, () => h('div', { class: 'card stat' },
      h('div', { class: 'skeleton', style: { width: '60%' } }),
      h('div', { class: 'skeleton', style: { height: '25px', marginTop: '8px' } })))));
  mount.append(statsMount, h('div', { style: { height: '14px' } }));

  const reload = () => { store.set('queue', APP.queue); render(); };
  mount.append(queueFilters(reload), h('div', { style: { height: '14px' } }));

  const tableMount = h('div', { class: 'card' }, skeletonRows(8, 6));
  mount.append(tableMount);

  async function render() {
    const params = new URLSearchParams({
      probe: q.probe, scope: q.scope, band: q.band, status: q.status,
      method: q.method, truth: q.truth, q: q.q, min_amount: q.min_amount,
      sort: q.sort, page: q.page, page_size: q.page_size,
    });
    let data, stats;
    try {
      [data, stats] = await Promise.all([
        api('/queue?' + params),
        api('/queue/stats?probe=' + encodeURIComponent(q.probe) + '&scope=' + q.scope),
      ]);
    } catch (err) {
      clear(tableMount).append(h('div', { class: 'bd' },
        h('div', { class: 'note bad' },
          h('span', { class: 't' }, 'Could not load the queue'), err.message)));
      return;
    }
    APP.methods = data.methods;
    APP.lastQueue = data.rows.map((r) => r.payment_id);
    APP.cursor = 0;
    selected.clear();
    clear(statsMount).append(queueStats(stats));
    clear(tableMount).append(renderTable(data));
  }

  function renderTable(data) {
    if (!data.rows.length) {
      return h('div', {},
        h('div', { class: 'hd' }, h('h2', {}, 'No matching cases')),
        emptyState('Nothing in this filter',
          q.status === 'open'
            ? 'Every alert here has already been decided. Switch case status '
              + 'to "Any status" to see the ones you have worked.'
            : 'Loosen the risk band or widen the window.',
          h('button', {
            class: 'btn',
            onclick: () => { q.band = 'watch+'; q.status = 'all'; reload(); },
          }, 'Widen the filter')));
    }

    const bulkMount = h('div', { class: 'row tight' });

    function syncBulk() {
      clear(bulkMount);
      if (!selected.size) return;
      bulkMount.append(
        h('span', { class: 'chip accent' }, selected.size + ' selected'),
        h('button', { class: 'btn sm danger', onclick: () => bulkDecide('block') }, 'Block'),
        h('button', { class: 'btn sm good', onclick: () => bulkDecide('allow') }, 'Allow'),
        h('button', { class: 'btn sm', onclick: () => bulkDecide('escalate') }, 'Escalate'));
    }

    async function bulkDecide(action) {
      const ids = [...selected];
      try {
        await api('/decisions/bulk', {
          method: 'POST',
          body: {
            payment_ids: ids, action, analyst: APP.analyst,
            note: 'bulk action from the queue',
            probe: q.probe === 'any' ? null : q.probe,
          },
        });
        toast(ids.length + ' case' + (ids.length === 1 ? '' : 's') + ' ' + action + 'ed',
          'Written to the case log', 'good');
        reload();
      } catch (err) { toast('Could not apply', err.message, 'bad'); }
    }

    const allBox = h('input', {
      type: 'checkbox', style: { width: 'auto' },
      onchange: (e) => {
        selected.clear();
        for (const cb of body.querySelectorAll('input[data-pid]')) {
          cb.checked = e.target.checked;
          if (e.target.checked) selected.add(cb.dataset.pid);
        }
        syncBulk();
      },
    });

    const rowFor = (r, i) => {
      const cb = h('input', {
        type: 'checkbox', style: { width: 'auto' },
        dataset: { pid: r.payment_id },
        onclick: (e) => e.stopPropagation(),
        onchange: (e) => {
          if (e.target.checked) selected.add(r.payment_id);
          else selected.delete(r.payment_id);
          syncBulk();
        },
      });
      return h('tr', {
        class: 'rowlink', dataset: { idx: i },
        onclick: () => { location.hash = '#/case/' + r.payment_id; },
      },
        h('td', {}, cb),
        h('td', {},
          h('div', { class: 'mono' }, r.payment_id),
          h('div', { class: 'sub' }, when(r.ts) + ' · ' + r.method + ' · ' + r.city)),
        h('td', {},
          h('div', {}, r.detector),
          h('div', { class: 'sub' }, r.window)),
        h('td', {}, scoreBar(r.score, r.threshold, r.band)),
        h('td', { class: 'num nums' }, inr(r.amount_paise)),
        h('td', {}, signalPills(r.signals)),
        h('td', {}, truthChip(r.truth)),
        h('td', {}, statusChip(r.status)));
    };

    const body = h('tbody', {}, data.rows.map(rowFor));
    const table = h('table', { class: 'data' },
      h('thead', {}, h('tr', {},
        h('th', { style: { width: '30px' } }, allBox),
        h('th', {}, 'Payment'),
        h('th', {}, 'Detector'),
        h('th', { style: { width: '176px' } }, 'Score vs threshold'),
        h('th', { class: 'num' }, 'Amount'),
        h('th', {}, 'Signals'),
        h('th', {}, 'Ground truth'),
        h('th', {}, 'Status'))),
      body);

    const head = h('div', { class: 'hd' },
      h('h2', {}, int(data.total) + ' case' + (data.total === 1 ? '' : 's')),
      h('span', { class: 'muted small' },
        q.probe === 'any' ? 'best detector per payment' : 'detector: ' + q.probe),
      h('div', { class: 'spacer' }),
      bulkMount,
      h('div', { class: 'pager' },
        h('span', { class: 'n' }, 'page ' + data.page + ' / ' + data.pages),
        h('button', {
          class: 'btn sm', disabled: data.page <= 1,
          onclick: () => { q.page--; reload(); },
        }, '‹ Prev'),
        h('button', {
          class: 'btn sm', disabled: data.page >= data.pages,
          onclick: () => { q.page++; reload(); },
        }, 'Next ›')));

    return h('div', {}, head, h('div', { class: 'tw' }, table),
      h('div', { class: 'ft' },
        'Ground truth is shown because this runs on a labelled capture. A live '
        + 'deployment would not have that column — which is exactly why the '
        + 'audit trail on each case has to stand on its own.'));
  }

  await render();
}
