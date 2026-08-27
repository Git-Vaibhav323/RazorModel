/* One case, end to end.
   ===========================================================================
   This is the screen the track's "traceable reason for every flagged decision"
   requirement actually lands on. It has to answer four questions, in the order
   an analyst asks them:

     1. What is this payment?          header + facts
     2. Why did it fire?               the masked-field audit trail
     3. What else has this identity done?   the history strip
     4. What do I do about it?         the decision panel

   The pipeline walkthrough sits behind a tab rather than in front, because the
   architecture is only interesting the first time and the audit trail is
   interesting every time.
*/
'use strict';

const PIPELINE_STEPS = [
  ['Gateway', 'The attempt resolves and a signed webhook fires.'],
  ['Receiver', 'HMAC-SHA256 verified over the raw bytes, deduped, appended.'],
  ['Featuriser', 'Point-in-time features, read from state before it updates.'],
  ['Encoder', 'Field tokens → 4 transformer layers → a 128-dim embedding.'],
  ['Probe', 'One dot product against the frozen embedding.'],
  ['Audit trail', 'Mask each field, re-score, rank the differences.'],
];

async function viewCase(mount, params) {
  const pid = params.id;
  mount.append(h('div', { class: 'card' }, skeletonRows(6, 4)));

  let c;
  try {
    c = await api('/payments/' + encodeURIComponent(pid));
  } catch (err) {
    clear(mount).append(h('div', { class: 'card' }, h('div', { class: 'bd' },
      h('div', { class: 'note bad' },
        h('span', { class: 't' }, 'Case not found'), err.message),
      h('div', { style: { marginTop: '12px' } },
        h('a', { class: 'btn', href: '#/queue' }, '← Back to the queue')))));
    return;
  }
  clear(mount);

  const top = c.detectors[0];
  const status = c.decisions.length ? c.decisions[0].status : 'open';

  /* ------------------------------------------------------------ header */
  const idx = APP.lastQueue ? APP.lastQueue.indexOf(pid) : -1;
  const go = (delta) => {
    const next = APP.lastQueue[idx + delta];
    if (next) location.hash = '#/case/' + next;
  };

  mount.append(h('div', { class: 'page-head' },
    h('div', { class: 'row' },
      h('a', { class: 'btn sm ghost', href: '#/queue' }, '← Queue'),
      h('h1', { class: 'mono', style: { fontSize: '19px' } }, c.payment_id),
      statusChip(status),
      top ? bandChip(top.band) : null,
      h('span', { class: 'chip neutral' }, c.window + ' window'),
      h('div', { class: 'spacer' }),
      idx >= 0 ? h('div', { class: 'row tight' },
        h('button', {
          class: 'btn sm', disabled: idx <= 0, onclick: () => go(-1),
        }, '↑ Prev'),
        h('button', {
          class: 'btn sm', disabled: idx < 0 || idx >= APP.lastQueue.length - 1,
          onclick: () => go(1),
        }, '↓ Next'),
        h('span', { class: 'muted tiny' }, (idx + 1) + ' of ' + APP.lastQueue.length),
      ) : null),
    h('div', { class: 'lede' },
      inr(c.amount_paise, { paisa: true }) + ' · ' + c.method
      + (c.failed ? ' · declined (' + (c.error.error_reason || 'unknown') + ')' : ' · authorised')
      + ' · ' + c.category + ' · ' + c.city + ' · ' + when(c.ts))));

  /* -------------------------------------------------------- main split */
  const left = h('div', { class: 'col' });
  const right = h('div', { class: 'col' });
  mount.append(h('div', { class: 'grid case' }, left, right));

  /* === LEFT: detectors, tabs ========================================= */
  left.append(detectorPanel(c));

  const tabNames = ['Why it fired', 'Identity history', 'Features',
    'Raw webhook', 'Pipeline'];
  const tabBody = h('div', {});
  let activeTab = 0;
  const tabs = h('div', { class: 'tabs' }, tabNames.map((name, i) =>
    h('button', {
      class: i === 0 ? 'on' : '',
      onclick: (e) => {
        activeTab = i;
        for (const b of tabs.children) b.classList.remove('on');
        e.target.classList.add('on');
        renderTab();
      },
    }, name)));

  left.append(h('div', { class: 'card' },
    h('div', { class: 'bd' }, tabs, tabBody)));

  function renderTab() {
    clear(tabBody);
    if (activeTab === 0) tabBody.append(explainPanel(c));
    else if (activeTab === 1) tabBody.append(historyPanel(c));
    else if (activeTab === 2) tabBody.append(featurePanel(c));
    else if (activeTab === 3) tabBody.append(rawPanel(c));
    else tabBody.append(pipelinePanel(c));
  }
  renderTab();

  /* === RIGHT: decision panel, facts ================================== */
  right.append(decisionPanel(c, status));
  right.append(factsPanel(c));
  right.append(embeddingPanel(c));
}

/* ====================================================== detector summary */
function detectorPanel(c) {
  return h('div', { class: 'card' },
    h('div', { class: 'hd' },
      h('h2', {}, 'Detector verdicts'),
      h('span', { class: 'muted small' },
        'every shipped probe, scored on this one payment')),
    h('div', { class: 'tw' },
      h('table', { class: 'data compact' },
        h('thead', {}, h('tr', {},
          h('th', {}, 'Detector'),
          h('th', { style: { width: '190px' } }, 'Score vs threshold'),
          h('th', { class: 'num' }, 'Threshold'),
          h('th', {}, 'Verdict'))),
        h('tbody', {}, c.detectors.map((d) => h('tr', {},
          h('td', {},
            h('div', {}, d.name),
            h('div', { class: 'sub trunc', style: { maxWidth: '320px' } }, d.description)),
          h('td', {}, scoreBar(d.score, d.threshold, d.band)),
          h('td', { class: 'num mono' },
            num(d.threshold, 4),
            d.overridden ? h('div', { class: 'sub' }, 'overridden') : null),
          h('td', {}, bandChip(d.band))))))),
    h('div', { class: 'ft' },
      'One embedding, five dot products. Adding a sixth detector does not '
      + 'change anything above it — that is the architecture, visible on a '
      + 'single row.'));
}

/* ========================================================= audit trail */
function explainPanel(c) {
  const wrap = h('div', {});
  const probeNames = c.detectors.map((d) => d.name);
  let chosen = probeNames[0];

  const controls = h('div', { class: 'row', style: { marginBottom: '12px' } },
    h('div', { class: 'field', style: { width: '210px' } },
      h('label', {}, 'Explain under'),
      h('select', {
        onchange: (e) => { chosen = e.target.value; run(); },
      }, probeNames.map((n) => h('option', { value: n }, n)))),
    h('div', { class: 'spacer' }),
    h('span', { class: 'muted tiny', id: 'explain-cost' }));

  const body = h('div', {});
  wrap.append(controls, body);

  async function run() {
    clear(body).append(h('div', { class: 'row', style: { padding: '20px 0' } },
      h('span', { class: 'spin' }), h('span', { class: 'muted' },
        'masking each field and re-scoring…')));
    let ex;
    try {
      ex = await api('/payments/' + encodeURIComponent(c.payment_id) + '/explain',
        { method: 'POST', body: { probe: chosen } });
    } catch (err) {
      clear(body).append(h('div', { class: 'note bad' },
        h('span', { class: 't' }, 'Could not build the audit trail'), err.message));
      return;
    }

    $('#explain-cost').textContent =
      ex.encoder_passes + ' encoder passes in one batch · ' + ex.elapsed_ms + ' ms';

    const reasons = ex.reasons.slice(0, 10).map((r) => ({
      label: r.field,
      value: r.contribution,
      tip: r.field + ' = ' + r.value + '\n' + r.context + '\n'
        + (r.contribution >= 0 ? 'pushed the score up' : 'pushed the score down')
        + ' by ' + Math.abs(r.contribution).toFixed(4) + ' log-odds',
    }));

    clear(body).append(
      h('div', { class: 'row', style: { marginBottom: '12px' } },
        h('div', { class: 'card stat', style: { flex: '1' } },
          h('div', { class: 'k' }, 'Score'),
          h('div', { class: 'v sm mono' }, num(ex.score, 4))),
        h('div', { class: 'card stat', style: { flex: '1' } },
          h('div', { class: 'k' }, 'Threshold'),
          h('div', { class: 'v sm mono' }, num(ex.threshold, 4))),
        h('div', { class: 'card stat ' + (ex.flagged ? 'flag' : 'clear'), style: { flex: '1' } },
          h('div', { class: 'k' }, 'Verdict'),
          h('div', { class: 'v sm' }, ex.flagged ? 'FLAGGED' : 'cleared'))),
      attrBars(reasons, { digits: 4 }),
      h('div', { class: 'legend' },
        h('span', { class: 'item' },
          h('span', { class: 'swatch', style: { background: 'var(--flag)' } }),
          'pushed the score up'),
        h('span', { class: 'item' },
          h('span', { class: 'swatch', style: { background: 'var(--watch)' } }),
          'pushed it down')),
      h('div', { class: 'sep' }),
      h('div', { class: 'tw' },
        h('table', { class: 'data compact' },
          h('thead', {}, h('tr', {},
            h('th', {}, 'Field'), h('th', {}, 'Value'),
            h('th', { class: 'num' }, 'Log-odds'), h('th', {}, 'Context'))),
          h('tbody', {}, ex.reasons.slice(0, 12).map((r) => h('tr', {},
            h('td', { class: 'mono' }, r.field),
            h('td', { class: 'mono' }, String(r.value)),
            h('td', {
              class: 'num mono',
              style: { color: r.contribution >= 0 ? 'var(--flag)' : 'var(--watch)' },
            }, (r.contribution >= 0 ? '+' : '') + r.contribution.toFixed(4)),
            h('td', { class: 'muted small' }, r.context)))))),
      h('details', { class: 'more' },
        h('summary', {}, 'How this attribution is computed, and what it is not'),
        h('div', {},
          h('p', { class: 'small muted' },
            'Each bar is logit(score) − logit(score with that field masked). '
            + 'The encoder was pretrained with a [MASK] token on this exact '
            + 'distribution, so "what if we did not know this field" is a '
            + 'question it was trained to answer — no impossible synthetic '
            + 'baseline row has to be invented, which is the thing KernelSHAP '
            + 'cannot avoid doing.'),
          h('p', { class: 'small muted' },
            'Attribution is in log-odds rather than probability because a '
            + 'flagged row often sits at 0.9999, where the sigmoid is flat and '
            + 'every reason would round to nothing.'),
          h('p', { class: 'small muted' },
            'Stated limitation: these are occlusion attributions, not Shapley '
            + 'values. They do not satisfy Shapley additivity, and correlated '
            + 'fields share credit rather than splitting it exactly. '
            + 'scripts/shap_crosscheck.py runs real KernelSHAP over the same '
            + 'function and reports rank agreement.'))));
  }

  run();
  return wrap;
}

/* ===================================================== identity history */
function historyPanel(c) {
  if (!c.history.length) {
    return emptyState('No other activity',
      'This identity has no other captured attempts in the window.');
  }
  return h('div', {},
    h('p', { class: 'small muted' },
      'What this identity did around the decision point. Velocity features are '
      + 'unreadable as numbers and obvious as a list — "16 cards in 24h" means '
      + 'nothing until you see the attempts.'),
    h('div', { class: 'tw' },
      h('table', { class: 'data compact' },
        h('thead', {}, h('tr', {},
          h('th', {}, 'When'), h('th', {}, 'Payment'),
          h('th', { class: 'num' }, 'Amount'), h('th', {}, 'Method'),
          h('th', {}, 'Outcome'), h('th', { class: 'num' }, 'Score'),
          h('th', {}, 'Truth'))),
        h('tbody', {}, c.history.map((r) => h('tr', {
          class: r.is_this ? 'cursor' : 'rowlink',
          onclick: () => { if (!r.is_this) location.hash = '#/case/' + r.payment_id; },
        },
          h('td', { class: 'small nowrap' }, when(r.ts)),
          h('td', { class: 'mono' }, r.payment_id,
            r.is_this ? h('span', { class: 'chip accent', style: { marginLeft: '6px' } }, 'this one') : null),
          h('td', { class: 'num nums' }, inr(r.amount_paise)),
          h('td', {}, r.method),
          h('td', {}, r.failed
            ? h('span', { class: 'chip elevated' }, r.error_reason || 'failed')
            : h('span', { class: 'chip cleared' }, 'ok')),
          h('td', { class: 'num mono' }, r.score === null ? '—' : num(r.score, 4)),
          h('td', {}, truthChip(r.truth))))))));
}

/* ============================================================ features */
function featurePanel(c) {
  const cats = new Set(c.categorical);
  const search = h('input', {
    type: 'search', placeholder: 'filter features…',
    oninput: (e) => {
      const needle = e.target.value.toLowerCase();
      for (const tr of tbody.children) {
        tr.style.display = tr.dataset.f.includes(needle) ? '' : 'none';
      }
    },
  });
  const tbody = h('tbody', {}, c.feature_order.map((f) => h('tr', {
    dataset: { f: f.toLowerCase() },
  },
    h('td', { class: 'mono' }, f),
    h('td', { class: 'mono num' }, String(c.features[f])),
    h('td', {}, cats.has(f)
      ? h('span', { class: 'chip neutral' }, 'categorical')
      : h('span', { class: 'chip neutral' }, 'numeric')))));

  return h('div', {},
    h('div', { class: 'note good' },
      h('span', { class: 't' }, 'Point-in-time by construction'),
      'Every value here was read from running state before this payment '
      + 'updated it. This row\'s own refund or dispute is a target, never a '
      + 'feature — enforced by the order of the pass in kavach/data/featurize.py '
      + 'and asserted in tests/test_leakage.py.'),
    h('div', { class: 'row', style: { margin: '12px 0' } },
      h('div', { class: 'searchbox' },
        h('span', { class: 'ico' }, '⌕'), search),
      h('span', { class: 'muted small' }, c.feature_order.length + ' features')),
    h('div', { class: 'tw', style: { maxHeight: '420px', overflowY: 'auto' } },
      h('table', { class: 'data compact' },
        h('thead', {}, h('tr', {},
          h('th', {}, 'Feature'), h('th', { class: 'num' }, 'Value'),
          h('th', {}, 'Kind'))),
        tbody)));
}

/* ========================================================= raw webhook */
function rawPanel(c) {
  if (!c.raw_events.length) {
    return h('div', {},
      h('div', { class: 'note warn' },
        h('span', { class: 't' }, 'Raw stream not available'),
        'data/raw/events.jsonl is gitignored and rebuilt by '
        + '`python -m kavach.ingest.capture --fresh`. Without it the case view '
        + 'falls back to the feature row, which is why this panel says so '
        + 'rather than quietly showing a reconstruction as if it were the '
        + 'captured payload.'),
      h('div', { style: { marginTop: '12px' } },
        jsonBlock({
          entity: 'event',
          event: c.failed ? 'payment.failed' : 'payment.authorized',
          payload: {
            payment: {
              entity: {
                id: c.payment_id, amount: c.amount_paise, currency: 'INR',
                status: c.failed ? 'failed' : 'authorized',
                method: c.method, order_id: c.order_id,
                error_reason: c.error.error_reason,
                error_source: c.error.error_source,
                error_step: c.error.error_step,
                notes: { category: c.category, city: c.city },
                created_at: c.ts,
              },
            },
          },
        })));
  }

  return h('div', {},
    h('p', { class: 'small muted' },
      c.raw_events.length + ' envelope' + (c.raw_events.length === 1 ? '' : 's')
      + ' for this payment, exactly as the receiver stored them — signature '
      + 'state included. Amounts are in paise, as Razorpay carries them.'),
    c.raw_events.map((e) => h('div', { style: { marginBottom: '12px' } },
      h('div', { class: 'row tight', style: { marginBottom: '6px' } },
        h('span', { class: 'chip accent' }, e.event.event),
        h('span', { class: 'chip ' + (e.signature_valid ? 'cleared' : 'flagged') },
          e.signature_valid ? 'HMAC verified' : 'signature invalid'),
        h('span', { class: 'muted tiny' }, 'source: ' + e.source)),
      jsonBlock(e.event, '260px'))));
}

/* ============================================================ pipeline */
function pipelinePanel(c) {
  const detail = [
    () => h('div', {},
      h('p', { class: 'small muted' },
        'The attempt resolves and the gateway emits a signed webhook. Offline '
        + 'this is the local Razorpay-shaped gateway; with Test Mode keys it is '
        + 'api.razorpay.com and one base URL changes. Same receiver either way.'),
      h('pre', { class: 'code' },
        'POST ' + (APP.boot.live_mode ? 'https://api.razorpay.com' : 'http://127.0.0.1:8001')
        + '/v1/...\nX-Razorpay-Signature: <HMAC-SHA256 of the raw body>')),
    () => h('div', {},
      h('p', { class: 'small muted' },
        'Verified over the raw bytes, not re-serialised JSON — re-serialising '
        + 'reorders keys and breaks the HMAC. Duplicates are dropped at the '
        + 'door: a redelivery would inflate every velocity feature downstream.'),
      h('pre', { class: 'code' },
        'hmac.compare_digest(sig, X-Razorpay-Signature)\n'
        + 'dedupe key = ' + (c.failed ? 'payment.failed' : 'payment.authorized')
        + ':' + c.payment_id + '\n→ appended to data/raw/events.jsonl')),
    () => h('div', {},
      h('p', { class: 'small muted' },
        APP.boot.dataset.features + ' features, read from running state before '
        + 'this row updated it.'),
      h('div', { class: 'kv' },
        ['cust_txn_1h', 'cust_distinct_cards_24h', 'cust_secs_since_prev',
          'cust_refund_30d', 'cust_dispute_prior', 'global_fail_ratio_5m']
          .flatMap((f) => [h('dt', {}, f),
            h('dd', { class: 'mono' }, String(c.features[f]))]))),
    () => h('div', {},
      h('p', { class: 'small muted' },
        APP.boot.dataset.features + ' field tokens → '
        + APP.boot.encoder.layers + ' transformer layers → '
        + APP.boot.encoder.embed_dim + ' numbers. The encoder has never been '
        + 'told what fraud is; this is just what the transaction looks like to '
        + 'a model trained to reconstruct masked fields.'),
      embeddingStrip(c.embedding)),
    () => h('div', {},
      h('p', { class: 'small muted' },
        'The whole decision is sigmoid(w · embedding). The threshold was chosen '
        + 'on the validation split by minimising modelled rupee cost, then '
        + 'applied to the held-out window unchanged.'),
      h('div', { class: 'tw' }, h('table', { class: 'data compact' },
        h('tbody', {}, c.detectors.map((d) => h('tr', {},
          h('td', {}, d.name),
          h('td', { class: 'mono num' }, num(d.score, 4)),
          h('td', { class: 'mono num' }, num(d.threshold, 4)),
          h('td', {}, bandChip(d.band)))))))),
    () => h('div', {},
      h('p', { class: 'small muted' },
        'Mask each field in turn, re-score, rank the differences. Open the '
        + '"Why it fired" tab for the live computation on this payment.')),
  ];

  let step = 0;
  const bodyMount = h('div', { class: 'bd' });
  const list = h('div', { class: 'steps' });

  function draw() {
    clear(list);
    PIPELINE_STEPS.forEach(([name, blurb], i) => {
      list.append(h('div', {
        class: 'step ' + (i === step ? 'on' : i < step ? 'done' : ''),
        onclick: () => { step = i; draw(); },
      },
        h('div', { class: 'n' }, i < step ? '✓' : String(i + 1)),
        h('div', {}, h('div', { class: 't' }, name),
          h('div', { class: 'd' }, blurb))));
    });
    clear(bodyMount).append(detail[step]());
  }
  draw();

  return h('div', {},
    h('div', { class: 'row', style: { marginBottom: '10px' } },
      h('button', {
        class: 'btn sm', onclick: () => { if (step > 0) { step--; draw(); } },
      }, '◀ Back'),
      h('button', {
        class: 'btn sm primary',
        onclick: () => { if (step < 5) { step++; draw(); } },
      }, 'Next ▶'),
      h('div', { class: 'spacer' }),
      h('span', { class: 'muted tiny' }, 'click any step')),
    h('div', { class: 'grid', style: { gridTemplateColumns: '250px minmax(0,1fr)' } },
      list, bodyMount));
}

/* =========================================================== decisions */
function decisionPanel(c, status) {
  const note = h('textarea', {
    placeholder: 'Why? This is the line an audit reads six weeks from now.',
    style: { minHeight: '64px' },
  });
  const probeSel = h('select', {},
    c.detectors.map((d) => h('option', { value: d.name }, d.name)));

  const historyMount = h('div', {});

  function drawHistory(rows) {
    clear(historyMount);
    if (!rows.length) {
      historyMount.append(h('div', { class: 'muted small' },
        'No decisions on this case yet.'));
      return;
    }
    add(historyMount, rows.map((d) => h('div', {
      style: { padding: '8px 0', borderTop: '1px solid var(--line-2)' },
    },
      h('div', { class: 'row tight' },
        statusChip(d.status),
        h('span', { class: 'muted tiny' }, d.analyst),
        h('div', { class: 'spacer' }),
        h('span', { class: 'faint tiny', title: d.created_at },
          new Date(d.created_at).toLocaleString('en-IN', {
            day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit',
          }))),
      d.note ? h('div', { class: 'small', style: { marginTop: '3px' } }, d.note) : null,
      d.probe ? h('div', { class: 'faint tiny', style: { marginTop: '2px' } },
        d.probe + ' @ ' + num(d.score, 4)) : null)));
  }
  drawHistory(c.decisions);

  async function decide(action) {
    try {
      const res = await api(
        '/payments/' + encodeURIComponent(c.payment_id) + '/decision',
        {
          method: 'POST',
          body: {
            action, note: note.value, analyst: APP.analyst,
            probe: probeSel.value,
          },
        });
      note.value = '';
      drawHistory(res.history);
      $('#case-status').replaceWith(
        Object.assign(statusChip(res.decision.status), { id: 'case-status' }));
      toast('Case ' + res.decision.status,
        c.payment_id + ' · recorded as ' + APP.analyst, 'good');
    } catch (err) {
      toast('Could not record the decision', err.message, 'bad');
    }
  }

  return h('div', { class: 'card' },
    h('div', { class: 'hd' },
      h('h3', {}, 'Decision'),
      h('div', { class: 'spacer' }),
      Object.assign(statusChip(status), { id: 'case-status' })),
    h('div', { class: 'bd col' },
      h('div', { class: 'field' },
        h('label', {}, 'Attribute to detector'), probeSel),
      h('div', { class: 'field' }, h('label', {}, 'Note'), note),
      h('div', { class: 'row tight' },
        h('button', { class: 'btn danger', onclick: () => decide('block') },
          'Block identity'),
        h('button', { class: 'btn good', onclick: () => decide('allow') },
          'Allow'),
        h('button', { class: 'btn', onclick: () => decide('escalate') },
          'Escalate')),
      status !== 'open'
        ? h('button', {
          class: 'btn ghost sm', onclick: () => decide('reopen'),
        }, 'Reopen this case')
        : null,
      h('div', { class: 'sep', style: { margin: '4px 0' } }),
      h('div', { class: 'k',
        style: { fontSize: '10.5px', textTransform: 'uppercase',
          letterSpacing: '.06em', color: 'var(--faint)', fontWeight: 620 } },
        'Case log'),
      historyMount),
    h('div', { class: 'ft' },
      'Decisions are append-only. A reopen records a new entry rather than '
      + 'deleting the first one, because "who cleared this and why" is what an '
      + 'audit asks about.'));
}

/* =============================================================== facts */
function factsPanel(c) {
  const t = c.truth;
  return h('div', { class: 'card' },
    h('div', { class: 'hd' }, h('h3', {}, 'Payment')),
    h('div', { class: 'bd' },
      h('dl', { class: 'kv' },
        h('dt', {}, 'Amount'), h('dd', { class: 'mono' }, inr(c.amount_paise, { paisa: true })),
        h('dt', {}, 'Method'), h('dd', {}, c.method),
        h('dt', {}, 'Outcome'), h('dd', {}, c.failed ? 'declined' : 'authorised'),
        c.failed ? h('dt', {}, 'Error') : null,
        c.failed ? h('dd', { class: 'mono small' },
          [c.error.error_reason, c.error.error_step, c.error.error_code]
            .filter(Boolean).join(' · ')) : null,
        h('dt', {}, 'Order'), h('dd', { class: 'mono small' }, c.order_id),
        h('dt', {}, 'Identity'), h('dd', { class: 'mono small' }, c.customer_key),
        h('dt', {}, 'Card key'), h('dd', { class: 'mono small' }, c.card_key || '—'),
        h('dt', {}, 'Category'), h('dd', {}, c.category),
        h('dt', {}, 'City'), h('dd', {}, c.city),
        h('dt', {}, 'When'), h('dd', { class: 'small' }, when(c.ts)),
        h('dt', {}, 'Split'), h('dd', {}, c.window)),
      h('div', { class: 'sep' }),
      h('div', { class: 'row tight' },
        h('span', { class: 'muted tiny' }, 'GROUND TRUTH'),
        truthChip(t.label),
        t.disputed ? h('span', { class: 'chip flagged' }, 'disputed: ' + t.dispute_reason) : null,
        t.refunded ? h('span', { class: 'chip elevated' }, 'refunded') : null,
        t.captured ? h('span', { class: 'chip cleared' }, 'captured') : null),
      t.episode ? h('div', { class: 'faint tiny', style: { marginTop: '5px' } },
        'episode ' + t.episode) : null,
      h('div', { class: 'faint tiny', style: { marginTop: '6px' } },
        'Labels exist here because the traffic is a labelled capture. They are '
        + 'never an input to any model — see kavach/data/featurize.py.')));
}

/* =========================================================== embedding */
function embeddingPanel(c) {
  return h('div', { class: 'card' },
    h('div', { class: 'hd' }, h('h3', {}, 'Frozen embedding')),
    h('div', { class: 'bd' },
      embeddingStrip(c.embedding),
      h('div', { class: 'faint tiny', style: { marginTop: '8px' } },
        c.embedding.length + ' numbers: [CLS] concatenated with the mean of the '
        + 'field tokens. Every detector above reads this same vector.')));
}
