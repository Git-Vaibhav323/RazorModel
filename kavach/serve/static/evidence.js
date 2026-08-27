/* The evidence pages: the encoder, the ablation, and the case log.
   ===========================================================================
   These exist because the interesting questions about this system are not
   "what is the precision" but "is the transformer doing anything" and "who
   decided what". Both deserve a screen rather than a paragraph.
*/
'use strict';

/* ====================================================================== */
/* Model & data                                                           */
/* ====================================================================== */
async function viewModel(mount) {
  mount.append(h('div', { class: 'page-head' },
    h('h1', {}, 'Model & data'),
    h('div', { class: 'lede' },
      'What the encoder is, what it learned without labels, and the experiment '
      + 'that asks whether it earns its place at all.')));

  const e = APP.boot.encoder, ds = APP.boot.dataset;
  mount.append(h('div', { class: 'grid k4' },
    statCard('Encoder parameters', int(e.params),
      e.layers + ' layers, d_model ' + e.d_model),
    statCard('Embedding', e.embed_dim + '-dim',
      '[CLS] ⊕ mean of field tokens'),
    statCard('Probes fitted in', APP.boot.fit_seconds_total + 's',
      (APP.boot.probes || []).length + ' detectors, encoder untouched'),
    statCard('Pretraining', Math.round((e.pretrain_seconds || 0) / 60) + ' min',
      'once, on CPU, with no labels')));

  mount.append(h('div', { style: { height: '14px' } }));
  mount.append(architectureCard());

  const detail = h('div', {}, h('div', { class: 'card' }, skeletonRows(5, 3)));
  mount.append(h('div', { style: { height: '14px' } }), detail);

  const [enc, abl] = await Promise.all([
    api('/encoder').catch(() => null),
    api('/ablation').catch(() => null),
  ]);
  clear(detail);
  if (enc) detail.append(pretrainingCard(enc), h('div', { style: { height: '14px' } }),
    fieldLossCard(enc), h('div', { style: { height: '14px' } }));
  detail.append(ablationCard(abl));
  detail.append(h('div', { style: { height: '14px' } }), splitCard(ds));
}

function architectureCard() {
  const box = (x, y, w, hh, fill, stroke, dash) => svgEl('rect', {
    x, y, width: w, height: hh, rx: 9, fill, stroke,
    'stroke-width': 1.6, 'stroke-dasharray': dash || null,
  });
  const label = (x, y, text, opts = {}) => {
    const t = svgEl('text', {
      x, y, 'text-anchor': 'middle', 'font-size': opts.size || 12,
      'font-weight': opts.weight || 500, fill: opts.fill || 'var(--ink)',
      'font-family': 'inherit',
    });
    t.textContent = text;
    return t;
  };
  const arrow = (x1, x2, y) => svgEl('path', {
    d: `M${x1},${y} L${x2 - 6},${y} M${x2 - 6},${y - 3.5} L${x2},${y} L${x2 - 6},${y + 3.5}`,
    stroke: 'var(--faint)', 'stroke-width': 1.5, fill: 'none',
  });

  const svg = svgEl('svg', {
    class: 'chart', viewBox: '0 0 980 268', role: 'img',
    'aria-label': 'webhook stream to featuriser to frozen encoder to linear probes',
  });

  svg.append(
    box(6, 100, 148, 60, 'var(--surface-3)', 'var(--line)'),
    label(80, 125, 'webhook stream', { weight: 620 }),
    label(80, 143, int(APP.boot.dataset.rows) + ' payments', { size: 11, fill: 'var(--muted)' }),
    arrow(158, 194, 130),

    box(198, 100, 148, 60, 'var(--surface-3)', 'var(--line)'),
    label(272, 125, 'featurise', { weight: 620 }),
    label(272, 143, APP.boot.dataset.features + ' point-in-time', { size: 11, fill: 'var(--muted)' }),
    arrow(350, 386, 130),

    box(390, 84, 186, 92, 'var(--flag-wash)', 'var(--flag)'),
    label(483, 112, 'masked-feature', { weight: 700, fill: 'var(--flag)' }),
    label(483, 130, 'pretraining', { weight: 700, fill: 'var(--flag)' }),
    label(483, 152, 'no labels · ' + int(APP.boot.encoder.params) + ' params',
      { size: 11, fill: 'var(--flag)' }),
    label(483, 196, '❄  FROZEN — never retrained', { size: 11.5, weight: 700 }),
    arrow(580, 620, 130),

    label(800, 34, APP.boot.encoder.embed_dim
      + '-dim embedding → one logistic regression each',
      { size: 11.5, fill: 'var(--muted)' }));

  const probes = (APP.boot.probes || []).slice(0, 4);
  probes.forEach((p, i) => {
    const y = 50 + i * 46;
    svg.append(
      box(628, y, 152, 36, 'var(--clear-wash)', 'var(--clear)'),
      label(704, y + 23, p.name, { size: 11.5 }));
  });

  svg.append(
    box(800, 114, 168, 42, 'var(--elevated-wash)', 'var(--elevated)', '4 3'),
    label(884, 132, 'NEW TASK', { weight: 700, fill: 'var(--elevated)' }),
    label(884, 148, 'trained live, ~1s', { size: 10.5, fill: 'var(--elevated)' }),
    arrow(782, 798, 135));

  return h('div', { class: 'card' },
    h('div', { class: 'hd' },
      h('h2', {}, 'One encoder, frozen. Every risk task is a probe on top.')),
    h('div', { class: 'bd' },
      svg,
      h('p', { class: 'small muted', style: { marginTop: '12px' } },
        'Pretrain a small transformer on payment traffic with no labels at all '
        + '— mask a random field of each transaction, reconstruct it from the '
        + 'other ' + (APP.boot.dataset.features - 1) + '. Freeze it. Every risk '
        + 'task afterwards is a logistic regression over the frozen '
        + 'embeddings. The alternative is one model per problem, each '
        + 'retrained from scratch when a new loss pattern appears; this one '
        + 'fits a probe.')));
}

function pretrainingCard(enc) {
  const hist = enc.history || [];
  const chart = lineChart([
    { name: 'train loss', points: hist.map((r) => [r.epoch, r.train_loss]), color: CHART_COLORS.train },
    { name: 'validation loss', points: hist.map((r) => [r.epoch, r.val_loss]), color: CHART_COLORS.val },
  ], {
    height: 240, xLabel: 'epoch', xFormat: (v) => Math.round(v),
    yFormat: (v) => v.toFixed(2), xTicks: Math.min(hist.length, 6),
    label: 'masked-feature reconstruction loss by epoch',
  });

  return h('div', { class: 'card' },
    h('div', { class: 'hd' },
      h('h2', {}, 'Masked-feature pretraining'),
      h('div', { class: 'spacer' }),
      h('span', { class: 'muted small' },
        'best epoch ' + enc.best_epoch + ' · val loss ' + num(enc.best_val_loss))),
    h('div', { class: 'bd' },
      h('p', { class: 'small muted' },
        'Mask one field of a transaction, make the model reconstruct it from '
        + 'the rest. No fraud label is involved anywhere in this step — which '
        + 'is the point: a merchant does not have a labelled fraud table, they '
        + 'have a stream of webhooks.'),
      chart,
      h('div', { class: 'grid k4', style: { marginTop: '12px' } },
        statCard('Train rows', int(enc.train_rows)),
        statCard('Val rows', int(enc.val_rows)),
        statCard('Wall time', Math.round(enc.seconds / 60) + ' min', 'CPU'),
        statCard('Then frozen', '∞', 'never retrained since'))),
    h('div', { class: 'ft' },
      'Validation loss is still falling at the last epoch, so this encoder is '
      + 'under-trained rather than over-trained. Worth saying: more pretraining '
      + 'is the cheapest available improvement to every probe at once.'));
}

function fieldLossCard(enc) {
  const rows = (enc.per_field_loss || []).slice(0, 18);
  return h('div', { class: 'card' },
    h('div', { class: 'hd' },
      h('h2', {}, 'What the encoder found hard to reconstruct')),
    h('div', { class: 'bd' },
      h('p', { class: 'small muted' },
        'Per-field validation loss, in nats. High means the field is genuinely '
        + 'unpredictable from its neighbours; near zero means the rest of the '
        + 'transaction already determines it. This is a readout of the '
        + 'pretraining objective, not of any risk task — no label was involved.'),
      attrBars(rows.map((r) => ({
        label: r.field, value: r.loss,
        tip: r.field + '\n' + r.loss.toFixed(3) + ' nats of reconstruction loss',
      })), { digits: 2, signed: false })),
    h('div', { class: 'ft' },
      'The near-zero tail (cust_fail_ratio_24h, order_attempt_idx, '
      + 'card_distinct_cust_7d) is redundancy: those fields are derivable from '
      + 'the others, so the encoder learned to read them off instead of '
      + 'representing them. A leaner feature set is the obvious next '
      + 'experiment.'));
}

/* ================================================================ ablation */
function ablationCard(abl) {
  if (!abl || !abl.available) {
    return h('div', { class: 'card' },
      h('div', { class: 'hd' }, h('h2', {}, 'Does the encoder earn its place?')),
      h('div', { class: 'bd' },
        h('div', { class: 'note warn' },
          h('span', { class: 't' }, 'Ablation has not been run'),
          'Run it and this page fills in.'),
        h('pre', { class: 'code' }, 'python -m kavach.eval.ablation')));
  }

  const v = abl.verdict, tasks = abl.tasks || {};
  const armNames = ['encoder_probe', 'raw_linear', 'raw_gbm'];
  const armLabel = {
    encoder_probe: 'Probe on the frozen embedding',
    raw_linear: 'Same model, raw features (transformer deleted)',
    raw_gbm: 'Gradient boosting on raw features',
  };

  const comparison = h('div', { class: 'tw' },
    h('table', { class: 'data' },
      h('thead', {}, h('tr', {},
        h('th', {}, 'Task'),
        armNames.map((a) => h('th', { class: 'num', colspan: 2 }, a)))),
      h('thead', {}, h('tr', {},
        h('th', {}),
        armNames.flatMap(() => [
          h('th', { class: 'num', style: { fontSize: '9.5px' } }, 'PR-AUC'),
          h('th', { class: 'num', style: { fontSize: '9.5px' } }, 'precision')]))),
      h('tbody', {}, Object.entries(tasks).map(([task, arms]) => {
        const best = Math.max(...armNames
          .filter((a) => arms[a]).map((a) => arms[a].test.pr_auc));
        return h('tr', {},
          h('td', {}, task),
          armNames.flatMap((a) => {
            if (!arms[a]) return [h('td', { class: 'num' }, '—'), h('td', { class: 'num' }, '—')];
            const t = arms[a].test;
            const isBest = Math.abs(t.pr_auc - best) < 1e-9;
            return [
              h('td', {
                class: 'num nums',
                style: isBest ? { fontWeight: 700, color: 'var(--clear)' } : {},
              }, num(t.pr_auc)),
              h('td', { class: 'num nums muted' }, num(t.precision)),
            ];
          }));
      }))));

  const meanBars = attrBars(armNames.map((a) => ({
    label: a, value: v.mean_pr_auc[a] || 0,
    tip: armLabel[a] + '\nmean PR-AUC ' + num(v.mean_pr_auc[a])
      + '\nmean ROC-AUC ' + num(v.mean_roc_auc[a])
      + '\ntotal fit time ' + v.total_fit_seconds[a] + 's',
  })), { digits: 3, signed: false });

  const encoderWins = v.encoder_beats_raw_linear_on_pr_auc;
  const gbmWins = v.n_tasks - v.encoder_beats_raw_gbm_on_pr_auc;

  return h('div', { class: 'card' },
    h('div', { class: 'hd' },
      h('h2', {}, 'Does the encoder earn its place?'),
      h('div', { class: 'spacer' }),
      h('span', { class: 'muted small' }, 'artifacts/ablation.json')),
    h('div', { class: 'bd col' },
      h('p', { class: 'small muted' },
        'Three heads, the same splits, the same labels, the same threshold '
        + 'procedure, the same cost model. One thing changes: what the head '
        + 'sees. Any gap between the first two rows is attributable to the '
        + 'representation and nothing else.'),
      h('div', { class: 'grid k3' },
        statCard('Encoder vs raw linear',
          encoderWins + ' / ' + v.n_tasks,
          'tasks where the frozen embedding wins on PR-AUC',
          encoderWins > v.n_tasks / 2 ? 'clear' : 'flag'),
        statCard('Mean PR-AUC', num(v.mean_pr_auc.encoder_probe),
          'vs ' + num(v.mean_pr_auc.raw_linear) + ' without the transformer'),
        statCard('Gradient boosting wins', gbmWins + ' / ' + v.n_tasks,
          'a stronger model on raw features', 'flag')),
      meanBars,
      h('div', { class: 'note info' },
        h('span', { class: 't' }, 'The honest reading of this table'),
        'The transformer does add something: the same logistic regression on '
        + 'the same features, without it, is worse on ' + encoderWins + ' of '
        + v.n_tasks + ' tasks (mean PR-AUC ' + num(v.mean_pr_auc.encoder_probe)
        + ' vs ' + num(v.mean_pr_auc.raw_linear) + '). But a gradient-boosted '
        + 'tree on the raw features beats both, on every task. On accuracy '
        + 'alone, a GBM is the better answer for this dataset, and pretending '
        + 'otherwise would be the easiest thing to get caught on.'),
      h('div', { class: 'note' },
        h('span', { class: 't' }, 'What the architecture actually buys, then'),
        'Not accuracy — shared representation and marginal cost. The GBM row '
        + 'is ' + v.n_tasks + ' separate models, each retrained from scratch, '
        + v.total_fit_seconds.raw_gbm + 's of fitting and no path to a new risk '
        + 'type faster than a full retrain. The encoder row is one model fitted '
        + 'once, ' + v.total_fit_seconds.encoder_probe + 's for all '
        + v.n_tasks + ' heads, and a new task in about a second on embeddings '
        + 'already in memory. That is the trade this project makes, stated as a '
        + 'trade rather than a win.'),
      h('h3', {}, 'Per task'),
      comparison,
      h('details', { class: 'more' },
        h('summary', {}, 'How each arm is set up'),
        h('div', {}, h('dl', { class: 'kv' },
          Object.entries(abl.arms || {}).flatMap(([k, text]) =>
            [h('dt', { class: 'mono' }, k), h('dd', { class: 'small' }, text)]))))),
    h('div', { class: 'ft' },
      'This is the experiment the README names as the project\'s largest gap, '
      + 'and the first thing a panel would ask for. Its result is printed here '
      + 'whether or not it flatters the architecture.'));
}

/* ================================================================== split */
function splitCard(ds) {
  return h('div', { class: 'card' },
    h('div', { class: 'hd' }, h('h2', {}, 'The split is a cut in time')),
    h('div', { class: 'bd' },
      h('p', { class: 'small muted' },
        'A random split would inflate every number here. Velocity features look '
        + 'backwards, so a test row\'s features summarise attempts a random '
        + 'split would have put in training. And attacks are bursts — split a '
        + '30-row card-testing episode at random and the model memorises half '
        + 'of it and is scored on the other half.'),
      h('pre', { class: 'code' }, ds.split_description),
      h('div', { class: 'grid k4', style: { marginTop: '12px' } },
        statCard('Train', int(ds.train), 'fits the probes'),
        statCard('Validation', int(ds.val), 'picks the thresholds'),
        statCard('Held-out', int(ds.test), 'scored exactly once'),
        statCard('Promoted', int(ds.promoted),
          'rows moved later to keep episodes whole'))),
    h('div', { class: 'ft' },
      'Promoted rows were removed from training so that no attack episode is '
      + 'ever half-learnt and half-scored. That is the conservative direction: '
      + 'it costs training rows and removes the argument.'));
}

/* ====================================================================== */
/* Case log                                                               */
/* ====================================================================== */
async function viewLog(mount) {
  mount.append(h('div', { class: 'page-head' },
    h('h1', {}, 'Case log'),
    h('div', { class: 'lede' },
      'Every decision anyone has recorded, newest first. Append-only: a reopen '
      + 'is a new entry, not an edit, because "who cleared this and why" is '
      + 'what an audit asks about six weeks later.')));

  const mountTable = h('div', { class: 'card' }, skeletonRows(8, 5));
  mount.append(mountTable);

  let data;
  try { data = await api('/decisions?limit=400'); }
  catch (err) {
    clear(mountTable).append(h('div', { class: 'bd' },
      h('div', { class: 'note bad' }, err.message)));
    return;
  }

  const counts = data.counts || {};
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  clear(mountTable);

  mount.insertBefore(h('div', {},
    h('div', { class: 'grid k4' },
      statCard('Cases decided', int(total), 'unique payments'),
      statCard('Blocked', int(counts.blocked || 0), '', 'flag'),
      statCard('Allowed', int(counts.allowed || 0), '', 'clear'),
      statCard('Escalated', int(counts.escalated || 0), '')),
    h('div', { style: { height: '14px' } })), mountTable);

  if (!data.rows.length) {
    mountTable.append(emptyState('No decisions yet',
      'Work a case from the review queue and it appears here.',
      h('a', { class: 'btn primary', href: '#/queue' }, 'Open the queue')));
    return;
  }

  mountTable.append(
    h('div', { class: 'hd' },
      h('h2', {}, int(data.rows.length) + ' entries'),
      h('div', { class: 'spacer' }),
      h('button', {
        class: 'btn sm ghost',
        onclick: async () => {
          if (!confirm('Delete every recorded decision and threshold override? '
            + 'This cannot be undone.')) return;
          await api('/decisions/reset', { method: 'POST' });
          await refreshBoot();
          toast('Case log cleared', 'Ready for a clean run', 'good');
          route();
        },
      }, 'Clear the log')),
    h('div', { class: 'tw' },
      h('table', { class: 'data compact' },
        h('thead', {}, h('tr', {},
          h('th', {}, 'When'), h('th', {}, 'Payment'), h('th', {}, 'Action'),
          h('th', {}, 'Detector'), h('th', { class: 'num' }, 'Score'),
          h('th', { class: 'num' }, 'Amount'), h('th', {}, 'Analyst'),
          h('th', {}, 'Note'))),
        h('tbody', {}, data.rows.map((r) => h('tr', {
          class: 'rowlink',
          onclick: () => { location.hash = '#/case/' + r.payment_id; },
        },
          h('td', { class: 'small nowrap', title: r.created_at },
            new Date(r.created_at).toLocaleString('en-IN', {
              day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit',
            })),
          h('td', { class: 'mono' }, r.payment_id),
          h('td', {}, statusChip(r.status)),
          h('td', { class: 'small' }, r.probe || '—'),
          h('td', { class: 'num mono' }, r.score === null ? '—' : num(r.score, 4)),
          h('td', { class: 'num nums' }, inr(r.amount)),
          h('td', { class: 'small' }, r.analyst),
          h('td', { class: 'small muted trunc', style: { maxWidth: '280px' }, title: r.note },
            r.note || '—')))))));
}
