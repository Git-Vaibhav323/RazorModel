/* Detector performance, and the one control that makes this a tool.
   ===========================================================================
   Two things live here that a static results table cannot do:

   **The cost curve is drawn against alert rate, not threshold.** Probe scores
   are bimodal, so on a threshold axis the entire interesting region collapses
   into the first pixel. Alert rate is also the axis an ops team reasons in:
   *if I flag 1% of traffic, what does it cost me?*

   **The operating point is draggable, and the change is real.** Moving the
   slider recomputes precision, recall and rupee cost on the held-out window,
   and applying it changes what the queue shows. What it deliberately does not
   change is `probe_report.json` — the committed result keeps saying what it
   always said, and the UI shows both numbers side by side whenever they differ.
*/
'use strict';

function detectorTable(probes, onPick) {
  return h('div', { class: 'card' },
    h('div', { class: 'hd' },
      h('h2', {}, 'Every detector, on the held-out window'),
      h('div', { class: 'spacer' }),
      h('span', { class: 'muted small' },
        'read from artifacts/probe_report.json')),
    h('div', { class: 'tw' },
      h('table', { class: 'data' },
        h('thead', {}, h('tr', {},
          h('th', {}, 'Detector'),
          h('th', { class: 'num' }, 'Precision'),
          h('th', { class: 'num' }, 'Recall'),
          h('th', { class: 'num' }, 'PR-AUC'),
          h('th', { class: 'num' }, 'Lift'),
          h('th', { class: 'num' }, 'ROC-AUC'),
          h('th', { class: 'num' }, 'Base rate'),
          h('th', { class: 'num' }, 'FP'),
          h('th', { class: 'num' }, 'FN'),
          h('th', { class: 'num' }, 'Net saving'),
          h('th', { class: 'num' }, 'Fit'))),
        h('tbody', {}, probes.map((p) => {
          const m = p.metrics || {};
          const dropped = p.val_precision !== null && m.precision !== null
            && p.val_precision - m.precision > 0.10;
          return h('tr', { class: 'rowlink', onclick: () => onPick(p.name) },
            h('td', {},
              h('div', {}, p.name,
                p.overridden ? h('span', { class: 'chip accent', style: { marginLeft: '6px' } }, 'tuned') : null,
                dropped ? h('span', { class: 'chip elevated', style: { marginLeft: '6px' } }, 'val→test drop') : null),
              h('div', { class: 'sub trunc', style: { maxWidth: '300px' } }, p.description)),
            h('td', { class: 'num nums' }, num(m.precision)),
            h('td', { class: 'num nums' }, num(m.recall)),
            h('td', { class: 'num nums' }, num(m.pr_auc)),
            h('td', { class: 'num nums' }, m.pr_auc_lift ? Math.round(m.pr_auc_lift) + '×' : '—'),
            h('td', { class: 'num nums' }, num(m.roc_auc)),
            h('td', { class: 'num nums' }, pct(m.base_rate)),
            h('td', { class: 'num nums' }, int(m.fp)),
            h('td', { class: 'num nums' }, int(m.fn)),
            h('td', { class: 'num nums' }, inr(m.net_saving_paise, { compact: true })),
            h('td', { class: 'num nums' }, num(p.train_seconds, 2) + 's'));
        })))),
    h('div', { class: 'ft' },
      'Read PR-AUC against the base rate, not against 1.0 — a random ranker '
      + 'scores exactly the base rate, so the lift column is the honest measure '
      + 'of a rare-class detector. All ' + probes.length + ' fitted in '
      + APP.boot.fit_seconds_total + 's combined, on an encoder that was not '
      + 'touched.'));
}

async function viewDetectors(mount, params) {
  const probes = APP.boot.probes || [];
  if (!probes.length) {
    mount.append(emptyState('No probes on disk',
      'Run `python -m kavach.probes.train_all` to fit the committed detectors.'));
    return;
  }
  const name = params.name && probes.some((p) => p.name === params.name)
    ? params.name : probes[0].name;

  mount.append(h('div', { class: 'page-head' },
    h('h1', {}, 'Detectors'),
    h('div', { class: 'lede' },
      'Held-out performance for each probe, the rupee cost of its errors '
      + 'across the whole operating range, and a control to move where it '
      + 'operates. Thresholds were chosen on validation and applied to the '
      + 'held-out window unchanged.')));

  const picker = h('div', { class: 'seg', style: { marginBottom: '14px' } },
    probes.map((p) => h('button', {
      class: p.name === name ? 'on' : '',
      onclick: () => { location.hash = '#/detectors/' + p.name; },
    }, p.name)));
  mount.append(picker);

  const detailMount = h('div', {}, h('div', { class: 'card' }, skeletonRows(5, 4)));
  mount.append(detailMount);
  mount.append(h('div', { style: { height: '14px' } }));
  mount.append(detectorTable(probes, (n) => { location.hash = '#/detectors/' + n; }));

  let d;
  try {
    d = await api('/probes/' + encodeURIComponent(name));
  } catch (err) {
    clear(detailMount).append(h('div', { class: 'note bad' },
      h('span', { class: 't' }, 'Could not load the detector'), err.message));
    return;
  }
  clear(detailMount).append(detectorDetail(d));
}

function detectorDetail(d) {
  const m = d.metrics || {};
  const wrap = h('div', { class: 'col' });

  /* --------------------------------------------------------- headline */
  wrap.append(h('div', { class: 'grid k5' },
    statCard('Precision', num(m.precision),
      int(m.tp) + ' true of ' + int((m.tp || 0) + (m.fp || 0)) + ' flagged'),
    statCard('Recall', num(m.recall),
      int(m.fn) + ' missed of ' + int((m.tp || 0) + (m.fn || 0))),
    statCard('PR-AUC', num(m.pr_auc),
      m.pr_auc_lift ? Math.round(m.pr_auc_lift) + '× a random ranker' : ''),
    statCard('ROC-AUC', num(m.roc_auc), 'ranking quality'),
    statCard('Net saving', inr(m.net_saving_paise, { compact: true }),
      pct(m.saving_frac, 1) + ' of the do-nothing cost', 'clear')));

  /* ------------------------------------------------- the honest caveat */
  if (d.caveat) {
    wrap.append(h('div', { class: 'note warn' },
      h('span', { class: 't' }, 'The threshold did not hold on test'),
      d.caveat.text));
  }
  if (!d.precision_floor_met) {
    wrap.append(h('div', { class: 'note bad' },
      h('span', { class: 't' }, 'Below its own precision floor'),
      'No threshold reaches this task\'s ' + pct(d.precision_floor, 0)
      + ' precision floor on validation. That is an honest result, not a '
      + 'shippable detector — it is recorded rather than hidden.'));
  }

  /* ------------------------------------------------------- the curves */
  const curve = d.curve || [];
  const costChart = lineChart([
    { name: 'total cost', points: curve.map((p) => [p.alert_rate, p.total_cost]), color: CHART_COLORS.total, width: 2.4 },
    { name: 'false positives', points: curve.map((p) => [p.alert_rate, p.fp_cost]), color: CHART_COLORS.fp },
    { name: 'missed losses', points: curve.map((p) => [p.alert_rate, p.fn_cost]), color: CHART_COLORS.fn },
  ], {
    height: 300, xLabel: 'share of traffic flagged',
    xFormat: (v) => (v * 100).toFixed(2) + '%',
    yFormat: (v) => '₹' + (v >= 1e5 ? (v / 1e5).toFixed(1) + 'L' : INR.format(v)),
    markers: [{ x: d.committed_alert_rate, label: 'operating point' }],
    label: 'cost against share of traffic flagged',
  });

  const prChart = lineChart([
    { name: 'precision', points: curve.map((p) => [p.alert_rate, p.precision]), color: CHART_COLORS.precision },
    { name: 'recall', points: curve.map((p) => [p.alert_rate, p.recall]), color: CHART_COLORS.recall },
  ], {
    height: 300, yMin: 0, yMax: 1, xLabel: 'share of traffic flagged',
    xFormat: (v) => (v * 100).toFixed(2) + '%',
    yFormat: (v) => v.toFixed(1),
    markers: [{ x: d.committed_alert_rate }],
    label: 'precision and recall against share of traffic flagged',
  });

  wrap.append(h('div', { class: 'grid k2' },
    h('div', { class: 'card' },
      h('div', { class: 'hd' },
        h('h3', {}, 'Cost vs how much traffic you flag'),
        d.recomputed_curve
          ? h('span', { class: 'chip elevated' }, 'recomputed under a changed assumption')
          : null),
      h('div', { class: 'bd' }, costChart),
      h('div', { class: 'ft' },
        'Dashed line is where this detector actually operates ('
        + pct(d.committed_alert_rate) + ' of traffic). Plotted against alert '
        + 'rate rather than raw threshold: scores are bimodal, so a threshold '
        + 'axis crushes every interesting point into the first pixel.')),
    h('div', { class: 'card' },
      h('div', { class: 'hd' }, h('h3', {}, 'Precision and recall')),
      h('div', { class: 'bd' }, prChart),
      h('div', { class: 'ft' },
        'The trade the threshold buys. Precision is what an ops team feels; '
        + 'recall is what the loss ledger feels.'))));

  /* ------------------------------------------------- cost assumptions */
  wrap.append(costAssumptions(d));

  /* --------------------------------------------- the operating point */
  wrap.append(operatingPoint(d));

  /* ------------------------------------------------------- provenance */
  wrap.append(h('div', { class: 'card' },
    h('div', { class: 'hd' }, h('h3', {}, 'How this detector was made')),
    h('div', { class: 'bd' },
      h('dl', { class: 'kv' },
        h('dt', {}, 'Detects'), h('dd', {}, d.description),
        h('dt', {}, 'Loss it prevents'), h('dd', {}, d.loss_type),
        h('dt', {}, 'Fitted on'),
        h('dd', {}, int(d.n_train) + ' frozen embeddings ('
          + int(d.n_train_positive) + ' positive), '
          + d.embed_dim + ' dimensions'),
        h('dt', {}, 'Fit time'), h('dd', {}, num(d.train_seconds, 2) + ' s'),
        h('dt', {}, 'Threshold chosen on'),
        h('dd', {}, int((d.val_metrics || {}).positives) + ' validation positives'
          + (d.precision_floor ? ', precision floor ' + pct(d.precision_floor, 0) : '')),
        h('dt', {}, 'Trained at'), h('dd', { class: 'small' }, d.trained_at)),
      ((d.val_metrics || {}).positives || 0) < 50
        ? h('div', { class: 'note warn', style: { marginTop: '12px' } },
          'A threshold fitted to '
          + int((d.val_metrics || {}).positives)
          + ' validation positives is a noisy estimate, and the test precision '
          + 'that follows from it inherits that noise. Said here rather than '
          + 'discovered later.')
        : null)));

  return wrap;
}

/* ============================================== cost model, as a control */
function costAssumptions(d) {
  const c = d.cost_model;
  const fpMargin = h('input', {
    type: 'range', min: '0.02', max: '0.80', step: '0.01',
    value: c.fp_margin_frac,
  });
  const fnFixed = h('input', {
    type: 'range', min: '0', max: '500000', step: '10000',
    value: c.fn_fixed_paise,
  });
  const readout = h('div', { class: 'row', style: { marginTop: '6px' } });

  function sync() {
    clear(readout).append(
      h('span', { class: 'chip neutral mono' },
        'FP = ' + Math.round(Number(fpMargin.value) * 100) + '% of amount + ₹20'),
      h('span', { class: 'chip neutral mono' },
        'FN = 100% of amount + ' + inr(Number(fnFixed.value))));
  }
  sync();
  fpMargin.addEventListener('input', sync);
  fnFixed.addEventListener('input', sync);

  const apply = h('button', {
    class: 'btn', onclick: () => {
      location.hash = '#/detectors/' + d.name
        + '?cost_fp_margin=' + fpMargin.value
        + '&cost_fn_fixed_paise=' + fnFixed.value;
    },
  }, 'Redraw the curve');

  return h('div', { class: 'card' },
    h('div', { class: 'hd' },
      h('h3', {}, 'The cost model is an assumption, not a measurement'),
      h('div', { class: 'spacer' }),
      d.recomputed_curve
        ? h('button', {
          class: 'btn sm ghost',
          onclick: () => { location.hash = '#/detectors/' + d.name; },
        }, 'Reset to the stated assumption')
        : null),
    h('div', { class: 'bd' },
      h('p', { class: 'small muted' },
        'Nobody can hand you the true cost of a blocked good payment. What can '
        + 'be done honestly is state the assumption, put it in one place, make '
        + 'it a parameter, and show how far the recommendation moves when it '
        + 'changes. Drag either slider and the curve above is recomputed on the '
        + 'held-out window.'),
      h('div', { class: 'grid k2', style: { marginTop: '12px' } },
        h('div', { class: 'field' },
          h('label', {}, 'False positive — margin lost on a blocked good payment'),
          fpMargin,
          h('div', { class: 'hint' },
            'The loss is the contribution margin, not the sale price: the goods '
            + 'were not shipped. This figure excludes the customer who never '
            + 'comes back, which makes every FP number here an under-estimate.')),
        h('div', { class: 'field' },
          h('label', {}, 'False negative — fixed dispute-handling fee'),
          fnFixed,
          h('div', { class: 'hint' },
            'A placeholder. Verify Razorpay\'s current published dispute fee '
            + 'before quoting this as their number.'))),
      readout,
      h('div', { class: 'row', style: { marginTop: '12px' } }, apply)));
}

/* ================================================ the operating point */
function operatingPoint(d) {
  const slider = h('input', {
    type: 'range', min: '0', max: '1', step: '0.0005', value: d.threshold,
  });
  const readout = h('div', { class: 'grid k4', style: { marginTop: '12px' } });
  const box = h('div', {});
  let previewed = null;
  let timer = null;

  function skeleton() {
    add(clear(readout), Array.from({ length: 4 }, () =>
      h('div', { class: 'card stat' },
        h('div', { class: 'skeleton', style: { width: '55%' } }),
        h('div', { class: 'skeleton', style: { height: '22px', marginTop: '8px' } }))));
  }

  async function preview() {
    const t = Number(slider.value);
    let res;
    try {
      res = await api('/probes/' + encodeURIComponent(d.name) + '/threshold',
        { method: 'POST', body: { threshold: t, apply: false } });
    } catch (err) { toast('Preview failed', err.message, 'bad'); return; }
    previewed = res;
    const m = res.metrics;
    clear(readout).append(
      statCard('Precision', num(m.precision),
        int(m.tp) + ' true / ' + int(m.fp) + ' false'),
      statCard('Recall', num(m.recall), int(m.fn) + ' missed'),
      statCard('Alert rate', pct(m.alert_rate),
        int(m.tp + m.fp) + ' of ' + int(m.n) + ' payments'),
      statCard('Total cost', inr(m.total_cost_paise, { compact: true }),
        'vs ' + inr(m.do_nothing_cost_paise, { compact: true }) + ' doing nothing'));
  }

  slider.addEventListener('input', () => {
    clear(box).append(h('span', { class: 'chip accent mono' },
      'threshold ' + Number(slider.value).toFixed(4)));
    skeleton();
    clearTimeout(timer);
    timer = setTimeout(preview, 180);
  });

  clear(box).append(h('span', { class: 'chip accent mono' },
    'threshold ' + Number(d.threshold).toFixed(4)));
  preview();

  const applyBtn = h('button', {
    class: 'btn primary',
    onclick: async () => {
      const t = Number(slider.value);
      try {
        await api('/probes/' + encodeURIComponent(d.name) + '/threshold', {
          method: 'POST',
          body: {
            threshold: t, apply: true, analyst: APP.analyst,
            note: 'set from the detector page',
          },
        });
        await refreshBoot();
        toast('Operating point applied',
          d.name + ' now flags at ' + t.toFixed(4) + ' in the queue', 'good');
        route();
      } catch (err) { toast('Could not apply', err.message, 'bad'); }
    },
  }, 'Apply to the queue');

  const revertBtn = d.overridden ? h('button', {
    class: 'btn',
    onclick: async () => {
      try {
        await api('/probes/' + encodeURIComponent(d.name) + '/threshold',
          { method: 'DELETE' });
        await refreshBoot();
        toast('Reverted', 'Back to the committed threshold', 'good');
        route();
      } catch (err) { toast('Could not revert', err.message, 'bad'); }
    },
  }, 'Revert to committed') : null;

  return h('div', { class: 'card' },
    h('div', { class: 'hd' },
      h('h3', {}, 'Operating point'),
      d.overridden
        ? h('span', { class: 'chip accent' }, 'tuned by an analyst')
        : h('span', { class: 'chip neutral' }, 'as committed'),
      h('div', { class: 'spacer' }),
      box),
    h('div', { class: 'bd' },
      h('p', { class: 'small muted' },
        'Drag to see what a different threshold would do on the held-out '
        + 'window. Applying it changes what the review queue shows — it does '
        + 'not rewrite the committed metrics, so the published result keeps '
        + 'meaning what it meant.'),
      slider,
      h('div', { class: 'row tiny faint', style: { marginTop: '4px' } },
        h('span', {}, '0.0000 — flag everything'),
        h('div', { class: 'spacer' }),
        h('span', {}, '1.0000 — flag nothing')),
      readout,
      h('div', { class: 'row', style: { marginTop: '14px' } },
        applyBtn, revertBtn,
        h('div', { class: 'spacer' }),
        h('span', { class: 'muted tiny' },
          'committed: ' + num(d.committed_threshold, 4)))),
    h('div', { class: 'ft' },
      'Recomputed live on the held-out window — labelled as such because it is '
      + 'not the number in probe_report.json unless the slider is at the '
      + 'committed threshold.'));
}
