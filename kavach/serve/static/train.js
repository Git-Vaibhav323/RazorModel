/* Train a new detector, live.
   ===========================================================================
   The architecture's whole claim, made falsifiable: name a risk type this repo
   has never built a detector for, and get one in about a second, without
   retraining anything.

   Three ways to define a task, in descending order of how convincing they are
   to someone watching:

     Held-out risk type  refund_abuse / refund_incoming ship with no probe on
                         disk. Checkable by looking in artifacts/probes/.
     Paste labelled rows the few-shot case — hand the frozen encoder a handful
                         of examples and ask what else looks like them.
     Custom definition   a predicate over target columns only. A definition
                         written in terms of a *feature* is rejected rather
                         than silently accepted, because the resulting score
                         would be circular.

   The elapsed time is measured server-side and shown on screen rather than
   narrated, and results are kept per task name so navigating away and back
   never loses one that was already on display.
*/
'use strict';

const TRAIN_RESULTS = new Map();

async function viewTrain(mount) {
  mount.append(h('div', { class: 'page-head' },
    h('h1', {}, 'Train a new detector'),
    h('div', { class: 'lede' },
      'The encoder is frozen and was pretrained with no labels — it has never '
      + 'been told any of these categories exist. Everything that happens when '
      + 'you press the button is a logistic regression over embeddings that '
      + 'are already in memory: the same function, on the same splits, that '
      + 'fitted the shipped detectors.')));

  const state = {
    mode: 'held_out',
    task: (APP.boot.held_out_tasks[0] || {}).name,
    name: 'panel_defined_risk',
    query: "y_disputed == 1 and y_dispute_reason == 'fraudulent'",
    ids: '',
  };

  const formMount = h('div', {});
  const resultMount = h('div', {});

  const modeSeg = h('div', { class: 'seg' },
    [['held_out', 'Held-out risk type'],
      ['paste', 'Paste labelled rows'],
      ['query', 'Custom definition']].map(([v, label]) =>
      h('button', {
        class: state.mode === v ? 'on' : '',
        onclick: () => {
          state.mode = v;
          for (const b of modeSeg.children) b.classList.remove('on');
          modeSeg.children[['held_out', 'paste', 'query'].indexOf(v)]
            .classList.add('on');
          drawForm();
        },
      }, label)));

  mount.append(h('div', { class: 'card' },
    h('div', { class: 'hd' },
      h('h2', {}, 'Define the task'), h('div', { class: 'spacer' }), modeSeg),
    h('div', { class: 'bd' }, formMount)));
  mount.append(h('div', { style: { height: '14px' } }), resultMount);

  /* ------------------------------------------------------------- form */
  function drawForm() {
    clear(formMount);
    if (state.mode === 'held_out') drawHeldOut();
    else if (state.mode === 'paste') drawPaste();
    else drawQuery();
    formMount.append(trainButton());
  }

  function drawHeldOut() {
    const tasks = APP.boot.held_out_tasks || [];
    const sel = h('select', {
      onchange: (e) => { state.task = e.target.value; drawForm(); },
    }, tasks.map((t) => h('option', { value: t.name, selected: t.name === state.task },
      t.name + (t.has_probe ? '  (already deployed)' : ''))));

    const t = tasks.find((x) => x.name === state.task) || {};
    add(formMount,
      h('div', { class: 'field', style: { maxWidth: '340px' } },
        h('label', {}, 'Risk type'), sel),
      h('div', { class: 'note info', style: { marginTop: '12px' } },
        h('span', { class: 't' }, t.description || ''),
        'Loss: ' + (t.loss_type || '')),
      h('p', { class: 'small muted', style: { marginTop: '10px' } },
        'No probe for this ships on disk — check artifacts/probes/ and the '
        + 'HELD_OUT_TASKS block in kavach/probes/tasks.py. It was generated in '
        + 'the data and seen by the encoder during pretraining, unlabelled, '
        + 'like every other row.'),
      t.has_probe
        ? h('div', { class: 'note warn' },
          'A probe for this is already deployed. Retraining is still a real '
          + 'fit, but the honest version of this demo is a task with nothing '
          + 'on disk — remove it from the detectors page first.')
        : null);
  }

  function drawPaste() {
    const box = h('textarea', {
      placeholder: 'pay_ABC123…\npay_DEF456…', value: state.ids,
      style: { minHeight: '130px' },
      oninput: (e) => { state.ids = e.target.value; },
    });
    const nameInput = h('input', {
      type: 'text', value: state.name,
      oninput: (e) => { state.name = e.target.value; },
    });
    formMount.append(
      h('p', { class: 'small muted' },
        'Paste payment ids you consider risky, one per line. Everything else '
        + 'in the window is treated as a negative. This is the few-shot case: '
        + 'you are handing the frozen encoder a handful of examples and asking '
        + 'what else looks like them.'),
      h('div', { class: 'grid k2', style: { marginTop: '10px' } },
        h('div', { class: 'field' }, h('label', {}, 'Positive payment ids'), box),
        h('div', { class: 'col' },
          h('div', { class: 'field' }, h('label', {}, 'Task name'), nameInput),
          h('button', {
            class: 'btn',
            onclick: async () => {
              try {
                const r = await api('/queue?probe=any&scope=all&band=all&status=all'
                  + '&truth=refund_abuse&sort=recent&page_size=14');
                box.value = r.rows.map((x) => x.payment_id).join('\n');
                state.ids = box.value;
                toast('Example loaded', r.rows.length + ' real refund_abuse ids');
              } catch (err) { toast('Could not load the example', err.message, 'bad'); }
            },
          }, 'Load a pre-baked example'),
          h('div', { class: 'hint' },
            'The fallback path. If a paste goes wrong mid-demo this fills the '
            + 'box with real refund_abuse ids in one click.'))));
  }

  function drawQuery() {
    formMount.append(
      h('div', { class: 'grid k2' },
        h('div', { class: 'field' },
          h('label', {}, 'Task name'),
          h('input', {
            type: 'text', value: state.name,
            oninput: (e) => { state.name = e.target.value; },
          })),
        h('div', { class: 'field' },
          h('label', {}, 'Positive when'),
          h('input', {
            type: 'text', value: state.query, class: 'mono',
            oninput: (e) => { state.query = e.target.value; },
          }))),
      h('p', { class: 'small muted', style: { marginTop: '10px' } },
        'A pandas query over target (y_) columns only. Defining a label in '
        + 'terms of a feature is rejected rather than silently accepted — it '
        + 'would make the probe reproduce that feature and the resulting '
        + 'metrics would be a tautology.'),
      h('div', { class: 'row tight' },
        ["y_disputed == 1 and y_dispute_reason == 'fraudulent'",
          'y_refunded == 1 and y_refund_amount > 500000',
          "y_label == 'refund_abuse'"].map((q) =>
          h('button', {
            class: 'btn sm ghost mono', style: { fontSize: '11.5px' },
            onclick: () => { state.query = q; drawForm(); },
          }, q))));
  }

  function trainButton() {
    return h('div', { class: 'row', style: { marginTop: '16px' } },
      h('button', {
        class: 'btn primary', id: 'train-go',
        onclick: () => train(),
      }, '▶  Train the probe'),
      h('span', { class: 'muted small' },
        'the encoder is not touched — it does not even load'));
  }

  /* ------------------------------------------------------------ train */
  async function train() {
    const btn = $('#train-go');
    btn.disabled = true;
    clear(btn).append(h('span', { class: 'spin' }), ' fitting…');

    const body = { mode: state.mode, name: state.name, min_precision: 0 };
    if (state.mode === 'held_out') { body.task = state.task; body.name = state.task; }
    if (state.mode === 'paste') {
      body.payment_ids = state.ids.split(/[\s,]+/).map((s) => s.trim()).filter(Boolean);
    }
    if (state.mode === 'query') body.query = state.query;

    const started = performance.now();
    try {
      const res = await api('/tasks/train', { method: 'POST', body });
      res.wallSeconds = (performance.now() - started) / 1000;
      TRAIN_RESULTS.set(res.name, res);
      drawResults();
      toast('Trained in ' + res.elapsed_seconds.toFixed(2) + 's',
        res.name + ' · the encoder was not touched', 'good');
    } catch (err) {
      clear(resultMount).append(h('div', { class: 'card' },
        h('div', { class: 'bd' },
          h('div', { class: 'note bad' },
            h('span', { class: 't' }, 'That definition did not train'),
            err.message),
          h('p', { class: 'small muted', style: { marginTop: '10px' } },
            'Nothing is broken — this is the guard doing its job. Try the '
            + 'held-out risk type, or the pre-baked example in paste mode.'))));
    } finally {
      btn.disabled = false;
      clear(btn).append('▶  Train the probe');
    }
  }

  /* ---------------------------------------------------------- results */
  function drawResults() {
    clear(resultMount);
    const results = [...TRAIN_RESULTS.values()].reverse();
    if (!results.length) { resultMount.append(whatHappensCard()); return; }
    for (const r of results) resultMount.append(resultCard(r, drawResults));
  }

  drawForm();
  drawResults();
}

/** Shown before the first train, so the page explains the claim it is about
 *  to test rather than sitting empty under a button. */
function whatHappensCard() {
  const ds = APP.boot.dataset, enc = APP.boot.encoder;
  return h('div', { class: 'card' },
    h('div', { class: 'hd' }, h('h2', {}, 'What happens when you press it')),
    h('div', { class: 'bd' },
      h('div', { class: 'grid k4' },
        statCard('Not loaded', '0',
          'encoder forward passes — embeddings are already in memory'),
        statCard('Fitted over', int(ds.train) + ' × ' + enc.embed_dim,
          'the frozen embedding matrix'),
        statCard('Threshold from', int(ds.val),
          'validation rows, by minimising modelled cost'),
        statCard('Scored on', int(ds.test),
          'held-out rows, touched exactly once')),
      h('div', { class: 'sep' }),
      h('p', { class: 'small muted' },
        'The expensive part already happened: '
        + Math.round((enc.pretrain_seconds || 0) / 60) + ' minutes of '
        + 'masked-feature pretraining, once, with no labels. What is left for a '
        + 'new risk type is one LogisticRegression.fit over a matrix that is '
        + 'already resident — which is why it takes about a second and why the '
        + 'number on screen after you press the button is the whole argument.'),
      h('p', { class: 'small muted' },
        'The comparison worth holding in mind: the alternative architecture is '
        + 'one model per problem, each retrained from scratch when a new loss '
        + 'pattern appears. Model & data has the measured version of that '
        + 'trade-off, including where it goes against this design.')),
    h('div', { class: 'ft' },
      'Nothing here is pre-baked. Pick a definition above and the fit is real, '
      + 'on the same splits the shipped detectors used.'));
}

function resultCard(r, refresh) {
  const m = r.metrics || {};
  const deployed = (APP.boot.probes || []).some((p) => p.name === r.name);

  const headline = h('div', { class: 'note good' },
    h('span', { class: 't' },
      '⚡  Fitted and scored in ' + r.elapsed_seconds.toFixed(2) + ' seconds'),
    'The frozen encoder was not touched. ' + int(r.positives.train)
    + ' training positives over ' + int(APP.boot.dataset.train)
    + ' embeddings that were already in memory — '
    + num(r.fit_seconds, 2) + 's of that was the LogisticRegression.fit itself.');

  const thin = r.thin_test
    ? h('div', { class: 'note warn' },
      h('span', { class: 't' }, 'Fewer than 5 held-out positives'),
      'The ranking (ROC-AUC) is still meaningful; precision and recall are '
      + 'not. Shown anyway, labelled as such, rather than quietly omitted.')
    : null;

  const negativeSaving = m.net_saving_paise < 0
    ? h('div', { class: 'note bad' },
      h('span', { class: 't' }, 'This detector costs more than it saves')
      , 'At its chosen operating point the false positives outweigh the losses '
      + 'caught: ' + inr(m.net_saving_paise, { compact: true }) + ' against '
      + 'doing nothing. That is a real result about a hard task, and it is '
      + 'shown rather than buried — a detector that is not worth running is '
      + 'exactly what an honest evaluation is for.')
    : null;

  const surfaced = h('div', { class: 'tw' },
    h('table', { class: 'data compact' },
      h('thead', {}, h('tr', {},
        h('th', {}, 'Payment'), h('th', { class: 'num' }, 'Score'),
        h('th', { class: 'num' }, 'Amount'), h('th', {}, 'Method'),
        h('th', { class: 'num' }, 'Refund %'), h('th', { class: 'num' }, 'Cards/24h'),
        h('th', {}, 'Ground truth'))),
      h('tbody', {}, (r.surfaced || []).map((s) => h('tr', {
        class: 'rowlink', onclick: () => { location.hash = '#/case/' + s.payment_id; },
      },
        h('td', { class: 'mono' }, s.payment_id),
        h('td', { class: 'num mono' }, num(s.score, 4)),
        h('td', { class: 'num nums' }, inr(s.amount_paise)),
        h('td', {}, s.method),
        h('td', { class: 'num nums' }, pct(s.refund_ratio_30d, 0)),
        h('td', { class: 'num nums' }, int(s.distinct_cards_24h)),
        h('td', {}, s.hit
          ? h('span', { class: 'chip cleared' }, '✓ ' + s.truth)
          : truthChip(s.truth)))))));

  return h('div', { class: 'card' },
    h('div', { class: 'hd' },
      h('h2', {}, r.name),
      deployed ? h('span', { class: 'chip cleared' }, 'deployed') : null,
      h('div', { class: 'spacer' }),
      deployed
        ? h('button', {
          class: 'btn sm',
          onclick: async () => {
            try {
              await api('/tasks/' + encodeURIComponent(r.name), { method: 'DELETE' });
              await refreshBoot();
              toast('Removed from disk', r.name + ' is no longer in the queue');
              refresh();
            } catch (err) { toast('Could not remove', err.message, 'bad'); }
          },
        }, 'Remove from disk')
        : h('button', {
          class: 'btn sm primary',
          onclick: async () => {
            try {
              await api('/tasks/deploy', { method: 'POST', body: { name: r.name } });
              await refreshBoot();
              toast('Deployed', r.name + ' now produces alerts in the queue', 'good');
              refresh();
            } catch (err) { toast('Could not deploy', err.message, 'bad'); }
          },
        }, 'Deploy to the queue')),
    h('div', { class: 'bd col' },
      headline,
      r.note ? h('div', { class: 'note' }, r.note) : null,
      thin, negativeSaving,
      h('div', { class: 'grid k4' },
        statCard('ROC-AUC', num(m.roc_auc), 'how well the frozen encoder separates it'),
        statCard('PR-AUC', num(m.pr_auc),
          m.pr_auc_lift ? Math.round(m.pr_auc_lift) + '× a random ranker' : ''),
        statCard('Precision' + (r.thin_test ? ' (thin)' : ''), num(m.precision),
          int(m.tp) + ' true / ' + int(m.fp) + ' false'),
        statCard('Recall' + (r.thin_test ? ' (thin)' : ''), num(m.recall),
          int(m.fn) + ' missed')),
      h('p', { class: 'small muted' },
        'A random ranker scores PR-AUC ' + num(m.base_rate, 4)
        + ' here — the base rate — so ' + num(m.pr_auc) + ' is '
        + Math.round(m.pr_auc_lift || 0) + '× chance. ROC-AUC says how well the '
        + 'frozen encoder separates the class; precision says what one '
        + 'threshold does with that separation. Different questions, both shown.'),
      h('div', { class: 'grid k4' },
        statCard('Train positives', int(r.positives.train), 'used to fit'),
        statCard('Val positives', int(r.positives.val), 'used to pick the threshold'),
        statCard('Test positives', int(r.positives.test), 'held out, scored once'),
        statCard('Alert rate', pct(m.alert_rate),
          int(m.tp + m.fp) + ' of ' + int(m.n))),
      h('h3', { style: { marginTop: '6px' } }, 'What it surfaced in the held-out window'),
      surfaced,
      h('p', { class: 'faint tiny' },
        'Ground truth is shown so the result can be checked rather than taken '
        + 'on trust. Click any row to open the case.')),
    h('div', { class: 'ft' },
      'Same code path as the shipped detectors: kavach/probes/probe.py, '
      + 'threshold picked on validation, test touched exactly once. There is no '
      + 'special path for the live demo — which is the only reason the elapsed '
      + 'time above means anything.'));
}
