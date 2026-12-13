// Run from repository root. No network, device or transpiled files required.
const fs = require('node:fs');
const path = require('node:path').posix;
const ts = require('typescript');
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const base = 'e69ef21';
let time = 0;
const epoch = 1700000000000;
const clock = () => epoch + time;
class Clock extends Date {
  static now() {
    return clock();
  }
}

function modules(old) {
  const cache = new Map();
  function load(file) {
    if (!fs.existsSync(file + '.ts')) file += '/index';
    if (cache.has(file)) return cache.get(file);
    const code = old
      ? execFileSync('git', ['show', base + ':' + file + '.ts'], { encoding: 'utf8', maxBuffer: 8000000 })
      : fs.readFileSync(file + '.ts', 'utf8');
    const out = {};
    cache.set(file, out);
    const js = ts.transpileModule(code, {
      compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.CommonJS },
    }).outputText;
    new Function('exports', 'require', 'Date', 'fetch', js)(
      out,
      (id) => {
        if (id.startsWith('.')) return load(path.join(path.dirname(file), id));
        if (id === 'react')
          return {
            useState: (value) => [
              value,
              (v) => {
                load.card = v;
              },
            ],
            useCallback: (fn) => fn,
            useRef: (current) => ({ current }),
            useEffect: (fn) => fn(),
          };
        if (id === 'expo-constants') return { default: {}, AppOwnership: { Expo: 'expo' } };
        if (id === 'expo-file-system/legacy') return {};
        throw Error(id);
      },
      Clock,
      () => {
        throw Error('Network disabled');
      },
    );
    return out;
  }
  return load;
}

// Input is a sequence of [start ms, x, tool, duration, length]. Labels never enter the detector.
const warm = Array.from({ length: 8 }, (_, i) => [i * 375, 50 + i * 40]);
const edits = (t) => [
  [t, 330, 'eraser'],
  [t + 375, 330],
  [t + 750, 330, 'eraser'],
  [t + 1125, 330],
];
const scenarios = [
  ['正常心算', warm, 12000],
  ['离开一分钟', warm, 63000],
  ['停顿后一次纠错', [...warm, [6500, 330, 'eraser'], [6875, 330]], 12000],
  ['持续向右正常书写', [...warm, [4000, 400], [5500, 450], [7000, 500]], 12000],
  ['慢写长线', [...warm, [3000, 380, 'pen', 2000, 12]], 8500],
  ['连续涂改', [...warm, ...edits(3500)], 11000, 4875],
  ['同位置反复尝试', [...warm, [4000, 331], [5500, 332], [7000, 330]], 13000, 7250],
  ['明确在思考', [...warm, ...edits(3500)], 13500, null, [[3125, 'thinking']]],
  [
    '连续拒绝后再涂改',
    [...warm, ...edits(4000), ...edits(20000)],
    27000,
    null,
    [
      [500, 'dismiss'],
      [3500, 'dismiss'],
    ],
  ],
];

async function replay(load, old, [name, input, end, need, actions = []]) {
  time = 0;
  const { HandwritingPulseEngine } = load('src/engine');
  const engine = new HandwritingPulseEngine();
  const F = load('src/stalls/features'),
    D = load('src/stalls/detection'),
    R = load('src/capture/recorder');
  const limits = load('src/stalls/config').DEFAULT_THRESHOLDS;
  const f = F.createFeatures(),
    d = D.createDetector(),
    r = R.createRecorder(),
    shows = [];
  let visible = false,
    closed = -Infinity;
  function show(event) {
    if (!event || visible || time - closed < 12000) return;
    if (!old) assert(event.reason && event.confidence > 0 && !r.writer);
    visible = true;
    shows.push(time);
  }
  for (time = 0; time <= end; time += 125) {
    for (const [at, action] of actions)
      if (at === time) {
        engine.recordExplicitFeedback(action, clock());
        visible = false;
        closed = time;
      }
    for (const [start, x, tool = 'pen', duration = 250, len = 32] of input) {
      if (time < start || time > start + duration) continue;
      const down = time === start,
        px = x + (len * (time - start)) / duration;
      if (down) {
        if (visible && tool === 'pen') {
          visible = false;
          closed = time;
        }
        R.beginStroke(r, 1, tool);
      }
      R.appendPoint(r, px, 100, time);
      const rewrite = F.observeTouch(f, tool, down, px, 100, time, limits);
      const event = D.detect(d, f, rewrite, tool === 'pen' && !down, time, r.lastTimestamp, px, 100, limits);
      if (event) old ? show(event) : engine.suggestIntervention(event);
      if (time === start + duration) {
        r.writer = null;
        await engine.onStrokeComplete(r.strokes.at(-1));
      }
    }
    const ratio = F.speedRatioAt(f, time);
    const diag = {
      ...R.readDiagnostics(r, time),
      writing: r.writer !== null,
      pauseMs: F.pauseAt(f, time),
      rewritten: f.rewrittenAt >= 0 && time - f.rewrittenAt <= 3000,
      speedRatio: ratio === null ? null : Math.round(ratio * 100) / 100,
      cooldownMs: D.cooldownLeft(d, time, limits),
      lastStall: d.events.at(-1)?.type ?? null,
    };
    show(engine.processDiagnosticsTick(diag, limits, clock()).cognitiveStallEvent);
  }
  return shows;
}

(async () => {
  const before = modules(true),
    after = modules(false);
  const rows = [];
  for (const s of scenarios) {
    const a = await replay(before, true, s),
      b = await replay(after, false, s);
    rows.push({ name: s[0], need: s[3] ?? null, before: a, after: b });
  }
  // Counterfactual labels: the very same traces can have different intentions.
  const ambiguous = [
    { ...rows[0], name: '静止但确实卡住', need: 6000 },
    { ...rows[5], name: '主动整理字迹', need: null },
  ];
  console.table([...rows, ...ambiguous]);
  for (const key of ['before', 'after']) {
    let tp = 0,
      fp = 0,
      tn = 0,
      fn = 0,
      delay = [];
    for (const r of [...rows, ...ambiguous]) {
      if (r.need === null) {
        if (r[key].length) fp++;
        else tn++;
      } else {
        const hit = r[key].find((t) => t >= r.need);
        if (hit !== undefined) {
          tp++;
          delay.push(hit - r.need);
        } else fn++;
      }
    }
    console.log(key, {
      tp,
      fp,
      tn,
      fn,
      accuracy: (tp + tn) / (rows.length + ambiguous.length),
      recall: tp / (tp + fn),
      falsePositiveRate: fp / (fp + tn),
      delay,
    });
  }
  const { filterSafeHintText: safe } = after('src/hints/safety');
  assert.equal(safe('化简后可得 x=2，代回检查。', '2'), null);
  assert.equal(safe('先对照第2步的符号。', '2'), '先对照第2步的符号。');
  assert.equal(safe('代入后得到 $x = 2$。', '2'), null);
  assert.equal(safe('核对 $x = 2$。', 'x=2'), null);
  const { HandwritingPulseEngine } = after('src/engine');
  const engine = new HandwritingPulseEngine();
  engine.recordExplicitFeedback('thinking', clock());
  assert(engine.recordCompanionAnnotation('STUCK_CALCULATION', clock()).triggerEvent);
  // Exercise the actual hook with synchronous refs and an offline stub, no rendered UI.
  const hints = after('src/hints/useHints').useHints('test', {
    getSyntaxContextForHint: () => ({
      sealedFinalAnswer: '2',
      matchedStepIndex: 1,
      totalSteps: 3,
      pitfallWarning: '可得 x=2。',
    }),
    selectStyleForStall: () => 'algebra_check',
    beginHintObservation: () => {},
    recordExplicitFeedback: () => null,
    tryEdgeAdapterHint: async () => '核对条件。',
  });
  const request = { type: 'cognitive_stall', durationMs: 4000, reason: '停笔较久' };
  try {
    assert(hints.trigger(request, undefined, 0));
    assert(!after.card.text.includes('x=2'));
    assert.equal(after.card.stepTag, '第 2/3 步');
    assert.equal(after.card.reason, request.reason);
    assert(!hints.trigger(request));
    for (const level of [1, 2, 3]) {
      hints.advance();
      await Promise.resolve();
      assert.equal(after.card.level, level);
    }
    hints.dismissWithThinking();
    assert(!hints.trigger(request));
    assert(hints.trigger(request, undefined, 1, true));
  } finally {
    hints.dismissOnWriteStart();
  }
  const light = after('src/hints/useHints').useHints('sample', {
    getCognitiveState:()=>({matchedStepIndex:1}),
    getSyntaxContextForHint:()=>{throw Error('automatic nudge must not build formula context')},
  });
  try {
    assert(light.trigger({...request,origin:'automatic'}));
    assert.equal(after.card.nudge,true);
    assert.equal(after.card.stepTag,'第 2 步');
    light.dismissOnWriteStart();
    assert.equal(after.card,null);
  } finally {light.dismissOnWriteStart()}
  const { InterventionGate } = after('src/stalls/intervention');
  const gate = new InterventionGate();
  const limits = after('src/stalls/config').DEFAULT_THRESHOLDS;
  const state = engine.getCognitiveState();
  const profile = engine.exportPersistedProfile().fingerprint;
  function feed(t) {
    for (let i = 0; i < 3; i++) {
      const end = t + i * 1250;
      gate.observe(
        {
          id: i,
          points: [
            { x: 0, y: 0, t: end - 100 },
            { x: 20, y: 0, t: end },
          ],
        },
        false,
        end,
      );
    }
  }
  const decide = (now, pauseMs, fp = profile, writing = false) =>
    gate.decide({ pauseMs, writing }, limits, state, fp, 'socratic', now);
  feed(0);
  assert.equal(decide(6000, 3500, profile, true), null);
  assert.equal(decide(6000, 3500, { ...profile, sampleCount: 20, pauseLogMean: Math.log(5000) }), null);
  assert(decide(6000, 3500));
  assert.equal(decide(6125, 3625), null);
  feed(7000);
  assert.equal(decide(13000, 3500), null);
  gate.feedback('dismiss', 14000);
  gate.feedback('dismiss', 15000);
  feed(35000);
  assert.equal(decide(41000, 3500), null);
  gate.resetWindow();
  assert.equal(decide(50000, 4000), null);
  feed(330000);
  assert(decide(336000, 3500));
  const R = after('src/capture/recorder'),
    r = R.createRecorder();
  for (let i = 0; i < 3; i++) R.beginStroke(r, i);
  r.strokes.splice(1, 1);
  R.beginStroke(r, 4);
  assert.deepEqual(
    r.strokes.map((s) => s.id),
    [1, 3, 4],
  );
  for (const row of rows) {
    if (row.need === null) assert.deepEqual(row.after, [], row.name);
    else assert(row.after.length === 1 && row.after[0] >= row.need, row.name);
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
