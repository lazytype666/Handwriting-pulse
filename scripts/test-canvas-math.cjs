// Run actual gesture callbacks with synchronous UI/RN scheduling, without native drawing.
const ts = require('typescript');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
let gesture, transform;
const invoke = (fn, ...args) => fn(...args);
const noop = () => {};
const fakePaint = new Proxy({}, { get: () => noop });
const stubs = {
  react: {
    memo: (f) => f,
    forwardRef: (f) => f,
    useEffect: (f) => f(),
    useState: (f) => [f()],
    useRef: (current) => ({ current }),
    useImperativeHandle: (ref, f) => {
      ref.current = f();
    },
    useCallback: (f) => f,
  },
  'react/jsx-runtime': { jsx: noop, jsxs: noop },
  'react-native': { StyleSheet: { create: (s) => s } },
  'react-native-gesture-handler': {
    PointerType: { STYLUS: 1 },
    useManualGesture: (g) => (gesture = g),
    GestureStateManager: fakePaint,
  },
  'react-native-reanimated': {
    useSharedValue: (value) => ({ value }),
    useFrameCallback: noop,
    useDerivedValue: (f) => (transform = f),
  },
  'react-native-worklets': { scheduleOnRN: invoke, scheduleOnUI: invoke },
  '@shopify/react-native-skia': {
    PaintStyle: {},
    StrokeCap: {},
    StrokeJoin: {},
    Skia: {
      Paint: () => fakePaint,
      Color: noop,
      PathBuilder: { Make: () => fakePaint },
      PictureRecorder: () => ({ beginRecording: () => fakePaint, finishRecordingAsPicture: noop }),
    },
  },
};
function load(file) {
  const out = {};
  const src = fs.readFileSync(file, 'utf8');
  const js = ts.transpileModule(src, {
    fileName: file,
    compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX },
  }).outputText;
  new Function('exports', 'require', js)(out, (id) => stubs[id] ?? load(path.join(path.dirname(file), id + '.ts')));
  return out;
}
const { displaySegments } = load('src/utils/displayMath.ts');
const { parseFormulaNodes, latexToReadableMath } = load('src/utils/mathFormat.ts');
function kinds(text) {
  return displaySegments(text)
    .filter((s) => s.type !== 'text')
    .flatMap((s) => parseFormulaNodes(s.raw).map((n) => n.kind));
}
assert.deepEqual(kinds('题干：求极限。'), []);
assert.deepEqual(kinds('计算 \\frac{1}{2}，以及 $x^2$'), ['frac', 'sup']);
assert.deepEqual(kinds('\\\\frac{a}{b}'), ['frac']);
assert.deepEqual(kinds('\\[\\sqrt[3]{x}\\]'), ['sqrt']);
assert.equal(latexToReadableMath('$\\sqrt[3]{x}$'), '³√(x)');
assert.deepEqual(kinds('\\begin{bmatrix}1&2\\\\3&4\\end{bmatrix}'), ['matrix']);
assert.equal(kinds('∫_0^1 x^2 dx')[0], 'bigop');
assert.equal(kinds('求 \\lim_{x\\to 0} x')[0], 'bigop');
const { moveViewport, pinchAnchor, toPaper } = load('src/capture/viewport.ts');
const initial = { x: 0, y: 0, scale: 1 };
const anchor = pinchAnchor(initial, { x: 0, y: 0 }, { x: 100, y: 0 });
for (const [span, scale] of [
  [1, 0.5],
  [100, 1],
  [900, 4],
]) {
  const next = moveViewport(anchor, { x: 30 - span / 2, y: -20 }, { x: 30 + span / 2, y: -20 });
  assert.equal(next.scale, scale);
  assert.deepEqual(toPaper(next, { x: 30, y: -20 }), { x: 50, y: 0 });
}
const { InkCanvas } = load('src/capture/InkCanvas.tsx');
const { DEFAULT_THRESHOLDS } = load('src/stalls/config.ts');
const pt = (id, x, y) => ({ id, x, y });
const down = (a, ...rest) => gesture.onTouchesDown({ allTouches: [...rest, a], changedTouches: [a] });
const move = (...allTouches) => gesture.onTouchesMove({ allTouches, changedTouches: allTouches });
const up = (a, ...rest) => gesture.onTouchesUp({ allTouches: [...rest, a], changedTouches: [a] });
async function run(tool) {
  const ref = {};
  let history;
  InkCanvas(
    { tool, thresholds: DEFAULT_THRESHOLDS, onHistory: (h) => (history = h), onStall: noop, onDiagnostics: noop },
    ref,
  );
  const canvas = ref.current;
  const a = pt(1, 10, 20),
    b = pt(2, 50, 20),
    c = pt(1, 30, 40),
    d = pt(2, 110, 40);
  down(a);
  up(a);
  await canvas.undo();
  down(a);
  down(b, a);
  move(c, d);
  up(c, d);
  move(d);
  up(d);
  assert.deepEqual(transform(), [{ translateX: 10 }, { translateY: 0 }, { scale: 2 }]);
  assert.equal((await canvas.snapshot()).strokes.length, 0);
  assert(history.canRedo);
  await canvas.redo();
  down(c);
  move(pt(1, 50, 60));
  up(pt(1, 50, 60));
  const { strokes } = await canvas.snapshot();
  assert.equal(strokes.length, 2);
  assert.deepEqual(
    strokes[1].points.map((p) => [p.x, p.y]),
    [
      [10, 20],
      [20, 30],
      [20, 30],
    ],
  );
  down(a);
  move(c);
  down(b, c);
  up(c, b);
  up(b);
  assert.equal((await canvas.snapshot()).strokes.length, 2);
  const original = await canvas.snapshot();
  await canvas.clear();
  await canvas.restore(original);
  assert.deepEqual(await canvas.snapshot(), original);
  await canvas.undo();
  assert.equal((await canvas.snapshot()).strokes.length, 1);
  await canvas.redo();
  assert.deepEqual(await canvas.snapshot(), original);
  canvas.scrollPaper(640);
  const lower = await canvas.snapshot();
  assert.equal(lower.viewport.y, original.viewport.y - 640);
  assert.deepEqual(lower.strokes,original.strokes);
  await canvas.restore(lower);
  canvas.scrollPaper(-640);
  assert.deepEqual(await canvas.snapshot(), original);
  canvas.resetView();
  assert.deepEqual(transform(), [{ translateX: 0 }, { translateY: 0 }, { scale: 1 }]);
  await canvas.clear();
  assert.equal((await canvas.snapshot()).strokes.length, 0);
}
async function penAndPages() {
  const ref = {};
  InkCanvas(
    {
      tool: 'pen',
      penOnly: true,
      penWidth: 5,
      thresholds: DEFAULT_THRESHOLDS,
      onHistory: noop,
      onStall: noop,
      onDiagnostics: noop,
    },
    ref,
  );
  const a = pt(2, 40, 20),
    p = pt(1, 0, 0),
    end = pt(1, 80, 40);
  down(a);
  move(pt(2, 140, 120));
  up(a);
  assert.equal((await ref.current.snapshot()).strokes.length, 0);
  gesture.onTouchesDown({ allTouches: [p], changedTouches: [p], pointerType: 1 });
  down(a, p);
  move(end, a);
  up(a, end);
  assert.equal((await ref.current.snapshot(true)).strokes.length, 0);
  up(end);
  const saved = await ref.current.snapshot();
  assert.equal(saved.strokes.length, 1);
  assert.equal(saved.strokes[0].width, 5);
  assert.deepEqual(
    saved.strokes[0].points.map((p) => p.x),
    [0, 80, 80],
  );
  const disk = new Map();
  stubs['expo-file-system/legacy'] = {
    documentDirectory: 'mem://',
    getInfoAsync: async (key) => ({ exists: disk.has(key) }),
    readAsStringAsync: async (key) => disk.get(key),
    writeAsStringAsync: async (key, raw) => disk.set(key, raw),
  };
  const { DraftStore, blank } = load('src/drafts/storage.ts');
  const store = new DraftStore();
  assert.equal(await store.load(), null);
  const page = { ...blank(), ...saved, question: 'first', image: 'local.jpg' };
  const original = { pages: [page], index: 0, penOnly: true };
  await store.save(original);
  const book = { ...original, pages: [page, blank()], index: 1 };
  await store.save(book);
  assert.deepEqual(await new DraftStore().load(), book);
  disk.set('mem://penpulse-notebook-v1-0.json', '{"broken');
  assert.deepEqual(await new DraftStore().load(), original);
  disk.set('mem://penpulse-notebook-v1-1.json', '{}');
  await assert.rejects(new DraftStore().load());
  disk.clear();
  const hooks = stubs.react;
  hooks.useState = (x) => [typeof x === 'function' ? x() : x, noop];
  let stateChange;
  stubs['react-native'].AppState = {
    addEventListener: (_, fn) => {
      stateChange = fn;
      return { remove: noop };
    },
  };
  let active = page;
  const { useNotebook } = load('src/drafts/useNotebook.ts');
  const notebook = useNotebook(
    async () => active,
    async (p) => {
      active = p;
    },
  );
  await new Promise(setImmediate);
  notebook.changed();
  notebook.changed();
  await new Promise((resolve) => setTimeout(resolve, 1100));
  assert.equal(disk.size, 1);
  assert.deepEqual((await new DraftStore().load()).pages[0], page);
  notebook.togglePen();
  stateChange('background');
  await new Promise(setImmediate);
  assert.equal((await new DraftStore().load()).penOnly, true);
  await notebook.turn('continue');
  assert.equal(active.question, 'first');
  assert.equal(active.strokes.length, 0);
  await notebook.turn('add');
  assert.equal(active.question, '');
  active = { ...active, question: 'third' };
  await notebook.turn(0);
  assert.deepEqual(active, page);
  await notebook.turn(1);
  await notebook.turn('remove');
  assert.equal(active.question, 'third');
  const reopened = await new DraftStore().load();
  assert.equal(reopened.index, 1);
  assert.equal(reopened.pages.length, 2);
  assert.deepEqual(reopened.pages[0], page);
  stubs['expo-file-system/legacy'].writeAsStringAsync = async () => {
    throw Error('disk full');
  };
  await notebook.turn(0);
  assert.equal(active.question, 'third');
}
const nested = String.raw`\begin{aligned} A&=\begin{bmatrix}1&2\\3&4\end{bmatrix}\\ B&=\frac{1}{\sqrt[3]{x}}\end{aligned}`;
assert.deepEqual(kinds(nested), ['matrix']);
const aligned = parseFormulaNodes(nested)[0];
assert.equal(aligned.rows.length, 2);
assert.equal(aligned.rows[0][1].find((n) => n.kind === 'matrix').rows.length, 2);
assert.equal(aligned.rows[1][1].find((n) => n.kind === 'frac').den[0].degree[0].value, '3');
assert.deepEqual(kinds('\\overset{n}{=}\\vec{AB}'), ['stack', 'stack']);
assert.deepEqual(kinds('\\iiint\\limits_{D}'), ['bigop']);
assert.equal(parseFormulaNodes('\\begin{cases}x&x>0\\\\0&x\\le 0\\end{cases}')[0].rows.length, 2);
run('pen')
  .then(() => run('eraser'))
  .then(penAndPages)
  .then(() => console.log('Canvas, pen, notebook recovery and math checks passed'))
  .catch((e) => {
    console.error(e);
    process.exitCode = 1;
  });
