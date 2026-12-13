import { forwardRef, memo, useCallback, useEffect, useImperativeHandle, useRef, useState } from 'react';
import { StyleSheet } from 'react-native';
import {
  Canvas,
  Group,
  PaintStyle,
  Path,
  Picture,
  Skia,
  StrokeCap,
  StrokeJoin,
  type SkPath,
} from '@shopify/react-native-skia';
import { PointerType, GestureDetector, GestureStateManager, useManualGesture } from 'react-native-gesture-handler';
import { type Viewport, moveViewport, pinchAnchor, toPaper } from './viewport';
import { useDerivedValue, useFrameCallback, useSharedValue } from 'react-native-reanimated';
import { scheduleOnRN, scheduleOnUI } from 'react-native-worklets';
import { ERASER_WIDTH, REWRITE_WINDOW_MS, type InkTool, type StallEvent, type Thresholds } from '../stalls/config';
import { cooldownLeft, createDetector, detect } from '../stalls/detection';
import { createFeatures, observeTouch, pauseAt, speedRatioAt } from '../stalls/features';
import {
  appendPoint,
  beginStroke,
  copyStrokes,
  createRecorder,
  readDiagnostics,
  type Diagnostics,
  type Stroke,
} from './recorder';

export interface CanvasHistory {
  canUndo: boolean;
  canRedo: boolean;
}

export type Paper = { strokes: Stroke[]; stallEvents: StallEvent[]; viewport: Viewport };
export interface InkCanvasHandle {
  restore(page: Paper): Promise<void>;
  resetView(): void;
  scrollPaper(distance: number): void;
  snapshot(completedOnly?: boolean): Promise<Paper>;
  undo(): Promise<void>;
  redo(): Promise<void>;
  clear(): Promise<void>;
}

interface SavedPathItem {
  path: SkPath;
  tool: InkTool;
  width: number;
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  strokeId: number;
}

type HistoryOp =
  | { kind: 'draw'; item: SavedPathItem; stroke: Stroke }
  | { kind: 'scribble_erase'; removed: Array<{ item: SavedPathItem; stroke: Stroke }> };

interface InkCanvasProps {
  tool: InkTool;
  penOnly?: boolean;
  penWidth?: number;
  eraserWidth?: number;
  scribbleEraseEnabled?: boolean;
  thresholds: Thresholds;
  onNavigate?: (scale: number) => void;
  onStall: (event: StallEvent) => void;
  onDiagnostics: (diagnostics: Diagnostics) => void;
  onStrokeStart?: (tool: InkTool) => void;
  onStrokeComplete?: (stroke: Stroke) => void;
  onStrokeUndo?: (stroke: Stroke) => void;
  onScribbleErase?: (erasedCount: number) => void;
  onHistory: (history: CanvasHistory) => void;
}

const DEFAULT_PEN_WIDTH = 2.4;
const INK = '#23352f';
const PAPER = '#ffffff';
const REPORT_INTERVAL_MS = 125;

function makePaint(color: string, width: number) {
  const paint = Skia.Paint();
  paint.setColor(Skia.Color(color));
  paint.setStyle(PaintStyle.Stroke);
  paint.setStrokeWidth(width);
  paint.setStrokeCap(StrokeCap.Round);
  paint.setStrokeJoin(StrokeJoin.Round);
  paint.setAntiAlias(true);
  return paint;
}

function makeGeometry() {
  const picture = Skia.PictureRecorder();
  picture.beginRecording();
  return {
    picture,
    blank: picture.finishRecordingAsPicture(),
    builder: Skia.PathBuilder.Make(),
    empty: Skia.PathBuilder.Make().build(),
    pen: makePaint(INK, DEFAULT_PEN_WIDTH),
    eraser: makePaint(PAPER, ERASER_WIDTH),
  };
}

function cloneStrokeWorklet(s: Stroke): Stroke {
  'worklet';
  const pts: Stroke['points'] = [];
  for (let i = 0; i < s.points.length; i++) {
    const pt = s.points[i];
    pts.push({ x: pt.x, y: pt.y, t: pt.t });
  }
  return { id: s.id, width: s.width, ...(s.tool ? { tool: s.tool } : {}), points: pts };
}

/**
 * 在 UI 线程判定刚抬笔的一画是否为“来回涂抹划掉”快捷擦除手势。
 * 规则严格区分正常数学符号（m/w/8/∞/∫）与密集来回涂抹：
 * 要求：点数 >= 12，跨度 >= 22px，且满足（折返 >= 4 且 弧长/对角线 >= 2.7）或（折返 >= 3 且 弧长/对角线 >= 3.5）。
 */
function detectScribbleWorklet(pts: Array<{ x: number; y: number }>): {
  isScribble: boolean;
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
} {
  'worklet';
  const n = pts.length;
  if (n < 12) {
    return { isScribble: false, minX: 0, minY: 0, maxX: 0, maxY: 0 };
  }
  let minX = pts[0].x;
  let maxX = pts[0].x;
  let minY = pts[0].y;
  let maxY = pts[0].y;
  for (let i = 1; i < n; i++) {
    const p = pts[i];
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const dxBox = maxX - minX;
  const dyBox = maxY - minY;
  const diag = Math.sqrt(dxBox * dxBox + dyBox * dyBox);
  if (diag < 22) {
    return { isScribble: false, minX, minY, maxX, maxY };
  }

  // 降采样过滤微抖动，保留间距 >= 5.5px 的有效拐点
  const sampledX: number[] = [pts[0].x];
  const sampledY: number[] = [pts[0].y];
  let pathLen = 0;
  let prevX = pts[0].x;
  let prevY = pts[0].y;
  for (let i = 1; i < n; i++) {
    const sx = pts[i].x - prevX;
    const sy = pts[i].y - prevY;
    const dist = Math.sqrt(sx * sx + sy * sy);
    if (dist >= 5.5) {
      pathLen += dist;
      sampledX.push(pts[i].x);
      sampledY.push(pts[i].y);
      prevX = pts[i].x;
      prevY = pts[i].y;
    }
  }

  const m = sampledX.length;
  if (m < 6) {
    return { isScribble: false, minX, minY, maxX, maxY };
  }

  let reversals = 0;
  let lastVx = sampledX[1] - sampledX[0];
  let lastVy = sampledY[1] - sampledY[0];
  let lastLen = Math.sqrt(lastVx * lastVx + lastVy * lastVy);

  for (let i = 2; i < m; i++) {
    const vx = sampledX[i] - sampledX[i - 1];
    const vy = sampledY[i] - sampledY[i - 1];
    const vLen = Math.sqrt(vx * vx + vy * vy);
    if (vLen < 1 || lastLen < 1) continue;
    const cos = (vx * lastVx + vy * lastVy) / (vLen * lastLen);
    if (cos < -0.42) {
      reversals += 1;
      lastVx = vx;
      lastVy = vy;
      lastLen = vLen;
    } else if (cos > 0.35) {
      // 同方向顺延，合并方向向量减少圆弧误判
      lastVx += vx;
      lastVy += vy;
      lastLen = Math.sqrt(lastVx * lastVx + lastVy * lastVy);
    } else {
      lastVx = vx;
      lastVy = vy;
      lastLen = vLen;
    }
  }

  const density = pathLen / Math.max(1, diag);
  const isScribble =
    (reversals >= 4 && density >= 2.7) || (reversals >= 3 && density >= 3.5);
  return { isScribble, minX, minY, maxX, maxY };
}

export const InkCanvas = memo(
  forwardRef<InkCanvasHandle, InkCanvasProps>(function InkCanvas(
    {
      tool,
      penOnly = false,
      penWidth = DEFAULT_PEN_WIDTH,
      eraserWidth = ERASER_WIDTH,
      scribbleEraseEnabled = true,
      thresholds,
      onDiagnostics,
      onStall,
      onNavigate,
      onStrokeStart,
      onStrokeComplete,
      onStrokeUndo,
      onScribbleErase,
      onHistory,
    },
    ref,
  ) {
    const view = useSharedValue({ x: 0, y: 0, scale: 1 });
    const transform = useDerivedValue(() => [
      { translateX: view.value.x }, { translateY: view.value.y }, { scale: view.value.scale },
    ]);
    const anchor = useSharedValue<ReturnType<typeof pinchAnchor> | null>(null);
    const stylus = useSharedValue<number | null>(null);
    const lastPen = useSharedValue(-Infinity);
    const navigating = useSharedValue(false);
    const pending = useSharedValue<{ id: number; x: number; y: number; time: number } | null>(null);
    const recorder = useSharedValue(createRecorder());
    const features = useSharedValue(createFeatures());
    const detector = useSharedValue(createDetector());
    const chosen = useSharedValue(tool);
    const chosenPenWidth = useSharedValue(penWidth);
    const chosenEraserWidth = useSharedValue(eraserWidth);
    const scribbleEnabled = useSharedValue(scribbleEraseEnabled);
    const limits = useSharedValue(thresholds);
    const activeTool = useSharedValue<InkTool>('pen');
    const activeWidth = useSharedValue<number>(penWidth);
    const activeLocalPts = useSharedValue<Array<{ x: number; y: number }>>([]);

    useEffect(() => {
      chosen.value = tool;
    }, [chosen, tool]);
    useEffect(() => {
      chosenPenWidth.value = penWidth;
    }, [chosenPenWidth, penWidth]);
    useEffect(() => {
      chosenEraserWidth.value = eraserWidth;
    }, [chosenEraserWidth, eraserWidth]);
    useEffect(() => {
      scribbleEnabled.value = scribbleEraseEnabled;
    }, [scribbleEnabled, scribbleEraseEnabled]);
    useEffect(() => {
      limits.value = thresholds;
    }, [limits, thresholds]);

    const callbacksRef = useRef({
      onDiagnostics,
      onStall,
      onNavigate,
      onStrokeStart,
      onStrokeComplete,
      onStrokeUndo,
      onScribbleErase,
      onHistory,
    });
    callbacksRef.current = {
      onDiagnostics,
      onStall,
      onNavigate,
      onStrokeStart,
      onStrokeComplete,
      onStrokeUndo,
      onScribbleErase,
      onHistory,
    };

    const emitNavigation = useCallback((scale: number) => callbacksRef.current.onNavigate?.(scale), []);
    const emitDiagnostics = useCallback((diag: Diagnostics) => {
      callbacksRef.current.onDiagnostics(diag);
    }, []);
    const emitStall = useCallback((event: StallEvent) => {
      callbacksRef.current.onStall(event);
    }, []);
    const emitStrokeStart = useCallback((startedTool: InkTool) => {
      callbacksRef.current.onStrokeStart?.(startedTool);
    }, []);
    const emitStrokeComplete = useCallback((stroke: Stroke) => {
      callbacksRef.current.onStrokeComplete?.(stroke);
    }, []);
    const emitStrokeUndo = useCallback((stroke: Stroke) => {
      callbacksRef.current.onStrokeUndo?.(stroke);
    }, []);
    const emitScribbleErase = useCallback((count: number) => {
      callbacksRef.current.onScribbleErase?.(count);
    }, []);
    const emitHistory = useCallback((nextHistory: CanvasHistory) => {
      callbacksRef.current.onHistory(nextHistory);
    }, []);

    const [geometry] = useState(makeGeometry);
    const paths = useSharedValue<SavedPathItem[]>([]);
    const undoStack = useSharedValue<HistoryOp[]>([]);
    const redoStack = useSharedValue<HistoryOp[]>([]);
    const finished = useSharedValue(geometry.blank);
    const livePen = useSharedValue(geometry.empty);
    const liveEraser = useSharedValue(geometry.empty);
    const dirty = useSharedValue(false);
    const lastReportAt = useSharedValue(0);

    const refreshPicture = () => {
      'worklet';
      const target = geometry.picture.beginRecording();
      const savedList = paths.value;
      for (let i = 0; i < savedList.length; i++) {
        const saved = savedList[i];
        const paint = saved.tool === 'eraser' ? geometry.eraser : geometry.pen;
        paint.setStrokeWidth(saved.width);
        target.drawPath(saved.path, paint);
      }
      finished.value = geometry.picture.finishRecordingAsPicture();
    };

    const reportHistory = () => {
      'worklet';
      scheduleOnRN(emitHistory, {
        canUndo: undoStack.value.length > 0,
        canRedo: redoStack.value.length > 0,
      });
    };

    const finishStroke = () => {
      'worklet';
      if (recorder.value.writer === null) return;
      recorder.value.writer = null;
      redoStack.value = [];
      const builtPath = geometry.builder.build();
      const curLocalPts = activeLocalPts.value;
      activeLocalPts.value = [];
      geometry.builder.reset();
      livePen.value = geometry.empty;
      liveEraser.value = geometry.empty;
      dirty.value = false;

      const latestStroke =
        recorder.value.strokes.length > 0
          ? recorder.value.strokes[recorder.value.strokes.length - 1]
          : null;

      // 1. 画笔涂写快捷擦除：检测到密集来回涂抹且覆盖到已有笔迹时，自动擦除对应笔迹（支持撤销恢复）
      if (
        activeTool.value === 'pen' &&
        scribbleEnabled.value &&
        latestStroke &&
        paths.value.length > 0
      ) {
        const check = detectScribbleWorklet(curLocalPts);
        if (check.isScribble) {
          const pad = 6;
          const sMinX = check.minX - pad;
          const sMaxX = check.maxX + pad;
          const sMinY = check.minY - pad;
          const sMaxY = check.maxY + pad;

          const curPaths = paths.value;
          const keepPaths: SavedPathItem[] = [];
          const removedIds: number[] = [];
          const removedItems: SavedPathItem[] = [];

          for (let i = 0; i < curPaths.length; i++) {
            const p = curPaths[i];
            const overlaps =
              p.tool === 'pen' &&
              !(p.maxX < sMinX || p.minX > sMaxX || p.maxY < sMinY || p.minY > sMaxY);
            if (overlaps) {
              removedIds.push(p.strokeId);
              removedItems.push(p);
            } else {
              keepPaths.push(p);
            }
          }

          if (removedItems.length > 0) {
            // 移除作为涂抹手势本身的那一笔
            recorder.value.strokes.pop();

            // 从 recorder 中移除被涂掉的笔迹并配对保存供撤销恢复
            const removedPairs: Array<{ item: SavedPathItem; stroke: Stroke }> = [];
            const nextStrokes: Stroke[] = [];
            for (let i = 0; i < recorder.value.strokes.length; i++) {
              const st = recorder.value.strokes[i];
              let hitIdx = -1;
              for (let k = 0; k < removedIds.length; k++) {
                if (removedIds[k] === st.id) {
                  hitIdx = k;
                  break;
                }
              }
              if (hitIdx >= 0) {
                const cloned = cloneStrokeWorklet(st);
                removedPairs.push({ item: removedItems[hitIdx], stroke: cloned });
                scheduleOnRN(emitStrokeUndo, cloneStrokeWorklet(st));
              } else {
                nextStrokes.push(st);
              }
            }
            recorder.value.strokes = nextStrokes;
            paths.value = keepPaths;
            const nextUndo = undoStack.value.slice();
            nextUndo.push({ kind: 'scribble_erase', removed: removedPairs });
            undoStack.value = nextUndo;
            features.value.rewrittenAt = performance.now();
            refreshPicture();
            reportHistory();
            scheduleOnRN(emitScribbleErase, removedPairs.length);
            return;
          }
        }
      }

      // 2. 常规落笔/橡皮记录
      let minX = 0;
      let maxX = 0;
      let minY = 0;
      let maxY = 0;
      if (curLocalPts.length > 0) {
        minX = maxX = curLocalPts[0].x;
        minY = maxY = curLocalPts[0].y;
        for (let i = 1; i < curLocalPts.length; i++) {
          const p = curLocalPts[i];
          if (p.x < minX) minX = p.x;
          if (p.x > maxX) maxX = p.x;
          if (p.y < minY) minY = p.y;
          if (p.y > maxY) maxY = p.y;
        }
      }

      const strokeId = latestStroke ? latestStroke.id : -1;
      const savedItem: SavedPathItem = {
        path: builtPath,
        tool: activeTool.value,
        width: activeWidth.value,
        minX,
        minY,
        maxX,
        maxY,
        strokeId,
      };
      const nextPaths = paths.value.slice();
      nextPaths.push(savedItem);
      paths.value = nextPaths;

      if (latestStroke && latestStroke.points.length > 0) {
        const cloned = cloneStrokeWorklet(latestStroke);
        const nextUndo = undoStack.value.slice();
        nextUndo.push({ kind: 'draw', item: savedItem, stroke: cloned });
        undoStack.value = nextUndo;
        scheduleOnRN(emitStrokeComplete, cloneStrokeWorklet(latestStroke));
      }
      refreshPicture();
      reportHistory();
    };

    useImperativeHandle(
      ref,
      () => ({
        restore: (page: Paper) => new Promise<void>((resolve, reject) => {
          scheduleOnUI(() => {
            'worklet';
            try {
              const next = createRecorder();
              const saved: SavedPathItem[] = [];
              const history: HistoryOp[] = [];
              for (const source of page.strokes) {
                const stroke = cloneStrokeWorklet(source);
                const first = stroke.points[0];
                if (!first) continue;
                geometry.builder.reset();
                geometry.builder.moveTo(first.x, first.y);
                let minX = first.x, maxX = first.x, minY = first.y, maxY = first.y;
                for (const p of stroke.points) {
                  geometry.builder.lineTo(p.x, p.y);
                  minX = Math.min(minX,p.x); maxX = Math.max(maxX,p.x);
                  minY = Math.min(minY,p.y); maxY = Math.max(maxY,p.y);
                  next.lastTimestamp = Math.max(next.lastTimestamp,p.t);
                }
                const item: SavedPathItem = {
                  path: geometry.builder.build(), strokeId: stroke.id, tool: stroke.tool ?? 'pen',
                  width: stroke.width ?? (stroke.tool ? ERASER_WIDTH : DEFAULT_PEN_WIDTH),
                  minX, maxX, minY, maxY,
                };
                saved.push(item);
                history.push({kind:'draw',item,stroke});
                next.strokes.push(stroke);
                next.nextId = Math.max(next.nextId, stroke.id + 1);
              }
              geometry.builder.reset();
              paths.value = saved;
              recorder.value = next;
              features.value = createFeatures();
              const fresh = createDetector();
              fresh.events = page.stallEvents.slice();
              detector.value = fresh;
              undoStack.value = history;
              redoStack.value = [];
              view.value = {...page.viewport};
              pending.value = null;
              stylus.value = null;
              navigating.value = false;
              anchor.value = null;
              activeLocalPts.value = [];
              dirty.value = false;
              livePen.value = geometry.empty;
              liveEraser.value = geometry.empty;
              refreshPicture();
              reportHistory();
              scheduleOnRN(resolve);
            } catch {
              scheduleOnRN(reject, '无法恢复画布');
            }
          });
        }),
        scrollPaper: (distance: number) => {
          scheduleOnUI(() => {
            'worklet';
            if (recorder.value.writer !== null || navigating.value || pending.value) return;
            view.value = {...view.value, y: view.value.y - distance};
            features.value = createFeatures();
            recorder.value.recent = [];
            scheduleOnRN(emitNavigation, view.value.scale);
          });
        },
        resetView: () => { view.value = { x: 0, y: 0, scale: 1 }; },
        snapshot: (completedOnly = false) =>
          new Promise<Paper>((resolve, reject) => {
            try {
              scheduleOnUI(() => {
                'worklet';
                const strokes = copyStrokes(recorder.value);
                if (completedOnly && recorder.value.writer !== null) strokes.pop();
                scheduleOnRN(resolve, {
                  viewport: {...view.value},
                  strokes,
                  stallEvents: detector.value.events.map((e) => ({
                    id: e.id,
                    origin: 'candidate' as const,
                    type: e.type,
                    startedAt: e.startedAt,
                    x: e.x,
                    y: e.y,
                    durationMs: e.durationMs,
                  })),
                });
              });
            } catch (err) {
              reject(err);
            }
          }),
        undo: () => {
          scheduleOnUI(() => {
            'worklet';
            finishStroke();
            const curUndo = undoStack.value;
            const op = curUndo[curUndo.length - 1];
            if (!op) {
              reportHistory();
              return;
            }
            undoStack.value = curUndo.slice(0, -1);
            const nextRedo = redoStack.value.slice();
            nextRedo.push(op);
            redoStack.value = nextRedo;

            if (op.kind === 'draw') {
              const nextPaths: SavedPathItem[] = [];
              let removedOne = false;
              for (let i = paths.value.length - 1; i >= 0; i--) {
                const it = paths.value[i];
                if (!removedOne && it.strokeId === op.item.strokeId) {
                  removedOne = true;
                  continue;
                }
                nextPaths.unshift(it);
              }
              paths.value = nextPaths;

              const nextStrokes: Stroke[] = [];
              let removedStroke = false;
              for (let i = recorder.value.strokes.length - 1; i >= 0; i--) {
                const st = recorder.value.strokes[i];
                if (!removedStroke && st.id === op.stroke.id) {
                  removedStroke = true;
                  continue;
                }
                nextStrokes.unshift(st);
              }
              recorder.value.strokes = nextStrokes;
              if (op.stroke.tool === 'eraser') {
                features.value.eraseAt = -1;
                features.value.erasePath = [];
              }
              scheduleOnRN(emitStrokeUndo, cloneStrokeWorklet(op.stroke));
            } else {
              // 撤销涂写擦除：把被擦除的笔迹原样恢复回画布与引擎
              const nextPaths = paths.value.slice();
              const nextStrokes = recorder.value.strokes.slice();
              for (let i = 0; i < op.removed.length; i++) {
                const pair = op.removed[i];
                nextPaths.push(pair.item);
                nextStrokes.push(cloneStrokeWorklet(pair.stroke));
                scheduleOnRN(emitStrokeComplete, cloneStrokeWorklet(pair.stroke));
              }
              paths.value = nextPaths;
              recorder.value.strokes = nextStrokes;
            }

            refreshPicture();
            reportHistory();
          });
          return Promise.resolve();
        },
        redo: () => {
          scheduleOnUI(() => {
            'worklet';
            const curRedo = redoStack.value;
            const op = curRedo[curRedo.length - 1];
            if (!op) {
              reportHistory();
              return;
            }
            redoStack.value = curRedo.slice(0, -1);
            finishStroke();
            const nextUndo = undoStack.value.slice();
            nextUndo.push(op);
            undoStack.value = nextUndo;

            if (op.kind === 'draw') {
              const restored = cloneStrokeWorklet(op.stroke);
              recorder.value.strokes.push(restored);
              const nextPaths = paths.value.slice();
              nextPaths.push(op.item);
              paths.value = nextPaths;
              scheduleOnRN(emitStrokeComplete, cloneStrokeWorklet(op.stroke));
            } else {
              // 重做涂写擦除：再次移除该批笔迹
              const dropIds: number[] = [];
              for (let i = 0; i < op.removed.length; i++) {
                dropIds.push(op.removed[i].stroke.id);
                scheduleOnRN(emitStrokeUndo, cloneStrokeWorklet(op.removed[i].stroke));
              }
              paths.value = paths.value.filter((p) => !dropIds.includes(p.strokeId));
              recorder.value.strokes = recorder.value.strokes.filter(
                (st) => !dropIds.includes(st.id),
              );
            }

            refreshPicture();
            reportHistory();
          });
          return Promise.resolve();
        },
        clear: () => {
          scheduleOnUI(() => {
            'worklet';
            view.value = { x: 0, y: 0, scale: 1 };
            pending.value = null;
            recorder.value = createRecorder();
            features.value = createFeatures();
            paths.value = [];
            undoStack.value = [];
            redoStack.value = [];
            activeLocalPts.value = [];
            const d = detector.value;
            d.lastAt = -1;
            d.slowSince = -1;
            d.slowTriggered = false;
            geometry.builder.reset();
            livePen.value = geometry.empty;
            liveEraser.value = geometry.empty;
            dirty.value = false;
            refreshPicture();
            scheduleOnRN(emitDiagnostics, {
              rate: 0,
              delta: null,
              pauseMs: 0,
              rewritten: false,
              speedRatio: null,
              cooldownMs: 0,
              lastStall: d.events.length ? d.events[d.events.length - 1].type : null,
            });
            reportHistory();
          });
          return Promise.resolve();
        },
      }),
      [emitDiagnostics, emitHistory, emitScribbleErase, emitStrokeComplete, emitStrokeUndo],
    );

    const sample = (
      down: boolean,
      screenX: number,
      screenY: number,
      now: number,
    ) => {
      'worklet';
      const { x, y } = toPaper(view.value, { x: screenX, y: screenY });
      const state = recorder.value;
      const f = features.value;
      const currentTool = activeTool.value;
      const moved = !down && (f.lastX !== x || f.lastY !== y);
      appendPoint(state, x, y, now);
      activeLocalPts.value.push({ x, y });
      const rewrite = observeTouch(f, currentTool, down, x, y, now, limits.value);
      const event = detect(
        detector.value,
        f,
        rewrite,
        currentTool === 'pen' && moved,
        now,
        state.lastTimestamp,
        x,
        y,
        limits.value,
      );
      if (event) scheduleOnRN(emitStall, event);
      if (down) geometry.builder.moveTo(x, y);
      geometry.builder.lineTo(x, y);
      dirty.value = true;
    };

    // Wait for movement or release before committing a first finger as ink.
    const startInk = () => {
      'worklet';
      const first = pending.value;
      if (!first) return;
      pending.value = null;
      const t = chosen.value;
      activeTool.value = t;
      activeWidth.value = t === 'eraser' ? chosenEraserWidth.value : chosenPenWidth.value;
      activeLocalPts.value = [];
      beginStroke(recorder.value, first.id, t);
      const strokes = recorder.value.strokes;
      strokes[strokes.length - 1].width = activeWidth.value;
      scheduleOnRN(emitStrokeStart, t);
      sample(true, first.x, first.y, first.time);
    };

    const cancelInk = () => {
      'worklet';
      pending.value = null;
      if (recorder.value.writer === null) return;
      recorder.value.strokes.pop();
      recorder.value.writer = null;
      activeLocalPts.value = [];
      geometry.builder.reset();
      livePen.value = geometry.empty;
      liveEraser.value = geometry.empty;
      dirty.value = false;
      features.value = createFeatures();
    };

    const gesture = useManualGesture({
      shouldCancelWhenOutside: false,
      onTouchesDown: (event) => {
        'worklet';
        const touches = event.allTouches;
        if (stylus.value !== null) return;
        const first = event.changedTouches[0];
        if (first && event.pointerType === PointerType.STYLUS) {
          cancelInk();
          navigating.value = false;
          anchor.value = null;
          stylus.value = first.id;
          pending.value = { id: first.id, x: first.x, y: first.y, time: performance.now() };
          startInk();
          GestureStateManager.activate(event.handlerTag);
          return;
        }
        if (performance.now() - lastPen.value < 350) return;
        if (touches.length >= 2) {
          cancelInk();
          navigating.value = true;
          anchor.value = pinchAnchor(view.value, touches[0], touches[1]);
        } else if (penOnly) {
          return;
        } else if (!navigating.value && event.changedTouches.length) {
          const { id, x, y } = event.changedTouches[0];
          pending.value = { id, x, y, time: performance.now() };
        }
        GestureStateManager.activate(event.handlerTag);
      },
      onTouchesMove: (event) => {
        'worklet';
        const touches = event.allTouches;
        if (navigating.value) {
          if (touches.length === 2 && anchor.value) {
            view.value = moveViewport(anchor.value, touches[0], touches[1]);
          }
          return;
        }
        for (const touch of event.changedTouches) {
          const first = pending.value;
          if (first && touch.id === first.id && Math.hypot(touch.x-first.x, touch.y-first.y) >= 2) startInk();
          if (touch.id === recorder.value.writer) sample(false, touch.x, touch.y, performance.now());
        }
      },
      onTouchesUp: (event) => {
        'worklet';
        if (stylus.value !== null) {
          if (!event.changedTouches.some(t => t.id === stylus.value)) return;
          stylus.value = null;
          lastPen.value = performance.now();
        }
        if (navigating.value) {
          const remaining = event.allTouches.filter(t => !event.changedTouches.some(up => up.id === t.id));
          if (remaining.length >= 2) anchor.value = pinchAnchor(view.value, remaining[0], remaining[1]);
          if (remaining.length) return;
          // Navigation is neither a pause in derivation nor a rewrite.
          features.value = createFeatures();
          recorder.value.recent = [];
          detector.value.slowSince = -1;
          detector.value.slowTriggered = false;
          scheduleOnRN(emitNavigation, view.value.scale);
        } else {
          for (const touch of event.changedTouches) {
            if (pending.value?.id === touch.id) startInk();
            if (touch.id === recorder.value.writer) {
              sample(false, touch.x, touch.y, performance.now());
              finishStroke();
            }
          }
        }
        navigating.value = false;
        anchor.value = null;
        GestureStateManager.deactivate(event.handlerTag);
      },
      onTouchesCancel: () => {
        'worklet';
        stylus.value = null;
        cancelInk();
        navigating.value = false;
        anchor.value = null;
      },
      onFinalize: () => {
        'worklet';
        stylus.value = null;
        cancelInk();
        navigating.value = false;
        anchor.value = null;
      },
    });

    useFrameCallback(
      useCallback(() => {
        'worklet';
        if (dirty.value) {
          const live = activeTool.value === 'pen' ? livePen : liveEraser;
          live.value = geometry.builder.build();
          dirty.value = false;
        }
        if (navigating.value || pending.value) return;
        const now = performance.now();
        if (now - lastReportAt.value < REPORT_INTERVAL_MS || features.value.lastTouch < 0) return;
        lastReportAt.value = now;
        const f = features.value;
        const d = detector.value;
        const nowRatio = speedRatioAt(f, now);
        scheduleOnRN(emitDiagnostics, {
          ...readDiagnostics(recorder.value, now),
          writing: recorder.value.writer !== null,
          pauseMs: Math.round(pauseAt(f, now)),
          speedRatio: nowRatio === null ? null : Math.round(nowRatio * 100) / 100,
          rewritten: f.rewrittenAt >= 0 && now - f.rewrittenAt <= REWRITE_WINDOW_MS,
          cooldownMs: Math.ceil(cooldownLeft(d, now, limits.value)),
          lastStall: d.events.length ? d.events[d.events.length - 1].type : null,
        });
      }, [
        activeTool,
        detector,
        dirty,
        emitDiagnostics,
        features,
        geometry,
        lastReportAt,
        limits,
        liveEraser,
        livePen,
        recorder,
      ]),
    );

    return (
      <GestureDetector gesture={gesture}>
        <Canvas style={styles.surface}>
          <Group transform={transform}>
          <Picture picture={finished} />
          <Path
            path={livePen}
            style="stroke"
            color={INK}
            strokeWidth={penWidth}
            strokeCap="round"
            strokeJoin="round"
          />
          <Path
            path={liveEraser}
            style="stroke"
            color={PAPER}
            strokeWidth={eraserWidth}
            strokeCap="round"
            strokeJoin="round"
          />
          </Group>
        </Canvas>
      </GestureDetector>
    );
  }),
);

const styles = StyleSheet.create({
  surface: { flex: 1, backgroundColor: PAPER },
});
