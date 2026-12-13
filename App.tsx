import { Component, type ReactNode, useCallback, useEffect, useRef, useState } from 'react';
import { AppState, Pressable, ScrollView, StatusBar, StyleSheet, Text, View, useWindowDimensions } from 'react-native';
import * as FileSystem from 'expo-file-system/legacy';
import { useNotebook } from './src/drafts/useNotebook';
import { GestureHandlerRootView } from 'react-native-gesture-handler';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';
import {
  InkCanvas,
  type CanvasHistory,
  type Diagnostics,
  type InkCanvasHandle,
  type InkTool,
  type Stroke,
} from './src/capture';
import { bootstrapUserApiConfig } from './src/config/apiConfig';
import {
  bootstrapOptionalOnnxAcceleration,
  HandwritingPulseEngine,
  type AnnotationLabel,
  type CompanionMode,
  type EngineDiagnosticsTick,
} from './src/engine';
import { copyToFolder, saveSnapshot } from './src/export';
import { useHints } from './src/hints';
import { DEFAULT_THRESHOLDS, type StallEvent } from './src/stalls';
import { AnnotationCapsule } from './src/ui/AnnotationCapsule';
import { ApiSettingsView } from './src/ui/ApiSettingsView';
import { CoachAgentView } from './src/ui/CoachAgentView';
import { ConfirmDialog } from './src/ui/ConfirmDialog';
import { ActionButton } from './src/ui/Controls';
import { DiagnosticsPanel } from './src/ui/DiagnosticsPanel';
import { ExportDialog, type ExportResult } from './src/ui/ExportDialog';
import { FloatingProblemWindow } from './src/ui/FloatingProblemWindow';
import { HintCard } from './src/ui/HintCard';
import { HistoryView } from './src/ui/HistoryView';
import { QuestionEditor } from './src/ui/QuestionEditor';
import { latexToReadableMath } from './src/utils/mathFormat';

const PEN_WIDTH_OPTIONS: Array<{ width: number; label: string; dot: number }> = [
  { width: 1.5, label: '细', dot: 4 },
  { width: 2.4, label: '中', dot: 6.5 },
  { width: 3.8, label: '粗', dot: 9.5 },
  { width: 5.4, label: '特粗', dot: 13 },
];

const ERASER_WIDTH_OPTIONS: Array<{ width: number; label: string; ring: number }> = [
  { width: 16, label: '小', ring: 9 },
  { width: 26, label: '中', ring: 13 },
  { width: 42, label: '大', ring: 17 },
];

function describeError(error: unknown) {
  return error instanceof Error ? error.message : '请检查可用存储空间后重试。';
}

function countTotalAnnotations(counts: Record<AnnotationLabel, number>): number {
  return Object.values(counts).reduce((sum, n) => sum + n, 0);
}

interface ErrorBoundaryState {
  error: Error | null;
}

class AppErrorBoundary extends Component<{ children: ReactNode }, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  render() {
    if (this.state.error) {
      return (
        <SafeAreaView style={styles.crashScreen}>
          <ScrollView contentContainerStyle={styles.crashCard}>
            <Text style={styles.crashTitle}>笔迹脉搏遇到运行异常</Text>
            <Text style={styles.crashDesc}>
              页面未能正常渲染，你可以点击下方按钮重新加载画布；如多次出现请截图下方摘要以便定位：
            </Text>
            <Text selectable style={styles.crashDetail}>
              {this.state.error.name}: {this.state.error.message}
            </Text>
            <Pressable
              accessibilityRole="button"
              onPress={() => this.setState({ error: null })}
              style={styles.crashBtn}
            >
              <Text style={styles.crashBtnText}>重新加载</Text>
            </Pressable>
          </ScrollView>
        </SafeAreaView>
      );
    }
    return this.props.children;
  }
}

export default function App() {
  return (
    <GestureHandlerRootView style={styles.sheet}>
      <SafeAreaProvider>
        <AppErrorBoundary>
          <Workspace />
        </AppErrorBoundary>
      </SafeAreaProvider>
    </GestureHandlerRootView>
  );
}

function Workspace() {
  const { width, height } = useWindowDimensions();
  const canvas = useRef<InkCanvasHandle>(null);
  const fileOperation = useRef(false);
  const engineRef = useRef<HandwritingPulseEngine>(null as unknown as HandwritingPulseEngine);
  if (!engineRef.current) {
    engineRef.current = new HandwritingPulseEngine();
  }

  const [saving, setSaving] = useState(false);
  const [copying, setCopying] = useState(false);
  const [contributing, setContributing] = useState(false);
  const [result, setResult] = useState<ExportResult | null>(null);
  const [diagnostics, setDiagnostics] = useState<Diagnostics>({
    rate: 0,
    delta: null,
    pauseMs: 0,
    rewritten: false,
    speedRatio: null,
    cooldownMs: 0,
    lastStall: null,
  });
  const [cognitiveTick, setCognitiveTick] = useState<EngineDiagnosticsTick | null>(null);
  const [companionMode, setCompanionMode] = useState<CompanionMode>('socratic');
  const [learnedCount, setLearnedCount] = useState<number>(0);
  const [totalAnnotations, setTotalAnnotations] = useState<number>(0);
  const [thresholds, setThresholds] = useState(DEFAULT_THRESHOLDS);
  const [focusMode, setFocusMode] = useState(false);
  const [tool, setTool] = useState<InkTool>('pen');
  const [penWidth, setPenWidth] = useState<number>(2.4);
  const [eraserWidth, setEraserWidth] = useState<number>(26);
  const [scribbleEraseEnabled, setScribbleEraseEnabled] = useState<boolean>(true);
  const [history, setHistory] = useState<CanvasHistory>({
    canUndo: false,
    canRedo: false,
  });
  const [confirmingClear, setConfirmingClear] = useState(false);
  const [question, setQuestion] = useState('');
  const [questionImageUri, setQuestionImageUri] = useState<string | null>(null);
  const [showFloatingProblem, setShowFloatingProblem] = useState(false);
  const [paperSize, setPaperSize] = useState({ width: width, height: Math.max(300, height - 110) });
  const [canvasToast, setCanvasToast] = useState<string | null>(null);
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const prewarmVersion = useRef(0);
  const [prewarmState, setPrewarmState] = useState<'idle' | 'prewarming' | 'ready' | 'offline'>('idle');
  const [view, setView] = useState<'question' | 'history' | 'coach' | 'settings' | null>(null);
  const [events, setEvents] = useState<StallEvent[]>([]);
  const sessionEvents = useRef<StallEvent[]>([]);

  const recordEvent = useCallback((event: StallEvent) => {
    sessionEvents.current = [...sessionEvents.current, event];
    setEvents(sessionEvents.current);
  }, []);

  const showTransientToast = useCallback((msg: string) => {
    clearTimeout(toastTimerRef.current);
    setCanvasToast(msg);
    toastTimerRef.current = setTimeout(() => {
      setCanvasToast(null);
    }, 2200);
  }, []);

  useEffect(() => () => clearTimeout(toastTimerRef.current), []);

  // 1. 初始化加载客户端自定义模型设置、本地持久化运动指纹、个性化权重、数字孪生及可选 ONNX 原生加速轨
  useEffect(() => {
    let active = true;
    void bootstrapUserApiConfig();
    void engineRef.current.bootstrapStorage().then((profile) => {
      if (!active || !profile) return;
      setCompanionMode(engineRef.current.getCompanionMode());
      setLearnedCount(engineRef.current.getPolicySnapshot().feedbackCount);
    });
    void bootstrapOptionalOnnxAcceleration().then((onnxRes) => {
      if (active && onnxRes.status === 'onnx_active' && onnxRes.adapter) {
        engineRef.current.registerSyntaxEncoderAdapter(onnxRes.adapter);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  const syncAnnotationCounter = useCallback(() => {
    setTotalAnnotations(countTotalAnnotations(engineRef.current.getAnnotationCounts()));
  }, []);

  const onFeedbackPersist = useCallback(() => {
    const profile = engineRef.current.exportPersistedProfile();
    setLearnedCount(profile.policy.feedbackCount);
    void engineRef.current.persistAllState();
  }, []);

  const { current, advance, dismiss, dismissWithThinking, dismissOnWriteStart, trigger } = useHints(
    question,
    engineRef.current,
    onFeedbackPersist,
  );

  const onStall = useCallback((event: StallEvent) => {
    engineRef.current.suggestIntervention(event);
  }, []);

  const [removing, setRemoving] = useState(false);
  const notebook = useNotebook(async () => {
    if (!canvas.current) throw Error('画布尚未就绪');
    const snapshot = await canvas.current.snapshot(true);
    return { ...snapshot, events: sessionEvents.current, question, image: questionImageUri };
  }, async page => {
    if (!canvas.current) throw Error('画布尚未就绪');
    ++prewarmVersion.current;
    dismissOnWriteStart();
    await canvas.current.restore(page);
    const engine = engineRef.current;
    await engine.restorePaper(page.strokes, page.question);
    sessionEvents.current = page.events;
    setEvents(page.events);
    setQuestion(page.question);
    setQuestionImageUri(page.image);
    setShowFloatingProblem(Boolean(page.question || page.image));
    setPrewarmState(page.question && engine.hasCachedProblem(page.question) ? 'ready' : 'idle');
    setCognitiveTick(null);
    setDiagnostics({rate:0,delta:null,pauseMs:0,rewritten:false,speedRatio:null,cooldownMs:0,lastStall:null});
    syncAnnotationCounter();
  });
  const blocked = Boolean(view || result || confirmingClear || saving || notebook.busy || removing);
  const markDraft = notebook.changed;
  useEffect(() => {
    if (!notebook.busy) markDraft();
  }, [events, question, questionImageUri, markDraft]);
  useEffect(() => {
    const pause = () => {
      engineRef.current.pauseInterventions();
      dismissOnWriteStart();
    };
    if (blocked) pause();
    const subscription = AppState.addEventListener('change', state => {
      if (state !== 'active') pause();
    });
    return () => subscription.remove();
  }, [blocked, dismissOnWriteStart]);

  const pendingHint = useRef<number | null>(null);
  const lastDisplay = useRef(0);
  const cancelPending = useCallback(() => {
    if (pendingHint.current !== null) cancelAnimationFrame(pendingHint.current);
    pendingHint.current = null;
  }, []);
  useEffect(() => {
    const sub = AppState.addEventListener('change', cancelPending);
    return () => { cancelPending(); sub.remove(); };
  }, [cancelPending, blocked, question, notebook.index]);

  // 开始落笔书写时立即收起当前提示卡，避免遮挡笔迹
  const onStrokeStart = useCallback(
    (activeTool: InkTool) => {
      cancelPending();
      dismissOnWriteStart();
    },
    [cancelPending, dismissOnWriteStart],
  );

  const onScribbleErase = useCallback(
    (erasedCount: number) => {
      showTransientToast(`已涂抹快捷擦除 ${erasedCount} 笔（点“撤销”可恢复）`);
    },
    [showTransientToast],
  );

  // 2. 笔迹落笔完成 / 撤销事件实时进入双流神经语法编码器与因果认知状态网络
  const onStrokeComplete = useCallback(
    (stroke: Stroke) => {
      void engineRef.current
        .onStrokeComplete(stroke)
        .then(() => {
          syncAnnotationCounter();
          setCognitiveTick((prev) =>
            prev
              ? {
                  ...prev,
                  cognitiveState: engineRef.current.getCognitiveState(),
                  suggestedHintLevel: engineRef.current.getSuggestedHintLevel(),
                }
              : {
                  cognitiveState: engineRef.current.getCognitiveState(),
                  interventionThreshold: 0.62,
                  cognitiveStallEvent: null,
                  suggestedHintLevel: engineRef.current.getSuggestedHintLevel(),
                  settledFeedback: null,
                },
          );
        })
        .catch(() => {});
    },
    [syncAnnotationCounter],
  );

  const onStrokeUndo = useCallback(
    (stroke: Stroke) => {
      void engineRef.current
        .onStrokeUndo(stroke)
        .then(() => {
          syncAnnotationCounter();
          setCognitiveTick((prev) =>
            prev
              ? {
                  ...prev,
                  cognitiveState: engineRef.current.getCognitiveState(),
                  suggestedHintLevel: engineRef.current.getSuggestedHintLevel(),
                }
              : null,
          );
        })
        .catch(() => {});
    },
    [syncAnnotationCounter],
  );

  // 3. 诊断采样驱动端侧连续状态机微分更新、自适应traj采样与隐式反馈闭环
  const onDiagnostics = useCallback(
    (data: Diagnostics) => {
      const engine = engineRef.current;
      if (blocked || AppState.currentState !== 'active') return;
      const tick = engine.processDiagnosticsTick(data, thresholds);
      const event = tick.cognitiveStallEvent;
      if (event) {
        cancelPending();
        pendingHint.current = requestAnimationFrame(() => {
          pendingHint.current = null;
          if (AppState.currentState === 'active' && trigger(event, undefined, tick.suggestedHintLevel)) {
            recordEvent(event);
          }
        });
      } else if (!focusMode && Date.now() - lastDisplay.current >= 350) {
        lastDisplay.current = Date.now();
        setDiagnostics(data);
        setCognitiveTick(tick);
      }

      if (tick.settledFeedback) {
        onFeedbackPersist();
        syncAnnotationCounter();
      }
    },
    [thresholds, blocked, focusMode, cancelPending, trigger, recordEvent, onFeedbackPersist, syncAnnotationCounter],
  );

  const handleCompanionAnnotate = useCallback(
    (action: 'DEEP_THINKING_HOLD' | 'STUCK_CONCEPT_GAP' | 'STUCK_CALCULATION') => {
      cancelPending();
      const outcome = engineRef.current.recordCompanionAnnotation(action);
      syncAnnotationCounter();
      onFeedbackPersist();
      if (action === 'DEEP_THINKING_HOLD') dismissOnWriteStart();
      if (outcome.triggerEvent) {
        outcome.triggerEvent.reason = '主动求助';
        outcome.triggerEvent.origin = 'manual';
        recordEvent(outcome.triggerEvent);
        // 用户主动点“我卡住了”，强制立刻展示对应当前书写情况的提示
        trigger(outcome.triggerEvent, outcome.preferredStyle, engineRef.current.getSuggestedHintLevel(), true);
      }
    },
    [syncAnnotationCounter, onFeedbackPersist, recordEvent, trigger, dismissOnWriteStart, cancelPending],
  );

  const handleNavigation = useCallback((scale: number) => {
    cancelPending();
    dismissOnWriteStart();
    markDraft();
    engineRef.current.pauseInterventions();
    showTransientToast('画布 ' + Math.round(scale * 100) + '% · 点「复位」回到原处');
  }, [cancelPending, dismissOnWriteStart, markDraft, showTransientToast]);
  const handleHistory = useCallback((next: CanvasHistory) => {
    setHistory(prev => prev.canUndo === next.canUndo && prev.canRedo === next.canRedo ? prev : next);
    markDraft();
  }, [markDraft]);

  async function exportInk() {
    if (fileOperation.current || !canvas.current) return;
    fileOperation.current = true;
    setSaving(true);
    try {
      const { strokes, stallEvents } = await canvas.current.snapshot();
      await engineRef.current.finalizeCurrentSession();
      const summary = engineRef.current.getSummary();
      // 画布快照可能比 UI 回调先到，合并两处事件以保留完整历史。
      const eventsByKey = new Map<string, StallEvent>();
      for (const event of [...stallEvents, ...sessionEvents.current]) {
        eventsByKey.set(`${event.type}:${event.id}:${event.startedAt}`, event);
      }
      const exportedEvents = [...eventsByKey.values()].sort((a, b) => a.startedAt - b.startedAt);
      const receipt = await saveSnapshot(strokes, exportedEvents, {
        problemId: summary.problemId,
        problemText: question,
        annotations: summary.annotations,
        stateTrace: summary.stateTrace,
        cognitiveState: summary.latestState,
        latestSyntax: summary.latestSyntax,
        companionMode: summary.companionMode,
        policy: summary.policySnapshot,
        feedbackLogs: summary.feedbackLogs,
        learningTelemetry: summary.currentTelemetry,
        learnerTwin: summary.learnerTwin,
      });
      void engineRef.current.persistAllState();
      setResult({ kind: 'saved', receipt });
    } catch (error) {
      setResult({ kind: 'error', message: describeError(error) });
    } finally {
      fileOperation.current = false;
      setSaving(false);
    }
  }

  async function saveCopy() {
    if (result?.kind !== 'saved' || fileOperation.current) return;
    fileOperation.current = true;
    setCopying(true);
    const saved = { ...result, copyError: undefined };
    try {
      const uri = await copyToFolder(saved.receipt);
      setResult(uri ? { ...saved, copyUri: uri } : saved);
    } catch (error) {
      setResult({
        ...saved,
        copyError: '另存失败。' + describeError(error) + ' 应用文档目录中已保留原件。',
      });
    } finally {
      fileOperation.current = false;
      setCopying(false);
    }
  }

  async function contributeAnnotated() {
    if (result?.kind !== 'saved' || fileOperation.current) return;
    fileOperation.current = true;
    setContributing(true);
    const saved = { ...result };
    try {
      const raw = await FileSystem.readAsStringAsync(saved.receipt.uri);
      const parsed = JSON.parse(raw) as Record<string, unknown>;
      const status = await engineRef.current.contributeAnnotatedSnapshot(parsed);
      setResult({ ...saved, contributionStatus: { ok: status.ok, message: status.message } });
    } catch (error) {
      setResult({
        ...saved,
        contributionStatus: { ok: false, message: '读取导出文件失败：' + describeError(error) },
      });
    } finally {
      fileOperation.current = false;
      setContributing(false);
    }
  }

  return (
    <SafeAreaView style={styles.sheet}>
      <StatusBar hidden />
      {!focusMode && <View style={styles.topbar}>
        <Text accessibilityRole="header" numberOfLines={1} style={styles.title}>
          笔迹脉搏
        </Text>
        <View style={styles.topActions}>
          <ActionButton label={question ? '查看题干' : '题干'} onPress={() => setView('question')} />
          {(Boolean(question.trim()) || Boolean(questionImageUri)) && (
            <ActionButton
              label={questionImageUri ? '原题浮窗' : '题目浮窗'}
              selected={showFloatingProblem}
              onPress={() => setShowFloatingProblem((v) => !v)}
            />
          )}
          <ActionButton label="历史" onPress={() => setView('history')} />
          <ActionButton label="学情报告" onPress={() => setView('coach')} />
          <ActionButton label="设置" onPress={() => setView('settings')} />
        </View>
        {!!question && prewarmState !== 'idle' && (
          <View
            style={[
              styles.prewarmBadge,
              prewarmState === 'ready' && styles.prewarmReady,
              prewarmState === 'prewarming' && styles.prewarmBusy,
            ]}
          >
            <Text style={styles.prewarmText}>
              {prewarmState === 'prewarming'
                ? '图谱预解中…'
                : prewarmState === 'ready'
                  ? '图谱已缓存'
                  : '离线兜底'}
            </Text>
          </View>
        )}
        {width >= 600 && !!question && (
          <Text numberOfLines={1} style={styles.preview}>
            {latexToReadableMath(question)}
          </Text>
        )}
      </View>}
      <View
        style={styles.paper}
        onLayout={(e) => {
          const { width: pw, height: ph } = e.nativeEvent.layout;
          if (pw > 0 && ph > 0) {
            setPaperSize((prev) =>
              Math.abs(prev.width - pw) > 1 || Math.abs(prev.height - ph) > 1
                ? { width: pw, height: ph }
                : prev,
            );
          }
        }}
      >
        <InkCanvas
          ref={canvas}
          tool={tool}
          penWidth={penWidth}
          eraserWidth={eraserWidth}
          scribbleEraseEnabled={scribbleEraseEnabled}
          thresholds={thresholds}
          onStall={onStall}
          penOnly={notebook.penOnly}
          onNavigate={handleNavigation}
          onDiagnostics={onDiagnostics}
          onStrokeStart={onStrokeStart}
          onStrokeComplete={onStrokeComplete}
          onStrokeUndo={onStrokeUndo}
          onScribbleErase={onScribbleErase}
          onHistory={handleHistory}
        />
        {!focusMode && <DiagnosticsPanel
          data={diagnostics}
          thresholds={thresholds}
          onChange={setThresholds}
          cognitiveState={cognitiveTick?.cognitiveState}
          interventionThreshold={cognitiveTick?.interventionThreshold}
          companionMode={companionMode}
          learnedCount={learnedCount}
          onChangeCompanionMode={(mode) => {
            engineRef.current.setCompanionMode(mode);
            setCompanionMode(mode);
            onFeedbackPersist();
          }}
          onResetPersonalization={() => {
            engineRef.current.resetPersonalization();
            setCompanionMode(engineRef.current.getCompanionMode());
            onFeedbackPersist();
          }}
        />}
        <AnnotationCapsule
          onAnnotate={handleCompanionAnnotate}
          totalAnnotations={totalAnnotations}
          compact={width < 460}
        />
        <FloatingProblemWindow
          visible={showFloatingProblem}
          question={question}
          imageUri={questionImageUri}
          canvasWidth={paperSize.width}
          canvasHeight={paperSize.height}
          onEdit={() => setView('question')}
          onClose={() => setShowFloatingProblem(false)}
        />
        {canvasToast && (
          <View pointerEvents="none" style={styles.toastWrap}>
            <View style={styles.toastPill}>
              <Text style={styles.toastText}>{canvasToast}</Text>
            </View>
          </View>
        )}
        {current && (
          <View pointerEvents="box-none" style={[styles.hintSpace, { maxHeight: height < 400 ? '94%' : '68%' }]}>
            <HintCard current={current} advance={advance} dismiss={dismiss} dismissWithThinking={dismissWithThinking} />
          </View>
        )}
      </View>
      <View style={styles.notebook}>
        <ActionButton label={focusMode ? '退出全屏' : '全屏写'} selected={focusMode}
          onPress={() => setFocusMode(v => !v)} />
        <ActionButton label="＋ 空白页" disabled={blocked} onPress={() => void notebook.turn('add')} />
        <ScrollView horizontal showsHorizontalScrollIndicator contentContainerStyle={styles.pageRow}>
          <ActionButton label="↓ 扩纸" onPress={() => canvas.current?.scrollPaper(paperSize.height * 0.8)} />
          <ActionButton label="↑ 上移" onPress={() => canvas.current?.scrollPaper(-paperSize.height * 0.8)} />
          <ActionButton label="‹" accessibilityLabel="上一页" disabled={blocked || notebook.index === 0}
            onPress={() => void notebook.turn(notebook.index - 1)} />
          <Text style={styles.pageLabel}>第 {notebook.index + 1} / {notebook.count} 页</Text>
          <ActionButton label="›" accessibilityLabel="下一页" disabled={blocked || notebook.index + 1 >= notebook.count}
            onPress={() => void notebook.turn(notebook.index + 1)} />
          {(question || questionImageUri) ? <ActionButton label="续写本题" disabled={blocked}
            onPress={() => void notebook.turn('continue')} /> : null}

          <ActionButton label="仅手写笔" selected={notebook.penOnly} disabled={blocked}
            onPress={() => {
              notebook.togglePen();
              showTransientToast(notebook.penOnly ? '已允许手指书写' : '仅主动笔可书写 · 双指仍可缩放');
            }} />
          <ActionButton label={notebook.status} accessibilityLabel="保存本机草稿" disabled={blocked}
            onPress={notebook.flush} />
          {notebook.count > 1 && <ActionButton label="删除本页" disabled={blocked} onPress={() => setRemoving(true)} />}
        </ScrollView>
      </View>
      {focusMode ? <View style={styles.tools}>
        <ActionButton label="笔" selected={tool==='pen'} onPress={()=>setTool('pen')} />
        <ActionButton label="橡皮" selected={tool==='eraser'} onPress={()=>setTool('eraser')} />
        <ActionButton label="撤销" disabled={!history.canUndo} onPress={()=>void canvas.current?.undo()} />
        <ActionButton label="复位" onPress={()=>{canvas.current?.resetView();markDraft()}} />
      </View> : <View style={styles.toolbar}>
        <View style={styles.tools}>
          <ActionButton label="笔" selected={tool === 'pen'} onPress={() => setTool('pen')} />
          <ActionButton label="橡皮" selected={tool === 'eraser'} onPress={() => setTool('eraser')} />
          <ActionButton label="复位" accessibilityLabel="双指缩放拖动，点按恢复原始视图" onPress={() => {
            canvas.current?.resetView();
            markDraft();
            showTransientToast('已恢复 100% · 双指可缩放和拖动');
          }} />

          {/* 画笔 / 橡皮粗细调节器 */}
          <View style={styles.strokeGroup}>
            {tool === 'pen' ? (
              <>
                {PEN_WIDTH_OPTIONS.map((opt) => {
                  const active = Math.abs(penWidth - opt.width) < 0.05;
                  return (
                    <Pressable
                      key={opt.label}
                      accessibilityRole="button"
                      accessibilityLabel={`画笔粗细 ${opt.label}`}
                      onPress={() => setPenWidth(opt.width)}
                      style={({ pressed }) => [
                        styles.sizeBtn,
                        active && styles.sizeBtnActive,
                        pressed && styles.sizeBtnPressed,
                      ]}
                    >
                      <View
                        style={[
                          styles.penDot,
                          {
                            width: opt.dot,
                            height: opt.dot,
                            borderRadius: opt.dot / 2,
                            backgroundColor: active ? '#ffffff' : '#23352f',
                          },
                        ]}
                      />
                    </Pressable>
                  );
                })}
                <Pressable
                  accessibilityRole="button"
                  accessibilityLabel="切换画笔涂写快捷擦除"
                  onPress={() => {
                    setScribbleEraseEnabled((prev) => {
                      const next = !prev;
                      showTransientToast(next ? '已开启：画笔来回涂写可快捷擦除' : '已关闭画笔涂写快捷擦除');
                      return next;
                    });
                  }}
                  style={({ pressed }) => [
                    styles.scribbleToggle,
                    scribbleEraseEnabled && styles.scribbleToggleActive,
                    pressed && styles.sizeBtnPressed,
                  ]}
                >
                  <Text
                    style={[
                      styles.scribbleText,
                      scribbleEraseEnabled && styles.scribbleTextActive,
                    ]}
                  >
                    {scribbleEraseEnabled ? '涂擦开' : '涂擦关'}
                  </Text>
                </Pressable>
              </>
            ) : (
              ERASER_WIDTH_OPTIONS.map((opt) => {
                const active = Math.abs(eraserWidth - opt.width) < 0.5;
                return (
                  <Pressable
                    key={opt.label}
                    accessibilityRole="button"
                    accessibilityLabel={`橡皮大小 ${opt.label}`}
                    onPress={() => setEraserWidth(opt.width)}
                    style={({ pressed }) => [
                      styles.eraserSizeBtn,
                      active && styles.sizeBtnActive,
                      pressed && styles.sizeBtnPressed,
                    ]}
                  >
                    <View
                      style={[
                        styles.eraserRing,
                        {
                          width: opt.ring,
                          height: opt.ring,
                          borderRadius: opt.ring / 2,
                          borderColor: active ? '#ffffff' : '#27473d',
                        },
                      ]}
                    />
                    <Text style={[styles.eraserLabel, active && styles.eraserLabelActive]}>
                      {opt.label}
                    </Text>
                  </Pressable>
                );
              })
            )}
          </View>

          <ActionButton
            label="撤销"
            disabled={!history.canUndo}
            onPress={() => {
              void canvas.current?.undo().catch(() => {});
            }}
          />
          <ActionButton
            label="重做"
            disabled={!history.canRedo}
            onPress={() => {
              void canvas.current?.redo().catch(() => {});
            }}
          />
          <ActionButton
            label="清空"
            accessibilityLabel="清空画布"
            disabled={!history.canUndo}
            onPress={() => setConfirmingClear(true)}
          />
        </View>
        <ActionButton
          label={saving ? '正在导出…' : '导出本页'}
          accessibilityLabel="导出当前页笔迹"
          primary
          disabled={saving}
          onPress={exportInk}
        />
      </View>}
      {view === 'question' && (
        <QuestionEditor
          question={question}
          questionImageUri={questionImageUri}
          engine={engineRef.current}
          onOpenSettings={() => setView('settings')}
          onClose={() => setView(null)}
          onSave={(value, nextImageUri) => {
            const version = ++prewarmVersion.current;
            if (value !== question) {
              dismissOnWriteStart();
              if (question.trim()) {
                void engineRef.current.finalizeCurrentSession();
              }
            }
            const resolvedImage = nextImageUri !== undefined ? nextImageUri : questionImageUri;
            setQuestion(value);
            setQuestionImageUri(resolvedImage);
            setShowFloatingProblem(Boolean(value.trim() || resolvedImage));
            setView(null);
            if (!value) {
              setPrewarmState('idle');
              void engineRef.current.updateProblemText(value);
              return;
            }
            setPrewarmState('prewarming');
            void engineRef.current.updateProblemText(value).then((cachedOk) => {
              if (version !== prewarmVersion.current) return;
              setPrewarmState(cachedOk ? 'ready' : 'offline');
            });
          }}
        />
      )}
      {view === 'history' && (
        <HistoryView
          events={events}
          policySnapshot={engineRef.current.getPolicySnapshot()}
          annotationCounts={engineRef.current.getAnnotationCounts()}
          onClose={() => setView(null)}
        />
      )}
      {view === 'coach' && (
        <CoachAgentView
          engine={engineRef.current}
          onClose={() => setView(null)}
        />
      )}
      {view === 'settings' && (
        <ApiSettingsView
          onClose={() => setView(null)}
          onSaved={() => {
            if (question.trim() && prewarmState === 'offline') {
              setPrewarmState('prewarming');
              const version = ++prewarmVersion.current;
              void engineRef.current.updateProblemText(question).then((cachedOk) => {
                if (version !== prewarmVersion.current) return;
                setPrewarmState(cachedOk ? 'ready' : 'offline');
              });
            }
          }}
        />
      )}
      {notebook.busy && (
        <View style={styles.loading}>
          <Text style={styles.pageLabel}>{notebook.failed ? '草稿读取失败，原文件已保留' : '正在打开草稿…'}</Text>
          {notebook.failed && <ActionButton label="重新读取" onPress={notebook.retry} />}
        </View>
      )}
      {removing && (
        <ConfirmDialog title={'删除第 ' + (notebook.index + 1) + ' 页？'}
          message="本页的题干、笔迹和提示记录会一起移除，其他页不受影响。"
          confirmLabel="删除本页" destructive onCancel={() => setRemoving(false)}
          onConfirm={() => {setRemoving(false); void notebook.turn('remove');}} />
      )}
      {confirmingClear && (
        <ConfirmDialog
          title="清空画布？"
          message="画布上的笔迹会被清除，清空后不可撤销。本次卡壳历史会保留，并可继续导出；认知状态与微标注会随画布一起重置。"
          confirmLabel="清空"
          destructive
          onConfirm={() => {
            setConfirmingClear(false);
            dismissOnWriteStart();
            void canvas.current?.clear();
            engineRef.current.resetSessionTracking();
            setCognitiveTick(null);
            syncAnnotationCounter();
          }}
          onCancel={() => setConfirmingClear(false)}
        />
      )}
      {result && (
        <ExportDialog
          result={result}
          copying={copying}
          contributing={contributing}
          onCopy={saveCopy}
          onContributeAnnotated={contributeAnnotated}
          onClose={() => {
            if (!fileOperation.current) setResult(null);
          }}
        />
      )}
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  notebook: { flexDirection: 'row', alignItems: 'center', backgroundColor: '#f3f7f5', borderTopWidth: StyleSheet.hairlineWidth, borderColor: '#ccd8d2' },
  pageRow: { alignItems: 'center', paddingHorizontal: 6, gap: 3 },
  pageLabel: { fontSize: 14, fontWeight: '600', color: '#23463d' },
  loading: { ...StyleSheet.absoluteFill, zIndex: 100, alignItems: 'center', justifyContent: 'center', backgroundColor: '#f5faf8' },
  sheet: { flex: 1, backgroundColor: '#fff' },
  topbar: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 12,
    minHeight: 48,
    gap: 8,
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderColor: '#ccd8d2',
  },
  title: { color: '#253f35', fontWeight: '700', fontSize: 18, flexShrink: 1 },
  preview: { flex: 1, color: '#52665d', marginLeft: 8 },
  topActions: { flexDirection: 'row', alignItems: 'center', flexWrap: 'wrap' },
  prewarmBadge: {
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 12,
    backgroundColor: '#eef3f1',
    borderWidth: 1,
    borderColor: '#ccd8d2',
  },
  prewarmBusy: { backgroundColor: '#fbf5e6', borderColor: '#e5cf9b' },
  prewarmReady: { backgroundColor: '#e9f4ee', borderColor: '#b3d4c2' },
  prewarmText: { fontSize: 11.5, fontWeight: '600', color: '#27473d' },
  paper: { flex: 1, overflow: 'hidden', backgroundColor: '#fff' },
  toastWrap: {
    position: 'absolute',
    top: 12,
    left: 0,
    right: 0,
    alignItems: 'center',
    zIndex: 30,
  },
  toastPill: {
    backgroundColor: 'rgba(28,53,45,0.9)',
    paddingHorizontal: 14,
    paddingVertical: 7,
    borderRadius: 18,
  },
  toastText: { color: '#ffffff', fontSize: 12.5, fontWeight: '600' },
  hintSpace: {
    position: 'absolute',
    bottom: 8,
    left: 8,
    right: 8,
    alignItems: 'center',
    zIndex: 25,
  },
  toolbar: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    flexWrap: 'wrap',
    paddingHorizontal: 10,
    paddingVertical: 4,
    gap: 4,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderColor: '#ccd8d2',
  },
  tools: { flexDirection: 'row', alignItems: 'center', flexWrap: 'wrap', gap: 3 },
  strokeGroup: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    paddingHorizontal: 6,
    marginHorizontal: 2,
    borderLeftWidth: StyleSheet.hairlineWidth,
    borderRightWidth: StyleSheet.hairlineWidth,
    borderColor: '#ccd8d2',
  },
  sizeBtn: {
    width: 34,
    height: 34,
    borderRadius: 17,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: '#f1f6f3',
    borderWidth: 1,
    borderColor: '#d0dfd8',
  },
  sizeBtnActive: {
    backgroundColor: '#254a3d',
    borderColor: '#254a3d',
  },
  sizeBtnPressed: { opacity: 0.7 },
  penDot: {},
  scribbleToggle: {
    minHeight: 32,
    paddingHorizontal: 9,
    borderRadius: 16,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: '#f1f6f3',
    borderWidth: 1,
    borderColor: '#ccdcd5',
    marginLeft: 2,
  },
  scribbleToggleActive: {
    backgroundColor: '#e5f2eb',
    borderColor: '#69a287',
  },
  scribbleText: { fontSize: 12, fontWeight: '600', color: '#587066' },
  scribbleTextActive: { color: '#1f4d3b' },
  eraserSizeBtn: {
    height: 34,
    paddingHorizontal: 9,
    borderRadius: 17,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 5,
    backgroundColor: '#f1f6f3',
    borderWidth: 1,
    borderColor: '#d0dfd8',
  },
  eraserRing: {
    borderWidth: 1.6,
    backgroundColor: 'transparent',
  },
  eraserLabel: { fontSize: 12, fontWeight: '600', color: '#27473d' },
  eraserLabelActive: { color: '#ffffff' },
  crashScreen: { flex: 1, backgroundColor: '#f7faf8', justifyContent: 'center', padding: 20 },
  crashCard: {
    backgroundColor: '#ffffff',
    borderRadius: 12,
    borderWidth: 1,
    borderColor: '#d0dfd8',
    padding: 18,
    gap: 10,
  },
  crashTitle: { fontSize: 18, fontWeight: '700', color: '#253f35' },
  crashDesc: { fontSize: 13.5, lineHeight: 20, color: '#455c53' },
  crashDetail: {
    fontSize: 12,
    lineHeight: 18,
    color: '#8f2f21',
    backgroundColor: '#fdf2f0',
    borderRadius: 6,
    padding: 10,
  },
  crashBtn: {
    alignSelf: 'flex-start',
    backgroundColor: '#253f35',
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 8,
  },
  crashBtnText: { color: '#ffffff', fontWeight: '700', fontSize: 14 },
});
