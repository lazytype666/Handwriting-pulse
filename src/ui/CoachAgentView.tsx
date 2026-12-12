import { useMemo, useState } from 'react';
import {
  ActivityIndicator,
  Modal,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import {
  HINT_STYLE_LABELS,
  isHostedGatewayEnabled,
  KNOWLEDGE_TAG_LABELS,
  WEAKNESS_LABELS,
  type ConceptMasteryState,
  type HandwritingPulseEngine,
  type KnowledgeConceptTag,
  type LearnerCognitiveTwin,
  type LearningCoachAdvice,
} from '../engine';
import { ActionButton } from './Controls';

interface CoachAgentViewProps {
  engine: HandwritingPulseEngine;
  onClose: () => void;
}

const ALL_CONCEPT_TAGS = Object.keys(KNOWLEDGE_TAG_LABELS) as KnowledgeConceptTag[];

const SOURCE_MODE_LABEL: Record<LearningCoachAdvice['sourceMode'], string> = {
  agent_backend: '云端智能体后端',
  commercial_llm_edge: '端侧直连大模型',
  offline_heuristic: '离线本地引擎',
};

function pct(v: number): string {
  return `${Math.round(Math.max(0, Math.min(1, v)) * 100)}%`;
}

function barColor(prob: number, attempts: number): string {
  if (attempts === 0) return '#b9c9c3';
  if (prob < 0.45) return '#b94a39';
  if (prob < 0.7) return '#b07b26';
  return '#2f7a5b';
}

/**
 * FR-01：个性化学习智能体与「学情孪生」中心页面（CoachAgentView）。
 *
 * - 概览卡：累计会话、完题数、主导薄弱倾向、最优提示风格；
 * - 8 大大学数学考点掌握度分布（Process-BKT），按掌握度升序并高亮最薄弱 Top 3；
 * - 书写与思辨习惯仪表盘（动量、涂改率、结构边界长停比、深度心算占比、歧路频次）；
 * - 三级降级 AI 学习教练诊断卡（支持逐条勾选行动计划与断网 100% 本地可用）。
 */
export function CoachAgentView({ engine, onClose }: CoachAgentViewProps) {
  const [twin, setTwin] = useState<LearnerCognitiveTwin>(() => engine.getLearnerTwin());
  const [advice, setAdvice] = useState<LearningCoachAdvice | null>(null);
  const [loadingAdvice, setLoadingAdvice] = useState(false);
  const [syncingCloud, setSyncingCloud] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [checkedActions, setCheckedActions] = useState<Record<number, boolean>>({});

  const hostedGateway = isHostedGatewayEnabled();
  const currentTelemetry = useMemo(() => engine.buildSessionTelemetrySnapshot(), [engine]);

  const sortedConcepts = useMemo(() => {
    const items: Array<{
      tag: KnowledgeConceptTag;
      label: string;
      masteryProb: number;
      attempts: number;
      pitfallHits: number;
      streak: number;
    }> = ALL_CONCEPT_TAGS.map((tag) => {
      const existing: ConceptMasteryState | undefined = twin.conceptMastery[tag];
      return {
        tag,
        label: existing?.label || KNOWLEDGE_TAG_LABELS[tag],
        masteryProb: existing ? existing.masteryProb : 0.35,
        attempts: existing?.attempts ?? 0,
        pitfallHits: existing?.pitfallHits ?? 0,
        streak: existing?.streak ?? 0,
      };
    });

    // 已练习考点按掌握度升序排在前，未练习考点排在后便于聚焦薄弱项
    return items.sort((a, b) => {
      const aPracticed = a.attempts > 0 ? 0 : 1;
      const bPracticed = b.attempts > 0 ? 0 : 1;
      if (aPracticed !== bPracticed) return aPracticed - bPracticed;
      if (a.masteryProb !== b.masteryProb) return a.masteryProb - b.masteryProb;
      return b.pitfallHits - a.pitfallHits;
    });
  }, [twin]);

  const weakestTags = useMemo(() => {
    const practiced = sortedConcepts.filter((c) => c.attempts > 0);
    const source = practiced.length > 0 ? practiced : sortedConcepts;
    return new Set(source.slice(0, 3).map((c) => c.tag));
  }, [sortedConcepts]);

  async function handleRequestAdvice() {
    if (loadingAdvice) return;
    setLoadingAdvice(true);
    setStatusMessage(null);
    try {
      const result = await engine.requestCoachAdvice();
      setAdvice(result);
      setCheckedActions({});
      setTwin(engine.getLearnerTwin());
    } catch {
      setStatusMessage('生成诊断时出现波动，请稍后重试。');
    } finally {
      setLoadingAdvice(false);
    }
  }

  async function handleCloudRestore() {
    if (syncingCloud) return;
    setSyncingCloud(true);
    setStatusMessage(null);
    try {
      const restored = await engine.syncCloudTwin();
      if (restored) {
        setTwin(restored);
        setStatusMessage(`已从云端智能体同步数字孪生（累计 ${restored.totalSessions} 次记录）。`);
      } else {
        setStatusMessage('云端暂无更新记录或当前离线，已保持本地数字孪生。');
      }
    } finally {
      setSyncingCloud(false);
    }
  }

  const hp = twin.habitProfile;
  const preferredStyleLabel = twin.preferredHintStyle
    ? HINT_STYLE_LABELS[twin.preferredHintStyle]
    : '仍在探索偏好';

  return (
    <Modal onRequestClose={onClose} statusBarTranslucent navigationBarTranslucent>
      <SafeAreaView style={styles.screen}>
        <View style={styles.content}>
          <View style={styles.header}>
            <View style={styles.headerTitleWrap}>
              <Text accessibilityRole="header" style={styles.title}>
                学情报告与数字孪生
              </Text>
              <View style={[styles.gatewayBadge, hostedGateway && styles.gatewayBadgeOnline]}>
                <Text style={styles.gatewayText}>
                  {hostedGateway ? '已接入托管后端' : '本地离线孪生'}
                </Text>
              </View>
            </View>
            <View style={styles.headerActions}>
              {hostedGateway && (
                <ActionButton
                  label={syncingCloud ? '同步中…' : '云端恢复'}
                  disabled={syncingCloud}
                  onPress={() => {
                    void handleCloudRestore();
                  }}
                />
              )}
              <ActionButton label="返回画布" onPress={onClose} />
            </View>
          </View>

          <ScrollView contentContainerStyle={styles.scrollBody} showsVerticalScrollIndicator={false}>
            {statusMessage && <Text style={styles.statusNote}>{statusMessage}</Text>}

            {/* 1. 概览卡 */}
            <View style={styles.overviewGrid}>
              <View style={styles.statCard}>
                <Text style={styles.statValue}>{twin.totalSessions}</Text>
                <Text style={styles.statLabel}>累计建模题次</Text>
              </View>
              <View style={styles.statCard}>
                <Text style={styles.statValue}>{twin.totalProblemsSolved}</Text>
                <Text style={styles.statLabel}>顺畅完题数</Text>
              </View>
              <View style={styles.statCardWide}>
                <Text style={styles.statSmallTitle}>当前主导改善倾向</Text>
                <Text style={styles.statHighlight}>{WEAKNESS_LABELS[hp.dominantWeakness]}</Text>
                <Text style={styles.statMeta}>
                  系统偏好提示风格：{preferredStyleLabel}
                  {currentTelemetry.totalStrokes > 0
                    ? ` · 当前画布已记录 ${currentTelemetry.totalStrokes} 笔`
                    : ''}
                </Text>
              </View>
            </View>

            {/* 2. AI 学习教练诊断卡片 */}
            <View style={styles.sectionCard}>
              <View style={styles.sectionHeader}>
                <Text style={styles.sectionTitle}>AI 思维与习惯诊断教练</Text>
                {advice && (
                  <View
                    style={[
                      styles.sourceBadge,
                      advice.sourceMode === 'agent_backend' && styles.sourceCloud,
                      advice.sourceMode === 'commercial_llm_edge' && styles.sourceLlm,
                      advice.sourceMode === 'offline_heuristic' && styles.sourceOffline,
                    ]}
                  >
                    <Text style={styles.sourceBadgeText}>
                      {SOURCE_MODE_LABEL[advice.sourceMode]}
                    </Text>
                  </View>
                )}
              </View>
              <Text style={styles.sectionDesc}>
                仅基于脱敏的过程性节奏与考点统计生成建议（不上传原始笔迹坐标）；无网环境下自动由端侧本地引擎产出确定性处方。
              </Text>
              <Pressable
                accessibilityRole="button"
                disabled={loadingAdvice}
                onPress={() => {
                  void handleRequestAdvice();
                }}
                style={({ pressed }) => [
                  styles.ctaButton,
                  loadingAdvice && styles.ctaDisabled,
                  pressed && styles.pressed,
                ]}
              >
                {loadingAdvice ? (
                  <View style={styles.ctaRow}>
                    <ActivityIndicator size="small" color="#ffffff" />
                    <Text style={styles.ctaText}>正在综合近期思维与书写轨迹…</Text>
                  </View>
                ) : (
                  <Text style={styles.ctaText}>
                    {advice ? '重新生成思维与习惯诊断' : '生成本次思维与习惯诊断'}
                  </Text>
                )}
              </Pressable>

              {advice && (
                <View style={styles.adviceBody}>
                  <View style={styles.adviceSummaryBox}>
                    <Text style={styles.adviceSummary}>{advice.summary}</Text>
                  </View>
                  <View style={styles.adviceBlock}>
                    <Text style={styles.adviceLabel}>思维卡点诊断</Text>
                    <Text style={styles.adviceText}>{advice.thinkingDiagnosis}</Text>
                  </View>
                  <View style={styles.adviceBlock}>
                    <Text style={styles.adviceLabel}>书写与心算习惯剖析</Text>
                    <Text style={styles.adviceText}>{advice.habitDiagnosis}</Text>
                  </View>
                  {advice.nextActionPlan.length > 0 && (
                    <View style={styles.adviceBlock}>
                      <Text style={styles.adviceLabel}>下一步可执行改进清单（点击勾选）</Text>
                      {advice.nextActionPlan.map((plan, idx) => {
                        const done = Boolean(checkedActions[idx]);
                        return (
                          <Pressable
                            key={idx}
                            accessibilityRole="checkbox"
                            accessibilityState={{ checked: done }}
                            onPress={() =>
                              setCheckedActions((prev) => ({ ...prev, [idx]: !prev[idx] }))
                            }
                            style={[styles.planRow, done && styles.planRowDone]}
                          >
                            <View style={[styles.checkbox, done && styles.checkboxDone]}>
                              <Text style={styles.checkboxMark}>{done ? '✓' : ''}</Text>
                            </View>
                            <Text style={[styles.planText, done && styles.planTextDone]}>
                              {plan}
                            </Text>
                          </Pressable>
                        );
                      })}
                    </View>
                  )}
                </View>
              )}
            </View>

            {/* 3. 8 大大学数学考点掌握度分布（Process-BKT） */}
            <View style={styles.sectionCard}>
              <Text style={styles.sectionTitle}>8 大数学考点过程掌握度（Process-BKT）</Text>
              <Text style={styles.sectionDesc}>
                综合步骤推进、对齐度、卡顿时长与歧路罚分实时折算；按掌握度从低到高排序，标红为优先补强 Top 3。
              </Text>
              <View style={styles.conceptList}>
                {sortedConcepts.map((item) => {
                  const isWeak = weakestTags.has(item.tag);
                  return (
                    <View
                      key={item.tag}
                      style={[styles.conceptItem, isWeak && styles.conceptItemWeak]}
                    >
                      <View style={styles.conceptRowTop}>
                        <View style={styles.conceptNameWrap}>
                          <Text style={styles.conceptName}>{item.label}</Text>
                          {isWeak && (
                            <View style={styles.weakTag}>
                              <Text style={styles.weakTagText}>薄弱优先</Text>
                            </View>
                          )}
                        </View>
                        <Text style={styles.conceptPct}>
                          {item.attempts > 0 ? pct(item.masteryProb) : '未练习'}
                        </Text>
                      </View>
                      <View style={styles.progressTrack}>
                        <View
                          style={[
                            styles.progressFill,
                            {
                              width: `${Math.round(item.masteryProb * 100)}%`,
                              backgroundColor: barColor(item.masteryProb, item.attempts),
                            },
                          ]}
                        />
                      </View>
                      <Text style={styles.conceptMeta}>
                        练习 {item.attempts} 次 · 歧路命中 {item.pitfallHits} 次 · 连续稳健{' '}
                        {item.streak} 次
                      </Text>
                    </View>
                  );
                })}
              </View>
            </View>

            {/* 4. 书写与思辨习惯仪表盘 */}
            <View style={styles.sectionCard}>
              <Text style={styles.sectionTitle}>书写与思辨习惯仪表盘</Text>
              <View style={styles.habitGrid}>
                <View style={styles.habitMetric}>
                  <Text style={styles.habitValue}>{hp.avgMomentum.toFixed(2)}</Text>
                  <Text style={styles.habitLabel}>平均书写动量</Text>
                  <Text style={styles.habitHint}>越高表示推导越流畅</Text>
                </View>
                <View style={styles.habitMetric}>
                  <Text style={styles.habitValue}>{pct(hp.avgEraseRatio)}</Text>
                  <Text style={styles.habitLabel}>单笔涂改/撤销率</Text>
                  <Text style={styles.habitHint}>偏高常伴随符号粗心</Text>
                </View>
                <View style={styles.habitMetric}>
                  <Text style={styles.habitValue}>{pct(hp.structuralPauseRatio)}</Text>
                  <Text style={styles.habitLabel}>结构边界长停比</Text>
                  <Text style={styles.habitHint}>等号/积分/行列式后停顿</Text>
                </View>
                <View style={styles.habitMetric}>
                  <Text style={styles.habitValue}>{pct(hp.deepThinkingRatio)}</Text>
                  <Text style={styles.habitLabel}>深度心算静音占比</Text>
                  <Text style={styles.habitHint}>受心算保护盾免打扰</Text>
                </View>
                <View style={styles.habitMetric}>
                  <Text style={styles.habitValue}>{pct(hp.pitfallFrequency)}</Text>
                  <Text style={styles.habitLabel}>歧路陷阱触发频次</Text>
                  <Text style={styles.habitHint}>含临界零点与漏项率</Text>
                </View>
                <View style={styles.habitMetric}>
                  <Text style={styles.habitValue}>
                    {hp.avgPauseZScore >= 0 ? '+' : ''}
                    {hp.avgPauseZScore.toFixed(2)}
                  </Text>
                  <Text style={styles.habitLabel}>个人停顿 Z 分均值</Text>
                  <Text style={styles.habitHint}>相对个人速度基线偏移</Text>
                </View>
              </View>
            </View>

            {/* 5. 最近会话摘要 */}
            {twin.recentSessions.length > 0 && (
              <View style={styles.sectionCard}>
                <Text style={styles.sectionTitle}>
                  近期练习记录（最近 {Math.min(8, twin.recentSessions.length)} 题）
                </Text>
                {[...twin.recentSessions]
                  .reverse()
                  .slice(0, 8)
                  .map((s) => (
                    <View key={s.sessionId} style={styles.sessionRow}>
                      <View style={styles.sessionMain}>
                        <Text numberOfLines={1} style={styles.sessionProblem}>
                          {s.problemKey}
                        </Text>
                        <Text style={styles.sessionSub}>
                          进度 {pct(s.finalStepProgress)} · 涂改率 {pct(s.erasePerStrokeRatio)} · 最高歧路{' '}
                          {pct(s.maxPitfallProb)}
                        </Text>
                      </View>
                      <Text style={styles.sessionTime}>
                        {new Date(s.capturedAt).toLocaleTimeString('zh-CN', { hour12: false })}
                      </Text>
                    </View>
                  ))}
              </View>
            )}
          </ScrollView>
        </View>
      </SafeAreaView>
    </Modal>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: '#f7faf8' },
  content: { flex: 1, width: '100%', maxWidth: 780, alignSelf: 'center', padding: 14 },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 10,
    flexWrap: 'wrap',
    marginBottom: 10,
  },
  headerTitleWrap: { flexDirection: 'row', alignItems: 'center', gap: 8, flexWrap: 'wrap' },
  headerActions: { flexDirection: 'row', alignItems: 'center', gap: 6 },
  title: { fontSize: 20, color: '#1e352f', fontWeight: '700' },
  gatewayBadge: {
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 12,
    backgroundColor: '#eaeff0',
    borderWidth: 1,
    borderColor: '#cbd7d3',
  },
  gatewayBadgeOnline: { backgroundColor: '#e6f4ec', borderColor: '#9ecab2' },
  gatewayText: { fontSize: 11.5, fontWeight: '600', color: '#27493e' },
  statusNote: {
    fontSize: 12.5,
    color: '#255043',
    backgroundColor: '#e9f4ee',
    padding: 9,
    borderRadius: 8,
    borderWidth: 1,
    borderColor: '#bdd9ca',
  },
  scrollBody: { gap: 12, paddingBottom: 24 },
  overviewGrid: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  statCard: {
    minWidth: 105,
    flexGrow: 1,
    backgroundColor: '#ffffff',
    borderRadius: 10,
    padding: 12,
    borderWidth: 1,
    borderColor: '#d9e5df',
    alignItems: 'center',
    justifyContent: 'center',
  },
  statCardWide: {
    minWidth: 220,
    flexGrow: 2,
    backgroundColor: '#ffffff',
    borderRadius: 10,
    padding: 12,
    borderWidth: 1,
    borderColor: '#d9e5df',
    gap: 4,
  },
  statValue: { fontSize: 24, fontWeight: '700', color: '#1f493e', fontVariant: ['tabular-nums'] },
  statLabel: { fontSize: 12, color: '#536861', marginTop: 2 },
  statSmallTitle: { fontSize: 12, color: '#536861', fontWeight: '600' },
  statHighlight: { fontSize: 15, fontWeight: '700', color: '#1d3b32' },
  statMeta: { fontSize: 12, color: '#4d645c' },
  sectionCard: {
    backgroundColor: '#ffffff',
    borderRadius: 10,
    padding: 14,
    borderWidth: 1,
    borderColor: '#d9e5df',
    gap: 8,
  },
  sectionHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
    flexWrap: 'wrap',
  },
  sectionTitle: { fontSize: 15.5, fontWeight: '700', color: '#1f3730' },
  sectionDesc: { fontSize: 12.5, color: '#51665f', lineHeight: 18 },
  sourceBadge: {
    paddingHorizontal: 9,
    paddingVertical: 3,
    borderRadius: 12,
    borderWidth: 1,
  },
  sourceCloud: { backgroundColor: '#e6f4ec', borderColor: '#98c7ae' },
  sourceLlm: { backgroundColor: '#eaf1fb', borderColor: '#aac4e8' },
  sourceOffline: { backgroundColor: '#f7f1e3', borderColor: '#dfc896' },
  sourceBadgeText: { fontSize: 11.5, fontWeight: '700', color: '#244138' },
  ctaButton: {
    minHeight: 44,
    borderRadius: 8,
    backgroundColor: '#244642',
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 14,
  },
  ctaDisabled: { opacity: 0.72 },
  ctaRow: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  ctaText: { color: '#ffffff', fontWeight: '600', fontSize: 14 },
  pressed: { opacity: 0.8 },
  adviceBody: { gap: 10, marginTop: 4 },
  adviceSummaryBox: {
    backgroundColor: '#edf6f1',
    borderRadius: 8,
    padding: 10,
    borderLeftWidth: 3,
    borderLeftColor: '#2d6a54',
  },
  adviceSummary: { fontSize: 14, fontWeight: '700', color: '#1d3e34', lineHeight: 20 },
  adviceBlock: { gap: 4 },
  adviceLabel: { fontSize: 12.5, fontWeight: '700', color: '#2c4c42' },
  adviceText: { fontSize: 13.5, color: '#334a42', lineHeight: 20 },
  planRow: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    gap: 8,
    padding: 9,
    borderRadius: 8,
    backgroundColor: '#f7faf8',
    borderWidth: 1,
    borderColor: '#dce7e1',
  },
  planRowDone: { backgroundColor: '#eef5f1', borderColor: '#c3dacd' },
  checkbox: {
    width: 18,
    height: 18,
    borderRadius: 4,
    borderWidth: 1.5,
    borderColor: '#3a6255',
    alignItems: 'center',
    justifyContent: 'center',
    marginTop: 1,
  },
  checkboxDone: { backgroundColor: '#2c6b53', borderColor: '#2c6b53' },
  checkboxMark: { color: '#ffffff', fontSize: 11, fontWeight: '700' },
  planText: { flex: 1, fontSize: 13, color: '#243a33', lineHeight: 19 },
  planTextDone: { textDecorationLine: 'line-through', color: '#6b7f78' },
  conceptList: { gap: 8 },
  conceptItem: {
    padding: 10,
    borderRadius: 8,
    backgroundColor: '#f9fbfa',
    borderWidth: 1,
    borderColor: '#e0eae5',
    gap: 5,
  },
  conceptItemWeak: { backgroundColor: '#fdf8f5', borderColor: '#e8c9bf' },
  conceptRowTop: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 6 },
  conceptNameWrap: { flexDirection: 'row', alignItems: 'center', gap: 6, flexShrink: 1 },
  conceptName: { fontSize: 13.5, fontWeight: '600', color: '#213831' },
  weakTag: {
    paddingHorizontal: 6,
    paddingVertical: 1,
    borderRadius: 4,
    backgroundColor: '#f6ddd6',
  },
  weakTagText: { fontSize: 10.5, fontWeight: '700', color: '#9c3625' },
  conceptPct: { fontSize: 13, fontWeight: '700', color: '#25443b', fontVariant: ['tabular-nums'] },
  progressTrack: { height: 6, borderRadius: 3, backgroundColor: '#e3ece8', overflow: 'hidden' },
  progressFill: { height: '100%', borderRadius: 3 },
  conceptMeta: { fontSize: 11.5, color: '#5a7068', fontVariant: ['tabular-nums'] },
  habitGrid: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  habitMetric: {
    minWidth: 145,
    flexGrow: 1,
    backgroundColor: '#f7faf8',
    borderRadius: 8,
    padding: 10,
    borderWidth: 1,
    borderColor: '#dfe9e4',
    gap: 2,
  },
  habitValue: { fontSize: 18, fontWeight: '700', color: '#1f473c', fontVariant: ['tabular-nums'] },
  habitLabel: { fontSize: 12.5, fontWeight: '600', color: '#284038' },
  habitHint: { fontSize: 11, color: '#61756e' },
  sessionRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
    paddingVertical: 8,
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderColor: '#dce6e0',
  },
  sessionMain: { flex: 1, gap: 2 },
  sessionProblem: { fontSize: 13, fontWeight: '600', color: '#203831' },
  sessionSub: { fontSize: 11.5, color: '#596e67', fontVariant: ['tabular-nums'] },
  sessionTime: { fontSize: 11.5, color: '#657872', fontVariant: ['tabular-nums'] },
});
