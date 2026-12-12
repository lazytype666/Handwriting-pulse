import * as FileSystem from 'expo-file-system/legacy';
import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Image,
  Keyboard,
  KeyboardAvoidingView,
  Modal,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { getApiCapabilitySnapshot, subscribeApiConfig } from '../config/apiConfig';
import {
  parseLatexBlocks,
  SAMPLE_PROBLEMS,
  type HandwritingPulseEngine,
} from '../engine';
import { VISION_UNSUPPORTED_ERROR_CODE } from '../engine/problemIngestor';
import {
  captureProblemForIngest,
  IS_EXPO_GO,
  recognizeRawTextWithMlKit,
  type OcrSource,
} from '../ocr';
import { latexToReadableMath } from '../utils/mathFormat';
import { ActionButton } from './Controls';
import { MathFormulaView, MathRichText } from './MathFormulaText';

type Props = {
  question: string;
  questionImageUri?: string | null;
  engine?: HandwritingPulseEngine;
  onSave: (value: string, imageUri?: string | null) => void;
  onOpenSettings?: () => void;
  onClose: () => void;
};
type Message = { kind: 'info' | 'error'; text: string };

const OCR_SOURCE_LABEL: Record<string, string> = {
  vlm_local: '本地视觉模型提取 LaTeX',
  vlm_cloud: '多模态模型直接识图提取 LaTeX',
  mlkit_llm_refined: '本机离线 OCR + 大模型精准修复 LaTeX',
  mlkit_local: '设备端 ML Kit 离线识别',
};

async function persistProblemPhoto(srcUri: string): Promise<string> {
  const docDir = FileSystem.documentDirectory;
  if (!docDir || !srcUri || srcUri.startsWith(docDir + 'problem-photos/')) return srcUri;
  const photoDir = docDir + 'problem-photos/';
  try {
    const dirInfo = await FileSystem.getInfoAsync(photoDir);
    if (!dirInfo.exists) {
      await FileSystem.makeDirectoryAsync(photoDir, { intermediates: true });
    }
    const dest = `${photoDir}problem-${Date.now()}.jpg`;
    await FileSystem.copyAsync({ from: srcUri, to: dest });
    return dest;
  } catch {
    return srcUri;
  }
}

export function QuestionEditor({
  question,
  questionImageUri = null,
  engine,
  onSave,
  onOpenSettings,
  onClose,
}: Props) {
  const [draft, setDraft] = useState(question);
  const [photoUri, setPhotoUri] = useState<string | null>(questionImageUri);
  const [busy, setBusy] = useState<OcrSource | 'retry' | null>(null);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [consecutiveFailures, setConsecutiveFailures] = useState(0);
  const [message, setMessage] = useState<Message | null>(null);
  const [lastCropped, setLastCropped] = useState<{ source: OcrSource; uri: string } | null>(null);
  const [cap, setCap] = useState(() => getApiCapabilitySnapshot());
  const running = useRef(false);

  useEffect(() => {
    setCap(getApiCapabilitySnapshot());
    return subscribeApiConfig(() => {
      setCap(getApiCapabilitySnapshot());
    });
  }, []);

  useEffect(() => {
    if (!busy) {
      setElapsedSec(0);
      return;
    }
    const started = Date.now();
    const timer = setInterval(() => {
      setElapsedSec(Math.max(1, Math.floor((Date.now() - started) / 1000)));
    }, 500);
    return () => clearInterval(timer);
  }, [busy]);

  const previewBlocks = useMemo(() => parseLatexBlocks(draft.trim()), [draft]);
  const cacheOverview = useMemo(
    () => (draft.trim() && engine ? engine.getProblemCacheOverview(draft) : null),
    [draft, engine],
  );

  async function recognize(source: OcrSource, reuseCroppedUri?: string) {
    if (running.current) return;
    running.current = true;
    Keyboard.dismiss();
    setMessage(null);
    setBusy(reuseCroppedUri ? 'retry' : source);
    try {
      const captured = await captureProblemForIngest(source, reuseCroppedUri);
      if (captured === null) return;
      const stablePhotoUri = await persistProblemPhoto(captured.uri);
      setPhotoUri(stablePhotoUri);
      setLastCropped({ source, uri: stablePhotoUri });

      let recognizedText = captured.mlkitText ?? '';
      let sourceNote = OCR_SOURCE_LABEL.mlkit_local;

      if (engine) {
        if (captured.mode === 'vlm_only') {
          try {
            const ingested = await engine.ingestProblemDraftFromImage(stablePhotoUri);
            recognizedText = ingested.problemText;
            sourceNote = cap.hostedGateway
              ? '托管识题网关提取 LaTeX'
              : (ingested.ocrSource && OCR_SOURCE_LABEL[ingested.ocrSource]) ||
                OCR_SOURCE_LABEL.vlm_cloud;
          } catch (vlmErr) {
            const errMsg = vlmErr instanceof Error ? vlmErr.message : String(vlmErr);
            // 若实测当前模型不支持直接传图，在独立 APK 上无缝接管本机 ML Kit + 当前大模型 LaTeX 修复
            if (errMsg.includes(VISION_UNSUPPORTED_ERROR_CODE) && !IS_EXPO_GO) {
              const rawMlkit = await recognizeRawTextWithMlKit(stablePhotoUri);
              if (!rawMlkit.trim()) {
                throw new Error(
                  '当前模型实测不支持直接识图，本机离线 OCR 也未读出清晰文字，请拉近拍清题目或前往「设置」补充支持识图的模型。',
                );
              }
              const repaired = await engine.ingestProblemDraftFromOcr(rawMlkit);
              recognizedText = repaired.problemText;
              sourceNote =
                (repaired.ocrSource && OCR_SOURCE_LABEL[repaired.ocrSource]) ||
                OCR_SOURCE_LABEL.mlkit_llm_refined;
            } else {
              throw vlmErr;
            }
          }
        } else if (captured.mlkitText) {
          const ingested = await engine.ingestProblemDraftFromOcr(captured.mlkitText);
          recognizedText = ingested.problemText;
          sourceNote =
            (ingested.ocrSource && OCR_SOURCE_LABEL[ingested.ocrSource]) || sourceNote;
        }
      }

      if (!recognizedText.trim()) {
        throw new Error('未能提取出有效题干，请让题目占满画面或保持清晰后重试。');
      }

      setDraft((previous) => {
        const head = previous.trimEnd();
        return head ? head + '\n\n' + recognizedText : recognizedText;
      });
      setLastCropped(null);
      setConsecutiveFailures(0);
      setCap(getApiCapabilitySnapshot());
      setMessage({
        kind: 'info',
        text: `已通过「${sourceNote}」填入预览并保留原题照片。核对公式无误后点「完成」，原题照片将自动悬浮在画布上供对照，后台同步编译解题图谱。`,
      });
    } catch (error) {
      const nextFails = consecutiveFailures + 1;
      setConsecutiveFailures(nextFails);
      const rawMsg = error instanceof Error ? error.message : '识别失败，请重试。';
      const baseMsg = rawMsg.replace(VISION_UNSUPPORTED_ERROR_CODE + ':', '');
      setMessage({
        kind: 'error',
        text:
          nextFails >= 2
            ? `${baseMsg}（已连续失败 ${nextFails} 次，可直接在下方粘贴题干或前往「设置」切换/补充支持识图的模型。）`
            : baseMsg,
      });
    } finally {
      running.current = false;
      setBusy(null);
    }
  }

  return (
    <Modal transparent onRequestClose={onClose} statusBarTranslucent navigationBarTranslucent>
      <SafeAreaView style={styles.backdrop}>
        <KeyboardAvoidingView
          style={styles.available}
          behavior={Platform.OS === 'ios' ? 'padding' : undefined}
        >
          <ScrollView keyboardShouldPersistTaps="handled" contentContainerStyle={styles.align}>
            <View style={styles.card} accessibilityViewIsModal>
              <Text accessibilityRole="header" style={styles.heading}>
                题干与解题图谱
              </Text>
              <Text style={styles.help}>
                可拍照/选图裁剪识题（原图支持悬浮在画布上对照），或粘贴数学题目（支持 $...$ / $$...$$ 公式）；点「完成」后后台静默编译步骤图谱与防剧透提示。
              </Text>
              <View style={styles.ocrRow}>
                <ActionButton
                  label={
                    busy === 'camera'
                      ? `识别中${elapsedSec > 0 ? ` ${elapsedSec}s` : ''}…`
                      : '拍照识题'
                  }
                  disabled={busy !== null}
                  onPress={() => {
                    void recognize('camera');
                  }}
                />
                <ActionButton
                  label={
                    busy === 'library'
                      ? `识别中${elapsedSec > 0 ? ` ${elapsedSec}s` : ''}…`
                      : '相册识题'
                  }
                  disabled={busy !== null}
                  onPress={() => {
                    void recognize('library');
                  }}
                />
                {lastCropped && message?.kind === 'error' && (
                  <ActionButton
                    label={
                      busy === 'retry'
                        ? `重识中${elapsedSec > 0 ? ` ${elapsedSec}s` : ''}…`
                        : '用原裁剪图重识'
                    }
                    disabled={busy !== null}
                    onPress={() => {
                      void recognize(lastCropped.source, lastCropped.uri);
                    }}
                  />
                )}
              </View>

              {/* 实时准确的模型与识图状态条（绝不再对已配置 LLM 误报“尚未配置”） */}
              {cap.hostedGateway ? (
                <Text style={styles.gatewayBanner}>
                  已接入托管网关（隐藏客户端 API Key · 自动复用云端共享解题图谱缓存）
                </Text>
              ) : cap.vlmDirectReady ? (
                <View style={styles.readyBox}>
                  <Text style={styles.readyText}>
                    {cap.vlmVisionStatus === 'supported'
                      ? `已就绪：当前模型（${cap.vlmModel}）已实测支持直接识图，可直接拍照提取精准 LaTeX 与解题图谱。`
                      : `已配置模型（${cap.vlmModel}）：首次拍照或前往「设置」点「测试连接」会自动实测该模型是否支持直接识图${IS_EXPO_GO ? '' : '（若仅支持纯文本将自动切本机离线 OCR + 大模型 LaTeX 修复）'}。`}
                  </Text>
                  {onOpenSettings && cap.vlmVisionStatus !== 'supported' && (
                    <ActionButton label="去测识图能力" onPress={onOpenSettings} />
                  )}
                </View>
              ) : cap.llmConfigured ? (
                <View style={styles.infoBox}>
                  <Text style={styles.infoText}>
                    {IS_EXPO_GO
                      ? `已配置推理模型（${cap.llmModel}）用于解题图谱与提示；实测该模型暂不支持直接传图，如需拍照识题请前往「设置」高级区补充支持识图的 VLM 模型。`
                      : `已配置推理模型（${cap.llmModel}，实测不支持直接传图）：拍照时将自动采用「本机离线 ML Kit OCR + ${cap.llmModel} 精准修复 LaTeX」；如需纯图直识也可在「设置」补充 VLM。`}
                  </Text>
                  {onOpenSettings && (
                    <ActionButton label="设置 / 补充识图模型" onPress={onOpenSettings} />
                  )}
                </View>
              ) : (
                <View style={styles.noticeBox}>
                  <Text style={styles.notice}>
                    {IS_EXPO_GO
                      ? '尚未配置模型 API Key 或托管网关。填入你自己的 API Key 并测速即可解锁拍照识题与专属图谱，或直接加载下方离线示例。'
                      : '尚未配置在线 API Key 或托管网关，当前拍照将走本机离线 ML Kit OCR 与离线提示；填入自己的 API Key 可显著提升 LaTeX 公式识别与解题图谱精度。'}
                  </Text>
                  {onOpenSettings && (
                    <ActionButton label="填入我的 API Key" onPress={onOpenSettings} />
                  )}
                </View>
              )}

              {message && (
                <Text
                  accessibilityLiveRegion="polite"
                  style={[styles.message, message.kind === 'error' && styles.error]}
                >
                  {message.text}
                </Text>
              )}

              {photoUri && (
                <View style={styles.photoPreviewRow}>
                  <Image source={{ uri: photoUri }} style={styles.photoThumb} resizeMode="contain" />
                  <View style={styles.photoMeta}>
                    <Text style={styles.photoTitle}>已保存裁剪原题照片</Text>
                    <Text style={styles.photoSub}>
                      点「完成」后将自动以悬浮窗形式挂在画布上，可拖拽移动、缩放或收起。
                    </Text>
                    <View style={styles.photoActions}>
                      <ActionButton label="移除原图" onPress={() => setPhotoUri(null)} />
                    </View>
                  </View>
                </View>
              )}

              <View style={styles.sampleSection}>
                <Text style={styles.sampleTitle}>快速加载示例题目（离线自带图谱）：</Text>
                <View style={styles.sampleWrap}>
                  {SAMPLE_PROBLEMS.map((sample) => {
                    const active = draft.trim() === sample.problemText;
                    return (
                      <Pressable
                        key={sample.id}
                        accessibilityRole="button"
                        onPress={() => {
                          setDraft(sample.problemText);
                          setPhotoUri(null);
                        }}
                        style={({ pressed }) => [
                          styles.sampleChip,
                          active && styles.sampleChipActive,
                          pressed && styles.pressed,
                        ]}
                      >
                        <Text
                          style={[
                            styles.sampleChipText,
                            active && styles.sampleChipTextActive,
                          ]}
                        >
                          {sample.category} · {sample.label}
                        </Text>
                      </Pressable>
                    );
                  })}
                </View>
              </View>
              <TextInput
                accessibilityLabel="题干文本"
                multiline
                value={draft}
                onChangeText={setDraft}
                placeholder="在这里粘贴数学题目、拍照识别，或点击上方示例快速填入"
                placeholderTextColor="#667875"
                textAlignVertical="top"
                style={styles.input}
              />
              {previewBlocks.length > 0 && (
                <View style={styles.previewBox}>
                  <Text style={styles.previewTitle}>
                    题干排版预览（核对公式无误后点「完成」）
                  </Text>
                  <View style={styles.blockWrap}>
                    {previewBlocks.map((b, idx) =>
                      b.type === 'text' ? (
                        <Text key={idx} style={styles.previewText}>
                          {b.content}
                        </Text>
                      ) : (
                        <View
                          key={idx}
                          style={[
                            styles.formulaChip,
                            b.type === 'display_formula' && styles.displayFormulaChip,
                          ]}
                        >
                          <MathFormulaView
                            latex={b.content}
                            fontSize={b.type === 'display_formula' ? 16 : 14.5}
                            display={b.type === 'display_formula'}
                          />
                        </View>
                      ),
                    )}
                  </View>
                </View>
              )}
              {cacheOverview?.cached && (
                <View style={styles.cacheBox}>
                  <Text style={styles.cacheTitle}>
                    解题图谱已缓存（
                    {cacheOverview.sourceMode === 'edge_offline'
                      ? '本地数学模型/离线图谱'
                      : '云端商用模型预温'}
                    ）：{cacheOverview.stepCount} 步路线 · {cacheOverview.pitfallCount} 条专属陷阱检查
                    {cacheOverview.hasSealedAnswer ? ' · 答案已封存' : ''}
                  </Text>
                  {cacheOverview.stepGoals.slice(0, 3).map((goal, idx) => (
                    <MathRichText
                      key={idx}
                      text={`· 步骤 ${idx + 1}：${latexToReadableMath(goal)}`}
                      fontSize={12.5}
                      color="#31584c"
                    />
                  ))}
                </View>
              )}
              <View style={styles.actions}>
                <ActionButton
                  label="清空"
                  disabled={busy !== null}
                  onPress={() => {
                    setDraft('');
                    setPhotoUri(null);
                  }}
                />
                <ActionButton label="取消" onPress={onClose} />
                <ActionButton
                  label="完成"
                  primary
                  disabled={busy !== null}
                  onPress={() => {
                    Keyboard.dismiss();
                    onSave(draft.trim(), photoUri);
                  }}
                />
              </View>
            </View>
          </ScrollView>
        </KeyboardAvoidingView>
      </SafeAreaView>
    </Modal>
  );
}

const styles = StyleSheet.create({
  backdrop: { flex: 1, backgroundColor: 'rgba(18,35,32,0.30)' },
  available: { flex: 1 },
  align: { padding: 12, alignItems: 'center' },
  card: {
    width: '100%',
    maxWidth: 640,
    padding: 16,
    borderRadius: 10,
    backgroundColor: '#fff',
    gap: 10,
  },
  heading: { fontSize: 19, fontWeight: '700', color: '#203631' },
  help: { color: '#4b605b', fontSize: 13.5, lineHeight: 20 },
  ocrRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  gatewayBanner: {
    color: '#1e5240',
    backgroundColor: '#e7f5ee',
    borderRadius: 6,
    borderWidth: 1,
    borderColor: '#b7dcc8',
    paddingHorizontal: 10,
    paddingVertical: 7,
    fontSize: 12.5,
    fontWeight: '600',
  },
  readyBox: {
    backgroundColor: '#e8f5ee',
    borderRadius: 6,
    borderWidth: 1,
    borderColor: '#b7dcc8',
    padding: 9,
    gap: 6,
    alignItems: 'flex-start',
  },
  readyText: {
    color: '#1e5240',
    fontSize: 12.5,
    lineHeight: 18,
  },
  infoBox: {
    backgroundColor: '#eef5f8',
    borderRadius: 6,
    borderWidth: 1,
    borderColor: '#bfd7e4',
    padding: 9,
    gap: 6,
    alignItems: 'flex-start',
  },
  infoText: {
    color: '#21495e',
    fontSize: 12.5,
    lineHeight: 18,
  },
  noticeBox: {
    backgroundColor: '#fbf3df',
    borderRadius: 6,
    padding: 9,
    gap: 8,
    alignItems: 'flex-start',
  },
  notice: {
    color: '#6a5220',
    fontSize: 13,
    lineHeight: 19,
  },
  photoPreviewRow: {
    flexDirection: 'row',
    gap: 10,
    padding: 8,
    borderRadius: 8,
    backgroundColor: '#f5f9f7',
    borderWidth: 1,
    borderColor: '#d2e2da',
    alignItems: 'center',
  },
  photoThumb: {
    width: 96,
    height: 68,
    borderRadius: 6,
    backgroundColor: '#e9f0ec',
  },
  photoMeta: { flex: 1, gap: 4 },
  photoTitle: { fontSize: 12.5, fontWeight: '700', color: '#203b31' },
  photoSub: { fontSize: 11.5, lineHeight: 16, color: '#4d655c' },
  photoActions: { flexDirection: 'row', marginTop: 2 },
  message: { color: '#245044', fontSize: 13, lineHeight: 19 },
  error: { color: '#822e21' },
  sampleSection: { gap: 6 },
  sampleTitle: { fontSize: 12.5, fontWeight: '600', color: '#2b4740' },
  sampleWrap: { flexDirection: 'row', flexWrap: 'wrap', gap: 6 },
  sampleChip: {
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 14,
    backgroundColor: '#eff5f2',
    borderWidth: 1,
    borderColor: '#d0dfd8',
  },
  sampleChipActive: { backgroundColor: '#244642', borderColor: '#244642' },
  sampleChipText: { fontSize: 12, color: '#244038', fontWeight: '600' },
  sampleChipTextActive: { color: '#ffffff' },
  pressed: { opacity: 0.65 },
  input: {
    minHeight: 85,
    maxHeight: 160,
    borderRadius: 6,
    borderWidth: 1,
    borderColor: '#879b95',
    padding: 10,
    color: '#1b302a',
    backgroundColor: '#fcfdfc',
    fontSize: 15.5,
  },
  previewBox: {
    padding: 9,
    borderRadius: 6,
    backgroundColor: '#f6faf8',
    borderWidth: 1,
    borderColor: '#d6e4dd',
    gap: 5,
  },
  previewTitle: { fontSize: 12, fontWeight: '700', color: '#2b5245' },
  blockWrap: { flexDirection: 'row', flexWrap: 'wrap', alignItems: 'center', gap: 4 },
  previewText: { fontSize: 13, color: '#23352f', lineHeight: 19 },
  formulaChip: {
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 6,
    backgroundColor: '#e8f1ec',
    borderWidth: 1,
    borderColor: '#bdd2c8',
  },
  displayFormulaChip: {
    width: '100%',
    alignItems: 'center',
    paddingVertical: 8,
  },
  cacheBox: {
    padding: 9,
    borderRadius: 6,
    backgroundColor: '#eef6f2',
    borderWidth: 1,
    borderColor: '#b7d2c5',
    gap: 2,
  },
  cacheTitle: { fontSize: 12.5, fontWeight: '700', color: '#1e4d40' },
  actions: { flexDirection: 'row', flexWrap: 'wrap', justifyContent: 'flex-end', gap: 8 },
});
