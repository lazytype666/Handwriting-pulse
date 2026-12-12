import { useEffect, useState } from 'react';
import {
  ActivityIndicator,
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
import {
  API_PROVIDER_PRESETS,
  clearUserApiConfig,
  getActiveApiStatusSummary,
  getEnvApiSummary,
  getUserApiConfig,
  hasUserCustomApiConfig,
  saveUserApiConfig,
  testApiConnection,
  type ApiConnectionTestResult,
  type ApiRoutingMode,
  type UserApiConfig,
} from '../config/apiConfig';
import { ActionButton } from './Controls';

interface ApiSettingsViewProps {
  onClose: () => void;
  onSaved?: () => void;
}

const MODE_OPTIONS: Array<{ value: ApiRoutingMode; label: string; desc: string }> = [
  { value: 'auto', label: '自动路由', desc: '托管后端优先，未配则走自填 API Key' },
  { value: 'direct_llm', label: '直连我的 Key', desc: '强制使用本页填写的大模型 API Key' },
  { value: 'hosted_gateway', label: '托管后端', desc: '通过自建 FastAPI 后端共享题谱缓存' },
];

/**
 * 客户端模型与 API Key 设置弹窗（BYOK）。
 *
 * 允许普通用户直接在安卓端填入自己的 OpenAI 兼容 API Key、切换主流模型预设、
 * 配置独立 VLM 或托管后端地址，并一键测试接口连通性。
 */
export function ApiSettingsView({ onClose, onSaved }: ApiSettingsViewProps) {
  const [draft, setDraft] = useState<UserApiConfig>(() => getUserApiConfig());
  const [showLlmKey, setShowLlmKey] = useState(false);
  const [showVlmKey, setShowVlmKey] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(() =>
    Boolean(
      draft.vlmBaseUrl ||
        draft.vlmApiKey ||
        draft.vlmModel ||
        draft.agentBackendUrl ||
        draft.edgeLlmUrl ||
        draft.mode === 'hosted_gateway',
    ),
  );
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<ApiConnectionTestResult | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const envSummary = getEnvApiSummary();
  const activeStatus = getActiveApiStatusSummary();
  const hasCustom = hasUserCustomApiConfig();

  useEffect(() => {
    setDraft(getUserApiConfig());
  }, []);

  function updateField<K extends keyof UserApiConfig>(field: K, value: UserApiConfig[K]) {
    setDraft((prev) => ({
      ...prev,
      [field]: value,
      ...(field === 'llmBaseUrl' || field === 'llmModel' || field === 'llmApiKey'
        ? { llmVisionStatus: 'unknown' as const }
        : {}),
      ...(field === 'vlmBaseUrl' || field === 'vlmModel' || field === 'vlmApiKey'
        ? { vlmVisionStatus: 'unknown' as const }
        : {}),
    }));
    setTestResult(null);
    setNotice(null);
  }

  async function handleSave() {
    if (saving) return;
    setSaving(true);
    setNotice(null);
    try {
      await saveUserApiConfig(draft);
      setNotice('配置已保存到本机并立即生效。建议点「测试连接」自动实测该模型是否支持直接识图。');
      onSaved?.();
    } finally {
      setSaving(false);
    }
  }

  async function handleClear() {
    if (saving) return;
    setSaving(true);
    setTestResult(null);
    try {
      const empty = await clearUserApiConfig();
      setDraft(empty);
      setNotice('已清空本机自填配置，恢复默认环境变量或纯离线模式。');
      onSaved?.();
    } finally {
      setSaving(false);
    }
  }

  async function handleTest(target: 'auto' | 'llm' | 'backend' = 'auto') {
    if (testing) return;
    setTesting(true);
    setTestResult(null);
    setNotice(null);
    try {
      const res = await testApiConnection(draft, target);
      setTestResult(res);
      if (res.ok) {
        const nextDraft: UserApiConfig = {
          ...draft,
          llmVisionStatus: res.visionStatus,
          ...(res.vlmVisionStatus ? { vlmVisionStatus: res.vlmVisionStatus } : {}),
        };
        setDraft(nextDraft);
        await saveUserApiConfig(nextDraft);
        onSaved?.();
      }
    } finally {
      setTesting(false);
    }
  }

  return (
    <Modal onRequestClose={onClose} statusBarTranslucent navigationBarTranslucent>
      <SafeAreaView style={styles.screen}>
        <KeyboardAvoidingView
          style={styles.flex}
          behavior={Platform.OS === 'ios' ? 'padding' : undefined}
        >
          <View style={styles.content}>
            <View style={styles.header}>
              <View style={styles.headerTitleWrap}>
                <Text accessibilityRole="header" style={styles.title}>
                  模型与 API 设置
                </Text>
                <View
                  style={[
                    styles.statusPill,
                    activeStatus.kind !== 'offline' && styles.statusPillOnline,
                  ]}
                >
                  <Text style={styles.statusPillText}>{activeStatus.label}</Text>
                </View>
              </View>
              <ActionButton label="返回画布" onPress={onClose} />
            </View>

            <ScrollView
              keyboardShouldPersistTaps="handled"
              contentContainerStyle={styles.scrollBody}
              showsVerticalScrollIndicator={false}
            >
              {/* 隐私说明 */}
              <View style={styles.privacyBanner}>
                <Text style={styles.privacyTitle}>本机安全存储（支持自带 API Key）</Text>
                <Text style={styles.privacyText}>
                  此处填写的 API Key 仅保存在当前手机的应用私有目录，直连你指定的服务商，绝不写入导出的笔迹 JSON 或匿名遥测。即使不填任何 Key，端侧双小模型与离线题谱仍可独立运行。
                </Text>
                {(envSummary.hasEnvBackend || envSummary.hasEnvLlm) && (
                  <Text style={styles.envHint}>
                    安装包默认自带：
                    {envSummary.hasEnvBackend ? `托管后端（${envSummary.envBackendUrl}）` : ''}
                    {envSummary.hasEnvBackend && envSummary.hasEnvLlm ? ' · ' : ''}
                    {envSummary.hasEnvLlm ? `内置模型（${envSummary.envLlmModel}）` : ''}
                    。你在此处填写后将优先使用本页配置。
                  </Text>
                )}
              </View>

              {/* 1. 路由模式 */}
              <View style={styles.card}>
                <Text style={styles.cardTitle}>连接方式</Text>
                <View style={styles.modeRow}>
                  {MODE_OPTIONS.map((opt) => {
                    const active = draft.mode === opt.value;
                    return (
                      <Pressable
                        key={opt.value}
                        accessibilityRole="radio"
                        accessibilityState={{ selected: active }}
                        onPress={() => {
                          updateField('mode', opt.value);
                          if (opt.value === 'hosted_gateway') setShowAdvanced(true);
                        }}
                        style={({ pressed }) => [
                          styles.modeChip,
                          active && styles.modeChipActive,
                          pressed && styles.pressed,
                        ]}
                      >
                        <Text style={[styles.modeChipLabel, active && styles.modeChipLabelActive]}>
                          {opt.label}
                        </Text>
                        <Text style={styles.modeChipDesc}>{opt.desc}</Text>
                      </Pressable>
                    );
                  })}
                </View>
              </View>

              {/* 2. 主模型 API Key 配置（BYOK） */}
              <View style={styles.card}>
                <Text style={styles.cardTitle}>自定义大模型 API（解题图谱 / 拍照识题 / 教练诊断）</Text>
                <Text style={styles.cardHelp}>
                  点下方常用服务商可一键填入地址与参考模型；任意模型是否支持拍照识图不再靠名字死规定，点击「测试连接」会实发探针图片自动检测并自动保存结果。
                </Text>

                <View style={styles.presetWrap}>
                  {API_PROVIDER_PRESETS.map((preset) => {
                    const selected =
                      draft.llmBaseUrl.trim() === preset.llmBaseUrl &&
                      draft.llmModel.trim() === preset.llmModel;
                    return (
                      <Pressable
                        key={preset.id}
                        accessibilityRole="button"
                        onPress={() => {
                          setDraft((prev) => ({
                            ...prev,
                            mode: prev.mode === 'hosted_gateway' ? 'direct_llm' : prev.mode,
                            llmBaseUrl: preset.llmBaseUrl,
                            llmModel: preset.llmModel,
                            llmVisionStatus: 'unknown',
                          }));
                          setTestResult(null);
                          setNotice(`已填入「${preset.label}」地址与参考模型，贴入 API Key 后点「测试连接」即可自动验明识图能力。`);
                        }}
                        style={({ pressed }) => [
                          styles.presetChip,
                          selected && styles.presetChipActive,
                          pressed && styles.pressed,
                        ]}
                      >
                        <Text style={[styles.presetLabel, selected && styles.presetLabelActive]}>
                          {preset.label}
                        </Text>
                      </Pressable>
                    );
                  })}
                </View>

                <Text style={styles.fieldLabel}>接口地址（OpenAI 兼容 Base URL）</Text>
                <TextInput
                  accessibilityLabel="大模型接口地址"
                  value={draft.llmBaseUrl}
                  onChangeText={(v) => updateField('llmBaseUrl', v)}
                  placeholder="例如 https://dashscope.aliyuncs.com/compatible-mode/v1"
                  placeholderTextColor="#8da097"
                  autoCapitalize="none"
                  autoCorrect={false}
                  keyboardType="url"
                  style={styles.input}
                />

                <Text style={styles.fieldLabel}>API Key</Text>
                <View style={styles.keyRow}>
                  <TextInput
                    accessibilityLabel="大模型 API Key"
                    value={draft.llmApiKey}
                    onChangeText={(v) => updateField('llmApiKey', v)}
                    placeholder="sk-xxxxxxxxxxxxxxxx"
                    placeholderTextColor="#8da097"
                    autoCapitalize="none"
                    autoCorrect={false}
                    secureTextEntry={!showLlmKey}
                    style={[styles.input, styles.keyInput]}
                  />
                  <Pressable
                    accessibilityRole="button"
                    onPress={() => setShowLlmKey((v) => !v)}
                    style={({ pressed }) => [styles.toggleBtn, pressed && styles.pressed]}
                  >
                    <Text style={styles.toggleBtnText}>{showLlmKey ? '隐藏' : '显示'}</Text>
                  </Pressable>
                </View>

                <Text style={styles.fieldLabel}>模型名称（Model）</Text>
                <TextInput
                  accessibilityLabel="模型名称"
                  value={draft.llmModel}
                  onChangeText={(v) => updateField('llmModel', v)}
                  placeholder="例如 qwen-vl-max / deepseek-chat / gpt-4o-mini"
                  placeholderTextColor="#8da097"
                  autoCapitalize="none"
                  autoCorrect={false}
                  style={styles.input}
                />
              </View>

              {/* 3. 高级选项折叠区 */}
              <View style={styles.card}>
                <Pressable
                  accessibilityRole="button"
                  onPress={() => setShowAdvanced((v) => !v)}
                  style={styles.advancedHeader}
                >
                  <Text style={styles.cardTitle}>
                    高级配置（独立识题 VLM / 托管后端 / 局域网 Ollama）
                  </Text>
                  <Text style={styles.advancedToggle}>{showAdvanced ? '收起 ▲' : '展开 ▼'}</Text>
                </Pressable>

                {showAdvanced && (
                  <View style={styles.advancedBody}>
                    <Text style={styles.subHeading}>独立托管后端（可选，推荐团队/多端共享题谱）</Text>
                    <Text style={styles.fieldLabel}>托管后端地址（FastAPI）</Text>
                    <TextInput
                      accessibilityLabel="托管后端地址"
                      value={draft.agentBackendUrl}
                      onChangeText={(v) => updateField('agentBackendUrl', v)}
                      placeholder="例如 http://192.168.1.10:8000 或 https://api.example.com"
                      placeholderTextColor="#8da097"
                      autoCapitalize="none"
                      autoCorrect={false}
                      keyboardType="url"
                      style={styles.input}
                    />

                    <Text style={styles.subHeading}>
                      独立视觉识题模型 VLM（可选，留空则自动复用上方多模态模型）
                    </Text>
                    <Text style={styles.fieldLabel}>VLM 接口地址</Text>
                    <TextInput
                      accessibilityLabel="VLM 接口地址"
                      value={draft.vlmBaseUrl}
                      onChangeText={(v) => updateField('vlmBaseUrl', v)}
                      placeholder="留空默认复用上方 Base URL"
                      placeholderTextColor="#8da097"
                      autoCapitalize="none"
                      autoCorrect={false}
                      keyboardType="url"
                      style={styles.input}
                    />

                    <Text style={styles.fieldLabel}>VLM API Key</Text>
                    <View style={styles.keyRow}>
                      <TextInput
                        accessibilityLabel="VLM API Key"
                        value={draft.vlmApiKey}
                        onChangeText={(v) => updateField('vlmApiKey', v)}
                        placeholder="留空默认复用上方 API Key"
                        placeholderTextColor="#8da097"
                        autoCapitalize="none"
                        autoCorrect={false}
                        secureTextEntry={!showVlmKey}
                        style={[styles.input, styles.keyInput]}
                      />
                      <Pressable
                        accessibilityRole="button"
                        onPress={() => setShowVlmKey((v) => !v)}
                        style={({ pressed }) => [styles.toggleBtn, pressed && styles.pressed]}
                      >
                        <Text style={styles.toggleBtnText}>{showVlmKey ? '隐藏' : '显示'}</Text>
                      </Pressable>
                    </View>

                    <Text style={styles.fieldLabel}>VLM 模型名称</Text>
                    <TextInput
                      accessibilityLabel="VLM 模型名称"
                      value={draft.vlmModel}
                      onChangeText={(v) => updateField('vlmModel', v)}
                      placeholder="例如 qwen-vl-max / glm-4v-flash"
                      placeholderTextColor="#8da097"
                      autoCapitalize="none"
                      autoCorrect={false}
                      style={styles.input}
                    />

                    <Text style={styles.subHeading}>局域网 / 本机离线小模型（可选，Ollama / llama.cpp）</Text>
                    <Text style={styles.fieldLabel}>本地模型地址</Text>
                    <TextInput
                      accessibilityLabel="本地小模型地址"
                      value={draft.edgeLlmUrl}
                      onChangeText={(v) => updateField('edgeLlmUrl', v)}
                      placeholder="例如 http://192.168.1.10:11434 或 http://auto:11434"
                      placeholderTextColor="#8da097"
                      autoCapitalize="none"
                      autoCorrect={false}
                      keyboardType="url"
                      style={styles.input}
                    />
                    <Text style={styles.fieldLabel}>本地模型名称</Text>
                    <TextInput
                      accessibilityLabel="本地小模型名称"
                      value={draft.edgeLlmModel}
                      onChangeText={(v) => updateField('edgeLlmModel', v)}
                      placeholder="默认 qwen2-math:1.5b"
                      placeholderTextColor="#8da097"
                      autoCapitalize="none"
                      autoCorrect={false}
                      style={styles.input}
                    />
                  </View>
                )}
              </View>

              {/* 测试与保存反馈 */}
              {testResult && (
                <View
                  style={[
                    styles.resultBox,
                    testResult.ok ? styles.resultBoxOk : styles.resultBoxErr,
                  ]}
                >
                  <Text
                    style={[
                      styles.resultText,
                      testResult.ok ? styles.resultTextOk : styles.resultTextErr,
                    ]}
                  >
                    {testResult.ok ? '✓ ' : '✕ '}
                    {testResult.message}
                  </Text>
                </View>
              )}
              {notice && <Text style={styles.noticeText}>{notice}</Text>}

              {/* 底部动作栏 */}
              <View style={styles.actionsRow}>
                <Pressable
                  accessibilityRole="button"
                  disabled={testing}
                  onPress={() => {
                    void handleTest('auto');
                  }}
                  style={({ pressed }) => [
                    styles.secondaryBtn,
                    testing && styles.btnDisabled,
                    pressed && styles.pressed,
                  ]}
                >
                  {testing ? (
                    <View style={styles.inlineRow}>
                      <ActivityIndicator size="small" color="#1e5c45" />
                      <Text style={styles.secondaryBtnText}>测试中…</Text>
                    </View>
                  ) : (
                    <Text style={styles.secondaryBtnText}>测试连接</Text>
                  )}
                </Pressable>

                {hasCustom && (
                  <Pressable
                    accessibilityRole="button"
                    disabled={saving}
                    onPress={() => {
                      void handleClear();
                    }}
                    style={({ pressed }) => [
                      styles.dangerBtn,
                      saving && styles.btnDisabled,
                      pressed && styles.pressed,
                    ]}
                  >
                    <Text style={styles.dangerBtnText}>清空配置</Text>
                  </Pressable>
                )}

                <Pressable
                  accessibilityRole="button"
                  disabled={saving}
                  onPress={() => {
                    void handleSave();
                  }}
                  style={({ pressed }) => [
                    styles.primaryBtn,
                    saving && styles.btnDisabled,
                    pressed && styles.pressed,
                  ]}
                >
                  <Text style={styles.primaryBtnText}>{saving ? '保存中…' : '保存并生效'}</Text>
                </Pressable>
              </View>
            </ScrollView>
          </View>
        </KeyboardAvoidingView>
      </SafeAreaView>
    </Modal>
  );
}

const styles = StyleSheet.create({
  flex: { flex: 1 },
  screen: { flex: 1, backgroundColor: '#f7faf8' },
  content: { flex: 1, width: '100%', maxWidth: 780, alignSelf: 'center', padding: 14 },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
    paddingBottom: 10,
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderColor: '#ccd8d2',
  },
  headerTitleWrap: { flexDirection: 'row', alignItems: 'center', gap: 8, flexShrink: 1, flexWrap: 'wrap' },
  title: { fontSize: 18, fontWeight: '700', color: '#20382f' },
  statusPill: {
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 12,
    backgroundColor: '#eef3f1',
    borderWidth: 1,
    borderColor: '#ccd8d2',
  },
  statusPillOnline: {
    backgroundColor: '#e6f4ec',
    borderColor: '#a7d3bc',
  },
  statusPillText: { fontSize: 11.5, fontWeight: '600', color: '#27473d' },
  scrollBody: { paddingVertical: 12, gap: 12, paddingBottom: 32 },
  privacyBanner: {
    backgroundColor: '#eef6f2',
    borderRadius: 10,
    borderWidth: 1,
    borderColor: '#c3dfd1',
    padding: 12,
    gap: 4,
  },
  privacyTitle: { fontSize: 13.5, fontWeight: '700', color: '#1d4d3a' },
  privacyText: { fontSize: 12.5, lineHeight: 18, color: '#33594a' },
  envHint: { fontSize: 12, lineHeight: 17, color: '#456a5b', marginTop: 4 },
  card: {
    backgroundColor: '#ffffff',
    borderRadius: 10,
    borderWidth: 1,
    borderColor: '#d7e3dd',
    padding: 13,
    gap: 8,
  },
  cardTitle: { fontSize: 14.5, fontWeight: '700', color: '#20382f', flexShrink: 1 },
  cardHelp: { fontSize: 12.5, lineHeight: 18, color: '#53685f' },
  modeRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  modeChip: {
    flexGrow: 1,
    flexBasis: 160,
    borderWidth: 1,
    borderColor: '#cddad4',
    borderRadius: 8,
    padding: 9,
    backgroundColor: '#f8fbf9',
    gap: 2,
  },
  modeChipActive: {
    borderColor: '#2f7a5b',
    backgroundColor: '#eaf6f0',
  },
  modeChipLabel: { fontSize: 13, fontWeight: '700', color: '#324b41' },
  modeChipLabelActive: { color: '#1b5a40' },
  modeChipDesc: { fontSize: 11.5, color: '#5b7067', lineHeight: 16 },
  presetWrap: { flexDirection: 'row', flexWrap: 'wrap', gap: 6, marginTop: 2 },
  presetChip: {
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 14,
    borderWidth: 1,
    borderColor: '#cbd8d2',
    backgroundColor: '#f4f8f6',
  },
  presetChipActive: {
    borderColor: '#2f7a5b',
    backgroundColor: '#e4f3eb',
  },
  presetLabel: { fontSize: 12, fontWeight: '600', color: '#355046' },
  presetLabelActive: { color: '#1b5a40' },
  fieldLabel: { fontSize: 12.5, fontWeight: '600', color: '#334d42', marginTop: 4 },
  input: {
    borderWidth: 1,
    borderColor: '#c6d5ce',
    borderRadius: 8,
    paddingHorizontal: 10,
    paddingVertical: 9,
    fontSize: 13.5,
    color: '#1b2e26',
    backgroundColor: '#fbfdfc',
  },
  keyRow: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  keyInput: { flex: 1 },
  toggleBtn: {
    paddingHorizontal: 12,
    paddingVertical: 10,
    borderRadius: 8,
    borderWidth: 1,
    borderColor: '#c6d5ce',
    backgroundColor: '#f2f7f4',
  },
  toggleBtnText: { fontSize: 12.5, fontWeight: '600', color: '#2b4a3e' },
  advancedHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
  },
  advancedToggle: { fontSize: 12.5, fontWeight: '600', color: '#2f7a5b' },
  advancedBody: { gap: 6, paddingTop: 4 },
  subHeading: {
    fontSize: 12.5,
    fontWeight: '700',
    color: '#2c5a47',
    marginTop: 10,
    paddingTop: 8,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderColor: '#dde8e2',
  },
  resultBox: {
    borderRadius: 8,
    borderWidth: 1,
    padding: 10,
  },
  resultBoxOk: { backgroundColor: '#eaf6f0', borderColor: '#9fd0b7' },
  resultBoxErr: { backgroundColor: '#fdf0ee', borderColor: '#e3b2aa' },
  resultText: { fontSize: 13, lineHeight: 19 },
  resultTextOk: { color: '#1b5a40' },
  resultTextErr: { color: '#9c3728' },
  noticeText: { fontSize: 12.5, color: '#24664b', paddingHorizontal: 2 },
  actionsRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'flex-end',
    flexWrap: 'wrap',
    gap: 8,
    marginTop: 4,
  },
  inlineRow: { flexDirection: 'row', alignItems: 'center', gap: 6 },
  secondaryBtn: {
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 8,
    borderWidth: 1,
    borderColor: '#8eb8a4',
    backgroundColor: '#eef7f2',
  },
  secondaryBtnText: { fontSize: 13.5, fontWeight: '600', color: '#1e5c45' },
  dangerBtn: {
    paddingHorizontal: 13,
    paddingVertical: 10,
    borderRadius: 8,
    borderWidth: 1,
    borderColor: '#e0b6af',
    backgroundColor: '#fdf2f0',
  },
  dangerBtnText: { fontSize: 13.5, fontWeight: '600', color: '#a53a2a' },
  primaryBtn: {
    paddingHorizontal: 18,
    paddingVertical: 10,
    borderRadius: 8,
    backgroundColor: '#26684d',
  },
  primaryBtnText: { fontSize: 13.5, fontWeight: '700', color: '#ffffff' },
  btnDisabled: { opacity: 0.6 },
  pressed: { opacity: 0.78 },
});
