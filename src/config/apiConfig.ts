import * as FileSystem from 'expo-file-system/legacy';
import { isLocalModelUrl, resolveChatEndpoint, resolveDevHostUrl } from '../hints/safety';

const API_CONFIG_FILE = 'inkpulse-user-api-config.json';
const TEST_TIMEOUT_MS = 14000;

/** 32x32 合法白底红块 PNG，用于实测目标 API 是否支持 OpenAI vision image_url 识图协议 */
const VISION_PROBE_DATA_URL =
  'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAPklEQVR42mP8//8/Ay0BEwONwagFA28BC6bQXU1Nso1Tvn59NA5GLRi1YNSCUQtGLRi1gBzAONqyG7WAYgAAhbMJOz7uEB0AAAAASUVORK5CYII=';

export type ApiRoutingMode = 'auto' | 'direct_llm' | 'hosted_gateway';
export type VisionCapabilityState = 'unknown' | 'supported' | 'unsupported';

export interface UserApiConfig {
  mode: ApiRoutingMode;
  llmBaseUrl: string;
  llmApiKey: string;
  llmModel: string;
  /** 主模型识图实测状态：绝不由模型名死规定，通过实际发送探针图片检测 */
  llmVisionStatus: VisionCapabilityState;
  vlmBaseUrl: string;
  vlmApiKey: string;
  vlmModel: string;
  /** 独立 VLM 识图实测状态 */
  vlmVisionStatus: VisionCapabilityState;
  agentBackendUrl: string;
  edgeLlmUrl: string;
  edgeLlmModel: string;
  updatedAt: number;
}

export interface ApiProviderPreset {
  id: string;
  label: string;
  note: string;
  llmBaseUrl: string;
  llmModel: string;
}

export interface EffectiveLlmConfig {
  base: string;
  apiKey: string;
  model: string;
  source: 'user' | 'env';
}

export interface EffectiveVlmConfig {
  base: string;
  apiKey?: string;
  model: string;
  isLocal: boolean;
  source: 'user' | 'env';
  targetSlot: 'llm' | 'vlm' | 'env';
  visionStatus: VisionCapabilityState;
}

export interface EffectiveEdgeLlmConfig {
  base: string;
  model: string;
  source: 'user' | 'env';
}

export interface ApiCapabilitySnapshot {
  hostedGateway: boolean;
  llmConfigured: boolean;
  llmModel: string;
  llmSource: 'user' | 'env' | null;
  vlmDirectReady: boolean;
  vlmModel: string;
  vlmVisionStatus: VisionCapabilityState;
  edgeConfigured: boolean;
}

export interface ApiConnectionTestResult {
  ok: boolean;
  llmOk: boolean;
  latencyMs: number;
  targetLabel: string;
  visionStatus: VisionCapabilityState;
  vlmVisionStatus?: VisionCapabilityState;
  visionDetail?: string;
  message: string;
}

export const API_PROVIDER_PRESETS: ApiProviderPreset[] = [
  {
    id: 'dashscope_vl',
    label: '阿里百炼 (Qwen-VL)',
    note: 'OpenAI 兼容多模态接口，点击测试自动验明识图能力',
    llmBaseUrl: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
    llmModel: 'qwen-vl-max',
  },
  {
    id: 'deepseek',
    label: 'DeepSeek',
    note: '数学图谱与公式修复性价比高（测速自动检测是否支持识图）',
    llmBaseUrl: 'https://api.deepseek.com/v1',
    llmModel: 'deepseek-chat',
  },
  {
    id: 'zhipu_vl',
    label: '智谱 BigModel',
    note: 'GLM 多模态兼容接口',
    llmBaseUrl: 'https://open.bigmodel.cn/api/paas/v4',
    llmModel: 'glm-4v-flash',
  },
  {
    id: 'siliconflow_vl',
    label: '硅基流动',
    note: 'OpenAI 兼容接口，可自定义任意模型名',
    llmBaseUrl: 'https://api.siliconflow.cn/v1',
    llmModel: 'Qwen/Qwen2.5-VL-72B-Instruct',
  },
  {
    id: 'openai_compat',
    label: 'OpenAI / 兼容中转',
    note: '标准 /v1 协议，点击测试自动探测识图能力',
    llmBaseUrl: 'https://api.openai.com/v1',
    llmModel: 'gpt-4o-mini',
  },
];

export function createEmptyUserApiConfig(): UserApiConfig {
  return {
    mode: 'auto',
    llmBaseUrl: '',
    llmApiKey: '',
    llmModel: '',
    llmVisionStatus: 'unknown',
    vlmBaseUrl: '',
    vlmApiKey: '',
    vlmModel: '',
    vlmVisionStatus: 'unknown',
    agentBackendUrl: '',
    edgeLlmUrl: '',
    edgeLlmModel: '',
    updatedAt: 0,
  };
}

function cleanUrl(raw: string | undefined): string {
  const trimmed = (raw ?? '').trim().replace(/\/+$/, '');
  return trimmed ? resolveDevHostUrl(trimmed) : '';
}

function cleanStr(raw: string | undefined): string {
  return (raw ?? '').trim();
}

function sanitizeVisionState(raw: unknown): VisionCapabilityState {
  return raw === 'supported' || raw === 'unsupported' ? raw : 'unknown';
}

function sanitizeConfig(raw: Partial<UserApiConfig> | null | undefined): UserApiConfig {
  const empty = createEmptyUserApiConfig();
  if (!raw || typeof raw !== 'object') return empty;
  const mode: ApiRoutingMode =
    raw.mode === 'direct_llm' || raw.mode === 'hosted_gateway' || raw.mode === 'auto'
      ? raw.mode
      : 'auto';
  return {
    mode,
    llmBaseUrl: cleanStr(raw.llmBaseUrl),
    llmApiKey: cleanStr(raw.llmApiKey),
    llmModel: cleanStr(raw.llmModel),
    llmVisionStatus: sanitizeVisionState(raw.llmVisionStatus),
    vlmBaseUrl: cleanStr(raw.vlmBaseUrl),
    vlmApiKey: cleanStr(raw.vlmApiKey),
    vlmModel: cleanStr(raw.vlmModel),
    vlmVisionStatus: sanitizeVisionState(raw.vlmVisionStatus),
    agentBackendUrl: cleanStr(raw.agentBackendUrl),
    edgeLlmUrl: cleanStr(raw.edgeLlmUrl),
    edgeLlmModel: cleanStr(raw.edgeLlmModel),
    updatedAt: typeof raw.updatedAt === 'number' && Number.isFinite(raw.updatedAt) ? raw.updatedAt : 0,
  };
}

let cachedConfig: UserApiConfig = createEmptyUserApiConfig();
let hydrated = false;
let hydratingPromise: Promise<UserApiConfig> | null = null;
const listeners = new Set<() => void>();

function notifyListeners(): void {
  for (const fn of listeners) {
    try {
      fn();
    } catch {
      // 忽略单个监听异常
    }
  }
}

function getConfigUri(): string | null {
  const dir = FileSystem.documentDirectory;
  return dir ? dir + API_CONFIG_FILE : null;
}

export function subscribeApiConfig(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function getUserApiConfig(): UserApiConfig {
  return { ...cachedConfig };
}

export async function bootstrapUserApiConfig(): Promise<UserApiConfig> {
  if (hydrated) return getUserApiConfig();
  if (hydratingPromise) return hydratingPromise;

  hydratingPromise = (async () => {
    const uri = getConfigUri();
    if (uri) {
      try {
        const info = await FileSystem.getInfoAsync(uri);
        if (info.exists) {
          const text = await FileSystem.readAsStringAsync(uri);
          const parsed = JSON.parse(text) as Partial<UserApiConfig>;
          cachedConfig = sanitizeConfig(parsed);
        }
      } catch {
        cachedConfig = createEmptyUserApiConfig();
      }
    }
    hydrated = true;
    notifyListeners();
    return getUserApiConfig();
  })();

  try {
    return await hydratingPromise;
  } finally {
    hydratingPromise = null;
  }
}

async function persistCurrentConfig(): Promise<void> {
  const uri = getConfigUri();
  if (!uri) return;
  const part = uri + '.part';
  try {
    await FileSystem.writeAsStringAsync(part, JSON.stringify(cachedConfig));
    await FileSystem.moveAsync({ from: part, to: uri });
  } catch {
    await FileSystem.deleteAsync(part, { idempotent: true }).catch(() => {});
  }
}

export async function saveUserApiConfig(next: Partial<UserApiConfig>): Promise<UserApiConfig> {
  const merged = sanitizeConfig({
    ...cachedConfig,
    ...next,
    updatedAt: Date.now(),
  });
  cachedConfig = merged;
  hydrated = true;
  await persistCurrentConfig();
  notifyListeners();
  return getUserApiConfig();
}

/** 运行时在真实识题或探测完成后记录该接口的识图能力结论，无需死规定模型名称 */
export async function markRuntimeVisionCapability(
  slot: 'llm' | 'vlm',
  status: VisionCapabilityState,
): Promise<void> {
  if (slot === 'llm' && cachedConfig.llmVisionStatus === status) return;
  if (slot === 'vlm' && cachedConfig.vlmVisionStatus === status) return;
  cachedConfig = {
    ...cachedConfig,
    ...(slot === 'llm' ? { llmVisionStatus: status } : { vlmVisionStatus: status }),
    updatedAt: Date.now(),
  };
  await persistCurrentConfig();
  notifyListeners();
}

export async function clearUserApiConfig(): Promise<UserApiConfig> {
  cachedConfig = createEmptyUserApiConfig();
  hydrated = true;
  const uri = getConfigUri();
  if (uri) {
    await FileSystem.deleteAsync(uri, { idempotent: true }).catch(() => {});
  }
  notifyListeners();
  return getUserApiConfig();
}

export function hasUserCustomApiConfig(): boolean {
  const c = cachedConfig;
  return Boolean(
    c.llmApiKey ||
      c.llmBaseUrl ||
      c.llmModel ||
      c.vlmApiKey ||
      c.vlmBaseUrl ||
      c.vlmModel ||
      c.agentBackendUrl ||
      c.edgeLlmUrl ||
      c.mode !== 'auto',
  );
}

export function getEnvApiSummary(): {
  hasEnvBackend: boolean;
  envBackendUrl: string;
  hasEnvLlm: boolean;
  envLlmModel: string;
  hasEnvVlm: boolean;
  hasEnvEdge: boolean;
} {
  const envBackend = cleanStr(process.env.EXPO_PUBLIC_AGENT_BACKEND_URL);
  const envLlmBase = cleanStr(process.env.EXPO_PUBLIC_LLM_BASE_URL);
  const envLlmKey = cleanStr(process.env.EXPO_PUBLIC_LLM_API_KEY);
  const envLlmModel = cleanStr(process.env.EXPO_PUBLIC_LLM_MODEL);
  const envVlmModel = cleanStr(process.env.EXPO_PUBLIC_VLM_MODEL);
  const envEdge = cleanStr(process.env.EXPO_PUBLIC_EDGE_LLM_URL);
  return {
    hasEnvBackend: Boolean(envBackend),
    envBackendUrl: envBackend,
    hasEnvLlm: Boolean(envLlmBase && envLlmKey && envLlmModel),
    envLlmModel,
    hasEnvVlm: Boolean(envVlmModel),
    hasEnvEdge: Boolean(envEdge),
  };
}

export function getEffectiveAgentBackendUrl(override?: UserApiConfig): string | null {
  const c = override ?? cachedConfig;
  if (c.mode === 'direct_llm') return null;
  const userUrl = cleanUrl(c.agentBackendUrl);
  if (userUrl) return userUrl;
  const envUrl = cleanUrl(process.env.EXPO_PUBLIC_AGENT_BACKEND_URL);
  return envUrl || null;
}

export function getEffectiveLlmConfig(override?: UserApiConfig): EffectiveLlmConfig | null {
  const c = override ?? cachedConfig;
  const userBase = cleanUrl(c.llmBaseUrl);
  const userKey = cleanStr(c.llmApiKey);
  const userModel = cleanStr(c.llmModel);

  if (userBase || userKey || userModel) {
    if (!userBase || !userModel) return null;
    const isLocal = isLocalModelUrl(userBase);
    if (!isLocal && !userKey) return null;
    return {
      base: userBase,
      apiKey: userKey,
      model: userModel,
      source: 'user',
    };
  }

  const envBase = cleanUrl(process.env.EXPO_PUBLIC_LLM_BASE_URL);
  const envKey = cleanStr(process.env.EXPO_PUBLIC_LLM_API_KEY);
  const envModel = cleanStr(process.env.EXPO_PUBLIC_LLM_MODEL);
  if (!envBase || !envModel) return null;
  const isLocal = isLocalModelUrl(envBase);
  if (!isLocal && !envKey) return null;

  return {
    base: envBase,
    apiKey: envKey,
    model: envModel,
    source: 'env',
  };
}

/**
 * 统一解析生效中的识图（VLM）端点：
 * - 不再凭模型名称硬编码猜多模态，而是依据实测探测状态（supported / unknown 允许实测，仅实测 unsupported 时跳过直传图片）
 * - 优先级：独立 VLM 配置 > 主 LLM 配置（只要未被实测判定不支持图片） > 环境变量 VLM/LLM。
 */
export function getEffectiveVlmConfig(override?: UserApiConfig): EffectiveVlmConfig | null {
  const c = override ?? cachedConfig;

  const userVlmBase = cleanUrl(c.vlmBaseUrl);
  const userVlmKey = cleanStr(c.vlmApiKey);
  const userVlmModel = cleanStr(c.vlmModel);

  const userLlmBase = cleanUrl(c.llmBaseUrl);
  const userLlmKey = cleanStr(c.llmApiKey);
  const userLlmModel = cleanStr(c.llmModel);

  // 1) 用户在高级区填写了独立 VLM
  if ((userVlmBase || userVlmKey || userVlmModel) && c.vlmVisionStatus !== 'unsupported') {
    const base = userVlmBase || userLlmBase;
    const apiKey = userVlmKey || userLlmKey;
    const model = userVlmModel;
    if (base && model) {
      const isLocal = isLocalModelUrl(base);
      if (isLocal || apiKey) {
        return {
          base,
          apiKey: apiKey || undefined,
          model,
          isLocal,
          source: 'user',
          targetSlot: 'vlm',
          visionStatus: c.vlmVisionStatus,
        };
      }
    }
  }

  // 2) 用户填写了主 LLM 且未被实测判定为不支持识图（无论模型叫什么名字，均支持实测验证）
  if (userLlmBase && userLlmModel && c.llmVisionStatus !== 'unsupported') {
    const isLocal = isLocalModelUrl(userLlmBase);
    if (isLocal || userLlmKey) {
      return {
        base: userLlmBase,
        apiKey: userLlmKey || undefined,
        model: userLlmModel,
        isLocal,
        source: 'user',
        targetSlot: 'llm',
        visionStatus: c.llmVisionStatus,
      };
    }
  }

  if (c.mode === 'direct_llm' && (userLlmBase || userLlmKey || userLlmModel)) {
    return null;
  }

  // 3) 打包期环境变量回退
  const envVlmBase = cleanUrl(process.env.EXPO_PUBLIC_VLM_BASE_URL);
  const envVlmKey = cleanStr(process.env.EXPO_PUBLIC_VLM_API_KEY);
  const envVlmModel = cleanStr(process.env.EXPO_PUBLIC_VLM_MODEL);

  const envLlmBase = cleanUrl(process.env.EXPO_PUBLIC_LLM_BASE_URL);
  const envLlmKey = cleanStr(process.env.EXPO_PUBLIC_LLM_API_KEY);
  const envLlmModel = cleanStr(process.env.EXPO_PUBLIC_LLM_MODEL);

  const edgeBase = cleanUrl(c.edgeLlmUrl) || cleanUrl(process.env.EXPO_PUBLIC_EDGE_LLM_URL);
  const base = envVlmBase || envLlmBase || edgeBase;
  const apiKey = envVlmKey || envLlmKey;
  const model = envVlmModel || envLlmModel;

  if (!base || !model) return null;
  const isLocal = isLocalModelUrl(base);
  if (!isLocal && !apiKey) return null;

  return {
    base,
    apiKey: apiKey || undefined,
    model,
    isLocal,
    source: 'env',
    targetSlot: 'env',
    visionStatus: 'unknown',
  };
}

export function getEffectiveEdgeLlmConfig(override?: UserApiConfig): EffectiveEdgeLlmConfig | null {
  const c = override ?? cachedConfig;
  const userBase = cleanUrl(c.edgeLlmUrl);
  if (userBase) {
    return {
      base: userBase,
      model: cleanStr(c.edgeLlmModel) || 'qwen2-math:1.5b',
      source: 'user',
    };
  }
  if (c.mode === 'direct_llm') return null;
  const envBase = cleanUrl(process.env.EXPO_PUBLIC_EDGE_LLM_URL);
  if (!envBase) return null;
  return {
    base: envBase,
    model: cleanStr(process.env.EXPO_PUBLIC_EDGE_LLM_MODEL) || 'qwen2-math:1.5b',
    source: 'env',
  };
}

/** 供题干页、设置页实时展示的完整能力快照（绝不把已配好的文本 LLM 误报成“尚未配置 API Key”） */
export function getApiCapabilitySnapshot(override?: UserApiConfig): ApiCapabilitySnapshot {
  const hostedGateway = getEffectiveAgentBackendUrl(override) !== null;
  const llm = getEffectiveLlmConfig(override);
  const vlm = getEffectiveVlmConfig(override);
  const edge = getEffectiveEdgeLlmConfig(override);
  return {
    hostedGateway,
    llmConfigured: llm !== null,
    llmModel: llm?.model ?? '',
    llmSource: llm?.source ?? null,
    vlmDirectReady: hostedGateway || vlm !== null,
    vlmModel: vlm?.model ?? '',
    vlmVisionStatus: vlm?.visionStatus ?? (llm ? (override ?? cachedConfig).llmVisionStatus : 'unknown'),
    edgeConfigured: edge !== null,
  };
}

export function getActiveApiStatusSummary(): {
  kind: 'hosted' | 'user_llm' | 'env_llm' | 'edge' | 'offline';
  label: string;
} {
  const backend = getEffectiveAgentBackendUrl();
  if (backend) {
    return { kind: 'hosted', label: '托管网关' };
  }
  const llm = getEffectiveLlmConfig();
  if (llm) {
    const vFlag =
      cachedConfig.llmVisionStatus === 'supported'
        ? ' · 支持识图'
        : cachedConfig.llmVisionStatus === 'unsupported'
          ? ' · 纯文本'
          : '';
    return {
      kind: llm.source === 'user' ? 'user_llm' : 'env_llm',
      label:
        llm.source === 'user'
          ? `自填 Key (${llm.model}${vFlag})`
          : `内置 Key (${llm.model})`,
    };
  }
  const edge = getEffectiveEdgeLlmConfig();
  if (edge) {
    return { kind: 'edge', label: `本地模型 (${edge.model})` };
  }
  return { kind: 'offline', label: '纯离线模式' };
}

/** 判断 HTTP 错误是否明确表示当前模型/接口不支持图片多模态输入 */
export function isVisionUnsupportedError(status: number, errorBody: string): boolean {
  if (status === 400 || status === 422 || status === 415) {
    const low = errorBody.toLowerCase();
    if (
      /image_url|image|vision|multimodal|media|content.*string|expected.*string|unknown variant|unsupported.*type|invalid.*content|does not support|not support/i.test(
        low,
      )
    ) {
      return true;
    }
    // 某些 OpenAI 兼容纯文本网关在收到数组形式 content 时只报 invalid request / deserialize error
    if (/deserialize|parse|schema|messages\[0\]\.content/i.test(low)) {
      return true;
    }
  }
  return false;
}

/** 对任意 OpenAI 兼容模型实发一张 32x32 探针图，实测其是否真正具备识图能力 */
export async function probeVisionEndpoint(params: {
  base: string;
  apiKey?: string;
  model: string;
  isLocal: boolean;
  timeoutMs?: number;
}): Promise<{ status: VisionCapabilityState; detail: string; latencyMs: number }> {
  const startedAt = Date.now();
  const endpoint = resolveChatEndpoint(params.base, params.isLocal);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), params.timeoutMs ?? TEST_TIMEOUT_MS);
  try {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (params.apiKey) headers.Authorization = `Bearer ${params.apiKey}`;
    const resp = await fetch(endpoint, {
      method: 'POST',
      signal: controller.signal,
      headers,
      body: JSON.stringify({
        model: params.model,
        stream: false,
        temperature: 0,
        max_tokens: 16,
        messages: [
          {
            role: 'user',
            content: [
              { type: 'text', text: '能否看到这张测试图片的主颜色？只回复一个词。' },
              { type: 'image_url', image_url: { url: VISION_PROBE_DATA_URL } },
            ],
          },
        ],
      }),
    });
    const latencyMs = Date.now() - startedAt;
    if (resp.ok) {
      const data = (await resp.json().catch(() => null)) as {
        choices?: Array<{ message?: { content?: unknown } }>;
      } | null;
      const content = data?.choices?.[0]?.message?.content;
      const text = typeof content === 'string' ? content.trim() : '';
      return {
        status: 'supported',
        latencyMs,
        detail: text
          ? `实测支持直接识图（${latencyMs} ms，识别返回“${text.slice(0, 12)}”）`
          : `实测支持直接识图（${latencyMs} ms）`,
      };
    }
    const errText = await resp.text().catch(() => '');
    if (isVisionUnsupportedError(resp.status, errText)) {
      return {
        status: 'unsupported',
        latencyMs,
        detail: `实测不支持图片输入（HTTP ${resp.status}），拍照将自动走本机离线 OCR + 该模型 LaTeX 修复`,
      };
    }
    return {
      status: 'unknown',
      latencyMs,
      detail: `识图探测返回 HTTP ${resp.status}，将在首次拍照时再次确认`,
    };
  } catch (error) {
    const latencyMs = Date.now() - startedAt;
    return {
      status: 'unknown',
      latencyMs,
      detail:
        error instanceof Error && error.name === 'AbortError'
          ? '识图探测超时，将在首次拍照时自动检测'
          : '识图探测网络波动，将在首次拍照时自动检测',
    };
  } finally {
    clearTimeout(timer);
  }
}

/** 一键测试连通性 + 实测多模态识图能力 */
export async function testApiConnection(
  draft: UserApiConfig,
  target: 'auto' | 'llm' | 'backend' = 'auto',
): Promise<ApiConnectionTestResult> {
  const startedAt = Date.now();
  const sanitized = sanitizeConfig(draft);

  const backendUrl = getEffectiveAgentBackendUrl(sanitized);
  const llmCfg = getEffectiveLlmConfig(sanitized);
  const shouldTestBackend =
    target === 'backend' || (target === 'auto' && Boolean(backendUrl) && sanitized.mode !== 'direct_llm');

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TEST_TIMEOUT_MS);

  try {
    if (shouldTestBackend) {
      if (!backendUrl) {
        return {
          ok: false,
          llmOk: false,
          latencyMs: 0,
          targetLabel: '托管后端',
          visionStatus: 'unknown',
          message: '尚未填写托管后端地址。',
        };
      }
      const resp = await fetch(`${backendUrl}/health`, {
        method: 'GET',
        signal: controller.signal,
      });
      const latencyMs = Date.now() - startedAt;
      if (!resp.ok) {
        return {
          ok: false,
          llmOk: false,
          latencyMs,
          targetLabel: backendUrl,
          visionStatus: 'unknown',
          message: `后端返回 HTTP ${resp.status}，请核对地址或服务是否已启动。`,
        };
      }
      return {
        ok: true,
        llmOk: true,
        latencyMs,
        targetLabel: backendUrl,
        visionStatus: 'supported',
        visionDetail: '托管后端已就绪，拍照识题与解题图谱统一走服务端代理。',
        message: `托管后端握手成功（${latencyMs} ms），可直接复用共享题谱缓存与云端学情同步。`,
      };
    }

    if (!llmCfg) {
      return {
        ok: false,
        llmOk: false,
        latencyMs: 0,
        targetLabel: '自定义模型',
        visionStatus: 'unknown',
        message: '请完整填写接口地址（Base URL）、API Key 和模型名称后再测试。',
      };
    }

    const isLocal = isLocalModelUrl(llmCfg.base);
    const endpoint = resolveChatEndpoint(llmCfg.base, isLocal);
    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (llmCfg.apiKey) headers.Authorization = `Bearer ${llmCfg.apiKey}`;

    const resp = await fetch(endpoint, {
      method: 'POST',
      signal: controller.signal,
      headers,
      body: JSON.stringify({
        model: llmCfg.model,
        stream: false,
        temperature: 0,
        max_tokens: 8,
        messages: [{ role: 'user', content: '回复OK' }],
      }),
    });
    const latencyMs = Date.now() - startedAt;

    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      if (resp.status === 401 || resp.status === 403) {
        detail = `鉴权失败（HTTP ${resp.status}），请检查 API Key 是否有效或有余额`;
      } else if (resp.status === 404) {
        detail = '接口地址或模型名称不存在（HTTP 404），请核对 Base URL 与模型名';
      } else if (resp.status === 429) {
        detail = '触发频率或额度限流（HTTP 429），请稍后重试或检查账户配额';
      }
      return {
        ok: false,
        llmOk: false,
        latencyMs,
        targetLabel: llmCfg.model,
        visionStatus: 'unknown',
        message: detail,
      };
    }

    // 文本推理通过后，立刻实发探针图实测主模型识图能力
    const mainVision = await probeVisionEndpoint({
      base: llmCfg.base,
      apiKey: llmCfg.apiKey || undefined,
      model: llmCfg.model,
      isLocal,
    });

    // 若高级区另配了独立 VLM，也顺带实测
    let extraVlmStatus: VisionCapabilityState | undefined;
    let extraVisionNote = '';
    const vlmModel = cleanStr(sanitized.vlmModel);
    if (vlmModel) {
      const vlmBase = cleanUrl(sanitized.vlmBaseUrl) || llmCfg.base;
      const vlmKey = cleanStr(sanitized.vlmApiKey) || llmCfg.apiKey;
      const vlmProbe = await probeVisionEndpoint({
        base: vlmBase,
        apiKey: vlmKey || undefined,
        model: vlmModel,
        isLocal: isLocalModelUrl(vlmBase),
      });
      extraVlmStatus = vlmProbe.status;
      extraVisionNote = `\n独立识图模型（${vlmModel}）：${vlmProbe.detail}`;
    }

    return {
      ok: true,
      llmOk: true,
      latencyMs,
      targetLabel: llmCfg.model,
      visionStatus: mainVision.status,
      vlmVisionStatus: extraVlmStatus,
      visionDetail: mainVision.detail + extraVisionNote,
      message: `文本推理连通成功（${latencyMs} ms · ${llmCfg.model}）\n识图实测：${mainVision.detail}${extraVisionNote}`,
    };
  } catch (error) {
    const latencyMs = Date.now() - startedAt;
    const isAbort = error instanceof Error && error.name === 'AbortError';
    return {
      ok: false,
      llmOk: false,
      latencyMs,
      targetLabel: shouldTestBackend ? backendUrl || '托管后端' : llmCfg?.model || '自定义模型',
      visionStatus: 'unknown',
      message: isAbort
        ? `连接超时（>${Math.round(TEST_TIMEOUT_MS / 1000)} 秒），请检查手机网络或接口地址可达性。`
        : `网络请求失败：${error instanceof Error ? error.message : '请检查地址格式与网络'}`,
    };
  } finally {
    clearTimeout(timer);
  }
}
