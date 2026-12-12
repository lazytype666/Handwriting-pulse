import * as FileSystem from 'expo-file-system/legacy';
import { isLocalModelUrl, resolveChatEndpoint, resolveDevHostUrl } from '../hints/safety';

const API_CONFIG_FILE = 'inkpulse-user-api-config.json';
const TEST_TIMEOUT_MS = 12000;

const MULTIMODAL_MODEL_RE =
  /vl|vision|gemini|gpt-4|gpt-5|claude|qvq|multimodal|glm-4v|glm-4\.5v|glm-4\.6v|internvl|minicpm-v|step-1v|pixtral|omni/i;

export type ApiRoutingMode = 'auto' | 'direct_llm' | 'hosted_gateway';

export interface UserApiConfig {
  mode: ApiRoutingMode;
  llmBaseUrl: string;
  llmApiKey: string;
  llmModel: string;
  vlmBaseUrl: string;
  vlmApiKey: string;
  vlmModel: string;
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
  supportsVision: boolean;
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
}

export interface EffectiveEdgeLlmConfig {
  base: string;
  model: string;
  source: 'user' | 'env';
}

export interface ApiConnectionTestResult {
  ok: boolean;
  latencyMs: number;
  targetLabel: string;
  message: string;
}

export const API_PROVIDER_PRESETS: ApiProviderPreset[] = [
  {
    id: 'dashscope_vl',
    label: '阿里百炼 (Qwen-VL)',
    note: '一套 Key 同时支持拍照识题与解题图谱',
    llmBaseUrl: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
    llmModel: 'qwen-vl-max',
    supportsVision: true,
  },
  {
    id: 'deepseek',
    label: 'DeepSeek',
    note: '数学图谱预解与学情教练性价比高（识题可另填 VLM）',
    llmBaseUrl: 'https://api.deepseek.com/v1',
    llmModel: 'deepseek-chat',
    supportsVision: false,
  },
  {
    id: 'zhipu_vl',
    label: '智谱 BigModel (GLM-4V)',
    note: '多模态兼容，支持拍照识题与图谱预解',
    llmBaseUrl: 'https://open.bigmodel.cn/api/paas/v4',
    llmModel: 'glm-4v-flash',
    supportsVision: true,
  },
  {
    id: 'siliconflow_vl',
    label: '硅基流动 (Qwen2.5-VL)',
    note: 'OpenAI 兼容多模态接口',
    llmBaseUrl: 'https://api.siliconflow.cn/v1',
    llmModel: 'Qwen/Qwen2.5-VL-72B-Instruct',
    supportsVision: true,
  },
  {
    id: 'openai_compat',
    label: 'OpenAI / 兼容中转',
    note: '标准 /v1 OpenAI 协议接口',
    llmBaseUrl: 'https://api.openai.com/v1',
    llmModel: 'gpt-4o-mini',
    supportsVision: true,
  },
];

export function createEmptyUserApiConfig(): UserApiConfig {
  return {
    mode: 'auto',
    llmBaseUrl: '',
    llmApiKey: '',
    llmModel: '',
    vlmBaseUrl: '',
    vlmApiKey: '',
    vlmModel: '',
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
    vlmBaseUrl: cleanStr(raw.vlmBaseUrl),
    vlmApiKey: cleanStr(raw.vlmApiKey),
    vlmModel: cleanStr(raw.vlmModel),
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
      // 忽略单个监听回调异常
    }
  }
}

function getConfigUri(): string | null {
  const dir = FileSystem.documentDirectory;
  return dir ? dir + API_CONFIG_FILE : null;
}

/** 订阅客户端模型配置变更（用于在保存或清空 Key 后实时刷新 UI 状态） */
export function subscribeApiConfig(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** 获取当前已加载的客户端自定义配置副本（同步读取） */
export function getUserApiConfig(): UserApiConfig {
  return { ...cachedConfig };
}

/** 启动时从本机应用私有目录加载用户已填 API 配置（仅保存在本机，不进入任何导出或遥测） */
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

/** 保存用户在客户端填写的 API Key 与模型配置，立即对全链路生效 */
export async function saveUserApiConfig(next: Partial<UserApiConfig>): Promise<UserApiConfig> {
  const merged = sanitizeConfig({
    ...cachedConfig,
    ...next,
    updatedAt: Date.now(),
  });
  cachedConfig = merged;
  hydrated = true;

  const uri = getConfigUri();
  if (uri) {
    const part = uri + '.part';
    try {
      await FileSystem.writeAsStringAsync(part, JSON.stringify(merged));
      await FileSystem.moveAsync({ from: part, to: uri });
    } catch {
      await FileSystem.deleteAsync(part, { idempotent: true }).catch(() => {});
    }
  }
  notifyListeners();
  return getUserApiConfig();
}

/** 清空客户端自定义配置，回退至打包环境变量或纯离线模式 */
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

/** 判断用户是否已在客户端界面填入了自定义配置 */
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

/** 读取打包期环境变量现状（用于设置页给用户展示当前是否带有默认配置，不暴露明文 Key） */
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
    hasEnvVlm: Boolean(envVlmModel || (envLlmKey && MULTIMODAL_MODEL_RE.test(envLlmModel))),
    hasEnvEdge: Boolean(envEdge),
  };
}

/** 统一解析生效中的托管后端基地址（若用户强制切换为“直连我的 API Key”，则主动跳过托管后端） */
export function getEffectiveAgentBackendUrl(override?: UserApiConfig): string | null {
  const c = override ?? cachedConfig;
  if (c.mode === 'direct_llm') return null;
  const userUrl = cleanUrl(c.agentBackendUrl);
  if (userUrl) return userUrl;
  const envUrl = cleanUrl(process.env.EXPO_PUBLIC_AGENT_BACKEND_URL);
  return envUrl || null;
}

/** 统一解析生效中的商用/自定义 OpenAI 兼容 LLM 配置（客户端整组填写优先，绝不混拼不同来源的 URL 与 Key） */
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

/** 统一解析生效中的多模态视觉识题（VLM）端点：支持单独 VLM 配置或自动复用同来源多模态 LLM 配置 */
export function getEffectiveVlmConfig(override?: UserApiConfig): EffectiveVlmConfig | null {
  const c = override ?? cachedConfig;

  const userVlmBase = cleanUrl(c.vlmBaseUrl);
  const userVlmKey = cleanStr(c.vlmApiKey);
  const userVlmModel = cleanStr(c.vlmModel);

  const userLlmBase = cleanUrl(c.llmBaseUrl);
  const userLlmKey = cleanStr(c.llmApiKey);
  const userLlmModel = cleanStr(c.llmModel);

  // 1) 用户显式填写了独立 VLM 配置（未填地址或 Key 时可复用用户自己的主 LLM 配置）
  if (userVlmBase || userVlmKey || userVlmModel) {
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
        };
      }
    }
  }

  // 2) 用户填写的主 LLM 本身支持多模态（如 qwen-vl-max / glm-4v-flash / gpt-4o-mini）
  if (userLlmBase && userLlmModel && MULTIMODAL_MODEL_RE.test(userLlmModel)) {
    const isLocal = isLocalModelUrl(userLlmBase);
    if (isLocal || userLlmKey) {
      return {
        base: userLlmBase,
        apiKey: userLlmKey || undefined,
        model: userLlmModel,
        isLocal,
        source: 'user',
      };
    }
  }

  // 若用户在“直连我的 Key”模式下仅填了纯文本模型且未另配 VLM，则不混用打包环境变量里的第三方 VLM
  if (c.mode === 'direct_llm' && (userLlmBase || userLlmKey || userLlmModel)) {
    return null;
  }

  // 3) 回退至打包期环境变量（独立 VLM > 多模态主 LLM > 局域网本地模型）
  const envVlmBase = cleanUrl(process.env.EXPO_PUBLIC_VLM_BASE_URL);
  const envVlmKey = cleanStr(process.env.EXPO_PUBLIC_VLM_API_KEY);
  const envVlmModel = cleanStr(process.env.EXPO_PUBLIC_VLM_MODEL);

  const envLlmBase = cleanUrl(process.env.EXPO_PUBLIC_LLM_BASE_URL);
  const envLlmKey = cleanStr(process.env.EXPO_PUBLIC_LLM_API_KEY);
  const envLlmModel = cleanStr(process.env.EXPO_PUBLIC_LLM_MODEL);

  const edgeBase = cleanUrl(c.edgeLlmUrl) || cleanUrl(process.env.EXPO_PUBLIC_EDGE_LLM_URL);

  const base = envVlmBase || envLlmBase || edgeBase;
  const apiKey = envVlmKey || envLlmKey;
  const model =
    envVlmModel ||
    (envLlmModel && MULTIMODAL_MODEL_RE.test(envLlmModel) ? envLlmModel : '');

  if (!base || !model) return null;
  const isLocal = isLocalModelUrl(base);
  if (!isLocal && !apiKey) return null;

  return {
    base,
    apiKey: apiKey || undefined,
    model,
    isLocal,
    source: 'env',
  };
}

/** 统一解析局域网/本机端侧小模型配置（如 Ollama qwen2-math:1.5b） */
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

/** 面向前端顶栏与设置页的简明当前路由摘要 */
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
    return {
      kind: llm.source === 'user' ? 'user_llm' : 'env_llm',
      label: llm.source === 'user' ? `自填 Key (${llm.model})` : `内置 Key (${llm.model})`,
    };
  }
  const edge = getEffectiveEdgeLlmConfig();
  if (edge) {
    return { kind: 'edge', label: `本地模型 (${edge.model})` };
  }
  return { kind: 'offline', label: '纯离线模式' };
}

/** 在「模型设置」页点击测试连通性：支持自检托管后端 /health 或商用 OpenAI 兼容模型 1-token 握手 */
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
          latencyMs: 0,
          targetLabel: '托管后端',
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
          latencyMs,
          targetLabel: backendUrl,
          message: `后端返回 HTTP ${resp.status}，请核对地址或服务是否已启动。`,
        };
      }
      return {
        ok: true,
        latencyMs,
        targetLabel: backendUrl,
        message: `托管后端握手成功（${latencyMs} ms），可直接复用共享题谱缓存与云端学情同步。`,
      };
    }

    if (!llmCfg) {
      return {
        ok: false,
        latencyMs: 0,
        targetLabel: '自定义模型',
        message: '请完整填写接口地址（Base URL）、API Key 和模型名称后再测试。',
      };
    }

    const isLocal = isLocalModelUrl(llmCfg.base);
    const endpoint = resolveChatEndpoint(llmCfg.base, isLocal);
    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (llmCfg.apiKey) {
      headers.Authorization = `Bearer ${llmCfg.apiKey}`;
    }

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
        latencyMs,
        targetLabel: llmCfg.model,
        message: detail,
      };
    }

    const vlmOk = Boolean(getEffectiveVlmConfig(sanitized));
    return {
      ok: true,
      latencyMs,
      targetLabel: llmCfg.model,
      message: `模型连通成功（${latencyMs} ms · ${llmCfg.model}）${
        vlmOk ? '，且支持拍照识题（VLM）与解题图谱编译。' : '，可用于解题图谱与学情诊断（如需拍照识题可在下方补充多模态 VLM 模型）。'
      }`,
    };
  } catch (error) {
    const latencyMs = Date.now() - startedAt;
    const isAbort = error instanceof Error && error.name === 'AbortError';
    return {
      ok: false,
      latencyMs,
      targetLabel: shouldTestBackend ? backendUrl || '托管后端' : llmCfg?.model || '自定义模型',
      message: isAbort
        ? `连接超时（>${Math.round(TEST_TIMEOUT_MS / 1000)} 秒），请检查手机网络或接口地址可达性。`
        : `网络请求失败：${error instanceof Error ? error.message : '请检查地址格式与网络'}`,
    };
  } finally {
    clearTimeout(timer);
  }
}
