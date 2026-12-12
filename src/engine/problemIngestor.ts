import * as FileSystem from 'expo-file-system/legacy';
import { deviceSessionManager, getAgentBackendUrl } from '../agent/backendSession';
import {
  getEffectiveEdgeLlmConfig,
  getEffectiveLlmConfig,
  getEffectiveVlmConfig,
  isVisionUnsupportedError,
  markRuntimeVisionCapability,
} from '../config/apiConfig';
import {
  resolveChatEndpoint,
  type CompletionResponse,
} from '../hints/safety';
import { parseMathSegments } from '../utils/mathFormat';
import { SAMPLE_PROBLEMS, type SampleProblemSpec } from './sampleProblems';
import { normalizeProblemKey } from './solutionCache';
import type { IProblemIngestorAdapter } from './types';

export interface ProblemContentBlock {
  type: 'text' | 'inline_formula' | 'display_formula';
  content: string;
}

export interface IngestedProblemResult {
  problemId: string;
  problemText: string;
  blocks: ProblemContentBlock[];
  matchedSample: SampleProblemSpec | null;
  confidence: number;
  needsUserConfirm: boolean;
  ocrSource?: 'text' | 'mlkit_local' | 'mlkit_llm_refined' | 'vlm_local' | 'vlm_cloud';
}

const COMMERCIAL_VLM_TIMEOUT_MS = 22000;
const LOCAL_VLM_TIMEOUT_MS = 45000;

export const VISION_UNSUPPORTED_ERROR_CODE = 'ERR_VISION_UNSUPPORTED';

const VLM_OCR_SYSTEM_PROMPT = [
  '你是高精度大学数学试卷 OCR 与 LaTeX 排版转写专家。只忠实提取图片中的完整题目文字与数学公式，严禁解题、严禁补充推导步骤或答案，严禁输出开场白或 Markdown 代码块。',
  '精准 LaTeX 规范：',
  '1) 行内公式统一用 $...$，独立公式块用 $$...$$，不要使用 \\(...\\) 或 \\[...\\]；',
  '2) 所有分式必须写完整大括号 \\frac{分子}{分母}，根号写 \\sqrt{...}，多字符上下标务必加花括号如 e^{-x^2}、x_{n+1}、\\lim_{x \\to 0^+}；',
  '3) 严格保留积分 \\int_{a}^{b}、重积分 \\iint_D / \\iiint_\\Omega、曲线积分 \\oint_L、求和 \\sum_{n=1}^{\\infty}、偏导 \\partial、梯度 \\nabla、微分 \\mathrm{d}x 与所有希腊字母；',
  '4) 矩阵与行列式使用 \\begin{bmatrix}...\\end{bmatrix} / \\begin{pmatrix}...\\end{pmatrix} / \\begin{vmatrix}...\\end{vmatrix}，分段函数使用 \\begin{cases}...\\end{cases}，逐元素核对符号正负号与角标，不漏任何已知条件或问号。',
].join('\n');

const OCR_REPAIR_SYSTEM_PROMPT = [
  '你是大学数学 OCR 精准校对与 LaTeX 复原助手。输入是手机离线 OCR 提取的原始文本，其中分式、上下标、积分上下限、根号或矩阵可能被压扁或错认（如把 x^2 认成 x2、把 \\lim 认成 lim、把 \\alpha 认成 a）。',
  '请完整保留原中文题干与标点，只把数学表达式精准还原为规范 $...$ / $$...$$ LaTeX（所有 \\frac{}{}、上下标大括号、积分限、矩阵与分段函数写规范）；直接返回修复后的完整题干，不要加任何解释、代码块、解题步骤或答案。',
].join('\n');

/** 对 VLM / LLM 输出的题干做确定性 LaTeX 规整，消除常见排版瑕疵 */
export function normalizeRecognizedLatex(raw: string): string {
  let out = raw
    .replace(/<think>[\s\S]*?<\/think>/gi, '')
    .replace(/<think>[\s\S]*$/gi, '')
    .replace(/^```(?:markdown|latex|tex|md)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .replace(/^(?:题目如下|识别结果|题干如下|输出|示例输出)[:：]\s*/i, '')
    .trim();

  // 统一 \[...\] -> $$...$$，\(...\) -> $...$
  out = out.replace(/\\\[([\s\S]*?)\\\]/g, (_, inner: string) => `$$${inner.trim()}$$`);
  out = out.replace(/\\\(([\s\S]*?)\\\)/g, (_, inner: string) => `$${inner.trim()}$`);

  // 修复常见简写 \frac12 -> \frac{1}{2}，\sqrt2 -> \sqrt{2}
  out = out.replace(/\\frac\s*([0-9A-Za-z])\s*([0-9A-Za-z])/g, '\\frac{$1}{$2}');
  out = out.replace(/\\sqrt\s*([0-9A-Za-z])(?![A-Za-z{])/g, '\\sqrt{$1}');

  // 清理公式块内部误出现的全角符号
  out = out.replace(/(\$\$[\s\S]+?\$\$|\$[^$\n]+\$)/g, (seg) =>
    seg
      .replace(/（/g, '(')
      .replace(/）/g, ')')
      .replace(/＝/g, '=')
      .replace(/＋/g, '+')
      .replace(/－/g, '-')
      .replace(/，/g, ',')
      .replace(/；/g, ';'),
  );

  return out.replace(/\n{3,}/g, '\n\n').trim();
}

function hashProblemText(text: string): string {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return 'prob_' + (h >>> 0).toString(16).padStart(8, '0');
}

/** 统一解析视觉识题端点：依据实测探测状态而非死规定模型名 */
export function resolveVlmConnection(): {
  base: string;
  apiKey?: string;
  model: string;
  isLocal: boolean;
  targetSlot: 'llm' | 'vlm' | 'env';
} | null {
  const cfg = getEffectiveVlmConfig();
  if (!cfg) return null;
  return {
    base: cfg.base,
    apiKey: cfg.apiKey,
    model: cfg.model,
    isLocal: cfg.isLocal,
    targetSlot: cfg.targetSlot,
  };
}

/** 对设备端 ML Kit OCR 的常见数学扁平化误差做零耗时启发式规整（仅无 VLM 纯离线分支使用） */
export function heuristicNormalizeOcrMathText(rawText: string): string {
  return rawText
    .replace(/\r\n?/g, '\n')
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .replace(/一>/g, '->')
    .replace(/—>/g, '->')
    .replace(/([A-Za-z0-9)\]])\s*²/g, '$1^2')
    .replace(/([A-Za-z0-9)\]])\s*³/g, '$1^3')
    .replace(/([A-Za-z0-9)\]])\s*⁻¹/g, '$1^{-1}')
    .trim();
}

/** 将含 $...$ / $$...$$ / \(...\) / \[...\] 的数学题干切分为结构化文本块与公式块（用于版面语义解析与前端预览） */
export function parseLatexBlocks(rawText: string): ProblemContentBlock[] {
  return parseMathSegments(rawText)
    .map((seg) => ({
      type:
        seg.type === 'display_math'
          ? ('display_formula' as const)
          : seg.type === 'inline_math'
            ? ('inline_formula' as const)
            : ('text' as const),
      content: seg.raw.trim(),
    }))
    .filter((b) => b.content.length > 0);
}

/**
 * 题目多模态/结构化摄入适配器（实现 IProblemIngestorAdapter）。
 *
 * 【升级版商用 VLM 优先策略】
 * 1. 图像摄入：支持与解题大模型共用同一商用 API（同一 Base URL + API Key），15s 云端超时 + 自动瞬断重试；
 *    不再混入乱码 ML Kit hint，失败时保留裁剪图供一键重识而非污染输入框；
 * 2. 文本摄入：端侧完成 LaTeX 块结构拆解与离线示例题库对齐。
 */
export class ProblemIngestorAdapter implements IProblemIngestorAdapter {
  public async ingestFromText(
    rawText: string,
    ocrSource: IngestedProblemResult['ocrSource'] = 'text',
    needsUserConfirm = false,
  ): Promise<IngestedProblemResult> {
    const cleaned = normalizeProblemKey(rawText);
    const problemId = hashProblemText(cleaned);
    const blocks = parseLatexBlocks(cleaned);
    const matchedSample =
      SAMPLE_PROBLEMS.find(s => normalizeProblemKey(s.problemText) === cleaned) ?? null;

    return {
      problemId,
      problemText: cleaned,
      blocks,
      matchedSample,
      confidence: ocrSource === 'text' ? 1.0 : 0.88,
      needsUserConfirm,
      ocrSource,
    };
  }

  /**
   * 对纯离线 `rn-mlkit-ocr` 文本（无 VLM 端点配置时）进行数学格式归一化。
   */
  public async refineOcrText(rawOcrText: string): Promise<IngestedProblemResult> {
    const normalized = heuristicNormalizeOcrMathText(rawOcrText);
    if (!normalized) {
      return this.ingestFromText('', 'mlkit_local', true);
    }

    const vlmConn = resolveVlmConnection();
    const edgeCfg = getEffectiveEdgeLlmConfig();
    const cloudCfg = getEffectiveLlmConfig();

    const useEdge = !vlmConn && Boolean(edgeCfg);
    const useCloud = !vlmConn && !useEdge && Boolean(cloudCfg);
    const looksMath = /[=+\-*/^_{}()|∫∑√λΦ]|lim|sin|cos|ln|det|矩阵|积分|概率/i.test(normalized);

    if ((vlmConn || useEdge || useCloud) && looksMath) {
      const targetBase = vlmConn ? vlmConn.base : useEdge ? edgeCfg!.base : cloudCfg!.base;
      const localMode = vlmConn ? vlmConn.isLocal : useEdge;
      const endpoint = resolveChatEndpoint(targetBase, localMode);
      const model = vlmConn ? vlmConn.model : useEdge ? edgeCfg!.model : cloudCfg!.model;
      const authKey = vlmConn ? vlmConn.apiKey : useCloud ? cloudCfg!.apiKey : undefined;
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), localMode ? 10000 : 8000);
      try {
        const res = await fetch(endpoint, {
          method: 'POST',
          signal: controller.signal,
          headers: {
            'Content-Type': 'application/json',
            ...(authKey ? { Authorization: 'Bearer ' + authKey } : {}),
          },
          body: JSON.stringify({
            model,
            stream: false,
            temperature: 0.05,
            max_tokens: 400,
            messages: [
              { role: 'system', content: OCR_REPAIR_SYSTEM_PROMPT },
              {
                role: 'user',
                content:
                  '示例输入：求函数 y = x2 的导数。\n示例输出：求函数 $y = x^2$ 的导数。\n\n请转写：' +
                  normalized,
              },
            ],
          }),
        });
        if (res.ok) {
          const data = (await res.json()) as CompletionResponse;
          const content = data?.choices?.[0]?.message?.content;
          if (typeof content === 'string') {
            const repaired = normalizeRecognizedLatex(content);
            if (
              repaired &&
              repaired.length <= Math.max(320, normalized.length * 2.8) &&
              !/\\boxed|解[:：]|答案[:：]|To find the/i.test(repaired)
            ) {
              return this.ingestFromText(repaired, 'mlkit_llm_refined', true);
            }
          }
        }
      } catch {
        // 离线兜底
      } finally {
        clearTimeout(timeout);
      }
    }

    return this.ingestFromText(normalized, 'mlkit_local', true);
  }

  public async ingestFromImageUri(
    imageUri: string,
    hintMlkitText?: string,
  ): Promise<IngestedProblemResult> {
    const backendBase = getAgentBackendUrl();
    const conn = resolveVlmConnection();
    if (!backendBase && !conn) {
      if (hintMlkitText?.trim()) {
        return this.refineOcrText(hintMlkitText);
      }
      throw new Error(
        '未配置托管后端或视觉识题 API，请点击顶栏「设置」填入你自己的多模态 API Key（如 qwen-vl-max），或直接粘贴题目文本。',
      );
    }

    let dataUrl = imageUri.trim();
    if (!dataUrl.startsWith('data:')) {
      const base64 = await FileSystem.readAsStringAsync(dataUrl, {
        encoding: FileSystem.EncodingType.Base64,
      });
      const ext = dataUrl.toLowerCase().endsWith('.png') ? 'png' : 'jpeg';
      dataUrl = `data:image/${ext};base64,${base64}`;
    }

    // 优先走后端托管 VLM 代理（BR-03：前端免打包明文 API Key + 服务端限流与尺寸校验）
    if (backendBase) {
      const gwController = new AbortController();
      const gwTimer = setTimeout(() => gwController.abort(), COMMERCIAL_VLM_TIMEOUT_MS);
      try {
        const headers = await deviceSessionManager.getAuthHeaders();
        const gwResp = await fetch(`${backendBase}/v1/vlm/recognize`, {
          method: 'POST',
          signal: gwController.signal,
          headers,
          body: JSON.stringify({ imageDataUrl: dataUrl }),
        });
        if (gwResp.ok) {
          const gwData = (await gwResp.json()) as { problemText?: string; confidence?: number };
          if (typeof gwData.problemText === 'string' && gwData.problemText.trim()) {
            const ingested = await this.ingestFromText(gwData.problemText.trim(), 'vlm_cloud', true);
            return {
              ...ingested,
              confidence: typeof gwData.confidence === 'number' ? gwData.confidence : 0.96,
              needsUserConfirm: true,
            };
          }
        }
      } catch {
        // 托管网关不可达时，若配置了前端直连 VLM 则平滑降级
      } finally {
        clearTimeout(gwTimer);
      }
      if (!conn) {
        if (hintMlkitText?.trim()) {
          return this.refineOcrText(hintMlkitText);
        }
        throw new Error('托管识题网关暂时不可用或超时，请点「用原裁剪图重识」或直接粘贴题目。');
      }
    }

    if (!conn) {
      throw new Error('未配置可用的视觉识题服务。');
    }

    const endpoint = resolveChatEndpoint(conn.base, conn.isLocal);
    const timeoutMs = conn.isLocal ? LOCAL_VLM_TIMEOUT_MS : COMMERCIAL_VLM_TIMEOUT_MS;

    const requestVlmOnce = async (): Promise<IngestedProblemResult> => {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), timeoutMs);
      try {
        const response = await fetch(endpoint, {
          method: 'POST',
          signal: controller.signal,
          headers: {
            'Content-Type': 'application/json',
            ...(conn.apiKey ? { Authorization: 'Bearer ' + conn.apiKey } : {}),
          },
          body: JSON.stringify({
            model: conn.model,
            stream: false,
            temperature: 0.05,
            max_tokens: 1200,
            messages: [
              { role: 'system', content: VLM_OCR_SYSTEM_PROMPT },
              {
                role: 'user',
                content: [
                  {
                    type: 'text',
                    text: '请逐字逐符号精准转写图中数学题目的完整题干与公式（行内 $...$，独立公式 $$...$$），特别核对分式、上下标、积分限、矩阵与正负号；绝不解题或输出答案。',
                  },
                  { type: 'image_url', image_url: { url: dataUrl } },
                ],
              },
            ],
          }),
        });
        if (!response.ok) {
          const errBody = await response.text().catch(() => '');
          if (isVisionUnsupportedError(response.status, errBody)) {
            if (conn.targetSlot === 'llm' || conn.targetSlot === 'vlm') {
              await markRuntimeVisionCapability(conn.targetSlot, 'unsupported');
            }
            const err = new Error(
              `${VISION_UNSUPPORTED_ERROR_CODE}:当前模型（${conn.model}）不支持直接图片输入（HTTP ${response.status}）。`,
            );
            throw err;
          }
          throw new Error(`视觉识题 API 返回状态 ${response.status}`);
        }
        const completion = (await response.json()) as CompletionResponse;
        const rawContent = completion?.choices?.[0]?.message?.content;
        if (typeof rawContent !== 'string' || !rawContent.trim()) {
          throw new Error('视觉模型未返回有效题干文本');
        }
        if (conn.targetSlot === 'llm' || conn.targetSlot === 'vlm') {
          void markRuntimeVisionCapability(conn.targetSlot, 'supported');
        }
        const cleaned = normalizeRecognizedLatex(rawContent);
        const result = await this.ingestFromText(
          cleaned,
          conn.isLocal ? 'vlm_local' : 'vlm_cloud',
          true,
        );
        return {
          ...result,
          confidence: conn.isLocal ? 0.92 : 0.96,
          needsUserConfirm: true,
        };
      } finally {
        clearTimeout(timeout);
      }
    };

    try {
      try {
        return await requestVlmOnce();
      } catch (firstErr) {
        const msg = firstErr instanceof Error ? firstErr.message : String(firstErr);
        const transient = /canceled|aborted|network request failed|timed out|429|502|503|504/i.test(msg);
        if (transient) {
          return await requestVlmOnce();
        }
        throw firstErr;
      }
    } catch (err) {
      // 商用 VLM 失败时不往输入框强塞乱码，而是报错并允许前端一键用已裁剪缓存图重发
      const msg = err instanceof Error ? err.message : String(err);
      if (/canceled|aborted|network request failed|timed out/i.test(msg)) {
        throw new Error(
          conn.isLocal
            ? '本地视觉识题超时或连接中断，请确认 Ollama 服务及热点连通后点「用原裁剪图重识」。'
            : '云端视觉识题请求超时或网络抖动（已自动重试一次），请点「用原裁剪图重识」或直接粘贴题目。',
        );
      }
      throw err;
    }
  }
}
