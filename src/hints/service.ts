import { getEffectiveLlmConfig } from '../config/apiConfig';
import type { HintStyle } from '../engine/personalizedPolicy';
import { getOfflineStyledHint } from '../engine/solutionCache';
import type { StallType } from '../stalls';
import {
  filterSafeHintText,
  levelInstructions,
  readHintFromCompletion,
  resolveChatEndpoint,
  styleInstructions,
  systemMessage,
  TIMEOUT_MS,
  type CompletionResponse,
  type HintLevel,
} from './safety';

export type { HintLevel } from './safety';

export interface HintRequest {
  recentInk?: string;
  reason?: string;
  question: string;
  type: StallType;
  level: HintLevel;
  durationMs: number;
  style?: HintStyle;
  recognizedLatex?: string;
  matchedStepIndex?: number;
  totalSteps?: number;
  stepProgress?: number;
  anchorGap?: number;
  strokeCount?: number;
  currentStepGoal?: string;
  nextStepGoal?: string;
  remainingStepGoals?: string[];
  missingExpectedTokens?: string[];
  pitfallWarning?: string;
  sealedFinalAnswer?: string;
}

export interface HintResult {
  text: string;
  source: 'online' | 'offline' | 'cache';
  style?: HintStyle;
}

function offlineHint({ type, level, style }: HintRequest): HintResult {
  return {
    source: 'offline',
    style,
    text: getOfflineStyledHint(type, level, style ?? 'socratic_question'),
  };
}

export async function getHint(request: HintRequest, signal?: AbortSignal): Promise<HintResult> {
  const fallback = offlineHint(request);
  const llmCfg = getEffectiveLlmConfig();
  const question = request.question.trim();
  if (!question || !llmCfg || signal?.aborted) return fallback;
  const { base, apiKey: key, model } = llmCfg;
  const endpoint = resolveChatEndpoint(base, false);
  const controller = new AbortController();
  const abort = () => controller.abort();
  const deadline = new Promise<HintResult>((resolve) => {
    controller.signal.addEventListener('abort', () => resolve(fallback), { once: true });
  });
  signal?.addEventListener('abort', abort);
  const timeout = setTimeout(abort, TIMEOUT_MS);
  try {
    const triggerText =
      request.type === 'pause_erase'
        ? '停顿涂改'
        : request.type === 'speed_drop'
          ? '速度骤降'
          : '推导停滞';

    const payload: Record<string, unknown> = {
      题干: question,
      卡壳表现: triggerText,
      ...(request.reason ? { 近期笔迹与求助原因: request.reason } : {}),
      ...(request.recentInk ? { 近期局部书写摘要: request.recentInk } : {}),
      已书写笔画数: request.strokeCount ?? 0,
      ...(request.recognizedLatex
        ? { 学生当前手写识别算式: request.recognizedLatex }
        : { 学生当前草稿状态: (request.strokeCount ?? 0) > 0 ? '已有少量草稿但尚未形成完整公式' : '尚未落笔' }),
      ...(request.matchedStepIndex !== undefined && request.matchedStepIndex >= 0
        ? {
            当前匹配步骤: `第 ${request.matchedStepIndex + 1} / ${request.totalSteps ?? '?'} 步`,
            步骤推进度百分比: Math.round((request.stepProgress ?? 0) * 100),
          }
        : {}),
      ...(request.currentStepGoal ? { 当前步骤目标: request.currentStepGoal } : {}),
      ...(request.nextStepGoal ? { 下一步过渡目标: request.nextStepGoal } : {}),
      ...(request.level === 3 && request.remainingStepGoals?.length
        ? { 剩余参考步骤路线: request.remainingStepGoals }
        : {}),
      ...(request.missingExpectedTokens?.length
        ? { 当前草稿疑似缺失的关键符号: request.missingExpectedTokens }
        : {}),
      ...(request.pitfallWarning ? { 疑似触发易错陷阱: request.pitfallWarning } : {}),
      目标层级: 'L' + request.level,
      层级要求: levelInstructions[request.level],
      ...(request.style ? { 风格要求: styleInstructions[request.style] } : {}),
    };

    const completion = async (): Promise<HintResult> => {
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      if (key) headers.Authorization = 'Bearer ' + key;
      const response = await fetch(endpoint, {
        method: 'POST',
        signal: controller.signal,
        headers,
        body: JSON.stringify({
          model,
          stream: false,
          temperature: 0.25,
          max_tokens: request.level === 3 ? 280 : 180,
          messages: [
            { role: 'system', content: systemMessage },
            { role: 'user', content: JSON.stringify(payload) },
          ],
        }),
      });
      if (!response.ok) return fallback;
      const rawHint = readHintFromCompletion((await response.json()) as CompletionResponse);
      const safeHint = filterSafeHintText(rawHint, request.sealedFinalAnswer);
      return safeHint ? { source: 'online', style: request.style, text: safeHint } : fallback;
    };
    return await Promise.race([completion(), deadline]);
  } catch {
    return fallback;
  } finally {
    clearTimeout(timeout);
    signal?.removeEventListener('abort', abort);
  }
}
