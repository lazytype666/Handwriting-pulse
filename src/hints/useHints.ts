import { useCallback, useEffect, useRef, useState } from 'react';
import { getEffectiveLlmConfig } from '../config/apiConfig';
import type { HandwritingPulseEngine, HintStyle } from '../engine';
import { filterSafeHintText } from './safety';
import { getHint, type HintLevel, type HintRequest } from './service';

type TriggerEvent = Pick<HintRequest, 'type' | 'durationMs' | 'reason'> & {origin?: 'automatic'|'manual'|'candidate'};

export interface CurrentHint {
  level: HintLevel;
  type: HintRequest['type'];
  source: 'loading' | 'online' | 'offline' | 'cache';
  style?: HintStyle;
  text: string;
  reason?: string;
  stepTag?: string;
  upgrading?: boolean;
  nudge?: boolean;
}

// 提示框在用户停笔思考时保持稳定不再 8 秒反复闪烁；用户一开始书写即自动消失，仅保底 60 秒自动收起
const SAFETY_AUTO_HIDE_MS = 60000;
const AUTO_RETRIGGER_COOLDOWN_MS = 12000;

export function useHints(
  question: string,
  engine?: HandwritingPulseEngine,
  onFeedbackRecorded?: () => void,
) {
  const [current, setCurrent] = useState<CurrentHint | null>(null);
  const currentRef = useRef<CurrentHint | null>(null);
  const active = useRef<{ request: HintRequest; controller: AbortController } | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const lastDismissAtRef = useRef<number>(0);
  const stepHintCacheRef = useRef<Map<string, { text: string; source: 'online' | 'offline' | 'cache' }>>(
    new Map(),
  );

  const updateCurrent = useCallback((next: CurrentHint | null) => {
    const request = active.current?.request;
    if (next && request) {
      const safe = filterSafeHintText(next.text, request.sealedFinalAnswer);
      next = { ...next, reason: request.reason, text: safe ?? '先对照题干，检查刚才这一步用了哪些条件？' };
    }
    currentRef.current = next;
    setCurrent(next);
  }, []);

  const clear = useCallback(() => {
    active.current?.controller.abort();
    active.current = null;
    clearTimeout(timer.current);
  }, []);

  const dismiss = useCallback(() => {
    clear();
    lastDismissAtRef.current = Date.now();
    updateCurrent(null);
    if (engine) {
      const entry = engine.recordExplicitFeedback('dismiss');
      if (entry) onFeedbackRecorded?.();
    }
  }, [clear, engine, onFeedbackRecorded, updateCurrent]);

  const dismissWithThinking = useCallback(() => {
    clear();
    lastDismissAtRef.current = Date.now();
    updateCurrent(null);
    if (engine) {
      const entry = engine.recordExplicitFeedback('thinking');
      if (entry) onFeedbackRecorded?.();
    }
  }, [clear, engine, onFeedbackRecorded, updateCurrent]);

  /** 用户重新落笔书写时自动收起提示框：不算负反馈，保留隐式正向恢复观测 */
  const dismissOnWriteStart = useCallback(() => {
    if (!currentRef.current && !active.current) return;
    clear();
    lastDismissAtRef.current = Date.now();
    updateCurrent(null);
  }, [clear, updateCurrent]);

  // 换题时清空当前提示与步骤级提示缓存
  useEffect(() => {
    clear();
    stepHintCacheRef.current.clear();
    lastDismissAtRef.current = 0;
    updateCurrent(null);
    return clear;
  }, [question, clear, updateCurrent]);

  const show = useCallback(
    (request: HintRequest, keepPreviousWhileLoading = false) => {
      clear();
      const controller = new AbortController();
      const style = engine ? engine.selectStyleForStall(request.type, request.style) : request.style;
      const syntaxCtx = engine?.getSyntaxContextForHint() ?? {};
      const enriched: HintRequest = {
        question: request.question, level: request.level, type: request.type,
        durationMs: request.durationMs, reason: request.reason, ...syntaxCtx, style,
      };
      active.current = { request: enriched, controller };
      const { type, level } = enriched;

      const stepTag =
        enriched.matchedStepIndex !== undefined && enriched.matchedStepIndex >= 0
          ? `第 ${enriched.matchedStepIndex + 1}/${enriched.totalSteps ?? '?'} 步`
          : undefined;

      const scheduleAutoHide = (resolvedStyle?: HintStyle) => {
        if (engine && resolvedStyle) engine.beginHintObservation(resolvedStyle);
        clearTimeout(timer.current);
        timer.current = setTimeout(() => {
          clear();
          lastDismissAtRef.current = Date.now();
          updateCurrent(null);
        }, SAFETY_AUTO_HIDE_MS);
      };

      const stepCacheKey = JSON.stringify([
        enriched.question.trim(), type, enriched.reason, enriched.pitfallWarning, enriched.currentStepGoal,
        enriched.matchedStepIndex ?? -1,
        enriched.recognizedLatex, enriched.strokeCount, enriched.recentInk, enriched.missingExpectedTokens,
        level,
        style ?? 'default',
      ]);
      if (stepHintCacheRef.current.size >= 64) stepHintCacheRef.current.clear();

      // 1. 命中当前笔迹与步骤对应的精准缓存 -> 零闪烁秒出
      const memoHit = stepHintCacheRef.current.get(stepCacheKey);
      if (memoHit) {
        updateCurrent({ level, type, source: memoHit.source, style, text: memoHit.text, stepTag });
        scheduleAutoHide(style);
        return;
      }

      // 2. 若命中明确的当前易错陷阱预警且处于 L0/L1 -> 立即靶向弹出
      if ((level === 0 || level === 1) && enriched.pitfallWarning) {
        updateCurrent({
          level,
          type,
          source: 'cache',
          style,
          text: enriched.pitfallWarning,
          stepTag,
        });
        scheduleAutoHide(style);
        return;
      }

      const hasOnlineLlm = getEffectiveLlmConfig() !== null;
      const hasLiveWriting = (enriched.strokeCount ?? 0) > 0 || Boolean(enriched.recognizedLatex);

      // 3. 若尚未落笔且离线/无在线模型，或预热图谱命中且无在线定向需求，先查缓存或本地步骤合成
      if (!hasOnlineLlm && engine && style && enriched.question.trim()) {
        void engine
          .tryEdgeAdapterHint({
            question: enriched.question,
            type,
            level,
            durationMs: enriched.durationMs,
            style,
          })
          .then((edgeText) => {
            if (active.current?.controller !== controller) return;
            const text =
              edgeText ||
              engine.lookupCachedHint(enriched.question, level, style) ||
              engine.getOfflineHintText(type, level, style);
            stepHintCacheRef.current.set(stepCacheKey, { text, source: 'offline' });
            updateCurrent({ level, type, source: 'offline', style, text, stepTag });
            scheduleAutoHide(style);
          });
        return;
      }

      // 4. 在线 LLM 可用：若已有笔迹或点击逐级深入，始终带上当前笔迹与步骤上下文动态请求定向提示
      //    升级层级时保持卡片内容平稳过渡（不闪白、不跳动）
      if (keepPreviousWhileLoading && currentRef.current) {
        updateCurrent({
          ...currentRef.current,
          upgrading: true,
        });
      } else if (!hasLiveWriting && engine && style && enriched.question.trim()) {
        const cached = engine.lookupCachedHint(enriched.question, level, style);
        if (cached) {
          updateCurrent({ level, type, source: 'cache', style, text: cached, stepTag });
          scheduleAutoHide(style);
          return;
        }
        updateCurrent({
          level,
          type,
          source: 'loading',
          style,
          text: '正在结合你的当前草稿准备提示…',
          stepTag,
        });
      } else {
        updateCurrent({
          level,
          type,
          source: 'loading',
          style,
          text: '正在结合你当前写出的步骤生成针对性提示…',
          stepTag,
        });
      }

      void getHint(enriched, controller.signal).then(async (result) => {
        if (active.current?.controller !== controller) return;
        let finalResult = result;

        if (finalResult.source === 'offline' && engine && style && enriched.question.trim()) {
          const edgeText = await engine.tryEdgeAdapterHint({
            question: enriched.question,
            type,
            level,
            durationMs: enriched.durationMs,
            style,
          });
          if (active.current?.controller !== controller) return;
          if (edgeText) {
            finalResult = { source: 'offline', style, text: edgeText };
          }
        }

        stepHintCacheRef.current.set(stepCacheKey, {
          text: finalResult.text,
          source: finalResult.source,
        });
        updateCurrent({ level, type, ...finalResult, stepTag, upgrading: false });
        scheduleAutoHide(finalResult.style ?? style);
      });
    },
    [clear, engine, updateCurrent],
  );

  const trigger = useCallback(
    (
      { type, durationMs, reason, origin }: TriggerEvent,
      preferredStyle?: HintStyle,
      initialLevel: HintLevel = 1,
      force = false,
    ) => {
      // 防闪烁硬锁：非用户主动点击时，若当前已有提示卡展示或刚收起不足 12 秒，直接忽略重复触发
      if (!force) {
        if (currentRef.current !== null || active.current) return false;
        if (Date.now() - lastDismissAtRef.current < AUTO_RETRIGGER_COOLDOWN_MS) return false;
      }
      if (!force && origin === 'automatic') {
        // Keep the interruption small. Compute the full context only on explicit expansion.
        const state = engine?.getCognitiveState();
        const step = state && state.matchedStepIndex >= 0 ? '第 ' + (state.matchedStepIndex + 1) + ' 步' : undefined;
        const request: HintRequest = {question, type, durationMs, reason, level:0};
        active.current = {request, controller:new AbortController()};
        updateCurrent({level:0,type,source:'offline',nudge:true,stepTag:step,
          text: step ? '要一起核对' + step + '吗？' : '需要一点提示吗？'});
        timer.current = setTimeout(dismissOnWriteStart, SAFETY_AUTO_HIDE_MS);
        return true;
      }
      show({ question, type, durationMs, reason, level: initialLevel, style: preferredStyle }, false);
      return true;
    },
    [question, show, engine, updateCurrent, dismissOnWriteStart],
  );

  const advance = useCallback(() => {
    const previous = active.current?.request;
    if (previous && previous.level < 3) {
      if (engine && !currentRef.current?.nudge) {
        const entry = engine.recordExplicitFeedback('request_more');
        if (entry) onFeedbackRecorded?.();
      }
      const nextLevel: HintLevel =
        previous.level === 0 ? 1 : previous.level === 1 ? 2 : 3;
      show({ ...previous, level: nextLevel }, !currentRef.current?.nudge);
    }
  }, [engine, onFeedbackRecorded, show]);

  return { current, trigger, advance, dismiss, dismissWithThinking, dismissOnWriteStart };
}
