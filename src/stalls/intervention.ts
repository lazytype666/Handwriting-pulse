import type { Diagnostics, Stroke } from '../capture/recorder';
import type { CognitiveState, MotorFingerprint, CompanionMode } from '../engine/cognitiveState';
import type { StallEvent, Thresholds } from './config';

type Mark = { x: number; y: number; t: number; edit: boolean; speed: number; id: number };
const median = (values: number[]) => values.sort((a, b) => a - b)[Math.floor(values.length / 2)] ?? 0;

// Only completed strokes enter this bounded window. Stationary diagnostic frames are not slow ink.
export class InterventionGate {
  private marks: Mark[] = [];
  private speeds: number[] = [];
  private touch?: StallEvent;
  private cognitiveAt = -Infinity;
  private until = 0;
  private refusals = 0;
  private lastRefusal = -Infinity;
  private consumed = true;
  private serial = 0;

  resetPersonalization() {
    this.resetWindow();
    this.speeds = [];
    this.until = 0;
    this.refusals = 0;
    this.lastRefusal = -Infinity;
  }

  summary(now: number) {
    const recent = this.marks.filter((m) => now - m.t <= 18000);
    const last = recent[recent.length - 1];
    if (!last) return undefined;
    const edits = recent.filter((m) => m.edit).length;
    const nearby = recent.filter((m) => !m.edit && Math.hypot(m.x - last.x, m.y - last.y) <= 54).length;
    return '近期落笔' + (recent.length - edits) + '次，末笔附近' + nearby + '笔，修改' + edits + '次';
  }

  resetWindow() {
    this.marks = [];
    this.touch = undefined;
    this.cognitiveAt = -Infinity;
    this.consumed = true;
  }

  feedback(action: 'thinking' | 'dismiss' | 'request_more', now: number) {
    if (action === 'request_more') {
      this.refusals = 0;
      this.until = now + 12000;
    } else {
      this.refusals = now - this.lastRefusal > 300000 ? 1 : Math.min(4, this.refusals + 1);
      this.lastRefusal = now;
      const base = action === 'thinking' ? 45000 : 15000;
      this.until = Math.max(this.until, now + Math.min(180000, base * 2 ** (this.refusals - 1)));
    }
    this.resetWindow();
  }

  suggest(event: StallEvent) {
    if (event.type === 'cognitive_stall') this.cognitiveAt = event.startedAt;
    else this.touch = event;
  }

  observe(stroke: Stroke, undo = false, now = Date.now()) {
    const pts = stroke.points;
    if (!pts.length) return;
    const edit = undo || stroke.tool === 'eraser';
    // Restoring an old stroke is not new writing.
    if (!undo && now - pts[pts.length - 1].t > 3000) return;
    let x = 0,
      y = 0,
      distance = 0;
    for (let i = 0; i < pts.length; i++) {
      x += pts[i].x;
      y += pts[i].y;
      if (i) distance += Math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
    }
    const elapsed = pts[pts.length - 1].t - pts[0].t;
    const speed = !edit && elapsed >= 40 && distance >= 5 ? distance / elapsed : 0;
    if (speed) this.speeds = [...this.speeds.slice(-31), speed];
    if (undo) this.marks = this.marks.filter((m) => m.edit || m.id !== stroke.id);
    // A multi-stroke scribble erase dispatches several undo notifications.
    const last = this.marks[this.marks.length - 1];
    if (edit && last?.edit && now - last.t < 180) return;
    this.marks = [
      ...this.marks.slice(-23),
      { x: x / pts.length, y: y / pts.length, t: now, edit, speed, id: stroke.id },
    ];
    if (!edit) this.consumed = false;
  }

  decide(
    d: Diagnostics,
    limits: Thresholds,
    state: CognitiveState,
    fp: MotorFingerprint,
    mode: CompanionMode,
    now: number,
  ): StallEvent | null {
    if (d.pauseMs >= 20000) this.resetWindow();
    const last = this.marks[this.marks.length - 1];
    if (
      !last ||
      this.consumed ||
      last.edit ||
      now < this.until ||
      d.writing ||
      d.pauseMs < 1200 ||
      now - last.t > 18000 ||
      now < last.t
    )
      return null;
    const recent = this.marks.filter((m) => now - m.t <= 18000);
    const local = recent.filter((m) => Math.hypot(m.x - last.x, m.y - last.y) <= 54);
    const ink = local.filter((m) => !m.edit);
    const edits = local.length - ink.length;
    const candidate = this.touch && now - this.touch.startedAt <= 8000 ? this.touch : undefined;
    const cold = fp.sampleCount < 6;
    const usual = Math.exp(fp.pauseLogMean + fp.pauseLogStd);
    const wait = cold ? limits.stallMs : Math.max(limits.stallMs * 0.7, Math.min(10000, usual));
    const pause = d.pauseMs >= wait;
    const slow =
      candidate?.type === 'speed_drop' ||
      (this.speeds.length >= 8 && last.speed > 0 && last.speed < median(this.speeds.slice(0, -1)) * 0.5);
    // Count separate returns to a location, not adjacent points in a single character.
    const retries = ink.filter(
      (m, i) => i > 0 && m.t - ink[i - 1].t >= 850 && Math.hypot(m.x - ink[i - 1].x, m.y - ink[i - 1].y) < 18,
    ).length;
    const pitfall = state.pitfallProb >= 0.68 && !!state.recognizedLatex;
    const model = now - this.cognitiveAt <= 8000;
    if (!pitfall && (state.cognitiveCategory === 'DEEP_THINKING_HOLD' || state.stepAdvancePulse >= 0.45)) return null;
    if (!pause && edits < 2 && !pitfall) return null;
    if (!edits && retries < 2 && !pitfall && !(slow && model)) return null;

    const reasons: string[] = [];
    let score = 0;
    if (pause) {
      score += 0.24;
      reasons.push('停笔较久');
    }
    if (edits) {
      score += edits >= 2 ? 0.55 : 0.22;
      reasons.push('附近修改' + edits + '次');
    }
    if (retries >= 2) {
      score += 0.48;
      reasons.push('同处反复尝试');
    }
    if (slow) {
      score += 0.22;
      reasons.push('书写减慢');
    }
    if (pitfall) {
      score += 0.43;
      reasons.push('疑似步骤偏差');
    }
    if (model) {
      score += 0.17;
      reasons.push('推导停滞');
    }
    if (candidate?.type === 'pause_erase' && edits) {
      score += 0.09;
      reasons.push('停顿后重写');
    }
    const penalty = now - this.lastRefusal < 300000 ? 0.045 * this.refusals : 0;
    const threshold = (mode === 'zen' ? 0.79 : mode === 'coach' ? 0.58 : 0.63) + (cold ? 0.06 : 0) + penalty;
    if (score < threshold) return null;
    this.consumed = true;
    this.until = now + Math.max(12000, limits.cooldownMs);
    this.cognitiveAt = -Infinity;
    this.touch = undefined;
    return {
      origin: 'automatic',
      id: ++this.serial + 1000000,
      type: candidate?.type ?? 'cognitive_stall',
      startedAt: now,
      durationMs: d.pauseMs,
      x: last.x,
      y: last.y,
      reason: reasons.join('、'),
      confidence: Math.min(1, Math.round(score * 100) / 100),
    };
  }
}
