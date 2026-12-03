export interface HandLandmark {
  x: number;
  y: number;
  z: number;
}

export type GestureType = 'NONE' | 'INDEX_POINTING' | 'PINCH' | 'OPEN_PALM' | 'CLOSED_FIST';

export const HAND_CONNECTIONS: ReadonlyArray<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],       // Index
  [5, 9], [9, 10], [10, 11], [11, 12],  // Middle
  [9, 13], [13, 14], [14, 15], [15, 16],// Ring
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20], // Pinky & Palm
];

function dist2D(a: HandLandmark, b: HandLandmark): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/**
 * Exponential Moving Average (EMA) temporal filter for 21 hand landmarks.
 */
export class LandmarkSmoother {
  private prev: HandLandmark[] | null = null;
  private readonly alpha: number;

  constructor(alpha = 0.45) {
    this.alpha = Math.max(0.05, Math.min(1.0, alpha));
  }

  smooth(landmarks: HandLandmark[]): HandLandmark[] {
    if (!this.prev || this.prev.length !== landmarks.length) {
      this.prev = landmarks.map((l) => ({ ...l }));
      return this.prev;
    }

    const a = this.alpha;
    const next = landmarks.map((curr, idx) => {
      const p = this.prev![idx];
      return {
        x: a * curr.x + (1 - a) * p.x,
        y: a * curr.y + (1 - a) * p.y,
        z: a * curr.z + (1 - a) * p.z,
      };
    });
    this.prev = next;
    return next;
  }

  reset() {
    this.prev = null;
  }
}

/**
 * Computes scale-invariant pinch ratio = dist(thumb_tip[4], index_tip[8]) / dist(wrist[0], middle_mcp[9]).
 */
export function computeNormalizedPinchRatio(landmarks: HandLandmark[]): number {
  if (landmarks.length < 21) return Infinity;
  const handScale = dist2D(landmarks[0], landmarks[9]);
  if (handScale < 1e-4) return Infinity;
  const pinchDist = dist2D(landmarks[4], landmarks[8]);
  return pinchDist / handScale;
}

function isFingerExtended(
  landmarks: HandLandmark[],
  tipIdx: number,
  pipIdx: number,
  mcpIdx: number
): boolean {
  const wrist = landmarks[0];
  const tipDist = dist2D(wrist, landmarks[tipIdx]);
  const pipDist = dist2D(wrist, landmarks[pipIdx]);
  const mcpDist = dist2D(wrist, landmarks[mcpIdx]);
  return tipDist > pipDist * 1.05 && tipDist > mcpDist * 1.15;
}

/**
 * Classifies a 21-landmark hand pose with scale-invariant pinch hysteresis.
 */
export function classifyHandGesture(
  landmarks: HandLandmark[],
  wasPinching = false
): GestureType {
  if (landmarks.length < 21) return 'NONE';

  const pinchRatio = computeNormalizedPinchRatio(landmarks);
  // Hysteresis: enter pinch < 0.34, exit pinch > 0.48
  const isPinch = wasPinching ? pinchRatio <= 0.48 : pinchRatio < 0.34;
  if (isPinch) return 'PINCH';

  const indexExt = isFingerExtended(landmarks, 8, 6, 5);
  const middleExt = isFingerExtended(landmarks, 12, 10, 9);
  const ringExt = isFingerExtended(landmarks, 16, 14, 13);
  const pinkyExt = isFingerExtended(landmarks, 20, 18, 17);

  if (indexExt && !middleExt && !ringExt && !pinkyExt) {
    return 'INDEX_POINTING';
  }
  if (indexExt && middleExt && ringExt && pinkyExt) {
    return 'OPEN_PALM';
  }
  if (!indexExt && !middleExt && !ringExt && !pinkyExt) {
    return 'CLOSED_FIST';
  }

  return 'NONE';
}

export interface GestureEventResult {
  gesture: GestureType;
  action: 'NONE' | 'CAPTURE_POINT' | 'CONFIRM_MEASUREMENT' | 'RESET_MEASUREMENT';
  pinchEvent: 'NONE' | 'ENTER' | 'RELEASE';
}

/**
 * Debounced gesture state machine with cooldowns and deliberate hold durations
 * for confirm (OPEN_PALM) and reset (CLOSED_FIST), plus post-pinch conflict suppression.
 */
export class GestureStateMachine {
  private lastGesture: GestureType = 'NONE';
  private lastPinchAtMs = -Infinity;
  private lastPinchReleaseMs = -Infinity;
  private holdStartMs: number | null = null;
  private holdTriggered = false;

  private readonly pinchCooldownMs: number;
  private readonly confirmHoldMs: number;
  private readonly resetHoldMs: number;
  private readonly postPinchSuppressMs: number;

  constructor(options?: {
    pinchCooldownMs?: number;
    confirmHoldMs?: number;
    resetHoldMs?: number;
    postPinchSuppressMs?: number;
  }) {
    this.pinchCooldownMs = options?.pinchCooldownMs ?? 500;
    this.confirmHoldMs = options?.confirmHoldMs ?? 500;
    this.resetHoldMs = options?.resetHoldMs ?? 900;
    this.postPinchSuppressMs = options?.postPinchSuppressMs ?? 600;
  }

  update(landmarks: HandLandmark[], nowMs: number): GestureEventResult {
    const gesture = classifyHandGesture(landmarks, this.lastGesture === 'PINCH');
    let pinchEvent: GestureEventResult['pinchEvent'] = 'NONE';

    if (gesture === 'PINCH' && this.lastGesture !== 'PINCH') {
      pinchEvent = 'ENTER';
    } else if (gesture !== 'PINCH' && this.lastGesture === 'PINCH') {
      pinchEvent = 'RELEASE';
      this.lastPinchReleaseMs = nowMs;
    }

    const inPostPinchWindow =
      nowMs - this.lastPinchAtMs < this.postPinchSuppressMs ||
      nowMs - this.lastPinchReleaseMs < this.postPinchSuppressMs;

    if (gesture !== this.lastGesture) {
      this.holdStartMs =
        !inPostPinchWindow && (gesture === 'OPEN_PALM' || gesture === 'CLOSED_FIST')
          ? nowMs
          : null;
      this.holdTriggered = false;
    } else if (
      this.holdStartMs === null &&
      !inPostPinchWindow &&
      (gesture === 'OPEN_PALM' || gesture === 'CLOSED_FIST')
    ) {
      // Begin hold timer only after post-pinch suppression window expires
      this.holdStartMs = nowMs;
    }

    let action: GestureEventResult['action'] = 'NONE';

    if (pinchEvent === 'ENTER') {
      if (nowMs - this.lastPinchAtMs >= this.pinchCooldownMs) {
        this.lastPinchAtMs = nowMs;
        action = 'CAPTURE_POINT';
      }
    } else if (
      !inPostPinchWindow &&
      gesture === 'OPEN_PALM' &&
      !this.holdTriggered &&
      this.holdStartMs !== null
    ) {
      if (nowMs - this.holdStartMs >= this.confirmHoldMs) {
        this.holdTriggered = true;
        action = 'CONFIRM_MEASUREMENT';
      }
    } else if (
      !inPostPinchWindow &&
      gesture === 'CLOSED_FIST' &&
      !this.holdTriggered &&
      this.holdStartMs !== null
    ) {
      if (nowMs - this.holdStartMs >= this.resetHoldMs) {
        this.holdTriggered = true;
        action = 'RESET_MEASUREMENT';
      }
    }

    this.lastGesture = gesture;
    return { gesture, action, pinchEvent };
  }

  reset() {
    this.lastGesture = 'NONE';
    this.holdStartMs = null;
    this.holdTriggered = false;
  }
}

export type HandSide = 'Left' | 'Right';

export type DualHandStatus =
  | 'NO HANDS DETECTED'
  | 'LEFT HAND TRACKED'
  | 'RIGHT HAND TRACKED'
  | '2 HANDS TRACKED';

export interface TrackedHandOutput {
  side: HandSide;
  detected: boolean;
  landmarks: HandLandmark[];
  gesture: GestureType;
  action: GestureEventResult['action'];
  pinchEvent: GestureEventResult['pinchEvent'];
  confidence: number;
  cursorNorm: { x: number; y: number } | null;
}

export interface DualHandFrameResult {
  left: TrackedHandOutput;
  right: TrackedHandOutput;
  status: DualHandStatus;
  captureOrder: HandSide[];
}

interface HandSlot {
  smoother: LandmarkSmoother;
  sm: GestureStateMachine;
  lastWrist: { x: number; y: number } | null;
  lastSeenMs: number;
}

/**
 * Maintains independent smoothing, pinch hysteresis, cooldowns, and spatial
 * identity continuity for Left and Right hands simultaneously.
 */
export class DualHandTracker {
  private slots: Record<HandSide, HandSlot>;
  private readonly missingGraceMs: number;

  constructor(options?: {
    alpha?: number;
    pinchCooldownMs?: number;
    confirmHoldMs?: number;
    resetHoldMs?: number;
    postPinchSuppressMs?: number;
    missingGraceMs?: number;
  }) {
    const alpha = options?.alpha ?? 0.45;
    this.missingGraceMs = options?.missingGraceMs ?? 150;
    this.slots = {
      Left: {
        smoother: new LandmarkSmoother(alpha),
        sm: new GestureStateMachine(options),
        lastWrist: null,
        lastSeenMs: -Infinity,
      },
      Right: {
        smoother: new LandmarkSmoother(alpha),
        sm: new GestureStateMachine(options),
        lastWrist: null,
        lastSeenMs: -Infinity,
      },
    };
  }

  private emptyOutput(side: HandSide): TrackedHandOutput {
    return {
      side,
      detected: false,
      landmarks: [],
      gesture: 'NONE',
      action: 'NONE',
      pinchEvent: 'NONE',
      confidence: 0,
      cursorNorm: null,
    };
  }

  update(
    rawLandmarks: HandLandmark[][],
    rawHandednesses: Array<Array<{ categoryName?: string; score?: number }>> | undefined,
    mirrored: boolean,
    nowMs: number
  ): DualHandFrameResult {
    const assigned = new Map<HandSide, { lms: HandLandmark[]; conf: number }>();

    if (rawLandmarks.length === 1) {
      const cat = rawHandednesses?.[0]?.[0]?.categoryName;
      const conf = rawHandednesses?.[0]?.[0]?.score ?? 0.9;
      let side: HandSide = cat === 'Left' || cat === 'Right' ? cat : 'Right';
      if (mirrored) side = side === 'Left' ? 'Right' : 'Left';
      assigned.set(side, { lms: rawLandmarks[0], conf });
    } else if (rawLandmarks.length >= 2) {
      const cat0 = rawHandednesses?.[0]?.[0]?.categoryName;
      const cat1 = rawHandednesses?.[1]?.[0]?.categoryName;
      const conf0 = rawHandednesses?.[0]?.[0]?.score ?? 0.9;
      const conf1 = rawHandednesses?.[1]?.[0]?.score ?? 0.9;

      let s0: HandSide = cat0 === 'Left' || cat0 === 'Right' ? cat0 : 'Left';
      let s1: HandSide = cat1 === 'Left' || cat1 === 'Right' ? cat1 : 'Right';
      if (mirrored) {
        s0 = s0 === 'Left' ? 'Right' : 'Left';
        s1 = s1 === 'Left' ? 'Right' : 'Left';
      }

      if (s0 !== s1) {
        assigned.set(s0, { lms: rawLandmarks[0], conf: conf0 });
        assigned.set(s1, { lms: rawLandmarks[1], conf: conf1 });
      } else {
        // Spatial continuity disambiguation when MediaPipe assigns identical labels
        const w0 = rawLandmarks[0][0];
        const w1 = rawLandmarks[1][0];
        const prevL = this.slots.Left.lastWrist;
        const prevR = this.slots.Right.lastWrist;
        if (prevL && prevR && w0 && w1) {
          const d0L = Math.hypot(w0.x - prevL.x, w0.y - prevL.y);
          const d1L = Math.hypot(w1.x - prevL.x, w1.y - prevL.y);
          if (d0L <= d1L) {
            assigned.set('Left', { lms: rawLandmarks[0], conf: conf0 });
            assigned.set('Right', { lms: rawLandmarks[1], conf: conf1 });
          } else {
            assigned.set('Right', { lms: rawLandmarks[0], conf: conf0 });
            assigned.set('Left', { lms: rawLandmarks[1], conf: conf1 });
          }
        } else {
          // Deterministic fallback by horizontal screen position
          const x0 = mirrored ? 1 - (w0?.x ?? 0.5) : (w0?.x ?? 0.5);
          const x1 = mirrored ? 1 - (w1?.x ?? 0.5) : (w1?.x ?? 0.5);
          if (x0 <= x1) {
            assigned.set('Left', { lms: rawLandmarks[0], conf: conf0 });
            assigned.set('Right', { lms: rawLandmarks[1], conf: conf1 });
          } else {
            assigned.set('Right', { lms: rawLandmarks[0], conf: conf0 });
            assigned.set('Left', { lms: rawLandmarks[1], conf: conf1 });
          }
        }
      }
    }

    const outputs: Record<HandSide, TrackedHandOutput> = {
      Left: this.emptyOutput('Left'),
      Right: this.emptyOutput('Right'),
    };
    const captureOrder: HandSide[] = [];

    (['Left', 'Right'] as HandSide[]).forEach((side) => {
      const slot = this.slots[side];
      const entry = assigned.get(side);
      if (!entry || entry.lms.length < 21) {
        if (nowMs - slot.lastSeenMs > this.missingGraceMs) {
          slot.smoother.reset();
          slot.sm.reset();
          slot.lastWrist = null;
        }
        return;
      }

      slot.lastSeenMs = nowMs;
      const smoothed = slot.smoother.smooth(entry.lms);
      slot.lastWrist = { x: smoothed[0].x, y: smoothed[0].y };
      const ev = slot.sm.update(smoothed, nowMs);
      if (ev.action === 'CAPTURE_POINT') {
        captureOrder.push(side);
      }

      outputs[side] = {
        side,
        detected: true,
        landmarks: smoothed,
        gesture: ev.gesture,
        action: ev.action,
        pinchEvent: ev.pinchEvent,
        confidence: entry.conf,
        cursorNorm: { x: smoothed[8].x, y: smoothed[8].y },
      };
    });

    let status: DualHandStatus = 'NO HANDS DETECTED';
    if (outputs.Left.detected && outputs.Right.detected) {
      status = '2 HANDS TRACKED';
    } else if (outputs.Left.detected) {
      status = 'LEFT HAND TRACKED';
    } else if (outputs.Right.detected) {
      status = 'RIGHT HAND TRACKED';
    }

    return {
      left: outputs.Left,
      right: outputs.Right,
      status,
      captureOrder,
    };
  }

  reset() {
    (['Left', 'Right'] as HandSide[]).forEach((side) => {
      this.slots[side].smoother.reset();
      this.slots[side].sm.reset();
      this.slots[side].lastWrist = null;
      this.slots[side].lastSeenMs = -Infinity;
    });
  }
}
