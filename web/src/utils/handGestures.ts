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
}

/**
 * Debounced gesture state machine with cooldowns and deliberate hold durations
 * for confirm (OPEN_PALM) and reset (CLOSED_FIST).
 */
export class GestureStateMachine {
  private lastGesture: GestureType = 'NONE';
  private lastPinchAtMs = -Infinity;
  private holdStartMs: number | null = null;
  private holdTriggered = false;

  private readonly pinchCooldownMs: number;
  private readonly confirmHoldMs: number;
  private readonly resetHoldMs: number;

  constructor(options?: {
    pinchCooldownMs?: number;
    confirmHoldMs?: number;
    resetHoldMs?: number;
  }) {
    this.pinchCooldownMs = options?.pinchCooldownMs ?? 600;
    this.confirmHoldMs = options?.confirmHoldMs ?? 450;
    this.resetHoldMs = options?.resetHoldMs ?? 800;
  }

  update(landmarks: HandLandmark[], nowMs: number): GestureEventResult {
    const gesture = classifyHandGesture(landmarks, this.lastGesture === 'PINCH');

    if (gesture !== this.lastGesture) {
      this.holdStartMs = gesture === 'OPEN_PALM' || gesture === 'CLOSED_FIST' ? nowMs : null;
      this.holdTriggered = false;
    }

    let action: GestureEventResult['action'] = 'NONE';

    if (gesture === 'PINCH' && this.lastGesture !== 'PINCH') {
      if (nowMs - this.lastPinchAtMs >= this.pinchCooldownMs) {
        this.lastPinchAtMs = nowMs;
        action = 'CAPTURE_POINT';
      }
    } else if (gesture === 'OPEN_PALM' && !this.holdTriggered && this.holdStartMs !== null) {
      if (nowMs - this.holdStartMs >= this.confirmHoldMs) {
        this.holdTriggered = true;
        action = 'CONFIRM_MEASUREMENT';
      }
    } else if (gesture === 'CLOSED_FIST' && !this.holdTriggered && this.holdStartMs !== null) {
      if (nowMs - this.holdStartMs >= this.resetHoldMs) {
        this.holdTriggered = true;
        action = 'RESET_MEASUREMENT';
      }
    }

    this.lastGesture = gesture;
    return { gesture, action };
  }

  reset() {
    this.lastGesture = 'NONE';
    this.holdStartMs = null;
    this.holdTriggered = false;
  }
}
