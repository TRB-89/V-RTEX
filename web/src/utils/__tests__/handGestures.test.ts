import { describe, it, expect } from 'vitest';
import {
  classifyHandGesture,
  computeNormalizedPinchRatio,
  GestureStateMachine,
  LandmarkSmoother,
  type HandLandmark,
} from '../handGestures';

function makeBaseHand(): HandLandmark[] {
  // 21 landmarks in normalized [0..1] coords (y=0 top, y=1 bottom)
  const pts: HandLandmark[] = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  pts[0] = { x: 0.5, y: 0.8, z: 0 };   // Wrist
  pts[9] = { x: 0.5, y: 0.5, z: 0 };   // Middle MCP (handScale = 0.3)

  // Default: all fingers curled near palm
  pts[1] = { x: 0.46, y: 0.72, z: 0 };
  pts[2] = { x: 0.42, y: 0.65, z: 0 };
  pts[3] = { x: 0.40, y: 0.58, z: 0 };
  pts[4] = { x: 0.36, y: 0.52, z: 0 }; // Thumb tip far from index tip

  pts[5] = { x: 0.45, y: 0.52, z: 0 };
  pts[6] = { x: 0.45, y: 0.56, z: 0 };
  pts[7] = { x: 0.45, y: 0.60, z: 0 };
  pts[8] = { x: 0.45, y: 0.62, z: 0 };

  pts[10] = { x: 0.50, y: 0.56, z: 0 };
  pts[11] = { x: 0.50, y: 0.60, z: 0 };
  pts[12] = { x: 0.50, y: 0.62, z: 0 };

  pts[13] = { x: 0.54, y: 0.52, z: 0 };
  pts[14] = { x: 0.54, y: 0.56, z: 0 };
  pts[15] = { x: 0.54, y: 0.60, z: 0 };
  pts[16] = { x: 0.54, y: 0.62, z: 0 };

  pts[17] = { x: 0.58, y: 0.55, z: 0 };
  pts[18] = { x: 0.58, y: 0.59, z: 0 };
  pts[19] = { x: 0.58, y: 0.62, z: 0 };
  pts[20] = { x: 0.58, y: 0.64, z: 0 };
  return pts;
}

describe('VØRTEX Hand Gesture Engine', () => {
  it('detects scale-invariant PINCH with hysteresis', () => {
    const hand = makeBaseHand();
    // Extend index away from thumb
    hand[6] = { x: 0.45, y: 0.40, z: 0 };
    hand[8] = { x: 0.45, y: 0.25, z: 0 };
    expect(classifyHandGesture(hand, false)).toBe('INDEX_POINTING');

    // Bring thumb_tip[4] close to index_tip[8] (dist = 0.03, handScale = 0.3 -> ratio 0.1 < 0.34)
    hand[4] = { x: 0.48, y: 0.25, z: 0 };
    expect(computeNormalizedPinchRatio(hand)).toBeCloseTo(0.1, 4);
    expect(classifyHandGesture(hand, false)).toBe('PINCH');

    // Hysteresis zone (0.34 < ratio=0.40 <= 0.48): stays PINCH if wasPinching=true
    hand[4] = { x: 0.57, y: 0.25, z: 0 };
    expect(classifyHandGesture(hand, true)).toBe('PINCH');
    expect(classifyHandGesture(hand, false)).not.toBe('PINCH');
  });

  it('classifies OPEN_PALM and CLOSED_FIST accurately', () => {
    const palm = makeBaseHand();
    // Extend all 4 fingers upward
    palm[6] = { x: 0.45, y: 0.40, z: 0 }; palm[8] = { x: 0.45, y: 0.22, z: 0 };
    palm[10] = { x: 0.50, y: 0.38, z: 0 }; palm[12] = { x: 0.50, y: 0.20, z: 0 };
    palm[14] = { x: 0.54, y: 0.40, z: 0 }; palm[16] = { x: 0.54, y: 0.22, z: 0 };
    palm[18] = { x: 0.58, y: 0.43, z: 0 }; palm[20] = { x: 0.58, y: 0.28, z: 0 };
    expect(classifyHandGesture(palm, false)).toBe('OPEN_PALM');

    const fist = makeBaseHand();
    expect(classifyHandGesture(fist, false)).toBe('CLOSED_FIST');
  });

  it('debounces pinch cooldown and requires deliberate hold for confirm/reset', () => {
    const sm = new GestureStateMachine({ pinchCooldownMs: 500, confirmHoldMs: 400, resetHoldMs: 800 });

    const pinch = makeBaseHand();
    pinch[8] = { x: 0.45, y: 0.25, z: 0 };
    pinch[4] = { x: 0.47, y: 0.25, z: 0 };

    // First pinch triggers CAPTURE_POINT
    expect(sm.update(pinch, 1000).action).toBe('CAPTURE_POINT');

    // Release and immediate re-pinch within 500ms cooldown is suppressed
    const open = makeBaseHand();
    open[6] = { x: 0.45, y: 0.40, z: 0 }; open[8] = { x: 0.45, y: 0.22, z: 0 };
    open[10] = { x: 0.50, y: 0.38, z: 0 }; open[12] = { x: 0.50, y: 0.20, z: 0 };
    open[14] = { x: 0.54, y: 0.40, z: 0 }; open[16] = { x: 0.54, y: 0.22, z: 0 };
    open[18] = { x: 0.58, y: 0.43, z: 0 }; open[20] = { x: 0.58, y: 0.28, z: 0 };
    sm.update(open, 1100);
    expect(sm.update(pinch, 1200).action).toBe('NONE');

    // After cooldown expires, pinch triggers again
    sm.update(open, 1600);
    expect(sm.update(pinch, 1700).action).toBe('CAPTURE_POINT');

    // Open palm hold < 400ms does not confirm, >= 400ms confirms once
    expect(sm.update(open, 2000).action).toBe('NONE');
    expect(sm.update(open, 2450).action).toBe('CONFIRM_MEASUREMENT');
    expect(sm.update(open, 2600).action).toBe('NONE');

    // Closed fist hold >= 800ms resets once
    const fist = makeBaseHand();
    expect(sm.update(fist, 3000).action).toBe('NONE');
    expect(sm.update(fist, 3850).action).toBe('RESET_MEASUREMENT');
  });

  it('smooths landmarks temporally via LandmarkSmoother', () => {
    const smoother = new LandmarkSmoother(0.5);
    const l1 = [{ x: 0.0, y: 0.0, z: 0.0 }];
    const l2 = [{ x: 1.0, y: 1.0, z: 0.0 }];
    expect(smoother.smooth(l1)[0].x).toBe(0);
    expect(smoother.smooth(l2)[0].x).toBeCloseTo(0.5, 5);
    expect(smoother.smooth(l2)[0].x).toBeCloseTo(0.75, 5);
  });
});
