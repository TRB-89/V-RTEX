import { describe, it, expect } from 'vitest';
import {
  classifyHandGesture,
  computeNormalizedPinchRatio,
  DualHandTracker,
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

    // Release pinch, wait past 600ms post-pinch suppression, then hold open palm >= 500ms
    sm.update(open, 1800);
    expect(sm.update(open, 2450).action).toBe('NONE');
    expect(sm.update(open, 3000).action).toBe('CONFIRM_MEASUREMENT');
    expect(sm.update(open, 3150).action).toBe('NONE');

    // Closed fist hold >= 900ms resets once
    const fist = makeBaseHand();
    expect(sm.update(fist, 3300).action).toBe('NONE');
    expect(sm.update(fist, 4250).action).toBe('RESET_MEASUREMENT');
  });

  it('prevents held-pinch re-triggers, suppresses post-pinch confirm/reset conflicts, and survives 1-frame dropouts', () => {
    const tracker = new DualHandTracker({
      alpha: 1.0,
      pinchCooldownMs: 400,
      confirmHoldMs: 400,
      resetHoldMs: 800,
      postPinchSuppressMs: 600,
      missingGraceMs: 150,
    });

    const pinch = makeBaseHand();
    pinch[8] = { x: 0.45, y: 0.25, z: 0 };
    pinch[4] = { x: 0.47, y: 0.25, z: 0 };

    const open = makeBaseHand();
    open[6] = { x: 0.45, y: 0.40, z: 0 }; open[8] = { x: 0.45, y: 0.22, z: 0 };
    open[10] = { x: 0.50, y: 0.38, z: 0 }; open[12] = { x: 0.50, y: 0.20, z: 0 };
    open[14] = { x: 0.54, y: 0.40, z: 0 }; open[16] = { x: 0.54, y: 0.22, z: 0 };
    open[18] = { x: 0.58, y: 0.43, z: 0 }; open[20] = { x: 0.58, y: 0.28, z: 0 };

    // Frame 1: rising edge pinch -> ENTER + CAPTURE_POINT
    const f1 = tracker.update([pinch], [[{ categoryName: 'Left', score: 0.95 }]], false, 1000);
    expect(f1.captureOrder).toEqual(['Left']);
    expect(f1.left.pinchEvent).toBe('ENTER');

    // Frame 2: held pinch -> NO new capture
    const f2 = tracker.update([pinch], [[{ categoryName: 'Left', score: 0.95 }]], false, 1100);
    expect(f2.captureOrder).toEqual([]);
    expect(f2.left.pinchEvent).toBe('NONE');

    // Frame 3: 1-frame transient dropout (50ms < 150ms grace)
    const f3 = tracker.update([], undefined, false, 1150);
    expect(f3.status).toBe('NO HANDS DETECTED');

    // Frame 4: hand returns still pinching -> grace period preserves held pinch state, no double capture!
    const f4 = tracker.update([pinch], [[{ categoryName: 'Left', score: 0.95 }]], false, 1200);
    expect(f4.captureOrder).toEqual([]);

    // Frame 5: release pinch -> RELEASE event
    const f5 = tracker.update([open], [[{ categoryName: 'Left', score: 0.95 }]], false, 1300);
    expect(f5.left.pinchEvent).toBe('RELEASE');
    expect(f5.left.action).toBe('NONE');

    // Frame 6: open palm inside postPinchSuppressMs (1300 + 600 = 1900) must NOT confirm even after 450ms
    const f6 = tracker.update([open], [[{ categoryName: 'Left', score: 0.95 }]], false, 1750);
    expect(f6.left.action).toBe('NONE');

    // After suppression expires (1950) + confirmHoldMs (400) -> confirms cleanly
    tracker.update([open], [[{ categoryName: 'Left', score: 0.95 }]], false, 1950);
    const f8 = tracker.update([open], [[{ categoryName: 'Left', score: 0.95 }]], false, 2400);
    expect(f8.left.action).toBe('CONFIRM_MEASUREMENT');
  });

  it('smooths landmarks temporally via LandmarkSmoother', () => {
    const smoother = new LandmarkSmoother(0.5);
    const l1 = [{ x: 0.0, y: 0.0, z: 0.0 }];
    const l2 = [{ x: 1.0, y: 1.0, z: 0.0 }];
    expect(smoother.smooth(l1)[0].x).toBe(0);
    expect(smoother.smooth(l2)[0].x).toBeCloseTo(0.5, 5);
    expect(smoother.smooth(l2)[0].x).toBeCloseTo(0.75, 5);
  });

  it('tracks both hands independently with simultaneous pinch and non-blocking cooldowns', () => {
    const tracker = new DualHandTracker({ alpha: 1.0, pinchCooldownMs: 600 });

    const leftPoint = makeBaseHand();
    leftPoint[6] = { x: 0.25, y: 0.40, z: 0 }; leftPoint[8] = { x: 0.25, y: 0.25, z: 0 };

    const rightPinch = makeBaseHand();
    rightPinch[8] = { x: 0.75, y: 0.25, z: 0 }; rightPinch[4] = { x: 0.77, y: 0.25, z: 0 };

    // Both hands present, Right pinches
    const r1 = tracker.update(
      [leftPoint, rightPinch],
      [[{ categoryName: 'Left', score: 0.95 }], [{ categoryName: 'Right', score: 0.92 }]],
      false,
      1000
    );
    expect(r1.status).toBe('2 HANDS TRACKED');
    expect(r1.captureOrder).toEqual(['Right']);

    // 100ms later (inside Right's 600ms cooldown), Left pinches -> MUST NOT be blocked by Right!
    const leftPinch = makeBaseHand();
    leftPinch[8] = { x: 0.25, y: 0.25, z: 0 }; leftPinch[4] = { x: 0.27, y: 0.25, z: 0 };
    const r2 = tracker.update(
      [leftPinch, rightPinch],
      [[{ categoryName: 'Left', score: 0.95 }], [{ categoryName: 'Right', score: 0.92 }]],
      false,
      1100
    );
    expect(r2.captureOrder).toEqual(['Left']);

    // One hand leaves -> continues tracking remaining hand
    const r3 = tracker.update([leftPoint], [[{ categoryName: 'Left', score: 0.95 }]], false, 1200);
    expect(r3.status).toBe('LEFT HAND TRACKED');
    expect(r3.right.detected).toBe(false);

    // Release both, then simultaneous two-hand pinch
    tracker.update(
      [leftPoint, leftPoint],
      [[{ categoryName: 'Left', score: 0.9 }], [{ categoryName: 'Right', score: 0.9 }]],
      false,
      2000
    );
    const r4 = tracker.update(
      [leftPinch, rightPinch],
      [[{ categoryName: 'Left', score: 0.9 }], [{ categoryName: 'Right', score: 0.9 }]],
      false,
      2100
    );
    expect(r4.captureOrder).toEqual(['Left', 'Right']);
  });
});
