import { describe, it, expect, afterEach } from 'vitest';
import {
  detectXRCapabilities,
  detectWebcamARAvailability,
  evaluateQuadraticObjective,
} from '../xrCapabilities';

describe('VØRTEX WebXR Capability Detection', () => {
  const originalXr = Object.getOwnPropertyDescriptor(navigator, 'xr');

  afterEach(() => {
    if (originalXr) {
      Object.defineProperty(navigator, 'xr', originalXr);
    } else {
      delete (navigator as any).xr;
    }
  });

  it('reports xr_unavailable when navigator.xr is absent', async () => {
    Object.defineProperty(navigator, 'xr', { value: undefined, configurable: true });
    const res = await detectXRCapabilities();
    expect(res.navigatorXrAvailable).toBe(false);
    expect(res.arSupported).toBe(false);
    expect(res.vrSupported).toBe(false);
    expect(res.status).toBe('xr_unavailable');
  });

  it('reports ar_supported when immersive-ar is supported', async () => {
    Object.defineProperty(navigator, 'xr', {
      value: {
        isSessionSupported: async (mode: string) => mode === 'immersive-ar',
      },
      configurable: true,
    });
    const res = await detectXRCapabilities();
    expect(res.arSupported).toBe(true);
    expect(res.vrSupported).toBe(false);
    expect(res.status).toBe('ar_supported');
  });

  it('reports vr_supported when immersive-vr is supported', async () => {
    Object.defineProperty(navigator, 'xr', {
      value: {
        isSessionSupported: async (mode: string) => mode === 'immersive-vr',
      },
      configurable: true,
    });
    const res = await detectXRCapabilities();
    expect(res.arSupported).toBe(false);
    expect(res.vrSupported).toBe(true);
    expect(res.status).toBe('vr_supported');
  });

  it('reports ar_vr_supported when both modes are supported', async () => {
    Object.defineProperty(navigator, 'xr', {
      value: {
        isSessionSupported: async () => true,
      },
      configurable: true,
    });
    const res = await detectXRCapabilities();
    expect(res.status).toBe('ar_vr_supported');
  });

  it('handles isSessionSupported errors gracefully', async () => {
    Object.defineProperty(navigator, 'xr', {
      value: {
        isSessionSupported: async () => {
          throw new Error('Permissions Policy blocked XR');
        },
      },
      configurable: true,
    });
    const res = await detectXRCapabilities();
    expect(res.status).toBe('xr_unavailable');
  });

  it('evaluates QP objective accurately at analytical optimum', () => {
    const Q = [
      [2.0, 0.0],
      [0.0, 2.0],
    ];
    const c = [-2.0, -5.0];
    expect(evaluateQuadraticObjective(Q, c, 1.0, 2.5)).toBeCloseTo(-7.25, 8);
  });

  it('detects webcam AR availability via navigator.mediaDevices.getUserMedia', () => {
    const originalMediaDevices = Object.getOwnPropertyDescriptor(navigator, 'mediaDevices');
    Object.defineProperty(navigator, 'mediaDevices', {
      value: { getUserMedia: async () => ({}) },
      configurable: true,
    });
    expect(detectWebcamARAvailability()).toBe(true);

    Object.defineProperty(navigator, 'mediaDevices', {
      value: undefined,
      configurable: true,
    });
    expect(detectWebcamARAvailability()).toBe(false);

    if (originalMediaDevices) {
      Object.defineProperty(navigator, 'mediaDevices', originalMediaDevices);
    } else {
      delete (navigator as any).mediaDevices;
    }
  });
});
