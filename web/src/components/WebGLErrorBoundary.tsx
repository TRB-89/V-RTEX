import React from 'react';

interface WebGLErrorBoundaryProps {
  children: React.ReactNode;
  fallback?: React.ReactNode;
}

interface WebGLErrorBoundaryState {
  hasError: boolean;
}

/**
 * Isolates WebGL / Three.js rendering failures so a missing GPU context or
 * 3D driver issue never crashes the surrounding React application.
 */
export class WebGLErrorBoundary extends React.Component<
  WebGLErrorBoundaryProps,
  WebGLErrorBoundaryState
> {
  constructor(props: WebGLErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false };
  }

  static getDerivedStateFromError(): WebGLErrorBoundaryState {
    return { hasError: true };
  }

  componentDidCatch(error: unknown) {
    console.warn('[VØRTEX 3D] WebGL/Three.js fallback activated:', error);
  }

  render() {
    if (this.state.hasError) {
      return (
        this.props.fallback ?? (
          <div className="w-full h-full flex items-center justify-center min-h-[340px]">
            <div className="w-64 h-64 rounded-full border border-steel/30 bg-obsidian-surface/60 flex flex-col items-center justify-center text-ash text-xs font-mono text-center px-4 gap-2">
              <span className="text-chrome tracking-widest uppercase text-[11px]">
                3D Viewport Standby
              </span>
              <span className="text-[10px] text-violet-muted">
                WebGL acceleration unavailable in this browser context
              </span>
            </div>
          </div>
        )
      );
    }

    return this.props.children;
  }
}
