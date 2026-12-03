import React, { useState, useEffect, Suspense, lazy } from 'react';
import { Navbar } from './components/Navbar';
import { LandingPage } from './components/LandingPage';
import { OptimizationWorkspace } from './components/OptimizationWorkspace';
import { ResultsReportModal } from './components/ResultsReportModal';

const MatrixInspector = lazy(() =>
  import('./components/MatrixInspector').then((m) => ({ default: m.MatrixInspector }))
);
const ConvergenceLab = lazy(() =>
  import('./components/ConvergenceLab').then((m) => ({ default: m.ConvergenceLab }))
);
const GpuPerformanceLab = lazy(() =>
  import('./components/GpuPerformanceLab').then((m) => ({ default: m.GpuPerformanceLab }))
);
const XRLab = lazy(() =>
  import('./components/XRLab').then((m) => ({ default: m.XRLab }))
);
const SpatialLab = lazy(() =>
  import('./components/SpatialLab').then((m) => ({ default: m.SpatialLab }))
);
import type { 
  SolverResult, 
  ProblemPreset, 
  Phase8EBenchmarkDataset,
  ProblemFormulation 
} from './types/solver';
import { 
  SolverApiClient, 
  type ApiCapabilitiesResponse, 
  type ApiHealthResponse 
} from './api/client';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<'overview' | 'workspace' | 'matrix' | 'convergence' | 'benchmarks' | 'xr' | 'spatial'>('overview');
  const [capabilities, setCapabilities] = useState<ApiCapabilitiesResponse | null>(null);
  const [health, setHealth] = useState<ApiHealthResponse | null>(null);
  const [apiStatus, setApiStatus] = useState<'checking' | 'online' | 'offline'>('checking');
  const [apiError, setApiError] = useState<string | null>(null);
  const [presets, setPresets] = useState<ProblemPreset[]>([]);
  const [benchmarkData, setBenchmarkData] = useState<Phase8EBenchmarkDataset | null>(null);
  const [activeResult, setActiveResult] = useState<SolverResult | null>(null);
  const [problemFormulation, setProblemFormulation] = useState<ProblemFormulation | null>(null);
  const [reducedMotion, setReducedMotion] = useState<boolean>(false);
  const [isReportOpen, setIsReportOpen] = useState<boolean>(false);

  // Health and capabilities verification function with retry support
  const checkHealthAndCapabilities = async () => {
    setApiStatus('checking');
    setApiError(null);
    try {
      const [h, c] = await Promise.all([
        SolverApiClient.getHealth(),
        SolverApiClient.getCapabilities(),
      ]);
      setHealth(h);
      setCapabilities(c);
      if (h.status === 'online' || h.status === 'healthy') {
        setApiStatus('online');
      } else {
        setApiStatus('offline');
      }
    } catch (err: any) {
      console.warn('Backend connection failed:', err);
      setApiStatus('offline');
      setApiError(err.message || 'Render backend is offline or sleeping.');
    }
  };

  // Fetch telemetry and datasets on mount
  useEffect(() => {
    checkHealthAndCapabilities();

    // 3. Presets
    SolverApiClient.getPresets()
      .then(setPresets)
      .catch((err) => console.warn('Could not load problem presets:', err));

    // 4. Phase 8E Benchmarks
    SolverApiClient.getBenchmarks()
      .then(setBenchmarkData)
      .catch((err) => console.warn('Could not load Phase 8E benchmarks:', err));
  }, []);

  // Adapt capabilities to DeviceTelemetryResponse format for LandingPage
  const deviceTelemetry = capabilities ? {
    cuda_available: capabilities.cuda.available,
    gpu: capabilities.cuda.available ? {
      device_id: 0,
      name: capabilities.cuda.device_name || "NVIDIA GeForce RTX 3050 Laptop GPU",
      compute_capability: capabilities.cuda.compute_capability || "8.6",
      multiprocessor_count: capabilities.cuda.multiprocessors || 16,
      total_memory_bytes: capabilities.cuda.total_vram_bytes || 4294443008,
      free_memory_bytes: 3466277684,
      max_threads_per_block: 1024,
      warp_size: 32,
    } : null,
    supported_solvers: ["LP", "MILP", "QP"],
    supported_backends: ["CPU", "GPU", "AUTO"],
    system_info: {
      solver_name: capabilities.engine,
      version: capabilities.version,
      cxx_standard: capabilities.cxx_standard,
      precision: capabilities.precision,
    }
  } : null;

  return (
    <div className="min-h-screen bg-obsidian text-chrome selection:bg-electric selection:text-white font-sans">
      
      {/* Top Fixed Premium Navbar */}
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        capabilities={capabilities}
        health={health}
        apiStatus={apiStatus}
        apiError={apiError}
        onRetryConnect={checkHealthAndCapabilities}
        reducedMotion={reducedMotion}
        setReducedMotion={setReducedMotion}
        onLaunchSolver={() => setActiveTab('workspace')}
      />

      {/* Main Content Area Based on Active Tab */}
      <main>
        {activeTab === 'overview' && (
          <LandingPage
            deviceInfo={deviceTelemetry}
            reducedMotion={reducedMotion}
            onLaunchSolver={() => setActiveTab('workspace')}
            onViewBenchmarks={() => setActiveTab('benchmarks')}
          />
        )}

        {/* Workspace: preserved across tab switches */}
        <div className={activeTab === 'workspace' ? 'pt-14' : 'hidden'}>
          <OptimizationWorkspace
            presets={presets}
            activeResult={activeResult}
            setActiveResult={setActiveResult}
            onInspectMatrix={() => setActiveTab('matrix')}
            onViewConvergence={() => setActiveTab('convergence')}
            onFormulationChange={setProblemFormulation}
          />
        </div>

        {activeTab === 'matrix' && (
          <div className="pt-14">
            <Suspense fallback={<div className="p-8 text-xs font-mono text-ash">Loading Matrix Inspector...</div>}>
              <MatrixInspector 
                activeResult={activeResult} 
                formulation={problemFormulation}
              />
            </Suspense>
          </div>
        )}

        {activeTab === 'convergence' && (
          <div className="pt-14">
            <Suspense fallback={<div className="p-8 text-xs font-mono text-ash">Loading Convergence Lab...</div>}>
              <ConvergenceLab 
                activeResult={activeResult} 
                formulation={problemFormulation}
                onLaunchSolver={() => setActiveTab('workspace')}
                reducedMotion={reducedMotion}
              />
            </Suspense>
          </div>
        )}

        {activeTab === 'benchmarks' && (
          <div className="pt-14">
            <Suspense fallback={<div className="p-8 text-xs font-mono text-ash">Loading GPU Performance Lab...</div>}>
              <GpuPerformanceLab benchmarkData={benchmarkData} />
            </Suspense>
          </div>
        )}

        {activeTab === 'xr' && (
          <div className="pt-14">
            <Suspense fallback={<div className="p-8 text-xs font-mono text-ash">Loading XR Lab...</div>}>
              <XRLab
                formulation={problemFormulation}
                activeResult={activeResult}
                reducedMotion={reducedMotion}
              />
            </Suspense>
          </div>
        )}

        {activeTab === 'spatial' && (
          <div className="pt-14">
            <Suspense fallback={<div className="p-8 text-xs font-mono text-ash">Loading Spatial Lab...</div>}>
              <SpatialLab apiStatus={apiStatus} />
            </Suspense>
          </div>
        )}
      </main>

      {/* Results and Export Modal */}
      <ResultsReportModal
        result={activeResult}
        isOpen={isReportOpen}
        onClose={() => setIsReportOpen(false)}
      />

    </div>
  );
};

export default App;
