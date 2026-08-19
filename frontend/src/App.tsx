import { useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { WebRTCClient, WebRTCConnectionCancelledError } from './webrtc';
import { Smoother, drawBoxes } from './overlay';
import type { Detection, RawBox } from './overlay';
import FeedbackPanel from './components/FeedbackPanel';
import { fetchClasses, fetchHealth, postFeedback, predictFrame } from './api';
import type { DeviceMode } from './api';
import { API_BASE_URL, BACKEND_MODE, BACKEND_WS_URL, IS_LOCAL_API_BASE_URL } from './config';

const DEFAULT_CLASSES = ['angry', 'contempt', 'disgust', 'fear', 'happy', 'natural', 'sad', 'sleepy', 'surprised'];

type Status = 'idle' | 'camera' | 'connecting' | 'connected' | 'error';
type ConnectionMode = 'none' | 'webrtc' | 'cloud';

interface FeedbackSnapshot {
  imageDataUrl: string;
  detection: Detection;
  topBox: RawBox;
}

const smoother = new Smoother(7);
const DETECTION_HOLD_MS = 900;

function cloneDetection(det: Detection): Detection {
  return {
    ...det,
    boxes: det.boxes.map((box) => ({ ...box })),
  };
}

function captureFrameDataUrl(video: HTMLVideoElement, maxSide = 640, quality = 0.7): string | null {
  if (!video.videoWidth || !video.videoHeight) {
    return null;
  }

  const canvas = document.createElement('canvas');
  const sourceW = video.videoWidth;
  const sourceH = video.videoHeight;
  const scale = maxSide > 0 ? Math.min(1, maxSide / Math.max(sourceW, sourceH)) : 1;
  canvas.width = Math.round(sourceW * scale);
  canvas.height = Math.round(sourceH * scale);

  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return null;
  }

  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/jpeg', quality);
}

function getCameraUnavailableMessage(): string {
  const mediaDevices = Boolean(navigator.mediaDevices);
  const getUserMedia = Boolean(navigator.mediaDevices?.getUserMedia);
  const secureContext = window.isSecureContext ? 'sim' : 'nao';

  return [
    'acesso a camera indisponivel neste navegador/origem.',
    `Contexto seguro: ${secureContext}.`,
    `Protocolo: ${window.location.protocol}.`,
    `mediaDevices: ${mediaDevices ? 'sim' : 'nao'}.`,
    `getUserMedia: ${getUserMedia ? 'sim' : 'nao'}.`,
    `Navegador: ${navigator.userAgent}`,
  ].join(' ');
}

function isInteractiveTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) {
    return false;
  }

  return (
    target.isContentEditable ||
    target.tagName === 'INPUT' ||
    target.tagName === 'TEXTAREA' ||
    target.tagName === 'SELECT'
  );
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const rtcRef = useRef<WebRTCClient | null>(null);
  const animRef = useRef<number>(0);
  const cloudLoopRef = useRef<number | null>(null);
  const cloudAbortRef = useRef<AbortController | null>(null);
  const cloudRunningRef = useRef(false);
  const cloudRequestInFlightRef = useRef(false);
  const cloudIntervalMsRef = useRef(1000);
  const lastDetRef = useRef<Detection | null>(null);
  const visibleBoxesRef = useRef<RawBox[]>([]);
  const lastVisibleBoxAtRef = useRef(0);
  const streamRef = useRef<MediaStream | null>(null);
  const feedbackSnapshotRef = useRef<FeedbackSnapshot | null>(null);
  const connectingRef = useRef(false);

  const [status, setStatus] = useState<Status>('idle');
  const [connectionMode, setConnectionMode] = useState<ConnectionMode>('none');
  const [errorMsg, setErrorMsg] = useState('');

  const [inferMs, setInferMs] = useState(0);
  const [serverFps, setServerFps] = useState(0);
  const [latency, setLatency] = useState(0);
  const [device, setDevice] = useState('-');
  const [deviceMode, setDeviceMode] = useState<DeviceMode>('auto');
  const [cudaAvailable, setCudaAvailable] = useState(false);

  const [smoothing, setSmoothing] = useState(true);
  const [smoothWindow, setSmoothWindow] = useState(7);
  const [confThres, setConfThres] = useState(0.35);
  const [iouThres, setIouThres] = useState(0.45);
  const [inferFps, setInferFps] = useState(12);
  const [cloudIntervalMs, setCloudIntervalMs] = useState(1000);

  const [topBox, setTopBox] = useState<RawBox | null>(null);
  const [feedbackKey, setFeedbackKey] = useState(0);
  const [feedbackStartSignal, setFeedbackStartSignal] = useState(0);
  const [classes, setClasses] = useState<string[]>([]);
  const [feedbackSnapshot, setFeedbackSnapshot] = useState<FeedbackSnapshot | null>(null);
  const [noDetectionOpen, setNoDetectionOpen] = useState(false);
  const [noDetectionSaving, setNoDetectionSaving] = useState(false);
  const [noDetectionError, setNoDetectionError] = useState('');

  useEffect(() => {
    fetchClasses().then(setClasses);
    fetchHealth()
      .then((health) => {
        if (!health) {
          return;
        }

        setDevice(health.device ?? '-');
        setDeviceMode(health.device_mode ?? 'auto');
        setCudaAvailable(Boolean(health.cuda_available));
      })
      .catch(() => {
        // backend pode ainda nao estar pronto
      });
  }, []);

  function syncFeedbackSnapshot(snapshot: FeedbackSnapshot | null) {
    feedbackSnapshotRef.current = snapshot;
    setFeedbackSnapshot(snapshot);
  }

  function clearCanvas() {
    if (!canvasRef.current) {
      return;
    }

    const ctx = canvasRef.current.getContext('2d');
    ctx?.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
  }

  function resetFeedbackState() {
    syncFeedbackSnapshot(null);
    visibleBoxesRef.current = [];
    lastVisibleBoxAtRef.current = 0;
    setTopBox(null);
    setFeedbackKey((key) => key + 1);
  }

  function closeWS() {
    wsRef.current?.close();
    wsRef.current = null;
  }

  function stopCloud() {
    cloudRunningRef.current = false;

    if (cloudLoopRef.current !== null) {
      window.clearTimeout(cloudLoopRef.current);
      cloudLoopRef.current = null;
    }

    cloudAbortRef.current?.abort();
    cloudAbortRef.current = null;
    cloudRequestInFlightRef.current = false;
  }

  function applyDetection(det: Detection) {
    const now = Date.now() / 1000;

    lastDetRef.current = det;
    setInferMs(det.infer_ms);
    setServerFps(det.server_fps);
    setLatency(Math.round((now - det.timestamp) * 1000));
    setDevice(det.device ?? '-');

    const visibleBoxes = smoother.smooth(det.boxes ?? []);
    visibleBoxesRef.current = visibleBoxes;

    if (visibleBoxes.length > 0) {
      const best = visibleBoxes.reduce((currentBest, candidate) => (candidate.conf > currentBest.conf ? candidate : currentBest));
      lastVisibleBoxAtRef.current = Date.now();
      setTopBox({ ...best });
    } else if (Date.now() - lastVisibleBoxAtRef.current > DETECTION_HOLD_MS) {
      setTopBox(null);
    }
  }

  const drawLoop = useCallback(() => {
    const frozen = feedbackSnapshotRef.current;
    const det = frozen?.detection ?? lastDetRef.current;
    const canvas = canvasRef.current;
    const video = videoRef.current;

    if (canvas && video && det) {
      const boxes = frozen ? frozen.detection.boxes : visibleBoxesRef.current;
      drawBoxes(canvas, video, boxes, det.frame_width, det.frame_height);
    }

    animRef.current = requestAnimationFrame(drawLoop);
  }, []);

  useEffect(() => {
    animRef.current = requestAnimationFrame(drawLoop);
    return () => cancelAnimationFrame(animRef.current);
  }, [drawLoop]);

  async function startCamera() {
    try {
      setErrorMsg('');
      const video = videoRef.current;
      if (!video) {
        throw new Error('Elemento de video indisponivel');
      }

      if (!navigator.mediaDevices?.getUserMedia) {
        const details = getCameraUnavailableMessage();
        console.warn('[camera] getUserMedia indisponivel', details);
        throw new Error(details);
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
        audio: false,
      });

      video.srcObject = stream;
      streamRef.current = stream;
      await video.play().catch(() => {});
      setStatus('camera');
    } catch (e: unknown) {
      setErrorMsg(`Camera: ${(e as Error).message}`);
      setStatus('error');
    }
  }

  function disconnectAll() {
    connectingRef.current = false;
    closeWS();
    stopCloud();

    const client = rtcRef.current;
    rtcRef.current = null;
    client?.stop();

    setConnectionMode('none');
    lastDetRef.current = null;
    visibleBoxesRef.current = [];
    setErrorMsg('');
    clearCanvas();
    smoother.reset();
    resetFeedbackState();
  }

  function stopCamera() {
    disconnectAll();

    const video = videoRef.current;
    if (video?.srcObject) {
      (video.srcObject as MediaStream).getTracks().forEach((track) => track.stop());
      video.srcObject = null;
    }

    streamRef.current = null;
    setStatus('idle');
  }

  async function connectAll() {
    if ((status !== 'camera' && status !== 'error') || connectingRef.current || rtcRef.current) {
      return;
    }

    const stream = streamRef.current;
    if (!stream) {
      setErrorMsg('Conexao: Stream nao disponivel');
      setStatus('error');
      return;
    }

    connectingRef.current = true;
    setStatus('connecting');
    setErrorMsg('');

    const client = new WebRTCClient({
      onConnected: () => {
        if (rtcRef.current !== client) {
          return;
        }
        setConnectionMode('webrtc');
        setStatus('connected');
      },
      onDisconnected: () => {
        if (rtcRef.current !== client) {
          return;
        }

        closeWS();
        rtcRef.current = null;
        client.stop();
        syncFeedbackSnapshot(null);
        setConnectionMode('none');
        setStatus(streamRef.current ? 'camera' : 'idle');
      },
      onFailed: (e) => {
        if (rtcRef.current !== client) {
          return;
        }

        closeWS();
        rtcRef.current = null;
        client.stop();
        syncFeedbackSnapshot(null);
        setConnectionMode('none');
        setErrorMsg(e.message);
        setStatus('error');
      },
    });

    rtcRef.current = client;

    try {
      await client.start(stream);

      if (rtcRef.current !== client) {
        return;
      }

      openWS();
    } catch (e: unknown) {
      if (e instanceof WebRTCConnectionCancelledError) {
        if (rtcRef.current === client) {
          rtcRef.current = null;
        }
        setStatus(streamRef.current ? 'camera' : 'idle');
        return;
      }

      if (rtcRef.current === client) {
        rtcRef.current = null;
      }
      client.stop();
      closeWS();
      setConnectionMode('none');
      setErrorMsg(`Conexao: ${(e as Error).message}`);
      setStatus('error');
    } finally {
      connectingRef.current = false;
    }
  }

  function startCloud() {
    if ((status !== 'camera' && status !== 'error') || cloudRunningRef.current || connectingRef.current) {
      return;
    }

    const video = videoRef.current;
    if (!streamRef.current || !video) {
      setErrorMsg('Cloud HTTP: camera nao disponivel');
      setStatus('error');
      return;
    }

    stopCloud();
    closeWS();
    rtcRef.current?.stop();
    rtcRef.current = null;
    smoother.reset();
    setConnectionMode('cloud');
    setStatus('connected');
    setErrorMsg('');
    setServerFps(0);
    cloudRunningRef.current = true;

    const tick = async () => {
      if (!cloudRunningRef.current || !streamRef.current) {
        stopCloud();
        return;
      }

      const currentVideo = videoRef.current;
      if (currentVideo && !cloudRequestInFlightRef.current) {
        const imageDataUrl = captureFrameDataUrl(currentVideo, 640, 0.7);

        if (imageDataUrl) {
          const controller = new AbortController();
          cloudAbortRef.current = controller;
          cloudRequestInFlightRef.current = true;

          try {
            const det = await predictFrame(imageDataUrl, controller.signal);
            applyDetection(det);
          } catch (e: unknown) {
            if ((e as Error).name !== 'AbortError') {
              stopCloud();
              setConnectionMode('none');
              setErrorMsg(`Cloud HTTP: ${(e as Error).message}`);
              setStatus('error');
              return;
            }
          } finally {
            if (cloudAbortRef.current === controller) {
              cloudAbortRef.current = null;
            }
            cloudRequestInFlightRef.current = false;
          }
        }
      }

      if (cloudRunningRef.current) {
        cloudLoopRef.current = window.setTimeout(tick, cloudIntervalMsRef.current);
      }
    };

    void tick();
  }

  function openWS() {
    closeWS();

    const ws = new WebSocket(BACKEND_WS_URL);
    wsRef.current = ws;

    ws.onopen = () => console.log('WS aberto');

    ws.onmessage = (ev) => {
      try {
        const det: Detection = JSON.parse(ev.data);
        applyDetection(det);
      } catch {
        // ignora mensagens invalidas
      }
    };

    ws.onclose = () => {
      if (wsRef.current !== ws) {
        return;
      }
      wsRef.current = null;
      syncFeedbackSnapshot(null);
      setConnectionMode('none');
      setStatus((current) => (current === 'connected' ? 'camera' : current));
    };

    ws.onerror = () => {
      setErrorMsg('WebSocket desconectado.');
    };
  }

  function sendConfig(overrides?: Partial<{ conf: number; iou: number; fps: number; deviceMode: DeviceMode }>) {
    const cfg: {
      conf_thres: number;
      iou_thres: number;
      infer_fps: number;
      device_mode?: DeviceMode;
    } = {
      conf_thres: overrides?.conf ?? confThres,
      iou_thres: overrides?.iou ?? iouThres,
      infer_fps: overrides?.fps ?? inferFps,
    };

    if (overrides?.deviceMode) {
      cfg.device_mode = overrides.deviceMode;
    }

    fetch(`${API_BASE_URL}/config`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(cfg),
    })
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(await res.text());
        }
        return res.json();
      })
      .then((data) => {
        setDevice(data.device ?? '-');
        setDeviceMode(data.device_mode ?? deviceMode);
        setCudaAvailable(Boolean(data.cuda_available));
      })
      .catch(() => {
      // silencioso
      });
  }

  function updateDeviceMode(mode: DeviceMode) {
    setDeviceMode(mode);
    sendConfig({ deviceMode: mode });
  }

  function toggleSmoothing() {
    const next = !smoothing;
    setSmoothing(next);
    smoother.setEnabled(next);
  }

  function updateWindow(n: number) {
    setSmoothWindow(n);
    smoother.setWindow(n);
  }

  function startFeedbackFreeze(): boolean {
    if (feedbackSnapshotRef.current) {
      return true;
    }

    const det = lastDetRef.current;
    const video = videoRef.current;

    if (!det || !video || det.boxes.length === 0) {
      setErrorMsg('Nenhuma deteccao disponivel para congelar no momento.');
      return false;
    }

    const imageDataUrl = captureFrameDataUrl(video);
    if (!imageDataUrl) {
      setErrorMsg('Nao foi possivel capturar o quadro atual para avaliacao.');
      return false;
    }

    const best = det.boxes.reduce((currentBest, candidate) => (candidate.conf > currentBest.conf ? candidate : currentBest));
    syncFeedbackSnapshot({
      imageDataUrl,
      detection: cloneDetection(det),
      topBox: { ...best },
    });

    return true;
  }

  function cancelFeedbackFreeze() {
    syncFeedbackSnapshot(null);
  }

  function finishFeedback() {
    syncFeedbackSnapshot(null);
    setFeedbackKey((key) => key + 1);
  }

  function openNoDetectionModal() {
    setNoDetectionError('');
    setNoDetectionOpen(true);
  }

  async function saveNoDetection(clsCorrected?: string) {
    setNoDetectionSaving(true);
    setNoDetectionError('');

    try {
      await postFeedback({
        cls_predicted: null,
        confidence: null,
        label: 'no_detection',
        cls_corrected: clsCorrected,
      });
      setNoDetectionOpen(false);
    } catch (e: unknown) {
      setNoDetectionError((e as Error).message);
    } finally {
      setNoDetectionSaving(false);
    }
  }

  const badgeColor: Record<Status, string> = {
    idle: 'bg-zinc-600',
    camera: 'bg-yellow-500',
    connecting: 'bg-blue-500 animate-pulse',
    connected: 'bg-green-500',
    error: 'bg-red-500',
  };

  const badgeLabel: Record<Status, string> = {
    idle: 'Inativo',
    camera: 'Camera ativa',
    connecting: 'Conectando...',
    connected: 'Conectado',
    error: 'Erro',
  };

  const panelBox = feedbackSnapshot?.topBox ?? topBox;
  const modelClasses = classes.length > 0 ? classes : DEFAULT_CLASSES;
  const showWebRTCButton = BACKEND_MODE === 'webrtc' || (BACKEND_MODE === 'manual' && IS_LOCAL_API_BASE_URL);
  const showCloudButton = BACKEND_MODE === 'http' || (BACKEND_MODE === 'manual' && !IS_LOCAL_API_BASE_URL);
  const currentBadgeLabel =
    status === 'connected' && connectionMode === 'cloud'
      ? 'Cloud HTTP'
      : status === 'connected' && connectionMode === 'webrtc'
        ? 'WebRTC local'
        : badgeLabel[status];

  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent) {
      if (event.repeat || isInteractiveTarget(event.target) || (event.code !== 'Space' && event.key !== ' ')) {
        return;
      }

      if (status !== 'connected' || !panelBox || noDetectionOpen) {
        return;
      }

      event.preventDefault();
      setFeedbackStartSignal((signal) => signal + 1);
    }

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [noDetectionOpen, panelBox, status]);

  return (
    <div className='min-h-screen bg-zinc-900 text-zinc-100 flex flex-col gap-4 p-4'>
      <header className='flex items-center justify-between'>
        <h1 className='text-xl font-bold tracking-wide'>Reconhecimento de Expressoes Faciais</h1>
        <div className='flex items-center gap-3'>
          <Link
            to='/dashboard'
            className='text-xs px-3 py-1.5 rounded-lg bg-zinc-700 hover:bg-zinc-600 transition-colors font-semibold'>
            Dashboard
          </Link>
          <span className={`px-3 py-1 rounded-full text-xs font-semibold ${badgeColor[status]}`}>{currentBadgeLabel}</span>
        </div>
      </header>

      {errorMsg && <div className='bg-red-900/60 border border-red-600 rounded p-2 text-sm text-red-200'>{errorMsg}</div>}

      <div className='flex flex-col items-stretch gap-4 lg:flex-row lg:items-start'>
        <div className='relative w-full aspect-video bg-black rounded-xl overflow-hidden min-h-64 lg:min-h-0 lg:flex-1'>
          <video ref={videoRef} className='w-full h-full object-contain' style={{ transform: 'scaleX(-1)' }} muted playsInline />

          {feedbackSnapshot && (
            <>
              <img
                src={feedbackSnapshot.imageDataUrl}
                alt='Quadro congelado para feedback'
                className='absolute inset-0 w-full h-full object-contain'
                style={{ transform: 'scaleX(-1)' }}
              />
              <div className='absolute left-3 top-3 px-3 py-1 rounded-full bg-black/75 text-[11px] font-semibold tracking-wide text-amber-300'>
                Quadro congelado para feedback
              </div>
            </>
          )}

          <canvas ref={canvasRef} className='absolute inset-0 w-full h-full pointer-events-none' />

          {status === 'idle' && (
            <div className='absolute inset-0 flex items-center justify-center text-zinc-500 text-sm'>Camera desligada</div>
          )}
        </div>

        <aside className='w-full lg:w-72 flex flex-col gap-3'>
          <div className='flex gap-2'>
            {status === 'idle' ? (
              <Btn onClick={startCamera} color='green'>
                Iniciar camera
              </Btn>
            ) : (
              <Btn onClick={stopCamera} color='red'>
                Parar camera
              </Btn>
            )}
          </div>

          <div className='flex gap-2'>
            {(status === 'camera' || status === 'error') && showWebRTCButton && (
              <Btn onClick={connectAll} color='blue'>
                Conectar WebRTC local
              </Btn>
            )}
            {(status === 'camera' || status === 'error') && showCloudButton && (
              <Btn onClick={startCloud} color='purple'>
                Conectar Cloud HTTP
              </Btn>
            )}
            {(status === 'connecting' || status === 'connected') && (
              <Btn
                onClick={() => {
                  disconnectAll();
                  setStatus(streamRef.current ? 'camera' : 'idle');
                }}
                color='zinc'>
                Desconectar
              </Btn>
            )}
          </div>

          {status === 'connected' && (
            <Section title='Registro manual'>
              <Btn onClick={openNoDetectionModal} color='purple'>
                Não detectou
              </Btn>
            </Section>
          )}

          {status === 'connected' && (
            <FeedbackPanel
              key={feedbackKey}
              clsPredicted={panelBox?.cls_name}
              confidence={panelBox?.conf}
              classes={modelClasses}
              disabled={!panelBox}
              frozen={Boolean(feedbackSnapshot)}
              startSignal={feedbackStartSignal}
              onStartSignalConsumed={() => setFeedbackStartSignal(0)}
              capture={
                feedbackSnapshot
                  ? {
                      imageDataUrl: feedbackSnapshot.imageDataUrl,
                      frameWidth: feedbackSnapshot.detection.frame_width,
                      frameHeight: feedbackSnapshot.detection.frame_height,
                      box: {
                        x1: feedbackSnapshot.topBox.x1,
                        y1: feedbackSnapshot.topBox.y1,
                        x2: feedbackSnapshot.topBox.x2,
                        y2: feedbackSnapshot.topBox.y2,
                        track_id: feedbackSnapshot.topBox.track_id,
                      },
                    }
                  : undefined
              }
              onStart={startFeedbackFreeze}
              onCancel={cancelFeedbackFreeze}
              onDone={finishFeedback}
            />
          )}

          <Section title='Metricas'>
            <Metric label='Device' value={device.toUpperCase()} />
            <Metric label='Modo device' value={deviceMode.toUpperCase()} />
            <Metric label='Inferencia' value={`${inferMs} ms`} />
            <Metric label='FPS servidor' value={`${serverFps.toFixed(1)}`} />
            <Metric label='Latencia est.' value={`${latency} ms`} />
          </Section>

          <Section title='Suavizacao'>
            <label className='flex items-center gap-2 text-sm cursor-pointer'>
              <input type='checkbox' checked={smoothing} onChange={toggleSmoothing} className='accent-green-500' />
              Suavizacao ativa
            </label>
            <SliderRow label='Janela (N)' min={1} max={20} step={1} value={smoothWindow} onChange={(v) => updateWindow(v)} />
          </Section>

          <Section title='Parametros'>
            <DeviceModeControl value={deviceMode} cudaAvailable={cudaAvailable} onChange={updateDeviceMode} />
            <SliderRow
              label={`Conf >= ${confThres.toFixed(2)}`}
              min={0.05}
              max={0.99}
              step={0.01}
              value={confThres}
              onChange={(v) => {
                setConfThres(v);
                sendConfig({ conf: v });
              }}
            />
            <SliderRow
              label={`IoU <= ${iouThres.toFixed(2)}`}
              min={0.1}
              max={0.95}
              step={0.01}
              value={iouThres}
              onChange={(v) => {
                setIouThres(v);
                sendConfig({ iou: v });
              }}
            />
            <SliderRow
              label={`Infer FPS = ${inferFps}`}
              min={1}
              max={30}
              step={1}
              value={inferFps}
              onChange={(v) => {
                setInferFps(v);
                sendConfig({ fps: v });
              }}
            />
            <SliderRow
              label={`Intervalo cloud = ${cloudIntervalMs} ms`}
              min={500}
              max={2000}
              step={100}
              value={cloudIntervalMs}
              onChange={(v) => {
                setCloudIntervalMs(v);
                cloudIntervalMsRef.current = v;
              }}
            />
          </Section>

        </aside>
      </div>

      {noDetectionOpen && (
        <NoDetectionModal
          classes={modelClasses}
          saving={noDetectionSaving}
          error={noDetectionError}
          onCancel={() => {
            if (!noDetectionSaving) {
              setNoDetectionOpen(false);
            }
          }}
          onSelect={(clsCorrected) => saveNoDetection(clsCorrected)}
        />
      )}
    </div>
  );
}

function NoDetectionModal({
  classes,
  saving,
  error,
  onCancel,
  onSelect,
}: {
  classes: string[];
  saving: boolean;
  error: string;
  onCancel: () => void;
  onSelect: (clsCorrected?: string) => void;
}) {
  return (
    <div className='fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4'>
      <div className='w-full max-w-md rounded-lg border border-zinc-700 bg-zinc-900 p-4 shadow-2xl'>
        <div className='flex items-start justify-between gap-3'>
          <div>
            <p className='text-xs font-semibold uppercase tracking-wider text-zinc-400'>Sem detecção</p>
            <h2 className='mt-1 text-lg font-bold text-zinc-100'>Qual expressão você estava tentando realizar?</h2>
          </div>
          <button
            type='button'
            onClick={onCancel}
            disabled={saving}
            className='rounded px-2 py-1 text-sm text-zinc-400 transition-colors hover:bg-zinc-800 hover:text-zinc-100 disabled:cursor-not-allowed disabled:opacity-60'>
            fechar
          </button>
        </div>

        {error && <p className='mt-3 rounded border border-red-700 bg-red-950/70 p-2 text-sm text-red-200'>{error}</p>}

        <div className='mt-4 grid grid-cols-2 gap-2 sm:grid-cols-3'>
          {classes.map((className) => (
            <button
              key={className}
              type='button'
              onClick={() => onSelect(className)}
              disabled={saving}
              className='rounded-lg bg-zinc-800 px-3 py-2 text-sm font-semibold text-zinc-100 transition-colors hover:bg-violet-700 disabled:cursor-not-allowed disabled:opacity-60'>
              {className}
            </button>
          ))}
          <button
            type='button'
            onClick={() => onSelect()}
            disabled={saving}
            className='rounded-lg bg-zinc-700 px-3 py-2 text-sm font-semibold text-zinc-100 transition-colors hover:bg-zinc-600 disabled:cursor-not-allowed disabled:opacity-60 sm:col-span-3'>
            Outra / Não sei
          </button>
        </div>

        {saving && <p className='mt-3 text-sm text-zinc-400'>Salvando registro...</p>}
      </div>
    </div>
  );
}

function Btn({
  onClick,
  color,
  children,
}: {
  onClick: () => void;
  color: 'green' | 'red' | 'blue' | 'zinc' | 'purple';
  children: React.ReactNode;
}) {
  const cls: Record<string, string> = {
    green: 'bg-green-600 hover:bg-green-500',
    red: 'bg-red-600 hover:bg-red-500',
    blue: 'bg-blue-600 hover:bg-blue-500',
    zinc: 'bg-zinc-600 hover:bg-zinc-500',
    purple: 'bg-violet-700 hover:bg-violet-600',
  };

  return (
    <button onClick={onClick} className={`flex-1 px-3 py-2 rounded-lg text-sm font-semibold transition-colors ${cls[color]}`}>
      {children}
    </button>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className='bg-zinc-800 rounded-xl p-3 flex flex-col gap-2'>
      <p className='text-xs text-zinc-400 font-semibold uppercase tracking-wider'>{title}</p>
      {children}
    </div>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className='flex justify-between text-sm'>
      <span className='text-zinc-400'>{label}</span>
      <span className='font-mono font-semibold'>{value}</span>
    </div>
  );
}

function DeviceModeControl({
  value,
  cudaAvailable,
  onChange,
}: {
  value: DeviceMode;
  cudaAvailable: boolean;
  onChange: (value: DeviceMode) => void;
}) {
  const options: Array<{ label: string; value: DeviceMode; disabled?: boolean }> = [
    { label: 'Auto', value: 'auto' },
    { label: 'GPU', value: 'cuda', disabled: !cudaAvailable },
    { label: 'CPU', value: 'cpu' },
  ];

  return (
    <div className='flex flex-col gap-1'>
      <span className='text-xs text-zinc-400'>Dispositivo de inferencia</span>
      <div className='grid grid-cols-3 gap-1 rounded-lg bg-zinc-900/70 p-1'>
        {options.map((option) => (
          <button
            key={option.value}
            type='button'
            disabled={option.disabled}
            onClick={() => onChange(option.value)}
            className={`rounded-md px-2 py-1.5 text-xs font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
              value === option.value ? 'bg-blue-600 text-white' : 'bg-transparent text-zinc-300 hover:bg-zinc-700'
            }`}>
            {option.label}
          </button>
        ))}
      </div>
      {!cudaAvailable && <span className='text-[11px] text-zinc-500'>GPU indisponivel neste backend.</span>}
    </div>
  );
}

function SliderRow({
  label,
  min,
  max,
  step,
  value,
  onChange,
}: {
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (v: number) => void;
}) {
  return (
    <div className='flex flex-col gap-1'>
      <span className='text-xs text-zinc-400'>{label}</span>
      <input
        type='range'
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className='accent-blue-500 w-full'
      />
    </div>
  );
}
