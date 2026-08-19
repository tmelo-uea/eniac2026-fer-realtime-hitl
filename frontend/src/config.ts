const DEFAULT_BACKEND_PORT = '8000';
const DEFAULT_BACKEND_URL =
  typeof window === 'undefined'
    ? `http://localhost:${DEFAULT_BACKEND_PORT}`
    : window.location.protocol === 'https:'
      ? `${window.location.origin}/api`
      : `${window.location.protocol}//${window.location.hostname}:${DEFAULT_BACKEND_PORT}`;
const KNOWN_API_PATHS = [
  '/health',
  '/predict',
  '/config',
  '/webrtc/offer',
  '/ws/detections',
  '/model/classes',
  '/feedback',
  '/dashboard/stats',
  '/dashboard/confusion',
  '/dashboard/recent',
];

export type BackendMode = 'http' | 'webrtc' | 'manual';

function normalizeUrl(url: string): string {
  const parsed = new URL(url);
  const path = parsed.pathname.replace(/\/+$/, '');

  if (KNOWN_API_PATHS.some((knownPath) => path === knownPath || path.startsWith(`${knownPath}/`))) {
    parsed.pathname = '';
    parsed.search = '';
    parsed.hash = '';
  }

  return parsed.toString().replace(/\/+$/, '');
}

function toWebSocketUrl(url: string): string {
  const parsed = new URL(url);
  const basePath = parsed.pathname.replace(/\/+$/, '');
  parsed.protocol = parsed.protocol === 'https:' ? 'wss:' : 'ws:';
  parsed.pathname = `${basePath}/ws/detections`;
  parsed.search = '';
  parsed.hash = '';
  return parsed.toString();
}

function normalizeBackendMode(mode: string | undefined): BackendMode {
  if (mode === 'http' || mode === 'webrtc') {
    return mode;
  }
  return 'manual';
}

function isLocalNetworkHost(hostname: string): boolean {
  if (['localhost', '127.0.0.1', '0.0.0.0', '[::1]'].includes(hostname)) {
    return true;
  }

  return (
    /^10(?:\.\d{1,3}){3}$/.test(hostname) ||
    /^192\.168(?:\.\d{1,3}){2}$/.test(hostname) ||
    /^172\.(?:1[6-9]|2\d|3[0-1])(?:\.\d{1,3}){2}$/.test(hostname)
  );
}

export const API_BASE_URL = normalizeUrl(import.meta.env.VITE_API_BASE_URL || import.meta.env.VITE_BACKEND_URL || DEFAULT_BACKEND_URL);
export const BACKEND_URL = API_BASE_URL;
export const BACKEND_WS_URL = toWebSocketUrl(API_BASE_URL);
export const BACKEND_MODE = normalizeBackendMode(import.meta.env.VITE_BACKEND_MODE);
export const IS_LOCAL_API_BASE_URL = isLocalNetworkHost(new URL(API_BASE_URL).hostname);
