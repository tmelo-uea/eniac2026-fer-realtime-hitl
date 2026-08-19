// ─── cliente HTTP para o backend ────────────────────────────────────────
import { API_BASE_URL } from './config';
import type { Detection } from './overlay';

export type DeviceMode = 'auto' | 'cuda' | 'cpu';

export interface HealthResponse {
  status: string;
  device: string;
  device_mode: DeviceMode;
  cuda_available: boolean;
  model: string;
}

export interface FeedbackBoxPayload {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  track_id?: number;
}

export interface FeedbackPayload {
  cls_predicted: string | null;
  confidence: number | null;
  label: 'correct' | 'wrong' | 'unsure' | 'no_detection';
  cls_corrected?: string;
  scenario?: string;
  frame_image_base64?: string;
  frame_mime_type?: string;
  frame_width?: number;
  frame_height?: number;
  box?: FeedbackBoxPayload;
}

export async function predictFrame(imageBase64: string, signal?: AbortSignal): Promise<Detection> {
  const res = await fetch(`${API_BASE_URL}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_base64: imageBase64 }),
    signal,
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function postFeedback(fb: FeedbackPayload) {
  const res = await fetch(`${API_BASE_URL}/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(fb),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export interface DashboardStats {
  total: number;
  correct: number;
  wrong: number;
  unsure: number;
  no_detection: number;
  correct_pct: number;
  wrong_pct: number;
  unsure_pct: number;
  no_detection_pct: number;
  errors_by_class: { cls: string; errors: number }[];
  no_detection_by_class: { cls: string; count: number }[];
  scenarios: string[];
}

export interface ConfusionResponse {
  matrix: { predicted: string; corrected: string; count: number }[];
  classes: string[];
}

export interface DashboardFilters {
  date_from?: string;
  date_to?: string;
  cls?: string;
  scenario?: string;
}

export interface RecentFeedback {
  timestamp: number;
  predicted_class: string | null;
  confidence: number | null;
  feedback: 'correct' | 'wrong' | 'unsure' | 'no_detection';
  corrected_class: string | null;
}

export interface RecentFeedbackResponse {
  items: RecentFeedback[];
}

function toQS(filters: DashboardFilters) {
  const p = new URLSearchParams();
  if (filters.date_from) p.set('date_from', filters.date_from);
  if (filters.date_to) p.set('date_to', filters.date_to);
  if (filters.cls) p.set('cls', filters.cls);
  if (filters.scenario) p.set('scenario', filters.scenario);
  const s = p.toString();
  return s ? `?${s}` : '';
}

export async function fetchStats(filters: DashboardFilters = {}): Promise<DashboardStats> {
  const res = await fetch(`${API_BASE_URL}/dashboard/stats${toQS(filters)}`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function fetchConfusion(filters: DashboardFilters = {}): Promise<ConfusionResponse> {
  const res = await fetch(`${API_BASE_URL}/dashboard/confusion${toQS(filters)}`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function fetchRecentFeedback(filters: DashboardFilters = {}, limit = 20): Promise<RecentFeedbackResponse> {
  const p = new URLSearchParams(toQS(filters).replace(/^\?/, ''));
  p.set('limit', String(limit));
  const qs = p.toString();
  const res = await fetch(`${API_BASE_URL}/dashboard/recent${qs ? `?${qs}` : ''}`);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function fetchClasses(): Promise<string[]> {
  const res = await fetch(`${API_BASE_URL}/model/classes`);
  if (!res.ok) return [];
  const data = await res.json();
  return data.classes as string[];
}

export async function fetchHealth(): Promise<HealthResponse | null> {
  const res = await fetch(`${API_BASE_URL}/health`);
  if (!res.ok) return null;
  return res.json();
}
