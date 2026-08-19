/**
 * overlay.ts – desenho do canvas e smoothing de detecções.
 *
 * Smoothing:
 *  - Com track_id: suavização por rosto (moving-average de boxes + moda de label).
 *  - Sem track_id: majority vote global das últimas N detecções.
 */

// ─────────────────────────── tipos ───────────────────────────────────────────
export interface RawBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  cls_id: number;
  cls_name: string;
  conf: number;
  track_id?: number;
}

export interface Detection {
  timestamp: number;
  frame_width: number;
  frame_height: number;
  infer_ms: number;
  server_fps: number;
  device: string;
  device_mode?: string;
  boxes: RawBox[];
}

// ─────────────────────────── smoothing ───────────────────────────────────────
type BoxArr = [number, number, number, number]; // x1,y1,x2,y2

interface TrackState {
  boxes: BoxArr[];
  labels: string[];
  confs: number[];
}

export class Smoother {
  private windowSize: number;
  private enabled: boolean;
  private perTrack = new Map<number, TrackState>();
  private globalLabels: string[] = [];
  private globalBoxes: BoxArr[] = [];

  constructor(windowSize = 7) {
    this.windowSize = windowSize;
    this.enabled = true;
  }

  setEnabled(v: boolean) {
    this.enabled = v;
  }
  setWindow(n: number) {
    this.windowSize = n;
    this.perTrack.clear();
  }

  /**
   * Recebe as boxes brutas e retorna as boxes suavizadas.
   */
  smooth(boxes: RawBox[]): RawBox[] {
    if (!this.enabled) return boxes;

    if (boxes.length === 0 && this.perTrack.size > 0) {
      return this._smoothPerTrack([]);
    }

    const hasTrack = boxes.some((b) => b.track_id !== undefined);

    if (hasTrack) {
      return this._smoothPerTrack(boxes);
    } else {
      return this._smoothGlobal(boxes);
    }
  }

  private _smoothPerTrack(boxes: RawBox[]): RawBox[] {
    const seen = new Set<number>();

    for (const b of boxes) {
      const id = b.track_id!;
      seen.add(id);
      let st = this.perTrack.get(id);
      if (!st) {
        st = { boxes: [], labels: [], confs: [] };
        this.perTrack.set(id, st);
      }

      st.boxes.push([b.x1, b.y1, b.x2, b.y2]);
      st.labels.push(b.cls_name);
      st.confs.push(b.conf);

      if (st.boxes.length > this.windowSize) {
        st.boxes.shift();
        st.labels.shift();
        st.confs.shift();
      }
    }

    // Remove tracks ausentes há muitos frames
    for (const id of this.perTrack.keys()) {
      if (!seen.has(id)) {
        const st = this.perTrack.get(id)!;
        st.boxes.shift();
        st.labels.shift();
        st.confs.shift();
        if (st.boxes.length === 0) this.perTrack.delete(id);
      }
    }

    const out: RawBox[] = [];
    for (const [id, st] of this.perTrack) {
      if (st.boxes.length === 0) continue;
      const avgBox = avgBoxes(st.boxes);
      const label = majorityVote(st.labels);
      const conf = st.confs.reduce((a, b) => a + b, 0) / st.confs.length;
      out.push({
        x1: avgBox[0],
        y1: avgBox[1],
        x2: avgBox[2],
        y2: avgBox[3],
        cls_id: 0,
        cls_name: label,
        conf,
        track_id: id,
      });
    }
    return out;
  }

  private _smoothGlobal(boxes: RawBox[]): RawBox[] {
    // Armazena snapshot das boxes mais recentes e do label dominante
    if (boxes.length > 0) {
      this.globalLabels.push(...boxes.map((b) => b.cls_name));
      this.globalBoxes.push(...boxes.map((b) => [b.x1, b.y1, b.x2, b.y2] as BoxArr));

      while (this.globalLabels.length > this.windowSize * 5) this.globalLabels.shift();
      while (this.globalBoxes.length > this.windowSize * 5) this.globalBoxes.shift();
    }

    // Retorna as boxes do frame atual, mas o label é corrigido pelo majority vote
    const domLabel = this.globalLabels.length > 0 ? majorityVote(this.globalLabels) : '';
    return boxes.map((b) => ({ ...b, cls_name: domLabel || b.cls_name }));
  }

  reset() {
    this.perTrack.clear();
    this.globalLabels = [];
    this.globalBoxes = [];
  }
}

// ─────────────────────────── canvas ──────────────────────────────────────────

const CLASS_COLORS: Record<string, string> = {};
const PALETTE = ['#ef4444', '#f97316', '#eab308', '#22c55e', '#06b6d4', '#6366f1', '#a855f7', '#ec4899', '#14b8a6', '#84cc16'];
function colorFor(cls: string): string {
  if (!CLASS_COLORS[cls]) {
    const idx = Object.keys(CLASS_COLORS).length % PALETTE.length;
    CLASS_COLORS[cls] = PALETTE[idx];
  }
  return CLASS_COLORS[cls];
}

/**
 * Desenha bounding boxes no canvas alinhado ao elemento video.
 * As coordenadas chegam no espaço do frame enviado ao backend (frame_width x frame_height).
 * Precisamos mapear para o tamanho atual do elemento video na tela (object-fit: contain).
 */
export function drawBoxes(canvas: HTMLCanvasElement, videoEl: HTMLVideoElement, boxes: RawBox[], frameW: number, frameH: number) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  // Sincroniza tamanho do canvas com o elemento video
  const dispW = videoEl.clientWidth;
  const dispH = videoEl.clientHeight;
  if (canvas.width !== dispW || canvas.height !== dispH) {
    canvas.width = dispW;
    canvas.height = dispH;
  }

  ctx.clearRect(0, 0, dispW, dispH);
  if (boxes.length === 0) return;

  // O video usa object-fit: contain, entao pode haver barras pretas no canvas.
  const { scaleX, scaleY, offX, offY } = computeVideoScale(dispW, dispH, frameW, frameH);

  // Espelha o canvas para coincidir com o vídeo invertido (scaleX(-1))
  ctx.save();
  ctx.translate(dispW, 0);
  ctx.scale(-1, 1);

  for (const box of boxes) {
    const x1 = box.x1 * scaleX + offX;
    const y1 = box.y1 * scaleY + offY;
    const x2 = box.x2 * scaleX + offX;
    const y2 = box.y2 * scaleY + offY;
    const w = x2 - x1;
    const h = y2 - y1;

    const color = colorFor(box.cls_name);
    const conf = (box.conf * 100).toFixed(0);
    const label = box.track_id !== undefined ? `#${box.track_id} ${box.cls_name} ${conf}%` : `${box.cls_name} ${conf}%`;

    // Caixa
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.strokeRect(x1, y1, w, h);

    // Fundo do label
    ctx.font = 'bold 13px monospace';
    const tw = ctx.measureText(label).width;
    ctx.fillStyle = color;
    ctx.fillRect(x1 - 1, y1 - 20, tw + 8, 20);

    // Texto (des-espelha só para o texto ficar legível)
    ctx.save();
    ctx.translate(x1 + 3 + tw / 2, y1 - 5);
    ctx.scale(-1, 1);
    ctx.fillStyle = '#fff';
    ctx.fillText(label, -tw / 2, 0);
    ctx.restore();
  }

  ctx.restore();
}

// ─────────────────────────── utils ───────────────────────────────────────────

function computeVideoScale(dispW: number, dispH: number, srcW: number, srcH: number) {
  // object-fit: contain
  const scale = Math.min(dispW / srcW, dispH / srcH);
  const scaledW = srcW * scale;
  const scaledH = srcH * scale;
  const offX = (dispW - scaledW) / 2;
  const offY = (dispH - scaledH) / 2;
  return { scaleX: scale, scaleY: scale, offX, offY };
}

function avgBoxes(boxes: BoxArr[]): BoxArr {
  const n = boxes.length;
  const s = boxes.reduce((acc, b) => [acc[0] + b[0], acc[1] + b[1], acc[2] + b[2], acc[3] + b[3]], [0, 0, 0, 0]);
  return [s[0] / n, s[1] / n, s[2] / n, s[3] / n];
}

function majorityVote(arr: string[]): string {
  const count: Record<string, number> = {};
  for (const v of arr) count[v] = (count[v] ?? 0) + 1;
  return Object.entries(count).sort((a, b) => b[1] - a[1])[0]?.[0] ?? '';
}
