/**
 * webrtc.ts - helper para criar a RTCPeerConnection e realizar
 * a sinalizacao (offer/answer) com o backend FastAPI.
 */

import { API_BASE_URL } from './config';

export interface WebRTCHandlers {
  onConnected?: () => void;
  onDisconnected?: () => void;
  onFailed?: (err: Error) => void;
}

export class WebRTCConnectionCancelledError extends Error {
  constructor() {
    super('WebRTC connection cancelled');
    this.name = 'WebRTCConnectionCancelledError';
  }
}

export class WebRTCClient {
  private pc: RTCPeerConnection | null = null;
  private stream: MediaStream | null = null;
  private handlers: WebRTCHandlers;

  constructor(handlers: WebRTCHandlers = {}) {
    this.handlers = handlers;
  }

  private ensureActive(pc: RTCPeerConnection): RTCPeerConnection {
    if (this.pc !== pc) {
      throw new WebRTCConnectionCancelledError();
    }
    return pc;
  }

  /** Usa a stream existente e inicia a sinalizacao WebRTC com o backend. */
  async start(existingStream: MediaStream): Promise<void> {
    this.stream = existingStream;

    const pc = new RTCPeerConnection({
      iceServers: [{ urls: 'stun:stun.l.google.com:19302' }],
    });
    this.pc = pc;

    for (const track of this.stream.getVideoTracks()) {
      pc.addTrack(track, this.stream);
    }

    pc.onconnectionstatechange = () => {
      if (this.pc !== pc) {
        return;
      }

      const state = pc.connectionState;
      if (state === 'connected') this.handlers.onConnected?.();
      if (state === 'disconnected' || state === 'closed') this.handlers.onDisconnected?.();
      if (state === 'failed') this.handlers.onFailed?.(new Error('RTCPeerConnection failed'));
    };

    const offer = await pc.createOffer({
      offerToReceiveAudio: false,
      offerToReceiveVideo: false,
    });
    this.ensureActive(pc);

    await pc.setLocalDescription(offer);
    this.ensureActive(pc);

    await waitForIce(pc);
    this.ensureActive(pc);

    const localDescription = pc.localDescription;
    if (!localDescription) {
      throw new Error('Nao foi possivel gerar a oferta WebRTC.');
    }

    const resp = await fetch(`${API_BASE_URL}/webrtc/offer`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sdp: localDescription.sdp,
        type: localDescription.type,
      }),
    });
    this.ensureActive(pc);

    if (!resp.ok) {
      throw new Error(`Offer rejeitada: ${resp.status}`);
    }

    const answer = (await resp.json()) as { sdp: string; type: RTCSdpType };
    this.ensureActive(pc);

    await pc.setRemoteDescription(new RTCSessionDescription(answer));
    this.ensureActive(pc);
  }

  /** Fecha apenas a conexao WebRTC; a stream continua sendo gerenciada pelo App. */
  stop() {
    const pc = this.pc;
    this.pc = null;
    pc?.close();
    this.stream = null;
  }

  get connected(): boolean {
    return this.pc?.connectionState === 'connected';
  }
}

/** Espera o ICE gathering completar ou timeout de 2 s. */
function waitForIce(pc: RTCPeerConnection): Promise<void> {
  return new Promise((resolve) => {
    if (pc.iceGatheringState === 'complete') {
      resolve();
      return;
    }

    const timeout = setTimeout(resolve, 2000);
    pc.onicegatheringstatechange = () => {
      if (pc.iceGatheringState === 'complete') {
        clearTimeout(timeout);
        resolve();
      }
    };
  });
}
