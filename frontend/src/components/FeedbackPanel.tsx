import { useCallback, useEffect, useRef, useState } from 'react';
import { postFeedback } from '../api';
import type { FeedbackBoxPayload } from '../api';

interface Props {
  clsPredicted?: string;
  confidence?: number;
  scenario?: string;
  onDone?: () => void;
  onStart?: () => boolean;
  onCancel?: () => void;
  startSignal?: number;
  onStartSignalConsumed?: () => void;
  classes: string[];
  frozen?: boolean;
  capture?: {
    imageDataUrl: string;
    frameWidth: number;
    frameHeight: number;
    box: FeedbackBoxPayload;
  };
  disabled?: boolean;
}

type Step = 'idle' | 'asking' | 'pick-class' | 'done' | 'saving';

export default function FeedbackPanel({
  clsPredicted,
  confidence,
  scenario = '',
  onDone,
  onStart,
  onCancel,
  startSignal = 0,
  onStartSignalConsumed,
  classes,
  frozen = false,
  capture,
  disabled = false,
}: Props) {
  const [step, setStep] = useState<Step>('idle');
  const [error, setError] = useState('');
  const lastStartSignalRef = useRef(0);
  const canEvaluate = !disabled && Boolean(clsPredicted) && confidence !== undefined;

  const startEvaluation = useCallback(() => {
    if (!canEvaluate) {
      return;
    }

    if (onStart?.() === false) {
      return;
    }

    setStep('asking');
  }, [canEvaluate, onStart]);

  useEffect(() => {
    if (startSignal <= 0 || startSignal === lastStartSignalRef.current) {
      return;
    }

    lastStartSignalRef.current = startSignal;
    onStartSignalConsumed?.();

    if (step === 'idle') {
      startEvaluation();
    }
  }, [onStartSignalConsumed, startEvaluation, startSignal, step]);

  async function send(label: 'correct' | 'wrong' | 'unsure', cls_corrected?: string) {
    if (!clsPredicted || confidence === undefined) {
      return;
    }

    setStep('saving');
    setError('');

    try {
      const snapshotPayload =
        label === 'wrong' && capture
          ? {
              frame_image_base64: parseBase64(capture.imageDataUrl),
              frame_mime_type: parseMimeType(capture.imageDataUrl),
              frame_width: capture.frameWidth,
              frame_height: capture.frameHeight,
              box: capture.box,
            }
          : {};

      await postFeedback({
        cls_predicted: clsPredicted,
        confidence,
        label,
        cls_corrected,
        scenario,
        ...snapshotPayload,
      });

      setStep('done');
      window.setTimeout(() => onDone?.(), 700);
    } catch (e: unknown) {
      setError((e as Error).message);
      setStep('asking');
    }
  }

  if (step === 'done') {
    return <div className='bg-zinc-800 rounded-xl p-3 text-center text-sm text-green-400 font-semibold'>Feedback salvo!</div>;
  }

  if (step === 'idle') {
    return (
      <div className='bg-zinc-800 rounded-xl p-3 flex flex-col gap-2'>
        <p className='text-xs text-zinc-400 font-semibold uppercase tracking-wider'>Feedback</p>
        {canEvaluate ? (
          <p className='text-sm'>
            Deteccao: <span className='font-bold text-blue-400'>{clsPredicted}</span>
            <span className='text-zinc-500 ml-1'>({((confidence ?? 0) * 100).toFixed(0)}%)</span>
          </p>
        ) : (
          <p className='text-sm text-zinc-400'>Nenhuma deteccao ativa.</p>
        )}
        <button
          onClick={startEvaluation}
          disabled={!canEvaluate}
          className='text-xs px-3 py-1.5 rounded-lg bg-zinc-700 hover:bg-zinc-600 transition-colors disabled:cursor-not-allowed disabled:opacity-45 disabled:hover:bg-zinc-700'>
          Avaliar esta deteccao
        </button>
      </div>
    );
  }

  if (step === 'asking') {
    return (
      <div className='bg-zinc-800 rounded-xl p-3 flex flex-col gap-2'>
        <p className='text-xs text-zinc-400 font-semibold uppercase tracking-wider'>Feedback</p>
        <p className='text-sm'>
          O modelo acertou? (<span className='text-blue-400 font-bold'>{clsPredicted}</span>)
        </p>
        {frozen && <p className='text-[11px] text-amber-300'>Imagem congelada ate voce concluir ou cancelar.</p>}
        {error && <p className='text-xs text-red-400'>{error}</p>}
        <div className='flex gap-2'>
          <FbBtn color='green' onClick={() => send('correct')}>
            Correto
          </FbBtn>
          <FbBtn color='red' onClick={() => setStep('pick-class')}>
            Errado
          </FbBtn>
          <FbBtn color='zinc' onClick={() => send('unsure')}>
            Nao sei
          </FbBtn>
        </div>
        <button
          onClick={() => {
            setStep('idle');
            setError('');
            onCancel?.();
          }}
          className='text-xs text-zinc-500 hover:text-zinc-300 self-end'>
          cancelar
        </button>
      </div>
    );
  }

  if (step === 'pick-class') {
    return (
      <div className='bg-zinc-800 rounded-xl p-3 flex flex-col gap-2'>
        <p className='text-xs text-zinc-400 font-semibold uppercase tracking-wider'>Qual era a classe correta?</p>
        <div className='flex flex-wrap gap-1'>
          {classes
            .filter((c) => c !== clsPredicted)
            .map((c) => (
              <button
                key={c}
                onClick={() => send('wrong', c)}
                className='text-xs px-2 py-1 rounded bg-zinc-700 hover:bg-blue-700 transition-colors'>
                {c}
              </button>
            ))}
          <button
            onClick={() => send('wrong')}
            className='text-xs px-2 py-1 rounded bg-zinc-600 hover:bg-zinc-500 transition-colors'>
            Outra / Nao sei
          </button>
        </div>
        <button onClick={() => setStep('asking')} className='text-xs text-zinc-500 hover:text-zinc-300 self-end'>
          voltar
        </button>
      </div>
    );
  }

  return <div className='bg-zinc-800 rounded-xl p-3 text-center text-sm text-zinc-400 animate-pulse'>Salvando...</div>;
}

function parseBase64(dataUrl: string): string {
  const [, base64 = ''] = dataUrl.split(',', 2);
  return base64;
}

function parseMimeType(dataUrl: string): string {
  const [header = ''] = dataUrl.split(',', 1);
  const match = header.match(/^data:(.+);base64$/);
  return match?.[1] ?? 'image/jpeg';
}

function FbBtn({ color, onClick, children }: { color: string; onClick: () => void; children: React.ReactNode }) {
  const cls: Record<string, string> = {
    green: 'bg-green-700 hover:bg-green-600',
    red: 'bg-red-700 hover:bg-red-600',
    zinc: 'bg-zinc-600 hover:bg-zinc-500',
  };

  return (
    <button
      onClick={onClick}
      className={`flex-1 text-xs px-2 py-1.5 rounded-lg transition-colors font-semibold ${cls[color] ?? cls.zinc}`}>
      {children}
    </button>
  );
}
