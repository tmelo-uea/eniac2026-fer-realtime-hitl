import type { CSSProperties } from 'react';
import type { ConfusionResponse } from '../../api';

interface Props {
  data: ConfusionResponse;
  allClasses?: string[];
}

export default function ConfusionHeatmap({ data, allClasses = [] }: Props) {
  const classes = allClasses.length > 0 ? allClasses : data.classes;

  if (classes.length === 0) {
    return (
      <p className='text-zinc-500 text-sm text-center py-8'>
        Sem classes disponíveis para montar a matriz de confusão.
      </p>
    );
  }

  const lookup: Record<string, Record<string, number>> = {};
  for (const cell of data.matrix) {
    if (!lookup[cell.predicted]) lookup[cell.predicted] = {};
    lookup[cell.predicted][cell.corrected] = cell.count;
  }

  const max = Math.max(...data.matrix.map((cell) => cell.count), 1);

  return (
    <div className='flex flex-col gap-3'>
      <div className='rounded-lg border border-zinc-700/70 bg-zinc-900/40 p-3'>
        <div className='flex min-w-0 gap-3'>
          <div className='hidden w-8 shrink-0 items-center justify-center sm:flex'>
            <span className='-rotate-90 whitespace-nowrap text-xs font-medium uppercase tracking-wider text-zinc-400'>
              Classe prevista pelo modelo
            </span>
          </div>

          <div className='min-w-0 flex-1 overflow-x-auto'>
            <table className='min-w-max border-separate border-spacing-1 text-xs'>
              <thead>
                <tr>
                  <th className='sticky left-0 z-10 min-w-28 bg-zinc-900 p-2' />
                  <th
                    colSpan={classes.length}
                    className='pb-3 text-center text-xs font-medium uppercase tracking-wider text-zinc-400'>
                    Classe corrigida pelo usuário
                  </th>
                </tr>
                <tr>
                  <th className='sticky left-0 z-10 min-w-28 bg-zinc-900 p-2 text-left font-medium text-zinc-400'>
                    Prevista
                  </th>
                  {classes.map((className) => (
                    <th
                      key={className}
                      title={className}
                      className='max-w-28 truncate p-2 text-center font-medium text-zinc-300'>
                      {className}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {classes.map((predicted) => (
                  <tr key={predicted}>
                    <th
                      title={predicted}
                      className='sticky left-0 z-10 max-w-32 truncate bg-zinc-900 p-2 text-left font-medium text-zinc-300'>
                      {predicted}
                    </th>
                    {classes.map((corrected) => {
                      const count = lookup[predicted]?.[corrected] ?? 0;
                      const isDiagonal = predicted === corrected;

                      return (
                        <td
                          key={corrected}
                          className='h-9 min-w-12 rounded-md border px-2 text-center font-mono text-sm font-semibold'
                          style={cellStyle(count, max, isDiagonal)}
                          title={`${predicted} -> ${corrected}: ${count}`}>
                          {count}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <p className='mt-3 text-xs text-zinc-500 sm:hidden'>
          Linhas: classe prevista pelo modelo. Colunas: classe corrigida pelo usuário.
        </p>
      </div>

      <div className='flex flex-wrap gap-3 text-xs text-zinc-400'>
        <span className='inline-flex items-center gap-2'>
          <span className='h-3 w-3 rounded-sm border border-green-500/60 bg-green-500/30' />
          Diagonal principal: acertos confirmados pelo usuário
        </span>
        <span className='inline-flex items-center gap-2'>
          <span className='h-3 w-3 rounded-sm border border-red-500/60 bg-red-500/30' />
          Fora da diagonal: confusões do modelo
        </span>
      </div>
    </div>
  );
}

function cellStyle(count: number, max: number, isDiagonal: boolean): CSSProperties {
  if (count === 0) {
    return {
      backgroundColor: isDiagonal ? 'rgba(20, 83, 45, 0.16)' : '#27272a',
      borderColor: isDiagonal ? 'rgba(34, 197, 94, 0.25)' : '#3f3f46',
      color: '#71717a',
    };
  }

  const intensity = Math.max(0.25, count / max);
  const baseColor = isDiagonal ? '34, 197, 94' : '239, 68, 68';

  return {
    backgroundColor: `rgba(${baseColor}, ${0.2 + intensity * 0.55})`,
    borderColor: `rgba(${baseColor}, ${0.45 + intensity * 0.35})`,
    color: '#f8fafc',
  };
}
