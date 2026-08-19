import { Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import type { TooltipContentProps } from 'recharts';
import type { DashboardStats } from '../../api';

interface Props {
  stats: DashboardStats;
}

interface ErrorDatum {
  cls: string;
  errors: number;
}

export default function ErrorByClass({ stats }: Props) {
  const data: ErrorDatum[] = [...stats.errors_by_class]
    .filter((item) => item.errors > 0)
    .sort((a, b) => b.errors - a.errors);

  if (data.length === 0) {
    return (
      <div className='flex min-h-56 items-center justify-center rounded-lg border border-green-800/50 bg-green-950/20 px-4 text-center'>
        <p className='text-sm text-green-200'>Nenhum erro registrado para os filtros selecionados.</p>
      </div>
    );
  }

  const max = Math.max(...data.map((d) => d.errors));
  const height = Math.max(220, data.length * 42);

  return (
    <div className='flex flex-col gap-3'>
      <p className='text-sm text-zinc-400'>Somente classes previstas que receberam feedback incorreto são exibidas.</p>
      <div style={{ height }}>
        <ResponsiveContainer width='100%' height='100%'>
          <BarChart data={data} layout='vertical' margin={{ left: 8, right: 44, top: 4, bottom: 4 }}>
            <CartesianGrid strokeDasharray='3 3' stroke='#3f3f46' horizontal={false} />
            <XAxis
              type='number'
              allowDecimals={false}
              tick={{ fill: '#a1a1aa', fontSize: 11 }}
              axisLine={{ stroke: '#52525b' }}
              tickLine={{ stroke: '#52525b' }}
            />
            <YAxis
              type='category'
              dataKey='cls'
              width={104}
              tick={{ fill: '#d4d4d8', fontSize: 11 }}
              tickFormatter={shortenLabel}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip content={<ErrorTooltip />} cursor={{ fill: '#27272a', opacity: 0.45 }} />
            <Bar dataKey='errors' name='Erros' radius={[0, 4, 4, 0]} barSize={22} isAnimationActive={false}>
              {data.map((entry) => (
                <Cell key={entry.cls} fill={barColor(entry.errors, max)} />
              ))}
              <LabelList dataKey='errors' position='right' fill='#e4e4e7' fontSize={12} fontFamily='monospace' />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

function shortenLabel(label: string) {
  return label.length > 14 ? `${label.slice(0, 13)}...` : label;
}

function barColor(value: number, max: number) {
  const intensity = max > 0 ? value / max : 0;
  const r = Math.round(244 * intensity + 113 * (1 - intensity));
  const g = Math.round(63 * intensity + 63 * (1 - intensity));
  const b = Math.round(94 * intensity + 75 * (1 - intensity));
  return `rgb(${r},${g},${b})`;
}

function ErrorTooltip({ active, payload }: Partial<TooltipContentProps<number, string>>) {
  if (!active || !payload?.length) return null;

  const datum = payload[0].payload as ErrorDatum | undefined;
  if (!datum) return null;

  return (
    <div className='rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm shadow-xl'>
      <p className='font-semibold text-zinc-100'>Classe prevista: {datum.cls}</p>
      <p className='mt-1 text-zinc-300'>{datum.errors} feedbacks incorretos</p>
    </div>
  );
}
