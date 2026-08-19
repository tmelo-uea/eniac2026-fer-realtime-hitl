import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from 'recharts';
import type { TooltipContentProps } from 'recharts';
import type { DashboardStats } from '../../api';

interface Props {
  stats: DashboardStats;
}

interface FeedbackDatum {
  key: 'correct' | 'wrong' | 'unsure' | 'no_detection';
  name: string;
  value: number;
  pct: number;
  color: string;
}

export default function FeedbackPie({ stats }: Props) {
  const feedbackRows: FeedbackDatum[] = [
    { key: 'correct', name: 'Predições corretas', value: stats.correct, pct: stats.correct_pct, color: '#22c55e' },
    { key: 'wrong', name: 'Predições incorretas', value: stats.wrong, pct: stats.wrong_pct, color: '#ef4444' },
    { key: 'unsure', name: 'Feedback indefinido', value: stats.unsure, pct: stats.unsure_pct, color: '#f59e0b' },
    { key: 'no_detection', name: 'Sem detecção', value: stats.no_detection, pct: stats.no_detection_pct, color: '#8b5cf6' },
  ];
  const data = feedbackRows.filter((d) => d.value > 0);

  if (data.length === 0) {
    return <p className='text-zinc-500 text-sm text-center py-8'>Sem feedbacks avaliados para distribuir.</p>;
  }

  return (
    <div className='grid grid-cols-1 gap-4 lg:grid-cols-[minmax(220px,1fr)_minmax(16rem,18rem)] lg:items-center'>
      <div className='min-w-0'>
        <ResponsiveContainer width='100%' height={220}>
          <PieChart>
            <Pie
              data={data}
              cx='50%'
              cy='50%'
              innerRadius={58}
              outerRadius={86}
              paddingAngle={data.length > 1 ? 3 : 0}
              dataKey='value'
              stroke='#18181b'
              strokeWidth={2}
              isAnimationActive={false}>
              {data.map((entry) => (
                <Cell key={entry.key} fill={entry.color} />
              ))}
            </Pie>
            <Tooltip content={<FeedbackTooltip />} />
          </PieChart>
        </ResponsiveContainer>
      </div>

      <div className='grid grid-cols-1 gap-2'>
        {data.map((item) => (
          <div key={item.key} className='flex items-center justify-between gap-3 rounded-lg bg-zinc-900/60 px-3 py-2'>
            <div className='flex min-w-0 items-center gap-2'>
              <span className='h-2.5 w-2.5 rounded-full shrink-0' style={{ backgroundColor: item.color }} />
              <span className='text-sm leading-snug text-zinc-200'>{item.name}</span>
            </div>
            <div className='text-right'>
              <p className='font-mono text-sm font-semibold text-zinc-100'>{item.pct}%</p>
              <p className='text-[11px] text-zinc-500'>{item.value} registros</p>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function FeedbackTooltip({ active, payload }: Partial<TooltipContentProps<number, string>>) {
  if (!active || !payload?.length) return null;

  const datum = payload[0].payload as FeedbackDatum | undefined;
  if (!datum) return null;

  return (
    <div className='rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-sm shadow-xl'>
      <p className='font-semibold text-zinc-100'>{datum.name}</p>
      <p className='mt-1 text-zinc-300'>
        {datum.value} feedbacks avaliados ({datum.pct}%)
      </p>
    </div>
  );
}
