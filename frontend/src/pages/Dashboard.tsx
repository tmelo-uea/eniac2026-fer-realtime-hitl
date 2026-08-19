import type { ReactNode } from 'react';
import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { fetchClasses, fetchConfusion, fetchRecentFeedback, fetchStats } from '../api';
import type { ConfusionResponse, DashboardFilters, DashboardStats, RecentFeedback } from '../api';
import ConfusionHeatmap from '../components/charts/ConfusionHeatmap';
import ErrorByClass from '../components/charts/ErrorByClass';
import FeedbackPie from '../components/charts/FeedbackPie';

type StatColor = 'blue' | 'green' | 'red' | 'yellow' | 'purple';

export default function Dashboard() {
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [confusion, setConfusion] = useState<ConfusionResponse | null>(null);
  const [recent, setRecent] = useState<RecentFeedback[]>([]);
  const [classes, setClasses] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const [filters, setFilters] = useState<DashboardFilters>({
    date_from: '',
    date_to: '',
    cls: '',
    scenario: '',
  });

  async function load(f: DashboardFilters) {
    setLoading(true);
    setError('');
    try {
      const [s, c, r] = await Promise.all([fetchStats(f), fetchConfusion(f), fetchRecentFeedback(f, 20)]);
      setStats(s);
      setConfusion(c);
      setRecent(r.items);
    } catch (e: unknown) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load(filters);
    fetchClasses().then(setClasses);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function applyFilters() {
    load(filters);
  }

  function resetFilters() {
    const f: DashboardFilters = { date_from: '', date_to: '', cls: '', scenario: '' };
    setFilters(f);
    load(f);
  }

  function exportRecentCsv() {
    const header = ['timestamp', 'predicted_class', 'confidence', 'feedback', 'corrected_class'];
    const rows = recent.map((item) => [
      formatTimestamp(item.timestamp),
      item.predicted_class ?? '',
      item.confidence === null ? '' : item.confidence.toFixed(4),
      item.feedback,
      item.corrected_class ?? '',
    ]);
    const csv = [header, ...rows].map((row) => row.map(escapeCsvCell).join(';')).join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'feedback_expressoes_faciais.csv';
    link.click();
    URL.revokeObjectURL(url);
  }

  const scenarios = stats?.scenarios ?? [];
  const hasData = Boolean(stats && stats.total > 0);

  return (
    <div className='min-h-screen bg-zinc-900 text-zinc-100 flex flex-col gap-6 p-4 md:p-6'>
      <header className='flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between'>
        <div>
          <h1 className='text-xl font-bold tracking-wide'>Dashboard de feedback</h1>
          <p className='mt-1 text-sm text-zinc-400'>
            Consolidação dos feedbacks coletados no reconhecimento de expressões faciais em tempo real.
          </p>
        </div>

        <div className='flex flex-wrap gap-2'>
          <Link
            to='/'
            className='px-3 py-1.5 rounded-lg text-sm bg-zinc-700 hover:bg-zinc-600 transition-colors font-semibold'>
            Voltar para câmera
          </Link>
          <button
            onClick={() => load(filters)}
            className='px-3 py-1.5 rounded-lg text-sm bg-blue-700 hover:bg-blue-600 transition-colors font-semibold'>
            Atualizar
          </button>
          <button
            onClick={exportRecentCsv}
            disabled={recent.length === 0}
            className='px-3 py-1.5 rounded-lg text-sm bg-violet-700 hover:bg-violet-600 transition-colors font-semibold disabled:cursor-not-allowed disabled:bg-zinc-700 disabled:text-zinc-500'>
            Exportar CSV
          </button>
        </div>
      </header>

      <section className='rounded-lg border border-zinc-700/70 bg-zinc-800 p-4'>
        <div className='grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-[repeat(4,minmax(0,1fr))_auto] lg:items-end'>
          <FilterField
            label='Data inicial'
            type='date'
            value={filters.date_from ?? ''}
            onChange={(v) => setFilters((f) => ({ ...f, date_from: v }))}
          />
          <FilterField
            label='Data final'
            type='date'
            value={filters.date_to ?? ''}
            onChange={(v) => setFilters((f) => ({ ...f, date_to: v }))}
          />

          <div className='flex flex-col gap-1'>
            <label className='text-xs text-zinc-400'>Classe prevista</label>
            <select
              value={filters.cls ?? ''}
              onChange={(e) => setFilters((f) => ({ ...f, cls: e.target.value }))}
              className='w-full bg-zinc-700 border border-zinc-600 rounded-lg px-2 py-1.5 text-sm text-zinc-100 focus:outline-none focus:border-blue-500'>
              <option value=''>Todas</option>
              {classes.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>

          <div className='flex flex-col gap-1'>
            <label className='text-xs text-zinc-400'>Cenário</label>
            <select
              value={filters.scenario ?? ''}
              onChange={(e) => setFilters((f) => ({ ...f, scenario: e.target.value }))}
              className='w-full bg-zinc-700 border border-zinc-600 rounded-lg px-2 py-1.5 text-sm text-zinc-100 focus:outline-none focus:border-blue-500'>
              <option value=''>Todos</option>
              {scenarios.map((s) => (
                <option key={s} value={s}>
                  {s || '(sem cenário)'}
                </option>
              ))}
            </select>
          </div>

          <div className='flex gap-2 sm:col-span-2 lg:col-span-1'>
            <button
              onClick={applyFilters}
              className='flex-1 px-3 py-1.5 rounded-lg text-sm bg-blue-700 hover:bg-blue-600 transition-colors font-semibold lg:flex-none'>
              Filtrar
            </button>
            <button
              onClick={resetFilters}
              className='flex-1 px-3 py-1.5 rounded-lg text-sm bg-zinc-600 hover:bg-zinc-500 transition-colors lg:flex-none'>
              Limpar
            </button>
          </div>
        </div>
      </section>

      {error && (
        <div className='bg-red-950/70 border border-red-700 rounded-lg p-3 text-sm text-red-200'>
          Erro ao carregar dados: {error}
        </div>
      )}

      {loading && <div className='text-center text-zinc-400 text-sm animate-pulse py-4'>Carregando...</div>}

      {stats && !loading && stats.total === 0 && <EmptyDashboardState />}

      {stats && hasData && !loading && (
        <>
          <div className='grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-5'>
            <StatCard
              label='Predições avaliadas'
              value={stats.total}
              percent='100%'
              subtitle='Total de amostras com feedback do usuário.'
              color='blue'
            />
            <StatCard
              label='Predições corretas'
              value={stats.correct}
              percent={formatPct(stats.correct_pct)}
              subtitle='Casos em que o usuário confirmou a predição.'
              color='green'
            />
            <StatCard
              label='Predições incorretas'
              value={stats.wrong}
              percent={formatPct(stats.wrong_pct)}
              subtitle='Casos em que o usuário corrigiu a classe prevista.'
              color='red'
            />
            <StatCard
              label='Feedback indefinido'
              value={stats.unsure}
              percent={formatPct(stats.unsure_pct)}
              subtitle='Casos marcados como não sei pelo usuário.'
              color='yellow'
            />
            <StatCard
              label='Sem detecção'
              value={stats.no_detection}
              percent={formatPct(stats.no_detection_pct)}
              subtitle='Tentativas em que o modelo não retornou uma detecção útil.'
              color='purple'
            />
          </div>

          <AnalyticalSummary stats={stats} />

          <div className='grid grid-cols-1 gap-4 lg:grid-cols-2'>
            <ChartCard
              title='Distribuição de feedback'
              subtitle='Proporção entre predições confirmadas, corrigidas e indefinidas.'>
              <FeedbackPie stats={stats} />
            </ChartCard>
            <ChartCard
              title='Erros por classe prevista'
              subtitle='Classes previstas com maior quantidade de feedback incorreto.'>
              <ErrorByClass stats={stats} />
            </ChartCard>
            <ChartCard
              title='Sem detecção por classe esperada'
              subtitle='Expressões informadas pelo usuário quando o modelo não detectou uma classe útil.'>
              <NoDetectionByClass stats={stats} />
            </ChartCard>
          </div>

          {confusion && (
            <ChartCard
              title='Matriz de confusão baseada no feedback do usuário'
              subtitle='Comparação entre a classe prevista pelo modelo e a classe corrigida pelo usuário.'>
              <ConfusionHeatmap data={confusion} allClasses={classes} />
            </ChartCard>
          )}

          <ChartCard title='Registros recentes' subtitle='Últimos 20 feedbacks coletados nos filtros atuais.'>
            <RecentFeedbackTable items={recent} />
          </ChartCard>
        </>
      )}
    </div>
  );
}

function AnalyticalSummary({ stats }: { stats: DashboardStats }) {
  const mostErroredClass = [...stats.errors_by_class]
    .filter((item) => item.errors > 0)
    .sort((a, b) => b.errors - a.errors)[0];
  const mostMissedClass = [...stats.no_detection_by_class]
    .filter((item) => item.count > 0)
    .sort((a, b) => b.count - a.count)[0];
  const smallSample = stats.total < 30;

  return (
    <section className='rounded-lg border border-zinc-700/70 bg-zinc-800 p-4'>
      <p className='text-xs text-zinc-400 font-semibold uppercase tracking-wider'>Resumo analítico</p>
      <p className='mt-3 text-sm leading-6 text-zinc-300'>
        Foram avaliadas <strong className='text-zinc-100'>{stats.total}</strong> predições. A taxa de acerto atual é de{' '}
        <strong className='text-green-300'>{formatPct(stats.correct_pct)}</strong>, enquanto a taxa de erro é de{' '}
        <strong className='text-red-300'>{formatPct(stats.wrong_pct)}</strong>.
        {mostErroredClass ? (
          <>
            {' '}
            A classe prevista com maior número de erros é{' '}
            <strong className='text-zinc-100'>{mostErroredClass.cls}</strong>, com{' '}
            <strong className='text-zinc-100'>{mostErroredClass.errors}</strong> ocorrências.
          </>
        ) : (
          <> Nenhuma classe possui erro registrado nos filtros atuais.</>
        )}
        {smallSample && (
          <>
            {' '}
            A quantidade de amostras ainda é reduzida, portanto os percentuais devem ser interpretados apenas como
            indicativos iniciais.
          </>
        )}
        {stats.no_detection > 0 && (
          <>
            {' '}
            Também há <strong className='text-violet-300'>{stats.no_detection}</strong> caso(s) sem detecção
            registrado(s)
            {mostMissedClass ? (
              <>
                , principalmente para <strong className='text-zinc-100'>{mostMissedClass.cls}</strong>.
              </>
            ) : (
              <>.</>
            )}
          </>
        )}
      </p>
    </section>
  );
}

function NoDetectionByClass({ stats }: { stats: DashboardStats }) {
  const data = [...stats.no_detection_by_class].filter((item) => item.count > 0).sort((a, b) => b.count - a.count);

  if (data.length === 0) {
    return (
      <div className='flex min-h-56 items-center justify-center rounded-lg border border-zinc-700/70 bg-zinc-900/40 px-4 text-center'>
        <p className='text-sm text-zinc-400'>Nenhum caso sem detecção registrado para os filtros selecionados.</p>
      </div>
    );
  }

  const max = Math.max(...data.map((item) => item.count), 1);

  return (
    <div className='flex flex-col gap-2'>
      {data.map((item) => (
        <div key={item.cls} className='rounded-lg bg-zinc-900/60 p-3'>
          <div className='flex items-center justify-between gap-3'>
            <span className='text-sm font-semibold text-zinc-100'>{item.cls}</span>
            <span className='font-mono text-sm text-violet-200'>{item.count}</span>
          </div>
          <div className='mt-2 h-2 overflow-hidden rounded-full bg-zinc-800'>
            <div className='h-full rounded-full bg-violet-500' style={{ width: `${(item.count / max) * 100}%` }} />
          </div>
        </div>
      ))}
    </div>
  );
}

function RecentFeedbackTable({ items }: { items: RecentFeedback[] }) {
  if (items.length === 0) {
    return <p className='py-8 text-center text-sm text-zinc-500'>Nenhum registro recente para os filtros atuais.</p>;
  }

  return (
    <div className='overflow-x-auto'>
      <table className='min-w-full border-separate border-spacing-y-2 text-sm'>
        <thead>
          <tr className='text-left text-xs uppercase tracking-wider text-zinc-500'>
            <th className='px-3 py-1 font-semibold'>Data/hora</th>
            <th className='px-3 py-1 font-semibold'>Classe prevista</th>
            <th className='px-3 py-1 font-semibold'>Confiança</th>
            <th className='px-3 py-1 font-semibold'>Feedback</th>
            <th className='px-3 py-1 font-semibold'>Classe corrigida/esperada</th>
          </tr>
        </thead>
        <tbody>
          {items.map((item, index) => (
            <tr key={`${item.timestamp}-${item.feedback}-${index}`} className='bg-zinc-900/60'>
              <td className='rounded-l-lg px-3 py-2 text-zinc-300'>{formatTimestamp(item.timestamp)}</td>
              <td className='px-3 py-2 font-mono text-zinc-200'>{item.predicted_class ?? '-'}</td>
              <td className='px-3 py-2 font-mono text-zinc-300'>
                {item.confidence === null ? '-' : `${(item.confidence * 100).toFixed(1)}%`}
              </td>
              <td className='px-3 py-2'>
                <span className={`rounded-full px-2 py-1 text-xs font-semibold ${feedbackBadgeClass(item.feedback)}`}>
                  {feedbackLabel(item.feedback)}
                </span>
              </td>
              <td className='rounded-r-lg px-3 py-2 font-mono text-zinc-200'>{item.corrected_class ?? '-'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function EmptyDashboardState() {
  return (
    <div className='rounded-lg border border-dashed border-zinc-700 bg-zinc-800/60 px-4 py-12 text-center'>
      <p className='text-lg font-semibold text-zinc-200'>Nenhum feedback encontrado para os filtros atuais.</p>
      <p className='mx-auto mt-2 max-w-xl text-sm text-zinc-400'>
        Para visualizar métricas, gráficos e matriz de confusão, colete feedbacks na tela da câmera avaliando as
        predições como corretas, incorretas ou indefinidas.
      </p>
      <Link
        to='/'
        className='mt-5 inline-flex rounded-lg bg-blue-700 px-4 py-2 text-sm font-semibold text-zinc-100 transition-colors hover:bg-blue-600'>
        Ir para câmera
      </Link>
    </div>
  );
}

function StatCard({
  label,
  value,
  percent,
  subtitle,
  color,
}: {
  label: string;
  value: string | number;
  percent: string;
  subtitle: string;
  color: StatColor;
}) {
  const theme: Record<StatColor, { border: string; text: string; bg: string }> = {
    blue: { border: 'border-blue-500', text: 'text-blue-300', bg: 'bg-blue-500/10' },
    green: { border: 'border-green-500', text: 'text-green-300', bg: 'bg-green-500/10' },
    red: { border: 'border-red-500', text: 'text-red-300', bg: 'bg-red-500/10' },
    yellow: { border: 'border-yellow-500', text: 'text-yellow-300', bg: 'bg-yellow-500/10' },
    purple: { border: 'border-violet-500', text: 'text-violet-300', bg: 'bg-violet-500/10' },
  };

  return (
    <div className={`rounded-lg border border-zinc-700 bg-zinc-800 p-4 border-l-4 ${theme[color].border}`}>
      <div className='flex items-start justify-between gap-3'>
        <div className='min-w-0'>
          <p className='text-xs text-zinc-400 uppercase tracking-wider'>{label}</p>
          <p className='mt-2 font-mono text-3xl font-bold text-zinc-50'>{value}</p>
        </div>
        <span className={`shrink-0 rounded-full px-2 py-1 text-xs font-semibold ${theme[color].bg} ${theme[color].text}`}>
          {percent}
        </span>
      </div>
      <p className='mt-3 text-xs leading-5 text-zinc-500'>{subtitle}</p>
    </div>
  );
}

function ChartCard({ title, subtitle, children }: { title: string; subtitle?: string; children: ReactNode }) {
  return (
    <section className='rounded-lg border border-zinc-700/70 bg-zinc-800 p-4 flex min-w-0 flex-col gap-3'>
      <div>
        <p className='text-xs text-zinc-400 font-semibold uppercase tracking-wider'>{title}</p>
        {subtitle && <p className='mt-1 text-sm text-zinc-500'>{subtitle}</p>}
      </div>
      {children}
    </section>
  );
}

function FilterField({
  label,
  type,
  value,
  onChange,
}: {
  label: string;
  type: string;
  value: string;
  onChange: (v: string) => void;
}) {
  return (
    <div className='flex flex-col gap-1'>
      <label className='text-xs text-zinc-400'>{label}</label>
      <input
        type={type}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className='w-full bg-zinc-700 border border-zinc-600 rounded-lg px-2 py-1.5 text-sm text-zinc-100 focus:outline-none focus:border-blue-500'
      />
    </div>
  );
}

function formatPct(value: number) {
  return `${value.toLocaleString('pt-BR', { maximumFractionDigits: 1 })}%`;
}

function formatTimestamp(timestamp: number) {
  return new Date(timestamp * 1000).toLocaleString('pt-BR', {
    dateStyle: 'short',
    timeStyle: 'short',
  });
}

function feedbackLabel(feedback: RecentFeedback['feedback']) {
  const labels: Record<RecentFeedback['feedback'], string> = {
    correct: 'Correto',
    wrong: 'Errado',
    unsure: 'Não sei',
    no_detection: 'Sem detecção',
  };
  return labels[feedback];
}

function feedbackBadgeClass(feedback: RecentFeedback['feedback']) {
  const classes: Record<RecentFeedback['feedback'], string> = {
    correct: 'bg-green-500/10 text-green-300',
    wrong: 'bg-red-500/10 text-red-300',
    unsure: 'bg-yellow-500/10 text-yellow-300',
    no_detection: 'bg-violet-500/10 text-violet-300',
  };
  return classes[feedback];
}

function escapeCsvCell(value: string) {
  const escaped = value.replace(/"/g, '""');
  return /[;"\n\r]/.test(escaped) ? `"${escaped}"` : escaped;
}
