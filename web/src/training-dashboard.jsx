import {memo, useEffect, useRef} from 'react';
import {Card} from '@astryxdesign/core/Card';
import {Heading} from '@astryxdesign/core/Heading';
import {VStack} from '@astryxdesign/core/Stack';
import {Table} from '@astryxdesign/core/Table';
import {Text} from '@astryxdesign/core/Text';
import {useTheme} from '@astryxdesign/core/theme';
import {CategoryScale, Chart, Legend, LinearScale, LineController, LineElement, PointElement, Tooltip} from 'chart.js';

Chart.register(CategoryScale, Legend, LinearScale, LineController, LineElement, PointElement, Tooltip);

const AP = [['map50_95', 'mAP50–95'], ['ap50', 'AP50'], ['ap75', 'AP75']];
const OPERATING = [['precision50', 'Precision'], ['recall50', 'Recall']];
const LOSSES = [
  ['objectness', 'Objectness'], ['detector_box', 'Detector box'], ['refiner_box', 'Refiner box'],
  ['detector_pose', 'Detector pose'], ['heatmap', 'Landmark heatmap'], ['visibility', 'Visibility'],
];
const COLORS = ['blue', 'orange', 'purple', 'green', 'red', 'teal'];
const percent = value => `${(value * 100).toFixed(1)}%`;
const fixed = (value, format) => value == null ? '—' : format(value);

function scoreKeys(scores) {
  return scores?.confidence_threshold == null ? AP : [...AP, ...OPERATING];
}

export function MetricValues({scores, match}) {
  return <VStack gap={2}>
    <dl className="metrics">
      {scoreKeys(scores).map(([key, label]) => <section key={key}>
        <dt>{label}</dt><dd>{scores?.[key] == null ? '—' : percent(scores[key])}</dd>
      </section>)}
    </dl>
    {scores?.confidence_threshold != null && <Text as="p" color="secondary">
      Precision and recall at confidence ≥ {scores.confidence_threshold} and {match} ≥ 0.50
    </Text>}
  </VStack>;
}

function Timeline({title, epochs, series, isScore = false}) {
  const canvas = useRef(null);
  const {tokens} = useTheme();
  useEffect(() => {
    const muted = tokens['--color-text-secondary'];
    const grid = tokens['--color-border'];
    const chart = new Chart(canvas.current, {
      type: 'line',
      data: {labels: epochs, datasets: series.map(({label, values}, index) => {
        const color = tokens[`--color-data-categorical-${COLORS[index]}`];
        return {label, data: values, borderColor: color, backgroundColor: color,
          borderWidth: 2, pointRadius: 3, spanGaps: false};
      })},
      options: {
        responsive: true, maintainAspectRatio: false, animation: false, color: muted,
        interaction: {mode: 'index', intersect: false},
        scales: {
          x: {title: {display: true, text: 'Epoch', color: muted}, ticks: {color: muted, maxTicksLimit: 12},
            border: {display: false}, grid: {display: false}},
          y: {min: 0, max: isScore ? 1 : undefined, border: {display: false}, grid: {color: grid},
            title: {display: !isScore, text: 'Mean loss', color: muted},
            ticks: {color: muted, maxTicksLimit: 6, callback: isScore ? value => `${Math.round(value * 100)}%` : undefined}},
        },
        plugins: {
          legend: {position: 'bottom', labels: {color: muted, usePointStyle: true}},
          tooltip: {callbacks: {label: item => `${item.dataset.label}: ${isScore ? percent(item.parsed.y) : item.formattedValue}`}},
        },
      },
    });
    return () => chart.destroy();
  }, [epochs, isScore, series, tokens]);
  return <figure className="epoch-plot"><canvas ref={canvas} role="img" aria-label={title} /></figure>;
}

function chartSeries(rows, keys, read) {
  return keys.map(([key, label]) => ({label, values: rows.map(row => read(row)?.[key] ?? null)}))
    .filter(item => item.values.some(Number.isFinite));
}

function ValidationChart({title, match, rows, epochs, kind}) {
  const current = rows.at(-1).validation?.[kind];
  const series = chartSeries(rows, scoreKeys(current), row => row.validation?.[kind]);
  return <Card padding={4}><VStack gap={3}>
    <Heading level={3}>{title}</Heading>
    <MetricValues scores={current} match={match} />
    {series.length > 0 && <Timeline title={title + ' by epoch'} epochs={epochs} series={series} isScore />}
  </VStack></Card>;
}

export const EpochDashboard = memo(function EpochDashboard({rows, title}) {
  if (!rows.length) return null;
  const latest = rows.at(-1).epoch;
  const epochs = rows.map(row => row.epoch);
  // Use the same rule and first-epoch tie break as checkpoint selection.
  const best = rows.reduce((current, row) => {
    const values = [row.validation?.bbox?.map50_95, row.validation?.pose?.map50_95].filter(Number.isFinite);
    if (!values.length) return current;
    const score = values.reduce((total, value) => total + value, 0) / values.length;
    return !current || score > current.score ? {epoch: row.epoch, score} : current;
  }, null);
  const losses = chartSeries(rows, LOSSES, row => row.loss);
  return <VStack gap={4}>
    <header className="page-header">
      <VStack gap={1}>
        <Heading level={2}>{title}</Heading>
        <Text as="p" color="secondary">Latest completed epoch {latest}</Text>
      </VStack>
      {best && <Text as="p">Best checkpoint · Epoch {best.epoch} · {percent(best.score)} mean mAP50–95</Text>}
    </header>
    <section className="panes">
      <ValidationChart title="Box validation" match="IoU" kind="bbox" rows={rows} epochs={epochs} />
      <ValidationChart title="Pose validation" match="OKS" kind="pose" rows={rows} epochs={epochs} />
    </section>
    {losses.length > 0 && <Card padding={4}><VStack gap={3}>
      <Heading level={3}>Training losses</Heading>
      <Timeline title="Training losses by epoch" epochs={epochs} series={losses} />
    </VStack></Card>}
  </VStack>;
});

const count = row => `${row.matched.toLocaleString()} / ${row.labeled.toLocaleString()}`;
const pixel = value => value.toFixed(1);
const KEYPOINT_COLUMNS = [
  {key: 'name', header: 'Landmark'},
  {key: 'matched', header: 'Matched / labeled', align: 'end', renderCell: count},
  {key: 'mean_error_px', header: 'Mean error (px)', align: 'end', renderCell: row => fixed(row.mean_error_px, pixel)},
  {key: 'median_error_px', header: 'Median error (px)', align: 'end', renderCell: row => fixed(row.median_error_px, pixel)},
  {key: 'pck05', header: 'Within 5%', align: 'end', renderCell: row => fixed(row.pck05, percent)},
];

export function ValidationErrors({report}) {
  const {boxes, keypoints} = report;
  const boxStats = [
    ['Matched / labeled', count(boxes)],
    ['Mean box IoU', fixed(boxes.mean_iou, percent)],
    ['Mean center error (px)', fixed(boxes.mean_center_error_px, pixel)],
    ['Mean edge error (px)', fixed(boxes.mean_edge_error_px, pixel)],
  ];
  const ordered = [...keypoints].sort((a, b) => (b.mean_error_px ?? -1) - (a.mean_error_px ?? -1));
  return <Card padding={4}><VStack gap={3}>
    <Heading level={2}>Validation localization errors</Heading>
    <Text as="p" color="secondary">Epoch {report.epoch} · {report.images.toLocaleString()} validation frames</Text>
    <dl className="metrics">
      {boxStats.map(([label, value]) => <section key={label}><dt>{label}</dt><dd>{value}</dd></section>)}
    </dl>
    <Heading level={3}>Landmark errors</Heading>
    <section className="table-scroll" aria-label="Per-landmark validation errors" tabIndex={0}>
      <Table data={ordered} columns={KEYPOINT_COLUMNS} idKey="name" density="compact" />
    </section>
    <Text as="p" color="secondary">
      Pixel errors use one-to-one box matches at confidence ≥ {report.confidence_threshold} and IoU ≥ {report.iou_threshold.toFixed(2)}.
      Within 5% counts matched landmarks within 5% of the labeled box diagonal.
    </Text>
  </VStack></Card>;
}
