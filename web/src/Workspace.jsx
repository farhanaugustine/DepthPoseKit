// Adapted from the Astryx shell-side-nav template.
// Copyright (c) Meta Platforms, Inc. and affiliates.

import {useEffect, useState} from 'react';
import {AppShell} from '@astryxdesign/core/AppShell';
import {Badge} from '@astryxdesign/core/Badge';
import {Button} from '@astryxdesign/core/Button';
import {Card} from '@astryxdesign/core/Card';
import {Collapsible} from '@astryxdesign/core/Collapsible';
import {Heading} from '@astryxdesign/core/Heading';
import {Icon} from '@astryxdesign/core/Icon';
import {Layout, LayoutContent} from '@astryxdesign/core/Layout';
import {NavIcon} from '@astryxdesign/core/NavIcon';
import {ProgressBar} from '@astryxdesign/core/ProgressBar';
import {SideNav, SideNavHeading, SideNavItem, SideNavSection} from '@astryxdesign/core/SideNav';
import {VStack} from '@astryxdesign/core/Stack';
import {Switch} from '@astryxdesign/core/Switch';
import {Text} from '@astryxdesign/core/Text';
import {TextArea} from '@astryxdesign/core/TextArea';
import {TextInput} from '@astryxdesign/core/TextInput';
import {ChartBarIcon, CpuChipIcon, FilmIcon, FolderOpenIcon, PhotoIcon, RectangleStackIcon, ViewfinderCircleIcon,
  WrenchScrewdriverIcon} from '@heroicons/react/24/outline';
import {Annotator} from './annotator';
import {PreviewPlayer} from './preview-player';
import {EpochDashboard, MetricValues, ValidationErrors} from './training-dashboard';

const PAGES = [
  ['project', 'Project', FolderOpenIcon, 'Define the animals, landmarks, and skeleton for your recordings.'],
  ['inference', 'Inference', CpuChipIcon, 'Run the model on one video or a folder of videos.'],
  ['preview', 'Preview', FilmIcon, 'Play a processed recording and adjust its overlays.'],
  ['extract', 'Extract frames', RectangleStackIcon, 'Split by recording before sampling frames.'],
  ['annotate', 'Annotate', PhotoIcon, 'Draw boxes and place the landmarks in project order.'],
  ['train', 'Fine-tune', WrenchScrewdriverIcon, 'Train the geometry heads with Apple depth frozen.'],
  ['results', 'Results', ChartBarIcon, 'Inspect the loss curves and held-out geometry scores.'],
];
const PALETTES = ['turbo', 'inferno', 'magma', 'viridis', 'cividis', 'plasma', 'gray', 'bone', 'spectral', 'coolwarm'];
const EMPTY = {name: '', animal: '', max_instances: 2, keypoints: [], skeleton: [], oks_sigmas: []};
const TRAINING_PHASES = {
  preparing_data: 'Reading dataset',
  loading_weights: 'Loading model weights',
  training: 'Training',
  validating: 'Validating',
  saving_checkpoint: 'Saving checkpoint',
  testing: 'Evaluating the test split',
  writing_reports: 'Writing metrics and plots',
  packaging: 'Packaging inference model',
};
const JOB_TITLES = {train: 'Training', extract: 'Frame extraction', preview: 'Video inference', package: 'Model packaging',
  widen_preview: 'Expanding preview range'};
const REPORT_EXPORTS = {
  'metrics.csv': 'Epoch metrics CSV',
  'losses.png': 'Training loss plot',
  'bbox-ap.png': 'Box AP plot',
  'pose-ap.png': 'Pose AP plot',
  'validation-diagnostics.json': 'Validation error data',
};
export const query = (route, data) => '/api/' + route + '?' + new URLSearchParams(data);
const pageName = () => PAGES.find(row => row[0] === location.hash.slice(1))?.[0] || 'project';
const items = (text) => text.split(',').map(x => x.trim()).filter(Boolean);

export async function read(url, options) {
  const resp = await fetch(url, options);
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.error || 'The local request failed.');
  return data;
}

function Field({label, value, onChange, browse, placeholder}) {
  return <section className="path-field">
    <TextInput label={label} value={String(value ?? '')} onChange={onChange} width="100%" placeholder={placeholder} />
    {browse && <Button label="Browse" onClick={browse} />}
  </section>;
}

function TestMetrics({title, scores, match}) {
  return <Card padding={4}><VStack gap={2}>
    <Heading level={3}>{title}</Heading>
    <MetricValues scores={scores} match={match} />
  </VStack></Card>;
}

function TrainingProgress({progress}) {
  const {phase, epoch, epochs, frames} = progress;
  const stage = TRAINING_PHASES[phase];
  const label = epoch ? `Epoch ${epoch} of ${epochs} · ${stage}` : stage;
  return <ProgressBar label={label} isIndeterminate={!frames} value={frames?.[0]} max={frames?.[1]}
    hasValueLabel={Boolean(frames)}
    formatValueLabel={(completed, total) => `${completed.toLocaleString()} / ${total.toLocaleString()} frames`} />;
}

export default function Workspace() {
  const [page, setPage] = useState(pageName);
  const [form, setForm] = useState(() => {
    try { return JSON.parse(localStorage.getItem('depthposekit')) || {}; } catch { return {}; }
  });
  const [schema, setSchema] = useState(EMPTY);
  const [schemaPath, setSchemaPath] = useState('');
  const [template, setTemplate] = useState(EMPTY);
  const [points, setPoints] = useState('');
  const [edges, setEdges] = useState('');
  const [sigmas, setSigmas] = useState('');
  const [token, setToken] = useState('');
  const [restartRequired, setRestartRequired] = useState(false);
  const [job, setJob] = useState({state: 'idle', logs: []});
  const [results, setResults] = useState(null);
  const [liveMetrics, setLiveMetrics] = useState(null);
  const [previewFolder, setPreviewFolder] = useState(form.previewDir || '');
  const [recordings, setRecordings] = useState([]);
  const [recordingIndex, setRecordingIndex] = useState(0);
  const [palettes, setPalettes] = useState(null);
  const [notice, setNotice] = useState(null);
  const busy = job.state === 'running';
  const widenedPreview = job.kind === 'widen_preview' && job.state === 'complete' ? job.out : '';
  const pageInfo = PAGES.find(row => row[0] === page);

  const field = (key, value) => setForm(current => ({...current, [key]: value}));
  const media = (out, file) => query('media', {out, file});
  const post = (route, body) => read('/api/' + route, {
    method: 'POST', headers: {'Content-Type': 'application/json', 'X-Local-Token': token},
    body: JSON.stringify(body),
  });
  async function act(operation) {
    setNotice(null);
    try { await operation(); } catch (err) { setNotice({error: true, text: err.message}); }
  }
  function workspaceSchema(value) {
    setSchema(value);
    setPoints(value.keypoints.join(', '));
    setEdges(value.skeleton.map(edge => edge.join(':')).join('\n'));
    setSigmas(value.oks_sigmas.join(', '));
  }
  async function loadProject(projectPath) {
    const {settings, ...value} = await read(query('project', {project: projectPath}));
    workspaceSchema(value);
    setSchemaPath(projectPath);
    setResults(null);
    if (settings) {
      setForm({...settings, project: projectPath});
      setPreviewFolder(settings.previewDir || '');
    }
    else field('project', projectPath);
  }
  function saveProject() {
    return act(async () => {
      const {project, ...settings} = form;
      let value;
      if (page === 'project' || project === schemaPath) {
        value = {...schema, max_instances: Number(schema.max_instances), keypoints: items(points),
          skeleton: edges.split('\n').filter(x => x.trim()).map(x => x.split(':').map(y => y.trim())),
          oks_sigmas: items(sigmas).map(Number)};
      } else {
        const {settings: _, ...savedSchema} = await read(query('project', {project}));
        value = savedSchema;
      }
      await post('project', {project, value, settings});
      workspaceSchema(value);
      setSchemaPath(project);
      setNotice({text: 'Project and settings saved.'});
    });
  }
  useEffect(() => {
    const listener = () => { setPage(pageName()); setNotice(null); };
    addEventListener('hashchange', listener);
    read('/api/bootstrap').then(async info => {
      setRestartRequired(!info.precise_depth_window);
      setTemplate(info.template);
      workspaceSchema(info.template);
      const previous = info.project || form.project;
      if (previous) {
        if (info.project) field('project', info.project);
        await loadProject(previous).catch(err => {
          if (info.project) setNotice({error: true, text: err.message});
        });
      }
      if (info.data) { field('data', info.data); location.hash = 'annotate'; }
      setToken(info.token);
    }).catch(err => setNotice({error: true, text: err.message}));
    const timer = setInterval(() => read('/api/job').then(setJob).catch(() => {}), 1000);
    return () => { removeEventListener('hashchange', listener); clearInterval(timer); };
  }, []);
  useEffect(() => localStorage.setItem('depthposekit', JSON.stringify(form)), [form]);
  useEffect(() => {
    if (job.state !== 'complete') return;
    const key = {extract: 'data', train: 'reportDir', preview: 'previewDir', package: 'inferenceModel'}[job.kind];
    if (key) field(key, job.out);
    if (job.kind === 'preview') setPreviewFolder(job.out);
  }, [job.state, job.kind, job.out]);
  useEffect(() => setRecordingIndex(0), [previewFolder]);
  useEffect(() => {
    if (page !== 'preview' || !previewFolder) return;
    const request = new AbortController();
    setRecordings([]);
    read(query('recordings', {out: previewFolder}), {signal: request.signal}).then(items => {
      setRecordings(items);
      if (items.some(item => item.views.includes('interactive')) && !palettes) {
        return read('/api/palettes', {signal: request.signal}).then(setPalettes);
      }
    }).catch(error => {
      if (error.name !== 'AbortError') setNotice({error: true, text: error.message});
    });
    return () => request.abort();
  }, [page, previewFolder, widenedPreview]);
  useEffect(() => {
    if (job.kind !== 'train' || !job.epochs_completed) return;
    const request = new AbortController();
    read(query('results', {out: job.out}), {signal: request.signal}).then(report => {
      setLiveMetrics({out: job.out, rows: report.epochs});
    }).catch(error => {
      if (error.name !== 'AbortError') setNotice({error: true, text: error.message});
    });
    return () => request.abort();
  }, [job.kind, job.out, job.epochs_completed]);

  function input(label, id, picker, fallback = '', placeholder) {
    return <Field label={label} value={form[id] ?? fallback} placeholder={placeholder} onChange={value => field(id, value)}
      browse={picker && (() => act(async () => {
        const result = await post('pick', {kind: picker});
        if (result.path) field(id, result.path);
      }))}/>;
  }
  function run(kind) {
    return act(async () => {
      const parts = (form.project || '').replaceAll('\\', '/').split('/');
      const parent = parts.slice(0, -1).join('/');
      const date = new Date().toISOString().slice(0, 19).replaceAll(':', '-');
      const out = form[kind + 'Out'] || (parent ? parent + '/' : '') + kind + '-' + date;
      const source = kind === 'extract' ? form.extractSource : form.videoSource;
      setJob(await post('job', {...form, kind, out, source}));
    });
  }
  const trainingPage = page === 'train' && job.kind === 'train';
  const recording = recordings[recordingIndex];
  const jobPanel = job.state !== 'idle' && <Card padding={4} variant="muted"><VStack gap={2}>
    <Heading level={3}>{JOB_TITLES[job.kind]}</Heading>
    <Text as="p" color="secondary" wordBreak="break-word">{job.error || job.out}</Text>
    {job.warning && <Text as="p" role="alert">{job.warning}</Text>}
    {busy && job.kind === 'train' && job.progress ? <TrainingProgress progress={job.progress} />
      : <section aria-live="polite"><Text>{job.state}</Text></section>}
    {job.kind !== 'train' && job.logs.length > 0 && <pre className="job-log">{job.logs.slice(-6).join('\n')}</pre>}
    {job.kind === 'train' && job.state === 'complete' && <Button label="Open results" href="#results" />}
    {job.kind === 'preview' && job.state === 'complete' && <Button label="Open preview" href="#preview" />}
  </VStack></Card>;

  return <AppShell contentPadding={0} height="auto" variant="wash" sideNav={
    <SideNav collapsible resizable={{defaultWidth: 250, minWidth: 210, maxWidth: 340}}
      header={<SideNavHeading heading="DepthPoseKit" icon={<NavIcon icon={<Icon icon={ViewfinderCircleIcon} size="sm" />} />} headingHref="#project" />}>
      <SideNavSection title="Workspace">
        {PAGES.map(([id, name, icon]) => <SideNavItem key={id} label={name} icon={icon} href={'#' + id} isSelected={page === id} />)}
      </SideNavSection>
    </SideNav>}>
    <Layout height="auto" contentWidth={1200} content={<LayoutContent padding={6}><VStack gap={5}>
      <header className="page-header">
        <VStack gap={1}><Heading level={1}>{pageInfo[1]}</Heading><Text as="p" color="secondary">{pageInfo[3]}</Text></VStack>
        <section className="actions">
          <Badge label={busy ? 'Working locally' : 'Local workspace'} variant={busy ? 'info' : 'neutral'} />
          <Button label="Save project" isDisabled={restartRequired || !token || !form.project?.trim()} onClick={saveProject} />
        </section>
      </header>
      {restartRequired && <Text as="p" color="secondary">Restart DepthPoseKit to load the updated inference controls.</Text>}
      {notice && <section role={notice.error ? 'alert' : 'status'}><Text display="block">{notice.text}</Text></section>}
      {trainingPage && <>
        {jobPanel}
        {liveMetrics?.out === job.out && <EpochDashboard rows={liveMetrics.rows} title="Training dashboard" />}
      </>}
      {page === 'project' && <Card padding={5}><VStack gap={4}>
        {input('Project JSON', 'project', 'json', '', 'Path to a new or existing project.json')}
        <section className="actions">
          <Button label="Load project" onClick={() => act(() => loadProject(form.project || ''))} />
          <Button label="Use mouse template" variant="ghost" onClick={() => workspaceSchema({...template, name: schema.name || template.name})} />
        </section>
        <section className="fields">
          {[['Project name', 'name'], ['Animal label', 'animal'], ['Maximum animals', 'max_instances']].map(([label, id]) =>
            <Field key={id} label={label} value={schema[id]} onChange={value => setSchema({...schema, [id]: value})} />)}
        </section>
        <TextArea label="Landmark names" description="Comma-separated, in annotation order" value={points} onChange={setPoints} rows={2} />
        <TextArea label="Skeleton connections" description="One landmark:landmark connection per line" value={edges} onChange={setEdges} rows={4} />
        <Field label="OKS sigmas (optional)" value={sigmas} onChange={setSigmas} placeholder="Comma-separated. Default 0.10 per landmark." />
      </VStack></Card>}
      {page === 'inference' && <VStack gap={4}>
        <Card padding={5}><VStack gap={3}>
          <section className="actions">
            <Button label="One video" variant={!form.batch ? 'primary' : 'secondary'} onClick={() => setForm({...form, batch: false, videoSource: '', frames: '0'})} />
            <Button label="Folder export" variant={form.batch ? 'primary' : 'secondary'} onClick={() => setForm({...form, batch: true, videoSource: '', frames: '0'})} />
          </section>
          {input(form.batch ? 'Video directory' : 'Source video', 'videoSource', form.batch ? 'directory' : 'video')}
          {input('Model checkpoint', 'inferenceModel', 'weights', form.geometry || '', 'Path to an inference .safetensors file')}
          <Button label={form.batch ? 'Process video folder' : 'Run inference'} variant="primary" isDisabled={busy || restartRequired} onClick={() => run('preview')} />
          <Collapsible trigger="Export options" defaultIsOpen={false}>
            <VStack gap={3}>
              {input('Output directory (optional)', 'previewOut')}
              <section className="fields">{input('First frame', 'start', null, '0')}{input('Frame limit (0 for full)', 'frames', null, '0')}
                {input('Device', 'device', null, 'auto')}
              </section>
              <label className="select-label">Export depth palette<select aria-label="Export depth palette" value={form.palette || 'turbo'} onChange={e => field('palette', e.target.value)}>
                {PALETTES.map(name => <option key={name}>{name}</option>)}
              </select></label>
              <section className="fields">
                {input('Depth display near (m)', 'depthNear', null, '', 'Automatic')}
                {input('Depth display far (m)', 'depthFar', null, '', 'Automatic')}
              </section>
              <Switch label="Full depth grid CSV" description="Save a compressed CSV with every depth pixel." value={Boolean(form.denseDepthCsv)} onChange={value => field('denseDepthCsv', value)} />
            </VStack>
          </Collapsible>
          <Collapsible trigger="Model setup" defaultIsOpen={false}>
            <VStack gap={3}>
              <Text as="p" color="secondary">To create a single-file model, choose your trained geometry checkpoint above and supply the depth weights here.</Text>
              {input('Depth Pro 2-S weights', 'appleWeights', 'weights')}
              {input('Focal estimator weights', 'focalWeights', 'weights')}
              {input('Or calibrated focal length (px)', 'focalPx')}
              <Button label="Create inference model" isDisabled={busy || restartRequired} onClick={() => run('package')} />
            </VStack>
          </Collapsible>
        </VStack></Card>
      </VStack>}
      {page === 'preview' && <VStack gap={4}>
        <Card padding={4}><VStack gap={3}>
          {input('Inference output directory', 'previewDir', 'directory')}
          <Button label="Load videos" isDisabled={!form.previewDir || restartRequired}
            onClick={() => setPreviewFolder(form.previewDir)} />
          {recordings.length > 1 && <label className="select-label">Recording<select aria-label="Recording" value={recordingIndex} onChange={event => setRecordingIndex(Number(event.target.value))}>
            {recordings.map((recording, index) => <option key={recording.directory} value={index}>{recording.name}</option>)}
          </select></label>}
        </VStack></Card>
        {recording ? <PreviewPlayer key={`${recording.directory}/${recording.interactive_file}`} recording={recording} form={form} field={field}
          media={media} palettes={palettes} paletteNames={PALETTES} busy={busy || restartRequired}
          onWiden={() => act(async () => setJob(await post('job', {kind: 'widen_preview', out: recording.directory})))} />
          : <section className="empty-preview"><Icon icon={FilmIcon} size="lg" />
            <Text color="secondary">Open an inference output directory to play a recording.</Text></section>}
      </VStack>}
      {page === 'extract' && <Card padding={5}><VStack gap={4}>
        {input('Video directory or single video path', 'extractSource', 'directory')}
        {input('Dataset directory to create (optional)', 'extractOut')}
        {input('Frames per recording', 'count', null, '24')}
        {input('Recording group map (optional)', 'groupMap', 'json')}
        <Button label="Extract and split" variant="primary" isDisabled={busy} onClick={() => run('extract')} />
      </VStack></Card>}
      {page === 'annotate' && <VStack gap={4}>
        {input('Dataset or image directory', 'data', 'directory')}
        {input('Project JSON', 'project', 'json')}
        <Annotator data={form.data} projectPath={form.project} query={query} read={read} post={post} act={act} />
      </VStack>}
      {page === 'train' && <Card padding={5}><VStack gap={4}>
        {input('Project JSON', 'project', 'json')}
        {input('Annotated dataset directory', 'data', 'directory')}
        {input('Depth Pro 2-S weights', 'appleWeights', 'weights')}
        {input('Starting geometry checkpoint (optional)', 'geometry', 'weights')}
        {input('Output directory (optional)', 'trainOut')}
        <section className="fields">
          {input('Epochs', 'epochs', null, '12')}{input('Learning rate', 'lr', null, '0.0003')}
          {input('Maximum image side', 'longSide', null, '640')}{input('Device', 'device', null, 'auto')}
        </section>
        <Button label="Train geometry heads" variant="primary" isDisabled={busy} onClick={() => run('train')} />
      </VStack></Card>}
      {page === 'results' && <VStack gap={4}>
        <Card padding={4}><VStack gap={3}>
          {input('Training output directory', 'reportDir', 'directory')}
          <Button label="Load report" variant="primary" onClick={() => act(async () => {
            const out = form.reportDir || '';
            setResults({...await read(query('results', {out})), out});
          })} />
        </VStack></Card>
        {results && <VStack gap={4}>
          {results.test?.checkpoint && <section className="actions">
            <Button label="Use checkpoint in Inference" onClick={() => {
              field('inferenceModel', results.inference_model || results.out.replaceAll('\\', '/').replace(/\/$/, '') + '/' + results.test.checkpoint);
              location.hash = 'inference';
            }} />
          </section>}
          <EpochDashboard rows={results.epochs} title="Training history" />
          {results.validation_diagnostics && <ValidationErrors report={results.validation_diagnostics} />}
          {results.test?.images > 0 && <VStack gap={3}>
            <Heading level={2}>Held-out test</Heading>
            <Text color="secondary">{results.test.images} labeled frames · {results.test.checkpoint} · epoch {results.test.epoch}</Text>
            <section className="fields">
              <TestMetrics title="Bounding boxes" scores={results.test.bbox} match="IoU" />
              <TestMetrics title="Pose" scores={results.test.pose} match="OKS" />
            </section>
          </VStack>}
          <section className="actions">
            {results.files.filter(name => REPORT_EXPORTS[name]).map(name =>
              <Button key={name} label={REPORT_EXPORTS[name]} href={media(results.out, name)} target="_blank" />)}
          </section>
        </VStack>}
      </VStack>}
      {!trainingPage && jobPanel}
    </VStack></LayoutContent>} />
  </AppShell>;
}
