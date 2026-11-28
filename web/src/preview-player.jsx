import {useEffect, useMemo, useRef, useState} from 'react';
import {Button} from '@astryxdesign/core/Button';
import {Card} from '@astryxdesign/core/Card';
import {Slider} from '@astryxdesign/core/Slider';
import {VStack} from '@astryxdesign/core/Stack';
import {Switch} from '@astryxdesign/core/Switch';
import {Text} from '@astryxdesign/core/Text';
import {TextInput} from '@astryxdesign/core/TextInput';

const VIEWS = [['combined', 'Combined'], ['pose', 'Keypoints and boxes'], ['depth', 'Depth']];
const TABLE_LABELS = {'boxes.csv': 'Boxes CSV', 'keypoints.csv': 'Keypoints CSV', 'depth.csv': 'Depth CSV',
  'depth-grid.csv.gz': 'Full depth grid CSV (.gz)'};
const FULL_WINDOW = [0, 255];

function windowPalette(palette, [near, far], inverted) {
  if (!palette) return null;
  const colors = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const value = Math.round(255 * Math.max(0, Math.min(1, (i - near) / (far - near))));
    const source = 3 * (inverted ? 255 - value : value);
    colors.set(palette.slice(source, source + 3), 3 * i);
  }
  return colors;
}

function InteractivePlayback({src, mode, colors, opacity}) {
  const source = useRef(null);
  const canvas = useRef(null);
  const redraw = useRef(null);
  const settings = useRef({mode, colors, opacity});
  const [playing, setPlaying] = useState(false);
  const [duration, setDuration] = useState(0);
  const [time, setTime] = useState(0);
  const [error, setError] = useState('');

  useEffect(() => {
    const video = source.current;
    const surface = canvas.current;
    const output = surface.getContext('2d');
    const buffer = document.createElement('canvas');
    const depth = buffer.getContext('2d', {willReadFrequently: true});
    let animation = 0;
    let lastTime = -1;
    function paint(force) {
      if (video.readyState < 2 || (!force && lastTime === video.currentTime)) return;
      const {mode, colors, opacity} = settings.current;
      if (mode !== 'pose' && !colors) return;
      lastTime = video.currentTime;
      const width = video.videoWidth / 2;
      const height = video.videoHeight;
      if (surface.width !== width || surface.height !== height) {
        surface.width = buffer.width = width;
        surface.height = buffer.height = height;
      }
      if (mode !== 'depth') output.drawImage(video, 0, 0, width, height, 0, 0, width, height);
      if (mode === 'pose') return;
      depth.drawImage(video, width, 0, width, height, 0, 0, width, height);
      const image = depth.getImageData(0, 0, width, height);
      for (let i = 0; i < image.data.length; i += 4) {
        const color = 3 * image.data[i];
        image.data[i] = colors[color];
        image.data[i + 1] = colors[color + 1];
        image.data[i + 2] = colors[color + 2];
      }
      depth.putImageData(image, 0, 0);
      output.globalAlpha = mode === 'combined' ? opacity / 100 : 1;
      output.drawImage(buffer, 0, 0);
      output.globalAlpha = 1;
    }
    function renderLoop() {
      paint(false);
      if (!video.paused && !video.ended) animation = requestAnimationFrame(renderLoop);
    }
    function playbackStarted() {
      cancelAnimationFrame(animation);
      renderLoop();
    }
    redraw.current = () => paint(true);
    video.addEventListener('loadeddata', redraw.current);
    video.addEventListener('seeked', redraw.current);
    video.addEventListener('play', playbackStarted);
    redraw.current();
    return () => {
      cancelAnimationFrame(animation);
      video.removeEventListener('loadeddata', redraw.current);
      video.removeEventListener('seeked', redraw.current);
      video.removeEventListener('play', playbackStarted);
      redraw.current = null;
    };
  }, [src]);

  useEffect(() => {
    settings.current = {mode, colors, opacity};
    redraw.current?.();
  }, [mode, colors, opacity]);

  function togglePlayback() {
    const video = source.current;
    if (video.paused) video.play().catch(err => setError(err.message));
    else video.pause();
  }

  return <VStack gap={3}>
    <video className="preview-source" ref={source} src={src} muted playsInline preload="auto" aria-hidden="true"
      onLoadedMetadata={event => setDuration(event.currentTarget.duration)}
      onTimeUpdate={event => setTime(event.currentTarget.currentTime)}
      onError={() => setError('Could not open the interactive playback track.')}
      onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} />
    <canvas ref={canvas} className="preview-canvas" role="img" aria-label={mode + ' preview'} />
    <section className="actions">
      <Button label={playing ? 'Pause' : 'Play'} onClick={togglePlayback} isDisabled={duration <= 0} />
      <Text color="secondary">{time.toFixed(1)} / {duration.toFixed(1)} s</Text>
    </section>
    <Slider label="Seek" min={0} max={duration || 1} step={0.01} value={time} valueDisplay="none"
      isDisabled={duration <= 0} onChange={value => { source.current.currentTime = value; }} />
    {error && <Text as="p" role="alert">{error}</Text>}
  </VStack>;
}

export function PreviewPlayer({recording, form, field, media, palettes, paletteNames, onWiden, busy}) {
  const mode = form.previewMode || 'combined';
  const palette = form.palette || 'turbo';
  const opacity = Number(form.previewOpacity ?? 45);
  const interactive = recording.views.includes('interactive');
  const view = interactive || recording.views.includes(mode) ? mode : recording.views[0];
  const storedRange = recording.preview_depth_range_m || recording.depth_range_m;
  const savedDisplay = recording.depth_range_m;
  const startsInside = storedRange && savedDisplay && savedDisplay[0] >= storedRange[0] && savedDisplay[1] <= storedRange[1];
  const initialWindow = startsInside ? savedDisplay : storedRange;
  const [depthWindow, setDepthWindow] = useState(initialWindow);
  const [nearText, setNearText] = useState(initialWindow?.[0].toFixed(3) || '');
  const [farText, setFarText] = useState(initialWindow?.[1].toFixed(3) || '');
  const [rangeError, setRangeError] = useState('');
  const sourcePalette = palettes?.[palette];
  const colors = useMemo(() => {
    const indices = storedRange && depthWindow ? depthWindow.map(value => (value - storedRange[0]) / (storedRange[1] - storedRange[0]) * 255) : FULL_WINDOW;
    return windowPalette(sourcePalette, indices, form.invertDepth);
  }, [sourcePalette, storedRange, depthWindow, form.invertDepth]);

  function setWindow(near, far) {
    setDepthWindow([near, far]);
    setNearText(near.toFixed(3));
    setFarText(far.toFixed(3));
    setRangeError('');
  }
  function applyDepthWindow() {
    const near = Math.max(storedRange[0], Number(nearText));
    const far = Math.min(storedRange[1], Number(farText));
    if (!nearText.trim() || !farText.trim() || !Number.isFinite(Number(nearText)) || !Number.isFinite(Number(farText)) ||
        Number(nearText) < storedRange[0] - 0.0005 || Number(farText) > storedRange[1] + 0.0005 || !(near < far)) {
      setRangeError('Enter a near limit below the far limit, within the preview range.');
      return;
    }
    setWindow(near, far);
  }
  const toMeters = index => storedRange[0] + (storedRange[1] - storedRange[0]) * index / 255;
  const toBin = value => (value - storedRange[0]) / (storedRange[1] - storedRange[0]) * 255;
  return <Card padding={4}><VStack gap={4}>
    <section className="actions">
      {VIEWS.map(([id, label]) => <Button key={id} label={label} variant={view === id ? 'primary' : 'secondary'}
        onClick={() => field('previewMode', id)} isDisabled={!interactive && !recording.views.includes(id)} />)}
    </section>
    {recording.focal_length_px != null && <Text as="p" color="secondary">Focal length used · {recording.focal_length_px.toFixed(1)} px at source width</Text>}
    {recording.can_widen && <section className="actions">
      <Button label="Expand preview to cover 2–5 m" onClick={onWiden} isDisabled={busy} />
    </section>}
    {interactive ? <>
      <section className="fields">
        <label className="select-label">Depth palette<select aria-label="Depth palette" value={palette} onChange={event => field('palette', event.target.value)}>
          {paletteNames.map(name => <option key={name}>{name}</option>)}
        </select></label>
        <Switch label="Invert depth colors" value={Boolean(form.invertDepth)} onChange={value => field('invertDepth', value)} />
        <Slider label="Depth overlay opacity" value={opacity} isDisabled={view !== 'combined'} valueDisplay="text"
          formatValue={value => `${value}%`} onChange={value => field('previewOpacity', value)} />
      </section>
      {storedRange && <VStack gap={2}>
        <Slider label="Depth color window" min={0} max={255} step={1} minStepsBetweenThumbs={1}
          value={[Math.floor(toBin(depthWindow[0])), Math.ceil(toBin(depthWindow[1]))]}
          onChange={([near, far]) => setWindow(toMeters(near), toMeters(far))} valueDisplay="none" isDisabled={view === 'pose'}
          formatValue={value => `${toMeters(value).toFixed(3)} m`}
          description={`Playback range ${storedRange[0].toFixed(3)}–${storedRange[1].toFixed(3)} m`} />
        <section className="fields">
          <TextInput label="Near (m)" value={nearText} onChange={setNearText} isDisabled={view === 'pose'} />
          <TextInput label="Far (m)" value={farText} onChange={setFarText} isDisabled={view === 'pose'} />
        </section>
        {rangeError && <Text as="p" role="alert">{rangeError}</Text>}
        <section className="actions">
          <Button label="Apply depth window" onClick={applyDepthWindow} isDisabled={view === 'pose'} />
          <Button label="Full preview range" onClick={() => setWindow(...storedRange)} isDisabled={view === 'pose'} />
        </section>
      </VStack>}
      <InteractivePlayback src={media(recording.directory, recording.interactive_file || 'interactive.mp4')} mode={view}
        colors={colors} opacity={opacity} />
    </> : <video controls src={media(recording.directory, view + '.mp4')} aria-label={view + ' preview'} />}
    {recording.tables?.length > 0 && <section className="actions">
      {recording.tables.map(file => <Button key={file} label={TABLE_LABELS[file]} href={media(recording.directory, file)} />)}
    </section>}
  </VStack></Card>;
}
