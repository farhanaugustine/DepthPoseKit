import {useEffect, useRef, useState} from 'react';
import {Badge} from '@astryxdesign/core/Badge';
import {Button} from '@astryxdesign/core/Button';
import {Card} from '@astryxdesign/core/Card';
import {Heading} from '@astryxdesign/core/Heading';
import {Text} from '@astryxdesign/core/Text';
import {VStack} from '@astryxdesign/core/Stack';

export function Annotator({data, projectPath, query, read, post, act}) {
  const [session, setSession] = useState(null);
  const [split, setSplit] = useState('train');
  const [index, setIndex] = useState(0);
  const [bitmap, setBitmap] = useState(null);
  const [objects, setObjects] = useState([]);
  const [pending, setPending] = useState(null);
  const [drag, setDrag] = useState(null);
  const [ready, setReady] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [notice, setNotice] = useState('');
  const canvas = useRef(null);
  const dragStart = useRef(null);
  const list = session?.images.filter(item => item.split === split) || [];
  const selected = list[index];
  const config = session?.config;

  function open() {
    return act(async () => {
      const [images, config] = await Promise.all([
        read(query('dataset', {data: data || '', project: projectPath || ''})),
        read(query('project', {project: projectPath || ''})),
      ]);
      setSession({data, projectPath, images, config});
      setSplit(['train', 'val', 'test'].find(name => images.some(item => item.split === name)) || 'train');
      setIndex(0);
    });
  }
  useEffect(() => {
    if (data && projectPath) open();
  }, []);

  const selectedName = selected?.name;
  useEffect(() => {
    setBitmap(null); setReady(false); setPending(null); setDrag(null); setNotice(''); setDirty(false);
    if (!session || !selectedName) return;
    let current = true;
    const params = {data: session.data, project: session.projectPath, image: selectedName};
    const image = new Image();
    image.onload = () => { if (current) setBitmap(image); };
    image.onerror = () => { if (current) setNotice('This image could not be opened.'); };
    image.src = query('image', params);
    read(query('annotation', params)).then(value => {
      if (!current) return;
      setObjects(value.instances); setReady(true);
    }).catch(error => { if (current) setNotice(error.message); });
    return () => { current = false; };
  }, [session?.data, session?.projectPath, selectedName]);

  useEffect(() => {
    const surface = canvas.current;
    if (!surface || !bitmap || !config || !ready) return;
    const w = bitmap.naturalWidth, h = bitmap.naturalHeight;
    surface.width = w;
    surface.height = h;
    const ctx = surface.getContext('2d');
    ctx.drawImage(bitmap, 0, 0);
    const size = Math.max(3, w / 260);
    ctx.lineWidth = size * 0.45;
    ctx.font = Math.round(size * 3) + 'px system-ui';
    for (const item of pending ? [...objects, pending] : objects) {
      ctx.strokeStyle = 'springgreen';
      const [x1, y1, x2, y2] = item.box;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const points = Object.fromEntries(config.keypoints.map((name, i) => [name, item.points[i]]));
      ctx.strokeStyle = 'white';
      for (const [a, b] of config.skeleton) {
        if (points[a] && points[b]) {
          ctx.beginPath(); ctx.moveTo(...points[a]); ctx.lineTo(...points[b]); ctx.stroke();
        }
      }
      for (const [name, point] of Object.entries(points)) {
        if (point) {
          const [x, y] = point;
          ctx.fillStyle = 'gold';
          ctx.beginPath(); ctx.arc(x, y, size, 0, 2 * Math.PI); ctx.fill();
          ctx.strokeStyle = 'black'; ctx.lineWidth = size * 0.6;
          ctx.strokeText(name, x + 2 * size, y - size);
          ctx.fillStyle = 'white'; ctx.fillText(name, x + 2 * size, y - size);
        }
      }
    }
    if (drag) {
      ctx.strokeStyle = 'springgreen';
      ctx.strokeRect(drag[0], drag[1], drag[2] - drag[0], drag[3] - drag[1]);
    }
  }, [bitmap, objects, pending, drag, config, ready]);

  function coordinates(event) {
    const box = canvas.current.getBoundingClientRect();
    const w = bitmap.naturalWidth, h = bitmap.naturalHeight;
    return [
      Math.max(0, Math.min(w - 1, Math.round((event.clientX - box.left) * w / box.width))),
      Math.max(0, Math.min(h - 1, Math.round((event.clientY - box.top) * h / box.height))),
    ];
  }
  function addPoint(point) {
    const next = {...pending, points: [...pending.points, point]};
    if (next.points.length === config.keypoints.length) {
      setObjects([...objects, next]); setPending(null);
    } else setPending(next);
    setDirty(true);
  }
  function begin(event) {
    if (!bitmap || !ready || event.button !== 0) return;
    if (pending) { addPoint(coordinates(event)); return; }
    if (objects.length >= config.max_instances) return;
    dragStart.current = coordinates(event);
    event.currentTarget.setPointerCapture(event.pointerId);
  }
  function move(event) {
    if (dragStart.current) setDrag([...dragStart.current, ...coordinates(event)]);
  }
  function end(event) {
    if (!dragStart.current) return;
    const [x, y] = dragStart.current;
    const [a, b] = coordinates(event);
    dragStart.current = null; setDrag(null);
    if (Math.abs(a - x) < 3 || Math.abs(b - y) < 3) return;
    setPending({box: [Math.min(x, a), Math.min(y, b), Math.max(x, a), Math.max(y, b)], points: []});
    setDirty(true);
  }
  function undo() {
    if (pending?.points.length) setPending({...pending, points: pending.points.slice(0, -1)});
    else if (pending) setPending(null);
    else if (objects.length) {
      const last = objects.at(-1);
      setObjects(objects.slice(0, -1));
      setPending({...last, points: last.points.slice(0, -1)});
    }
    setDirty(true);
  }
  function navigate(operation) {
    if (!dirty || window.confirm('Discard unsaved annotation changes?')) operation();
  }
  function save() {
    act(async () => {
      await post('annotation', {data: session.data, project: session.projectPath, image: selectedName, instances: objects});
      setSession({...session, images: session.images.map(item => item.name === selectedName ? {...item, saved: true} : item)});
      setDirty(false); setNotice('Annotation saved.');
      if (index + 1 < list.length) setIndex(index + 1);
    });
  }
  const instruction = pending ? 'Place ' + config.keypoints[pending.points.length]
    : config && objects.length >= config.max_instances ? 'Review and save this image.' : 'Drag a box around an animal.';

  return <Card padding={4}><VStack gap={3}>
    <section className="actions">
      <Button label="Open dataset" onClick={() => navigate(open)} />
      {session && ['train', 'val', 'test'].map(name => <Button key={name} label={name + ' · ' + session.images.filter(x => x.split === name && x.saved).length + '/' + session.images.filter(x => x.split === name).length}
        variant={name === split ? 'primary' : 'secondary'} onClick={() => navigate(() => {setSplit(name); setIndex(0);})} />)}
    </section>
    {selected && <>
      <header className="page-header"><VStack gap={1}>
        <Heading level={2}>{instruction}</Heading><Text color="secondary">{index + 1}/{list.length} · {selectedName}</Text>
      </VStack><Badge label={dirty ? 'Unsaved' : selected.saved ? 'Saved' : 'Unlabeled'} variant={dirty ? 'warning' : selected.saved ? 'success' : 'neutral'}/></header>
      <canvas ref={canvas} aria-label="Draw and annotate the current image" className="annotation-canvas"
        onPointerDown={begin} onPointerMove={move} onPointerUp={end}
        onPointerCancel={() => { dragStart.current = null; setDrag(null); }}/>
      <section className="actions">
        <Button label="Previous" isDisabled={!index} onClick={() => navigate(() => setIndex(index - 1))} />
        <Button label="Next" isDisabled={index + 1 >= list.length} onClick={() => navigate(() => setIndex(index + 1))} />
        <Button label="Skip point" isDisabled={!pending} onClick={() => addPoint(null)} />
        <Button label="Undo" isDisabled={!pending && !objects.length} onClick={undo} />
        <Button label="Clear image" variant="ghost" isDisabled={!pending && !objects.length}
          onClick={() => { setPending(null); setObjects([]); setDirty(true); }} />
        <Button label={objects.length ? 'Save and continue' : 'Confirm empty image'} variant="primary"
          isDisabled={!ready || !bitmap || !!pending} onClick={save} />
      </section>
    </>}
    {session && !selected && <Text color="secondary">No images in this split.</Text>}
    {notice && <Text as="p">{notice}</Text>}
  </VStack></Card>;
}
