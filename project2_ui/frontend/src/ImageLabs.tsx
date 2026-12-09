import { CircleDot, ScanLine, TrafficCone, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { classify, detect, getSampleFile, provenance, ready, runtimeKey,
  type Classification, type Provenance, type Runtime, type Sample, type Scene } from './api'
import { Busy, className, Empty, ErrorNotice, errorText, fineName, Inspector, JsonPanel, percent,
  PictureStage, SampleGallery, signName, UploadButton, type Picture } from './Panels'
import { checkImage, RequestGate } from './media'

type Input = Picture & { file: File; sampleId?: string; source?: string }
const IMAGE_TYPES = 'image/jpeg,image/png,image/webp'

function useInput(onReset: () => void) {
  const [input, setInput] = useState<Input | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const gate = useRef(new RequestGate()).current
  useEffect(() => () => gate.cancel(), [gate])
  useEffect(() => () => { if (input) URL.revokeObjectURL(input.url) }, [input])

  function clear() {
    gate.cancel()
    setInput(null)
    setError('')
    setLoading(false)
    onReset()
  }
  async function choose(source: File | Sample) {
    clear()
    const token = gate.next()
    setLoading(true)
    try {
      const item = source instanceof File ? undefined : source
      const file = source instanceof File ? source : await getSampleFile(source, token.signal)
      const size = await checkImage(file)
      if (gate.owns(token)) setInput({ ...size, file, url: URL.createObjectURL(file),
        name: item?.name ?? file.name, sampleId: item?.id, source: item?.source })
    } catch (cause) {
      if (gate.owns(token)) setError(errorText(cause))
    } finally {
      if (gate.owns(token)) setLoading(false)
    }
  }
  return { input, error, loading, choose, clear }
}

function useInference<T>() {
  const [receipt, setReceipt] = useState<{ result: T; origin: Provenance } | null>(null)
  const [error, setError] = useState('')
  const [pending, setPending] = useState(false)
  const gate = useRef(new RequestGate()).current
  useEffect(() => () => gate.cancel(), [gate])
  function cancel() { gate.cancel(); setPending(false); setError('') }
  function clear() { cancel(); setReceipt(null) }
  async function run(origin: Provenance, fn: (signal: AbortSignal) => Promise<T>, after?: (value: T) => void) {
    const token = gate.next()
    setPending(true)
    setError('')
    try {
      const value = await fn(token.signal)
      if (gate.owns(token)) { setReceipt({ result: value, origin }); after?.(value) }
    } catch (cause) {
      if (gate.owns(token)) setError(errorText(cause))
    } finally {
      if (gate.owns(token)) setPending(false)
    }
  }
  return { result: receipt?.result ?? null, origin: receipt?.origin, error, pending, cancel, clear, run }
}

type Props = Runtime & { samples: Sample[] }

export function ImageLab({ registry, connection, samples }: Props) {
  const inference = useInference<Scene>()
  const [selected, select] = useState<number | null>(null)
  const [hovered, hover] = useState<number | null>(null)
  const [category, setCategory] = useState('')
  const [query, setQuery] = useState('')
  const [threshold, setThreshold] = useState(0)
  const source = useInput(() => { inference.clear(); select(null); hover(null); setCategory(''); setQuery(''); setThreshold(0) })
  const { input } = source
  const { result } = inference
  const available = ready({ registry, connection }, 'full_frame')
  const categories = [...new Set(result?.detections.map(row => row.coarse_class))]
  const rows = (result?.detections ?? []).map((row, index) => ({ row, index })).filter(({ row }) =>
    row.detector_score >= threshold / 100 && (!category || category === row.coarse_class) &&
    (!query || (className(row.coarse_class) + ' ' + (row.classifier_label ?? '')).toLocaleLowerCase('vi').includes(query.toLocaleLowerCase('vi'))))
  const selection = { selected: rows.some(item => item.index === selected) ? selected : null, hovered, select, hover }
  async function analyze() {
    if (!input || !registry || !available) return
    const origin = provenance(registry, 'full_frame')
    await inference.run(origin, async signal => {
      const scene = await detect(input.file, signal, origin)
      if (scene.width !== input.width || scene.height !== input.height) throw new Error('Kích thước ảnh trong phản hồi không khớp ảnh đã gửi.')
      return scene
    }, value => select(value.detections.length ? 0 : null))
  }
  return <div className="lab-workspace">
    <div className="lab-main">
      <div className="command-row"><UploadButton title="Chọn ảnh" accept={IMAGE_TYPES} onFile={source.choose}/>
        <button className="button primary" disabled={!input || inference.pending || !available} onClick={analyze}>
          <ScanLine size={17}/>{inference.pending ? 'Đang phân tích' : 'Phân tích ảnh'}</button>
        {samples.some(item => item.kind === 'image') && <button className="button plain" onClick={() => {
          const gallery = document.getElementById('image-samples')
          gallery?.focus({ preventScroll: true })
          gallery?.scrollIntoView({ block: 'nearest' })
        }}>Xem thư viện mẫu</button>}
        {input && <button className="button plain close-input" onClick={source.clear} aria-label="Bỏ ảnh"><X size={16}/> Bỏ ảnh</button>}
        {inference.pending && <button className="button compact" onClick={inference.cancel}>Hủy yêu cầu</button>}
        {source.loading && <Busy>Đang mở ảnh…</Busy>}
      </div>
      <ErrorNotice message={source.error || inference.error}/>
      {connection === 'online' && !available && <p className="notice">Model toàn cảnh chưa sẵn sàng. Kiểm tra registry trong Nghiên cứu &amp; Model.</p>}
      <PictureStage key={input?.url ?? 'empty'} input={input} rows={rows} selection={selection} canExport={!!result} onDrop={source.choose} />
      {input?.source && <p className="provenance">{input.source}</p>}
      <section className="sample-section" id="image-samples" aria-labelledby="image-samples-title" tabIndex={-1}>
        <h2 id="image-samples-title">Ảnh mẫu</h2>
        <SampleGallery samples={samples.filter(s => s.kind === 'image')} choose={source.choose} active={input?.sampleId}/>
        {!samples.some(s => s.kind === 'image') && <p className="muted">Chọn ảnh trên thiết bị để bắt đầu.</p>}</section>
    </div>
    <Inspector result={result} frame={input} rows={rows} selection={selection} origin={inference.origin}
      historical={!!inference.origin && JSON.stringify(inference.origin) !== runtimeKey(registry, 'full_frame')}>
      {result && <div className="filters">
        <label>Tìm đối tượng<input type="search" placeholder="Tìm theo tên" value={query} onChange={e => setQuery(e.target.value)}/></label>
        <label>Lớp đối tượng<select value={category} onChange={e => setCategory(e.target.value)}>
          <option value="">Tất cả lớp</option>{categories.map(key => <option value={key} key={key}>{className(key)}</option>)}</select></label>
        <label>Ngưỡng hiển thị <output>{threshold}%</output><input aria-label="Ngưỡng hiển thị" type="range" min="0" max="100"
          value={threshold} onChange={e => setThreshold(+e.target.value)} /></label>
      </div>}
    </Inspector>
  </div>
}

export function ClassificationLab({ registry, connection, samples }: Props) {
  const [kind, setKind] = useState<'sign' | 'light'>('sign')
  const inference = useInference<Classification>()
  const source = useInput(inference.clear)
  const { input } = source
  const { result } = inference
  const available = ready({ registry, connection }, kind)
  return <div className="lab-workspace">
    <div className="lab-main">
      <div className="segmented" aria-label="Loại phân loại">
        <button aria-pressed={kind === 'sign'} onClick={() => { if (kind !== 'sign') { source.clear(); setKind('sign') } }}><TrafficCone size={16}/> Biển báo</button>
        <button aria-pressed={kind === 'light'} onClick={() => { if (kind !== 'light') { source.clear(); setKind('light') } }}><CircleDot size={16}/> Đèn giao thông</button>
      </div>
      <div className="command-row">
        <UploadButton title="Chọn ảnh crop" accept={IMAGE_TYPES} onFile={source.choose}/>
        <button className="button primary" disabled={!input || inference.pending || !available} onClick={() => {
          if (input && registry && available) {
            const origin = provenance(registry, kind)
            void inference.run(origin, signal => classify(input.file, kind, signal, origin))
          }
        }}><ScanLine size={16}/>{inference.pending ? 'Đang phân loại' : 'Phân loại'}</button>
        {inference.pending && <button className="button compact" onClick={inference.cancel}>Hủy yêu cầu</button>}
        {source.loading && <Busy>Đang mở ảnh…</Busy>}
      </div>
      <ErrorNotice message={source.error || inference.error}/>
      {connection === 'online' && !available && <p className="notice">Model phân loại chưa sẵn sàng.</p>}
      <div className="crop-stage">
        {input ? <img src={input.url} alt={input.name}/> :
          <Empty title="Chưa chọn ảnh crop" hint="Tải ảnh đã cắt quanh biển báo hoặc đèn giao thông."/>}
      </div>
      <p className="provenance">{input ? [input.source, input.width + ' × ' + input.height + ' px'].filter(Boolean).join(' · ') :
        kind === 'sign' ? 'SignCNN · 43 lớp GTSRB' : 'LightCNN · đỏ, vàng, xanh và trạng thái từ chối'}</p>
      <section className="sample-section"><h2>Ảnh crop mẫu</h2>
        <SampleGallery key={kind} samples={samples.filter(item => item.kind === kind)}
          choose={source.choose} active={input?.sampleId}/></section>
    </div>
    <aside className="inspector classification-result" aria-label="Kết quả phân loại">
      <div className="inspector-title"><div><span className="overline">CLASSIFIER</span><h2>Kết quả phân loại</h2></div></div>
      {!result && <div className="inspector-empty">{inference.pending ? <Busy/> : <p>Chọn ảnh crop rồi bấm Phân loại.</p>}</div>}
      {result?.predictions?.map((prediction, index) => <div className={'score-row' + (index === 0 ? ' top-score' : '')} key={prediction.class_id}>
        <small>{index === 0 ? 'Kết quả đứng đầu' : 'Hạng ' + (index + 1)} · điểm mô hình</small>
        <div><strong>{signName(prediction.class_id, prediction.label)}</strong><strong>{percent(prediction.score)}</strong></div>
        <small>{prediction.label} · lớp {prediction.class_id}</small>
        <div className="bar-track"><div style={{ width: prediction.score * 100 + '%' }}/></div>
      </div>)}
      {result?.prediction && <div className={'signal-result signal-' + (result.prediction.status === 'known' ? result.prediction.label : '')}>
        <i/><div><h3>{fineName(result.prediction.status === 'known' ? result.prediction.label ?? 'unknown' : result.prediction.status)}</h3>
          <p>Ứng viên: {fineName(result.prediction.raw_label)} · {percent(result.prediction.score)}</p></div>
      </div>}
      {result && <><dl className="model-receipt"><dt>Model</dt><dd>{result.model_id ?? result.model}</dd>
        <dt>Profile kết quả</dt><dd>{inference.origin?.profile}{JSON.stringify(inference.origin) !== runtimeKey(registry, kind) && ' · phiên trước'}</dd>
        <dt>SHA-256</dt><dd title={result.sha256}>{result.sha256}</dd></dl><JsonPanel key={input?.url} value={result} filename="classification.json"/></>}
    </aside>
  </div>
}
