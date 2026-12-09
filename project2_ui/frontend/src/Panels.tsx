import { Code2, Copy, Crosshair, Download, Expand, Eye, EyeOff, FileImage, Focus, ImageIcon, LoaderCircle, MapPin, Plus, Minus, Upload } from 'lucide-react'
import { useEffect, useMemo, useRef, useState, type ChangeEvent, type PointerEvent as ReactPointer } from 'react'
import { type Detection, type Provenance, type Sample, type Scene } from './api'
import { download, fitRect } from './media'

const palette: Record<string, [string, string]> = {
  person: ['Người đi bộ', '#56dbfa'], bicycle: ['Xe đạp', '#c49aff'],
  car: ['Ô tô', '#72e7a5'], motorcycle: ['Xe máy', '#f5b566'],
  bus: ['Xe buýt', '#86b2ff'], truck: ['Xe tải', '#f4e178'],
  traffic_sign: ['Biển báo', '#ffd06a'], traffic_light: ['Đèn giao thông', '#ff93ab'],
}
const states: Record<string, string> = {
  known: 'Đã nhận dạng', unknown: 'Chưa xác định', rejected: 'Từ chối',
  not_run: 'Chưa phân loại', red: 'Đỏ', yellow: 'Vàng', green: 'Xanh',
  not_traffic_light: 'Không phải đèn', Stop: 'Dừng (STOP)',
}
const translatedSigns = [
  'Giới hạn 20 km/h', 'Giới hạn 30 km/h', 'Giới hạn 50 km/h', 'Giới hạn 60 km/h',
  'Giới hạn 70 km/h', 'Giới hạn 80 km/h', 'Hết giới hạn 80 km/h', 'Giới hạn 100 km/h',
  'Giới hạn 120 km/h', 'Cấm vượt', 'Cấm xe tải vượt', 'Ưu tiên tại giao lộ',
  'Đường ưu tiên', 'Nhường đường', 'Dừng (STOP)', 'Cấm phương tiện', 'Cấm xe tải',
  'Cấm đi vào', 'Cảnh báo chung', 'Cua trái', 'Cua phải', 'Hai cua liên tiếp',
  'Đường gồ ghề', 'Đường trơn', 'Hẹp đường bên phải', 'Công trường', 'Đèn tín hiệu',
  'Người đi bộ', 'Trẻ em qua đường', 'Xe đạp qua đường', 'Cẩn thận băng tuyết',
  'Thú hoang qua đường', 'Hết hạn chế tốc độ và vượt', 'Rẽ phải', 'Rẽ trái',
  'Đi thẳng', 'Đi thẳng hoặc rẽ phải', 'Đi thẳng hoặc rẽ trái', 'Đi bên phải',
  'Đi bên trái', 'Vòng xuyến bắt buộc', 'Hết cấm vượt', 'Hết cấm xe tải vượt',
]
const gtsrbLabels = [
  'Speed limit 20', 'Speed limit 30', 'Speed limit 50', 'Speed limit 60', 'Speed limit 70', 'Speed limit 80',
  'End speed limit 80', 'Speed limit 100', 'Speed limit 120', 'No passing', 'No passing for heavy vehicles',
  'Right-of-way at next intersection', 'Priority road', 'Yield', 'Stop', 'No vehicles', 'Heavy vehicles prohibited',
  'No entry', 'General caution', 'Curve left', 'Curve right', 'Double curve', 'Bumpy road', 'Slippery road',
  'Road narrows on right', 'Road work', 'Traffic signals', 'Pedestrians', 'Children crossing', 'Bicycles crossing',
  'Beware of ice or snow', 'Wild animals crossing', 'End speed and passing restrictions', 'Turn right ahead',
  'Turn left ahead', 'Ahead only', 'Ahead or right', 'Ahead or left', 'Keep right', 'Keep left', 'Roundabout mandatory',
  'End no passing', 'End no passing for heavy vehicles',
]

export const className = (key: string) => palette[key]?.[0] ?? key
export const hue = (key: string) => palette[key]?.[1] ?? '#efa4d8'
export const fineName = (key: string) => states[key] ?? key
export const signName = (index: number, original: string) => translatedSigns[index] ?? original
export const percent = (v: number) => (v * 100).toLocaleString('vi', { maximumFractionDigits: 1 }) + '%'
export const timeLabel = (v: number) => v.toFixed(2) + ' s'
export const numberLabel = (v: number) => v.toLocaleString('vi', { maximumFractionDigits: 2 })
export const errorText = (error: unknown) => error instanceof Error ? error.message : 'Có lỗi khi xử lý yêu cầu.'

export function UploadButton({ accept, title, onFile }: { accept: string; title: string; onFile: (file: File) => void }) {
  function changed(e: ChangeEvent<HTMLInputElement>) {
    const file = e.currentTarget.files?.[0]
    if (file) onFile(file)
    e.currentTarget.value = ''
  }
  return <label className="button file-control"><Upload size={16} />{title}
    <input type="file" aria-label={title} accept={accept} onChange={changed} />
  </label>
}

export function ErrorNotice({ message }: { message: string }) {
  return message ? <div role="alert" className="notice error">{message}</div> : null
}

export function Empty({ title, hint }: { title: string; hint?: string }) {
  return <div className="stage-empty"><div className="empty-icon"><ImageIcon size={27}/></div><strong>{title}</strong>
    {hint && <span>{hint}</span>}</div>
}

export function Busy({ children = 'Đang phân tích…' }: { children?: string }) {
  return <span role="status" className="working"><LoaderCircle size={15} />{children}</span>
}

export function JsonPanel({ value, filename = 'trafficperception.json' }: { value: unknown; filename?: string }) {
  const [copied, setCopied] = useState('')
  const raw = JSON.stringify(value, null, 2)
  async function copy() {
    try { await navigator.clipboard.writeText(raw); setCopied('Đã sao chép') }
    catch { setCopied('Không truy cập được clipboard') }
  }
  return <details className="json-panel">
    <summary><Code2 size={16} /> JSON gốc</summary>
    <div className="json-actions"><button className="button compact" onClick={copy}><Copy size={14}/> Sao chép</button>
      <button className="button compact" onClick={() => download(filename, new Blob([raw], { type: 'application/json' }))}><Download size={14}/> Tải JSON</button>
      <small aria-live="polite">{copied}</small></div>
    <pre>{raw}</pre>
  </details>
}

export type Picture = { url: string; width: number; height: number; name: string }
export type BoxRow = { row: Detection; index: number }
export type Selection = { selected: number | null; hovered: number | null; select: (i: number | null) => void; hover: (i: number | null) => void }

export function fineLabel(row: Detection) {
  if (row.classifier_status !== 'known' || !row.classifier_label) return fineName(row.classifier_status)
  return row.coarse_class === 'traffic_sign' ? signName(gtsrbLabels.indexOf(row.classifier_label), row.classifier_label) :
    fineName(row.classifier_label)
}

export function overlayLabel(row: Detection) {
  const target = row.coarse_class === 'traffic_sign' || row.coarse_class === 'traffic_light'
  const detector = 'D ' + percent(row.detector_score)
  if (!target) return className(row.coarse_class) + ' · ' + detector
  const kind = row.coarse_class === 'traffic_sign' ? 'Biển' : 'Đèn'
  const classifier = row.classifier_status === 'known' && row.classifier_score !== null ? ' · C ' + percent(row.classifier_score) : ''
  return kind + ' · ' + fineLabel(row) + ' · ' + detector + classifier
}

function boxColor(row: Detection) {
  if (row.coarse_class === 'traffic_light' && row.classifier_status === 'known') {
    const color = { red: '#ff8a91', yellow: '#ffe074', green: '#81efaf' }[row.classifier_label ?? '']
    if (color) return color
  }
  return hue(row.coarse_class)
}

const font = '600 sizepx "Segoe UI", sans-serif'
type OverlayItem = { row: Detection; index: number; color: string; active: boolean; show: boolean; label: string;
  fullLabel: string; x: number; y: number; width: number; height: number; size: number; stroke: number }

export function fitLabel(fullLabel: string, measure: (text: string) => number, capacity: number) {
  if (measure(fullLabel) <= capacity) return fullLabel
  let end = fullLabel.length
  while (end > 0 && measure(fullLabel.slice(0, end) + '…') > capacity) end--
  return end ? fullLabel.slice(0, end).trimEnd() + '…' : ''
}

function drawOverlay(input: Picture, items: OverlayItem[]) {
  const image = new Image()
  image.onload = () => {
    const canvas = document.createElement('canvas')
    canvas.width = input.width
    canvas.height = input.height
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.drawImage(image, 0, 0, input.width, input.height)
    for (const item of items) {
      const { row, color } = item
      const [x, y, x2, y2] = row.bbox_xyxy_px
      ctx.strokeStyle = color
      ctx.lineWidth = item.stroke
      if (item.active) { ctx.fillStyle = color + '35'; ctx.fillRect(x, y, x2-x, y2-y) }
      ctx.strokeRect(x, y, x2 - x, y2 - y)
    }
    for (const item of items.filter(item => item.show)) {
      ctx.font = font.replace('size', String(item.size))
      ctx.fillStyle = item.color
      ctx.beginPath()
      ctx.roundRect(item.x, item.y, item.width, item.height, item.size * .23)
      ctx.fill()
      ctx.fillStyle = '#15242d'
      ctx.fillText(item.label, item.x + item.size * .38, item.y + item.size)
    }
    canvas.toBlob(blob => { if (blob) download('trafficperception-overlay.png', blob) }, 'image/png')
  }
  image.src = input.url
}

function layoutOverlay(input: Picture, rows: BoxRow[], size: number, selected: number | null | undefined,
  hovered: number | null | undefined, compact: boolean, scores: boolean): OverlayItem[] {
  if (!rows.length) return []
  const context = document.createElement('canvas').getContext('2d')
  if (context) context.font = font.replace('size', String(size))
  const measure = (text: string) => context?.measureText(text).width ?? text.length * size
  const height = Math.min(input.height, size * 1.4)
  const items = rows.map(({ row, index }) => {
    const [x, y] = row.bbox_xyxy_px
    const active = selected === index || hovered === index
    const fullLabel = overlayLabel(row)
    const capacity = Math.min(input.width * .72, 36 * size)
    const short = row.coarse_class === 'traffic_sign' ? fineLabel(row) :
      row.coarse_class === 'traffic_light' ? 'Đèn · ' + fineLabel(row) : className(row.coarse_class)
    const visible = scores ? fullLabel : short + (row.track_id ? ' · #' + row.track_id : '')
    const label = fitLabel(visible, measure, capacity - size * .76)
    const width = Math.min(input.width, measure(label) + size * .76)
    return { row, index, active, color: boxColor(row), label, fullLabel, size, height, width,
      show: !!label && (active || rows.length <= 8),
      x: Math.max(0, Math.min(x, input.width - width)),
      y: Math.max(0, Math.min(y >= height ? y - height : y, input.height - height)),
      stroke: (active ? 3 : 1.5) * size / 12 }
  })
  if (compact) {
    const placed: OverlayItem[] = []
    for (const item of [...items].sort((a, b) => Number(b.active) - Number(a.active))) {
      if (!item.show) continue
      const anchor = item.y
      const fits = [0, -1, 1, -2, 2, -3, 3].map(offset =>
        Math.max(0, Math.min(anchor + offset * (height + 2), input.height - height)))
      const y = fits.find(top => placed.every(other =>
        item.x + item.width + 2 <= other.x || other.x + other.width + 2 <= item.x ||
        top + height + 1 <= other.y || other.y + other.height + 1 <= top))
      if (y === undefined) item.show = false
      else {
        item.y = y
        placed.push(item)
      }
    }
  }
  return items
}

export function PictureStage({ input, rows = [], selection, canExport = false, onDrop, placeholder, overlayEnabled = true,
  compactLabels = true, title = 'Khung quan sát' }: {
  input: Picture | null; rows?: BoxRow[]; selection?: Selection; canExport?: boolean
  onDrop?: (file: File) => void; placeholder?: string; overlayEnabled?: boolean; title?: string; compactLabels?: boolean
}) {
  const viewport = useRef<HTMLDivElement>(null)
  const dragOrigin = useRef<{ x: number; y: number; baseX: number; baseY: number } | null>(null)
  const [size, setSize] = useState({ w: 0, h: 0 })
  const [zoom, setZoom] = useState(1)
  const [pan, setPan] = useState({ x: 0, y: 0 })
  const [boxes, setBoxes] = useState(true)
  const [scores, setScores] = useState(false)
  useEffect(() => {
    const node = viewport.current
    if (!node) return
    const observer = new ResizeObserver(([entry]) => setSize({ w: entry.contentRect.width, h: entry.contentRect.height }))
    observer.observe(node)
    return () => observer.disconnect()
  }, [])
  const fit = input && fitRect(input.width, input.height, size.w, size.h, zoom)
  const textSize = input && fit && fit.width > 0 ? 12 * input.width / fit.width : 12
  const selected = selection?.selected, hovered = selection?.hovered
  const items = useMemo(() => input && boxes ? layoutOverlay(input, rows, textSize, selected, hovered, compactLabels, scores) : [],
    [input, boxes, rows, textSize, selected, hovered, compactLabels, scores])
  function startPan(event: ReactPointer) {
    if (zoom <= 1 || (event.target as Element).closest('[data-box]')) return
    event.currentTarget.setPointerCapture(event.pointerId)
    dragOrigin.current = { x: event.clientX, y: event.clientY, baseX: pan.x, baseY: pan.y }
  }
  function movePan(event: ReactPointer) {
    const origin = dragOrigin.current
    if (!origin || !fit) return
    const x = Math.max(0, (fit.width - size.w) / 2)
    const y = Math.max(0, (fit.height - size.h) / 2)
    setPan({ x: Math.min(x, Math.max(-x, origin.baseX + event.clientX - origin.x)),
      y: Math.min(y, Math.max(-y, origin.baseY + event.clientY - origin.y)) })
  }
  function setScale(next: number) {
    setZoom(Math.min(4, Math.max(1, next)))
    setPan({ x: 0, y: 0 })
  }
  return <div className="viewer">
    <div className="viewer-toolbar">
      <span><Crosshair size={15} /> {title}</span>
      <div className="viewer-actions">
        {!!rows.length && overlayEnabled && <label className="score-toggle"><input type="checkbox"
          checked={scores} disabled={!boxes} onChange={event => setScores(event.target.checked)}/> Điểm dự đoán</label>}
        {input && canExport && <button aria-label={boxes ? 'Tải ảnh có bounding box' : 'Tải ảnh không có bounding box'}
          title="Tải PNG theo bộ lọc và lớp overlay đang hiển thị" onClick={() => drawOverlay(input, items)} className="icon-button"><Download size={16} /></button>}
        <button className="icon-button" aria-label="Thu nhỏ" title="Thu nhỏ" disabled={!input || zoom <= 1} onClick={() => setScale(zoom / 1.25)}><Minus size={16}/></button>
        <span className="zoom-value">{Math.round(zoom*100)}%</span>
        <button className="icon-button" aria-label="Phóng to" title="Phóng to" disabled={!input || zoom >= 4} onClick={() => setScale(zoom * 1.25)}><Plus size={16}/></button>
        <button className="icon-button" aria-label="Vừa khung" title="Vừa khung" disabled={!input} onClick={() => setScale(1)}><Expand size={16}/></button>
        {overlayEnabled && <button className="icon-button" aria-label={boxes ? 'Ẩn bounding box' : 'Hiện bounding box'} title={boxes ? 'Ẩn bounding box' : 'Hiện bounding box'}
          aria-pressed={boxes} onClick={() => setBoxes(!boxes)}>{boxes ? <Eye size={16}/> : <EyeOff size={16}/>}</button>}
      </div>
    </div>
    <div className={'viewport' + (zoom > 1 ? ' pannable' : '')} ref={viewport}
      onPointerDown={startPan} onPointerMove={movePan} onPointerCancel={() => { dragOrigin.current = null }}
      onPointerUp={() => { dragOrigin.current = null }}
      onDragOver={e => { if (onDrop) e.preventDefault() }} onDrop={e => {
        if (onDrop) { e.preventDefault(); const file = e.dataTransfer.files[0]; if (file) onDrop(file) }
      }}>
      {!input && <Empty title={placeholder ?? 'Chưa chọn ảnh'} hint={onDrop ? 'Kéo thả ảnh vào đây hoặc chọn một ảnh mẫu.' : undefined}/>}
      {input && fit && <div className="image-plane" data-testid="image-plane"
        style={{ left: fit.x + pan.x, top: fit.y + pan.y, width: fit.width, height: fit.height }}>
        <img src={input.url} alt={input.name} draggable={false} />
        {boxes && rows.length > 0 && <svg className="overlay" viewBox={'0 0 ' + input.width + ' ' + input.height}
          preserveAspectRatio="none" aria-label="Các hộp phát hiện">
          {items.map(({ row, index, active, color, fullLabel }) => {
            const [x, y, x2, y2] = row.bbox_xyxy_px
            return <g data-box={index} tabIndex={0} role="button" aria-label={fullLabel} key={index}
              onClick={e => { e.stopPropagation(); selection?.select(index) }}
              onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); selection?.select(index) } }}
              onPointerEnter={() => selection?.hover(index)} onPointerLeave={() => selection?.hover(null)}>
              <title>{fullLabel}</title>
              <rect className="detection-outline" x={x} y={y} width={x2 - x} height={y2 - y} stroke={color}
                fill={active ? color + '35' : 'transparent'} strokeWidth={active ? 3 : 1.5} vectorEffect="non-scaling-stroke"/>
            </g>
          })}
          {items.filter(item => item.show).map(item => <g key={item.index} aria-hidden="true">
            <rect x={item.x} y={item.y} width={item.width} height={item.height} rx={item.size*.23} fill={item.color}/>
            <text x={item.x+item.size*.38} y={item.y+item.size} fontSize={item.size} fill="#15242d">{item.label}</text>
          </g>)}
        </svg>}
      </div>}
    </div>
    <div className="viewer-foot"><span><FileImage size={14}/>{input?.name ?? 'Chưa có nguồn'}</span>
      {input && <span>{input.width} × {input.height} px</span>}</div>
  </div>
}

function Roi({ input, row }: { input: Picture; row: Detection }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const target = canvas.current
    if (!target) return
    const image = new Image()
    const [x, y, x2, y2] = row.bbox_xyxy_px
    const width = x2 - x, height = y2 - y
    const factor = Math.min(180 / width, 90 / height)
    target.width = Math.max(1, Math.round(width * factor))
    target.height = Math.max(1, Math.round(height * factor))
    image.onload = () => target.getContext('2d')?.drawImage(image, x, y, width, height, 0, 0, target.width, target.height)
    image.src = input.url
    return () => { image.onload = null }
  }, [input, row])
  return <div className="roi"><canvas ref={canvas} aria-label="Ảnh ROI cắt theo tọa độ API"/></div>
}

export function Inspector({ result, frame, rows, selection, origin, historical, children }: {
  result: Scene | null; frame: Picture | null; rows: BoxRow[]; selection: Selection; origin?: Provenance; historical?: boolean
  children?: React.ReactNode
}) {
  const active = result && selection.selected !== null ? result.detections[selection.selected] : undefined
  const temporal = active && result?.temporal?.find(t => t.track_id === active.track_id)
  const categories = [...new Set(result?.detections.map(row => row.coarse_class))]
  return <aside className="inspector" aria-label="Inspector đối tượng">
    <div className="inspector-title"><div><span className="overline">INSPECTOR</span><h2>Đối tượng</h2></div>
      <span className="pill count">{result ? rows.length + ' / ' + result.detections.length : '–'}</span></div>
    {children}
    {!result && <div className="inspector-empty"><Focus size={28}/><strong>Chưa có kết quả</strong><p>Kết quả nhận dạng và ROI xuất hiện sau khi phân tích.</p></div>}
    {result && <>
      <div className="scene-meta"><span title={result.model_versions.join(' · ')}>{origin?.profile ?? 'API'}{historical && ' · phiên trước'}</span>
        <span>{numberLabel(result.latency_ms)} ms</span></div>
      {categories.length > 0 && <div className="class-legend">{categories.map(category =>
        <span key={category}><i style={{ backgroundColor: hue(category) }}/>{className(category)}{' '}
          {result.detections.filter(r => r.coarse_class === category).length}</span>)}</div>}
      <div className="object-list" aria-label="Danh sách đối tượng">
        {rows.length === 0 && <p className="muted">{result.detections.length ? 'Bộ lọc không còn đối tượng hiển thị.' : 'API không phát hiện đối tượng trong ảnh này.'}</p>}
        {rows.map(({ row, index }) => <button key={index} type="button" className={'object-row' +
          (selection.selected === index ? ' chosen' : '') + (selection.hovered === index ? ' hovered' : '')}
          aria-pressed={selection.selected === index} onClick={() => selection.select(index)}
          onPointerEnter={() => selection.hover(index)} onPointerLeave={() => selection.hover(null)}>
          <i style={{ backgroundColor: boxColor(row) }}/><span><b>{className(row.coarse_class)}</b>
            <small>{row.coarse_class === 'traffic_sign' || row.coarse_class === 'traffic_light' ? fineLabel(row) :
              row.track_id ? 'Track ' + row.track_id : fineName(row.classifier_status)}</small></span>
          <strong>{percent(row.detector_score)}</strong>
        </button>)}
      </div>
      {active && frame && <section className="object-detail"><h3><MapPin size={14}/> ROI đã chọn <small>{active.track_id && 'Track ' + active.track_id}</small></h3>
        {(active.coarse_class === 'traffic_sign' || active.coarse_class === 'traffic_light') && <p className="fine-outcome">{fineLabel(active)}</p>}
        <Roi input={frame} row={active}/>
        <dl><dt>Bounding box</dt><dd>[{active.bbox_xyxy_px.join(', ')}]</dd>
          <dt>Điểm detector (D)</dt><dd>{percent(active.detector_score)}</dd>
          <dt>Điểm classifier (C)</dt><dd>{active.classifier_score === null ? '—' : percent(active.classifier_score)}</dd>
          {temporal && <><dt>Qua các frame</dt><dd>{temporal.label ? fineName(temporal.label) : fineName(temporal.status)}
            {!temporal.observed && ' · từ frame trước'}</dd></>}
          <dt>Model</dt><dd>{active.model_id}</dd>
        </dl><p className="provenance">D chấm phát hiện vùng ảnh. C chấm nhãn của vùng đã phát hiện.</p></section>}
      <JsonPanel value={result}/>
    </>}
  </aside>
}

export function SampleGallery({ samples, choose, active }: { samples: Sample[]; choose: (item: Sample) => void; active?: string }) {
  const [query, setQuery] = useState('')
  const [group, setGroup] = useState('')
  const tags = [...new Set(samples.flatMap(item => item.tags ?? []))]
  const selected = tags.includes(group) ? group : ''
  const display = samples.filter(item => (!selected || item.tags?.includes(selected)) &&
    [item.name, ...(item.tags ?? [])].join(' ').toLocaleLowerCase('vi').includes(query.trim().toLocaleLowerCase('vi')))
  if (!samples.length) return null
  return <div className="sample-library">
    {samples.length > 4 && <div className="sample-filter">
      <label>Tìm <input type="search" value={query} onChange={event => setQuery(event.target.value)} placeholder="Tên hoặc nhóm mẫu"/></label>
      {!!tags.length && <label>Nhóm <select value={selected} onChange={event => setGroup(event.target.value)}>
        <option value="">Tất cả</option>{tags.map(tag => <option key={tag}>{tag}</option>)}</select></label>}
      <output>{display.length} / {samples.length} mẫu</output></div>}
    <div className="sample-gallery" aria-label="Thư viện mẫu">
      {display.map(item => <button type="button" key={item.id} aria-pressed={item.id === active}
        className={'sample' + (item.id === active ? ' sample-active' : '')} onClick={() => choose(item)}
        title={[item.source, item.license].filter(Boolean).join(' · ')}>
        {(item.thumbnail || item.kind !== 'video') && <img src={item.thumbnail ?? item.url} alt="" loading="lazy"/>}
        <span>{item.name}</span>
      </button>)}
      {!display.length && <p>Không có mẫu phù hợp.</p>}
    </div>
  </div>
}
