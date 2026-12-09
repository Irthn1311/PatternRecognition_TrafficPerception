import { Code2, Copy, Crosshair, Download, Expand, Eye, EyeOff, FileImage, Focus, ImageIcon, LoaderCircle, MapPin, Plus, Minus, Upload } from 'lucide-react'
import { useEffect, useRef, useState, type ChangeEvent, type PointerEvent as ReactPointer } from 'react'
import { type Detection, type Sample, type Scene } from './api'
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

function drawOverlay(input: Picture, rows: BoxRow[]) {
  const image = new Image()
  image.onload = () => {
    const canvas = document.createElement('canvas')
    canvas.width = input.width
    canvas.height = input.height
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.drawImage(image, 0, 0, input.width, input.height)
    ctx.lineWidth = 2
    ctx.font = '14px Segoe UI'
    for (const { row } of rows) {
      const [x, y, x2, y2] = row.bbox_xyxy_px
      const title = row.classifier_label ? fineName(row.classifier_label) : className(row.coarse_class)
      ctx.strokeStyle = ctx.fillStyle = hue(row.coarse_class)
      ctx.strokeRect(x, y, x2 - x, y2 - y)
      ctx.fillRect(x, Math.max(0, y - 20), ctx.measureText(title).width + 10, 19)
      ctx.fillStyle = '#111c23'
      ctx.fillText(title, x + 5, Math.max(0, y - 20) + 14)
    }
    canvas.toBlob(blob => { if (blob) download('trafficperception-overlay.png', blob) }, 'image/png')
  }
  image.src = input.url
}

export function PictureStage({ input, rows = [], selection, canExport = false, onDrop, placeholder, overlayEnabled = true }: {
  input: Picture | null; rows?: BoxRow[]; selection?: Selection; canExport?: boolean
  onDrop?: (file: File) => void; placeholder?: string; overlayEnabled?: boolean
}) {
  const viewport = useRef<HTMLDivElement>(null)
  const dragOrigin = useRef<{ x: number; y: number; baseX: number; baseY: number } | null>(null)
  const [size, setSize] = useState({ w: 0, h: 0 })
  const [zoom, setZoom] = useState(1)
  const [pan, setPan] = useState({ x: 0, y: 0 })
  const [boxes, setBoxes] = useState(true)
  useEffect(() => {
    const node = viewport.current
    if (!node) return
    const observer = new ResizeObserver(([entry]) => setSize({ w: entry.contentRect.width, h: entry.contentRect.height }))
    observer.observe(node)
    return () => observer.disconnect()
  }, [])
  const fit = input && fitRect(input.width, input.height, size.w, size.h, zoom)
  const textSize = input && fit && fit.width > 0 ? 12 * input.width / fit.width : 12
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
      <span><Crosshair size={15} /> Khung quan sát</span>
      <div className="viewer-actions">
        {input && canExport && <button aria-label="Tải ảnh có bounding box" title="Tải ảnh có bounding box" onClick={() => drawOverlay(input, rows)} className="icon-button"><Download size={16} /></button>}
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
          {rows.map(({ row, index }) => {
            const [x, y, x2, y2] = row.bbox_xyxy_px
            const active = selection?.selected === index || selection?.hovered === index
            const title = className(row.coarse_class) + ' ' + percent(row.detector_score)
            const tagWidth = Math.min(input.width, title.length * textSize * .57 + textSize)
            const xx = Math.min(x, input.width - tagWidth)
            const yy = y > textSize * 1.6 ? y - textSize * 1.45 : y
            return <g data-box={index} tabIndex={0} role="button" aria-label={title} key={index}
              onClick={e => { e.stopPropagation(); selection?.select(index) }}
              onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); selection?.select(index) } }}
              onPointerEnter={() => selection?.hover(index)} onPointerLeave={() => selection?.hover(null)}>
              <rect className="detection-outline" x={x} y={y} width={x2 - x} height={y2 - y} stroke={hue(row.coarse_class)}
                fill={active ? hue(row.coarse_class) + '35' : 'transparent'} strokeWidth={active ? 3 : 1.5} vectorEffect="non-scaling-stroke"/>
              {(active || rows.length <= 15) && <>
                <rect x={xx} y={yy} width={tagWidth} height={textSize*1.39} rx={textSize*.23} fill={hue(row.coarse_class)} />
                <text x={xx+textSize*.38} y={yy+textSize} fontSize={textSize} fill="#15242d">{title}</text>
              </>}
            </g>
          })}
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

export function Inspector({ result, frame, rows, selection, profile, children }: {
  result: Scene | null; frame: Picture | null; rows: BoxRow[]; selection: Selection; profile?: string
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
      <div className="scene-meta"><span>{profile ?? 'API'}</span><span>{numberLabel(result.latency_ms)} ms</span></div>
      {categories.length > 0 && <div className="class-legend">{categories.map(category =>
        <span key={category}><i style={{ backgroundColor: hue(category) }}/>{className(category)}{' '}
          {result.detections.filter(r => r.coarse_class === category).length}</span>)}</div>}
      <div className="object-list" aria-label="Danh sách đối tượng">
        {rows.length === 0 && <p className="muted">{result.detections.length ? 'Bộ lọc không còn đối tượng hiển thị.' : 'API không phát hiện đối tượng trong ảnh này.'}</p>}
        {rows.map(({ row, index }) => <button key={index} type="button" className={'object-row' +
          (selection.selected === index ? ' chosen' : '') + (selection.hovered === index ? ' hovered' : '')}
          aria-pressed={selection.selected === index} onClick={() => selection.select(index)}
          onPointerEnter={() => selection.hover(index)} onPointerLeave={() => selection.hover(null)}>
          <i style={{ backgroundColor: hue(row.coarse_class) }}/><span><b>{className(row.coarse_class)}</b>
            <small>{row.classifier_label ? fineName(row.classifier_label) : row.track_id ? 'Track ' + row.track_id : fineName(row.classifier_status)}</small></span>
          <strong>{percent(row.detector_score)}</strong>
        </button>)}
      </div>
      {active && frame && <section className="object-detail"><h3><MapPin size={14}/> ROI đã chọn</h3>
        <Roi input={frame} row={active}/>
        <dl><dt>Bounding box</dt><dd>[{active.bbox_xyxy_px.join(', ')}]</dd>
          <dt>Detector</dt><dd>{percent(active.detector_score)}</dd>
          <dt>Phân loại</dt><dd>{active.classifier_label ? fineName(active.classifier_label) : fineName(active.classifier_status)}</dd>
          <dt>Điểm phân loại</dt><dd>{active.classifier_score === null ? '—' : percent(active.classifier_score)}</dd>
          {temporal && <><dt>Temporal</dt><dd>{temporal.label ? fineName(temporal.label) : fineName(temporal.status)}</dd></>}
          <dt>Model</dt><dd>{active.model_id}</dd>
        </dl></section>}
      <JsonPanel value={result}/>
    </>}
  </aside>
}

export function SampleGallery({ samples, choose, active }: { samples: Sample[]; choose: (item: Sample) => void; active?: string }) {
  return <div className="sample-gallery" aria-label="Ảnh mẫu local">
    {samples.map(({ id, name, source, url, kind }) => <button key={id} className={'sample' + (id === active ? ' sample-active' : '')}
      onClick={() => choose({ id, name, source, url, kind })} title={source}>
      <img src={url} alt="" loading="lazy"/><span>{name}</span>
    </button>)}
  </div>
}
