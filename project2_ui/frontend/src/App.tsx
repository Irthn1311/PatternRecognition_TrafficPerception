import { Activity, ArrowDown, ArrowRight, ArrowUpRight, BookOpen, Boxes, ChartNoAxesCombined, Code2, Film,
  FlaskConical, ImageIcon, Layers3, LayoutGrid, Network, ScanLine, TrafficCone } from 'lucide-react'
import { useEffect, useState } from 'react'
import { ApiError, ContractError, checkHealth, getRegistry, getSamples, type Reachability, type Registry, type Sample } from './api'
import { ClassificationLab, ImageLab } from './ImageLabs'
import { Research } from './Research'
import { VideoLab } from './VideoLab'
import { LiveSimulation } from './LiveSimulation'

const liveSimulationEnabled = import.meta.env.VITE_ENABLE_LIVE_SIMULATION !== 'false'

const sections = [
  { id: 'overview', label: 'Tổng quan', crumb: 'Overview', icon: LayoutGrid, title: 'Recognition Studio',
    desc: 'Không gian thực hành nhận dạng giao thông từ ảnh và video.' },
  { id: 'classification', label: 'Phân loại', crumb: 'Classification Lab', icon: FlaskConical, title: 'Classification Lab',
    desc: 'Phân loại biển báo và trạng thái đèn từ ảnh crop bằng model của nhóm.' },
  { id: 'image', label: 'Ảnh toàn cảnh', crumb: 'Image Lab', icon: ImageIcon, title: 'Image Lab',
    desc: 'Phát hiện đối tượng trong ảnh và kiểm tra từng vùng nhận dạng.' },
  { id: 'video', label: 'Video', crumb: 'Video Lab', icon: Film, title: 'Video Lab',
    desc: 'Lấy mẫu theo thời gian nguồn, phân tích tuần tự và kiểm tra track theo phiên.' },
  { id: 'simulation', label: 'Mô phỏng', crumb: 'Simulation Lab', icon: Boxes, title: 'Simulation Lab',
    desc: liveSimulationEnabled ? 'Quan sát MetaDrive trực tiếp hoặc phân tích bản ghi RGB qua cùng REST API.'
      : 'Phân tích bản ghi RGB từ mô phỏng MetaDrive.' },
  { id: 'research', label: 'Nghiên cứu & Model', crumb: 'Research & Models', icon: ChartNoAxesCombined, title: 'Research & Models',
    desc: 'Đối chiếu thực nghiệm đã công bố và kiểm tra các model đang chạy.' },
] as const

type Route = typeof sections[number]['id']
const routeFromHash = (): Route => {
  const page = window.location.hash.slice(1)
  return sections.find(e => e.id === page)?.id ?? 'overview'
}

function mark(registry: Registry | null, connection: Reachability) {
  if (connection === 'offline') return { tone: 'offline', text: 'API ngoại tuyến' }
  if (connection === 'contract') return { tone: 'offline', text: 'Registry sai hợp đồng' }
  if (connection === 'error') return { tone: 'offline', text: 'API trả lỗi' }
  if (connection === 'checking' || !registry) return { tone: 'waiting', text: 'Đang kiểm tra API' }
  const count = [registry.sign, registry.light, registry.full_frame].filter(model => model.status === 'ready').length
  if (!count) return { tone: 'waiting', text: 'Model chưa sẵn sàng' }
  if (count !== 3) return { tone: 'waiting', text: 'Model sẵn sàng một phần' }
  return { tone: 'ready', text: 'API sẵn sàng' }
}

function Overview({ registry, samples, openJourney }: {
  registry: Registry | null; samples: Sample[]; openJourney: () => void
}) {
  const street = samples.find(item => item.id.startsWith('scene-j01')) ?? samples.find(item => item.id === 'street')
  const production = street?.id !== 'street'
  return <>
    <section className="overview-banner">
      <div className="banner-copy"><span className="overline">ĐỒ ÁN NHẬN DIỆN MẪU · SGU</span>
        <h2>Nhận dạng<br/>giao thông</h2>
        <p>Quan sát biển báo, đèn tín hiệu và phương tiện qua mô hình do nhóm huấn luyện. Đối chiếu từng khung hình với vùng nhận dạng và JSON gốc.</p>
        <div className="banner-actions"><a href="#image" className="button primary"><ScanLine size={17}/> Trải nghiệm nhận dạng <ArrowRight size={16}/></a>
          <a href="#simulation" className="button banner-link" onClick={openJourney}>Hành trình giao thông <ArrowUpRight size={15}/></a></div>
      </div>
      <figure className="banner-media">
        {street ? <img src={street.url} alt={production ? 'Khung RGB thật từ tuyến hai giao lộ' : 'Cảnh đường phố từ COCO development'}/> :
          <div className="banner-placeholder"><ScanLine size={72}/></div>}
        <span className="camera-corner tl"/><span className="camera-corner tr"/>
        <span className="camera-corner bl"/><span className="camera-corner br"/>
        {street && <figcaption><ImageIcon size={14}/> {production ? 'MetaDrive · camera RGB · tuyến hai giao lộ' : 'COCO · ảnh đầu vào mẫu'}</figcaption>}
      </figure>
    </section>
    <div className="overview-lower">
      <section className="panel flow-section"><div className="section-heading"><Network size={19}/><h2>Ba project, một luồng xử lý</h2></div>
        <div className="flow-grid">
          <a href="#research"><Layers3 size={20}/><div><small>PROJECT 3</small><strong>Mô hình &amp; notebook</strong><span>Huấn luyện, so sánh, chọn checkpoint</span></div></a>
          <a href="/docs" target="_blank" rel="noreferrer"><Code2 size={20}/><div><small>PROJECT 1</small><strong>Python REST API</strong><span>Ảnh hoặc frame → JSON thật</span></div></a>
          <a href="#image"><LayoutGrid size={20}/><div><small>PROJECT 2</small><strong>Recognition Studio</strong><span>Xem box, ROI, track và xuất kết quả</span></div></a>
        </div>
      </section>
      <section className="panel overview-model"><div className="section-heading"><Activity size={19}/><h2>Runtime</h2></div>
        <dl><dt>Profile</dt><dd>{registry?.full_frame.profile ?? '—'}</dd>
          <dt>Thiết bị</dt><dd>{registry?.full_frame.device?.toUpperCase() ?? '—'}</dd>
          <dt>Độ chính xác số</dt><dd>{registry?.full_frame.precision ?? '—'}</dd>
          <dt>Nhóm đối tượng</dt><dd>{registry?.full_frame.available_categories.length ?? '—'}</dd></dl>
      </section>
    </div>
  </>
}

export function App() {
  const [simulationMode, setSimulationMode] = useState<'recorded' | 'live'>('recorded')
  const [journey, setJourney] = useState(false)
  const [route, setRoute] = useState(routeFromHash)
  const [registry, setRegistry] = useState<Registry | null>(null)
  const [connection, setConnection] = useState<Reachability>('checking')
  const [retry, setRetry] = useState(0)
  const [samples, setSamples] = useState<Sample[]>([])
  useEffect(() => {
    const change = () => setRoute(routeFromHash())
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])
  useEffect(() => {
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function poll() {
      try {
        const value = await getRegistry(controller.signal)
        if (controller.signal.aborted) return
        setRegistry(value); setConnection('online')
      } catch (error) {
        if (controller.signal.aborted) return
        const state = error instanceof ContractError ? 'contract' :
          error instanceof ApiError && error.code === 0 ? 'offline' :
          await checkHealth(controller.signal) ? 'error' : 'offline'
        if (!controller.signal.aborted) setConnection(state)
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(poll, 3000)
      }
    }
    void poll()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [retry])
  useEffect(() => {
    if (connection !== 'online') return
    const controller = new AbortController()
    void getSamples(controller.signal).then(setSamples).catch(() => undefined)
    return () => controller.abort()
  }, [connection, registry?.instance_id])
  const current = sections.find(s => s.id === route)!
  const status = mark(registry, connection)
  const stale = connection !== 'online' && registry
  return <div className="shell">
    <aside className="sidebar">
      <a className="brand" href="#overview">
        <span className="brand-symbol"><ScanLine size={23}/></span>
        <span>TrafficPerception<small>RECOGNITION STUDIO</small></span>
      </a>
      <div className="nav-group">KHÔNG GIAN LÀM VIỆC</div>
      <nav aria-label="Điều hướng chính">{sections.map(({ id, icon: Icon, label }) =>
        <a href={'#' + id} key={id} aria-current={route === id ? 'page' : undefined} title={label}>
          <Icon size={18}/><span>{label}</span></a>)}</nav>
      <div className="sidebar-foot"><a href="/docs" target="_blank" rel="noreferrer" title="API Swagger">
        <BookOpen size={17}/><span>Tài liệu API</span><ArrowUpRight size={14}/></a>
        <div><TrafficCone size={15}/><span>TrafficPerception · SGU</span></div>
      </div>
    </aside>
    <div className="app-content">
      <header className="topbar"><div className="breadcrumb"><span>Workspace</span><ArrowDown size={12}/><strong>{current.crumb}</strong></div>
        <div className="runtime-pills"><span className={'status-pill ' + status.tone} role="status"><i/>{status.text}</span>
          {registry?.full_frame.profile && <span className="pill profile-pill">{registry.full_frame.profile}{registry.full_frame.device && ' · ' + registry.full_frame.device.toUpperCase()}{stale && ' · lần trước'}</span>}</div>
      </header>
      <main>
        <header className="page-title"><h1>{current.title}</h1><p>{current.desc}</p></header>
        {status.tone === 'offline' && <div className="notice connection-notice" role="status">
          <span>{status.text}. Studio giữ dữ liệu đã mở và tạm ngừng gửi yêu cầu mới.</span>
          <button className="button compact" onClick={() => setRetry(value => value + 1)}>Kết nối lại</button>
        </div>}
        <div key={route}>
          {route === 'overview' && <Overview registry={registry} samples={samples}
            openJourney={() => {
              if (liveSimulationEnabled) { setJourney(true); setSimulationMode('live') }
            }}/>}
          {route === 'classification' && <ClassificationLab registry={registry} connection={connection} samples={samples}/>}
          {route === 'image' && <ImageLab registry={registry} connection={connection} samples={samples}/>}
          {route === 'video' && <VideoLab simulation={false} registry={registry} connection={connection} samples={samples}/>}
          {route === 'simulation' && <>
            {liveSimulationEnabled && <div className="sim-mode" role="group" aria-label="Nguồn mô phỏng">
              <button className="button compact" aria-pressed={simulationMode === 'live'} onClick={() => setSimulationMode('live')}>MetaDrive trực tiếp</button>
              <button className="button compact" aria-pressed={simulationMode === 'recorded'} onClick={() => setSimulationMode('recorded')}>Bản ghi RGB</button>
            </div>}
            {liveSimulationEnabled && simulationMode === 'live' ? <LiveSimulation journey={journey}/> :
              <VideoLab simulation registry={registry} connection={connection} samples={samples}/>}
          </>}
          {route === 'research' && <Research registry={registry} connection={connection}/>}
        </div>
      </main>
    </div>
  </div>
}
