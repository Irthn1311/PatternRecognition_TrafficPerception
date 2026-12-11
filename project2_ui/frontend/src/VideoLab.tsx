import { ChevronLeft, ChevronRight, Download, Film, Pause, Play, RotateCcw, ScanLine, Square } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { analyzeFrame, ApiError, provenance, ready, runtimeKey,
  type Provenance, type Runtime, type Sample, type Scene, type SourceFrame } from './api'
import { Busy, Empty, ErrorNotice, errorText, Inspector, PictureStage, SampleGallery, timeLabel, UploadButton, type Picture } from './Panels'
import { capture, download, RequestGate, sampleTimes, seek } from './media'
import { MAX_REPLAY_BYTES, fitsReplay, type Segment } from './replay'

type Clip = { url: string; title: string; local: boolean; origin: string }
type Progress = 'idle' | 'running' | 'paused' | 'interrupted' | 'finished' | 'cancelled' | 'failed' | 'limit' | 'ended'
type Entry = {
  sample_index: number; requested_timestamp_s: number; source_timestamp_s: number
  response: Scene; snapshot: Blob; segment_index: number
}
type Job = {
  times: number[]; entries: Entry[]; segments: Segment[]; segment: Segment | null; reason: string
  wallSeconds: number; clip: string; source: string; sourceSize: [number, number]; bytes: number; origin: Provenance
}

const progressLabels: Record<Progress, string> = {
  idle: 'Chưa bắt đầu', running: 'Đang xử lý', paused: 'Đã tạm dừng', interrupted: 'Cần phiên theo dõi mới',
  finished: 'Đã hoàn tất', cancelled: 'Đã hủy', failed: 'Đã dừng do lỗi', limit: 'Đã đạt giới hạn bộ nhớ',
  ended: 'Phiên API đã đổi',
}

function newEpisodeId() {
  // randomUUID is only available on secure origins. The API also accepts a random hex ID.
  return crypto.randomUUID?.() ?? Array.from(crypto.getRandomValues(new Uint8Array(16)),
    byte => byte.toString(16).padStart(2, '0')).join('')
}

function useSnapshot(entry: Entry | undefined): Picture | null {
  const [preview, setPreview] = useState<{ entry: Entry; picture: Picture } | null>(null)
  useEffect(() => {
    const url = entry ? URL.createObjectURL(entry.snapshot) : null
    let disposed = false
    queueMicrotask(() => {
      if (!disposed) setPreview(entry && url ? { entry, picture: { url, width: entry.response.width, height: entry.response.height,
        name: 'Frame ' + entry.sample_index + ' · ' + timeLabel(entry.source_timestamp_s) } } : null)
    })
    return () => { disposed = true; if (url) URL.revokeObjectURL(url) }
  }, [entry])
  return preview && preview.entry === entry ? preview.picture : null
}

export function VideoLab({ simulation, registry, connection, samples }: Runtime & { simulation: boolean; samples: Sample[] }) {
  const [clip, setClip] = useState<Clip | null>(null)
  const [duration, setDuration] = useState(0)
  const [position, setPosition] = useState(0)
  const [mediaReady, setMediaReady] = useState(false)
  const [end, setEnd] = useState(0)
  const [step, setStep] = useState(.25)
  const [inputSize, setInputSize] = useState<[number, number] | null>(null)
  const [status, setStatus] = useState<Progress>('idle')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [view, setView] = useState<'source' | 'result'>('source')
  const [playing, setPlaying] = useState(false)
  const [replaying, setReplaying] = useState(false)
  const [entries, setEntries] = useState<Entry[]>([])
  const [origin, setOrigin] = useState<Provenance>()
  const [reviewIndex, setReviewIndex] = useState<number | null>(null)
  const [seeking, setSeeking] = useState(false)
  const [selected, select] = useState<number | null>(null)
  const [hovered, hover] = useState<number | null>(null)
  const [tally, setTally] = useState({ done: 0, total: 0, speed: 0, bytes: 0 })
  const player = useRef<HTMLVideoElement>(null)
  const gate = useRef(new RequestGate()).current
  const pauseRequested = useRef(false)
  const locked = useRef(false)
  const job = useRef<Job | null>(null)
  const online = ready({ registry, connection }, 'full_frame')
  const key = runtimeKey(registry, 'full_frame')
  const live = useRef({ key, online })
  const oldResult = !!origin && JSON.stringify(origin) !== key
  const index = reviewIndex ?? entries.length - 1
  const entry = entries[index]
  const frame = useSnapshot(view === 'result' ? entry : undefined)
  const scene = frame ? entry.response : null

  useEffect(() => () => gate.cancel(), [gate])
  useEffect(() => () => { if (clip?.local) URL.revokeObjectURL(clip.url) }, [clip])
  useEffect(() => {
    live.current = { key, online }
    const active = job.current
    if (!active || !key || JSON.stringify(active.origin) === key) return
    gate.cancel()
    active.segment = null
    active.reason = 'instance_changed'
    const timer = setTimeout(() => {
      if (job.current === active) { setStatus('ended'); setError('API hoặc model đã đổi. Có thể xem và xuất kết quả cũ hoặc bắt đầu lượt mới.') }
    }, 0)
    return () => clearTimeout(timer)
  }, [gate, key, online])

  useEffect(() => {
    if (!replaying || view !== 'result' || index < 0) return
    const current = entries[index], next = entries[index + 1]
    const delay = next ? Math.max(40, (next.requested_timestamp_s - current.requested_timestamp_s) * 1000) : 0
    const timer = setTimeout(() => {
      if (next) { setReviewIndex(index + 1); select(null); hover(null) }
      else setReplaying(false)
    }, delay)
    return () => clearTimeout(timer)
  }, [entries, index, replaying, view])

  function choose(next: Clip | null) {
    player.current?.pause()
    gate.cancel()
    job.current = null
    setMediaReady(false); setDuration(0); setInputSize(null); setPlaying(false); setClip(next)
    setPosition(0); setView('source'); setStatus('idle'); setError(''); setEntries([]); setOrigin(undefined)
    setSeeking(false); setReplaying(false); setReviewIndex(null); select(null); hover(null)
    setTally({ done: 0, total: 0, speed: 0, bytes: 0 })
  }

  function chooseFile(file: File) {
    if (!file.size || !(file.type.startsWith('video/') || !file.type && /\.(mp4|webm|mov|m4v)$/i.test(file.name))) {
      setError('Chọn video hợp lệ, ví dụ MP4 hoặc WebM.')
      return
    }
    choose({ url: URL.createObjectURL(file), title: file.name, local: true,
      origin: simulation ? 'Bản ghi RGB được nhập' : 'Tệp video local' })
  }

  function interrupt(active: Job, reason: string, next: Progress, message: string) {
    active.segment = null
    active.reason = reason
    setStatus(next)
    setError(message)
  }

  async function start(resume: boolean) {
    const video = player.current
    if (locked.current || !video || !clip || !mediaReady || !inputSize || !registry || !online) return
    video.pause()
    setPlaying(false); setReplaying(false); setError('')
    if (!resume) {
      let times: number[]
      try { times = sampleTimes(position, Math.min(end, duration), step) }
      catch (cause) { setError(errorText(cause)); return }
      const model = provenance(registry, 'full_frame')
      job.current = { times, entries: [], segments: [], segment: null, reason: '', bytes: 0, wallSeconds: 0,
        clip: clip.title, source: simulation ? 'metadrive-recording' : 'local-video', sourceSize: inputSize, origin: model }
      setOrigin(model); setTally({ done: 0, total: times.length, speed: 0, bytes: 0 })
      setEntries([]); setReviewIndex(null); setSeeking(false); select(null); hover(null)
    }
    const active = job.current
    if (!active || JSON.stringify(active.origin) !== key) return
    pauseRequested.current = false
    locked.current = true
    setBusy(true); setStatus('running'); setView('result')
    const token = gate.next()
    const canvas = document.createElement('canvas')
    const started = performance.now()
    try {
      while (gate.owns(token) && !pauseRequested.current && active.entries.length < active.times.length) {
        if (!live.current.online) {
          interrupt(active, 'connection', 'interrupted', 'Kết nối bị gián đoạn. Kết quả đã nhận vẫn có thể xem lại. Tiếp tục bằng phiên theo dõi mới.')
          return
        }
        const sample = active.entries.length
        const requested = active.times[sample]
        const actual = await seek(video, requested, token.signal)
        const snap = await capture(video, canvas)
        if (!gate.owns(token)) break
        if (!live.current.online) {
          interrupt(active, 'connection', 'interrupted', 'Kết nối bị gián đoạn trước khi gửi frame.')
          return
        }
        if (!fitsReplay(active.entries.length, active.bytes, snap.blob.size)) {
          setPosition(requested)
          interrupt(active, 'snapshot_budget', 'limit', 'Đã đạt giới hạn JPEG của lượt. Hãy xuất các frame đã nhận và chọn phân tích lượt mới từ vị trí này.')
          return
        }
        if (!active.segment) {
          active.segment = { episode_id: newEpisodeId(), first_sample_index: sample, reason: active.reason || 'initial' }
          active.segments.push(active.segment)
          active.reason = ''
        }
        const segment = active.segment
        const frameId = sample - segment.first_sample_index
        const meta: SourceFrame = { episode_id: segment.episode_id, source: active.source, frame_id: frameId,
          source_timestamp_s: actual, clock_domain: 'media', reset: frameId === 0, strict_session: true }
        const response = await analyzeFrame(snap.blob, meta, token.signal, active.origin)
        if (!gate.owns(token)) break
        if (response.width !== snap.width || response.height !== snap.height) throw new Error('Kích thước snapshot không khớp phản hồi.')
        active.entries.push({ sample_index: sample, requested_timestamp_s: requested, source_timestamp_s: actual,
          response, snapshot: snap.blob, segment_index: active.segments.length - 1 })
        active.bytes += snap.blob.size
        setEntries([...active.entries]); setPosition(actual)
        setTally({ done: active.entries.length, total: active.times.length, bytes: active.bytes,
          speed: active.entries.length / (active.wallSeconds + (performance.now() - started) / 1000) })
      }
      if (gate.owns(token)) setStatus(active.entries.length === active.times.length ? 'finished' : 'paused')
    } catch (cause) {
      if (gate.owns(token)) {
        const reason = cause instanceof ApiError ? cause.reason ?? ('http_' + cause.code) : 'request_or_media_error'
        interrupt(active, reason, reason === 'instance_changed' ? 'ended' : 'interrupted',
          errorText(cause) + (reason === 'instance_changed' ? '' : ' Khi tiếp tục, Studio tạo phiên mới ở mẫu chưa nhận đầu tiên.'))
      }
    } finally {
      active.wallSeconds += (performance.now() - started) / 1000
      locked.current = false
      setBusy(false)
    }
  }

  function cancel() {
    gate.cancel()
    if (job.current) interrupt(job.current, 'cancelled', 'cancelled', '')
  }

  function move(value: number) {
    const video = player.current
    if (!video || !mediaReady || busy) return
    video.pause()
    setPlaying(false); setReplaying(false); setSeeking(true); setError(''); setView('source')
    setPosition(value)
    video.currentTime = value
    if (end <= value) setEnd(Math.min(duration, value + 3))
  }

  async function togglePlay() {
    const video = player.current
    if (!video) return
    if (playing) { video.pause(); setPlaying(false); return }
    setView('source'); setReplaying(false); setSeeking(true)
    try { await video.play(); setPlaying(true) }
    catch { setError('Trình duyệt không phát được video này.') }
  }

  function review(next: number | null) {
    player.current?.pause()
    setPlaying(false); setReplaying(false); setView('result'); setReviewIndex(next); select(null); hover(null)
  }

  function exportFrames(jsonl: boolean) {
    const active = job.current
    if (!active?.entries.length) return
    const header = { clip: active.clip, source: active.source, source_size_wh: active.sourceSize,
      episode_id: active.segments[0].episode_id, segments: active.segments, provenance: active.origin,
      received: active.entries.length, scheduled: active.times.length, dropped: 0,
      unprocessed: active.times.length - active.entries.length, stop_reason: active.reason || null,
      compressed_snapshot_bytes: active.bytes, measured_frames_per_second: tally.speed,
      sampling: 'requested_timestamp_s is the sample target; source_timestamp_s is browser currentTime after seek, not decoded PTS.',
      status }
    const dataRows = active.entries.map(row => ({
      sample_index: row.sample_index, segment_index: row.segment_index, snapshot_bytes: row.snapshot.size,
      requested_timestamp_s: row.requested_timestamp_s, source_timestamp_s: row.source_timestamp_s, response: row.response,
    }))
    const data = jsonl ? [JSON.stringify(header), ...dataRows.map(row => JSON.stringify(row))].join('\n') + '\n' :
      JSON.stringify({ ...header, frames: dataRows }, null, 2)
    download(jsonl ? 'video-analysis.jsonl' : 'video-analysis.json', new Blob([data], { type: jsonl ? 'application/x-ndjson' : 'application/json' }))
  }

  const clips = samples.filter(s => s.kind === 'video')
  const demo = clips[0]
  const chooseDemo = (sample: Sample) => choose({ url: sample.url, title: sample.name, local: false, origin: sample.source })
  const rows = (scene?.detections ?? []).map((row, index) => ({ row, index }))
  const selection = { selected: rows.some(item => item.index === selected) ? selected : rows[0]?.index ?? null, hovered, select, hover }
  const resume = !seeking && !oldResult && (status === 'paused' || status === 'interrupted' || status === 'cancelled' && entries.length > 0)
  const startLabel = resume ? status === 'paused' ? 'Tiếp tục' : 'Tiếp tục bằng phiên mới' : 'Phân tích đoạn'
  return <div className="lab-workspace video-workspace">
    <div className="lab-main">
      <div className="command-row"><UploadButton title={simulation ? 'Nhập video RGB' : 'Chọn video'} accept="video/*,.mp4,.webm" onFile={chooseFile}/>
        {demo && <button className="button" onClick={() => chooseDemo(demo)}><Film size={16}/> Mẫu MetaDrive</button>}
        <button className="button primary" disabled={!mediaReady || busy || !online}
          onClick={() => void start(resume)}><ScanLine size={16}/>{startLabel}</button>
        {busy && <><button className="button" onClick={() => { pauseRequested.current = true }}><Pause size={16}/> Tạm dừng</button>
          <button className="button plain" onClick={cancel}><Square size={15}/> Hủy lượt</button></>}
      </div>
      <ErrorNotice message={error}/>
      {busy && <Busy>Đang xử lý tuần tự qua API…</Busy>}
      <div className={view === 'source' ? 'viewer source-view' : 'source-hidden'}>
        <div className="viewer-toolbar"><span><Film size={15}/> Video nguồn</span>
          <span>{simulation ? 'Bản ghi mô phỏng' : 'Phát lại nguồn'}</span></div>
        <div className="video-source">
          {clip ? <video key={clip.url} ref={player} src={clip.url} playsInline muted preload="auto"
            onLoadedMetadata={e => { const v = e.currentTarget
              if (!Number.isFinite(v.duration) || !v.videoWidth || !v.videoHeight || v.duration <= 0) {
                setError('Video thiếu thời lượng hoặc kích thước hữu hạn.'); return
              }
              setDuration(v.duration); setEnd(Math.min(3, v.duration)); setInputSize([v.videoWidth,v.videoHeight])
            }}
            onLoadedData={() => setMediaReady(true)}
            onError={() => { setMediaReady(false); setError('Không giải mã được video. Hãy thử MP4 (H.264) hoặc WebM.') }}
            onTimeUpdate={e => { if (!locked.current) setPosition(e.currentTarget.currentTime) }}
            onEnded={() => setPlaying(false)} />
            : <Empty title={simulation ? 'Chưa có bản ghi RGB' : 'Chưa chọn video'}
              hint={simulation ? 'Nhập video từ camera mô phỏng để nhận dạng.' : 'Chọn tệp video hoặc mở mẫu MetaDrive.'}/>}
        </div>
        <div className="viewer-foot"><span>{clip?.title ?? 'Chưa có nguồn'}</span>{inputSize && <span>{inputSize.join(' × ')} px</span>}</div>
      </div>
      {view === 'result' && <PictureStage input={frame} rows={rows} selection={selection} canExport={!!frame}
        title="Replay kết quả" placeholder="Đang chờ frame đã xử lý"/>}
      <div className="video-transport panel">
        <div className="transport-controls">
          {view === 'source' ? <button className="icon-button" aria-label={playing ? 'Tạm dừng phát' : 'Phát video'} disabled={!mediaReady || busy}
            onClick={togglePlay}>{playing ? <Pause size={18}/> : <Play size={18}/>}</button> : <>
            <button className="icon-button" aria-label="Frame trước" disabled={index <= 0} onClick={() => review(index - 1)}><ChevronLeft size={17}/></button>
            <button className="icon-button" aria-label={replaying ? 'Tạm dừng replay' : 'Phát replay'} disabled={entries.length < 2}
              onClick={() => { if (replaying) setReplaying(false); else { review(index >= entries.length - 1 ? 0 : index); setReplaying(true) } }}>
              {replaying ? <Pause size={18}/> : <Play size={18}/>}</button>
            <button className="icon-button" aria-label="Frame sau" disabled={index >= entries.length - 1} onClick={() => review(index + 1)}><ChevronRight size={17}/></button>
            <input aria-label="Timeline frame đã xử lý" type="range" min="0" max={Math.max(0, entries.length - 1)} value={Math.max(0, index)}
              disabled={!entries.length} onChange={e => review(+e.currentTarget.value)}/>
            <span>{entry ? (index + 1) + '/' + entries.length + ' · ' + timeLabel(entry.source_timestamp_s) : 'Chờ snapshot'}</span>
            <button className="button compact" aria-pressed={reviewIndex === null} onClick={() => review(null)} disabled={!entries.length}>Mới nhất</button>
          </>}
          <div className="segmented mode-switch"><button onClick={() => { setView('source'); setReplaying(false) }} aria-pressed={view === 'source'}>Nguồn</button>
            <button onClick={() => review(reviewIndex)} aria-pressed={view === 'result'} disabled={!entries.length && !busy}>Frame đã xử lý</button></div>
        </div>
        <div className="video-settings">
          <button className="icon-button" aria-label="Đặt lại vị trí nguồn" disabled={!mediaReady || busy} onClick={() => move(0)}><RotateCcw size={16}/></button>
          <input aria-label="Vị trí video" type="range" title="Vị trí video nguồn" min="0" max={duration || 1} step=".01"
            value={Math.min(position, duration || 1)} disabled={!mediaReady || busy} onChange={e => move(+e.currentTarget.value)}/>
          <span className="source-time">{timeLabel(position)} / {timeLabel(duration)}</span>
          <label>Kết thúc (giây)<input type="number" min="0" max={duration} step=".25" value={end} disabled={!mediaReady || busy || resume}
            onChange={e => setEnd(+e.currentTarget.value)}/></label>
          <label>Khoảng lấy mẫu<select value={step} disabled={!mediaReady || busy || resume} onChange={e => setStep(+e.currentTarget.value)}>
            {[.2,.25,.5,1,2].map(s => <option key={s} value={s}>{s} s</option>)}</select></label>
        </div>
        {tally.total > 0 && <div className="video-progress">
          <progress max={tally.total} value={tally.done} aria-label="Tiến độ phân tích"/>
          <div role="status">{tally.done}/{tally.total} frame · {tally.speed.toFixed(2)} frame/s · {tally.total - tally.done} chưa xử lý · {progressLabels[oldResult ? 'ended' : status]}</div>
          <button className="button compact" disabled={!tally.done} onClick={() => exportFrames(true)}><Download size={14}/> JSONL</button>
          <button className="button compact" disabled={!tally.done} onClick={() => exportFrames(false)}><Download size={14}/> JSON</button>
        </div>}
        {clip && <p className="provenance video-budget">{clip.origin} · lấy mẫu offline · tối đa 60 giây / 300 frame · {(tally.bytes / 1024 ** 2).toFixed(1)} / {MAX_REPLAY_BYTES / 1024 ** 2} MiB JPEG</p>}
        {frame && inputSize && (frame.width !== inputSize[0] || frame.height !== inputSize[1]) &&
          <p className="provenance">Snapshot gửi API: {frame.width} × {frame.height} px, giảm từ {inputSize.join(' × ')} px.</p>}
      </div>
      {clips.length > 1 && <section className="panel video-gallery"><h2>Bản ghi RGB mẫu</h2>
        <SampleGallery samples={clips} choose={chooseDemo} active={clips.find(sample => sample.url === clip?.url)?.id}/>
      </section>}
    </div>
    <Inspector result={scene} frame={frame} rows={rows} selection={selection} origin={origin} historical={oldResult}>
      {frame && <div className="frame-caption"><strong data-testid="processed-frame">Frame {entry.sample_index} · {timeLabel(entry.source_timestamp_s)}</strong>
        <small>Phiên theo dõi {entry.segment_index + 1} · frame {entry.response.frame.frame_id} · mốc tua trình duyệt</small></div>}
    </Inspector>
  </div>
}
