import { Download, Film, Pause, Play, RotateCcw, ScanLine, Square } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { analyzeFrame, type Registry, type Sample, type Scene, type SourceFrame } from './api'
import { Busy, Empty, ErrorNotice, errorText, Inspector, PictureStage, timeLabel, UploadButton, type Picture } from './Panels'
import { capture, download, RequestGate, sampleTimes, seek } from './media'

type Clip = { url: string; title: string; local: boolean; origin: string }
type Progress = 'idle' | 'running' | 'paused' | 'finished' | 'cancelled' | 'failed'
type Entry = { requested_timestamp_s: number; source_timestamp_s: number; response: Scene }
type Job = {
  episode: string; times: number[]; entries: Entry[];
  wallSeconds: number; clip: string; source: string; sourceSize: [number, number]
}

export function VideoLab({ simulation, registry, samples }: { simulation: boolean; registry: Registry | null; samples: Sample[] }) {
  const [clip, setClip] = useState<Clip | null>(null)
  const [duration, setDuration] = useState(0)
  const [position, setPosition] = useState(0)
  const [ready, setReady] = useState(false)
  const [end, setEnd] = useState(0)
  const [step, setStep] = useState(.25)
  const [inputSize, setInputSize] = useState<[number, number] | null>(null)
  const [status, setStatus] = useState<Progress>('idle')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [view, setView] = useState<'source' | 'result'>('source')
  const [playing, setPlaying] = useState(false)
  const [processed, setProcessed] = useState<{ image: Picture; scene: Scene } | null>(null)
  const [selected, select] = useState<number | null>(null)
  const [hovered, hover] = useState<number | null>(null)
  const [tally, setTally] = useState({ done: 0, total: 0, speed: 0 })
  const player = useRef<HTMLVideoElement>(null)
  const gate = useRef(new RequestGate()).current
  const pauseRequested = useRef(false)
  const locked = useRef(false)
  const job = useRef<Job | null>(null)

  useEffect(() => () => gate.cancel(), [gate])
  useEffect(() => () => { if (clip?.local) URL.revokeObjectURL(clip.url) }, [clip])
  useEffect(() => () => { if (processed) URL.revokeObjectURL(processed.image.url) }, [processed])

  function reset(nextPosition = position) {
    gate.cancel()
    pauseRequested.current = false
    job.current = null
    setStatus('idle')
    setTally({ done: 0, total: 0, speed: 0 })
    setProcessed(null)
    select(null)
    hover(null)
    setError('')
    setPosition(nextPosition)
    setView('source')
  }

  function choose(next: Clip | null) {
    player.current?.pause()
    reset(0)
    setReady(false)
    setDuration(0)
    setInputSize(null)
    setPlaying(false)
    setClip(next)
  }

  function chooseFile(file: File) {
    if (!file.size || !(file.type.startsWith('video/') || !file.type && /\.(mp4|webm|mov|m4v)$/i.test(file.name))) {
      choose(null)
      setError('Chọn video hợp lệ, ví dụ MP4 hoặc WebM.')
      return
    }
    choose({ url: URL.createObjectURL(file), title: file.name, local: true,
      origin: simulation ? 'Bản ghi RGB được nhập' : 'Tệp video local' })
  }

  async function start(resume: boolean) {
    const video = player.current
    if (locked.current || !video || !clip || !ready || !inputSize) return
    video.pause()
    setPlaying(false)
    setError('')
    if (!resume) {
      let times: number[]
      try { times = sampleTimes(position, Math.min(end, duration), step) }
      catch (cause) { setError(errorText(cause)); return }
      job.current = { episode: crypto.randomUUID(), times, entries: [], wallSeconds: 0,
        clip: clip.title, source: simulation ? 'metadrive-recording' : 'local-video', sourceSize: inputSize }
      setTally({ done: 0, total: times.length, speed: 0 })
      setProcessed(null)
      select(null)
    }
    const active = job.current
    if (!active) return
    pauseRequested.current = false
    locked.current = true
    setBusy(true)
    setStatus('running')
    setView('result')
    const token = gate.next()
    const canvas = document.createElement('canvas')
    const started = performance.now()
    try {
      while (gate.owns(token) && !pauseRequested.current && active.entries.length < active.times.length) {
        const index = active.entries.length
        const requested = active.times[index]
        const actual = await seek(video, requested, token.signal)
        const frame = await capture(video, canvas)
        const meta: SourceFrame = { episode_id: active.episode, source: active.source, frame_id: index,
          source_timestamp_s: actual, clock_domain: 'media', reset: index === 0 }
        if (!gate.owns(token)) break
        const scene = await analyzeFrame(frame.blob, meta, token.signal)
        if (!gate.owns(token)) break
        if (scene.width !== frame.width || scene.height !== frame.height) throw new Error('Kích thước snapshot không khớp phản hồi.')
        active.entries.push({ requested_timestamp_s: requested, source_timestamp_s: actual, response: scene })
        setProcessed({ image: { url: URL.createObjectURL(frame.blob), width: frame.width, height: frame.height,
          name: 'Frame ' + index + ' · ' + timeLabel(actual) }, scene })
        setPosition(actual)
        select(scene.detections.length ? 0 : null)
        hover(null)
        setTally({ done: active.entries.length, total: active.times.length,
          speed: active.entries.length / (active.wallSeconds + (performance.now() - started) / 1000) })
      }
      if (gate.owns(token)) setStatus(active.entries.length === active.times.length ? 'finished' : 'paused')
    } catch (cause) {
      if (gate.owns(token)) { setError(errorText(cause)); setStatus('failed') }
    } finally {
      active.wallSeconds += (performance.now() - started) / 1000
      locked.current = false
      setBusy(false)
    }
  }

  function move(value: number) {
    const video = player.current
    if (!video || !ready || busy) return
    video.pause()
    setPlaying(false)
    reset(value)
    video.currentTime = value
    if (end <= value) setEnd(Math.min(duration, value + 3))
  }

  async function togglePlay() {
    const video = player.current
    if (!video) return
    if (playing) { video.pause(); setPlaying(false); return }
    if (status === 'paused') reset(position)
    setView('source')
    try { await video.play(); setPlaying(true) }
    catch { setError('Trình duyệt không phát được video này.') }
  }

  function exportFrames(jsonl: boolean) {
    const active = job.current
    if (!active?.entries.length) return
    const header = { clip: active.clip, source: active.source, source_size_wh: active.sourceSize,
      episode_id: active.episode, received: active.entries.length, scheduled: active.times.length,
      dropped: 0, unprocessed: active.times.length - active.entries.length,
      measured_frames_per_second: tally.speed, sampling: 'browser-seek snapshot', status }
    const data = jsonl ? [JSON.stringify(header), ...active.entries.map(row => JSON.stringify(row))].join('\n') + '\n' :
      JSON.stringify({ ...header, frames: active.entries }, null, 2)
    download(jsonl ? 'video-analysis.jsonl' : 'video-analysis.json', new Blob([data], { type: jsonl ? 'application/x-ndjson' : 'application/json' }))
  }

  const demo = samples.find(s => s.kind === 'video')
  const rows = (processed?.scene.detections ?? []).map((row, index) => ({ row, index }))
  const selection = { selected, hovered, select, hover }
  return <div className="lab-workspace video-workspace">
    <div className="lab-main">
      <div className="command-row"><UploadButton title={simulation ? 'Nhập video RGB' : 'Chọn video'} accept="video/*,.mp4,.webm" onFile={chooseFile}/>
        {demo && <button className="button" onClick={() => choose({ url: demo.url, title: demo.name, local: false, origin: demo.source })}><Film size={16}/> Mẫu MetaDrive</button>}
        <button className="button primary" disabled={!ready || busy || registry?.full_frame.status !== 'ready'}
          onClick={() => void start(status === 'paused')}><ScanLine size={16}/>{status === 'paused' ? 'Tiếp tục' : 'Phân tích đoạn'}</button>
        {busy && <><button className="button" onClick={() => { pauseRequested.current = true }}><Pause size={16}/> Tạm dừng</button>
          <button className="button plain" onClick={() => { gate.cancel(); setStatus('cancelled') }}><Square size={15}/> Hủy lượt</button></>}
      </div>
      <ErrorNotice message={error}/>
      {busy && <Busy>Đang xử lý tuần tự qua API…</Busy>}
      <div className={view === 'source' ? 'viewer source-view' : 'source-hidden'}>
        <div className="viewer-toolbar"><span><Film size={15}/> Video nguồn</span>
          <span>{simulation ? 'Bản ghi mô phỏng' : 'Phát lại'}</span></div>
        <div className="video-source">
          {clip ? <video key={clip.url} ref={player} src={clip.url} playsInline muted preload="auto"
            onLoadedMetadata={e => { const v = e.currentTarget
              if (!Number.isFinite(v.duration) || !v.videoWidth || !v.videoHeight) {
                setError('Video thiếu thời lượng hoặc kích thước hữu hạn.'); return
              }
              setDuration(v.duration); setEnd(Math.min(3, v.duration)); setInputSize([v.videoWidth,v.videoHeight])
            }}
            onLoadedData={() => setReady(true)}
            onError={() => { setReady(false); setError('Không giải mã được video. Hãy thử MP4 (H.264) hoặc WebM.') }}
            onTimeUpdate={e => { if (!locked.current) setPosition(e.currentTarget.currentTime) }}
            onEnded={() => setPlaying(false)} />
            : <Empty title={simulation ? 'Chưa có bản ghi RGB' : 'Chưa chọn video'}
              hint={simulation ? 'Nhập video từ camera mô phỏng để nhận dạng.' : 'Chọn tệp video hoặc mở mẫu MetaDrive.'}/>}
        </div>
        <div className="viewer-foot"><span>{clip?.title ?? 'Chưa có nguồn'}</span>{inputSize && <span>{inputSize.join(' × ')} px</span>}</div>
      </div>
      {view === 'result' && <PictureStage input={processed?.image ?? null} rows={rows} selection={selection}
        canExport={!!processed} placeholder="Đang chờ frame đã xử lý"/>}
      <div className="video-transport panel">
        <div className="transport-controls">
          <button className="icon-button" aria-label={playing ? 'Tạm dừng phát' : 'Phát video'} disabled={!ready || busy} onClick={togglePlay}>{playing ? <Pause size={18}/> : <Play size={18}/>}</button>
          <button className="icon-button" aria-label="Đặt lại phiên video" disabled={!ready || busy} onClick={() => move(0)}><RotateCcw size={17}/></button>
          <input aria-label="Vị trí video" type="range" min="0" max={duration || 1} step=".01" value={Math.min(position, duration || 1)}
            disabled={!ready || busy} onChange={e => move(+e.currentTarget.value)}/>
          <span>{timeLabel(position)} / {timeLabel(duration)}</span>
        </div>
        <div className="video-settings">
          <label>Kết thúc (giây)<input type="number" min="0" max={duration} step=".25" value={end} disabled={!ready || busy || status === 'paused'}
            onChange={e => setEnd(+e.currentTarget.value)}/></label>
          <label>Khoảng lấy mẫu<select value={step} disabled={!ready || busy || status === 'paused'} onChange={e => setStep(+e.currentTarget.value)}>
            {[.2,.25,.5,1,2].map(s => <option key={s} value={s}>{s} s</option>)}</select></label>
          <div className="segmented"><button onClick={() => setView('source')} aria-pressed={view === 'source'}>Nguồn</button>
            <button onClick={() => { player.current?.pause(); setPlaying(false); setView('result') }}
              aria-pressed={view === 'result'} disabled={!processed && !busy}>Frame đã xử lý</button></div>
        </div>
        {clip && <p className="provenance">{clip.origin} · lấy mẫu ngoại tuyến · tối đa 60 giây / 300 frame</p>}
        {processed && inputSize && (processed.image.width !== inputSize[0] || processed.image.height !== inputSize[1]) &&
          <p className="provenance">Frame gửi API đã giảm kích thước từ {inputSize.join(' × ')} xuống {processed.image.width} × {processed.image.height} px.</p>}
        {tally.total > 0 && <div className="video-progress">
          <progress max={tally.total} value={tally.done} aria-label="Tiến độ phân tích"/>
          <div role="status">{tally.done}/{tally.total} frame · {tally.speed.toFixed(2)} frame/s · 0 rơi frame ·
            {' '}{status === 'paused' ? 'Đã tạm dừng' : status === 'finished' ? 'Đã hoàn tất' :
              status === 'cancelled' ? 'Đã hủy' : status === 'failed' ? 'Đã dừng do lỗi' : 'Đang xử lý'}</div>
          <button className="button compact" disabled={!tally.done} onClick={() => exportFrames(true)}><Download size={14}/> JSONL</button>
          <button className="button compact" disabled={!tally.done} onClick={() => exportFrames(false)}><Download size={14}/> JSON</button>
        </div>}
      </div>
    </div>
    <Inspector result={processed?.scene ?? null} frame={processed?.image ?? null} rows={rows} selection={selection} profile={registry?.full_frame.profile}>
      {processed && <div className="frame-caption" data-testid="processed-frame">Frame {processed.scene.frame.frame_id} · {timeLabel(processed.scene.timing?.source_timestamp_s ?? 0)}</div>}
    </Inspector>
  </div>
}
