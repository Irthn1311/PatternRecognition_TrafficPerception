import { ArrowUpRight, Boxes, Database, FlaskConical, ShieldCheck } from 'lucide-react'
import { useEffect, useState } from 'react'
import { object, request, type JsonObject, type Registry, type Runtime } from './api'
import { FinalResearch } from './FinalResearch'
import { Busy, ErrorNotice, errorText, numberLabel, percent } from './Panels'

const obj = (value: unknown): JsonObject => object(value) ? value : {}
const numeric = (value: unknown): number | undefined =>
  typeof value === 'number' && Number.isFinite(value) ? value : undefined
const count = (value: unknown) => numeric(value) === undefined ? '—' : numberLabel(numeric(value)!)
const pct = (value: unknown) => {
  const n = numeric(value)
  return n === undefined ? '—' : percent(n)
}

const ablationNames: Record<string, string> = { T0: 'Chỉ P2', T1: 'Đa tỉ lệ P2–P5', T2: 'Theo cạnh ngắn', T3: 'Ghép phủ + đa điểm' }
const scalingNames: Record<string, string> = {
  t5_s_12k_640: 'T5 · TPNet-S · 640 px', t4_s_12k_960: 'T4 · TPNet-S · 960 px', t6_m_12k_960: 'T6 · TPNet-M · 960 px',
}

function ExperimentBars({ values }: { values: { name: string; detail: string; value: number | undefined; chosen?: boolean }[] }) {
  return <div className="experiment-bars">{values.map(item => <div className={'experiment-row' + (item.chosen ? ' winner' : '')} key={item.name}>
    <div><strong>{item.name}</strong><small>{item.detail}</small></div>
    <div className="bar-track"><div style={{ width: (item.value ?? 0) * 100 + '%' }}/></div><b>{pct(item.value)}</b>
  </div>)}</div>
}

const readiness = { ready: 'Sẵn sàng', missing: 'Thiếu checkpoint hoặc cấu hình',
  invalid: 'Checkpoint không hợp lệ', unavailable: 'Không khả dụng' }

function RegistryPanel({ registry, receipt, connected }: { registry: Registry | null; receipt: JsonObject | null; connected: boolean }) {
  const models = Object.entries(registry?.full_frame.models ?? {})
  return <section className="panel research-card">
    <div className="section-heading"><ShieldCheck size={21}/><h2>{connected ? 'Registry đang chạy' : 'Registry lần kết nối trước'}</h2></div>
    <p className="muted">{registry ? [registry.full_frame.profile, registry.full_frame.device, registry.full_frame.precision,
      registry.full_frame.status].filter(Boolean).join(' · ') : 'Không đọc được registry từ API.'}</p>
    <div className="registry-list">{models.map(([name, model]) =>
      <div key={name}><strong>{name}</strong><code>{model.sha256 ?? '—'}</code>
        {model.external_pretrained === false && <small>Trọng số do nhóm huấn luyện</small>}</div>)}</div>
    {registry && <dl className="research-counts">
      <dt>ROI biển báo</dt><dd>{readiness[registry.sign.status]}</dd>
      <dt>ROI đèn</dt><dd>{readiness[registry.light.status]}</dd>
      <dt>Toàn cảnh</dt><dd>{readiness[registry.full_frame.status]}</dd>
    </dl>}
    {receipt && connected && <p className="provenance">Freeze khớp registry đang chạy · commit <code>{String(receipt.commit)}</code>.</p>}
    <a className="inline-link" href="/docs" target="_blank" rel="noreferrer">Swagger API <ArrowUpRight size={14}/></a>
  </section>
}

export function Research({ registry, connection }: Runtime) {
  const [data, setData] = useState<JsonObject | null>(null)
  const [error, setError] = useState('')
  const [tab, setTab] = useState('research')
  const [receipt, setReceipt] = useState<{ instance: string; data: JsonObject } | null>(null)
  const activeInstance = registry?.instance_id
  useEffect(() => {
    const controller = new AbortController()
    request('/demo/research', undefined, controller.signal).then(value => {
      if (!object(value) || !object(value.ablation) || !object(value.provenance)) throw new Error('Bằng chứng nghiên cứu không hợp lệ.')
      setData(value)
    }).catch(error => { if (!controller.signal.aborted) setError(errorText(error)) })
    return () => controller.abort()
  }, [])
  useEffect(() => {
    if (connection !== 'online' || !activeInstance) return
    const controller = new AbortController()
    void request('/demo/profile-receipt', undefined, controller.signal).then(value => {
      if (object(value) && !controller.signal.aborted) setReceipt({ instance: activeInstance, data: value })
    }).catch(() => undefined)
    return () => controller.abort()
  }, [activeInstance, connection])
  const ablation = obj(data?.ablation), classifier = obj(data?.classification), cohorts = obj(data?.cohorts)
  const confirmation = obj(data?.confirmation)
  const m1 = Object.entries(obj(classifier.runs)).map(([name, body]) => {
    const validation = obj(obj(body).validation)
    return { name, detail: 'Validation · ' + (Array.isArray(validation.seeds) ? validation.seeds.length + ' seed' : ''),
      value: numeric(obj(obj(validation.metrics).macro_f1).mean), chosen: name === 'E3' }
  })
  const screening = Object.entries(obj(ablation.screening)).map(([name, body]) => ({
    name, detail: ablationNames[name] ?? name, value: numeric(obj(obj(body).metrics).macro_ap50), chosen: name === ablation.selected,
  }))
  const scaling = Object.entries(obj(data?.scaling)).map(([name, body]) => ({
    name: scalingNames[name] ?? name, detail: count(obj(body).params) + ' tham số',
    value: numeric(obj(body).best_val_macro_ap50), chosen: name === 't6_m_12k_960',
  }))
  const gtsdb = obj(confirmation.gtsdb_sign), coco = obj(confirmation.coco_6class), bosch = obj(confirmation.bosch_light)
  const desktop = obj(data?.desktop_runtime), laptop = obj(data?.laptop_runtime)
  const approved = receipt?.instance === activeInstance && receipt?.data.profile === registry?.full_frame.profile ? receipt?.data ?? null : null
  const finalStatus = registry?.full_frame.profile === 'm2f' ?
    (registry.full_frame.status === 'ready' ? 'M2-F đang chạy' : 'M2-F đã chọn, đang thiếu runtime hoặc checkpoint') :
    registry?.supported_profiles?.includes('m2f') ? 'M2-F có runtime, chưa được chọn' : 'M2-F chưa cài đặt'
  return <>
    <section className="panel research-intro">
      <div><h2>Từ thí nghiệm đến mô hình phục vụ</h2>
        <p>Đọc theo thứ tự phân loại ROI, detector đa tỉ lệ, rồi so sánh M2-H và M2-F trên cùng ảnh xác nhận.</p></div>
      <div className="banner-actions">
        <a className="button" target="_blank" rel="noreferrer"
          href="https://github.com/Irthn1311/PatternRecognition_TrafficPerception/blob/feat/product-demo-final/project3_ml/notebooks/final_product_recognition.ipynb">Notebook <ArrowUpRight size={15}/></a>
        <a className="button" target="_blank" rel="noreferrer"
          href="https://github.com/Irthn1311/PatternRecognition_TrafficPerception/blob/feat/product-demo-final/docs/EXPERIMENTS.md">Giao thức &amp; số liệu <ArrowUpRight size={15}/></a>
      </div>
    </section>
    <div className="segmented"><button aria-pressed={tab === 'research'} onClick={() => setTab('research')}><FlaskConical size={16}/> Thực nghiệm</button>
      <button aria-pressed={tab === 'registry'} onClick={() => setTab('registry')}><Boxes size={16}/> Model registry</button></div>
    {tab === 'registry' ? <RegistryPanel registry={registry} receipt={approved} connected={connection === 'online'}/> : <>
      <ErrorNotice message={error}/>{!data && !error && <Busy>Đang đọc bằng chứng…</Busy>}
      {data && <div className="research-grid">
        <FinalResearch evidence={object(data.final) ? data.final : null}/>
        {Array.isArray(data.journey) && data.journey.length > 0 && <section className="panel research-card wide">
          <h2>J01 · Thử tích hợp trên tuyến hai giao lộ</h2>
          <div className="table-scroll"><table><thead><tr><th>Lượt</th><th>Chế độ</th><th>Quãng đường</th><th>Phản hồi tại tín hiệu</th><th>Kết cục</th></tr></thead>
            <tbody>{data.journey.map(obj).map(attempt => {
              const reasons = obj(attempt.reasons)
              return <tr key={String(attempt.id)}><td>{String(attempt.id)}</td>
                <td>{attempt.mode === 'observe' ? 'Quan sát' : 'Đồng bộ'}</td>
                <td>{count(attempt.travelled_m)} m</td>
                <td>{(['red', 'yellow', 'green'] as const).map((color, i) =>
                  ['Đỏ', 'Vàng', 'Xanh'][i] + ' ' + count(reasons['signal_observed_' + color] ?? 0)).join(' · ')}</td>
                <td>{attempt.outcome === 'collision' ? 'Va chạm' : attempt.outcome === 'wall_limit' ? 'Hết giới hạn wall-time' : String(attempt.outcome)}</td></tr>
            })}</tbody></table></div>
          <p className="provenance">Số lần quyết định có nhãn tại đúng tick. Mỗi lượt có giới hạn thời gian đã khóa.
            Đánh giá điều khiển trong mô phỏng, tách khỏi các cohort huấn luyện và xác nhận.</p>
        </section>}
        <section className="panel research-card wide"><div className="section-heading"><Boxes size={19}/><h2>Pipeline M2-H</h2></div>
          <div className="architecture"><span>RGB &amp; letterbox</span><span>TPNet · backbone residual &amp; FPN P2–P5</span>
            <span>TPNet Sign / Light → SignCNN / LightCNN</span><span>DetectionResult · JSON</span></div>
          <p className="muted">Kiến trúc và kết quả lịch sử M2-H. TPNet khởi tạo ngẫu nhiên.</p></section>
        <section className="panel research-card wide"><h2>Profile triển khai</h2>
          <p>{connection === 'online' ? 'Registry hiện tại' : 'Registry lần kết nối trước'} · {registry?.full_frame.profile ?? '—'} · {finalStatus}</p>
          <button className="button compact" onClick={() => setTab('registry')}>Mở trạng thái từng model</button></section>
        <section className="panel research-card"><h2>TPNet · Ablation H3</h2>
          <p className="muted">Macro AP50 · seed 42 · {String(obj(ablation.dataset).val_images)} ảnh COCO development</p>
          <ExperimentBars values={screening}/>
          <p className="provenance">T0 và T3 còn có báo cáo 3 seed trong receipt H3.</p></section>
        <section className="panel research-card"><h2>TPNet · Scaling H4</h2>
          <p className="muted">Macro AP50 validation · COCO 12k · T6 được chọn cho detector tổng quát.</p><ExperimentBars values={scaling}/></section>
        <section className="panel research-card"><h2>SignCNN · Validation GTSRB</h2>
          <p className="muted">Macro F1 · {String(classifier.selected)} được chọn để triển khai</p>
          <ExperimentBars values={[{ name: 'E0', detail: 'HOG + SVM', value: numeric(obj(classifier.e0).validation_macro_f1) }, ...m1]}/></section>
        <section className="panel research-card"><div className="section-heading"><Database size={18}/><h2>Dữ liệu huấn luyện</h2></div>
          <dl className="research-counts">
            <dt>COCO train</dt><dd>{count(obj(cohorts.coco).train_images)} ảnh</dd>
            <dt>GTSDB train / dev</dt><dd>{count(obj(cohorts.gtsdb).train_frames)} / {count(obj(cohorts.gtsdb).dev_frames)}</dd>
            <dt>Bosch train / dev</dt><dd>{count(obj(cohorts.bosch).train_supervised_frames)} / {count(obj(cohorts.bosch).dev_frames)}</dd>
          </dl><p className="provenance">M2-H dùng COCO sau khi không truy cập được BDD100K.</p></section>
        <section className="panel research-card wide"><h2>Đối chiếu M2-H và M2-R</h2>
          <div className="table-scroll"><table><thead><tr><th>Cohort</th><th>Metric</th><th>M2-R · external ref</th><th>M2-H · scratch</th></tr></thead>
            <tbody>
              <tr><td>GTSDB · 35 ảnh official test mới</td><td>AP50 biển báo</td><td>{pct(gtsdb.m2r_ap50)}</td><td>{pct(gtsdb.tpnet_ap50)}</td></tr>
              <tr><td>COCO · 500 ảnh val2017 mới</td><td>Macro AP50 · 6 lớp</td><td>{pct(obj(coco.m2r_ref_pretrained).macro_ap50)}</td><td>{pct(obj(coco.tpnet_m2h_scratch).macro_ap50)}</td></tr>
              <tr><td>Bosch · development, diagnostic</td><td>Recall đèn E2E</td><td>{pct(bosch.m2r_e2e_recall)}</td><td>{pct(bosch.tpnet_e2e_recall)}</td></tr>
            </tbody></table></div>
          <p className="provenance">Bosch fresh test bị chặn HTTP 403.</p>
        </section>
        <section className="panel research-card wide"><h2>Hiệu năng theo thiết bị</h2>
          <div className="table-scroll"><table><thead><tr><th>Thiết bị và phép đo</th><th>Số lượt</th><th>P95</th></tr></thead>
            <tbody>
              <tr><td>Desktop RTX 5060 Ti · H6 ASGI TestClient</td><td>{count(desktop.iterations)}</td><td>{count(desktop.http_p95_ms)} ms</td></tr>
              {numeric(laptop.http_p95_ms) !== undefined && <tr><td>{String(obj(laptop.hardware).gpu)} · M3 Uvicorn TCP</td>
                <td>{count(laptop.requests)}</td><td>{count(laptop.http_p95_ms)} ms</td></tr>}
            </tbody></table></div>
        </section>
        <details className="panel research-card wide source-index"><summary>Nguồn và SHA-256 của bằng chứng</summary>
          <p className="muted">Commit {String(data.source_commit)}</p>
          {Object.entries(obj(data.provenance)).map(([name, body]) => <div key={name}><code>{String(obj(body).path)}</code>
            <code>{String(obj(body).sha256)}</code></div>)}</details>
      </div>}
    </>}
  </>
}
