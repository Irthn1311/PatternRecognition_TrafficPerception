import { object, type JsonObject } from './api'
import { className, fineName, percent } from './Panels'

const row = (value: unknown): JsonObject => object(value) ? value : {}
const amount = (value: unknown, digits = 2) => typeof value === 'number' && Number.isFinite(value) ?
  value.toLocaleString('vi', { maximumFractionDigits: digits }) : '—'
const pct = (value: unknown) => typeof value === 'number' && Number.isFinite(value) ? percent(value) : '—'

function Curve({ run, title }: { run: JsonObject; title: string }) {
  const data = Array.isArray(run.curve) ? run.curve.map(row) : []
  const maxLoss = Math.max(1, ...data.map(point => typeof point.train_loss === 'number' ? point.train_loss : 0))
  const x = (i: number) => 38 + i * (414 / Math.max(1, data.length - 1))
  const y = (v: number) => 142 - v * 116
  const loss = data.flatMap((point, i) => typeof point.train_loss === 'number' ? [x(i) + ',' + y(point.train_loss / maxLoss)] : [])
  const validation = data.flatMap((point, i) => typeof point.val_macro_ap50_b05 === 'number' ?
    [{ x: x(i), y: y(point.val_macro_ap50_b05), value: point.val_macro_ap50_b05, epoch: point.epoch }] : [])
  const losses = data.filter(point => typeof point.train_loss === 'number')
  return <figure className="final-curve">
    <figcaption><strong>{title}</strong><span>{data.length} epoch · {amount(run.optimizer_steps, 0)} bước · checkpoint epoch {amount(run.best_epoch, 0)}</span></figcaption>
    <svg viewBox="0 0 480 171" role="img" aria-label={'Learning curves ' + title}>
      <path d="M38 25H452 M38 83H452 M38 142H452" className="curve-grid"/>
      <text x="39" y="19">Loss {amount(maxLoss)}</text><text x="415" y="19">AP50 100%</text>
      <text x="38" y="159">Epoch 1</text><text x="412" y="159">{data.length}</text>
      <polyline points={loss.join(' ')} className="curve-loss"/>
      <polyline points={validation.map(point => point.x + ',' + point.y).join(' ')} className="curve-validation"/>
      {validation.map(point => <circle key={String(point.epoch)} cx={point.x} cy={point.y} r={3} className="curve-point">
        <title>Epoch {String(point.epoch)} · AP50 {pct(point.value)}</title>
      </circle>)}
    </svg>
    <p className="muted"><span className="curve-key">Loss train</span> {amount(losses[0]?.train_loss)} → {amount(losses.at(-1)?.train_loss)}
      {' · '}<span className="curve-key validation-key">Macro AP50 dev · β 0,5</span> · {amount(run.epoch_seconds, 1)} giây cộng dồn epoch</p>
  </figure>
}

function PairRows({ data, names }: { data: JsonObject; names: string[][] }) {
  return <tbody>{names.map(([title, h, f]) => <tr key={title}><td>{title}</td><td>{pct(data[h])}</td><td>{pct(data[f])}</td></tr>)}</tbody>
}

export function FinalResearch({ evidence }: { evidence: JsonObject | null }) {
  if (!evidence) return <section className="panel research-card wide"><h2>Bằng chứng M2-F</h2>
    <p className="muted">Receipt M2-F hiện không khả dụng để đối chiếu.</p></section>
  const dataset = row(evidence.dataset), training = row(evidence.training), cohorts = row(evidence.cohorts)
  const comparison = row(evidence.comparison), h = row(comparison.m2h), f = row(comparison.m2f)
  const classes = row(evidence.per_class), fClasses = row(classes.m2f), hClasses = row(classes.m2h)
  const bosch = row(evidence.bosch), signs = row(evidence.sign), hw = row(evidence.hardware)
  const pairedMetrics = [['Macro AP50', 'macro_ap50'], ['Macro AP50:95', 'macro_ap50_95'],
    ['Macro precision', 'macro_precision'], ['Macro recall', 'macro_recall'], ['Macro F1', 'macro_f1']]
  const lightMetrics = [['AP50', 'm2h_ap50', 'm2f_ap50'], ['Recall định vị', 'm2h_loc_recall', 'm2f_loc_recall'],
    ['Recall đầu-cuối', 'm2h_e2e_recall', 'm2f_e2e_recall'], ['Precision đầu-cuối', 'm2h_e2e_precision', 'm2f_e2e_precision'],
    ['Precision trên trạng thái đã chấp nhận', 'm2h_accepted_precision', 'm2f_accepted_precision']]
  const desktop = row(evidence.desktop_tcp), laptop = row(evidence.laptop_tcp)
  return <>
    <section className="panel research-card wide"><h2>Mô hình cuối M2-F</h2>
      <div className="architecture"><span>RGB · FP32</span><span>TPNet-M Quality Head · detector tổng quát</span>
        <span>TPNet biển / đèn chuyên biệt</span><span>SignCNN E3 / LightCNN F3</span></div>
      <div className="cohort-strip"><span><b>{amount(dataset.train, 0)}</b> train</span>
        <span><b>{amount(dataset.dev, 0)}</b> development</span>
        <span><b>{amount(dataset.confirmation, 0)}</b> confirmation</span></div>
      <p className="muted">COCO train2017 · tập train {amount(dataset.h_subset, 0)} ảnh của M2-H nằm trong tập train M2-F.
        Tập confirmation được khóa riêng. Quality Head xếp hạng theo điểm lớp × chất lượng IoU dự đoán ở nhánh tổng quát và đèn.</p>
    </section>
    <section className="panel research-card wide"><h2>Learning curves</h2>
      <div className="final-curves"><Curve run={row(training.general)} title="TPNet-M tổng quát"/>
        <Curve run={row(training.light)} title="TPNet-Light · tile đèn"/></div>
      <p className="provenance">Các điểm AP50 hiện khi có lượt đánh giá validation. Freeze triển khai dùng β 1,0 cho hai detector Quality.</p>
    </section>
    <section className="panel research-card wide"><h2>COCO · so sánh trên {amount(cohorts.coco_fresh_frames, 0)} ảnh confirmation</h2>
      <div className="table-scroll"><table><thead><tr><th>Chỉ số</th><th>M2-H</th><th>M2-F</th></tr></thead>
        <tbody>{pairedMetrics.map(([title, key]) => <tr key={key}><td>{title}</td><td>{pct(h[key])}</td><td>{pct(f[key])}</td></tr>)}</tbody></table></div>
      <p className="provenance">Macro F1 lấy trung bình F1 của sáu lớp. Precision và AP tăng; recall giảm trên cohort chung này.</p>
      <details className="source-index"><summary>Kết quả theo lớp · M2-H → M2-F</summary>
        <div className="table-scroll"><table><thead><tr><th>Lớp</th><th>Số nhãn</th><th>AP50</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead>
          <tbody>{Object.entries(fClasses).map(([key, val]) => {
            const a = row(hClasses[key]), b = row(val)
            return <tr key={key}><td>{className(key)}</td><td>{amount(b.support, 0)}</td>
              {['ap50','precision','recall','f1'].map(name => <td key={name}>{pct(a[name])} → {pct(b[name])}</td>)}</tr>
          })}</tbody></table></div>
      </details>
    </section>
    <section className="panel research-card"><h2>Bosch · {amount(cohorts.bosch_diagnostic_dev_frames, 0)} ảnh development</h2>
      <p className="muted">Đánh giá chẩn đoán. Test độc lập bị chặn HTTP 403.</p>
      <div className="table-scroll"><table><thead><tr><th>Chỉ số</th><th>M2-H</th><th>M2-F</th></tr></thead>
        <PairRows data={bosch} names={lightMetrics}/></table></div>
      <p className="provenance">M2-F nhận đúng theo màu · {Object.entries(row(bosch.m2f_per_state)).map(([color, value]) =>
        fineName(color) + ' ' + amount(row(value).fine_correct, 0) + '/' + amount(row(value).gt, 0)).join(' · ')}.</p>
    </section>
    <section className="panel research-card"><h2>Biển báo và chi phí huấn luyện</h2>
      <p className="muted">Hai checkpoint biển báo giữ nguyên. Parity lịch sử trên dev {amount(signs.exact_matches, 0)}/{amount(signs.total_frames, 0)} ảnh.</p>
      <dl className="research-counts">
        <dt>Pilot desktop cũ / tối ưu</dt><dd>{amount(hw.baseline_img_s)} → {amount(hw.optimized_pilot_img_s)} ảnh/s</dd>
        <dt>Lượt train cuối · trung bình</dt><dd>{amount(hw.final_mean_epoch_img_s)} ảnh/s</dd>
        <dt>Epoch cuối</dt><dd>{amount(hw.final_last_epoch_img_s)} ảnh/s</dd>
      </dl><p className="provenance">Pilot có khác biệt về cấu hình xử lý dữ liệu, batch, optimizer và biên dịch.</p>
    </section>
    <section className="panel research-card wide"><h2>Benchmark H/F qua Uvicorn TCP</h2>
      <div className="table-scroll"><table><thead><tr><th>Máy</th><th>Profile</th><th>P50 (ms)</th><th>P95 (ms)</th><th>Request/s</th></tr></thead>
        <tbody>{[['Desktop RTX 5060 Ti', desktop], ['Laptop RTX 3050 Ti', laptop]].flatMap(([machine, source]) =>
          Object.entries(row(source)).map(([profile, metric]) => <tr key={String(machine) + profile}>
            <td>{String(machine)}</td><td>{String(row(metric).profile)}</td><td>{amount(row(metric).http_p50_ms)}</td>
            <td>{amount(row(metric).http_p95_ms)}</td><td>{amount(row(metric).throughput_per_s ?? row(metric).throughput_fps)}</td></tr>))}</tbody>
      </table></div>
      {!Object.keys(laptop).length && <p className="muted">Receipt benchmark laptop chưa có.</p>}
    </section>
    <details className="panel research-card wide source-index"><summary>Nguồn và SHA-256 M2-F</summary>
      <p className="muted">Nguồn {String(evidence.source_commit)} · freeze {String(evidence.freeze_commit)}</p>
      {Object.entries(row(evidence.provenance)).map(([key, value]) => <div key={key}>
        <code>{String(row(value).path)}</code><code>{String(row(value).sha256)}</code></div>)}
    </details>
  </>
}
