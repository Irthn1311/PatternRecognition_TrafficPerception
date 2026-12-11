"""Build the source notebook and execute it against the published aggregates."""

import argparse
import json
from pathlib import Path
from shutil import copytree, ignore_patterns
from tempfile import TemporaryDirectory

import nbformat as nb
from nbclient import NotebookClient


def build():
    markdown = nb.v4.new_markdown_cell
    code = nb.v4.new_code_cell
    return nb.v4.new_notebook(cells=[
        markdown("""# Phân tích khám phá dữ liệu TrafficPerception

EDA hồi cứu cho đồ án Phân tích và Nhận dạng mẫu. Notebook mặc định đọc thống kê đã công bố, có thể chạy trên CPU từ bản clone sạch. Chỉ chạy mã tổng hợp và vẽ/hiển thị. GTSRB và CARLA là bài toán ROI. GTSDB, COCO và Bosch là bài toán phát hiện. Các ảnh gallery và MetaDrive dùng cho minh họa hoặc đánh giá mô phỏng riêng.
"""),
        code("""import csv, json
from pathlib import Path
from IPython.display import SVG, Markdown, display

repo = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'results/eda/summary.json').exists())
eda = repo / 'results/eda'
summary = json.loads((eda / 'summary.json').read_text(encoding='utf-8'))

def table(name, columns, rows=None, limit=25):
    with (eda / name).open(encoding='utf-8', newline='') as stream:
        entries = list(csv.DictReader(stream))
    if rows is not None:
        entries = [r for r in entries if rows(r)]
    lines = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---']*len(columns)) + ' |']
    lines.extend('| ' + ' | '.join(r.get(c,'') or '—' for c in columns) + ' |' for r in entries[:limit])
    display(Markdown(chr(10).join(lines)))

def figure(name):
    display(SVG(filename=str(eda / 'figures' / (name + '.svg'))))

display(Markdown('**Trạng thái** ' + summary['status']))
table('preflight/inventory.csv', ['dataset','stage','split','unit','annotation_rows','valid_boxes','pixel_read','pixel_status'])
"""),
        markdown("""## Phân bố lớp và phân chia tập
Mẫu số là số ROI hoặc số box theo bảng. Các biểu đồ COCO và Bosch của tập khóa lấy từ audit lịch sử; biểu đồ GTSRB, GTSDB và CARLA được dựng từ annotation kiểm tra lại. Tập COCO 12.000 ảnh nằm bên trong tập 29.400 ảnh.
"""),
        code("""for plot in ('01_gtsrb','02_gtsdb','03_coco','04_bosch','05_carla'):
    figure(plot)
"""),
        markdown("""## Hình học, mật độ và chồng lấp
Cạnh ngắn là min(w, h) của tọa độ half-open. Letterbox dùng kích thước và padding đã làm tròn đúng mã TPNet. Mức IoU giữa box cùng ảnh được ghi riêng với xung đột gán tâm lưới. Hàng COCO và Bosch lịch sử có cohort riêng với các tập cuối.
"""),
        code("""for plot in ('06_short_side','07_centers_overlap','08_density'):
    figure(plot)
table('statistics/short_thresholds.csv', ['dataset','stage','split','space','threshold','count','denominator'],
      lambda r: r['space']=='letterbox')
"""),
        markdown("""## Đặc trưng thị giác theo ảnh và ROI
Luma proxy dùng hệ số RGB 0,2126/0,7152/0,0722 trong miền [0,1]. Blur là phương sai Laplacian sau resize bilinear. Bosch và CARLA có khác biệt thành phần lớp; cần xem bảng phân tầng trước khi so sánh hai miền.
"""),
        code("""figure('10_light_roi')
table('statistics/pixels.csv', ['dataset','split','kind','label','metric','n','median'],
      lambda r: r['label']=='all' and r['metric']=='luma_mean')
"""),
        markdown("""## Chất lượng và dữ liệu còn thiếu
So sánh ID dùng namespace của nguồn. Ô trống ở bảng giao nhóm có nghĩa là thiếu metadata nhóm, hoặc phép so sánh tương ứng không áp dụng. GTSDB đọc pixel theo phần nguồn còn trên máy. Kết quả COCO và Bosch lịch sử được bảo lưu ở cohort đã đo.
"""),
        code("""table('preflight/discrepancy.csv', ['dataset','stage','split','metric','expected','observed','status','reason'])
"""),
        markdown("""## Liên hệ với TPNet và thực nghiệm có sẵn
Trong cùng cohort, T1 chọn tầng theo căn bậc hai diện tích; T2 có thể chuyển xuống tầng mịn hơn theo cạnh ngắn; T3 ưu tiên tìm cách gán mỗi hộp rồi bổ sung tối đa ba positive. T0 là đối chứng P2 tại cùng resolution trong phép đo hình học này. Các AP50 lịch sử từ ablation 4.000/1.000 ảnh là 8,927%, 22,785%, 23,572%, 26,706% cho T0–T3; AP không suy ra từ độ phủ hình học.
"""),
        code("""figure('09_assignment')
table('statistics/assignment.csv', ['dataset','split','variant','frames','total_gt','matched_gt','collisions','total_positives'])
"""),
        markdown("""## Kết luận và tái lập
Đọc `docs/EDA_REPORT.md` để lấy kết luận có mẫu số, `docs/EDA_REPORT_INTEGRATION.md` để lấy caption và dàn ý, và `project3_ml/eda/README.md` để chạy lại trên dữ liệu gốc. Khi có manifest cuối của COCO hoặc Bosch, đối chiếu nguồn trước khi bổ sung kết quả. Huấn luyện và suy luận mô hình đều có trạng thái NOT_RUN.
"""),
    ], metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    notebook=build()
    source=Path("project3_ml/notebooks/dataset_eda.ipynb")
    nb.write(notebook,source)
    if args.execute:
        output=Path("results/eda/notebook")
        output.mkdir(parents=True,exist_ok=True)
        # A clean data-free checkout only needs the tracked aggregates and figures.
        with TemporaryDirectory(prefix="trafficperception-eda-") as folder:
            root=Path(folder)
            copytree("results/eda",root/"results/eda",ignore=ignore_patterns("notebook"))
            executed=NotebookClient(notebook,kernel_name="python3",timeout=120,
                                    resources={"metadata":{"path":str(root)}}).execute()
        nb.write(executed,output/"dataset_eda.executed.ipynb")
        cells=[c for c in executed.cells if c.cell_type=="code"]
        receipt={"status":"PASS","code_cells":len(cells),"outputs":sum(len(c.outputs) for c in cells),
                 "training":"NOT_RUN","inference":"NOT_RUN","mode":"isolated_published_aggregates"}
        (output/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
