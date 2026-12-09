"""Make evaluator audit sheets and an annotated recording from real M4 snapshots."""

import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .m4_transport import sha

FONT = ImageFont.load_default(size=12)


def boxes(image, rows, color):
    draw = ImageDraw.Draw(image)
    for row in rows:
        box = row.get("bbox_xyxy_px")
        if not box:
            continue
        x1, y1, x2, y2 = box
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=1)
        label = row["coarse_class"].replace("traffic_", "")
        fine = row.get("classifier_label", row.get("fine"))
        if fine is not None:
            label += " " + str(fine)
        draw.text((x1, max(0, y1 - 13)), label, fill=color, font=FONT, stroke_fill="black", stroke_width=2)


def inspection_sheets(source, output):
    truths = json.loads((source / "ground_truth.json").read_bytes())
    responses = {}
    for line in (source / "predictions.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        responses[(row["episode"], row["tick"])] = row
    for scene in ("S01", "S02", "S03"):
        rows = [truth for truth in truths if truth["scene"] == scene]
        for start in range(0, len(rows), 10):
            subset = rows[start:start + 10]
            sheet = Image.new("RGB", (1280, 5 * 205 + 32), "#15212b")
            draw = ImageDraw.Draw(sheet)
            draw.text((8, 8), f"{scene} | cyan: visible-box evaluator annotations / amber: M2-F response",
                      fill="white", font=FONT)
            for index, truth in enumerate(subset):
                x, y = (index % 2) * 640, (index // 2) * 205 + 32
                if not truth.get("path"):
                    draw.text((x + 4, y), f"{truth['episode']} tick {truth['tick']} missing", fill="white", font=FONT)
                    continue
                jpeg = source / truth["path"]
                prediction = responses.get((truth["episode"], truth["tick"]))
                assert sha(jpeg.read_bytes()) == truth["sha256"] == prediction["sha256"]
                image = Image.open(jpeg).convert("RGB")
                annotated = image.copy()
                boxes(annotated, [obj for obj in truth["annotations"] if obj["visibility"] == "visible"], "#55f6ec")
                boxes(image, prediction["response"]["detections"], "#ffc472")
                sheet.paste(annotated.resize((320, 180)), (x, y + 16))
                sheet.paste(image.resize((320, 180)), (x + 320, y + 16))
                draw.text((x + 4, y), f"{truth['episode']} tick {truth['tick']:02}", fill="white", font=FONT)
            sheet.save(output / f"audit-{scene}-{start // 10 + 1}.png")


def video(source, output):
    # Replay a fixed prefix of successful analyzed samples in each scene. Playback cadence
    # is for review and deliberately kept separate from camera or inferred frame rate.
    staging = output / "video-frames"
    staging.mkdir(exist_ok=False)
    number = 0
    for scene in ("S02", "S03"):
        for path in sorted(source.glob(scene + "-live-*.json"))[:18]:
            data = json.loads(path.read_bytes())
            image_file = path.with_suffix(".jpg")
            assert sha(image_file.read_bytes()) == data["frame"]["sha256"]
            image = Image.open(image_file).convert("RGB")
            boxes(image, data["response"]["detections"], "#ffc472")
            draw = ImageDraw.Draw(image)
            text = (f"{scene} | real M2-F CUDA result | sim {data['frame']['sim_time_s']:.1f} s | "
                    f"age {data['capture_response_ms']:.0f} ms")
            draw.rectangle((0, 0, 640, 19), fill="#14212a")
            draw.text((7, 2), text, fill="white", font=FONT)
            image.save(staging / f"{number:04d}.png")
            number += 1
    if number:
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-framerate", "2",
                        "-i", str(staging / "%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", str(output / "m4-analyzed-replay.mp4")], check=True)


if __name__ == "__main__":
    root = Path("runs/m4")
    target = root / "visuals"
    target.mkdir(exist_ok=False)
    inspection_sheets(root / "evaluation", target)
    video(root / "soak", target)
