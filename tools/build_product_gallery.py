"""Create the publishable sample library from original artwork and new simulator RGB."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from project2_ui.simulator.journey_world import JourneyWorld
from project2_ui.simulator.m4_world import GALLERY_SEED, TrafficWorld

FONT = ImageFont.load_default
ATTRIBUTION = ("TrafficPerception team. MetaDrive 0.4.3 scene render; where present: Nathan Animated 003 by "
               "Renderpeople and Old Bicycle by Tidominer, CC BY 4.0. See demo_gallery/README.md.")
SIGNS = ((0, "Giới hạn 20", "20"), (1, "Giới hạn 30", "30"), (2, "Giới hạn 50", "50"),
         (3, "Giới hạn 60", "60"), (4, "Giới hạn 70", "70"), (5, "Giới hạn 80", "80"),
         (7, "Giới hạn 100", "100"), (8, "Giới hạn 120", "120"),
         (9, "Cấm vượt", "overtake"), (12, "Đường ưu tiên", "priority"), (13, "Nhường đường", "yield"),
         (14, "Dừng (STOP)", "stop"), (15, "Cấm phương tiện", "closed"), (17, "Cấm đi vào", "entry"),
         (18, "Cảnh báo chung", "!"), (33, "Rẽ phải", "right"), (34, "Rẽ trái", "left"),
         (35, "Đi thẳng", "up"), (38, "Đi bên phải", "keep"))
SCENES = (
    ("S01", "Đường thẳng", ["Biển STOP", "Đối tượng nhỏ"], (0, 21, 42)),
    ("S02", "Giao lộ đèn", ["Đèn tín hiệu", "Giao lộ"], (4, 16, 31)),
    ("S03", "Giao thông hỗn hợp", ["Ô tô", "Xe tải", "Người đi bộ", "Xe đạp"], (0, 26, 49)),
    ("J01", "Tuyến hai giao lộ", ["Tuyến đường", "Ô tô", "Giao lộ"], (17, 52, 88)),
)


def sign_art(glyph, index):
    # Original illustration using common German traffic-sign geometry and glyphs.
    img = Image.new("RGB", (192, 192), ("#b4b7b0", "#c5c6bb", "#a5b1b4")[index % 3])
    d = ImageDraw.Draw(img)
    red, blue, white = "#b81822", "#1b5594", "#f6f5ec"
    if glyph in {"yield", "!"}:
        triangle = [(96, 17), (177, 160), (15, 160)]
        if glyph == "yield":
            triangle = [(x, 177 - y + 10) for x, y in triangle]
        d.polygon(triangle, red)
        cx, cy = (96, 102) if glyph == "!" else (96, 80)
        d.polygon([(cx + (x-cx)*.72, cy + (y-cy)*.72) for x, y in triangle], white)
        if glyph == "!":
            d.text((96, 111), "!", "#202525", font=FONT(size=65), anchor="mm")
    elif glyph == "stop":
        d.regular_polygon((96, 96, 82), 8, rotation=22.5, fill=white)
        d.regular_polygon((96, 96, 76), 8, rotation=22.5, fill=red)
        d.text((96, 96), "STOP", white, font=FONT(size=49), anchor="mm")
    elif glyph == "priority":
        d.polygon(((96, 15), (177, 96), (96, 177), (15, 96)), "#27292a")
        d.polygon(((96, 18), (174, 96), (96, 174), (18, 96)), white)
        d.polygon(((96, 35), (157, 96), (96, 157), (35, 96)), "#f8bd2d")
    elif glyph in {"right", "left", "up", "keep"}:
        d.ellipse((15, 15, 177, 177), fill=blue)
        center = (96, 96)
        points = [(76, 145), (116, 145), (116, 85), (143, 85), (96, 40), (49, 85), (76, 85)]
        angle = {"left": -90, "right": 90, "up": 0, "keep": 135}[glyph] * math.pi / 180
        d.polygon([(center[0] + (x-96)*math.cos(angle) - (y-96)*math.sin(angle),
                    center[1] + (x-96)*math.sin(angle) + (y-96)*math.cos(angle)) for x,y in points], white)
    else:
        d.ellipse((15, 15, 177, 177), fill=red)
        if glyph == "entry":
            d.rounded_rectangle((39, 78, 153, 114), radius=3, fill=white)
        else:
            d.ellipse((31, 31, 161, 161), fill=white)
            if glyph.isdecimal():
                d.text((96, 96), glyph, "#232627", font=FONT(size=56 if len(glyph) == 2 else 45), anchor="mm")
            if glyph == "overtake":
                for x, c in ((52, red), (101, "#24282c")):
                    d.rounded_rectangle((x, 70, x+36, 123), radius=10, fill=c)
                    d.rectangle((x+4, 78, x+31, 90), fill=white)
    return img


def light_art(color, version):
    img = Image.new("RGB", (112, 188), ("#b6c4c8", "#506361", "#cfbda7")[version])
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((22+version*4, 4, 91, 183), radius=9, fill=("#272a29", "#191d20", "#403931")[version])
    for index, (state, hue) in enumerate((("red", "#ff3335"), ("yellow", "#ffd025"), ("green", "#49e270"))):
        y = 16 + 56 * index
        d.ellipse((34+version*2, y, 80, y+46), fill="#555756" if state != color else hue)
        if state == color:
            d.ellipse((40+version*2, y+6, 74, y+41), outline="#f0e8b4", width=1)
    return img


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(directory, temporary):
    directory.mkdir(exist_ok=True, parents=True)
    temporary.mkdir(exist_ok=False, parents=True)
    entries = []

    def item(key, name, kind, ext, tags, source, attribution, thumb=None, **details):
        file = directory / f"{key}.{ext}"
        data = dict(id=key, name=name, kind=kind, file=file.name, tags=tags, source=source,
                    split="demo_development", attribution=attribution, sha256=digest(file), bytes=file.stat().st_size,
                    license=("CC BY 4.0 · thuộc tính từng asset upstream" if attribution == ATTRIBUTION else "CC BY 4.0"),
                    **details)
        if thumb:
            data.update(thumbnail=thumb.name, thumbnail_sha256=digest(thumb))
        entries.append(data)

    for scene, title, tags, ticks in SCENES:
        stream = temporary / scene
        stream.mkdir()
        print("render", scene, flush=True)
        world = JourneyWorld(GALLERY_SEED, timing=12) if scene == "J01" else TrafficWorld(scene, GALLERY_SEED)
        try:
            chosen = 0
            for tick in range(105):
                if tick in ticks or tick % 3 == 0:
                    image = world.jpeg()[0]
                    if tick in ticks:
                        key = f"scene-{scene.lower()}-{tick:03d}"
                        (directory / f"{key}.jpg").write_bytes(image)
                        item(key, f"{title} · {tick/10:.1f} s", "image", "jpg", tags, "Camera MetaDrive",
                             ATTRIBUTION, scenario=scene, sim_tick=tick, seed=GALLERY_SEED,
                             **({"map_seed": world.setup["map_seed"]} if scene == "J01" else {}))
                    if tick % 3 == 0:
                        (stream / f"{chosen:04d}.jpg").write_bytes(image)
                        chosen += 1
                if not world.step():
                    raise RuntimeError(f"Gallery episode ended at {tick}: {scene}")
            clip = directory / f"video-{scene.lower()}.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-n", "-framerate", "10/3", "-i", str(stream / "%04d.jpg"),
                            "-vf", "fps=20", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                            str(clip)], check=True)
            thumb = directory / f"scene-{scene.lower()}-{ticks[0]:03d}.jpg"
            item(f"video-{scene.lower()}", f"{title} · bản ghi RGB", "video", "mp4", tags,
                 "Camera MetaDrive", ATTRIBUTION, thumb=thumb, scenario=scene, seed=GALLERY_SEED,
                 **({"map_seed": world.setup["map_seed"]} if scene == "J01" else {}))
        finally:
            world.close()

    for label, name, glyph in SIGNS:
        key = f"sign-{label:02d}"
        sign_art(glyph, label).save(directory / f"{key}.jpg", quality=90)
        family = ("Giới hạn tốc độ" if glyph.isdecimal() else "Hiệu lệnh" if 33 <= label <= 38 else "Biển giao thông")
        item(key, name, "sign", "jpg", [family], "Minh họa do nhóm tạo", "TrafficPerception team", class_id=label)
    for state, translated in (("red", "Đỏ"), ("yellow", "Vàng"), ("green", "Xanh")):
        for style, label in enumerate(("ban ngày", "tối màu", "ánh vàng")):
            key = f"light-{state}-{style}"
            light_art(state, style).save(directory / f"{key}.jpg", quality=90)
            item(key, f"Đèn {translated.lower()} · {label}", "light", "jpg", [translated], "Minh họa do nhóm tạo",
                 "TrafficPerception team", light_state=state)
    (directory / "manifest.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo_gallery"))
    parser.add_argument("--frames", type=Path, default=Path("runs/product_demo/gallery_frames"))
    args = parser.parse_args()
    main(args.output, args.frames)
