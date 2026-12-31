"""Emergency lane violation demo. Run: python app.py"""
import os
import subprocess
import tempfile

import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
model = YOLO(os.path.join(HERE, 'model', 'best.pt'))
names = model.names
CONF = 0.25
IMAGE_SIZE = 640


def detect(img, conf=CONF):
    r = model.predict(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), conf=conf, imgsz=IMAGE_SIZE, verbose=False)[0]
    out = img.copy()
    line = max(2, out.shape[1] // 250)
    cars, lane, best = [], None, 0
    for c, box, s in zip(r.obb.cls.int().tolist(), r.obb.xyxyxyxy.cpu().numpy(), r.obb.conf.tolist()):
        if names[c] == 'car':
            cars.append(box)
        elif s > best:                       # keep the most confident lane
            lane, best = box, s

    if lane is not None:
        layer = out.copy()
        cv2.fillPoly(layer, [lane.astype(int)], (0, 220, 90))
        out = cv2.addWeighted(layer, 0.3, out, 0.7, 0)

    violations = 0
    for box in cars:
        x1, y1 = box.min(0); x2, y2 = box.max(0)
        top = y2 - (y2 - y1) / 3
        wheels = np.float32([[x1, top], [x2, top], [x2, y2], [x1, y2]])
        inside = 0
        if lane is not None:
            inside = cv2.intersectConvexConvex(wheels, cv2.convexHull(np.float32(lane)))[0] / ((x2 - x1) * (y2 - top) + 1e-9)
        bad = inside >= 0.40
        violations += bad
        color = (255, 40, 40) if bad else (60, 140, 255)
        cv2.polylines(out, [box.astype(int)], True, color, line)
        if bad:
            cv2.putText(out, 'VIOLATION', (int(x1), max(18, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        out.shape[1] / 1100, color, line)
    return out, f'Cars: {len(cars)} | Emergency lane: {"yes" if lane is not None else "no"} | Violations: {violations}'

def on_image(img, conf):
    return detect(img, conf) if img is not None else (None, 'Upload an image')

def on_video(path, conf):
    if not path:
        return None
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))
    folder = tempfile.mkdtemp()
    writer = cv2.VideoWriter(f'{folder}/raw.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for _ in range(900):                     # 900 frames maximum
        ok, frame = cap.read()
        if not ok:
            break
        out, text = detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), conf)
        cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, w / 1200, (255, 255, 0), 2)
        writer.write(cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    cap.release(); writer.release()
    # change the format so the browser can play it
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', f'{folder}/raw.mp4', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                    '-vcodec', 'libx264', '-pix_fmt', 'yuv420p', f'{folder}/result.mp4'], check=True)
    return f'{folder}/result.mp4'

with gr.Blocks(title='Emergency Lane Detection') as app:
    gr.Markdown('# Emergency Lane Detection')
    conf = gr.Slider(0.05, 0.9, 0.25, step=0.05, label='Confidence')
    with gr.Tab('Image'):
        img_in = gr.Image(type='numpy')
        img_btn = gr.Button('Detect')
        img_out = gr.Image()
        img_text = gr.Textbox(label='Result')
        img_btn.click(on_image, [img_in, conf], [img_out, img_text])
    with gr.Tab('Video'):
        vid_in = gr.Video()
        vid_btn = gr.Button('Detect')
        vid_out = gr.Video()
        vid_btn.click(on_video, [vid_in, conf], vid_out)

if __name__ == '__main__':
    app.launch(share=os.environ.get('SHARE') == '1')
