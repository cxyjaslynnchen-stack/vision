import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from train import OUT, YOLO


def visible_digits(path):
    expected = defaultdict(set)
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            expected[int(row['frame'])].add(int(row['digit']))
    return expected


def main():
    parser = argparse.ArgumentParser(description='对完整视频逐帧推理并保存可视化、逐帧检测和速度')
    parser.add_argument('weights', type=Path)
    parser.add_argument('video', type=Path)
    parser.add_argument('--out', type=Path, default=OUT/'video_inference')
    parser.add_argument('--settings', type=Path, default=OUT/'inference_settings.json')
    parser.add_argument('--device', default='0', help='CUDA index or cpu')
    parser.add_argument('--expected', type=Path, help='可选的 frame,digit CSV，逐帧记录完整进入画面的数字')
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(args.video.resolve()))
    if not capture.isOpened():
        raise RuntimeError(f'无法打开视频 {args.video}')
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    video_out = args.out / (args.video.stem+'_predictions.mp4')
    target = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width,height))
    if not target.isOpened():
        capture.release()
        raise RuntimeError(f'无法保存视频 {video_out}')
    expected = visible_digits(args.expected) if args.expected else {}
    stats = defaultdict(Counter)
    gaps, worst = Counter(), Counter()
    prev_frame = {}
    model = YOLO(str(args.weights))
    options = dict(imgsz=settings['imgsz'], conf=settings['conf'], iou=settings['nms_iou'],
                   device=args.device, verbose=False, max_det=30, rect=True)
    frames = 0
    wall = []
    inference = []
    seen = Counter()
    try:
        # Warm up outside the measurements, using the same original frame dimensions.
        for _ in range(4):
            model.predict(np.zeros((height,width,3),dtype=np.uint8), **options)
        with (args.out/'detections.csv').open('w',encoding='utf-8-sig',newline='') as log:
            writer = csv.writer(log)
            writer.writerow(['frame','seconds','digit','confidence','x1','y1','x2','y2'])
            while True:
                start = perf_counter()
                ok, frame = capture.read()
                if not ok:
                    break
                result = model.predict(frame, **options)[0]
                predicted = set()
                for x1, y1, x2, y2, conf, cls in result.boxes.data.cpu().tolist():
                    digit = int(cls)
                    predicted.add(digit)
                    writer.writerow([frames,round(frames/fps,4),digit,round(conf,6),
                                     round(x1,2),round(y1,2),round(x2,2),round(y2,2)])
                seen.update(predicted)
                for digit in expected.get(frames, ()):
                    stats[digit]['expected'] += 1
                    if digit in predicted:
                        stats[digit]['correct'] += 1
                        gaps[digit] = 0
                    else:
                        gaps[digit] = gaps[digit] + 1 if prev_frame.get(digit) == frames - 1 else 1
                        worst[digit] = max(worst[digit], gaps[digit])
                    prev_frame[digit] = frames
                target.write(result.plot(font_size=18, line_width=2))
                inference.append(sum(result.speed.values()))
                wall.append((perf_counter()-start)*1000)
                frames += 1
    finally:
        capture.release()
        target.release()

    if frames == 0 or (frame_count > 0 and frames != frame_count):
        raise RuntimeError(f'处理不完整 {frames}/{frame_count} 帧')
    if expected and max(expected) >= frames:
        raise RuntimeError('参考标注与视频帧数不一致')
    results = {
        'frames': frames, 'source_fps': fps, 'imgsz': settings['imgsz'], 'conf': settings['conf'],
        'decode_predict_draw_encode_fps': 1000 / float(np.mean(wall)),
        'pipeline_ms_mean': float(np.mean(wall)), 'pipeline_ms_p95': float(np.percentile(wall,95)),
        'preprocess_forward_postprocess_ms_mean': float(np.mean(inference)),
        'frames_with_prediction_by_digit': dict(sorted(seen.items())),
    }
    if expected:
        expected_total = sum(len(digits) for digits in expected.values())
        hits = sum(c['correct'] for c in stats.values())
        results['fully_visible_reference'] = {
            'expected_digit_frames': expected_total, 'correct_digit_frames': hits,
            'recall': hits/expected_total, 'by_digit': {
                str(d): {'expected':c['expected'], 'correct':c['correct'], 'longest_miss_run':worst[d]}
                for d,c in sorted(stats.items())},
        }
    out = args.out/'video_summary.json'
    out.write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(results))


if __name__ == '__main__':
    main()
