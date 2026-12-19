import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from train import OUT, ROOT, YOLO

NMS_IOU = 0.60
MATCH_IOU = 0.50
THRESHOLDS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)


def annotations(result, dataset, split):
    h, w = result.orig_shape
    file = dataset / 'labels' / split / Path(result.path).with_suffix('.txt').name
    target = []
    for line in file.read_text().splitlines():
        digit, x, y, bw, bh = map(float, line.split())
        target.append([int(digit), w*(x-bw/2), h*(y-bh/2), w*(x+bw/2), h*(y+bh/2)])
    return np.array(target, dtype=float).reshape(-1, 5)


def intersection_over_union(a, b):
    left_top = np.maximum(a[:, None, :2], b[None, :, :2])
    right_bottom = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.maximum(0, right_bottom-left_top).prod(axis=2)
    area_a = np.maximum(0, a[:, 2:]-a[:, :2]).prod(axis=1)
    area_b = np.maximum(0, b[:, 2:]-b[:, :2]).prod(axis=1)
    return overlap / np.maximum(1e-9, area_a[:, None]+area_b[None, :]-overlap)


def match(targets, predictions):
    overlap = intersection_over_union(targets[:, 1:], predictions[:, :4])
    valid = overlap >= MATCH_IOU
    # Prioritize the number of qualifying matches, then their total IoU.
    values = np.where(valid, overlap + max(overlap.shape), 0)
    row, col = linear_sum_assignment(values, maximize=True)
    return [(i, j) for i, j in zip(row, col) if valid[i, j]]


def evaluate_at(items, conf, include_errors=False):
    counters = [Counter() for _ in range(10)]
    errors = []
    for name, targets, detections in items:
        predictions = detections[detections[:, 4] >= conf]
        pairs = match(targets, predictions)
        seen_gt, seen_pred = set(), set()
        for i, j in pairs:
            seen_gt.add(i)
            seen_pred.add(j)
            expected, predicted = int(targets[i, 0]), int(predictions[j, 5])
            if expected == predicted:
                counters[expected]['correct'] += 1
            else:
                counters[expected]['wrong_as_gt'] += 1
                counters[predicted]['wrong_as_prediction'] += 1
                if include_errors:
                    errors.append([name, 'wrong_class', expected, predicted, float(predictions[j, 4])])
        for i in set(range(len(targets))) - seen_gt:
            digit = int(targets[i, 0])
            counters[digit]['miss'] += 1
            if include_errors:
                errors.append([name, 'miss', digit, '', ''])
        for j in set(range(len(predictions))) - seen_pred:
            digit = int(predictions[j, 5])
            counters[digit]['false_positive'] += 1
            if include_errors:
                errors.append([name, 'false_positive', '', digit, float(predictions[j, 4])])
    totals = sum(counters, Counter())
    tp = totals['correct']
    precision = tp / max(1, tp + totals['false_positive'] + totals['wrong_as_prediction'])
    recall = tp / max(1, tp + totals['miss'] + totals['wrong_as_gt'])
    summary = dict(conf=conf, precision=precision, recall=recall,
                   f1=2 * precision * recall / max(1e-9, precision + recall),
                   correct=tp, wrong_class=totals['wrong_as_gt'], miss=totals['miss'],
                   false_positive=totals['false_positive'])
    return summary, counters, errors


def predict_split(weights, dataset, split, imgsz, device='0'):
    model = YOLO(str(weights))
    paths = sorted(str(p) for p in (dataset / 'images' / split).glob('*.jpg'))
    for start in range(0, len(paths), 8):
        batch = paths[start:start+8]
        for result in model.predict(batch, imgsz=imgsz, conf=min(THRESHOLDS), iou=NMS_IOU,
                                    device=device, max_det=30, stream=True, verbose=False):
            yield Path(result.path).name, annotations(result, dataset, split), result.boxes.data.cpu().numpy()


def write_csv(path, header, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description='选择验证阈值并进行独立测试')
    parser.add_argument('weights', type=Path)
    parser.add_argument('--data', type=Path, default=ROOT/'data'/'data.yaml')
    parser.add_argument('--out', type=Path, default=OUT/'evaluation')
    parser.add_argument('--imgsz', type=int, default=768)
    parser.add_argument('--conf', type=float, default=0.55)
    parser.add_argument('--device', default='0', help='CUDA index or cpu')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.data.read_text(encoding='utf-8'))
    test_split = Path(config['test']).name
    val_data = list(predict_split(args.weights, args.data.parent, 'val', args.imgsz, args.device))
    validation = [evaluate_at(val_data, threshold)[0] for threshold in THRESHOLDS]
    chosen = max(validation, key=lambda row: (row['f1'], -abs(row['conf']-0.25)))
    fields = list(chosen)
    write_csv(args.out/'validation_thresholds.csv', fields, ([row[col] for col in fields] for row in validation))
    settings = {'imgsz':args.imgsz, 'conf':args.conf, 'nms_iou':NMS_IOU, 'matching_iou':MATCH_IOU}
    (args.out/'inference_settings.json').write_text(json.dumps(settings, indent=2)+'\n',encoding='utf-8')
    test_data = list(predict_split(args.weights, args.data.parent, test_split, args.imgsz, args.device))
    fixed, by_digit, errors = evaluate_at(test_data, args.conf, include_errors=True)
    columns = ('correct','wrong_as_gt','miss','false_positive','wrong_as_prediction')
    write_csv(args.out/'test_by_digit.csv', ('digit',*columns), ([d,*[counts[c] for c in columns]] for d, counts in enumerate(by_digit)))
    write_csv(args.out/'test_errors.csv', ('image','error','expected','predicted','confidence'), errors)
    model = YOLO(str(args.weights))
    metrics = model.val(data=str(args.data.resolve()), split='test', imgsz=args.imgsz, batch=8,
                        device=args.device, workers=0, conf=0.001, iou=NMS_IOU, plots=True,
                        project=str(args.out.resolve()), name='test_curves', exist_ok=True)
    results = {'images': len(test_data), 'labels': sum(len(t) for _,t,_ in test_data),
               'fixed_threshold': fixed, 'ultralytics': {k:float(v) for k,v in metrics.results_dict.items()}}
    (args.out/'test_summary.json').write_text(json.dumps(results, indent=2)+'\n',encoding='utf-8')
    if errors:
        paths = [str(args.data.parent/'images'/test_split/name) for name in sorted({e[0] for e in errors})]
        for start in range(0, len(paths), 8):
            model.predict(paths[start:start+8], conf=settings['conf'], iou=NMS_IOU, imgsz=args.imgsz, device=args.device,
                          save=True, project=str(args.out.resolve()), name='error_examples', exist_ok=True, verbose=False)
    print(json.dumps(results))


if __name__ == '__main__':
    main()
