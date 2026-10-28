
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CBAM(nn.Module):
    """Channel and spatial attention matching equations (9)-(12)."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False), nn.ReLU(inplace=True),
                                 nn.Conv2d(hidden, channels, 1, bias=False))
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        avg = torch.nn.functional.adaptive_avg_pool2d(x, 1)
        mx = torch.nn.functional.adaptive_max_pool2d(x, 1)
        x = x * torch.sigmoid(self.mlp(avg) + self.mlp(mx))
        avg_c = x.mean(1, keepdim=True)
        max_c = x.amax(1, keepdim=True)
        return x * torch.sigmoid(self.spatial(torch.cat((avg_c, max_c), dim=1)))


class AttendedLayer(nn.Module):
    """Preserves YOLO graph routing metadata while wrapping a layer."""
    def __init__(self, original, channels):
        super().__init__()
        self.core = original
        self.attention = CBAM(channels)
        for key in ('i', 'f', 'type', 'np'):
            if hasattr(original, key):
                setattr(self, key, getattr(original, key))

    def forward(self, x):
        return self.attention(self.core(x))


class DynamicConcat(nn.Module):
    """Input-conditioned scale weights followed by concatenation.

    NOTE: This is a trainable dynamic *concatenation* neck, NOT equation (18)'s
    aligned weighted SUM. It preserves YOLO11 neck channel dimensions.
    """
    def __init__(self, original, input_channels, hidden=32):
        super().__init__()
        self.dim = original.d
        self.score = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                          nn.Linear(c, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            for c in input_channels
        ])
        for key in ('i', 'f', 'type', 'np'):
            if hasattr(original, key):
                setattr(self, key, getattr(original, key))

    def forward(self, xs):
        logits = torch.cat([net(x) for net, x in zip(self.score, xs)], dim=1)
        weights = torch.softmax(logits, dim=1)
        n = len(xs)
        return torch.cat([x * (weights[:, j].view(-1, 1, 1, 1) * n)
                          for j, x in enumerate(xs)], dim=self.dim)


def _feature_channels(module):
    """Infer channels for C3k2 output from its final Conv (cv2)."""
    if hasattr(module, 'cv2') and hasattr(module.cv2, 'conv'):
        return module.cv2.conv.out_channels
    raise RuntimeError(f'Cannot infer output channels of {type(module).__name__}')


def customize(model, variant):
    """Mutate YOLO DetectionModel before optimizer is constructed.

    The attention wrappers target YOLO11 C3k2 blocks. DynamicConcat replaces
    two neck concatenations with learned per-image scale gates.
    """
    if variant == 'baseline':
        return model
    layers = model.model
    if variant in ('attention', 'full'):
        for idx, layer in enumerate(layers):
            if type(layer).__name__ == 'C3k2':
                layers[idx] = AttendedLayer(layer, _feature_channels(layer))
    if variant == 'full':
        
        seen = {}
        handles = []
        for idx, layer in enumerate(layers):
            if type(layer).__name__ == 'Concat':
                def record(module, args, idx=idx):
                    seen[idx] = [t.shape[1] for t in args[0]]
                handles.append(layer.register_forward_pre_hook(record))
        was_training = model.training
        model.eval()
        with torch.no_grad():
            model(torch.zeros(1, 3, 640, 640, device=next(model.parameters()).device))
        for handle in handles:
            handle.remove()
        model.train(was_training)
        for idx, chans in seen.items():
            layers[idx] = DynamicConcat(layers[idx], chans)
    return model


def train(args):
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.nn.tasks import DetectionModel

    class DynaXTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = DetectionModel(cfg, nc=self.data['nc'], verbose=verbose)
            if weights:
                model.load(weights)
            return customize(model, args.variant)

    seed_all(args.seed)
    yolo = YOLO(args.weights)
    yolo.train(data=args.data, trainer=DynaXTrainer, imgsz=640, epochs=args.epochs,
               batch=args.batch, seed=args.seed, device=args.device,
               project=args.project, name=f'{args.variant}_seed{args.seed}',
               exist_ok=True, plots=True)
    print('Training finished. Find best.pt under project/name/weights/.')


def evaluate(args):
    from ultralytics import YOLO
    model = YOLO(args.weights)
    metrics = model.val(data=args.data, split='test', imgsz=640, device=args.device,
                        project=args.project, name='evaluation', exist_ok=True)
    print(json.dumps({'mAP50': float(metrics.box.map50),
                      'mAP50_95': float(metrics.box.map),
                      'precision': float(metrics.box.mp),
                      'recall': float(metrics.box.mr)}, indent=2))


def ensemble(args):
    """Experimental matched-vote entropy; not the class-probability entropy of Eq. 20."""
    from ultralytics import YOLO
    models = [YOLO(p) for p in args.models]
    predictions = [m.predict(source=args.source, imgsz=640, conf=args.conf,
                             device=args.device, verbose=False) for m in models]
    if not predictions or not predictions[0]:
        raise ValueError('No images found')
    records = []
    for image_idx in range(len(predictions[0])):
        # Anchor detections on first model; class-agnostic IoU association.
        anchors = predictions[0][image_idx].boxes
        for det_idx in range(len(anchors)):
            anchor = anchors.xyxy[det_idx].cpu().numpy()
            votes = [int(anchors.cls[det_idx].item())]
            for k in range(1, len(models)):
                b = predictions[k][image_idx].boxes
                if len(b) == 0:
                    continue
                boxes = b.xyxy.cpu().numpy()
                tl = np.maximum(boxes[:, :2], anchor[:2])
                br = np.minimum(boxes[:, 2:], anchor[2:])
                inter = np.prod(np.maximum(br-tl, 0), axis=1)
                a1 = np.prod(anchor[2:]-anchor[:2])
                a2 = np.prod(boxes[:, 2:]-boxes[:, :2], axis=1)
                iou = inter / np.maximum(a1+a2-inter, 1e-9)
                best = int(np.argmax(iou))
                if iou[best] >= args.iou:
                    votes.append(int(b.cls[best].item()))
            counts = np.bincount(votes, minlength=args.classes)
            p = counts / counts.sum()
            entropy = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(args.classes))
            records.append({'image': str(predictions[0][image_idx].path),
                            'anchor_box': anchor.tolist(), 'votes': votes,
                            'vote_entropy': entropy,
                            'decision': 'accept' if entropy <= args.tau else 'verify',
                            'matched_models': len(votes)})
    Path(args.output).write_text(json.dumps(records, indent=2))
    print(f'Saved {len(records)} anchored detections to {args.output}')
    print('CAUTION: vote entropy is a proxy; it is NOT predictive entropy from full class distributions.')


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('train')
    p.add_argument('--data', required=True)
    p.add_argument('--weights', default='yolo11s.pt')
    p.add_argument('--variant', choices=['baseline', 'attention', 'full'], default='full')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='0')
    p.add_argument('--project', default='runs/dynax')
    p = sub.add_parser('eval')
    p.add_argument('--weights', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--device', default='0')
    p.add_argument('--project', default='runs/dynax')
    p = sub.add_parser('ensemble')
    p.add_argument('--models', nargs='+', required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--classes', type=int, default=20)
    p.add_argument('--iou', type=float, default=0.5)
    p.add_argument('--tau', type=float, default=0.3)
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--device', default='0')
    p.add_argument('--output', default='ensemble_predictions.json')
    args = parser.parse_args()
    {'train': train, 'eval': evaluate, 'ensemble': ensemble}[args.command](args)


if __name__ == '__main__':
    main()
