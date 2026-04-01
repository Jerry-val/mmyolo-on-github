"""Integration test: build full YOLOv8+LSNet model via mmyolo registry."""
import json
import sys

results = {}

# Step 1: Import mmyolo
try:
    import torch
    from mmyolo.registry import MODELS
    from mmyolo.utils import register_all_modules
    register_all_modules()
    results['import'] = 'OK'
except Exception as e:
    results['import'] = str(e)
    print(json.dumps(results))
    sys.exit(1)

# Step 2: Build standalone backbone via registry
try:
    backbone_cfg = dict(
        type='LSNetBackbone',
        arch='lsnet_t',
        out_indices=(1, 2, 3),
        frozen_stages=-1,
        norm_eval=True)
    backbone = MODELS.build(backbone_cfg)
    backbone.eval()
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        outs = backbone(x)
    shapes = [list(o.shape) for o in outs]
    results['backbone_shapes'] = shapes
    expected = [[1,128,80,80],[1,256,40,40],[1,384,20,20]]
    results['backbone_ok'] = shapes == expected
except Exception as e:
    results['backbone_ok'] = False
    results['backbone_err'] = str(e)

# Step 3: Build full detector model from config
try:
    from mmengine.config import Config
    cfg = Config.fromfile(
        'configs/lsnet/'
        'yolov8_s_lsnet_t_syncbn_fast_8xb16-500e_coco.py')
    model_full = MODELS.build(cfg.model)
    model_full.eval()
    results['full_model'] = 'OK'

    # Count params
    total = sum(p.numel() for p in model_full.parameters())
    results['total_params_M'] = round(total / 1e6, 2)
except Exception as e:
    results['full_model'] = str(e)

# Step 4: Forward pass through full model (inference mode)
try:
    from mmengine.structures import InstanceData
    from mmdet.structures import DetDataSample
    import torch

    # Create dummy data sample
    data_sample = DetDataSample()
    data_sample.set_metainfo(dict(
        img_shape=(640, 640),
        ori_shape=(640, 640),
        scale_factor=(1.0, 1.0),
        pad_param=None,
        batch_input_shape=(640, 640),
    ))

    img = torch.randn(1, 3, 640, 640)
    data = dict(inputs=img, data_samples=[data_sample])

    model_full.eval()
    with torch.no_grad():
        # Use backbone + neck only to verify feature flow
        feats = model_full.backbone(img)
        neck_outs = model_full.neck(feats)
    neck_shapes = [list(o.shape) for o in neck_outs]
    results['neck_shapes'] = neck_shapes
    results['inference_ok'] = True
except Exception as e:
    results['inference_ok'] = False
    results['inference_err'] = str(e)

print(json.dumps(results, indent=2))
