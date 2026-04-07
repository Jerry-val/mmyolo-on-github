_base_ = '../yolov8/yolov8_s_syncbn_fast_8xb16-500e_coco.py'

# LSNet backbone option for YOLOv8-S.
# Change `lsnet_arch` to `lsnet_s` or `lsnet_b` if you want a larger variant.
lsnet_arch = 'lsnet_t'
# Set this to your LSNet-T backbone checkpoint if you want to load pretrained
# weights. We only freeze the backbone when a checkpoint is actually provided,
# so we do not accidentally freeze random initialization.
backbone_checkpoint = None
freeze_lsnet_backbone = True
lsnet_init_cfg = (
    dict(type='Pretrained', checkpoint=backbone_checkpoint)
    if backbone_checkpoint else None)
lsnet_frozen_stages = (
    4 if freeze_lsnet_backbone and backbone_checkpoint else -1)
lsnet_channels = {
    'lsnet_t': [128, 256, 384],
    'lsnet_s': [192, 320, 448],
    'lsnet_b': [256, 384, 512],
}[lsnet_arch]

# Cat dataset settings.
data_root = 'data/cat/'
class_name = ('cat', )
metainfo = dict(classes=class_name)
num_classes = len(class_name)
train_ann_file = 'annotations/trainval.json'
train_data_prefix = 'images/'
val_ann_file = 'annotations/test.json'
val_data_prefix = 'images/'

model = dict(
    backbone=dict(
        _delete_=True,
        type='LSNetBackbone',
        arch=lsnet_arch,
        init_cfg=lsnet_init_cfg,
        out_indices=(1, 2, 3),
        frozen_stages=lsnet_frozen_stages,
        norm_eval=True),
    neck=dict(
        in_channels=lsnet_channels,
        out_channels=lsnet_channels,
        widen_factor=1.0),
    bbox_head=dict(
        head_module=dict(
            num_classes=num_classes,
            in_channels=lsnet_channels,
            widen_factor=1.0)),
    train_cfg=dict(
        assigner=dict(
            num_classes=num_classes)))

train_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file=train_ann_file,
        data_prefix=dict(img=train_data_prefix)))

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        metainfo=metainfo,
        ann_file=val_ann_file,
        data_prefix=dict(img=val_data_prefix)))

test_dataloader = val_dataloader

val_evaluator = dict(ann_file=data_root + val_ann_file)
test_evaluator = val_evaluator
