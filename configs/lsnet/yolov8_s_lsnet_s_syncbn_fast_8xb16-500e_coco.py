_base_ = '../yolov8/yolov8_s_syncbn_fast_8xb16-500e_coco.py'

lsnet_arch = 'lsnet_s'
lsnet_init_cfg = dict(
    type='Pretrained',
    checkpoint='checkpoints/lsnet_s_backbone_mmyolo.pth')
lsnet_channels = {
    'lsnet_t': [128, 256, 384],
    'lsnet_s': [192, 320, 448],
    'lsnet_b': [256, 384, 512],
}[lsnet_arch]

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
        frozen_stages=-1,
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
