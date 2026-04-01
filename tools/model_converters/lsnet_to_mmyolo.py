import argparse
from collections import OrderedDict

import torch


STAGE_PREFIXES = {
    'blocks1.': 'stages.0.',
    'blocks2.': 'stages.1.',
    'blocks3.': 'stages.2.',
    'blocks4.': 'stages.3.',
}

KEY_REPLACEMENTS = (
    ('.se.fc1.', '.se.conv_reduce.'),
    ('.se.fc2.', '.se.conv_expand.'),
)


def convert_state_dict(src_state_dict):
    dst_state_dict = OrderedDict()
    skipped_keys = []

    for key, value in src_state_dict.items():
        new_key = None

        if key.startswith('head.'):
            skipped_keys.append(key)
            continue

        if key.startswith('patch_embed.4.'):
            new_key = 'stem.2.' + key[len('patch_embed.4.'):]
        elif key.startswith('patch_embed.'):
            # The original LSNet classifier uses a 3-layer patch embedding
            # stem, while the MMYOLO backbone adapts it into a 2-layer stem.
            # The first adapted stem layer has no exact pretrained counterpart.
            skipped_keys.append(key)
            continue
        else:
            for old_prefix, new_prefix in STAGE_PREFIXES.items():
                if key.startswith(old_prefix):
                    new_key = new_prefix + key[len(old_prefix):]
                    break

        if new_key is None:
            skipped_keys.append(key)
            continue

        for old, new in KEY_REPLACEMENTS:
            new_key = new_key.replace(old, new)

        dst_state_dict[new_key] = value

    return dst_state_dict, skipped_keys


def main():
    parser = argparse.ArgumentParser(
        description='Convert original LSNet classification weights to '
                    'an MMYOLO LSNet backbone checkpoint.')
    parser.add_argument('src', help='Source checkpoint path, e.g. pytorch_model.bin')
    parser.add_argument('dst', help='Destination checkpoint path, e.g. lsnet_s_backbone_mmyolo.pth')
    args = parser.parse_args()

    checkpoint = torch.load(args.src, map_location='cpu')
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        src_state_dict = checkpoint['state_dict']
    else:
        src_state_dict = checkpoint

    dst_state_dict, skipped_keys = convert_state_dict(src_state_dict)
    converted = {
        'state_dict': dst_state_dict,
        'meta': {
            'source': args.src,
            'note': (
                'Converted from original LSNet classification weights. '
                'Classification head is dropped and the first adapted stem '
                'layer remains randomly initialized because the MMYOLO '
                'backbone uses a different 2-layer stem.'
            ),
            'skipped_keys': skipped_keys,
        }
    }
    torch.save(converted, args.dst)

    print(f'Converted keys: {len(dst_state_dict)}')
    print(f'Skipped keys: {len(skipped_keys)}')
    print(f'Saved to: {args.dst}')


if __name__ == '__main__':
    main()
