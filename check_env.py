"""Check what's installed in the environment."""
import json

results = {}

# Check torch
try:
    import torch
    results['torch'] = torch.__version__
    results['cuda'] = torch.cuda.is_available()
except ImportError:
    results['torch'] = 'NOT FOUND'

# Check mmcv
try:
    import mmcv
    results['mmcv'] = mmcv.__version__
except ImportError:
    results['mmcv'] = 'NOT FOUND'

# Check mmengine
try:
    import mmengine
    results['mmengine'] = mmengine.__version__
except ImportError:
    results['mmengine'] = 'NOT FOUND'

# Check mmdet
try:
    import mmdet
    results['mmdet'] = mmdet.__version__
except ImportError:
    results['mmdet'] = 'NOT FOUND'

# Check mmyolo
try:
    import mmyolo
    results['mmyolo'] = mmyolo.__version__
except ImportError:
    results['mmyolo'] = 'NOT FOUND'

# Check triton
try:
    import triton
    results['triton'] = triton.__version__
except ImportError:
    results['triton'] = 'NOT FOUND'

print(json.dumps(results, indent=2))
