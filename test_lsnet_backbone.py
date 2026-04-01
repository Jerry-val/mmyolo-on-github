"""Standalone test for LSNet backbone (no mmyolo dependencies needed)."""
import torch
import torch.nn as nn
import sys
import os
import types
import importlib

print("=" * 60)
print("LSNet Backbone Standalone Test (no mmyolo deps)")
print("=" * 60)


# ---- Mock external dependencies ----
# Mock BaseModule: accept and ignore init_cfg like the real one does
class FakeBaseModule(nn.Module):
    def __init__(self, init_cfg=None):
        super().__init__()
        self.init_cfg = init_cfg


# Mock mmengine.model.BaseModule
fake_mmengine = types.ModuleType("mmengine")
fake_mmengine_model = types.ModuleType("mmengine.model")
fake_mmengine_model.BaseModule = FakeBaseModule
sys.modules["mmengine"] = fake_mmengine
sys.modules["mmengine.model"] = fake_mmengine_model


# Mock mmyolo.registry.MODELS with a no-op register_module
class FakeRegistry:
    def register_module(self, **kwargs):
        def decorator(cls):
            return cls
        return decorator


# Build the full package hierarchy so relative imports work
backbone_dir = os.path.join(os.getcwd(), "mmyolo", "models", "backbones")

fake_mmyolo = types.ModuleType("mmyolo")
fake_mmyolo.__path__ = [os.path.join(os.getcwd(), "mmyolo")]
sys.modules["mmyolo"] = fake_mmyolo

fake_mmyolo_registry = types.ModuleType("mmyolo.registry")
fake_mmyolo_registry.MODELS = FakeRegistry()
sys.modules["mmyolo.registry"] = fake_mmyolo_registry

fake_mmyolo_models = types.ModuleType("mmyolo.models")
fake_mmyolo_models.__path__ = [os.path.join(os.getcwd(), "mmyolo", "models")]
sys.modules["mmyolo.models"] = fake_mmyolo_models

fake_mmyolo_models_backbones = types.ModuleType("mmyolo.models.backbones")
fake_mmyolo_models_backbones.__path__ = [backbone_dir]
sys.modules["mmyolo.models.backbones"] = fake_mmyolo_models_backbones

# Load ska module into the package
ska_spec = importlib.util.spec_from_file_location(
    "mmyolo.models.backbones.ska",
    os.path.join(backbone_dir, "ska.py"))
ska_module = importlib.util.module_from_spec(ska_spec)
sys.modules["mmyolo.models.backbones.ska"] = ska_module
ska_spec.loader.exec_module(ska_module)

# Load lsnet module into the package
lsnet_spec = importlib.util.spec_from_file_location(
    "mmyolo.models.backbones.lsnet",
    os.path.join(backbone_dir, "lsnet.py"))
lsnet_module = importlib.util.module_from_spec(lsnet_spec)
sys.modules["mmyolo.models.backbones.lsnet"] = lsnet_module
lsnet_spec.loader.exec_module(lsnet_module)

LSNetBackbone = lsnet_module.LSNetBackbone
HAS_TRITON = ska_module.HAS_TRITON

print("\n[OK] Import successful")
print("     SKA using:", "Triton kernel" if HAS_TRITON else "PyTorch fallback")

# ---- Test 1: Build LSNet-T ----
print("\n--- Test 1: Build LSNet-T backbone ---")
model = LSNetBackbone(arch="lsnet_t", out_indices=(1, 2, 3))
model.eval()

total_params = sum(p.numel() for p in model.parameters())
print("Total parameters: {:,} ({:.2f}M)".format(total_params, total_params / 1e6))

# ---- Test 2: Forward pass 640x640 ----
print("\n--- Test 2: Forward pass (1, 3, 640, 640) ---")
x = torch.randn(1, 3, 640, 640)
with torch.no_grad():
    outs = model(x)

print("Number of outputs:", len(outs))
expected_shapes = [(1, 128, 80, 80), (1, 256, 40, 40), (1, 384, 20, 20)]
expected_strides = [8, 16, 32]

all_ok = True
for i, (out, exp_shape, stride) in enumerate(
    zip(outs, expected_shapes, expected_strides)
):
    actual = tuple(out.shape)
    ok = actual == exp_shape
    status = "PASS" if ok else "FAIL"
    print("  Output[{}]: {}  (stride={}x)  [{}]".format(i, actual, stride, status))
    if not ok:
        all_ok = False

# ---- Test 3: Different input size ----
print("\n--- Test 3: Forward pass (2, 3, 416, 416) ---")
x2 = torch.randn(2, 3, 416, 416)
with torch.no_grad():
    outs2 = model(x2)
expected2 = [(2, 128, 52, 52), (2, 256, 26, 26), (2, 384, 13, 13)]
for i, (out, exp) in enumerate(zip(outs2, expected2)):
    actual = tuple(out.shape)
    ok = actual == exp
    status = "PASS" if ok else "FAIL"
    print("  Output[{}]: {}  [{}]".format(i, actual, status))
    if not ok:
        all_ok = False

# ---- Test 4: Gradient flow ----
print("\n--- Test 4: Gradient flow (backward pass) ---")
model.train()
x3 = torch.randn(1, 3, 320, 320, requires_grad=True)
outs3 = model(x3)
loss = sum(o.sum() for o in outs3)
loss.backward()
grad_ok = x3.grad is not None and x3.grad.abs().sum() > 0
print("  Input gradient exists:", grad_ok, "[{}]".format("PASS" if grad_ok else "FAIL"))
if not grad_ok:
    all_ok = False

# ---- Summary ----
print("\n" + "=" * 60)
if all_ok:
    print("ALL TESTS PASSED! LSNet backbone is working correctly.")
else:
    print("SOME TESTS FAILED!")
print("=" * 60)
