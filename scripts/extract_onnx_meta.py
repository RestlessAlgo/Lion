#!/usr/bin/env python3
import sys
import onnx

model_path = sys.argv[1] if len(sys.argv) > 1 else 'logs/rsl_rl/lion_flat/2026-01-02_10-18-59/exported/model_1000.onnx'
model = onnx.load(model_path)

print("=== ONNX Model Metadata ===\n")
for prop in model.metadata_props:
    value = prop.value
    if len(value) > 300:
        print(f"{prop.key}: {value[:300]}... (truncated, total length: {len(value)})")
    else:
        print(f"{prop.key}: {value}")

