#!/usr/bin/env python
import torch
from src.model_with_metadata import BiomassModelWithMetadata

print("=" * 60)
print("Testing Checkpoint Loading")
print("=" * 60)

# Create model
model = BiomassModelWithMetadata('efficientnet_b4')
print("✓ Model created successfully")

# Load checkpoint
try:
    state = torch.load('models/efficientnet_b4/fold0.pt', weights_only=False)
    model.load_state_dict(state)
    print("✓ Checkpoint loaded successfully")
except Exception as e:
    print(f"✗ Error loading checkpoint: {e}")
    exit(1)

# Test inference
model.eval()
test_input = torch.randn(1, 3, 512, 512)

with torch.no_grad():
    try:
        output = model(test_input)
        print("\n✓ Inference successful!")
        print("\nOutput predictions:")
        for key, val in output.items():
            print(f"  {key:15} = {val.item():8.4f}")
        
        # Check if predictions are non-zero (sanity check)
        all_vals = [v.item() for v in output.values()]
        non_zero_count = sum(1 for v in all_vals if abs(v) > 0.001)
        print(f"\n✓ Non-zero values: {non_zero_count}/{len(all_vals)}")
        
        if non_zero_count == len(all_vals):
            print("✓ All predictions are non-zero - model is working properly!")
        else:
            print("⚠ Warning: Some predictions are zero - check model training")
            
    except Exception as e:
        print(f"✗ Error during inference: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

print("\n" + "=" * 60)
