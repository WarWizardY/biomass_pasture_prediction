import torch
import sys

print('Testing model checkpoint loading...', flush=True)
sys.stdout.flush()

try:
    from src.model_with_metadata import BiomassModelWithMetadata
    print('✓ Model class imported', flush=True)
    sys.stdout.flush()
    
    # Create model
    m = BiomassModelWithMetadata('efficientnet_b4')
    print('✓ Model instantiated', flush=True)
    sys.stdout.flush()
    
    # Load checkpoint  
    s = torch.load('models/efficientnet_b4/fold0.pt', weights_only=False)
    print(f'✓ Checkpoint loaded from disk ({len(s)} keys)', flush=True)
    sys.stdout.flush()
    
    m.load_state_dict(s)
    print('✓ Checkpoint successfully loaded into model!', flush=True)
    sys.stdout.flush()
    
    # Test with small inference
    print('\nTesting inference (may be slow)...', flush=True)
    sys.stdout.flush()
    
    m.eval()
    with torch.no_grad():
        # Use smaller tensor for speed
        x = torch.randn(1, 3, 224, 224)  # Smaller than 512x512
        y = m(x)
        print('✓ Inference successful!', flush=True)
        print('\nPredictions:', flush=True)
        for k, v in y.items():
            print(f'  {k}: {v.item():.6f}', flush=True)
    
except Exception as e:
    print(f'\n✗ Error: {e}', flush=True)
    import traceback
    traceback.print_exc()
    sys.exit(1)
