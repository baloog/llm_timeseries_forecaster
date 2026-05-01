"""Quick test script to verify the real weather benchmark setup."""
import sys
from pathlib import Path

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent / 'src'))

print("=" * 80)
print("Testing Real Weather Benchmark Setup")
print("=" * 80)

# Test 1: Check if data files exist
print("\n[1] Checking if processed data files exist...")
# For this script, we're in the project root, so we can directly reference data/
project_root = Path(__file__).parent
data_dir = project_root / 'data' / 'processed'

files_to_check = [
    'real_forecasting_data.npy',
    'real_forecasting_targets.npy',
    'real_classification_data.npy',
    'real_classification_labels.npy'
]

for file in files_to_check:
    file_path = data_dir / file
    if file_path.exists():
        print(f"   ✓ {file}")
    else:
        print(f"   ✗ {file} NOT FOUND")

# Test 2: Load data
print("\n[2] Loading data...")
try:
    import numpy as np
    X_fore = np.load(str(data_dir / 'real_forecasting_data.npy'))
    y_fore = np.load(str(data_dir / 'real_forecasting_targets.npy'))
    print(f"   ✓ Forecasting: X shape {X_fore.shape}, y shape {y_fore.shape}")
except Exception as e:
    print(f"   ✗ Error loading data: {e}")
    sys.exit(1)

# Test 3: Test imports
print("\n[3] Testing imports...")
try:
    from methods.direct_query import DirectQueryForecasting
    print("   ✓ DirectQueryForecasting imported")
    from methods.prompt_design import PromptDesignForecasting
    print("   ✓ PromptDesignForecasting imported")
    from methods.tokenization import TokenizationForecasting
    print("   ✓ TokenizationForecasting imported")
except Exception as e:
    print(f"   ✗ Import error: {e}")
    sys.exit(1)

# Test 4: Test a single method
print("\n[4] Testing Direct Query method...")
try:
    # Use univariate feature (index 4 = daily consumption)
    X_uni = X_fore[:100, :, 4]  # First 100 samples, all timesteps, feature 4
    
    method = DirectQueryForecasting()
    predictions = method.predict_batch(X_uni)
    print(f"   ✓ Predictions made: shape {predictions.shape}")
    print(f"     Sample predictions: {predictions[:5]}")
except Exception as e:
    print(f"   ✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 80)
print("All tests passed! Ready to run full benchmark.")
print("=" * 80)
print("\nRun: python src/run_real_weather_benchmark.py")
