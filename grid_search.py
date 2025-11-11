import torch
import numpy as np
import itertools
from pathlib import Path
from train_cd import train

def grid_search(
    param_grid,
    base_config=None,
    output_dir='grid_search_results',
    save_models=False
):
    """
    Run grid search over hyperparameters.

    Args:
        param_grid: dict mapping parameter names to lists of values
        base_config: dict of default parameter values
        output_dir: directory to save results
        save_models: whether to save model checkpoints

    Returns:
        results: list of dicts with params and metrics
    """
    if base_config is None:
        base_config = {
            'batch_size': 128,
            'num_epochs': 1000,
            'lr': 1e-3,
            'langevin_steps': 30,
            'toy_type': 'gmm',
        }

    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    # Generate all combinations
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    combinations = list(itertools.product(*param_values))

    print(f"Running {len(combinations)} experiments")
    print(f"Parameters: {param_names}")
    print()

    results = []

    for idx, values in enumerate(combinations):
        # Build config for this run
        config = base_config.copy()
        config.update(dict(zip(param_names, values)))

        # Set noise scale relative to step size if not explicitly set
        if 'langevin_noise_scale' not in config and 'langevin_step_size' in config:
            # Common heuristic: noise_scale = sqrt(2 * step_size)
            config['langevin_noise_scale'] = np.sqrt(2 * config['langevin_step_size'])

        # Set save path
        param_str = '_'.join(f"{k}={v}" for k, v in zip(param_names, values))
        config['save_path'] = str(output_dir / f"run_{idx:03d}_{param_str}.png")

        if save_models:
            config['model_path'] = str(output_dir / f"model_{idx:03d}_{param_str}.pt")

        print(f"[{idx+1}/{len(combinations)}] Running: {param_str}")

        # Run training
        try:
            metrics = train(**config)
            result = {
                'run_id': idx,
                'params': dict(zip(param_names, values)),
                'config': config,
                'metrics': metrics,
                'status': 'success'
            }
        except Exception as e:
            print(f"  ERROR: {e}")
            result = {
                'run_id': idx,
                'params': dict(zip(param_names, values)),
                'config': config,
                'error': str(e),
                'status': 'failed'
            }

        results.append(result)
        print(f"  Status: {result['status']}")
        if 'metrics' in result:
            print(f"  Final loss: {result['metrics'].get('final_loss', 'N/A'):.4f}")
        print()

    # Save results summary
    import json
    summary_path = output_dir / 'results_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"Results saved to {summary_path}")

    return results


def analyze_results(results_path='grid_search_results/results_summary.json'):
    """Load and analyze grid search results."""
    import json
    import pandas as pd

    with open(results_path, 'r') as f:
        results = json.load(f)

    # Convert to DataFrame
    rows = []
    for r in results:
        if r['status'] == 'success':
            row = r['params'].copy()
            row.update(r['metrics'])
            rows.append(row)

    df = pd.DataFrame(rows)

    # Sort by final loss
    if 'final_loss' in df.columns:
        df_sorted = df.sort_values('final_loss')
        print("Top 5 configurations by final loss:")
        print(df_sorted.head())

    return df


if __name__ == '__main__':
    # Example: grid search over alpha and langevin step size
    param_grid = {
        'alpha': [1.0, 2.0, 5.0],
        'langevin_step_size': [0.001, 0.005, 0.01],
        'langevin_steps': [60, 90, 120]
    }

    # Optional: customize base config
    base_config = {
        'batch_size': 128,
        'num_epochs': 800,  # Reduce for faster testing
        'lr': 1e-3,
        'langevin_steps': 30,
        'toy_type': 'gmm',
    }

    results = grid_search(
        param_grid=param_grid,
        base_config=base_config,
        output_dir='grid_search_results/gs_3',
        save_models=False
    )

    # Analyze results
    df = analyze_results()
