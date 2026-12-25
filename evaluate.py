"""PDF evaluation loop with optional headless execution and JSON output."""
import argparse
import json
from pathlib import Path
import gymnasium as gym
import torch
from train import Agent

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-render', action='store_true')
    parser.add_argument('--model', type=Path, default=ROOT/'a2c.model')
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 3, 5, 7, 9])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    agent = torch.load(args.model, map_location='cpu', weights_only=False)
    env = gym.make('BipedalWalker-v3', hardcore=True, render_mode='rgb_array')
    if not args.no_render:
        import matplotlib.pyplot as plt
    records = []
    try:
        for seed in args.seeds:
            state, _ = env.reset(seed=seed)
            # Deliberately no agent.reset(): match the provided evaluation.
            if not args.no_render:
                fig, ax = plt.subplots()
                img = ax.imshow(env.render())
                ax.axis('off')
                plt.show(block=False)
            total = 0.0
            step = 0
            while True:
                step += 1
                action = agent.select_action(state, eval=True)
                if not env.action_space.contains(action):
                    raise ValueError('Agent returned an invalid action')
                state, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
                if not args.no_render:
                    img.set_data(env.render())
                    ax.set_title(f'seed {seed}, step {step}, total {total:.3f}')
                    plt.pause(.001)
                if terminated or truncated:
                    break
            row = dict(seed=seed, reward=total, steps=step,
                       fall=bool(env.unwrapped.game_over), truncated=bool(truncated))
            records.append(row)
            print(json.dumps(row), flush=True)
            if not args.no_render:
                plt.close(fig)
    finally:
        env.close()
    result = dict(seeds=args.seeds, records=records,
                  mean=sum(r['reward'] for r in records)/len(records))
    print(f"average rewards: {result['mean']:.8f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()

