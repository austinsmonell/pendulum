import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from cascade_env import CascadedRefEnv


def main():
    parser = argparse.ArgumentParser(
        description="Train the RL outer loop (reference-setpoint) for the cascade.")
    parser.add_argument("--timesteps", type=int, default=5_000_000)
    parser.add_argument("--target", type=float, default=(0.5, 0.0), help="base target (rev)")
    parser.add_argument("--ref-span", type=float, default=1.0,
                        help="position-target range: target +/- this (rev)")
    parser.add_argument("--vel-span", type=float, default=1.0,
                        help="velocity-target range: +/- this (rev/s)")
    parser.add_argument("--outer-period", type=int, default=10,
                        help="inner LQR ticks per outer RL step")
    parser.add_argument("--max-torque", type=float, default=0.4)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--out", default="ppo_cascade", help="output model (no extension)")
    parser.add_argument("--warmstart", type=bool, default=False)
    args = parser.parse_args()

    env_kwargs = dict(
        base_target=args.target,
        ref_span=args.ref_span,
        vel_span=args.vel_span,
        outer_period=args.outer_period,
        max_torque=args.max_torque,
    )
    env = make_vec_env(CascadedRefEnv, n_envs=args.n_envs, env_kwargs=env_kwargs)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=1024,
        batch_size=256,
        gae_lambda=0.95,
        gamma=0.99,
        learning_rate=3e-4,
        ent_coef=0.01,   # exploration: avoid collapsing to a constant action
    )
    if args.warmstart:
        warmstart_path = args.out
        model = PPO.load(warmstart_path, env=env)

    try:
        print("Training started. Press Ctrl+C to force stop and save.")
        model.learn(total_timesteps=args.timesteps, progress_bar=True)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user!")
    finally:
        # This block always runs, ensuring your model is safely saved
        model.save(args.out)
        print(f"saved model to {args.out}.zip")

if __name__ == "__main__":
    main()
