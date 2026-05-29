import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from pendulum_env import PendulumTrackingEnv


def main():
    parser = argparse.ArgumentParser(description="Train a PPO position-tracking controller.")
    parser.add_argument("--timesteps", type=int, default=5_000_000)
    parser.add_argument("--target", type=float, default=0.5, help="target position (rev)")
    parser.add_argument("--dt", type=float, default=0.05, help="control period (s)")
    parser.add_argument("--max-torque", type=float, default=0.4)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--out", default="ppo_pendulum", help="output model path (no extension)")
    parser.add_argument("--warmstart", type=bool, default=False)
    args = parser.parse_args()

    env_kwargs = dict(
        target_pos=args.target,
        dt=args.dt,
        max_torque=args.max_torque,
    )
    env = make_vec_env(PendulumTrackingEnv, n_envs=args.n_envs, env_kwargs=env_kwargs)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=1024,
        batch_size=256,
        gae_lambda=0.95,
        gamma=0.99,
        learning_rate=3e-4,
        ent_coef=0.0,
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
