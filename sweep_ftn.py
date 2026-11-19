import wandb

from main_ppo import run_ppo


def train():
    with wandb.init():
        config = wandb.config

        batch_size = config.num_envs * config.num_rollout_steps

        # evaluate about every 10k steps whatever the rollout length (one update = batch_size steps)
        eval_updates_freq = max(1, round(10_000 / batch_size))

        # config_name = (
        #     f"lr={config.learning_rate}_"
        #     f"batch={batch_size}_"
        #     f"ent={config.entropy_loss_coefficient}_"
        #     f"div={config.diversity_scale}_"
        #     f"ep={config.update_epochs}_"
        #     f"advnorm={config.normalize_advantages}"
        # )
        # wandb.run.group = config_name

        run_ppo(
            env_id=config.env_id,
            env_is_discrete=config.env_is_discrete,
            total_timesteps=config.total_timesteps,
            gamma=config.gamma,
            num_rollout_steps=config.num_rollout_steps,
            update_epochs=config.update_epochs,
            learning_rate=config.learning_rate,
            entropy_loss_coefficient=config.entropy_loss_coefficient,
            diversity_scale=config.diversity_scale,
            normalize_advantages=config.normalize_advantages,
            normalize_rewards=config.normalize_rewards,
            normalize_observations=config.normalize_observations,
            eval_updates_freq=eval_updates_freq,
            seed=config.seed,
            use_wandb=True,
            # wandb_group=config_name,
        )


if __name__ == "__main__":
    train()