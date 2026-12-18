import gymnasium as gym

gym.register(
    id="G1-gait", 
    entry_point=f"{__name__}.G1_gait_env:G1GaitEnv",
    disable_env_checker=True,
    kwargs={
        # Environment-Specific Entry Point for Env Cfg Class
        "env_cfg_entry_point": f"{__name__}.G1_gait_env_cfg:G1GaitEnvCfg",
        "rl_ppo_cfg_entry_point": f"{__name__}.cfg:ppo_cfg.yaml",
        "rl_mappo_cfg_entry_point": f"{__name__}.cfg:mappo_cfg.yaml",
    }
)

gym.register(
    id="G1-gait-play", 
    entry_point=f"{__name__}.G1_gait_env:G1GaitEnv",
    disable_env_checker=True,
    kwargs={
        # Environment-Specific Entry Point for Env Cfg Class
        "env_cfg_entry_point": f"{__name__}.G1_gait_env_cfg:G1GaitEnvCfg",
        "rl_ppo_cfg_entry_point": f"{__name__}.cfg:ppo_cfg.yaml",
        "rl_mappo_cfg_entry_point": f"{__name__}.cfg:mappo_cfg.yaml",
    }
)

gym.register(
    id="G1-gait-phase",
    entry_point=f"{__name__}.G1_gait_phase_env:G1GaitPhaseEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.G1_gait_phase_env_cfg:G1GaitPhaseEnvCfg",
        "rl_ppo_cfg_entry_point": f"{__name__}.cfg:ppo_cfg.yaml",
        "rl_mappo_cfg_entry_point": f"{__name__}.cfg:mappo_cfg.yaml",
    },
)

gym.register(
    id="G1-gait-phase-play",
    entry_point=f"{__name__}.G1_gait_phase_env:G1GaitPhasePlayEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.G1_gait_phase_env_cfg:G1GaitPhasePlayEnvCfg",
        "rl_ppo_cfg_entry_point": f"{__name__}.cfg:ppo_cfg.yaml",
        "rl_mappo_cfg_entry_point": f"{__name__}.cfg:mappo_cfg.yaml",
    },
)
