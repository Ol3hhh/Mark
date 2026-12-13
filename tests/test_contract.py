"""Contract / config tests that do not launch Isaac Sim."""

from __future__ import annotations

import ast
import re

from helpers import ASSETS_DIR, JOINT_NAMES, REPO_ROOT

MARK_V1_ROBOT = REPO_ROOT / "source" / "mark_tasks" / "robots" / "mark_v1.py"
MARK_ENV_CFG = (
    REPO_ROOT
    / "source"
    / "mark_tasks"
    / "tasks"
    / "locomotion"
    / "mark_v1"
    / "mark_env_cfg.py"
)
MARK_INIT = (
    REPO_ROOT
    / "source"
    / "mark_tasks"
    / "tasks"
    / "locomotion"
    / "mark_v1"
    / "__init__.py"
)
SYMMETRY = (
    REPO_ROOT
    / "source"
    / "mark_tasks"
    / "tasks"
    / "locomotion"
    / "mark_v1"
    / "mdp"
    / "symmetry.py"
)
MARK_V2_ROBOT = REPO_ROOT / "source" / "mark_tasks" / "robots" / "mark_v2.py"
MARK_V2_ENV_CFG = (
    REPO_ROOT
    / "source"
    / "mark_tasks"
    / "tasks"
    / "locomotion"
    / "mark_v2"
    / "mark_v2_env_cfg.py"
)
MARK_V2_INIT = (
    REPO_ROOT
    / "source"
    / "mark_tasks"
    / "tasks"
    / "locomotion"
    / "mark_v2"
    / "__init__.py"
)
MARK_V2_SYMMETRY = (
    REPO_ROOT
    / "source"
    / "mark_tasks"
    / "tasks"
    / "locomotion"
    / "mark_v2"
    / "mdp"
    / "symmetry.py"
)
MARK_V3_ROBOT = REPO_ROOT / "source" / "mark_tasks" / "robots" / "mark_v3.py"
MARK_V3_ENV_CFG = (
    REPO_ROOT
    / "source"
    / "mark_tasks"
    / "tasks"
    / "locomotion"
    / "mark_v3"
    / "mark_v3_env_cfg.py"
)
MARK_V3_INIT = (
    REPO_ROOT
    / "source"
    / "mark_tasks"
    / "tasks"
    / "locomotion"
    / "mark_v3"
    / "__init__.py"
)

MARK_V2_JOINT_NAMES = [
    "Spine",
    "Neck_body",
    "Head_neck",
    "Lbody_hip",
    "Rbody_hip",
    "Lhip_shin",
    "Rhip_shin",
    "Lshin_foot",
    "Rshin_foot",
    "Lbody_shoulder",
    "Rbody_shoulder",
    "Lshoulder_upperarm",
    "Rshoulder_upperarm",
    "Lupperarm_forearm",
    "Rupperarm_forearm",
]


def test_mark_v1_usd_asset_exists():
    usd = ASSETS_DIR / "mark_v1.usd"
    assert usd.is_file(), f"Expected committed USD at {usd}"


def test_robot_cfg_usd_path_points_at_assets():
    text = MARK_V1_ROBOT.read_text(encoding="utf-8")
    assert 'parents[3] / "assets" / "mark_v1.usd"' in text


def test_robot_cfg_joint_names_match_expected_set():
    text = MARK_V1_ROBOT.read_text(encoding="utf-8")
    # joint_pos keys in init_state
    found = set(
        re.findall(
            r'"((?:Spine|Lbody_hip|Lhip_shin|Lshin_foot|Rbody_hip|Rhip_shin|Rshin_foot))"',
            text,
        )
    )
    assert found == set(JOINT_NAMES)


def test_symmetry_pairs_cover_leg_joints():
    text = SYMMETRY.read_text(encoding="utf-8")
    tree = ast.parse(text)
    pairs = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_MIRROR_JOINT_PAIRS":
                    pairs = ast.literal_eval(node.value)
    assert pairs is not None
    mirrored = {name for pair in pairs for name in pair}
    expected_legs = {n for n in JOINT_NAMES if n != "Spine"}
    assert mirrored == expected_legs


def test_gym_task_ids_registered_in_init():
    text = MARK_INIT.read_text(encoding="utf-8")
    for task_id in ("Mark-Flat-v1-Train", "Mark-Flat-v1-Play", "Mark-Flat-v1-RA"):
        assert f'id="{task_id}"' in text


def test_check_motion_task_registered_in_init():
    """The walk-eval gate task must reuse the PLAY env cfg (fixed velocity,
    num_envs=1) so check_motion.py evaluates the same conditions as -Play."""
    text = MARK_INIT.read_text(encoding="utf-8")
    assert 'id="Mark-Flat-v1-Check"' in text
    check_block = text.split('id="Mark-Flat-v1-Check"')[1]
    assert "MarkEnvCfg_PLAY" in check_block


def test_env_cfg_uses_split_foot_sensors():
    """Sensor prim paths must use Left_leg and Right_leg."""
    text = MARK_ENV_CFG.read_text(encoding="utf-8")
    assert "left_foot_contact" in text
    assert "right_foot_contact" in text
    assert "Left_leg/Left_foot" in text
    assert "Right_leg/Right_foot" in text
    assert "feet_air_time_positive_biped_split" in text


def test_play_cfg_uses_single_env():
    text = MARK_ENV_CFG.read_text(encoding="utf-8")
    # MarkEnvCfg_PLAY sets num_envs = 1
    assert "class MarkEnvCfg_PLAY" in text
    play_section = text.split("class MarkEnvCfg_PLAY")[1]
    assert "self.scene.num_envs = 1" in play_section


def test_cli_task_choices_match_registered_ids():
    cli = (REPO_ROOT / "scripts" / "cli.py").read_text(encoding="utf-8")
    for task_id in ("Mark-Flat-v1-Train", "Mark-Flat-v1-Play", "Mark-Flat-v1-RA"):
        assert task_id in cli


def test_cli_task_choices_include_check_motion():
    cli = (REPO_ROOT / "scripts" / "cli.py").read_text(encoding="utf-8")
    assert "Mark-Flat-v1-Check" in cli


def test_agent_dispatches_check_motion_task():
    agent = (REPO_ROOT / "scripts" / "agent.py").read_text(encoding="utf-8")
    assert "from check_motion import check_motion" in agent
    assert '"Mark-Flat-v1-Check"' in agent
    assert "sys.exit(0 if passed else 1)" in agent


def test_check_motion_script_defines_pass_fail_thresholds():
    """check_motion.py must exist and expose the walk-eval metrics/thresholds"""
    check_motion = (REPO_ROOT / "motion_tests" / "check_motion.py").read_text(
        encoding="utf-8"
    )
    assert "def check_motion(" in check_motion
    assert "min_survival_rate" in check_motion
    assert "max_mean_lin_vel_error" in check_motion
    assert "time_outs" in check_motion
    assert "return passed" in check_motion


def test_mark_v2_env_cfg_tracks_yaw_and_hip_antiphase():
    text = MARK_V2_ENV_CFG.read_text(encoding="utf-8")
    assert "track_ang_vel_z_world_exp" in text
    assert "track_ang_vel_z_exp = None" not in text
    assert "hip_antiphase_impl" in text
    assert "gait_phase" in text
    assert "gait_contact_match" in text
    assert "swing_foot_height" in text
    assert "preserve_order=True" in text
    assert "MOTION_SYNC_CAP = 0.5" in text
    assert "heading_command = True" in text
    assert "base_height" in text
    assert 'joint_names=[".*body_shoulder", ".*upperarm_forearm"]' in text


def test_mark_v2_usd_asset_exists():
    usd = ASSETS_DIR / "mark_v2.usd"
    assert usd.is_file(), f"Expected USD at {usd}"


def test_mark_v2_robot_cfg_usd_path_points_at_assets():
    text = MARK_V2_ROBOT.read_text(encoding="utf-8")
    assert 'parents[3] / "assets" / "mark_v2.usd"' in text


def test_mark_v2_robot_cfg_joint_names_match_expected_set():
    text = MARK_V2_ROBOT.read_text(encoding="utf-8")
    for name in MARK_V2_JOINT_NAMES:
        assert f'"{name}"' in text
    # Ensure fixed joints are NOT present
    assert "Lforearm_hand" not in text
    assert "Rforearm_hand" not in text
    assert ".*forearm_hand" not in text


def test_mark_v2_symmetry_pairs_cover_bilateral_joints():
    text = MARK_V2_SYMMETRY.read_text(encoding="utf-8")
    tree = ast.parse(text)
    pairs = None
    sign_flips = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if target.id == "_MIRROR_JOINT_PAIRS":
                        pairs = ast.literal_eval(node.value)
                    elif target.id == "_SIGN_FLIP_JOINTS":
                        sign_flips = ast.literal_eval(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "_MIRROR_JOINT_PAIRS" and node.value is not None:
                pairs = ast.literal_eval(node.value)
            elif node.target.id == "_SIGN_FLIP_JOINTS" and node.value is not None:
                sign_flips = ast.literal_eval(node.value)
    assert pairs is not None
    assert sign_flips is not None

    mirrored = {name for pair in pairs for name in pair}
    expected_bilateral = {
        n for n in MARK_V2_JOINT_NAMES if n not in ("Spine", "Neck_body", "Head_neck")
    }
    assert mirrored == expected_bilateral


def test_mark_v2_gym_task_ids_registered_in_init():
    text = MARK_V2_INIT.read_text(encoding="utf-8")
    for task_id in (
        "Mark-Flat-v2-Train",
        "Mark-Flat-v2-SAC-Train",
        "Mark-Flat-v2-Play",
        "Mark-Flat-v2-RA",
        "Mark-Flat-v2-Check",
    ):
        assert f'id="{task_id}"' in text


def test_cli_task_choices_include_mark_v2():
    cli = (REPO_ROOT / "scripts" / "cli.py").read_text(encoding="utf-8")
    for task_id in (
        "Mark-Flat-v2-Train",
        "Mark-Flat-v2-SAC-Train",
        "Mark-Flat-v2-Play",
        "Mark-Flat-v2-RA",
        "Mark-Flat-v2-Check",
    ):
        assert task_id in cli


def test_mark_v2_symmetry_sign_flips_are_only_pseudo_vector_axes():
    """Pitch joints (legs, elbows, *_shoulder_upperarm) swap only; yaw/abduction flip."""
    text = MARK_V2_SYMMETRY.read_text(encoding="utf-8")
    tree = ast.parse(text)
    sign_flips = None
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_SIGN_FLIP_JOINTS"
            and node.value is not None
        ):
            sign_flips = ast.literal_eval(node.value)
    assert sign_flips is not None
    assert set(sign_flips) == {
        "Head_neck",
        "Neck_body",
        "Lbody_shoulder",
        "Rbody_shoulder",
    }


def test_mark_v2_env_cfg_guards_against_lean_and_dominant_leg():
    text = MARK_V2_ENV_CFG.read_text(encoding="utf-8")
    assert "bad_orientation" in text
    assert "lin_vel_z_l2 = None" not in text
    assert "feet_air_time_asymmetry" in text
    assert "speed_gate" in text
    assert "MIN_BASE_HEIGHT_M" in text
    assert "TORSO_BODIES" in text
    assert "Body_.*" in text
    assert "lin_vel_x_performance_levels" in text
    assert "stance_knee" in text
    assert "feet_impact_left" in text
    assert "rel_standing_envs = 0.1" in text


def test_mark_v2_robot_feet_pd_matches_v1_upgrade():
    text = MARK_V2_ROBOT.read_text(encoding="utf-8")
    # Feet actuator block must match mark_v1's upgraded ankle PD.
    assert '"feet": ImplicitActuatorCfg(' in text
    feet_block = text.split('"feet": ImplicitActuatorCfg(')[1].split('"spine":')[0]
    assert "effort_limit_sim=80.0" in feet_block
    assert "stiffness=100.0" in feet_block
    assert "damping=5.0" in feet_block
    assert '"Lbody_hip": radians(5.0)' in text
    assert '"Rbody_hip": radians(5.0)' in text


def test_mark_v2_symmetry_mirrors_gait_phase():
    text = MARK_V2_SYMMETRY.read_text(encoding="utf-8")
    assert '"gait_phase": _mirror_sign([-1.0, -1.0])' in text


def test_mark_v3_usd_asset_exists():
    assert (ASSETS_DIR / "mark_v3.usd").is_file()


def test_mark_v3_robot_cfg_is_passively_driven():
    text = MARK_V3_ROBOT.read_text(encoding="utf-8")
    assert 'parents[3] / "assets" / "mark_v3.usd"' in text
    assert 'joint_names_expr=["wheel_axle"]' in text
    wheel_section = text.split('"wheel": ImplicitActuatorCfg(')[1].split(
        '"pedals": ImplicitActuatorCfg('
    )[0]
    assert "stiffness=0.0" in wheel_section
    assert "pos=(0.0, 0.0, 0.392)" in text


def test_mark_v3_actions_exclude_unicycle_joints():
    text = MARK_V3_ENV_CFG.read_text(encoding="utf-8")
    tree = ast.parse(text)
    actions = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ActionsCfg"
    )
    actions_source = ast.get_source_segment(text, actions)
    assert actions_source is not None
    for passive_joint in (
        "wheel_axle",
        "left_pedal",
        "right_pedal",
        "seat_joint",
    ):
        assert passive_joint not in actions_source


def test_mark_v3_uses_standalone_manager_based_env():
    text = MARK_V3_ENV_CFG.read_text(encoding="utf-8")
    assert "class MarkEnvCfg(ManagerBasedRLEnvCfg)" in text
    assert "LocomotionVelocityRoughEnvCfg" not in text
    assert "left_foot_pedal_contact" in text
    assert "right_foot_pedal_contact" in text


def test_mark_v3_task_ids_registered_and_exposed_by_cli():
    init_text = MARK_V3_INIT.read_text(encoding="utf-8")
    cli_text = (REPO_ROOT / "scripts" / "cli.py").read_text(encoding="utf-8")
    for task_id in (
        "Mark-Flat-v3-Train",
        "Mark-Flat-v3-Play",
        "Mark-Flat-v3-RA",
        "Mark-Flat-v3-Check",
    ):
        assert f'id="{task_id}"' in init_text
        assert task_id in cli_text


def test_mark_v3_check_uses_balance_metrics():
    agent_text = (REPO_ROOT / "scripts" / "agent.py").read_text(encoding="utf-8")
    check_text = (REPO_ROOT / "motion_tests" / "check_balance.py").read_text(
        encoding="utf-8"
    )
    assert "from check_balance import check_balance" in agent_text
    assert 'args_cli.task == "Mark-Flat-v3-Check"' in agent_text
    assert "def check_balance(" in check_text
    assert "mean_tilt_rad" in check_text
    assert "pedal_contact_ratio" in check_text


def test_mark_v2_sac_training_mdp_is_separate_and_ppo_mdp_unchanged():
    """SAC-only shaping lives in MarkEnvCfg_SAC; PPO's MarkEnvCfg keeps the thesis values."""
    text = MARK_V2_ENV_CFG.read_text(encoding="utf-8")
    tree = ast.parse(text)
    levels = None
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "SAC_LIN_VEL_X_LEVELS"
        ):
            levels = ast.literal_eval(node.value)
    assert levels is not None
    # L0 has no near-zero (|v| < 0.1) walking commands; final level = full eval range.
    assert levels[0][1] <= -0.1 and levels[0][0] < levels[0][1]
    assert levels[-1] == (-1.0, 0.0)
    assert "class MarkEnvCfg_SAC(MarkEnvCfg)" in text
    # PPO MDP (MarkEnvCfg) values the existing PPO runs were trained with.
    assert '"window_episodes": 4096' in text
    assert '"promote_success_rate": 0.7' in text
    assert "func=mark_v2_mdp.motion_synchronisation_impl,\n        weight=1.5" in text
    init = MARK_V2_INIT.read_text(encoding="utf-8")
    assert "mark_v2_env_cfg:MarkEnvCfg_SAC" in init
    sh = (REPO_ROOT / "training.sh").read_text(encoding="utf-8")
    assert 'TRAIN_TASK[sac]="Mark-Flat-v2-SAC-Train"' in sh
    assert '--task "${TRAIN_TASK[$algo]}"' in sh


def test_every_cli_train_task_is_dispatched_to_training():
    """A *-Train task missing from agent.py's training branch silently runs random_agent."""
    cli_tree = ast.parse((REPO_ROOT / "scripts" / "cli.py").read_text(encoding="utf-8"))
    train_choices = {
        node.value
        for node in ast.walk(cli_tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.startswith("Mark-")
        and node.value.endswith("-Train")
    }
    assert "Mark-Flat-v2-SAC-Train" in train_choices
    agent_tree = ast.parse((REPO_ROOT / "scripts" / "agent.py").read_text(encoding="utf-8"))
    train_tuples = [
        {e.value for e in node.elts if isinstance(e, ast.Constant)}
        for node in ast.walk(agent_tree)
        if isinstance(node, ast.Tuple)
        and any(
            isinstance(e, ast.Constant) and e.value == "Mark-Flat-v1-Train"
            for e in node.elts
        )
    ]
    assert len(train_tuples) == 1
    assert train_choices <= train_tuples[0]
