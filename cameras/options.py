"""Shared SDK profile and YAML options; CLI overrides YAML defaults."""
import argparse
from pathlib import Path


def add_camera_arguments(p):
    p.add_argument('--config', default=None, help='Optional SDK pipeline YAML; CLI overrides YAML')
    p.add_argument('--camera-backend', choices=('realsense', 'orbbec'), default='realsense')
    p.add_argument('--camera-serial', default=None)
    p.add_argument('--camera-width', type=int, default=640)
    p.add_argument('--camera-height', type=int, default=480)
    p.add_argument('--camera-fps', type=int, default=30)
    p.add_argument('--camera-color-exposure', type=int, default=None,
                   help='Manual Orbbec RGB exposure in device units (100 us on Gemini 335)')
    p.add_argument('--camera-depth-width', type=int, default=None,
                   help='Native depth width; defaults to the color width when omitted')
    p.add_argument('--camera-depth-height', type=int, default=None,
                   help='Native depth height; defaults to the color height when omitted')
    p.add_argument('--camera-depth-fps', type=int, default=None,
                   help='Native depth frame rate; defaults to the color frame rate when omitted')
    p.add_argument('--camera-depth-filters', choices=('off', 'all'), default='off',
                   help='RealSense: SDK filter chain; Orbbec: noise removal only, without hole filling')
    p.add_argument('--camera-timeout', type=float, default=10.)
    p.add_argument('--camera-warmup', type=int, default=30)
    p.add_argument(
        '--camera-depth-preset',
        choices=('high_density', 'unchanged'),
        default='high_density',
        help='High Density depth preset; unchanged leaves the device setting untouched',
    )
    p.add_argument(
        '--camera-emitter-enabled',
        dest='camera_emitter_enabled',
        action='store_true',
        help='Enable the infrared emitter after applying the depth preset',
    )
    p.add_argument(
        '--camera-emitter-disabled',
        dest='camera_emitter_enabled',
        action='store_false',
        help='Disable the infrared emitter after applying the depth preset',
    )
    p.set_defaults(camera_emitter_enabled=None)
    p.add_argument(
        '--camera-laser-power',
        type=float,
        default=None,
        help='D435i laser power in the device-supported range (commonly 0..360)',
    )


def _load_pipeline_yaml(path, _seen=None):
    import yaml
    path = Path(path).expanduser().resolve()
    seen = set() if _seen is None else _seen
    if path in seen:
        raise ValueError(f'Circular config extends: {path}')
    seen.add(path)
    data = yaml.safe_load(path.read_text()) or {}
    base_ref = data.pop('extends', None)
    if not base_ref:
        return data, path.parent
    base_path = Path(base_ref).expanduser()
    if not base_path.is_absolute():
        base_path = (path.parent / base_path).resolve()
    base_data, base_dir = _load_pipeline_yaml(base_path, seen)
    # Resolve relative paths in base before merging child overrides.
    _resolve_yaml_paths(base_data, base_dir)
    _resolve_yaml_paths(data, path.parent)
    merged = dict(base_data)
    for section in ('global_camera', 'wrist_camera', 'genx_adapter', 'grasp', 'servo'):
        if isinstance(base_data.get(section), dict) and isinstance(data.get(section), dict):
            combined = dict(base_data[section])
            combined.update(data[section])
            merged[section] = combined
        elif section in data:
            merged[section] = data[section]
    return merged, path.parent


def _resolve_yaml_paths(data, base_dir):
    wrist = data.get('wrist_camera')
    if isinstance(wrist, dict):
        for key in ('grasp_calib_json', 'servo_calib_json', 'self_mask_calibration'):
            val = wrist.get(key)
            if isinstance(val, str):
                p = Path(val).expanduser()
                wrist[key] = str(p if p.is_absolute() else (base_dir / p).resolve())
    grasp = data.get('grasp')
    if isinstance(grasp, dict):
        for key in ('yolo_weights', 'amodal_weights', 'probabilistic_nbv_config'):
            val = grasp.get(key)
            if isinstance(val, str):
                p = Path(val).expanduser()
                grasp[key] = str(p if p.is_absolute() else (base_dir / p).resolve())
    servo = data.get('servo')
    if isinstance(servo, dict):
        val = servo.get('hand_model')
        if isinstance(val, str):
            p = Path(val).expanduser()
            servo['hand_model'] = str(p if p.is_absolute() else (base_dir / p).resolve())


def apply_pipeline_defaults(p, argv=None):
    probe=argparse.ArgumentParser(add_help=False)
    probe.add_argument('--config')
    opts,_=probe.parse_known_args(argv)
    if not opts.config: return
    path=Path(opts.config).expanduser().resolve()
    data, _ = _load_pipeline_yaml(path)
    _resolve_yaml_paths(data, path.parent)
    if data.get('global_camera',{}).get('enabled',False):
        p.error('Only one wrist camera is supported; disable global_camera')
    wrist=data.get('wrist_camera',{})
    if not wrist.get('enabled',True) or wrist.get('backend','realsense') not in ('realsense', 'orbbec'):
        p.error('Enable a realsense or orbbec wrist SDK backend')
    defaults={}
    for key in ('model', 'lambda_position', 'lambda_rotation'):
        if key in data.get('genx_adapter', {}):
            defaults['genx_adapter_'+key]=data['genx_adapter'][key]
    grasp=data.get('grasp',{})
    for key in (
        'table_plane', 'table_z', 'initial_joints_deg', 'post_grasp_hold_joints_deg',
        'yolo_weights', 'amodal_weights', 'probabilistic_nbv_config',
        'phase', 'execute', 'target_class', 'nero_firmware', 'trajectory_executor', 'save_dir',
        'grasp_generator', 'graspgenx_seed', 'graspgenx_num_grasps', 'graspgenx_topk_per_pass',
        'graspgenx_table_first', 'graspgenx_table_only', 'nero_grasp_refine', 'graspgenx_preload',
        'grasp_reverse_pregrasp_search', 'graspgenx_table_margin', 'graspgenx_table_path_margin',
        'grasp_close_pos_tol', 'grasp_target_valid_plans', 'grasp_movable_contact_classes',
        'grasp_allow_jaw_symmetry_flip', 'grasp_stability_tolerance_delta',
        'active_view', 'active_view_strategy', 'active_multiview_gate', 'active_side_view_count',
        'grasp_required_view_count', 'active_center_height', 'active_center_roll_plan_candidates',
        'active_center_optical_relaxation', 'save_active_raw_views', 'active_capture_settle_seconds',
        'active_path_obstacle_cap', 'motion_path_obstacle_cap', 'table_workspace_crop',
        'table_workspace_margin', 'motion_compact_noise_filter', 'motion_gripper_fringe_filter',
        'enable_clear_obstacle', 'clear_largest_visible_fallback',
        'preview_cloud', 'preview_final_grasp',
    ):
        if key in grasp and grasp[key] is not None:
            defaults[key] = grasp[key]
    for key in (
        'backend', 'serial', 'width', 'height', 'fps', 'timeout', 'warmup', 'color_exposure',
        'depth_width', 'depth_height', 'depth_fps', 'depth_filters',
        'depth_preset', 'emitter_enabled', 'laser_power',
    ):
        if key in wrist: defaults['camera_'+key]=wrist[key]
    mapping={'grasp_calib_json':'calib_json','grasp_convention':'handeye_convention',
             'collision_geometry':'camera_collision_geometry',
             'self_mask':'camera_self_mask','self_mask_calibration':'camera_self_mask_calibration',
             'servo_calib_json':'handeye','servo_convention':'wrist_handeye_convention',
             'servo_mount_frame':'wrist_handeye_mount_frame'}
    for key,dest in mapping.items():
        if wrist.get(key) is not None:
            defaults[dest]=wrist[key]
    # for key in ('target_source','max_linear_vel','max_joint_vel'):
        # if key in data.get('servo',{}): defaults[key]=data['servo'][key]
    servo=data.get('servo',{})
    for key in (
        'target_source','max_linear_vel','max_joint_vel',
        'hand_min_detection_confidence','hand_min_presence_confidence',
        'hand_min_tracking_confidence','hand_depth_radius',
        'hand_min_depth_landmarks','hand_min_depth','hand_max_depth',
        'hand_offset_base','hand_approach_mode',
        'target_filter_alpha','normal_filter_alpha','target_blend_alpha','twist_smooth_alpha',
        'follow_min_qdot','follow_kp_rise_time',
        'hand_camera_center','hand_center_gain','hand_center_max_joint_accel',
        'delivery_distance','gesture_handover','gesture_extra_close_mm',
        'gesture_open_seconds','gesture_close_seconds','gesture_near_tolerance',
        'gesture_stable_seconds','gesture_still_tolerance_mm',
        'gesture_ready_distance','hand_memory_approach',
    ):
        if key in servo:
            defaults[key]=servo[key]
    if servo.get('hand_model') is not None:
        defaults['hand_model']=servo['hand_model']
    known={a.dest for a in p._actions}
    p.set_defaults(**{k:v for k,v in defaults.items() if k in known})
