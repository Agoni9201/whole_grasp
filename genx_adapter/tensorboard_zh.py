"""Build a Chinese TensorBoard overview from existing logs, without running training."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboardX import SummaryWriter


RUN_NAMES = {'E2': 'E2_从零训练', 'E3': 'E3_原M1微调'}
TAGS = {
    'train_loss': '01_主要误差/训练总损失',
    'val_loss': '01_主要误差/验证总损失',
    'train_position_mse': '01_主要误差/训练位置MSE',
    'val_position_mse': '01_主要误差/验证位置MSE',
    'train_rotation_mse': '01_主要误差/训练旋转MSE',
    'val_rotation_mse': '01_主要误差/验证旋转MSE',
    'train_residual_l2': '02_残差与原模型/训练Adapter残差范数',
    'val_residual_l2': '02_残差与原模型/验证Adapter残差范数',
    'train_base_noise_l2': '02_残差与原模型/训练GenX预测范数',
    'val_base_noise_l2': '02_残差与原模型/验证GenX预测范数',
    'learning_rate': '03_优化过程/本轮学习率',
    'next_learning_rate': '03_优化过程/下轮学习率',
    'max_grad_norm_before_clip': '03_优化过程/最大梯度范数_裁剪前',
    'mean_grad_norm_before_clip': '03_优化过程/平均梯度范数_裁剪前',
    'optimizer_steps': '03_优化过程/累计更新步数',
}
LAYOUT = {'01_训练与验证对照': {
    '总损失_越低越好': ['Multiline', [TAGS['train_loss'], TAGS['val_loss']]],
    '位置误差_越低越好': ['Multiline', [TAGS['train_position_mse'], TAGS['val_position_mse']]],
    '旋转误差_越低越好': ['Multiline', [TAGS['train_rotation_mse'], TAGS['val_rotation_mse']]],
}, '02_优化与修正幅度': {
    'Adapter残差范数_不是越小越好': ['Multiline', [TAGS['train_residual_l2'], TAGS['val_residual_l2']]],
    '冻结GenX噪声预测范数_参考量': ['Multiline', [TAGS['train_base_noise_l2'], TAGS['val_base_noise_l2']]],
    '实际学习率': ['Multiline', [TAGS['learning_rate']]],
}}


def load_events(path):
    return EventAccumulator(str(path), size_guidance={'scalars': 0}).Reload()


def convert_once(source, output):
    source, output = source.resolve(), output.resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Chinese overview must be separate from the source log directory')
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / 'status.json'
    previous = json.loads(status_path.read_text()) if status_path.exists() else {}
    result = {}
    for method, label in RUN_NAMES.items():
        origin = source / method / 'tensorboard'
        source_events = load_events(origin) if origin.exists() else None
        tags = set(source_events.Tags()['scalars']) if source_events else set()
        destination = output / label
        existing = load_events(destination) if destination.exists() else None
        last_steps = {tag: max(e.step for e in existing.Scalars(tag))
                      for tag in existing.Tags()['scalars']} if existing else {}
        additions, all_epochs = [], []
        total_points = 0
        for original, chinese in TAGS.items():
            tag = 'validation/' + original
            if tag not in tags:
                continue
            entries = source_events.Scalars(tag)
            total_points += len(entries)
            all_epochs.extend(e.step for e in entries)
            additions.extend((chinese, e) for e in entries if e.step > last_steps.get(chinese, -1))
        status = {'实验名称': label, '原始指标数': len(tags), '概览数据点数': total_points,
                  '最新轮次': max(all_epochs) if all_epochs else None,
                  '状态': '已写入训练指标' if tags else '尚无训练指标，不能绘制曲线'}
        if additions or not destination.exists() or previous.get(method) != status:
            with SummaryWriter(str(destination), flush_secs=1) as writer:
                writer.add_custom_scalars(LAYOUT)
                writer.add_text('使用说明/实验状态', f"{label}：{status['状态']}。原始日志只读；本视图不启动训练。", 0)
                for tag, event in additions:
                    writer.add_scalar(tag, event.value, event.step, walltime=event.wall_time)
        result[method] = status
    status_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('genx_adapter/outputs/round2'))
    parser.add_argument('--output', type=Path, default=Path('genx_adapter/outputs/round2_zh'))
    parser.add_argument('--watch', action='store_true', help='Periodically mirror new scalar points, without training.')
    parser.add_argument('--serve', action='store_true', help='Watch logs and serve TensorBoard on a separate local port.')
    parser.add_argument('--port', type=int, default=6007)
    parser.add_argument('--interval', type=float, default=5)
    args = parser.parse_args()
    if args.interval < 1:
        parser.error('--interval must be >= 1 second')
    if not 1 <= args.port <= 65535:
        parser.error('invalid port')
    server, previous_status = None, None
    try:
        while True:
            status = convert_once(args.source, args.output)
            if status != previous_status:
                print(json.dumps(status, ensure_ascii=False), flush=True)
                previous_status = status
            if args.serve and server is None:
                server = subprocess.Popen([sys.executable, '-m', 'tensorboard.main',
                    '--logdir', str(args.output.resolve()), '--host', '127.0.0.1', '--port', str(args.port),
                    '--window_title', 'GenX Adapter 中文训练概览', '--reload_interval', str(args.interval)])
                print(f'中文实验名与指标概览：http://127.0.0.1:{args.port}，按 Ctrl+C 退出。', flush=True)
            if server is not None and server.poll() is not None:
                raise SystemExit('TensorBoard已退出，请检查上方信息或更换 --port。')
            if not (args.watch or args.serve):
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == '__main__':
    main()
