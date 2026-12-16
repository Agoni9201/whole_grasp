"""Build a data-led Chinese group-meeting deck from existing, audited artifacts.

No model training, native sampling, IK solving or robot access is performed.
Uses project-local python-pptx/reportlab tools and the existing plotting environment.
"""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'genx_adapter/.presentation-tools'))
os.environ.setdefault('MPLCONFIGDIR', str(PROJECT / 'genx_adapter/.presentation-tools/mpl-cache'))
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.util import Pt
from pptx.oxml.xmlchemy import OxmlElement
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
import xlsxwriter

REGULAR = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
CJK = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(CJK)
plt.rcParams.update({'font.family': font_manager.FontProperties(fname=CJK).get_name(),
                     'axes.unicode_minus': False, 'font.size': 12,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#CAD3DE', 'axes.labelcolor': '#45546B',
                     'xtick.color': '#45546B', 'ytick.color': '#45546B',
                     'figure.facecolor': 'white', 'axes.facecolor': 'white',
                     'svg.fonttype': 'path'})
pdfmetrics.registerFont(TTFont('Droid', REGULAR))
pdfmetrics.registerFont(TTFont('Latin', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
pdfmetrics.registerFont(TTFont('LatinBold', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'))

NAVY = '#172B47'
BLUE = '#275DD8'
GREEN = '#159A80'
ORANGE = '#D88B24'
RED = '#BC626B'
INK = '#283A52'
MUTED = '#6A788B'
LIGHT = '#F2F5FA'
LINE = '#DFE5EE'
METHOD_COLORS = {'GenX': '#8794A5', 'E1': '#3F5A87', 'E2': GREEN, 'E3': ORANGE}
CN = {'banana': '香蕉', 'radish': '萝卜', 'cucumber': '黄瓜', 'tomato': '番茄'}


def read_json(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def percent(value, digits=1):
    return f'{100 * value:.{digits}f}%'


def load_facts():
    clean = PROJECT / 'genx_adapter/outputs/clean_20261124'
    rounds = PROJECT / 'genx_adapter/outputs/round2'
    rows = jsonl(clean / 'A_clean_targets.jsonl')
    variants = jsonl(clean / 'all_variants.jsonl')
    summary = read_json(clean / 'summary.json')
    scenes = read_json(clean / 'scene_statistics.json')
    manifest = read_json(clean / 'manifest.json')
    val = read_json(rounds / 'best_inference_20261125/evaluation/metrics.json')
    test = read_json(rounds / 'test_evaluation_20261125/evaluation/metrics.json')
    assert val['complete'] and test['complete']
    assert all(r['split'] != 'test' for r in val['runs'])
    assert all(r['split'] == 'test' for r in test['runs'])
    assert len(rows) == 69 and len(scenes) == 10
    assert len({(r['scene_id'], r['candidate_id']) for r in rows}) == 10
    assert len({r['scene_id'] for r in rows}) == 8
    assert Counter(r['split'] for r in rows) == {'train': 63, 'validation': 5, 'test': 1}
    assert len({r['scene_id'] for r in test['runs']}) == 1
    assert {r['seed'] for r in test['runs']} == {42, 43, 44}
    for sid in {r['scene_id'] for r in rows}:
        assert len({r['split'] for r in rows if r['scene_id'] == sid}) == 1
    training = {m: read_json(rounds / m / 'metrics.json') for m in ('E2', 'E3')}
    histories = {}
    for method in training:
        with (rounds / method / 'validation.csv').open() as handle:
            histories[method] = list(csv.DictReader(handle))
    sources = [clean / n for n in ('A_clean_targets.jsonl', 'all_variants.jsonl', 'summary.json',
                                  'manifest.json', 'scene_statistics.json')]
    sources += [rounds / 'best_inference_20261125/evaluation/metrics.json',
                rounds / 'test_evaluation_20261125/evaluation/metrics.json',
                rounds / 'lambda_selection.compat.json']
    sources += [rounds / m / n for m in ('E2', 'E3') for n in ('metrics.json', 'validation.csv')]
    fingerprints = {str(p.relative_to(PROJECT)): sha256(p.read_bytes()).hexdigest() for p in sources}
    return {'rows': rows, 'variants': variants, 'summary': summary, 'scenes': scenes,
            'manifest': manifest, 'validation': val, 'test': test,
            'training': training, 'histories': histories, 'source_sha256': fingerprints}


def aggregate(records, split, method, strength):
    runs = [r for r in records if r['split'] == split and r['method'] == method and r['strength'] == strength]
    assert len(runs) == 3 and len({r['scene_id'] for r in runs}) == 1
    result = {'method': method, 'strength': strength, 'runs': 3, 'scene_count': 1,
              'seconds': float(np.mean([r['generation_seconds'] for r in runs]))}
    for pool in ('all128', 'top40', 'global_top40'):
        result[pool] = {k: float(np.mean([r[pool][k] for r in runs])) for k in (
            'table_pass_rate', 'endpoint_ik_pass_rate', 'joint_pass_rate', 'joint_unknown_count',
            'genx_score_mean', 'genx_score_top1', 'rotation_diversity_median_deg', 'translation_diversity_median_mm')}
        result[pool].update(confirmed_count=sum(r[pool]['joint_pass_count'] for r in runs),
                            candidate_count=sum(r[pool]['n'] for r in runs),
                            top1_hits=sum(r[pool]['feasible_at_1'] for r in runs),
                            top5_hits=sum(r[pool]['feasible_at_5'] for r in runs))
    return result


def plot_assets(facts, directory):
    directory.mkdir(parents=True, exist_ok=True)
    plots = {}
    def save(name, fig):
        fig.savefig(directory / f'{name}.png', dpi=190, bbox_inches='tight', facecolor='white')
        fig.savefig(directory / f'{name}.svg', bbox_inches='tight', facecolor='white')
        plt.close(fig)
        plots[name] = directory / f'{name}.png'

    objects = ['banana', 'radish', 'cucumber', 'tomato']
    old = [sum(r['object_class'] == obj and r['legacy_M1_record'] for r in facts['rows']) for obj in objects]
    new = [sum(r['object_class'] == obj and not r['legacy_M1_record'] for r in facts['rows']) for obj in objects]
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    y = np.arange(4)
    ax.barh(y, old, color=BLUE, label='原M1合格目标')
    ax.barh(y, new, left=old, color=GREEN, label='新增合格目标')
    for i, (a, b) in enumerate(zip(old, new)):
        if a: ax.text(a / 2, i, str(a), va='center', ha='center', color='white', weight='bold')
        if b: ax.text(a + b / 2, i, str(b), va='center', ha='center', color='white', weight='bold')
        ax.text(a + b + .6, i, str(a + b), va='center', weight='bold', color=INK)
    ax.set(yticks=y, yticklabels=[CN[o] for o in objects], xlabel='合格姿态数量 / 条', xlim=(0, 37))
    ax.invert_yaxis(); ax.legend(loc='lower right', frameon=False); ax.xaxis.grid(alpha=.15)
    ax.set_axisbelow(True); fig.tight_layout(); save('object_counts', fig)

    groups = Counter((r['scene_id'], r['candidate_id']) for r in facts['rows'])
    group_items = sorted(groups.items(), key=lambda item: -item[1])
    alias = {}
    for obj in objects:
        ids = sorted({r['scene_id'] for r in facts['rows'] if r['object_class'] == obj})
        alias.update({sid: CN[obj] + str(i + 1) for i, sid in enumerate(ids)})
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    vals = [v for _, v in group_items]
    ax.bar(range(10), vals, color=[BLUE if i < 2 else '#7AA1D2' for i in range(10)], width=.7)
    for i, value in enumerate(vals): ax.text(i, value + .3, str(value), ha='center', color=INK, weight='bold')
    ax.set(xticks=range(10), xticklabels=[alias[sid] + '\n' + cid.rsplit(':', 1)[-1] for (sid, cid), _ in group_items],
           ylabel='同一原始候选的合格修正条数', ylim=(0, 21))
    ax.yaxis.grid(alpha=.15); ax.set_axisbelow(True); fig.tight_layout(); save('candidate_groups', fig)

    translation = np.array([r['pose_change']['translation_m'] * 1000 for r in facts['rows']])
    rotation = np.array([r['pose_change']['rotation_deg'] for r in facts['rows']])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, values, color, title, unit in zip(axes, (translation, rotation), (BLUE, GREEN),
                                             ('平移修正幅度', '旋转修正幅度'), ('mm', '°')):
        ax.hist(values, bins=12, color=color, alpha=.83, edgecolor='white')
        median, p95 = np.median(values), np.quantile(values, .95)
        ax.axvline(median, color=NAVY, lw=2, label=f'中位数 {median:.2f}{unit}')
        ax.axvline(p95, color=ORANGE, ls='--', lw=2, label=f'P95 {p95:.2f}{unit}')
        ax.set(title=title, xlabel=unit, ylabel='合格目标数量 / 条')
        ax.legend(frameon=False, fontsize=10); ax.yaxis.grid(alpha=.15); ax.set_axisbelow(True)
    fig.tight_layout(); save('pose_changes', fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, method in zip(axes, ('E2', 'E3')):
        rows = facts['histories'][method]
        ax.plot([int(r['epoch']) for r in rows[1:]], [float(r['train_loss']) for r in rows[1:]],
                color=METHOD_COLORS[method], alpha=.3, lw=1, label='训练（每轮重采噪声）')
        ax.plot([int(r['epoch']) for r in rows], [float(r['val_loss']) for r in rows],
                color=METHOD_COLORS[method], lw=2.1, label='验证（固定噪声）')
        best = facts['training'][method]['folds'][0]['best_validation']
        ax.scatter([best['epoch']], [best['val_loss']], s=55, color=NAVY, zorder=5)
        ax.annotate(f"最佳 {best['epoch']}轮 / {best['val_loss']:.4f}",
                    (best['epoch'], best['val_loss']), xytext=(10, 24), textcoords='offset points', fontsize=11,
                    arrowprops={'arrowstyle': '-', 'color': MUTED})
        ax.set(title=f'{method}：' + ('从零训练' if method == 'E2' else '原M1继续微调'), xlabel='Epoch', ylim=(0, .85))
        ax.grid(alpha=.16); ax.legend(frameon=False, fontsize=10)
    axes[0].set_ylabel('位置MSE + 旋转MSE'); fig.tight_layout(); save('training_curves', fig)

    strengths = [.1, .25, .5, .75, 1.]
    lambda_rows = [aggregate(facts['validation']['runs'], 'validation', method, strength)
                   for method in ('E2', 'E3') for strength in strengths]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    for method in ('E2', 'E3'):
        rows = [r for r in lambda_rows if r['method'] == method]
        axes[0].plot(strengths, [100 * r['top40']['joint_pass_rate'] for r in rows], 'o-', color=METHOD_COLORS[method], lw=2, label=method)
        axes[1].plot(strengths, [r['top40']['rotation_diversity_median_deg'] for r in rows], 'o-', color=METHOD_COLORS[method], lw=2, label=method)
    for ax in axes:
        ax.axvline(.75, ls=':', lw=1.8, color=BLUE); ax.set_xticks(strengths); ax.set_xlabel('Adapter强度 λ')
        ax.grid(alpha=.16); ax.legend(frameon=False)
    axes[0].set(title='验证场景：Top-40已确认双通过率', ylabel='%', ylim=(0, 105))
    axes[1].axhline(15, color=MUTED, lw=1, ls='--')
    axes[1].set(title='验证场景：Top-40旋转多样性', ylabel='姿态对旋转差的中位数 / °')
    fig.tight_layout(); save('lambda_tradeoff', fig)

    test_rows = [aggregate(facts['test']['runs'], 'test', method, 0. if method == 'GenX' else .75)
                 for method in ('GenX', 'E1', 'E2', 'E3')]
    fig, ax = plt.subplots(figsize=(8.3, 4.3))
    x = np.arange(4)
    ax.bar(x - .18, [100 * r['all128']['joint_pass_rate'] for r in test_rows], width=.34, color='#98B6DC', label='全部128条')
    bars = ax.bar(x + .18, [100 * r['top40']['joint_pass_rate'] for r in test_rows], width=.34, color=[METHOD_COLORS[r['method']] for r in test_rows], label='原评分Top-40池')
    for i, r in enumerate(test_rows):
        ax.text(i - .18, r['all128']['joint_pass_rate'] * 100 + 2, percent(r['all128']['joint_pass_rate']), ha='center', fontsize=10)
        ax.text(i + .18, r['top40']['joint_pass_rate'] * 100 + 2, percent(r['top40']['joint_pass_rate']), ha='center', fontsize=10, weight='bold')
    ax.set(xticks=x, xticklabels=[r['method'] for r in test_rows], ylabel='已确认桌面与终点IK同时通过 / %', ylim=(0, 108))
    ax.legend(frameon=False, loc='upper left'); ax.yaxis.grid(alpha=.16); ax.set_axisbelow(True)
    fig.tight_layout(); save('test_joint', fig)

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    values = [r['top40']['rotation_diversity_median_deg'] for r in test_rows]
    ax.barh(range(4), values, color=[METHOD_COLORS[r['method']] for r in test_rows])
    for i, value in enumerate(values): ax.text(value + 2, i, f'{value:.1f}°', va='center', weight='bold', color=INK)
    ax.set(yticks=range(4), yticklabels=[r['method'] for r in test_rows], xlabel='Top-40姿态对旋转差的中位数', xlim=(0, 170))
    ax.invert_yaxis(); ax.xaxis.grid(alpha=.15); ax.set_axisbelow(True); fig.tight_layout(); save('test_diversity', fig)

    fig = plt.figure(figsize=(11.8, 3.4))
    for index, obj in enumerate(objects):
        scene_id = next(r['scene_id'] for r in facts['rows'] if r['object_class'] == obj)
        scene = next(s for s in facts['manifest']['scenes'] if s['scene_id'] == scene_id)
        archive = (PROJECT / 'genx_adapter/outputs/clean_20261124' / scene['archive']).resolve()
        with ZipFile(archive) as z:
            points = np.load(BytesIO(z.read(scene['prefix'] + 'object_points.npy')), allow_pickle=False)
            meta = json.loads(z.read(scene['prefix'] + 'scene_meta.json'))
        center = np.array(meta['T_base_genx_centered_camera'])[:3, 3]
        points = (points - center) * 1000
        if len(points) > 3500:
            points = points[np.random.default_rng(42).choice(len(points), 3500, replace=False)]
        ax = fig.add_subplot(1, 4, index + 1, projection='3d')
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=points[:, 2], cmap='viridis', s=1.3, alpha=.8, linewidths=0)
        ax.set_axis_off(); ax.set_title(CN[obj], y=.95, color=INK, fontsize=16)
        span = np.ptp(points, axis=0); ax.set_box_aspect(np.maximum(span, 15))
        ax.view_init(elev=25, azim=-55)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0)
    save('real_pointclouds', fig)
    return plots, test_rows, lambda_rows, group_items


def text_runs(value, bold=False):
    runs = []
    for char in value:
        name = ('LatinBold' if bold else 'Latin') if ord(char) < 0x2E80 else 'Droid'
        if runs and runs[-1][0] == name:
            runs[-1] = (name, runs[-1][1] + char)
        else:
            runs.append((name, char))
    return runs


def measure(value, size, bold=False):
    return sum(pdfmetrics.stringWidth(run, font, size) for font, run in text_runs(value, bold))


def wrapped(text, width, size):
    lines = []
    for paragraph in str(text).split('\n'):
        current = ''
        for char in paragraph:
            if current and measure(current + char, size) > width * .96:
                lines.append(current); current = char
            else:
                current += char
        lines.append(current)
    return '\n'.join(lines)


@dataclass
class Slide:
    title: str
    section: str
    notes: str
    source: str
    elements: list = field(default_factory=list)

    def rect(self, x, y, w, h, color=LIGHT, border=None):
        self.elements.append(('rect', (x, y, w, h, color, border)))

    def text(self, x, y, w, h, text, size=28, color=INK, bold=False, align='left'):
        value = wrapped(text, w, size)
        if len(value.splitlines()) * size * 1.23 > h + 5:
            raise ValueError(f'text exceeds allocated height on {self.title}: {text!r}')
        self.elements.append(('text', (x, y, w, h, value, size, color, bold, align)))

    def image(self, x, y, w, h, path):
        image = Image.open(path)
        scale = min(w / image.width, h / image.height)
        iw, ih = image.width * scale, image.height * scale
        self.elements.append(('image', (x + (w - iw) / 2, y + (h - ih) / 2, iw, ih, path)))

    def line(self, x1, y1, x2, y2, color=LINE, width=2):
        self.elements.append(('line', (x1, y1, x2, y2, color, width)))

    def banner(self, text, color=BLUE):
        self.rect(64, 775, 1472, 58, color)
        self.text(86, 788, 1428, 37, text, size=25, color='#FFFFFF', bold=True)

    def card(self, x, y, w, h, number, label, color=BLUE, detail=''):
        self.rect(x, y, w, h, LIGHT)
        self.rect(x, y, 5, h, color)
        self.text(x + 22, y + 14, w - 40, 94, number, size=66, color=color, bold=True)
        self.text(x + 22, y + 110, w - 40, 52, label, size=25, bold=True)
        if detail: self.text(x + 22, y + 168, w - 40, h - 175, detail, size=21, color=MUTED)

    def table(self, x, y, widths, rows, row_height=54, font_size=24, highlights=()):
        for i, row in enumerate(rows):
            xx = x
            bg = NAVY if i == 0 else '#EAF4F0' if i in highlights else '#F2F5FA' if i % 2 else '#FFFFFF'
            self.rect(x, y + i * row_height, sum(widths), row_height, bg)
            for j, (width, value) in enumerate(zip(widths, row, strict=True)):
                self.text(xx + 14, y + i * row_height + 11, width - 24, row_height - 12,
                          str(value), size=font_size, color='#FFFFFF' if i == 0 else INK,
                          bold=(i == 0 or j == 0), align='left')
                xx += width


def build_slides(f, plots, tests):
    slides = []
    def add(title, section, subtitle, notes, source):
        slide = Slide(title, section, notes, source)
        slide.text(66, 42, 1450, 35, section + '  /  GENX ADAPTER', size=21, color=BLUE, bold=True)
        slide.text(64, 92, 1470, 75, title, size=45, color=NAVY, bold=True)
        if subtitle: slide.text(66, 170, 1465, 48, subtitle, size=25, color=MUTED)
        slides.append(slide)
        return slide
    summary = f['summary']
    s = Slide('GenX具身条件残差Adapter：数据整理与离线验证', '组会汇报',
              '本次主要汇报数据工作：数据从哪里来，哪些可作为可靠训练目标，如何避免同源泄漏，以及新数据训练后的初步离线现象。所有执行相关结论限定为桌面CAD与数值终点IK复现，完整路径与真实抓取尚未证明。', '数据与实验截至2026-11-25；汇报日期2026-11-27')
    slides.append(s)
    s.rect(0, 0, 1600, 900, NAVY)
    s.text(80, 75, 1440, 45, '组会汇报  ·  2026.11.27', 26, '#A7BDD9')
    s.text(80, 175, 1450, 170, 'GenX 具身条件\n去噪残差 Adapter', 67, '#FFFFFF', True)
    s.text(84, 385, 1390, 65, '从采集记录到可靠训练目标，再到同条件完整去噪对照', 31, '#CDD9E9')
    for x, number, label in ((84, '69', '合格人工修正目标'), (580, '10', '原始候选组'), (1076, '63 / 5 / 1', '训练 / 验证 / 测试')):
        s.rect(x, 540, 438, 190, '#233D5B')
        s.text(x + 22, 560, 395, 88, number, 58, '#FFFFFF', True)
        s.text(x + 24, 661, 390, 44, label, 25, '#C6D7E9')
    s.text(85, 804, 1420, 45, '冻结GenX；仅训练694,662参数的Conditional ResMLP；以数据证据限定结论', 23, '#CDD9E9')

    s = add('本轮重点：先把采集记录变成可信的训练目标', '研究目标',
            '目标：让生成过程考虑场景与机械臂条件，减少后续无效筛选和姿态救援。',
            '研究路线保持不变：冻结生成器、编码器和原判别器，仅训练噪声残差Adapter。本轮主要投入数据关联、质量核查、独立性和划分。已有工程闭环，但是否减少实际路径规划开销仍需后续验证。', 'S1 数据清洗报告；S5 当前model.py / train.py / infer.py')
    for x, n, label, detail, color in ((66, '01', '采集与关联', '保留场景、原候选、修正版本\n点云每场引用一次', BLUE),
                                      (442, '02', '清洗与审计', '区分人工确认、IK、路径\n未知标签不补成失败', GREEN),
                                      (818, '03', 'Adapter训练', '原GenX冻结\n真实扩散噪声残差监督', BLUE),
                                      (1194, '04', '同条件验证', '固定128条与40条预算\n配对种子、原评分', ORANGE)):
        s.card(x, 285, 340, 305, n, label, color, detail)
    s.text(86, 655, 1410, 78, '汇报顺序：数据规模 → 标签可信度 → 样本独立性 → 划分 → 训练与离线表现', 29, INK, True)
    s.banner('当前学习的是人工修正且IK可达的抓姿分布，尚无显式约束梯度或新的评分网络。')

    s = add('三种数量必须分开：候选、变体、训练目标', '数据来源',
            '5份采集ZIP，4类物体，10个完整场景；以下三类记录不是同一种统计单位。',
            '原始候选共1280条，即10场每场128条。修正/规划变体160条，包括70条人工实测、7条离线草稿和83条自动规划变体。最终A类69条并不是从1280条直接按分数抽出来的。下方点云来自真实ZIP，只用于观测示意。', 'S1 summary.json / all_variants.jsonl；S2 manifest引用的原始点云')
    for x, n, label, color in ((66, '1,280', '原始GenX候选', BLUE), (566, '160', '修正 / 规划变体', ORANGE), (1066, '69', '最终A类干净目标', GREEN)):
        s.card(x, 245, 466, 180, n, label, color)
    s.text(85, 450, 1430, 50, '160条变体 = 70条人工实测修正 + 7条离线编辑草稿 + 83条自动规划变体', 28, INK, True)
    s.image(80, 505, 1440, 235, plots['real_pointclouds'])
    s.banner('点云为真实采集数据的中心平移示意；示意图不是RGB照片，也没有新增或修改训练记录。')

    s = add('两条数据流分别清洗：69条目标进入A类', '清洗分类',
            'A/B/C/D包含不同记录类型，不能把这些数量直接相加称作“总样本数”。',
            '原始候选流1280=C类1067+D原始213。变体流160=A类69+D变体91。另有4个未形成完整compact场景的中断运行，故D总计308。B为A关联的可靠失败纠正配对，目前0，不是互斥的第五类。', 'S1 summary.json；A/B/C/D四类清单')
    s.text(86, 260, 350, 60, '原始候选流  1,280', 31, NAVY, True)
    s.rect(450, 256, 854.4, 76, '#E8C1BE'); s.rect(1304.4, 256, 170.6, 76, '#DCE3EE')
    s.text(470, 274, 710, 45, 'C：1,067 条明确拒绝 / 失败记录', 27, INK, True)
    s.text(1314, 275, 150, 43, 'D：213', 24, INK, True)
    s.text(86, 382, 350, 60, '修正 / 变体流  160', 31, NAVY, True)
    s.rect(450, 378, 442.0, 76, '#C9E9DD'); s.rect(892, 378, 583, 76, '#E8E0CE')
    s.text(470, 395, 400, 44, 'A：69 条可靠干净目标', 28, INK, True)
    s.text(916, 395, 535, 44, 'D变体：91 条', 28, INK, True)
    s.table(86, 505, [230, 255, 900], [
        ['补充口径', '数量', '含义'], ['B可靠配对', '0', '原始明确失败 → 对应人工修正验证通过'],
        ['D总计', '308', '91条变体 + 213条原始候选 + 4个中断运行']], row_height=62, font_size=25)
    s.banner('C记录保留真实失败来源；IK未复现只记unknown，不据此认定数学不可达。')

    s = add('合格正样本已核实IK，完整执行成功仍未知', '标签与准入',
            'A类69条均通过本轮规定检查；不以逐条真实抓取、闭爪和抬升作为训练准入条件。',
            '人工实测修正70条，坐标、FK和目标位姿桌面检查通过；69条从q_generation_start复现IK，1条求解未复现留D。FK阈值1mm/0.5°，通过记录最大误差约0.0514mm/0.00976°。统一标签中的runtime_executed保持unknown，源记录另存，unknown不等同于未执行。', 'S1 A_clean_targets.jsonl / checks / ik_recheck')
    s.table(74, 255, [375, 275], [
        ['标签', '当前A类口径'], ['manual_refined', 'true：69条'], ['ik_feasible', 'true：69条'],
        ['full_path_feasible', 'unknown'], ['runtime_executed', 'unknown'], ['physical_success', 'unknown']], row_height=61, font_size=25)
    s.text(790, 263, 660, 50, '准入检查链', 31, NAVY, True)
    checks = ['人工可用确认及候选关联', '坐标、旋转矩阵与asset/TCP校验', '实测关节与末端姿态FK一致', '完整开放夹爪目标位姿CAD桌面净空', '从q_generation_start复现终点IK']
    for i, text in enumerate(checks):
        s.rect(790, 333 + i * 66, 675, 52, LIGHT)
        s.text(808, 343 + i * 66, 635, 37, f'{i+1}. {text}', 25)
    s.banner('IK可达是当前正样本定义的一部分；完整路径、实际执行和物理抓取成功必须独立记录。')

    s = add('新增21条合格姿态，但训练集实际只新增15条', '样本构成',
            '69 = 原48 + 新21；其中新增15条进入训练，5条留验证，1条留独立测试。',
            '香蕉25、萝卜31、黄瓜3、番茄10，共69。萝卜新增8条，黄瓜新增3条，番茄新增10条。香蕉和萝卜合计56/69=81.2%，类别明显不均衡。训练目标从48到63，增加31.25%；不能说69条全部用于训练。', 'S1 A_clean_targets.jsonl / legacy_M1_record / split')
    s.image(70, 250, 970, 465, plots['object_counts'])
    s.card(1090, 257, 432, 212, '81.2%', '香蕉 + 萝卜占比', BLUE)
    s.card(1090, 496, 432, 213, '+31.3%', '实际训练目标增幅', GREEN)
    s.banner('当前薄弱覆盖是黄瓜及更多独立场景，不应把同一候选的重复修正当作覆盖扩张。')

    s = add('69条姿态来自10个原始候选，样本相关性很强', '样本独立性',
            '有效数据覆盖8个场景、10个原始候选组；同源修正不是完全独立样本。',
            '旧香蕉g16有18条修正，旧萝卜g1有15条，两个候选就贡献33/69=47.8%的目标。训练按姿态均匀遍历，但报告统计和划分必须保留候选组。69个标注不能据此当作69个独立抓法或独立试验。', 'S1 A_clean_targets.jsonl / scene_id + candidate_id + variant_id')
    s.image(65, 255, 1080, 460, plots['candidate_groups'])
    s.card(1190, 263, 333, 205, '10', '原始候选组', BLUE)
    s.card(1190, 497, 333, 215, '47.8%', '最大两组贡献比例', ORANGE)
    s.banner('分组键保留scene_id + candidate_id，组内所有variant与场景一起进入同一集合。')

    s = add('按完整场景划分63 / 5 / 1，避免同源数据泄漏', '训练／验证／测试',
            '验证和测试各留出完整场景，不随机抽取单条姿态，也不让同候选的修正版本跨集合。',
            '训练6个有A场景、8候选组、63目标；验证1场1候选组5目标；测试1场1候选组1目标。萝卜15:25:33整场验证，番茄16:10:02整场测试。番茄也在训练集中出现，所以是留场景而非未见物体类别验证。10个完整场景中2场A=0，不贡献训练目标。', 'S1 manifest.json / policy.held_out_scenes / split_revision.json')
    s.table(75, 256, [245, 170, 170, 170], [
        ['物体', '训练', '验证', '测试'], ['香蕉', 25, 0, 0], ['萝卜', 26, 5, 0],
        ['黄瓜', 3, 0, 0], ['番茄', 9, 0, 1], ['合计', 63, 5, 1]], row_height=62, font_size=27, highlights=(5,))
    s.rect(920, 260, 600, 185, '#EAF0FC')
    s.text(945, 280, 550, 47, '完整验证场景：萝卜', 29, BLUE, True)
    s.text(945, 339, 550, 85, '11-24 15:25:33\n5条目标 / 1个原始候选组', 26)
    s.rect(920, 476, 600, 185, '#E8F4EE')
    s.text(945, 494, 550, 47, '完整测试场景：番茄', 29, GREEN, True)
    s.text(945, 551, 550, 85, '11-24 16:10:02\n1条目标 / 1个原始候选组', 26)
    s.banner('只用train/validation选权重和λ；单个test场景仅提供初步留场景证据。')

    s = add('人工修正以小幅调整为主，位姿差不是噪声标签', '修正幅度分析',
            '对69条A类目标，统计原GenX位姿到人工修正位姿的平移范数与旋转测地角。',
            '平移中位数17.63mm，P95为57.65mm；旋转中位数12.51°，P95为33.25°。这是几何修正统计，仅说明采集目标如何变化。训练仍从修正后的x0*按原Scheduler加噪，不能直接把两个位姿的差塞进delta epsilon标签。', 'S1 A_clean_targets.jsonl / pose_change；summary.clean_change_*')
    s.image(70, 245, 1460, 433, plots['pose_changes'])
    s.text(100, 701, 1410, 46, '中位修正：17.63 mm / 12.51°     P95：57.65 mm / 33.25°', 31, NAVY, True)
    s.banner('clean target是修正后的x0*；噪声监督标签必须为真实采样eps减去冻结GenX的eps预测。')

    s = add('可靠失败纠正配对B仍为0，下一步优先补证据', '隔离数据与缺口',
            '69条A保留“原始→修正”的对应关系，但其原始位姿没有足够的明确失败证据。',
            'B=0不等于没有保存配对关系，而是不能证明对应原始位姿确实失败。其他fallback位姿失败不能转嫁给该原始候选。D变体91=83自动规划+7草稿+1人工IK未复现，另有213原始记录未知和4个中断run。单起点IK未复现不等于不可达，不要求为首版训练逐条补实抓。', 'S1 B_failure_correction_pairs.jsonl / D_quarantine.jsonl / original_failure_evidence')
    s.table(75, 258, [380, 125, 570], [
        ['待处理记录', '数量', '主要缺口'], ['自动规划变体', 83, '缺人工质量确认'],
        ['离线编辑草稿', 7, '确认、实测关节/TCP证据不足'], ['人工IK未复现', 1, '补种子/解，或实际TRAC-IK复核'],
        ['原始候选未知', 213, '尚无足够的正负判定证据'], ['中断run', 4, '缺完整compact场景']], row_height=64, font_size=25)
    s.rect(1165, 263, 360, 365, '#FFF5E5')
    s.text(1190, 290, 310, 95, 'B = 0', 56, ORANGE, True)
    s.text(1190, 402, 305, 190, '优先采集明确失败原候选\n→对应人工可靠修正\n→同场景、同初始状态证据', 27)
    s.banner('先补齐可靠关联与验证信息；草稿和未知记录不直接混入普通噪声MSE正样本。')

    s = add('只训练0.695M参数，在原GenX去噪步骤中修正', 'Adapter方法',
            'FiLM Conditional ResMLP：3个残差块，隐藏宽度256；原GenX共141.16M参数保持冻结。',
            '状态输入为xt6维加eps_base6维；条件为物体512+环境17+桌面6+关节7+坐标9=551维，再加64维时间编码，经条件MLP产生FiLM调制。训练使用eps真实采样减原预测的残差MSE。没有显式约束梯度或新增评分器；推理使用当次真实物体特征，不能把训练缓存套所有场景。', 'S5 model.py / frozen_genx.training_batch / infer.sample')
    boxes = [(75, 300, 420, 155, '冻结 GenX', '输入当前x_t、t和原生观测\n输出原噪声预测eps_base', BLUE),
             (600, 300, 420, 155, '可训练 Adapter', 'x_t + eps_base + 场景条件\nFiLM ResMLP → delta_eps', GREEN),
             (1125, 300, 395, 155, '原双Scheduler', 'eps_base + λ × delta_eps\n位置 / 旋转分别更新', BLUE)]
    for x, y, w, h, title, detail, color in boxes:
        s.rect(x, y, w, h, LIGHT); s.rect(x, y, w, 5, color)
        s.text(x + 20, y + 22, w - 40, 52, title, 32, color, True)
        s.text(x + 20, y + 86, w - 38, 67, detail, 23)
    for x1, x2 in ((500, 585), (1025, 1110)):
        s.line(x1, 376, x2, 376, BLUE, 4); s.text(x2 - 15, 356, 38, 47, '›', 37, BLUE, True)
    s.rect(75, 520, 1445, 170, '#EDF3FB')
    s.text(100, 540, 1395, 45, '监督：delta_eps* = eps真实采样 − eps_GenX', 32, NAVY, True)
    s.text(100, 602, 1390, 70, '条件551维 = 物体512 + 环境17 + 桌面6 + 关节7 + 坐标9；时间编码另加64维。', 28)
    s.text(100, 706, 1400, 40, 'FiLM：Perez等，AAAI 2018；当前为本工程用原生PyTorch独立实现的条件残差MLP。', 22, MUTED)
    s.banner('当前是数据驱动的去噪残差学习；约束效果必须用最终抓姿与独立任务指标检验。')

    s = add('E2、E3均早停，但最佳验证轮次与分项表现不同', '训练结果',
            '同63条训练、同5条验证；AdamW，batch=8，上限300轮，patience=30，梯度裁剪1.0。',
            'E1为原48条训练40轮的历史末轮基线。E2零初始化lr3e-4，139轮停止，最佳109轮；E3从E1微调lr1e-4，98轮停止，最佳68轮。E2总验证loss较低，E3旋转MSE略低。仅凭早停和loss不能认定生成任务充分收敛。数据和优化预算同时变化，不能把收益全归因于新增数据。', 'S3 E2/E3 validation.csv / metrics.json；M1 metrics.json')
    s.image(70, 235, 1460, 375, plots['training_curves'])
    s.table(85, 627, [180, 240, 200, 285, 285, 240], [
        ['方法', '初始化', '最佳轮', '验证总MSE', '验证旋转MSE', '停止轮'],
        ['E2', '从零', 109, '0.2267', '0.03131', 139], ['E3', '原M1', 68, '0.2407', '0.03016', 98]], row_height=43, font_size=22)
    s.banner('checkpoint按固定验证噪声误差选择；后续用20步生成的真实任务指标再比较。')

    s = add('验证集固定λ=0.75，折中可行率与姿态多样性', '去噪强度选择',
            '6个训练场景 + 1个验证场景完成扫描；λ仅在验证场景决定，未使用测试结果。',
            '扫描0.1/0.25/0.5/0.75/1.0，在一个萝卜验证场景上用42/43/44配对种子。E2 λ.75的Top40双通过81.7%、Top1为3/3、多样性18.8°。E3同强度双通过65.0%、Top1为2/3、多样性25.3°。此为小样本人工折中，并未证明.75是全局最优。E1补同强度基线对照，不由test重选。未测试的E2/E3 λ0点不补0。', 'S4 validation metrics；lambda_selection.compat.json')
    s.image(70, 236, 1460, 410, plots['lambda_tradeoff'])
    s.table(95, 653, [180, 195, 260, 280, 230, 245], [
        ['方法', '固定λ', 'Top40双通过', 'Top1命中', '旋转多样性', '验证场景数'],
        ['E2', '0.75', '81.7%', '3/3种子', '18.8°', 1], ['E3', '0.75', '65.0%', '2/3种子', '25.3°', 1]], row_height=36, font_size=21)
    s.banner('λ越大并非越好；更高双通过率可能同时带来分布收缩。测试阶段不再扫描或改λ。')

    s = add('固定128→40预算，池内已确认双通过明显增加', '独立场景离线结果',
            '留出的番茄场景，3个配对种子；GenX λ=0，E1/E2/E3 λ=0.75，原Discriminator评分。',
            '测试共一个场景，方法各3组128候选，全候选分母384、Top40合计分母120。GenX双通过67/384与12/120；E1为177/384与47/120；E2为295/384与112/120；E3为224/384与99/120。Top1对E2和E3均3/3，但只是同一场景三组采样，不是真机三次成功。IK未复现仍unknown。', 'S4 test_evaluation_20261125/evaluation/metrics.json；pool=top40')
    s.image(68, 247, 900, 478, plots['test_joint'])
    rows = [['方法', 'Top40已确认', 'Top1命中']]
    for row in tests:
        rows.append([row['method'], f"{row['top40']['confirmed_count']}/120", f"{row['top40']['top1_hits']}/3种子"])
    s.table(1010, 292, [130, 210, 175], rows, row_height=69, font_size=25, highlights=(3, 4))
    s.rect(1010, 657, 515, 83, '#FFF5E5')
    s.text(1026, 669, 482, 64, 'E2桌面120/120通过；余下8/120终点IK未复现，保留unknown。', 23)
    s.banner('E2的112/120是桌面与终点IK已确认通过；未被确认者不能一律记作不可达。')

    s = add('可行率提升伴随多样性收缩，完整执行收益待验证', '质量与代价',
            '同一番茄测试场景，以下为3个配对种子的均值；GenX原评分仅作抓取质量代理。',
            'Top40旋转多样性GenX143.6°，E1 129.3°，E2 30.0°，E3 59.6°。E2可行率较高但分布更集中，E3保留较多旋转差异。原Top1评分均值分别.916/.916/.869/.862，不能将原分等同物理抓取成功概率。生成时间约.300/.347/.332/.324秒，E2较基线增加约.032秒。实际IK/路径总体开销和真实抓取仍未测。', 'S4 test metrics / top40 / generation_seconds')
    s.image(70, 255, 690, 460, plots['test_diversity'])
    rows = [['方法', '原Top1评分', 'Top40平均分', '生成秒/128条']]
    for row in tests:
        rows.append([row['method'], f"{row['top40']['genx_score_top1']:.3f}", f"{row['top40']['genx_score_mean']:.3f}", f"{row['seconds']:.3f}"])
    s.table(795, 300, [125, 180, 205, 215], rows, row_height=67, font_size=23)
    s.banner('更少无效候选意味着减少救援的潜力；是否节省完整规划时间，仍需真实Nero流程验证。')

    s = add('当前证据：数据闭环已完成，执行效果需分层验证', '总结与下一步',
            '本轮进展来自可追溯的数据组织、严格划分和固定预算下的完整去噪对照。',
            '可确认数据接口、标签和最小训练闭环有效；单留出场景上双约束候选占比提高，并伴随多样性下降。仍不能证明各条件贡献、未见物体类别泛化、完整路径和真实抓取成功率。下一步优先补明确失败到可靠修正的配对以及独立场景、控制关节/位置/障碍因素的消融，再恢复实际TRACIK与全路径、在线worker和真机验证。不要盲目扩大网络。', 'S1-S5；迁移资料已准备，在线worker尚未完成Adapter接入')
    columns = [(75, '已完成', GREEN, ['69条A类目标及来源关联', '场景/候选组无跨集合泄漏', 'E2/E3最佳权重与独立加载', '原GenX保持冻结']),
               (575, '已观察', BLUE, ['单个留出场景候选改善', 'E2：Top40双通过112/120', 'E3：多样性保留相对更多', '生成耗时有小幅增加']),
               (1075, '待验证', ORANGE, ['更多独立场景与条件消融', '可靠失败纠正配对B', '实际TRAC-IK及完整路径', '实机抓取与抬升结果'])]
    for x, title, color, lines in columns:
        s.rect(x, 270, 450, 420, LIGHT)
        s.text(x + 24, 292, 398, 62, title, 37, color, True)
        for i, text in enumerate(lines): s.text(x + 24, 385 + 66 * i, 397, 58, text, 27)
    s.banner('不改变现有网络，优先增加独立证据；神经网络输出始终保留最终机器人安全检查。')

    s = add('附录：10个完整场景的有效目标与候选组', '附录A',
            '其中8场含A类目标，2场A=0仍保留原始记录，不贡献训练目标。',
            '本表区分完整采集场景10和有效训练/验证/测试目标覆盖的8场。场景ID完整值保存在随附Excel的场景明细页。候选组数按A类中的唯一candidate计算，不是raw候选总数。', 'S1 scene_statistics.json')
    rows = [['物体/日期', '场景时间', 'A类目标', '候选组(A)', 'C原始失败', 'D变体', '划分']]
    for row in f['scenes']:
        sid = row['scene_id']; date, rest = sid.split('_', 1); clock = rest[:8].replace('-', ':')
        rows.append([CN[row['object_class']] + ' ' + date[5:], clock, row['A'], row['A_independent_candidates'],
                     row['C'], row['D_refined'], {'train': '训练', 'validation': '验证', 'test': '测试'}[row['split']]])
    s.table(74, 245, [250, 240, 165, 205, 205, 180, 185], rows, row_height=44, font_size=23)
    s.banner('同一新场景目前主要来自一个原始候选，多条修正增加的是标注密度而非独立场景数。')

    s = add('附录：训练索引保留场景、候选、修正与状态来源', '附录B',
            '每场只引用一次点云；每条目标保留原始位姿、原分、人工姿态及验证来源。',
            '最重要的来源键是scene/candidate/variant，最重要的状态区分是generation-start/planning-start/measured-joints。生成开始关节用于条件与主IK复核，实测关节用于FK一致性，不能互换。坐标为米/弧度，GenX canonical asset不是硬件TCP。', 'S1 A_clean_targets.jsonl / manifest；S5 data.scene_inputs')
    rows = [['字段 / 字段组', '保留信息与作用'],
            ['scene_id / candidate_id / variant_id', '来源追溯与防止同源数据跨集合'],
            ['original_pose_base_asset / original_genx_score', '原GenX位姿和抓取质量代理分数'],
            ['refined_pose_base_asset / base_tcp', '统一canonical asset与TCP参考点'],
            ['q_generation_start / generation_state_ref', '生成时七轴状态：训练条件与终点IK种子'],
            ['q_planning_start / measured_joints_rad', '规划时状态另存；人工实测关节用于FK复核'],
            ['checks / ik_recheck / source_record', '保留独立复核与原始标签的不同来源'],
            ['x0_star / features / split', '原6维抓姿编码、条件约定与集合归属']]
    s.table(74, 245, [665, 785], rows, row_height=57, font_size=24)
    s.banner('统一坐标后再编码x0*；q_generation_start与q_planning_start不能混用。')

    s = add('附录：汇报口径与证据文件', '附录C',
            '所有数值从已有JSON/CSV重算，保持分母、排序和未知标签的统计口径一致。',
            'Top40是每轮64个候选的Top20合并，不等于global_top40。率值分母固定，未复现IK保留unknown。种子不是场景。E2测试Top40桌面通过100%，96.7%是E3；未测lambda点不补零。源文件SHA与所有汇报数据附在目录，便于复核。', 'S1-S5 详细路径及SHA见 data/source_sha256.json；随附讲稿和数据表')
    statements = [
        'Top-40：两轮各取Top-20；global_top40另算，不能混写。',
        '双通过：夹爪CAD桌面 + SciPy终点IK复现；完整路径和物理成功未知。',
        '3个seed是同一场景的配对采样；Top1=3/3不等于三次实抓成功。',
        '测试物体类别已在训练出现；这里只评估一个留出摆放场景。',
        'E2/E3的训练数据与预算较E1都变化，不能单独归因于数据扩充。',
        '原始JSON中测试Top40桌面通过率：E2=100%，E3=96.7%。',
    ]
    for i, text in enumerate(statements):
        s.rect(78, 246 + i * 79, 1440, 65, LIGHT)
        s.text(98, 258 + i * 79, 1390, 47, f'{i+1}. {text}', 26)
    s.banner('数据证据：S1清洗索引；S2原始点云；S3训练CSV；S4逐场指标；S5当前实现。')
    return slides


def ppt_color(value):
    return RGBColor.from_string(value.lstrip('#'))


def render(slides, output):
    presentation = Presentation()
    presentation.slide_width = 1600 * 7620
    presentation.slide_height = 900 * 7620
    presentation.core_properties.title = 'GenX残差Adapter：数据整理与离线验证'
    presentation.core_properties.subject = '组会汇报，2026-11-27'
    pdf_path = output / 'GenX_Adapter_组会汇报_20261127.pdf'
    pdf = canvas.Canvas(str(pdf_path), pagesize=(960, 540))
    pdf.setTitle(presentation.core_properties.title)
    for index, spec in enumerate(slides, 1):
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        footer = f'{index:02d} / {len(slides):02d}'
        elements = list(spec.elements)
        if index != 1:
            elements += [('line', (66, 847, 1534, 847, LINE, 1)),
                         ('text', (68, 860, 1370, 27, spec.source, 16, MUTED, False, 'left')),
                         ('text', (1450, 858, 85, 28, footer, 19, MUTED, False, 'right'))]
        for kind, args in elements:
            if kind == 'rect':
                x, y, w, h, color, border = args
                shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, round(x * 7620), round(y * 7620), round(w * 7620), round(h * 7620))
                shape.fill.solid(); shape.fill.fore_color.rgb = ppt_color(color)
                if border: shape.line.color.rgb = ppt_color(border)
                else: shape.line.fill.background()
                pdf.setFillColor(color); pdf.setStrokeColor(border or color)
                pdf.rect(x * .6, (900 - y - h) * .6, w * .6, h * .6, fill=1, stroke=int(bool(border)))
            elif kind == 'text':
                x, y, w, h, value, size, color, bold, align = args
                shape = slide.shapes.add_textbox(round(x * 7620), round(y * 7620), round(w * 7620), round(h * 7620))
                tf = shape.text_frame
                tf.clear(); tf.word_wrap = False
                tf.margin_top = tf.margin_bottom = tf.margin_left = tf.margin_right = 0
                from pptx.enum.text import PP_ALIGN
                for n, line in enumerate(value.split('\n')):
                    p = tf.paragraphs[0] if n == 0 else tf.add_paragraph()
                    p.text = line; p.space_before = p.space_after = Pt(0); p.line_spacing = Pt(size * .6 * 1.23)
                    p.alignment = {'left': PP_ALIGN.LEFT, 'center': PP_ALIGN.CENTER, 'right': PP_ALIGN.RIGHT}[align]
                    for run in p.runs:
                        run.font.name = 'Microsoft YaHei'; run.font.size = Pt(size * .6)
                        run.font.bold = bold; run.font.color.rgb = ppt_color(color)
                        rpr = run._r.get_or_add_rPr()
                        east = OxmlElement('a:ea'); east.set('typeface', 'Microsoft YaHei'); rpr.append(east)
                pdf.setFillColor(color)
                for n, line in enumerate(value.split('\n')):
                    px = x * .6
                    width = measure(line, size * .6, bold)
                    if align == 'center': px += (w * .6 - width) / 2
                    if align == 'right': px += w * .6 - width
                    py = (900 - y - size * .99 - n * size * 1.23) * .6
                    for font, run in text_runs(line, bold):
                        pdf.setFont(font, size * .6)
                        pdf.drawString(px, py, run)
                        if bold and font == 'Droid': pdf.drawString(px + .12, py, run)
                        px += pdfmetrics.stringWidth(run, font, size * .6)
            elif kind == 'line':
                x1, y1, x2, y2, color, width = args
                shape = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, round(x1 * 7620), round(y1 * 7620), round(x2 * 7620), round(y2 * 7620))
                shape.line.color.rgb = ppt_color(color); shape.line.width = Pt(width * .6)
                pdf.setStrokeColor(color); pdf.setLineWidth(width * .6)
                pdf.line(x1 * .6, (900 - y1) * .6, x2 * .6, (900 - y2) * .6)
            elif kind == 'image':
                x, y, w, h, path = args
                slide.shapes.add_picture(str(path), round(x * 7620), round(y * 7620), round(w * 7620), round(h * 7620))
                pdf.drawImage(ImageReader(str(path)), x * .6, (900 - y - h) * .6, w * .6, h * .6)
        slide.notes_slide.notes_text_frame.text = spec.notes + '\n\n证据来源：' + spec.source
        pdf.showPage()
    pdf.save()
    ppt_path = output / 'GenX_Adapter_组会汇报_20261127.pptx'
    presentation.save(ppt_path)
    reopened = Presentation(ppt_path)
    assert len(reopened.slides) == len(slides)
    assert all(s.notes_slide.notes_text_frame.text.strip() for s in reopened.slides)
    for native_slide in reopened.slides:
        for shape in native_slide.shapes:
            assert shape.left >= 0 and shape.top >= 0
            assert shape.left + shape.width <= reopened.slide_width
            assert shape.top + shape.height <= reopened.slide_height
    return ppt_path, pdf_path


def export_data(f, tests, lambdas, groups, output):
    directory = output / 'data'; directory.mkdir(exist_ok=True)
    (directory / 'source_sha256.json').write_text(json.dumps(f['source_sha256'], ensure_ascii=False, indent=2) + '\n')
    (directory / 'verified_summary.json').write_text(json.dumps({
        'summary': f['summary'], 'test': tests, 'validation_lambdas': lambdas,
        'label_counts': {k: dict(Counter(str(r.get(k)) for r in f['rows'])) for k in (
            'manual_refined', 'ik_feasible', 'full_path_feasible', 'runtime_executed', 'physical_success')},
        'candidate_groups': [{'scene_id': k[0], 'candidate_id': k[1], 'n': v} for k, v in groups],
    }, ensure_ascii=False, indent=2) + '\n')
    workbook = xlsxwriter.Workbook(output / '汇报数据_可复核.xlsx')
    heading = workbook.add_format({'bold': True, 'bg_color': NAVY, 'font_color': 'white'})
    def sheet(name, headers, data):
        ws = workbook.add_worksheet(name)
        for j, value in enumerate(headers): ws.write(0, j, value, heading)
        for i, row in enumerate(data, 1):
            for j, value in enumerate(row): ws.write(i, j, value)
        ws.freeze_panes(1, 0); ws.autofilter(0, 0, len(data), len(headers) - 1)
        ws.set_column(0, len(headers) - 1, 22)
    sheet('69条可靠目标', ['scene_id', 'candidate_id', 'variant_id', '物体', 'split', '原M1记录', '平移修正mm', '旋转修正deg', '原GenX分数', '终点IK', '完整路径', '物理成功'],
          [[r['scene_id'], r['candidate_id'], r['variant_id'], CN[r['object_class']], r['split'], r['legacy_M1_record'],
            r['pose_change']['translation_m'] * 1000, r['pose_change']['rotation_deg'], r['original_genx_score'],
            'pass', r['full_path_feasible'], r['physical_success']] for r in f['rows']])
    sheet('10场景统计', ['scene_id', '物体', 'split', '原始候选', '变体', 'A', '原始候选组A', 'C', 'D变体'],
          [[r['scene_id'], CN[r['object_class']], r['split'], r['raw_candidates'], r['variants'], r['A'], r['A_independent_candidates'], r['C'], r['D_refined']] for r in f['scenes']])
    sheet('独立候选组', ['scene_id', 'candidate_id', '合格修正数量'], [[k[0], k[1], v] for k, v in groups])
    metric_rows = []
    for split, runs in [('validation', f['validation']['runs']), ('test', f['test']['runs'])]:
        for r in runs:
            if r['split'] != split: continue
            for pool in ('all128', 'top40', 'global_top40'):
                p = r[pool]
                metric_rows.append([split, r['scene_id'], r['seed'], r['method'], r['strength'], pool,
                    p['n'], p['table_pass_rate'], p['endpoint_ik_pass_rate'], p['joint_pass_rate'],
                    p['joint_pass_count'], p['joint_unknown_count'], p['feasible_at_1'], p['genx_score_mean'],
                    p['genx_score_top1'], p['rotation_diversity_median_deg'], r['generation_seconds']])
    headers = ['split', 'scene_id', 'seed', 'method', 'lambda', 'pool', 'n', '桌面通过率', '终点IK复现率', '已确认双通过率', '双通过数', '双约束unknown数', 'Top1命中', 'GenX平均分', 'GenXTop1分', '旋转多样性deg', '生成秒']
    sheet('逐组验证与测试', headers, metric_rows)
    with (directory / '逐组验证与测试.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle); writer.writerow(headers); writer.writerows(metric_rows)
    workbook.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=PROJECT / 'genx_adapter/outputs/group_meeting_20261127')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    facts = load_facts()
    plots, tests, lambdas, groups = plot_assets(facts, args.output / 'figures')
    slides = build_slides(facts, plots, tests)
    ppt, pdf = render(slides, args.output)
    export_data(facts, tests, lambdas, groups, args.output)
    notes = ['GenX Adapter组会讲稿与口径', '建议正文16页汇报约15分钟，17—19页为问答附录。',
             '数据分析为主；所有执行可行性限定为已确认的桌面/终点IK双通过。', '']
    for i, slide in enumerate(slides, 1):
        notes += [f'{i:02d}. {slide.title}', slide.notes, '来源：' + slide.source, '']
    notes += ['证据索引：',
        'S1 genx_adapter/outputs/clean_20261124/{summary,manifest,scene_statistics}.json 及A/B/C/D清单。',
        'S2 manifest引用的data/{banana,radish,cucumber,tomato}源ZIP，点云图片只作中心平移观测示意。',
        'S3 genx_adapter/outputs/round2/{E2,E3}/{validation.csv,metrics.json}，M1历史结果在outputs/m1。',
        'S4 outputs/round2/best_inference_20261125/evaluation/metrics.json；test_evaluation_20261125/evaluation/metrics.json。',
        'S5 当前genx_adapter/{model,data,frozen_genx,infer,train}.py。', '',
        '常见追问：',
        '1. 69条是否独立？不是：8个有效场景、10个原始候选组，最大两组贡献33条。',
        '2. 为什么B=0？A保留位姿前后关系，但其对应原始姿态没有明确失败证据，不能把其他fallback失败转嫁过来。',
        '3. 需要为69条都重新实抓吗？不需要。首版正样本是人工修正且IK可达；真实抓取成功属于独立评价。',
        '4. Top1=100%是否真实抓取100%？不是：仅单场景3个采样种子下的桌面/IK双通过。',
        '5. E1是不是验证best？不是：它是原48条全量拟合40轮末轮。E2、E3才按新验证集保存best。',
        '6. 能否证明环境/关节条件贡献？不能，当前条件同时变化，尚缺受控消融。',
        '7. 能否证明新增数据带来全部收益？不能，训练数据和优化预算同时改变。',
        '8. Table contacts与table rejected是否相同？不同；rejected还包括违反安全净空余量。',
        '9. 为什么不补E2/E3的lambda0为0？该点未单独记录，不能虚构0；原GenX lambda0作为基线。',
        '10. 环境碰撞/完整路径结果？当前相关依赖与实际Nero路径尚未复核，保持unknown。', '',
        '11. FiLM来自谁？Perez等人的已有条件调制机制（AAAI2018），https://arxiv.org/abs/1709.07871。本工程独立实现条件残差MLP，原生PyTorch训练，没有复现Diffusion Policy的整套训练框架。', '',
        '本次仅从已有文件汇总、绘图和排版，没有训练、重新采样、IK求解或操作机器人。']
    (args.output / '逐页讲稿与统计口径.txt').write_text('\n'.join(notes) + '\n')
    # Source records are never mutated by reporting.
    for relative, fingerprint in facts['source_sha256'].items():
        assert sha256((PROJECT / relative).read_bytes()).hexdigest() == fingerprint
    print('PPTX:', ppt)
    print('PDF:', pdf)
    print('Slides:', len(slides), '(16 main + 3 appendix)')
    print('All numerical sources unchanged; dataset grouping and denominators verified.')


if __name__ == '__main__':
    main()
