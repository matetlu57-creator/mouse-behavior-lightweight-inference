# 行为裁剪升级告知与精简使用指南（仅输出群体同步运动 / 孤立 / 追逐）

- **仓库**：`https://github.com/matetlu57-creator/mouse-behavior-lightweight-inference`
- **分支**：`release/all-15-behaviors-clipping-20261125`
- **适用范围**：本次升级聚焦 **群体同步运动（`group_locomotion`）**、**孤立（`isolation`）**、**追逐（`chase`）** 三个行为的精修裁剪模块；**本次识别与导出请关闭其他行为的片段输出，只导出这 3 类行为片段**。

---

## 一、拉取最新代码与环境准备

```bash
git fetch origin release/all-15-behaviors-clipping-20261125
git checkout release/all-15-behaviors-clipping-20261125
git pull --ff-only origin release/all-15-behaviors-clipping-20261125
git lfs pull
python -m pip install -e ".[review]"
```

---

## 二、直接运行命令（只输出这 3 类行为片段，关闭其余行为）

> **注意**：所有裁剪导出默认**强制经过精修模块**（含本次三类升级与视觉 ID 跳变追逐恢复）。若此前已有旧输出目录，**不要**用 `--events-from` 指望重跑新版精修——`--events-from` 仅复用旧 `events.json` 重渲染视频；要生效新版精修必须从 `--pose-cache` 重跑（或走下方 Python 精修入口）。

### 方式 A：标准视频 + YOLO Pose 缓存（推荐）

使用 `--mode clips` 搭配 **`--clip-behaviors group_locomotion,isolation,chase`**，系统会完整执行推理、精修与分层仲裁，但**关闭其他所有行为的片段导出**，仅在 `clips/` 中输出这 3 类片段：

```powershell
# 若尚未生成缓存与 source_receipt.json，先运行前两步；已有可直接跳到第 3 步
python scripts/build_lightweight_pose_cache.py --video D:\exp\video.mp4 --model weights\pose\best.pt --output D:\exp\yolo_cache --tracker bytetrack.yaml
python -c "from pathlib import Path; from mouse_behavior.evaluation.group_cropping_validation import write_pose_cache_source_receipt; print(write_pose_cache_source_receipt(Path(r'D:\exp\video.mp4'), Path(r'D:\exp\yolo_cache'), Path(r'weights\pose\best.pt')))"

# 仅导出 群体同步运动 / 孤立 / 追逐 三类精修片段（关闭其他行为片段输出）
python scripts/run_canonical_behavior_video.py `
  --video D:\exp\video.mp4 `
  --pose-cache D:\exp\yolo_cache `
  --source-receipt D:\exp\yolo_cache\source_receipt.json `
  --config configs\default.yaml `
  --mode clips `
  --target-overlay `
  --clip-behaviors group_locomotion,isolation,chase `
  --workers 4 `
  --clip-workers 4 `
  --output D:\exp\clips_3behaviors_out
```

### 方式 B：nTrack-SAM / 持久 RFID 批量导出

通过 **`--behaviors group_locomotion,isolation,chase`** 关闭其余行为，只精修并导出这 3 类片段：

```powershell
python scripts/run_ntrack_sam_behavior_clipping.py `
  --batch-root D:\exp\ntrack_sam_sessions `
  --output-root D:\exp\ntrack_sam_3behaviors_out `
  --behaviors group_locomotion,isolation,chase `
  --clip-workers 4
```

### 方式 C：Python API（对已有轨迹与粗事件只精修并保留这 3 类）

```python
from mouse_behavior.behavior.segment_clipping import (
    InMemoryTrackStore,
    refine_behavior_segments,
    select_behavior_segments,
)

refined, audit = refine_behavior_segments(
    raw_events,
    InMemoryTrackStore(tracks),
    binding,
    scale=scale,
    enable_fine_cropping=True,
    discover_id_switch_chasing=True,  # 开启跨 YOLO 视觉 ID 跳变追逐补充发现
)
selected, _ = select_behavior_segments(
    refined,
    store=InMemoryTrackStore(tracks),
    binding=binding,
    behaviors=["group_locomotion", "isolation", "chase"],  # 关闭其他行为输出
    require_closed_boundaries=False,
    require_endpoint_visibility=False,
    strict_non_overlapping_shared_mouse=True,
)
```

---

## 三、本次三类行为精修核心变化

| 行为 | 本次升级要点（默认生效） | 关键新增 / 关注字段 | 仍严格保留的底线 |
| :--- | :--- | :--- | :--- |
| **群体同步运动**<br>`group_locomotion` | 默认放宽 ID 成员（`allow_relaxed_membership=True`）：候选多 ID、少 ID 或错 ID 时，只要区间内有 $\ge 3$ 只连通同向运动小鼠即可恢复裁剪 | `id_membership_relaxed: true`、`original_candidate_mouse_ids`、`core_mouse_ids` | 仍须 `> 3.0 s` 且 `<= 9.0 s`、至少 3 只；静止与反向散开仍拦截 |
| **孤立**<br>`isolation` | 修复同类暂被遮挡漏检误拉低比例的分母错误（按可比帧算占比）；自动裁除前后非孤立片段；放宽 `min_isolated_fraction=0.70`、`distance_tolerance_ratio=0.70`、允许桥接 `<= 2.0 s` 短暂路过/遮挡 | `canonical_support_frame_intervals`、`canonical_support_frame_count` | 多 ID 缺 `target_mouse_id` 仍拒；无同类帧绝不计入有效孤立时长；实测孤立支撑须 `> 10.0 s` 且 `<= 20.0 s` |
| **追逐**<br>`chase` | 放宽高速丢帧上限（`0.55`）、间隙桥接（`0.55 s` / ID 跳变 `0.50 s`）及单帧中心毛刺容忍；打通局部 + 全管线 YOLO 视觉 ID 跳变恢复并修复观测帧计数 | `has_visual_id_switch: true`、`endpoint_observed_track_ids`、`roles` | 保留原始 `visual_track_id`（**绝不反推 `animal_id`**）；仍严守事前近距离接触（`require_prior_proximity=True`）及低速/反向/插鼠拦截 |

---

## 四、人工审核与自检要点

1. **群体同步运动**：只需确认画面中确实有 $\ge 3$ 只鼠同步前进，ID 多/少可在审核时直接增删。
2. **追逐**：若标注带 `has_visual_id_switch: true`（如 `mouse_ids: [1, 2, 17]`），按 `endpoint_observed_track_ids` 对照片头和片尾的原始视觉鼠号确认即可。
3. **快速自检命令**：

```bash
python -m pytest -q tests/unit/test_segment_clipping_upgrade.py tests/unit/test_social_segment_clipping_upgrade.py tests/regression/test_top_layer_presentation_and_clipping.py
```

完整 15 行为架构与数据契约可另查 [`docs/branch-usage-guide-all-15-behaviors.md`](branch-usage-guide-all-15-behaviors.md) 与 [`docs/index.md`](index.md)。
