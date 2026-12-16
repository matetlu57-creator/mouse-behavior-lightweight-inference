# 行为裁剪升级告知与使用指南（nTrack + SAM + 持久 RFID 流程）

- **仓库**：`https://github.com/matetlu57-creator/mouse-behavior-lightweight-inference`
- **分支**：`release/all-15-behaviors-clipping-20261125`
- **适用流程**：基于 **nTrack + SAM 追踪补全 + 持久 RFID 身份映射** 之后的行为识别与精修裁剪统一流程（[`scripts/run_ntrack_sam_behavior_clipping.py`](../scripts/run_ntrack_sam_behavior_clipping.py)）。
- **本次输出要求**：**关闭其他行为的片段输出，仅导出以下 3 类行为片段**：群体同步运动（`group_locomotion`）、孤立（`isolation`）、追逐（`chase`）。

---

## 一、拉取更新与环境准备

```bash
git fetch origin release/all-15-behaviors-clipping-20261125
git checkout release/all-15-behaviors-clipping-20261125
git pull --ff-only origin release/all-15-behaviors-clipping-20261125
git lfs pull
python -m pip install -e ".[review]"
```

---

## 二、输入目录要求（标准 nTrack + SAM 会话结构）

每个会话目录需包含上游 nTrack + SAM + RFID 生成的标准文件：

```text
session_xxx/
├── identity_tracks.json   # 含持久 RFID 身份信息的逐帧轨迹与关键点（必需）
├── session_xxx.mp4        # 对应原视频，或目录内唯一 .mp4 文件（必需）
└── session_manifest.json  # 会话元信息与 sam2_overlap_cleaned 标记（可选）
```

---

## 三、运行命令（关闭其余行为，只输出 3 类精修片段）

> **说明**：脚本内置并**自动启用新版精修模块**（`refine_behavior_segments`、群体同步运动 ID 放宽精修、孤立可比帧精修、高速追逐丢帧/毛刺及 ID 跳变恢复）；加上 **`--behaviors group_locomotion,isolation,chase`** 即可关闭其他所有行为的片段导出。

### 1. 批量跑多个会话目录（推荐）

```powershell
python scripts/run_ntrack_sam_behavior_clipping.py `
  --batch-root D:\exp\ntrack_sam_sessions `
  --output-root D:\exp\ntrack_sam_3behaviors_out `
  --behaviors group_locomotion,isolation,chase `
  --workers 4 `
  --clip-workers 4
```

### 2. 跑单个会话目录

```powershell
python scripts/run_ntrack_sam_behavior_clipping.py `
  --session-dir D:\exp\ntrack_sam_sessions\session_001 `
  --output-root D:\exp\ntrack_sam_3behaviors_out `
  --behaviors group_locomotion,isolation,chase `
  --workers 4 `
  --clip-workers 4
```

常用可选开关：
- 默认导出**干净原视频片段**；如需仅高亮涉事目标小鼠的叠加画框，追加 `--target-overlay`。
- 如需硬件加速编码，追加 `--clip-codec h264_nvenc`。
- 默认开启 `--strict-non-overlapping`（导出片段全局零重叠）与 `--consolidate-sam2`（SAM2 重影保护）。

---

## 四、本次三类行为精修升级要点

| 行为 | 精修升级内容（自动生效） | 关键字段 | 保留底线 |
| :--- | :--- | :--- | :--- |
| **群体同步运动**<br>`group_locomotion` | 放宽 ID 成员约束（`allow_relaxed_membership=True`）：候选多 ID、少 ID 或错 ID 时，只要区间内有 $\ge 3$ 只连通同向运动小鼠即可恢复裁剪 | `id_membership_relaxed: true`、`original_candidate_mouse_ids`、`animal_ids` | `> 3.0 s` 且 `<= 9.0 s`、至少 3 只；静止与反向散开仍拦截 |
| **孤立**<br>`isolation` | 修正同类暂被遮挡漏检误拉低比例的分母错误（按可比帧算占比）；自动裁除前后非孤立片段；放宽至 `min_isolated_fraction=0.70`、`distance_tolerance_ratio=0.70`、桥接 `<= 2.0 s` 短暂路过/遮挡 | `canonical_support_frame_intervals`、`canonical_support_frame_count`、`animal_ids` | 无同类帧绝不计入有效孤立时长；实测孤立支撑严格 `> 10.0 s` 且 `<= 20.0 s` |
| **追逐**<br>`chase` | 放宽高速丢帧上限（`0.55`）、断裂间隙桥接（`0.55 s` / 跳变 `0.50 s`）及单帧中心毛刺容忍；接入局部 + 全库 ID 跳变追逐恢复并修复观测帧统计 | `has_visual_id_switch`、`endpoint_observed_track_ids`、`roles`、`animal_ids` | 保留原始追踪 ID（**绝不反推 `animal_id`**）；仍严格要求事前近距离接触（`require_prior_proximity=True`）及低速/反向/插鼠拦截 |

---

## 五、人工审核提示与快速自检

1. **群体同步运动**：确认画面中存在 $\ge 3$ 只鼠同步前进即可，允许审核时对鼠号做增删修补。
2. **追逐**：若某高速片段含 `has_visual_id_switch: true`，按 `endpoint_observed_track_ids` 对照片头和片尾鼠号核验即可。
3. **快速自检命令**：

```bash
python -m pytest -q tests/unit/test_ntrack_sam_clipping_export.py tests/unit/test_segment_clipping_upgrade.py tests/unit/test_social_segment_clipping_upgrade.py
```
