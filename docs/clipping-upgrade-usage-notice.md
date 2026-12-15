# 行为裁剪模块升级告知与详细使用指南（群体同步运动 / 孤立 / 追逐）

> 本文档面向下游使用者、标注审核人员及协作者，说明分支 **`release/all-15-behaviors-clipping-20261125`** 本次对 **群体同步运动（`Group locomotion`）**、**孤立（`Isolation`）** 和 **追逐（`Chasing`）** 三类行为裁剪与精修模块的升级细节、完整调用方法、输出字段含义及人工复核要点。

- **GitHub 仓库**：`https://github.com/matetlu57-creator/mouse-behavior-lightweight-inference`
- **推送分支**：`release/all-15-behaviors-clipping-20261125`
- **总分支使用指南**：[`docs/branch-usage-guide-all-15-behaviors.md`](branch-usage-guide-all-15-behaviors.md)
- **数据与分层契约**：[`docs/index.md`](index.md)
- **模块架构参考**：[`docs/heuristic-and-clipping-architecture.md`](heuristic-and-clipping-architecture.md)

---

## 一、快速更新与环境检查

### 1.1 拉取最新代码

如果本地已有仓库，先拉取并快进更新当前分支：

```bash
git fetch origin release/all-15-behaviors-clipping-20261125
git checkout release/all-15-behaviors-clipping-20261125
git pull --ff-only origin release/all-15-behaviors-clipping-20261125
```

若为首次克隆，可直接只拉取该分支并同步 Git LFS 权重：

```bash
git clone -b release/all-15-behaviors-clipping-20261125 --single-branch https://github.com/matetlu57-creator/mouse-behavior-lightweight-inference.git
cd mouse-behavior-lightweight-inference
git lfs install
git lfs pull
```

> 请确认 [`weights/pose/best.pt`](../weights/pose/best.pt) 已完整下载（非百余字节的 LFS 指针文件）。

### 1.2 安装依赖与环境自检

推荐使用 Python >= 3.10（仓库根目录已提供 [`environment.yml`](../environment.yml)）：

```bash
conda env create -f environment.yml
conda activate mouse-behavior
python -m pip install -e ".[review]"
```

执行以下命令确认三类裁剪升级及测试均正常可用：

```bash
python -m pytest -q tests/unit/test_segment_clipping_upgrade.py tests/unit/test_social_segment_clipping_upgrade.py
```

---

## 二、本次三类行为裁剪升级详解

### 2.1 群体同步运动（`Group locomotion`）— 放宽 ID 成员约束

对应实现：[`refine_group_locomotion_segments`](../src/mouse_behavior/behavior/segment_clipping_group_motion.py)

* **解决的问题**：旧版裁剪在候选 `mouse_ids` 中只要混入 1 只静止/远端旁观 ID、或者少报/错报了某只共同运动小鼠的 ID，整段有效群体同步运动都会在直径、连通性或位移一致性检查中整段作废。
* **新版行为**：
  1. 新增参数 `allow_relaxed_membership: bool = True`（默认开启）。
  2. 先走原有**精确 ID 快速路径**：当候选 `mouse_ids` 数量 `>= 3` 且完整满足同群同步条件时，结果与旧版完全一致。
  3. 当精确路径无结果或输入 `mouse_ids` 不足 3 只时，自动进入放宽恢复（`_discover_relaxed_gloco_flocks` + 放宽容差评估）：
     - 在候选时间窗 `[start_frame, end_frame)` 内扫描全部实测轨迹，寻找**空间连通且运动方向一致（`>= 3` 只）**的真实同步运动小群；
     - 自动剔除静止或远距离旁观 ID，补入实际同步跟跑但原候选漏列/错列的 ID；
     - 对真实运动群体执行 `> 3.0 s` 与 `<= 9.0 s` 切片裁剪，不把超 1.5 s 静止暂停错误合并。
* **新增/更新输出字段**：
  * `mouse_ids`：裁剪后确认参与同步运动的 ID 列表（保证 `>= 3`）。
  * `core_mouse_ids` / `peripheral_mouse_ids`：核心同步成员与外围跟随成员 ID。
  * `id_membership_relaxed`：`true` 表示本片段通过 ID 放宽恢复得到。
  * `original_candidate_mouse_ids`：上游传入的原始候选 ID（便于人工核对删补）。
  * `membership_relaxed_note`：说明文字。
  * `observed_all_participants_frame_intervals` / `observed_all_participants_frame_count`：按更新后的 `mouse_ids` 重新计算全员实测观测帧。
* **硬底线不变**：时长仍须严格满足 `> 3.0 s`（精确 `3.0 s` 仍拒绝）且每段 `<= 9.0 s`；静止片段与反向散开行为仍被严格拦截。若下游某场景需要关闭成员放宽，可显式传入 `allow_relaxed_membership=False`。

| 行为 | 关键参数 / 行为 | 升级前 | 升级后（默认） | 说明 |
| --- | --- | --- | --- | --- |
| `Group locomotion` | `allow_relaxed_membership` | 无（强制全员精确匹配） | `True` | 允许候选多 ID、少 ID、错 ID，只要实测存在 $\ge 3$ 只连通同向运动小鼠即可裁剪 |
| `Group locomotion` | 时长与成员数底线 | `> 3.0 s`, `<= 9.0 s`, `>= 3` 鼠 | `> 3.0 s`, `<= 9.0 s`, `>= 3` 鼠 | 静止/分散误报与不足 3 只的片段仍拦截 |

---

### 2.2 孤立（`Isolation`）— 可比帧分母修正与子段裁剪

对应实现：[`refine_isolation_segments`](../src/mouse_behavior/behavior/segment_clipping_group_motion.py) 与 [`scripts/run_ntrack_sam_behavior_clipping.py`](../scripts/run_ntrack_sam_behavior_clipping.py)

* **解决的问题**：
  1. 旧版将“目标鼠在场、但同类暂被 YOLO 漏检”的帧放进分母 `obs_all_frames`，却不计入分子 `obs_isolated_frames`，导致同类短暂遮挡反而拉低孤立比例。
  2. 旧版只要整段存在一小段非孤立前奏/尾随就会直接整段丢弃，而非切掉非孤立头尾。
  3. 默认孤立占比阈值 `0.85` 与距离比例 `0.75` 对真实连续视频中的短暂路过偏严（且 `run_ntrack_sam_behavior_clipping.py` 之前写死了 `0.85`）。
* **新版行为**：
  1. **修正分母**：新增 `obs_comparable_frames`（目标鼠和至少 1 只同类均检测到有效中心点的帧）。孤立比例改为在可比帧上计算，同时新增 `min_comparable_fraction: float = 0.50` 防止整段只有单鼠检测（无对照小鼠）时误过审。
  2. **子段提取与头尾修剪**：对可比孤立掩码允许桥接短暂经过/遮挡（默认 `max_interruption_s: float = 2.0`），然后提取孤立核心子段；头尾仅在无近距离同类矛盾（`not near_mask`）时才吸附 2 秒内小缺口，真实近距离前奏/尾随会被自动切掉。
  3. **默认阈值放宽**：`min_isolated_fraction` 由 `0.85` 放宽至 `0.70`；`distance_tolerance_ratio` 由 `0.75` 放宽至 `0.70`（`scripts/run_ntrack_sam_behavior_clipping.py` 已移除写死的 `0.85`，改用统一默认值）。
* **硬底线不变**：多 ID 事件若缺 `target_mouse_id` 仍拒绝；无同类对照帧**绝不**写入 `canonical_support_frame_intervals`；实测孤立支撑仍须严格满足 `> 10.0 s` 且每段 `<= 20.0 s`。

| 参数 | 升级前 | 升级后（默认） | 作用 |
| --- | --- | --- | --- |
| `min_isolated_fraction` | `0.85` | `0.70` | 孤立帧占可比帧最低比例 |
| `distance_tolerance_ratio` | `0.75` | `0.70` | 单帧与最近同类最小距离容差系数（相对 `isolation_distance_cm`） |
| `max_interruption_s` | 整段全局算比例 | `2.0` | 核心孤立子段内部允许桥接的短暂路过/遮挡时长上限 |
| `min_comparable_fraction` | 无（全计入分母） | `0.50` | 目标鼠在场帧中至少 50% 帧存在同类参照，防止独鼠空画面误报 |

---

### 2.3 追逐（`Chasing`）— 高速丢帧/毛刺容忍与视觉 ID 跳变恢复

对应实现：
- [`refine_chasing_segments`](../src/mouse_behavior/behavior/segment_clipping_social_attack_chasing.py)
- [`discover_fast_chasing_candidates`](../src/mouse_behavior/behavior/segment_clipping_social_attack_chasing.py)
- [`discover_id_switch_chasing_candidates`](../src/mouse_behavior/behavior/segment_clipping_social_attack_chasing.py)
- [`refine_behavior_segments`](../src/mouse_behavior/behavior/segment_clipping.py)
- [`canonical_video_pipeline.py`](../src/mouse_behavior/canonical_video_pipeline.py)

* **解决的问题**：高速追逐时目标模糊和快速位移常带来三种跟踪短板——连续断检/高丢帧率、单帧边界框中心抖动尖峰、以及追逐途中 YOLO `visual_track_id` 突然跳号（例如 `(1, 2)` 断裂后变成 `(17, 2)`），导致上下半段各自不足 `> 0.7 s` 而被完全漏裁。
* **新版行为**：
  1. **高速断检与抖动容忍**：
     - 放宽 `max_dropout_fraction`（`0.35 → 0.55`）与断裂间隙桥接上限 `gap_limit`（`0.30 s → 0.55 s`）；
     - 适当放宽高速下鼠间距离与轨迹误差门限（`max_separation_cm: 20.0 → 24.0`、`max_median_separation_cm: 14.5 → 16.5`、`max_gap_widening_cm: 4.0 → 6.5`、`max_trail_error_cm: 2.6 → 3.8`、`min_net_displacement_cm: 22.0 → 18.0`）；
     - 将单帧瞬时跳变速度上限放宽至 `max_jump_speed_cm_s=350.0`、`max_smoothed_speed_cm_s=220.0`，不再因单帧中心抖动尖峰直接一票否决整段（容忍最多 `max(2, 12%)` 帧抖动，并在统计均值/分位速度前剔除毛刺帧；`> 550 cm/s` 真实瞬移仍拒绝）。
  2. **局部 + 全管线视觉 ID 跳变恢复**：
     - `refine_chasing_segments(..., recover_id_switch=True)`：当单对轨迹因 ID 跳变导致精修失败时，自动在扫描窗口内建索引并调用 `discover_id_switch_chasing_candidates` 恢复跨越不同 `visual_track_id` 的完整追逐；
     - `refine_behavior_segments(..., discover_id_switch_chasing: bool = False)` 新增开关，且规范视频长管线 [`canonical_video_pipeline.py`](../src/mouse_behavior/canonical_video_pipeline.py) 已默认传入 `discover_id_switch_chasing=True`，即使上游未产生任何原始追逐候选也能全库找回跳变追逐；
     - `discover_id_switch_chasing_candidates` 桥接间隙放宽至 `max_gap_s=0.50 s`、跨帧步长按间隔自适应放宽至 `60 cm`、链命中密度下调至 `max(8, 35%)` 并补全支持帧及 `EventBoundary` 元数据；
     - 修复 [`canonical_video_pipeline.py`](../src/mouse_behavior/canonical_video_pipeline.py) 与 [`run_ntrack_sam_behavior_clipping.py`](../scripts/run_ntrack_sam_behavior_clipping.py) 对 `has_visual_id_switch=True` 片段的观测统计 Bug：不再要求 3 个跳变 ID 同时在同一帧出现，而是判定至少 2 个涉事 ID 在场（`len(mids_ev & present) >= 2`）。
* **身份契约与负样本防线（严守仓库规则）**：
  * **绝不反推或覆盖 `animal_id`**：ID 跳变恢复事件保留全部原始 `visual_track_id`（例如 `mouse_ids=[1, 2, 17]`），并附带 `has_visual_id_switch=True`、`endpoint_observed_track_ids={"start": [1, 2], "end": [17, 2]}` 和 `id_switch_note` 说明字段；
  * `require_prior_proximity=True`（事前 `[-2.0 s, +0.3 s]` 内必须有过近距离接触或合框）**严格保留**，无接触的远距离并行快跑仍被拒绝；
  * 约 `29 cm/s` 以下慢速并排小跑、交叉错向快跑、尾头方向反向及中间插有第三只阻挡鼠的情况均继续拒绝。

| 关键参数 | 升级前 | 升级后（默认） | 目的 |
| --- | --- | --- | --- |
| `max_dropout_fraction` | `0.35` | `0.55` | 容忍高速奔跑造成的较高双鼠漏检比例 |
| 间隙桥接（`refine` / `id_switch`） | `0.30 s` / `0.20 s` | `0.55 s` / `0.50 s` | 跨过短暂模糊断帧不切碎事件 |
| `max_jump_speed_cm_s` / 平滑上限 | `280` / `165`（单帧一票否决） | `350` / `220`（容忍偶发毛刺） | 避免单帧中心抖动抹杀整段真实追逐 |
| `recover_id_switch` | 无 | `True` | 单对裁剪失败时自动在局部窗口恢复 ID 跳变追逐 |
| `discover_id_switch_chasing`（`canonical_video_pipeline`） | 未自动开启 | `True` | 规范长视频全流程自动补充发现短碎 ID 跳变追逐 |

---

## 三、详细使用方式

### 3.1 方式一：命令行端到端长视频推理 + 裁剪导出（最常用）

规范长视频全流程已默认开启上述三项裁剪升级与 `discover_id_switch_chasing=True`。按顺序执行三步即可：

```powershell
# 1. 生成 7 关键点 YOLO Pose 追踪缓存
python scripts/build_lightweight_pose_cache.py `
  --video D:\experiment\video.mp4 `
  --model weights\pose\best.pt `
  --output D:\experiment\yolo_precompute `
  --tracker bytetrack.yaml

# 2. 生成源文件与缓存 SHA-256 绑定凭据 source_receipt.json
python -c "from pathlib import Path; from mouse_behavior.evaluation.group_cropping_validation import write_pose_cache_source_receipt; print(write_pose_cache_source_receipt(Path(r'D:\experiment\video.mp4'), Path(r'D:\experiment\yolo_precompute'), Path(r'weights\pose\best.pt')))"

# 3. 执行全部 15 类行为推理、分层仲裁、精修裁剪及片段导出
python scripts/run_canonical_behavior_video.py `
  --video D:\experiment\video.mp4 `
  --pose-cache D:\experiment\yolo_precompute `
  --source-receipt D:\experiment\yolo_precompute\source_receipt.json `
  --config configs\default.yaml `
  --all-behaviors `
  --mode all `
  --workers 4 `
  --clip-workers 4 `
  --target-overlay `
  --output D:\experiment\run_all15_out
```

> 若之前已经跑出旧目录里的粗推理事件，可直接加上 `--events-from <旧输出目录> --mode clips` 跳过推理，只用新版裁剪模块重裁短视频与清单（注意每次 `--output` 必须指向一个新目录）。

---

### 3.2 方式二：nTrack-SAM / 持久 RFID 轨迹批量裁剪导出

如果数据来自上游 RFID 持久身份追踪（例如 `ntrack_sam`），使用 [`scripts/run_ntrack_sam_behavior_clipping.py`](../scripts/run_ntrack_sam_behavior_clipping.py)。脚本已同步使用新版孤立裁剪（不再写死 `min_isolated_fraction=0.85`）及新版群体同步运动 / 追逐裁剪规则：

```powershell
python scripts/run_ntrack_sam_behavior_clipping.py `
  --batch-root D:\experiment\ntrack_sam_sessions `
  --output-root D:\experiment\ntrack_sam_clips_out `
  --clip-workers 4
```

单会话调试时也可直接传入 `--session-dir <单个会话目录>` 与 `--output-dir <输出目录>`。

---

### 3.3 方式三：Python API 单独调用三类精修或全行为统一精修

当你在自有脚本或评测流水线中已经有了 `tracks`（轨迹帧列表）和粗糙候选 `raw_events` 时，可直接调用以下接口：

#### A) 统一精修入口（推荐）

```python
from mouse_behavior.behavior.segment_clipping import (
    InMemoryTrackStore,
    refine_behavior_segments,
    select_behavior_segments,
)
from mouse_behavior.evaluation.exported_dataset_models import HeuristicParameters

store = InMemoryTrackStore(tracks)
binding = {
    "source_video": {"fps": 30.0, "width": 1920, "height": 1080, "frame_count": 18000},
    "clipping_duration_policy": "calibrated_clip_v1",
}
scale = {"cm_per_pixel": 0.08, "reference_body_cm": 7.918}
params = HeuristicParameters()

refined_events, refine_audit = refine_behavior_segments(
    raw_events,
    store,
    binding,
    scale=scale,
    parameters=params,
    enable_huddle_sliding=True,
    enable_fine_cropping=True,
    discover_id_switch_chasing=True,  # 开启全库 YOLO 视觉 ID 跳变追逐补充发现
)

selected_events, select_audit = select_behavior_segments(
    refined_events,
    store=store,
    binding=binding,
    max_per_behavior=None,
    require_closed_boundaries=False,
    require_endpoint_visibility=False,   # 注意：含 ID 跳变或宽松群成员时 endpoints_fully_observed 已按相位/全员兼容处理
    strict_non_overlapping_shared_mouse=True,
)
print("输出事件数:", len(selected_events), "ID跳变追逐发现数:", refine_audit["discovered_id_switch_chasing_count"])
```

#### B) 按单个行为单独精修

```python
from mouse_behavior.behavior.segment_clipping import (
    refine_chasing_segments,
    refine_group_locomotion_segments,
    refine_isolation_segments,
)

# 1. 群体同步运动：默认放宽 ID（如需恢复严格全员匹配可传 allow_relaxed_membership=False）
gloco_clips = refine_group_locomotion_segments(
    gloco_candidates, store, binding, scale=scale, parameters=params
)

# 2. 孤立：默认 min_isolated_fraction=0.70, distance_tolerance_ratio=0.70, max_interruption_s=2.0
iso_clips = refine_isolation_segments(
    iso_candidates, store, binding, scale=scale, parameters=params
)

# 3. 追逐：默认高丢帧/毛刺容忍 + recover_id_switch=True 局部 ID 跳变恢复
chase_clips = refine_chasing_segments(
    chase_candidates, store, binding, scale=scale, parameters=params
)
```

---

## 四、输出数据结构与人工复核要点

### 4.1 群体同步运动（经 ID 放宽恢复后的片段示例）

```json
{
  "event_id": "group_locomotion_gloco_crop_00000000_00000150_...",
  "behavior": "Group locomotion",
  "canonical_behavior": "group_locomotion",
  "mouse_ids": [1, 2, 3],
  "core_mouse_ids": [1, 2, 3],
  "peripheral_mouse_ids": [],
  "id_membership_relaxed": true,
  "original_candidate_mouse_ids": [1, 2, 3, 99],
  "membership_relaxed_note": "Group locomotion cropped with relaxed ID membership (>=3 coherent moving mice).",
  "start_frame": 0,
  "end_frame": 150,
  "canonical_support_frame_count": 145
}
```

**审核要点**：只需判断片段中是否确实发生 $\ge 3$ 只小鼠同步协调前进；`original_candidate_mouse_ids` 与 `mouse_ids` 的差异可用于追踪标注删补，不再因为少报或多报 1 个跟踪 ID 而把有效群体片段拒裁。

### 4.2 孤立（自动裁剪掉前段非孤立片段的示例）

```json
{
  "event_id": "isolation_isolation_crop_00000120_00000510_...",
  "behavior": "Isolation",
  "canonical_behavior": "isolation",
  "mouse_ids": [1],
  "target_mouse_id": 1,
  "start_frame": 120,
  "end_frame": 510,
  "duration_s": 13.0,
  "canonical_support_frame_intervals": [[120, 510]],
  "canonical_support_frame_count": 390
}
```

**审核要点**：裁剪起点/终点会自动收紧到真正满足孤立条件的区间；若中间有 $\le 2\text{ s}$ 同类路过或同类 YOLO 短暂丢失，片段会保持连续导出，但 `canonical_support_frame_count` 只统计实测确认孤立且有同类在场的帧数。

### 4.3 追逐（经视觉 ID 跳变恢复后的片段示例）

```json
{
  "event_id": "chase_idsw_1_2_00000000_00000047",
  "behavior": "Chasing",
  "canonical_behavior": "chase",
  "mouse_ids": [1, 2, 17],
  "actor_id": 1,
  "target_id": 2,
  "has_visual_id_switch": true,
  "endpoint_observed_track_ids": {
    "start": [1, 2],
    "end": [17, 2]
  },
  "observed_onset_pair": [1, 2],
  "id_switch_note": "YOLO visual_track_id switched during fast pursuit; raw tracker IDs preserved without re-identification.",
  "discovery_source": "id_switch_fast_pursuit_scan",
  "parent_candidate_event_id": "raw_chase_idsw_broken",
  "roles": {
    "initiator_role": "Chasing",
    "target_role": "Chased",
    "summary_zh": "V1(追逐者) → V2(被追逐者)"
  }
}
```

**审核要点**：当出现 `has_visual_id_switch: true` 时，`endpoint_observed_track_ids` 会明确列出片头与片尾实际观测到的原始跟踪 ID（如片段前段由 `V1` 追 `V2`，高速间隙后检测器换号为 `V17` 继续追 `V2`），系统不作身份强行合并，方便人工结合视频画面确认。

---

## 五、常用排查问答（FAQ）

1. **为什么某条长追逐明明速度很快却没有裁出来？**
   - 检查片段起始前 `2.0 s` 内（或起追 `0.3 s` 内）两鼠是否发生过近距离接触/靠近（`<= 11.5 cm` 或包框间隙 `<= 1.5 cm`）。新版保留了**先近距离交互再追逃**的物理约束，两只相距十多厘米从未接近过的平行快跑会被故意过滤。
2. **为什么一段 12 秒的“独自一只鼠在笼内”没有作为 `Isolation` 导出？**
   - `Isolation` 要求至少 `50%` 帧能看到参照同类以验证其确实远离其他小鼠（`min_comparable_fraction=0.50`），且实测可比孤立支撑严格 `> 10.0 s`；全屏只检测到 1 只鼠的段落没有同类位置证据，会被安全过滤。
3. **如果协作者跑自己的管线不想放宽 `Group locomotion` ID 怎么办？**
   - 在调用 [`refine_group_locomotion_segments`](../src/mouse_behavior/behavior/segment_clipping_group_motion.py) 时显式传入 `allow_relaxed_membership=False` 即可切回严格精确成员校验。
4. **验证整套仓库代码健康度**：
   - 运行完整质量门禁确认无破坏性回归：

     ```bash
     python scripts/run_quality.py --ci
     ```
