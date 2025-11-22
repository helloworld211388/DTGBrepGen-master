# 面环序列（Face Loop Sequence）预处理与字段说明

本说明文档介绍在 STEP 预处理阶段新增的“面环序列”相关功能、输出字段与使用方法。该功能基于 OCC/occwl API 直接提取每个面的外环与内环数量，并将其编码为统一的全局序列，可用于后续的面环序列预测模型（双输出头：type/count）。

## 新增功能概览

- 在 `data_process/brep_process.py` 的 `parse_solid()` 中，新增了对每个面环信息的提取：
  - 使用 `occwl_face.wires()` 获取该面的所有环。
  - 使用 `OCC.Core.BRepTools.breptools_OuterWire` 获取该面的外环（Outer Wire），并据此区分内/外环。
  - 在异常或无法获取外环的情况下，采用稳健降级策略，保证“环数量”统计正确。
- 新增三个写入到 pkl 的字段：
  - `face_loop_count: np.ndarray[int]`：长度为 `nf`，每个面包含的环总数（outer+inner）。
  - `loop_type_seq: np.ndarray[int]`：全局“面环序列”的类型通道（0=PAD, 1=内环, 2=外环, 3=面结束）。
  - `loop_count_seq: np.ndarray[int]`：全局“面环序列”的数量通道（面结束处 `count=0`，其余位置为当前面的总环数）。

## 序列编码约定

- 对于每个面，记其环总数为 `cnt`：
  - 若 `cnt == 0`：仅写入一个“面结束” token → `(type=3, count=0)`。
  - 若 `cnt > 0`：写入：
    - 外环 → `(type=2, count=cnt)`
    - `cnt-1` 个内环 → 若干 `(type=1, count=cnt)`
    - 面结束 → `(type=3, count=0)`
- 将所有面的上述片段按面顺序拼接，得到全局序列。依靠 `type=3` 的“面结束”标记，可从序列结构唯一恢复“环→第几个面”的映射（无需显式存 `face_id`）。

## 字段位置与兼容性

- 以上三个字段由 `data_process/brep_process.py` 生成，随其它几何/拓扑字段一并写入同一个 pkl：
  - `face_loop_count`
  - `loop_type_seq`
  - `loop_count_seq`
- 未改动原有字段（如 `edgeFace_adj`, `faceEdge_adj`, `edgeVert_adj`, `fef_adj` 等），与既有训练/推理流程兼容。

## 使用流程（预处理阶段）

1) 按你当前的 STEP 解析与批处理入口，执行数据预处理（不要求修改 `brep_process.py` 的 `__main__`）。
2) 预处理完成后，数据输出目录（例如 `data_process/GeomDatasets/*_parsed`）中的每个 pkl 即包含上述三个新字段。
3) 若后续训练模型需要设定 `count_embed = nn.Embedding(max_count+1, d_model)` 与 `count_head: d_model -> (max_count+1)`，可先用下述方式统计 `max_count`：

```python
import os, pickle, numpy as np
from utils import load_data_with_prefix

folder = 'data_process/GeomDatasets/deepcad_parsed'  # 替换为你的输出目录
max_count = 0
for fp in load_data_with_prefix(folder, '.pkl'):
    with open(fp, 'rb') as f:
        data = pickle.load(f)
    if 'face_loop_count' in data and data['face_loop_count'] is not None:
        if len(data['face_loop_count']) > 0:
            max_count = max(max_count, int(np.max(data['face_loop_count'])))
print('max_count =', max_count)
```

> 说明：`max_count` 用于确定 `count_embed` 与 `count_head` 的输出维度上界；若设得过小将导致索引越界，过大则浪费参数与计算。

## 训练侧建议（仅说明，不包含改代码）

- 建立一个面环序列数据集（或在现有 dataset 上扩展），读取：
  - `loop_type_seq` → 作为类型通道标签（类别：`{0:PAD,1:inner,2:outer,3:face_end}`）。
  - `loop_count_seq` → 作为数量通道标签（结束与 PAD 的 `count=0`）。
- 模型结构（推荐）：共享 backbone，上面接两个输出头：
  - `type_head: d_model -> 4`（预测 0/1/2/3）。
  - `count_head: d_model -> (max_count+1)`。
- Loss：`L = L_type + λ * L_count`，其中 `L_count` 仅在 `type ∈ {1,2}` 的位置参与（忽略 PAD/面结束）。

## 局限与扩展

- 本功能专注于“环数量 / 是否存在内环”的特征层信息，未生成“环→边序列”的细粒度拓扑。若未来需要，可在预处理阶段补充每个环对应的有序边/顶点序列，并基于方向与面法向做更严格的内外环判定。
- 在个别缺少 Outer Wire 的面上，代码做了稳健降级：仍能正确统计环数，并在序列中保留一个外环位以保持格式一致。这不会影响“是否存在内环 / 总环数”的特征使用。

## 变更摘要（Changelog）

- `data_process/brep_process.py`
  - 新增 `from OCC.Core.BRepTools import breptools_OuterWire` 导入。
  - 新增方法 `compute_face_loops_occwl(face_dict)`：基于 OCC/occwl 提取每面的外/内环，并构造全局序列；包含中文注释。
  - 在 `parse_solid()` 中调用上述函数，并将 `face_loop_count`、`loop_type_seq`、`loop_count_seq` 写入 pkl；关键逻辑处均有中文注释。

如需我将“统计 max_count”集成到你的数据转换主流程里（例如预处理结束后自动遍历输出目录打印/保存一个 `max_count.json`），可以告诉我具体的调用入口与目标路径，我再补一个小的实用函数或脚本。
