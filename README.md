# WXNet 去雾模型维护说明

---

## 1. 模型参数

| 项 | 值 |
|---|---|
| 结构 | WXNet（NAFNet-width32，12 层 middle block 残差） |
| 参数量 | 29.16 M |
| 计算量 | 16 GFLOPs @ 256×256 |
| 输入 / 输出 | RGB，0–1，NCHW，静态 256×256 |
| ONNX | `weights/nafnet_dehaze_w32.onnx`，112 MB，opset 13 |
| ONNX MD5 | `A98C4209E0B2CF73F02E98C595FE9144` |

---

## 2. 推理效果

| 项 | PSNR |
|---|---|
| SOTS indoor 500 对平均 | 36.06 dB |
| SOTS indoor 单张 1400_1 | 34.658 dB |
| 手机端实测（620×460，6 块，CPU fp16 4 线程） | 35.540 dB / 1.5–1.7 s |
| 手机端同图 fp32 对照 | 35.523 dB / 2.6 s |

> 端侧 fp16 需要配合第 5 节的分层池化改写，否则会掉到 28 dB 级。Vulkan fp16 准确但更慢（378 vs 238 ms/块），NNAPI 不支持 LayerNorm。详细取舍见 `docs/QNN云机转换维护.md` 10.5 节。

---

## 3. 推理脚本

```bash
python scripts/bench_onnx_256.py <lq_dir> <gt_dir> <model.onnx>
```

`lq_dir` 放 SOTS 的 hazy 图，`gt_dir` 放对应 GT（`1400_3.png` → `1400.png`），脚本默认取前 10 个场景，输出每张的耗时与 PSNR。

---

## 4. 权重文件

ONNX 完整文件 112 MB，超过 GitHub 单文件 100 MB 限制，拆成两卷存放：

| 文件 | 大小 |
|---|---|
| `nafnet_dehaze_w32.onnx.part1` | 58,656,799 B |
| `nafnet_dehaze_w32.onnx.part2` | 58,656,800 B |

合并还原（按顺序拼接）：

```powershell
copy /b nafnet_dehaze_w32.onnx.part1+nafnet_dehaze_w32.onnx.part2 nafnet_dehaze_w32.onnx
```

```bash
cat nafnet_dehaze_w32.onnx.part1 nafnet_dehaze_w32.onnx.part2 > nafnet_dehaze_w32.onnx
```

完整文件 MD5：`a98c4209e0b2cf73f02e98c595fe9144`

---

## 5. fp16 精度修复：分层池化

### 现象

同一份权重，PyTorch 上 fp16 只掉 0.08 dB，但端上 MNN 的 CPU fp16 路径掉到 **28.4 dB**（约 −8 dB），fp32 正常。

| 环境 | fp32 | fp16 |
|---|---|---|
| PyTorch（20 对 SOTS） | 35.726 dB | autocast 35.724 / `half()` 35.644 |
| 手机 MNN CPU（256 单块） | 38.28 dB（vs GT） | 28.75 dB |

### 根因

NAFBlock 的 SCA 分支是 `nn.AdaptiveAvgPool2d(1)`，对每个通道**一次性累加 256×256 = 65,536 个元素**。fp16 累加器上限 65,504，和值越过该上限即溢出为 `inf`，通道注意力权重失效。PyTorch 的 `avg_pool` 内部用 fp32 累加，所以离线复现不出来。

ONNX 图中对应 **36 个 `GlobalAveragePool`**（每个 NAFBlock 一个）。

### 修复

把每个 `GlobalAveragePool` 换成等窗分层池化：

```
256×256 --avg_pool(16)--> 16×16 --avg_pool(4)--> 4×4 --avg_pool(4)--> 1×1
```

每级最多累加 256 个元素，远离上限；等窗条件下多层 `avg_pool` 与一次全局均值**数学等价**，权重不变、无需重训。

### 验证

| 项 | 数值 |
|---|---|
| ONNX 改写前后输出差异 | 150.06 dB（等价） |
| 原模型 fp16 vs fp32 | 28.65 dB（崩） |
| 分层池化 fp16 vs fp32 | 66.48 dB（等价） |
| 单块耗时（CPU fp16） | 237.8 ms（fp32 为 386.5 ms） |
| 整图 620×460 六块 | 1.5–1.7 s，PSNR 35.540 dB |

改写脚本与完整报告见 `S/wxnet_port/`（`scripts/01_patch_hier_pool.py`、`WXNET_移植验证报告.md`）。

