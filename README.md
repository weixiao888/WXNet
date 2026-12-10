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

