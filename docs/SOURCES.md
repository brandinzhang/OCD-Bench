# Sources and licenses · 来源与许可

The [project MIT license](../LICENSE) covers the benchmark's original code. Third-party code, vectors, datasets and weights keep their own terms. The table identifies the sources used to implement and check each adapter.

[项目 MIT 许可证](../LICENSE)适用于本项目原创代码。第三方代码、向量、数据集和权重沿用各自的许可条件。下表列出实现和核对各方法时使用的固定提交。

| Method | Upstream commit · 上游提交 | License at that commit · 许可记录 |
|---|---|---|
| SMILE | [PRIS-CV/On-the-fly-Category-Discovery · 228870c](https://github.com/PRIS-CV/On-the-fly-Category-Discovery/tree/228870caca657db91502d84c2b38996c6e38f9a5) | [MIT](licenses/SMILE.txt) |
| PHE | [HaiyangZheng/PHE · e811cd8](https://github.com/HaiyangZheng/PHE/tree/e811cd88f6173954a5d09d5a713f9bc26f5c652f) | README states MIT. License file absent. · README 声明 MIT，该提交未附许可文件。 |
| SynC | [missBanerjee/SynC · 0baf73a](https://github.com/missBanerjee/SynC/tree/0baf73ad9dea8b13b38f16b046c5b81cc8c49938) | [Apache-2.0](licenses/SynC.txt) |
| AGE | [Ashengl/AGE · d54c314](https://github.com/Ashengl/AGE/tree/d54c3147e61caf82a0de808333cebdc552fcf049) | [MIT](licenses/AGE.txt) |
| LTC | [brandinzhang/LTC · 44584bf](https://github.com/brandinzhang/LTC/tree/44584bfddae5e6b82bbc182f68588a05e45365bb) | No license file found. · 未见许可文件。 |
| TALON | [ynanwu/TALON · 527a22d](https://github.com/ynanwu/TALON/tree/527a22de94945a946f75baac67367b2da3d06395) | No license file found. · 未见许可文件。 |

## Model files · 模型文件

All runs use [DINO v1 ViT-B/16](https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth) with 224 × 224 inputs. The visual LTC adapter also needs the authors' [MKEE generator](https://github.com/brandinzhang/LTC/blob/44584bfddae5e6b82bbc182f68588a05e45365bb/mkee.py). These files are downloaded separately. Review their terms before use or redistribution. The loader checks both files against the [pinned SHA-256 digests](../models/assets.py).

所有实验使用 DINO v1 ViT-B/16，输入分辨率为 224 × 224。纯视觉 LTC 还需上游的 MKEE 生成器。这两个文件单独下载，使用或再分发前请核对其许可条件。加载器按固定 SHA-256 校验文件。

## SynC language priors · SynC 语言先验

The [bundled vectors](../methods/sync/priors) include only the known support classes for each stage. For six datasets we selected the corresponding rows from the [SynC release](https://github.com/missBanerjee/SynC/tree/0baf73ad9dea8b13b38f16b046c5b81cc8c49938) and converted them to NPZ. Stanford Cars uses our reconstruction with the nine prompts from [Appendix A](https://openreview.net/notes/edits/attachment?id=TO4Xacsae5&name=pdf), Llama-2-13B-Chat (Q8_0) and all-MiniLM-L6-v2. Ordinary SynC receives no query labels.

[随附的向量](../methods/sync/priors)按验证和正式测试阶段分别筛选，只保留当前支持集的已知类。六个数据集使用 SynC 发布的向量，按类别提取后转为 NPZ。Stanford Cars 由本项目按论文附录 A 的九个模板，使用 Llama-2-13B-Chat（Q8_0）与 all-MiniLM-L6-v2 重建。普通 SynC 不使用查询样本的真实标签。
