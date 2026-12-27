**OBSOLETE — No longer recommended.**

This implementation is no longer maintained. [Amuse](https://github.com/saddam213/AmuseAI/releases/tag/v4.4.0) offers a separate implementation of MiniMax H3 Image.

[Amuse](https://github.com/saddam213/AmuseAI/releases/tag/v4.4.0) is the better choice in every respect.

2026-12-27

| MiniMax H3 Image · 6 steps | [This release](https://github.com/tomhda/minimax-h3-image-ryzen-ai-npu/blob/88a31a6a8bd4a23ae4271fadf2eb20d1b69be0f0/README.md#disk) | [Amuse ClipProj 4B](https://huggingface.co/saddam213/MiniMax-H3-Image-NPU2/tree/f1ff6985843c79aa5dc8a6b8e5d8da288ef79b87) | Download reduction |
| --- | ---: | ---: | ---: |
| Text encoder weights | 53.69 GB (Qwen3-VL-32B, first 50 layers) | **7.27 GB** (Qwen3-VL-4B + projection) | **46.42 GB (86.5%)** |
| Total model download | 77.85 GB (56.04 GB MiniMax + 21.81 GB NPU files) | **[32.3 GB](https://github.com/saddam213/AmuseAI/blob/master/docs/getting-started/ryzen-ai-npu.md#image-models)** | **45.55 GB (58.5%)** |

## License

The original scripts use the MIT License ([LICENSE](LICENSE)). The NPU parts are derivatives of MiniMax-H3-Image under the [MiniMax-H3-Image Community License Agreement](LICENSE-MiniMax-H3-Image.txt). Its Applicable Territory is worldwide, excluding the European Union, the United Kingdom, the Republic of Korea and the United States of America. Its Acceptable Use Policy applies.

The text encoder is obtained from [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/0919fb684102ef115126612f3fbb84d1027e7317/LICENSE) under the MiniMax H3 COMMUNITY LICENSE AGREEMENT. Its Additional Note identifies Qwen3-VL-32B as licensed under the [Apache 2.0 License](https://github.com/QwenLM/Qwen3-VL/blob/main/LICENSE).

This port is unofficial. See [NOTICE](NOTICE) for source and license details.
