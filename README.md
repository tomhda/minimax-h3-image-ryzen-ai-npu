# MiniMax-H3-Image on the AMD Ryzen AI NPU

AMD Ryzen AI NPU (XDNA 2) port of the [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) six-step text-to-image model. The default is 1024×1024. Generate up to 4,194,304 pixels directly, including 2048×2048, 1536×2688 and 2688×1536. You can also [render a larger canvas for a smaller PNG](#image-size) or [start from a source image](#image-to-image).

This repository holds the setup, generation and conversion scripts. `setup.ps1` downloads the NPU model files from [Tomoali/MiniMax-H3-Image-ryzen-ai-npu](https://huggingface.co/Tomoali/MiniMax-H3-Image-ryzen-ai-npu).

![Three AI-generated images: a rainy neon street, an anime neon city and a handwritten message card](docs/images/gallery.jpg)

![Four AI-generated examples: a cafe board, a neon sign, a station board and a birthday card](docs/images/samples.jpg)

The AI-generated samples show `cafe-board`, `neon-open`, `station-board` and `birthday-card` from left to right, all with seed 1234.

## What runs where

| Stage | Runs on | Precision and shape |
|---|---|---|
| Qwen3-VL-32B text encoder and token refiner | CPU | The first 50 text layers stream bf16 weights and compute in fp32. Up to 256 tokenizer tokens |
| Diffusion transformer | NPU and CPU | 50 layers × six steps. Four int4/bf16 projections and DynamicDispatch attention on the NPU. The CPU handles modulation, activation, residuals, the schedule and normalization, including Q/K normalization with shared attention |
| Optional source image | CPU | The original fp32 VAE encoder maps the image to a normalized latent |
| ViT decoder | NPU and CPU | 24 layers on overlapping 256×256 tiles, 25 at 1024×1024 and 121 at 2048×2048. The four int4/bf16 projections run on the NPU and attention runs on the CPU. `-Vae cpu` uses the Diffusers fp32 decoder |

[How it works](docs/how-it-works.md) describes the graph splits, memory use and process lifetime.

## Verified configuration

| | |
|---|---|
| Processor | AMD Ryzen AI 7 PRO 350, 8 cores and 16 logical processors |
| Memory | 32 GB |
| OS | Windows 11 Home, build 26300 |
| NPU driver | 32.0.20102.4480 for the new modes, 32.0.203.329 for the earlier measurements |
| Ryzen AI Software | 1.8.0 |
| NPU power mode | Default for the new modes, Turbo for the earlier measurements |
| Power source | AC |

## Install

- [Ryzen AI Software 1.8.0](https://ryzenai.docs.amd.com/en/1.8/inst.html) with its NPU driver and GenAI-SD. Use `-RyzenPath` for a custom installation and `-GenAiSdPath` for a separate GenAI-SD folder.
- Miniforge or another conda installation, PowerShell 7 and Git.
- About 90 GB of free SSD space for installation. See [Disk](#disk) for the measured sizes.

```powershell
git clone https://github.com/tomhda/minimax-h3-image-ryzen-ai-npu
cd minimax-h3-image-ryzen-ai-npu
pwsh -NoProfile -File .\setup.ps1
pwsh -NoProfile -File .\doctor.ps1
```

`setup.ps1` performs five steps.

1. Creates `h3npu-npu` from the Ryzen AI Software `env.yaml`, the AMD wheels and `environments/npu-extra.txt`.
2. Creates `h3npu-text` with Python 3.12.16, PyTorch 2.15.0 CPU, `environments/text.txt` and pinned Diffusers.
3. Downloads the files listed in `manifest.json` into `parts\` at the commit set in `configs/example.json` and verifies their sizes and SHA256 hashes. The list includes `LICENSE` and `NOTICE`. The model card, `.gitattributes` and files under `images/` are excluded from the check. Pass `-HfRevision` to select another full commit hash or `-SkipParts` to verify a local copy without downloading it.
4. Downloads the image tokenizer, the VAE files and the text encoder files from pinned MiniMax revisions. The original diffusion transformer shards are required only for rebuilding.
5. Writes `configs/local.json` for generation and diagnostics.

Use `-MiniMaxPath` for an existing image model folder and `-TextEncoderPath` for an existing `text_encoder` folder. If `text_encoder` is inside the image model folder, setup detects it. `-NpuEnv` and `-TextEnv` select environment names. The scripts call each environment's Python directly.

```powershell
pwsh -NoProfile -File .\setup.ps1 -MiniMaxPath <image-model-folder> -TextEncoderPath <text-encoder-folder> -VerifyModels -SkipDownloads
```

`-SkipDownloads` verifies the local parts and requires local model files. `-VerifyModels` checks each required upstream file's size and SHA256 against its pinned revision. It fetches reference bytes for small files stored directly in Git.

`doctor.ps1` prints the processor, memory, NPU driver, configured paths and package versions. It checks that the model inputs are present and verifies the parts against the release manifest or the local conversion manifests, then runs the first transformer layer on the NPU and checks for finite output. It prints `"ok": true` and `probe exit 0` when the probe passes.

### Disk

| Component | Size |
|---|---:|
| MiniMax files downloaded by default | 56.04 GB |
| NPU parts (Hugging Face) | 21.81 GB |
| Two conda environments | 9.17 GB |
| Local attention cache, created on first use above 1,048,576 pixels | 0.054 GB |

## First image

```powershell
pwsh -NoProfile -File .\gen.ps1 -Items .\examples\one.json -Out .\outputs\first
```

```json
[
  {
    "id": "cafe-board",
    "prompt": "A chalkboard menu standing outside a small cafe that reads 'COFFEE 450円' in white chalk, morning light, realistic photo.",
    "seed": 1234
  }
]
```

The image is written to `<Out>\<id>_s<seed>.png`. Final decoder latents and text embeddings are saved in `latents/` and `text/`. The output folder gets `gen_summary.json`, `text_log.json`, `dit_log.json` and `vae_log.json`. With a source image, `encode_log.json` records the additional encoding stage. The summary lists the generation canvas and PNG dimensions for each item.

| Option | Values |
|---|---|
| `-Fast` | Use direct bf16 buffers, [pack attention inputs in blocks](docs/how-it-works.md#fast-mode), skip empty projection tiles, read ahead and skip unused video frames when encoding a still image. Off by default |
| `-ParallelLoad` | With `-Fast`, create and release each layer's four projection sessions in parallel. Experimental, off by default. Requires the 64-bit ONNX Runtime 1.27.0 DLL from Ryzen AI Software 1.8.0. [How it works](docs/how-it-works.md#parallel-session-loading) |
| `-SharedAttention` | Use one attention graph per worker for canvases up to 1,048,576 pixels. This changes Q/K rounding and can change the image at the same seed. Larger canvases already share a graph |
| `-ResidentLayers` | Keep up to 0–4 transformer layers loaded between steps in each worker, subject to available RAM. Default 0. Has no effect with `-DitRestart 1` |
| `-Quality2K` | Generate at about 4 MP and downsample to the requested PNG size |
| `-TextCache` | Directory for reusable prompt embeddings. Off by default |
| `-InitImage` | One input image for all items in this invocation |
| `-Strength` | Noise level for `-InitImage`, greater than 0 and at most 1. Default 0.75 |
| `-Vae` | `npu` (default) or `cpu` |
| `-Affinity` | `auto` (default) selects the highest EfficiencyClass. `off` uses the inherited affinity |
| `-DitRestart` | `3` (default), `1` or `off`. Number of denoising steps per worker |
| `-TextThreads`, `-ReadWorkers` | Text inference and parallel shard read workers. Defaults 4 and 8 |
| `-DitThreads`, `-VaeThreads` | Host threads for the transformer and decoder. Default 2 each |
| `-Config` | Config path. Default `configs/local.json` |

Exit codes are `0` for all images complete, `3` for prompts over the 256-token limit that were skipped, `2` for bad input or an output folder in use, and `1` for generation failure. `SKIP id=... tokens=...` identifies a skipped prompt. Each successfully generated image replaces any existing PNG with the same filename in the output folder.

The six sample prompts can be run in one invocation.

```powershell
pwsh -NoProfile -File .\gen.ps1 -Items .\examples\repro_1024.json -Out .\outputs\repro
```

## Image size

`width` and `height` in an item set the size of that image. Without them it is 1024×1024.

```json
[
  {
    "id": "cafe-board",
    "prompt": "A chalkboard menu standing outside a small cafe that reads 'COFFEE 450円' in white chalk, morning light, realistic photo.",
    "seed": 1234,
    "width": 768,
    "height": 1344
  }
]
```

- Both values are multiples of 32 and at least 256.
- `width` × `height` is between 589,824 and 4,194,304, the pixel counts of 576×1024 and 2048×2048.
- An item with only one of the two values, or with a size outside these limits, ends the run with exit code `2` before any image is generated.

For a native **2048×2048** image, run the 2K example. For a **1024×1024** PNG from a 2048×2048 generation, use `-Quality2K` with the original example.

```powershell
pwsh -NoProfile -File .\gen.ps1 -Items .\examples\cafe-2k.json -Out .\outputs\large -Fast -TextCache .\cache\text
pwsh -NoProfile -File .\gen.ps1 -Items .\examples\one.json -Out .\outputs\small -Fast -Quality2K -TextCache .\cache\text
```

[MiniMax's server](https://github.com/MiniMax-AI/MiniMax-H3-Image#request-parameters) uses a minimum generation area of 4,194,304 pixels by default. The local `-Quality2K` option follows that approach within the NPU's 4,096 image tokens. It rounds the canvas to multiples of 32 and uses Lanczos to return to the requested dimensions. For example, 1344×768 uses a 2720×1536 canvas. The saved latent keeps the larger dimensions. A direct 1024×1024 run keeps the original 1,024 image tokens.

The first canvas above 1,048,576 pixels compiles one shared attention graph locally with Ryzen AI Software 1.8.0. It reuses the installed parts. [Sampled attention comparisons](docs/how-it-works.md#checking-the-shared-graph) include the measured difference from fp32. Allow 500 MB above any configured free-disk floor during compilation. To rebuild it, remove `cache\attention-4352-v1` while the generator is idle.

For smaller canvases, try `-Fast -SharedAttention` with the [first image](#first-image) command. The first use compiles a separate 47 MB graph in `cache\attention-1280-v1`. Both graphs use the existing model files. [Session reuse](docs/how-it-works.md#session-lifetime-and-processor-affinity) also works independently of the attention option.

`-TextCache` saves one file per prompt and encoder configuration. A hit skips the 50 text layers, even if the seed or image size changes. The token refiner still runs. Keep the directory private and clear it if you replace local weights in place.

| Direct 1024×1024 | Native 2048×2048 |
|---|---|
| ![Café chalkboard beside a window](docs/images/cafe-1024.jpg) | ![Café chalkboard with outdoor tables and a cup behind it](docs/images/cafe-2048.jpg) |

Both images use `cafe-board` and seed 1234. The larger grid changes the noise field and composition. The previews are 1024 pixels wide.

### Earlier rectangular examples

![Two AI-generated images: a portrait cafe board and a landscape birthday card](docs/images/sizes.jpg)

The AI-generated samples show `cafe-board` at 768×1344 and `birthday-card` at 1344×768, both with seed 1234.

These examples use the original 1,280-row attention frame. With the default options, a smaller image in this range takes about as long as 1024×1024.

Measured on the verified machine with seed 1234 and the default options, one execution per row. The comparison columns use the same definitions as [Differences from the official pipeline](#differences-from-the-official-pipeline).

| ID | Size | End-to-end time | Final-latent relative L2 | PNG PSNR | Text in the image |
|---|---|---:|---:|---:|---|
| cafe-board | 768×1344 | 341 s | 0.588 | 12.56 dB | COFFEE 450円 |
| station-board | 1344×768 | 361 s | 0.469 | 15.03 dB | 東京 9:41 |
| concert-poster | 576×1024 | 348 s | 0.957 | 7.20 dB | SILVER NIGHT / DEC 24 19:00 |

- At 768×1344 and 1344×768 the NPU image and the fp32 image show the same scene in nearly the same layout. At 576×1024 the two layouts differ.
- `station-board` at 1344×768 shows the requested text, while the signage above the board, a face and the train are distorted. The fp32 CPU implementation shows the same kind of distortion at this size. The 1024×1024 image of the same prompt and seed does not.
- `neon-open`, `birthday-card` and `price-tag` at 1344×768 took 338–360 s and show the same text as their 1024×1024 images.
- 256×256 ran to completion and produced no recognizable picture. Sizes below 576×1024 pixels are rejected.
- 4096×256 took 347 s. The sign appears twice across the strip.

## Image-to-image

After running [First image](#first-image), try a watercolor variation of the same café board.

```powershell
pwsh -NoProfile -File .\gen.ps1 -Items .\examples\cafe-watercolor.json -Out .\outputs\watercolor -InitImage .\outputs\first\cafe-board_s1234.png -Strength 0.90 -Fast
```

| Source image | Strength 0.90, four denoising steps |
|---|---|
| ![Café chalkboard in morning light](docs/images/cafe-1024.jpg) | ![A painterly variation with pink flowers and a teal chalkboard](docs/images/cafe-watercolor.jpg) |

This experimental mode center-crops the source to fit the generation canvas and adds seeded noise to its latent. Lower strengths preserve more of the source. The generator picks the closest available noise level and runs the remaining steps. The summary records the selected `start_sigma` and `steps`.

| Noise level (rounded) | 0.232 | 0.533 | 0.750 | 0.888 | 0.968 | 1.000 |
|---|---:|---:|---:|---:|---:|---:|
| Denoising steps | 1 | 2 | 3 | 4 | 5 | 6 |

Choose an output path different from the source. At 1.0 the run starts from pure noise. There is no mask or separate reference-image conditioning. A prompt can change any part of the picture, including lettering.

## Measured

### Parallel session loading

With a cached prompt, `-Fast -SharedAttention -ParallelLoad` generated a 1024×1024 image in **199.5 seconds** on a Ryzen AI 7 PRO 350 in both runs. Serial loading took 243.2 seconds. The parallel loader starts the four projection sessions 3 ms apart. Starting them all at once saved setup time but slowed down the subsequent matrix calls.

| Loading method, in test order | Session creation and release | DiT inference | DiT total | End to end |
|---|---:|---:|---:|---:|
| Simultaneous starts (prototype) | 31.7 s | 164.9 s | 202.5 s | 235.9 s |
| Serial | 61.4 s | 143.2 s | 210.2 s | 243.2 s |
| Simultaneous starts (prototype) | 31.8 s | 164.4 s | 201.5 s | 234.1 s |
| `-ParallelLoad` | 29.0 s | 134.6 s | 168.0 s | 199.5 s |
| `-ParallelLoad` | 29.6 s | 134.4 s | 168.5 s | 199.5 s |

All five runs used Ryzen AI Software 1.8.0, `examples/one.json` (31 tokens, seed 1234), six steps, `-Fast -SharedAttention`, the NPU decoder and the default worker restart after three steps. The graph was already compiled. End-to-end time runs from the start of the item through PNG output. The text embeddings, final latents and PNGs matched byte for byte across all five runs. The 18% reduction compares two parallel runs with one serial run on this input. See [per-call timings and limitations](docs/how-it-works.md#why-stagger-the-four-starts).

The first invocation fills the text cache and compiles the 1,280-row attention graph if needed. For a cache hit, repeat with the same prompt and a fresh `-Out` directory. Omit `-ParallelLoad` for the serial comparison.

```powershell
pwsh -NoProfile -File .\gen.ps1 -Items .\examples\one.json -Out .\outputs\parallel -Fast -SharedAttention -ParallelLoad -TextCache .\cache\text
```

### Parallel session loading at 2048×2048

On the same Ryzen AI 7 PRO 350, native 2048×2048 generation took **8 min 35 s** with `-Fast -ParallelLoad`. The serial run took 9 min 11 s. Both used `examples/cafe-2k.json`, seed 1234, a cached 31-token prompt, six steps and the NPU decoder. The 4,352-row attention graph was already compiled and is shared automatically at this size.

| Loading method | Session creation and release | DiT inference | DiT total | End to end |
|---|---:|---:|---:|---:|
| Parallel, 3 ms gap | 30.4 s | 386.5 s | 422.2 s | 514.7 s |
| Serial | 63.3 s | 388.5 s | 457.6 s | 551.2 s |

The parallel run came first. With one run each, the observed difference was 36.5 s (6.6%). Both generated the requested café sign, but the background differed at the same seed. See the [2K output checks and step timings](docs/how-it-works.md#native-2k-comparison).

```powershell
pwsh -NoProfile -File .\gen.ps1 -Items .\examples\cafe-2k.json -Out .\outputs\parallel-2k -Fast -ParallelLoad -TextCache .\cache\text
```

### Fast mode and 2K generation

Ryzen AI 7 PRO 350, 32 GB, NPU driver 32.0.20102.4480, Default power mode, Ryzen AI Software 1.8.0. One run per row with `cafe-board`, seed 1234, 31 tokens, six steps and the NPU decoder. The 1024 pair ran fast first. The 768 pair ran default first. Both runs within each pair used the same text cache setting. Startup time varied.

| Size | Mode | Text cache | Text stage | DiT | Decoder inference | End to end |
|---|---|---|---:|---:|---:|---:|
| 1024×1024 | Default | Off | 33.4 s | 309.4 s | 20.4 s | 369.4 s |
| 1024×1024 | Fast | Off | 49.1 s | 262.7 s | 16.8 s | 334.1 s |
| 768×768 | Default | Hit | 10.8 s | 289.2 s | 13.6 s | 319.4 s |
| 768×768 | Fast | Hit | 18.9 s | 222.0 s | 11.9 s | 257.0 s |
| 2048×2048 | Fast | Hit | 11.0 s | 540.2 s | 73.2 s | 629.0 s |

End-to-end time covers text processing through PNG output, including process startup and handoff. Decoder inference excludes session setup and release. The 2K graph had already been compiled. A text cache hit skips the 50 text layers, so the 2K time represents a repeated prompt. These runs predate the [CPU changes and shared attention tests](docs/how-it-works.md#cpu-changes-in-the-first-transformer-layer).

- At 1024×1024, fast mode reduced end-to-end time by 9.5%. DiT session creation went from 100.1 to 74.8 s and DiT inference from 181.2 to 160.8 s. Each projection still needed five tiles.
- At 768×768, fast mode reduced end-to-end time by 19.5%. It used three of the five projection tiles. [How it works](docs/how-it-works.md#fast-mode) explains the difference.
- The 1024 pair produced byte-identical PNGs, text embeddings and final latents. The 768 pair had identical embeddings but different final latents (relative L2 of 0.176). PNG PSNR was 21.40 dB. Both images showed the requested lettering.
- In a separate 768×768 check, the order was reversed and checksums were recorded. All 2,100 checksums matched across 300 layer calls. Both PNGs and final latents matched the first fast run exactly. Only the first default run differed. The cause is unknown. [Repeated runs can vary](#differences-from-the-official-pipeline).

![NPU Compute utilization during six denoising steps at 1024 and 768 pixels](docs/images/fast-mode.png)

[Japanese chart](docs/images/fast-mode-ja.png) · [Windows counter samples](docs/measurements/fast-mode.csv)

### Earlier 1024×1024 measurements

On the verified machine at 1024×1024 with the default options and a 5 GB free-memory floor.

| Device | Resolution | Steps | End-to-end time per image, median | Mean | Minimum–maximum | DiT inference speed |
|---|---|---:|---:|---:|---:|---:|
| Ryzen AI 7 PRO 350, 32 GB, NPU power mode Turbo | 1024×1024 | 6 | 368 s | 369 s | 352–389 s | 28.6 s/step |

| Stage | Time per image |
|---|---:|
| Text encoder load and conversion | 17.9 s |
| Text encoder inference | 15.2 s |
| DiT session creation | 104.8 s |
| DiT inference, 6 steps | 171.7 s |
| DiT session release | 19.8 s |
| VAE session creation | 2.6 s |
| VAE inference | 21.9 s |
| VAE session release | 2.4 s |

| Memory, one image | Peak |
|---|---:|
| Private bytes of the generation processes: text encoder stage | 3.86 GB |
| Private bytes of the generation processes: DiT stage | 2.91 GB |
| Private bytes of the generation processes: decoder stage | 1.98 GB |
| NPU shared memory of the generation processes (allocated from system RAM) | 1.92 GB |
| Private bytes and NPU shared memory at the same moment | 4.33 GB |
| Decrease in free physical memory | 4.05 GB (11.32 GB → 7.26 GB) |

- Six back-to-back end-to-end executions: the six prompts in `examples/repro_1024.json` (27–43 text tokens) with seed 1234. The stage times and the DiT inference speed are medians of the six.
- Every image goes through all stages. The NPU sessions are created and released for each image.
- The memory values come from a separate execution of `cafe-board` with seed 1234, with process and NPU memory sampled once per second. That execution took 321 s. Generation stops when free physical memory falls below the floor (`min_available_gb`, 5 GB by default).
- CPU time / wall time was 0.92: user and system time of the generation processes divided by the wall time, about one logical processor busy on average. Minimum free physical memory in the six executions was 5.38 GB.
- Text reads overlap inference in the preceding layer. Later DiT workers import during denoising, and decoder startup overlaps the last step.
- Peak GPU engine utilization for generation processes was 0.00% in one-second Windows counter samples.
- All six images completed with finite latents and decoder outputs. The run recorded 0 display-driver resets and 0 new live kernel dumps.

## Differences from the official pipeline

- **Precision and composition.** The four NPU projections use int4 weights and bf16 inputs and outputs. For `cafe-board`, seed 1234, the NPU transformer followed by the fp32 decoder differed from the fp32 CPU implementation of the official equations by 0.437 in final-latent relative L2 and 14.80 dB in PNG PSNR. The comparison used direct 1024×1024 generation for both.
- **Text in images.** The six prompts in `examples/repro_1024.json` were generated with seed 1234 and read at full size. Five images show the requested text. `price-tag` shows りんど where the prompt asks for りんご. The fp32 CPU implementation of the official equations shows the same りんど with seeds 1234 and 42.

  | ID | Requested | In the image |
  |---|---|---|
  | cafe-board | COFFEE 450円 | COFFEE 450円 |
  | neon-open | OPEN 24 HOURS | OPEN 24 HOURS |
  | station-board | 東京 9:41 | 東京 9:41 |
  | birthday-card | Happy Birthday Mekamoto / 2026.11.15 | Happy Birthday Mekamoto / 2026.11.15 |
  | concert-poster | SILVER NIGHT / DEC 24 19:00 | SILVER NIGHT / DEC 24 19:00 |
  | price-tag | りんご 3個 298円 | りんど 3個 298円 |

- **Repeat runs.** The same prompt and seed do not always give the same latent. In 27 runs with the default options, 20 final latents matched an earlier run of the same prompt and seed bit for bit and 7 did not. The cause is unknown.

## Rebuilding the parts

```powershell
pwsh -NoProfile -File .\setup.ps1 -SkipParts -WithDiTWeights
pwsh -NoProfile -File .\convert.ps1 -Verify
```

Building requires 66.29 GB of additional MiniMax files, including the diffusion transformer weights, schedule and output heads. Allow disk space for a second set of parts and the conversion working directory, which peaked at 0.44 GB in the layer conversion measurement.

The converter builds the 200 DiT projections, 50 attention graphs, 96 VAE projections, common casts and CPU tensors, and extracts the text refiner tensors. It partitions and compiles the attention graphs with Ryzen AI Software 1.8.0. Re-run the same command to resume from completed units. The converter checks the recorded file sizes before reusing a unit. `-Verify` checks for finite output from a complete layer of each stage.

The DiT and VAE conversion took 19.8 minutes on the verified machine, including a stop and resume after the first transformer layer. The rebuilt DiT layers 0, 24 and 49 and VAE layers 0 and 23 gave bit-identical outputs to the reference parts on fixed inputs. All 19 refiner tensors match the corresponding upstream tensor data bit for bit.

The default destination is `rebuild\`. Use `-Out` to choose a different directory. To use rebuilt parts, set `parts_path` in `configs/local.json` to the build directory, then run `doctor.ps1` and generate images as usual.

## Repository layout

| Path | Contents |
|---|---|
| `setup.ps1`, `convert.ps1`, `doctor.ps1`, `gen.ps1` | PowerShell entry points |
| `src/` | Text encoder, transformer, decoder and process management |
| `tools/convert/` | Local conversion, partition strategy and finite-output checks |
| `tools/download_models.py`, `tools/make_manifest.py` | Pinned model downloads and SHA256 manifests |
| `configs/example.json` | Revisions and local config layout |
| `environments/` | Pinned packages for both environments |
| `examples/` | Single prompts, 2K and image-to-image examples, and the six-image prompt list |
| `validation/` | Parts integrity, generation tests and bit-level output comparisons |
| `docs/how-it-works.md` | Technical notes |

## License

The original scripts use the MIT License ([LICENSE](LICENSE)). The NPU parts are derivatives of MiniMax-H3-Image under the [MiniMax-H3-Image Community License Agreement](LICENSE-MiniMax-H3-Image.txt). Its Applicable Territory is worldwide, excluding the European Union, the United Kingdom, the Republic of Korea and the United States of America. Its Acceptable Use Policy applies.

The text encoder is obtained from [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/0919fb684102ef115126612f3fbb84d1027e7317/LICENSE) under the MiniMax H3 COMMUNITY LICENSE AGREEMENT. Its Additional Note identifies Qwen3-VL-32B as licensed under the [Apache 2.0 License](https://github.com/QwenLM/Qwen3-VL/blob/main/LICENSE).

This port is unofficial. See [NOTICE](NOTICE) for source and license details.
