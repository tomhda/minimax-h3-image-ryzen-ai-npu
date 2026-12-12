# How it works

MiniMax-H3-Image uses a 50-layer diffusion transformer, six denoising steps and a 24-layer ViT decoder. A latent has 24 channels. Each 2×2 latent patch occupies one image token and covers 32×32 pixels. Up to 256 text tokens share the sequence.

| Generation canvas | Latent grid | Image tokens | Attention rows | Decoder tiles |
|---|---|---:|---:|---:|
| 1024×1024 | 64×64 | 1,024 | 1,280 | 25 |
| 2048×2048 | 128×128 | 4,096 | 4,352 | 121 |

## Text encoder

The CPU reads the Qwen3-VL token embedding rows referenced by the prompt and streams layers 0–49 from the safetensors shards. Tokenization uses the image model's tokenizer without special tokens or a chat template. Windows unbuffered reads load the next layer's bf16 tensors while the current layer runs in fp32. The refiner loads its condition projection and two transformer layers from `refiner/weights.safetensors` and prepares the 5,120-channel encoder output for the DiT. It also prepares the position embeddings and modulation tags used in denoising.

With `-TextCache`, the key covers the token IDs, text repository, revision and local path, image revision, PyTorch version and thread count. A cache entry contains only the fp32 output before refinement. The loader checks its shape, type and finiteness. A cache hit still recomputes the refiner output, positions and tags for the current canvas.

## Transformer

Each layer has four int4 projections and one DynamicDispatch attention session. The host runs the RMS normalization outside attention, modulation, SwiGLU activation and residual additions.

| Projection | Full input → output width | NPU split |
|---|---|---|
| qkv | 5,376 → 21,504 | Input width |
| out | 7,168 → 5,376 | Output width |
| fc1 | 5,376 → 28,672 | Input width |
| fc2 | 14,336 → 5,376 | Output width |

Asymmetric int4 quantization uses 128 input channels per group and selects the lowest squared error among nine clip ranges. The packer pads channels to shapes supported by the Ryzen AI Software kernels. The host casts each 256-row input tile to bf16 and converts the output pieces to fp32. It sums the input-width partial results in fp32 in their original order. The default path processes all five or seventeen tiles in the selected frame.

Attention uses one fixed-shape SD DynamicDispatch graph three times, for groups of 24, 24 and 8 heads. The host interleaves the rotary channel pairs and pads the last group to 24 heads. The 1,280-row graph applies Q/K RMS normalization and RoPE. The larger graph takes pre-normalized Q/K and applies the same RoPE. It computes attention on both V and a validity mark. Dividing the first result by the second removes the contribution of padded rows to the softmax denominator.

CPU tensors provide the timestep embeddings and the six modulation arrays. At each step the CPU projects the latent patches, places the text features in front of the image sequence, applies the step's output head, and advances the latent with the velocity-form schedule.

### Fast mode

`-Fast` writes the active rows into the bf16 views of the input buffers bound to ONNX Runtime. It zeroes the unused rows of the last tile and converts the returned bf16 pieces directly into the fp32 destination. Input-width splits still accumulate in the original order. The first half of the fc1 buffer holds the SiLU result until fc2 consumes it.

A projection runs once per 256 rows of actual text and image tokens, rounded up. For 31 text tokens, a 768×768 canvas needs three calls per projection instead of five. A 1024×1024 canvas still uses five. The attention frame stays fixed in both cases.

While one layer runs, a single background thread reads the next layer's projection data and any per-layer attention constants into the Windows file cache with a 2 MiB buffer. It makes no calls to the execution provider. `dit_log.json` records the elapsed read time (`read_ahead_s`) and the time the main thread waited for the read (`read_wait_s`). The two operations overlap. The decoder writes projection results into preallocated slices and skips the forced garbage collection after each layer.

### Session lifetime and processor affinity

The runtime creates, runs and releases one layer's projections and attention at a time. It keeps one SD DynamicDispatch session alive in each NPU process. In the layer residency experiment, one additional resident transformer layer used about 1.26 GB of NPU shared memory. Shared memory was 1.76 GB with zero resident layers and 9.32 GB with six. The machine exposed 15.9 GB of NPU shared memory. One-layer streaming fits this budget.

The first projection call after session creation can take longer as more sessions are created in a process. The transformer starts after the text worker exits and releases its weights. By default a fresh worker takes over after step 3, starting from a saved latent. Imports can overlap during denoising. Session creation waits for the previous worker to exit. The decoder follows the same rule.

On a single processor group with unequal EfficiencyClass values, the generation process selects the highest class and its children inherit the affinity. The Ryzen AI 7 PRO 350 used for verification has eight Zen 5 and eight Zen 5c logical processors. A homogeneous CPU keeps its inherited affinity. The generator requests display and system execution state for the duration of the run and checks available physical memory.

### Shared attention for larger images

Above 1,024 image tokens, the host applies each layer's Q/K RMS normalization in fp32 with the weights in `small.npz`. The rotary embedding, attention and padding correction can then use one 4,352-row graph shared by every layer in a worker. The 4,096 image positions leave room for the full 256-token text input. One session stays open until the worker exits.

On first use, `src/large_attention.py` builds this graph from its dimensions and the installed Ryzen AI Software. It checks the result for a constant value input with padded rows and publishes the directory only after the check succeeds. The cache takes about 54 MB. The 50 original attention graphs remain available for smaller canvases. The projections reuse the installed int4 weights at every size.

#### Checking the shared graph

Run `python validation/check_large_attention.py` in the NPU environment. The test samples queries around padding and rotary-position boundaries, including heads on both sides of the 24-head groups. It compares the generation path with an fp32 reference and a control that applies normalization and rotation on the CPU before passing the selected heads to the same NPU attention kernel.

| Image tokens | Text tokens | Generation path vs fp32 | Control vs fp32 | Generation path vs control |
|---:|---:|---:|---:|---:|
| 1,056 | 31 | 4.53% | 4.25% | 2.24% |
| 4,096 | 31 | 5.06% | 4.67% | 2.14% |
| 4,096 | 256 | 5.07% | 4.84% | 2.05% |

Values measure relative L2 differences on synthetic attention queries. The check requires finite outputs, less than 5% difference between the two NPU paths and at most one percentage point more error against fp32 than the control. For a separate 5% fp32 limit, add `--max-fp32-l2 0.05`. Both 4,096-token cases exceeded that stricter limit on the verified system.

## Source image

With `-InitImage`, the CPU applies the EXIF orientation, converts to RGB and fits the source to the generation canvas with a centered crop. It normalizes the channels with the inverse of the decoder's RGB transform. The original tiled VAE encoder runs in fp32. The posterior mode is normalized with the VAE's per-channel latent mean and standard deviation.

The encoder uses causal 3D convolutions. A still image has a single frame. The two earlier frames are zero padding, even when the temporal stride is two. In fast mode the CPU uses only the final temporal slice of each such kernel, preserving the spatial padding and stride. The stored VAE weights are unchanged. A different accumulation order can produce small fp32 differences.

On the Ryzen AI 7 PRO 350, the 1024×1024 café board took 71.8 s to encode with the original kernels and 27.3 s with 30 single-frame kernels. Each timing includes VAE loading and one encoding, with four threads. Both runs used the same source pixels and canvas. The normalized source latents differed by 2.98 × 10⁻⁷ in relative L2. These timings exclude text encoding, denoising and decoding.

The six output heads and modulations correspond to six fixed timesteps. The closest nonzero schedule value to `-Strength` selects the first step. The starting latent is `(1 - sigma) * source + sigma * seeded_noise`. Subsequent workers resume from the saved latent without mixing noise again. This is a whole-image variation technique. It has no separate reference tokens or mask.

## Decoder

A 64×64 latent is denormalized and decoded as a 5×5 grid of 16×16 latent tiles. Each produces a 256×256 image tile. The decoder batches the 25 tiles through one layer at a time, runs the four int4 linear projections on the NPU and computes attention on the CPU. Neighboring image tiles are blended across 64 pixels to produce the 1024×1024 RGB image. The CPU option uses the Diffusers fp32 decoder on the same tile grid. Above 1,024 image tokens, both decoders limit batches to 25 tiles. Each NPU layer processes all its batches before releasing the weights. With `-Quality2K`, the final RGB image is resized with Lanczos after stitching.

## Image sizes

An image of width W and height H has (W/32) × (H/32) image tokens. The frame holds the text rows first, the image rows next and zero rows last, and the attention graph takes the rotary cos/sin values and the validity mark of every row as inputs. The two frames cover 576–1,024 and 1,025–4,096 image tokens respectively. The host computes the rotary values for the latent grid of the generation canvas. Rows after the image are handled by the validity mark, the same as text padding. The timestep embeddings, modulation arrays and schedule do not depend on the size.

The decoder keeps 256×256 image tiles. Along each axis it uses the tile count and overlaps that Diffusers uses for that length: four tiles for 768 pixels with overlaps of 96, 80 and 80 pixels, and seven tiles for 1,344 pixels with overlaps of 80, 80, 80, 80, 64 and 64 pixels.

## Conversion and runtime limits

Ryzen AI Software supplies instruction streams for specific tensor dimensions. A single projection at the transformer's original widths does not fit the available kernel shapes. CPU-side concatenation and addition assemble the supported subprojections. The 56-head attention likewise uses the available 24-head SD kernel.

Concurrent NPU work in separate generation processes has produced invalid outputs in testing. Sustaining all layer sessions would exceed the shared memory available on the verified machine. SD DynamicDispatch sessions can also fault during normal native-library shutdown. An NPU worker saves its result and exit status before ending through the Windows process API.

Setup downloads the compiled attention graphs and constants, packed projections, and CPU tensors from a fixed Hugging Face commit, then checks each file against the SHA256 manifest. For local builds, the converter creates each unit in its working directory, checks its required files, then moves the finished unit into the build directory. On restart, it clears temporary units and checks completed file sizes before reusing them. The native partitioner is called through an ASCII directory junction when the output path contains non-ASCII characters.
