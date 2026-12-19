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

Attention uses one fixed-shape SD DynamicDispatch graph three times, for groups of 24, 24 and 8 heads. The host interleaves the rotary channel pairs and pads the last group to 24 heads. The per-layer 1,280-row graph applies Q/K RMS normalization and RoPE. The shared graphs take pre-normalized Q/K and apply the same RoPE. Each graph computes attention on both V and a validity mark. Dividing the first result by the second removes the contribution of padded rows to the softmax denominator.

CPU tensors provide the timestep embeddings and the six modulation arrays. At each step the CPU projects the latent patches, places the text features in front of the image sequence, applies the step's output head, and advances the latent with the velocity-form schedule.

### Fast mode

`-Fast` writes the active rows into the bf16 views of the input buffers bound to ONNX Runtime. It zeroes the unused rows of the last tile. For qkv and fc1, the CPU converts the first bf16 partial to fp32 and adds the second partial in place, 32 rows at a time. This keeps the original addition order. The first half of the fc1 buffer holds the SiLU result until fc2 consumes it.

The CPU packs Q, K and V into the three attention inputs in blocks of 64 rows. For shared attention it also normalizes Q and K within each block. It reuses one fp32 buffer to join the three head groups. Both modes check each layer's output for NaN and infinity by reducing it to its minimum and maximum, avoiding a full-size boolean mask.

A projection runs once per 256 rows of actual text and image tokens, rounded up. For 31 text tokens, a 768×768 canvas needs three calls per projection instead of five. A 1024×1024 canvas still uses five. The attention frame stays fixed in both cases.

While one layer runs, a single background thread reads the next layer's projection data and any per-layer attention constants into the Windows file cache with a 2 MiB buffer. It makes no calls to the execution provider. `dit_log.json` records the elapsed read time (`read_ahead_s`) and the time the main thread waited for the read (`read_wait_s`). The two operations overlap. The decoder writes projection results into preallocated slices and skips the forced garbage collection after each layer.

#### CPU changes in the first transformer layer

On a Ryzen AI 7 PRO 350, we replayed layer 0 of step 1 with the same 1024×1024 `cafe-board` input, two CPU threads and shared attention. The two versions of `-Fast` used the same live NPU sessions. After two warm-up pairs, we alternated the order for 12 measured pairs. All 24 layer outputs matched byte for byte.

| Median per layer call | Previous CPU code | Blocked CPU code |
|---|---:|---:|
| Whole layer | 459.2 ms | 417.8 ms |
| Projection and attention calls | 342.9 ms | 341.5 ms |
| Work outside those calls | 113.0 ms | 78.2 ms |

The whole layer took 9.0% less time. Projection calls include host transfers and conversion. The last row measures the remainder of each call before taking the median, so the medians need not add up. These timings exclude session setup, release and all other layers.

#### Six-step check with a cached prompt

We also ran all 300 layer calls with seed 1234, `-Fast -SharedAttention`, no resident layers and the NPU decoder. A separate CPU rendering job was active. The first row comes from the [shared graph test](#measuring-1280-row-reuse) below.

| Run | Layer work outside projection and attention calls | DiT wall time | Text stage | End to end |
|---|---:|---:|---:|---:|
| Previous CPU code, first run | 43.54 s | 302.1 s | 21.7 s | 364.4 s |
| Previous CPU code, repeat | 45.41 s | 327.2 s | 47.7 s | 411.4 s |
| Blocked CPU code | 24.72 s | 306.8 s | 18.9 s | 360.7 s |

The layer work column sums the time inside each layer after subtracting its projection and attention calls. It excludes step entry and exit. Startup and background load varied enough to affect the overall times. The new run matched the first run's text embeddings, final latent and PNG byte for byte. The repeat with the previous code produced a different final latent and PNG (35.51 dB PSNR against the other two runs). We have not isolated the cause.

### Session lifetime and processor affinity

By default the runtime creates, runs and releases one layer at a time, keeping one SD DynamicDispatch session alive in each NPU process. In the layer residency experiment, one additional resident transformer layer used about 1.26 GB of NPU shared memory. Shared memory was 1.76 GB with zero resident layers and 9.32 GB with six. The machine exposed 15.9 GB of NPU shared memory.

`-ResidentLayers N` lets a worker keep the first N layers for subsequent denoising steps. A layer is retained only when the worker has another step and available physical memory is at least 2 GB above the configured floor. The next step reuses the projections and their bound buffers, while recomputing all activations from the new input. The worker skips read-ahead for cached layers and releases them on their final use. Check `segments[].layers[].reused` and `retained` in `dit_log.json` for the actual counts.

The first projection call after session creation can take longer as more sessions are created in a process. The transformer starts after the text worker exits and releases its weights. By default a fresh worker takes over after step 3, starting from a saved latent. Imports can overlap during denoising. Session creation waits for the previous worker to exit. The decoder follows the same rule.

On a single processor group with unequal EfficiencyClass values, the generation process selects the highest class and its children inherit the affinity. The Ryzen AI 7 PRO 350 used for verification has eight Zen 5 and eight Zen 5c logical processors. A homogeneous CPU keeps its inherited affinity. The generator requests display and system execution state for the duration of the run and checks available physical memory.

### Parallel session loading

`-Fast -ParallelLoad` uses the ONNX Runtime C API supplied with Ryzen AI Software 1.8.0. The worker checks the DLL version and uses one environment for attention and all 200 int4 projection graphs. The model files stay the same. This path expects the packaged projections with their own `replaced.onnx.data` files. Omit `-ParallelLoad` for development graphs that use `source_refs.json`.

The main thread registers the custom operators and prepares the session options for every projection before starting the pool. Each layer then goes through three phases.

1. Four threads create the qkv, out, fc1 and fc2 sessions. They wait 0, 3, 6 and 9 ms respectively before calling `CreateSession`. These delays are relative to the start of each task. The worker waits for all four sessions to be ready.
2. The main thread runs the layer in order. Only file reads for the next layer can overlap inference.
3. The four threads release the projection sessions together unless the layer is retained. The next layer waits for the group to finish.

In an earlier four-thread test, preparing options and registering custom operators inside each loading thread led to an access violation during session creation in step two. Preparing the options up front passed a three-step test with a byte-identical checkpoint. The cause of the failure is still unknown. The serial path remains the default.

The `parallel_load` fields in `gen_summary.json` and each segment of `dit_log.json` identify the selected path. Each segment also records the requested spacing in `projection_start_gap_s`. Session creation and release times measure elapsed time for each group, including the wait for its slowest thread.

#### Why stagger the four starts?

The first tile of a projection is usually slower than the rest. When all four sessions started together, some projections also took much longer on every subsequent tile. We tested a 3 ms gap between starts on the Ryzen AI 7 PRO 350. The calls still overlap during setup. The tile order, input buffers and weights are unchanged.

To isolate the later calls, we used `segments[].layers[].calls` in `dit_log.json`. For each of qkv, out, fc1 and fc2, we discarded the first call and pooled the remaining `wall_s` values. With 1,024 image tokens and 31 text tokens, this gives four later calls per projection across 50 layers and six steps, or 4,800 timings per image. These include input and output conversion. The 95th percentile is the 4,560th smallest time.

| Run | Session loading | Total for later calls | 95th percentile | Calls over 25 ms |
|---:|---|---:|---:|---:|
| 1 | Simultaneous starts | 81.08 s | 41.97 ms | 1,094 |
| 2 | Serial | 53.13 s | 16.66 ms | 0 |
| 3 | Simultaneous starts | 78.50 s | 39.33 ms | 1,001 |
| 4 | 3 ms gap | 51.06 s | 16.53 ms | 0 |
| 5 | 3 ms gap | 49.69 s | 15.74 ms | 0 |

The [per-layer measurements](measurements/parallel-load.csv) include all five calls for each projection, numbered from 1. Steps and layer indices start at 0. The creation and release columns cover each layer's four sessions. The [end-to-end measurements](../README.md#parallel-session-loading) also include worker initialization and the shared attention graph. All five runs produced identical three-step checkpoints and final PNGs. The reason for the slower calls with simultaneous starts is unknown. The 3 ms setting has only been measured on this machine.

#### Native 2K comparison

At 2048×2048, each projection takes 17 calls for 4,096 image tokens and 31 text tokens. A six-step run includes 19,200 calls after the first tile of each projection. Their 95th percentile was 14.50 ms with staggered loading and 16.64 ms with serial loading. The two runs used the same shared attention graph, the same text cache and no resident layers. Session creation and release accounted for 32.9 s of the 36.5 s difference in end-to-end time.

The text embeddings matched exactly. The checkpoint after three steps differed by 0.049 relative L2, and the final decoder input differed by 0.257 relative L2, using the serial run as the reference. The PNGs had a PSNR of 20.21 dB. Both showed “COFFEE 450円”, with differences in the people and objects behind the sign. These values describe differences between outputs. They do not measure image quality.

In a separate replay of the first six layers of the first step, we ran the previous and current CPU code on the same NPU sessions. We then replayed those layers with parallel loading in a separate process. All 36 comparisons per pair matched byte for byte across the four projections, attention and final layer outputs. The replay covers only six of the 300 layer calls. The cause of the full-run difference is unknown.

The [step timings](measurements/parallel-load-2k.csv) include the earlier 629.0 s run for context. It predates the CPU changes and was measured on a different day. Only the two current runs isolate the loading option. The CSV lists worker setup separately from layer creation. Step wall times exclude worker setup. Projection timings include conversion, and the later-call percentile in each row covers that step's 3,200 calls.

### Shared attention for larger images

Above 1,024 image tokens, the host applies each layer's Q/K RMS normalization in fp32 with the weights in `small.npz`. The rotary embedding, attention and padding correction can then use one 4,352-row graph shared by every layer in a worker. The 4,096 image positions leave room for the full 256-token text input. One session stays open until the worker exits.

On first use, `src/large_attention.py` builds this graph from its dimensions and the installed Ryzen AI Software. It checks the result for a constant value input with padded rows and publishes the directory only after the check succeeds. The cache takes about 54 MB. The 50 original attention graphs remain available for smaller canvases. The projections reuse the installed int4 weights at every size.

With `-SharedAttention`, the same approach uses a 1,280-row graph for 576–1,024 image tokens. A six-step run with the default worker restart uses two attention sessions across 300 layer calls. The per-layer Q/K scales are still loaded from each layer's own weights. Moving normalization to the CPU changes rounding, so compare images as well as timings before choosing this option.

#### Checking the shared graph

Run `python validation/check_large_attention.py` in the NPU environment for 4,352 rows or add `--frame 1k` for 1,280 rows. The test samples queries around padding and rotary-position boundaries, including heads on both sides of the 24-head groups. It compares the generation path with an fp32 reference and a control that applies normalization and rotation on the CPU before passing the selected heads to the same NPU attention kernel.

| Image tokens | Text tokens | Generation path vs fp32 | Control vs fp32 | Generation path vs control |
|---:|---:|---:|---:|---:|
| 576 | 31 | 4.30% | 3.99% | 2.18% |
| 1,024 | 31 | 4.65% | 4.30% | 2.19% |
| 1,024 | 256 | 4.99% | 4.81% | 2.18% |
| 1,056 | 31 | 4.63% | 4.29% | 2.26% |
| 4,096 | 31 | 5.07% | 4.73% | 2.12% |
| 4,096 | 256 | 5.20% | 4.94% | 2.08% |

Values measure relative L2 differences on synthetic attention queries. The check requires finite outputs, less than 5% difference between the two NPU paths and at most one percentage point more error against fp32 than the control. For a separate 5% fp32 limit, add `--max-fp32-l2 0.05`. Both 4,096-token cases exceeded that stricter limit on the verified system.

#### Measuring 1,280-row reuse

On a Ryzen AI 7 PRO 350, we generated `cafe-board` at 1024×1024 with seed 1234, six steps, a cached prompt and the NPU decoder. Both runs used `-Fast` and the default three-step worker lifetime. The shared graph was compiled before timing. Background CPU load and startup time varied, so the difference between these two single runs includes more than the effect of sharing attention.

| Setting | DiT session creation | DiT session release | DiT wall time | End to end |
|---|---:|---:|---:|---:|
| Per-layer attention | 132.76 s | 32.76 s | 416.5 s | 510.1 s |
| `-SharedAttention` | 70.49 s | 26.65 s | 302.1 s | 364.4 s |

The text embeddings matched exactly. The shared run differed from the per-layer run by 0.116 relative L2 in the final latent. The two PNGs had a PSNR of 24.39 dB. This measures a difference between two generated images. Neither image is a reference for quality.

To check the direction of the timing change, we replayed the first three layers three times with the same first-step inputs in one process. We measured per-layer attention, shared attention and shared attention with the first two layers retained, then reversed the order. Each time includes session creation, inference and release for the nine calls, excluding the initial anchor sessions.

| Order | Per-layer | Shared | Shared with two layers retained |
|---|---:|---:|---:|
| Forward | 9.835 s | 8.597 s | 7.084 s |
| Reverse | 9.984 s | 8.794 s | 7.006 s |

All 18 layer outputs from the two retention tests matched the corresponding shared-attention outputs byte for byte. Only two of 50 layers would be retained during a full run. The savings in this three-layer test do not scale to the whole image.

With all 50 layers and the same saved input, the first three denoising steps took 155.59 s with shared attention alone and 157.24 s with `-ResidentLayers 2`. Four layer calls reused sessions. The checkpoint after step three matched byte for byte. Sampled peak NPU shared memory for the worker rose from 1.50 to 3.75 GB. We saw no overall benefit from retaining two layers in this test and leave retention off by default.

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
