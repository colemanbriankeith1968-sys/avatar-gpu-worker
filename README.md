# avatar-gpu-worker

Milestone 2 scaffold for Brian Coleman's Commercial Avatar Platform.
One RunPod Serverless container serves batch MP4 generation and live chunked audio-to-frame.

Primary model: **Ditto** (Apache-2.0, [antgroup/ditto-talkinghead](https://github.com/antgroup/ditto-talkinghead)).
Fallback: **MuseTalk 1.5**, selected with `MODEL_BACKEND=musetalk` or per-request `"backend": "musetalk"`. MuseTalk code is MIT; its README says commercial use of the weights needs HDTF confirmation. One warm worker can keep Ditto loaded and lazy-load MuseTalk on the first MuseTalk request.

## Layout

| Path | Purpose |
| --- | --- |
| `Dockerfile` | CUDA 12.1, Python 3.10, PyTorch, Ditto, optional MuseTalk |
| `src/handler.py` | Serverless entrypoint: `batch`, `live`, `health` |
| `src/models.py` | Weights from `/runpod-volume/models`, else download on cold start; `JobInput` validation |
| `src/ditto_likeness.py` | Lower-face PutBack mask and Ditto likeness setup kwargs |
| `src/ditto_smile.py` | Optional speech-gated smile / grin / width offsets |
| `src/ditto_mouth.py` | Optional lip-opening scale/cap and pause closure in expression space |
| `src/musetalk_engine.py` | Warm in-process MuseTalk 1.5 FP16 engine |
| `bench/run_benchmark.py` | Cold/warm latency, scale-to-zero, cost/min. Read-only unless `--endpoint-id` |
| `client/canvas_idle_loop.html` | Single-canvas no-flash idle loop harness |
| `client/canvas_idle_loop.js` | Double-buffered `requestVideoFrameCallback` loop + luma flash detector |

## Modes

```json
{ "input": { "mode": "health" } }
```

```json
{
  "input": {
    "mode": "batch",
    "face_id": "liora-navy-suit",
    "image_b64": "<png>",
    "audio_b64": "<wav>",
    "backend": "musetalk",
    "batch_size": 16,
    "encoder": "ultrafast"
  }
}
```

Batch returns `mp4_b64` / `video_base64` plus `video_bytes` and telemetry: `load_ms`, `infer_ms`, `audio_sec`, `rtf`, `gpu_name`, `runtime`, `cfg`. Pass `"return_video_base64": false` to skip base64 encoding on warm benchmark calls; `video_bytes` is still returned.
Ditto batch telemetry also includes stage timings (`setup_ms`, `audio_load_ms`, `run_ms`, `close_ms`, `mux_ms`), `face_cache_hit`, `sampling_timesteps`, and `chunksize`.
`image_url` / `audio_url` are accepted instead of base64. A previously seen `face_id` can omit the image.

Optional Ditto request fields (no rebuild): `sampling_timesteps` (clamped to 5–50), `chunksize` (3 ints), `overlap_v2`, `max_size`, `crop_scale`, `emo`, `fade_in`, `fade_out`, and `trim_to_audio` (default `true`, muxes with ffmpeg `-shortest`).

Ditto can also take a looping source video and likeness-preserving paste modes:

- `source_video_base64`: base64 MP4 such as a 25 fps `idle_smooth.mp4`. `source_image_base64` / `image_b64` stay valid; at least one source is required.
- `ditto_likeness_mode`: `default` (original PutBack mask), `lower_face` (keep source eyes/forehead, generate mouth/jaw), or `full_tuned` (full face with reduced pose).
- Fine-tuning: `ditto_mask_y_start` (0.51), `ditto_mask_y_end` (0.59), `ditto_pose_scale` (0.20), `ditto_exp_scale` (0.90).
- `neutralize_source_lips` (default `false`): keep the source video's eyes, brows, smile, cheeks, and head motion, and replace only Ditto's 6 lip keypoints `[6, 12, 14, 17, 19, 20]` on the driving mix with a constant closed-mouth reference so audio drives the mouth. Optional `neutral_mouth_image_base64` supplies that closed-mouth portrait; otherwise the worker picks the most-closed-mouth frame from the source video. Source `x_s_info` / `f_s` stay intact so `warp_f3d` still uses the true per-frame `kp_source`.
- Optional smile keys from the previous change: `ditto_smile_lift`, `ditto_mouth_width`, `ditto_grin`, `ditto_smile_attack_ms`, `ditto_smile_release_ms`. These only add speech-scaled lip offsets.

Mouth opening and pause closure are separate optional keys. They change nothing when unset. After Ditto mixes source and audio, `_fix_exp` keeps audio only on lip keypoints `[6, 12, 14, 17, 19, 20]`. The worker edits those driving lip values immediately before `transform_keypoint`, so source `kp_source` / `warp_f3d` stay aligned with `f_s`. Lip `exp` X is treated as width and lip `exp` Y as vertical opening. That axis assignment matches LivePortrait's smile / lip sliders; confirm the rendered sign on GPU.

- `ditto_mouth_open_scale` (`0..1`, inactive when unset): scales each lip keypoint's Y deviation from the closed-lip pose. `1` leaves opening unchanged. `0` removes vertical opening. Lip X, non-lip keypoints, head pose, and frame timing stay on the driving result.
- `ditto_mouth_open_cap` (expression-space lip Y span, `0 < cap <= 1`, inactive when unset): if the current lip Y span is above the cap, interpolate lip Y toward the closed pose until the span meets the cap. Width is unchanged. The useful numeric cap depends on the identity and needs a GPU render.
- `ditto_pause_close` (`0..1`, inactive when unset or `0`): during audio silence, ease the six lip keypoints toward the closed-lip pose. `1` reaches that pose; smaller values stop short.
- `ditto_pause_attack_ms` (default `80`): close ease-in after a qualifying pause starts.
- `ditto_pause_release_ms` (default `60`): reopen ease-out that begins this many milliseconds before speech returns, so the lips are opening for the next word.
- `ditto_pause_min_ms` (default `120`): silences shorter than this are ignored, so brief gaps between words do not flap.
- `ditto_closed_mouth_image_base64`: optional portrait of the same person with closed lips. Only its lip keypoints are copied into the closed pose. Head pose, identity, and non-lip expression stay on the source/driving mix. If this key is omitted, the worker uses `neutral_mouth_image_base64` when present, otherwise the most-closed source frame. A source that smiles with parted lips throughout needs the closed-lip portrait.
- `ditto_lower_lip_raise` (`0..1`, default `0`): after open-scale and open-cap, move only the selected lip keypoints on Y toward the closed-pose Y: `y = y + raise * (1 - pause_weight) * (closed_y - y)`. The edit runs only when the lip Y span is more open than the closed pose, and it never crosses the closed Y. Upper lip, mouth corners, X, and Z stay unchanged. The `(1 - pause_weight)` factor leaves full pause closure unchanged and eases the raise as pause weights rise and fall.
- `ditto_lower_lip_keypoints` (default `[17]`): lip indices from `[6, 12, 14, 17, 19, 20]` that receive the raise. LivePortrait does not publish upper/lower labels for these implicit keypoints. Its `lip close <-> open` slider edits keypoint 19 Y/Z and a small 17 Y, while `smile` edits 14, 20, and 17. Use this list to test 17, 19, or both.
- `ditto_corner_hold` (`0..1`, default `0`): on Y only, pull the selected lip keypoints toward a slow causal baseline of each keypoint's own speaking position. The baseline is a running average of the pre-control driving Y, updated only while `pause_weight < 0.05`, so pauses do not drag it down. The first frame seeds the baseline and applies no pull. During pause close, those keypoints' Y blend toward the held baseline instead of fully toward the closed-pose Y, in proportion to this strength. X, Z, and every other lip keypoint still close as before, so the lips can still meet. Batch and live use the same causal update and add no delay. State resets each job.
- `ditto_corner_keypoints` (default `[14, 20]`): lip indices from `[6, 12, 14, 17, 19, 20]` that receive corner hold. LivePortrait's smile slider edits 14, 20, and 17, and it publishes no corner labels. The default `[14, 20]` is a hypothesis to be tested by render.
- `ditto_corner_hold_window_ms` (default `800`, range `40..4000`): time constant of the causal corner baseline. Larger values move the baseline more slowly.
- `ditto_lip_offsets` (default none): optional map of lip keypoint index to `[dx, dy, dz]` in Ditto/LivePortrait `exp` units. JSON string keys are accepted. Indices must be in `[6, 12, 14, 17, 19, 20]`. Each axis is limited to the largest lip edit LivePortrait's own sliders apply: X `+/-0.09` (pouting adds the slider value directly to keypoint 19 X), Y `+/-0.12` (lip close/open max `120 * 0.001` on keypoint 19 Y), Z `+/-0.015` (grin max `15 * 0.001` on keypoint 20 Z). Offsets apply while speaking, scaled by `(1 - pause_weight)` and by mouth openness relative to the closed pose (`0` at closed, easing to `1`), so closed lips and full pauses do not shift. Axis signs follow `LivePortrait/src/gradio_pipeline.py`, where these values are added to `delta_new` / `exp` before the keypoint transform: index 0 is X, and pouting does `kp 19 X += slider`; index 1 is Y, smile does `kp 14 Y += smile * -0.02` and `kp 20 Y += smile * -0.01`, and lip open does `kp 19 Y += slider * 0.001`; index 2 is Z, smile does `kp 17 Z += smile * 0.003`, grin does `kp 20 Z += grin * -0.001`, and lip open does `kp 19 Z += slider * 0.0001`. Confirm the rendered direction on GPU.
- `ditto_corner_lift` (`0..1`, default `0`): after putback and before encoding, lift the mouth corners on the finished RGB frames as the lips close. `0` leaves the existing writer path unchanged and does not load a landmarker. Landmarks come from MediaPipe FaceMesh bundled in the image; the model is loaded once per worker, on the first corrected frame. Suggested start: `0.7`. Smoothing is in milliseconds, converted by the worker's 25 fps: the corner baseline uses a 750 ms sigma, landmark and closure-weight smoothing use about 31 ms, and lift smoothing uses about 42 ms. Pixel thresholds are scaled by eye distance relative to the 56.9 px prototype face: lift is full below 2 px of lip opening and zero by 8 px, the speaking baseline ignores openings below 6 px, and the lift is capped at 3 px. Batch uses the prototype's symmetric baseline and holds a finite look-ahead window, then flushes every frame at close. Live uses a causal trailing baseline and adds no frame delay. The warp runs only in a mouth crop. Nose base, jaw, and outer cheeks stay fixed, the fade is smooth, and the lift is upward only. Lift stays at 0 until a speaking baseline exists, and it fades out after recent speech runs out, including a silent closed start and a long pause. Short landmark gaps up to 200 ms are interpolated. A longer gap eases the lift out and back in, and frames with no usable landmarks pass through. A missing face or a landmark jump eases the correction instead of dropping it in one frame, and tracking resumes after the face stays at the new position. This stage never fails the render. Telemetry reports strength, mean and max lift in px, frames corrected and skipped, and ms per frame.
- `ditto_lip_smooth` (`0..1`, default `0`): after the mouth controls, zero-phase smooth the six driving lip keypoints on all three axes. `0` leaves the lips unchanged. The filter does not skip large moves or closed frames. Input closures stay on the same frame and depth, and neighbouring frames ease toward each closure. Suggested start: `0.6`.
- `ditto_lip_smooth_lookahead` (integer `1..12`, default `3`): ease radius in frames. Batch waits for the full driving sequence, smooths it, then stitches, so the output frame index stays aligned with the audio. Live holds `2 * lookahead` future frames so the window matches the full-clip smoother, which adds `2 * lookahead * 40` ms. Default live latency is 240 ms. If the smooth hook cannot be installed, a request with `ditto_lip_smooth` above 0 fails instead of rendering unsmoothed.

Invalid ranges raise `ValueError`. Effective mouth settings are echoed as `ditto_mouth` in the batch payload and telemetry, including `ditto_lower_lip_raise`, `ditto_lower_lip_keypoints`, the mean and max raise actually applied, `ditto_corner_hold`, `ditto_corner_keypoints`, `ditto_corner_hold_window_ms`, `ditto_lip_offsets`, the mean and max corner correction and lip offset actually applied, `ditto_lip_smooth`, `lip_step_max_before`, `lip_step_max_after`, `lip_smooth_mode`, and `lip_smooth_latency_ms`. Mouth-control order is open scale, open cap, lower-lip raise, lip offsets, corner hold, then pause close.

`lower_face` sets `use_d_keys=("exp",)` so pitch/yaw/roll/t stay on the source video. The selected mode is echoed in the response and telemetry.

```json
{
  "input": {
    "mode": "live",
    "face_id": "liora-navy-suit",
    "audio_chunks": ["<wav chunk base64>"]
  }
}
```

Live yields JPEG frames. RunPod streams generator yields from `/stream`. By default each message is one frame with `seq` and `jpeg_b64`, same as before. Set `ditto_live_frame_group` to an integer `2..16` to send several frames in one `/stream` message. The first frame is still sent immediately. Later frames are flushed when the group is full, when `ditto_live_group_hold_ms` elapses (default `80`, range `1..500`), or at the end of the job. A grouped message has `seq_start`, `seq`, and `jpeg_frames`, where each item is `{ "seq", "jpeg_b64" }`. The done message still uses `frames` as the sent-frame count. The final done message includes `telemetry.pipeline_ms` and `telemetry.delivery` (`messages`, `delivery_ms`, `first_frame_ms`, `frame_group`, `group_hold_ms`). Face PNG paths are cached per `face_id` on the worker. Ditto `avatar_registrar` / `source_info` is also cached in memory by image SHA-256 (up to 16 entries) so warm requests skip face detection and appearance encoding.

## Weights

1. `/runpod-volume/models/ditto` if a network volume is attached.
2. `/models/ditto` if already downloaded on this worker.
3. Hugging Face `digital-avatar/ditto-talkinghead` when `ALLOW_MODEL_DOWNLOAD=1` (default). Download during handler start is billed.

MuseTalk 1.5 looks for `musetalkV15/unet.pth`, `musetalkV15/musetalk.json`, `sd-vae/config.json`, and `whisper/config.json` under `MODEL_ROOT/musetalk` or `MODEL_CACHE/musetalk`. Missing files download from `TMElyralab/MuseTalk`, `stabilityai/sd-vae-ft-mse`, and `openai/whisper-tiny` when `ALLOW_MODEL_DOWNLOAD=1`.

Default Ditto runtime is TensorRT Ampere+ with `v0.4_hubert_cfg_trt_online.pkl`. Override without rebuilding:

- `DITTO_RUNTIME=auto` (default), `tensorrt`, or `pytorch`
- `DITTO_CFG=online` (default) or `offline`
- `DITTO_SAMPLING_TIMESTEPS=15` (default, clamped to 5–50; Ditto's own default is 50)
- `DITTO_CHUNKSIZE=3,5,2` (default online chunk triple)

The worker imports `stream_pipeline_online` when the selected cfg name contains `online`, otherwise `stream_pipeline_offline`.

## Build path

This repository is on GitHub at `colemanbriankeith1968-sys/avatar-gpu-worker`. RunPod Serverless can build a worker from GitHub: it clones the repo, builds the Dockerfile, and stores the image in Runpod's registry. See [Deploy workers from GitHub](https://docs.runpod.io/serverless/workers/github-integration).

1. In the Runpod console, connect GitHub and grant access to this repository.
2. Create a Serverless endpoint, import this GitHub repo, and select branch `main` after merge (or this PR branch for a preview build).
3. Dockerfile path: `Dockerfile` (repository root).
4. After merge, create a GitHub release to trigger a rebuild of an existing GitHub-backed endpoint.

Weights are not baked into the image. Attach a network volume at `/runpod-volume` with models under `/runpod-volume/models`, or allow cold-start download with `ALLOW_MODEL_DOWNLOAD=1`.

## Endpoint settings (when deploying)

- `workersMin` / active workers: **0** (scale to zero)
- max workers: 1 for the prototype
- idle timeout: 5 s
- Two endpoints, benchmarked separately:
  - L4 device id `NVIDIA L4`, serverless pool **`AMPERE_24`**, **$0.75/hr**
  - A40 device id `NVIDIA A40`, serverless pool **`AMPERE_48`**, **$1.22/hr**
- Serverless selects by pool. `AMPERE_24` can also place RTX A5000 or RTX 3090. `AMPERE_48` can also place RTX A6000. Record `gpu_name` from telemetry.

## Benchmark

```bash
# Read-only account, endpoint, and GPU snapshot. Creates nothing.
python3 bench/run_benchmark.py

# Only after an endpoint already exists:
python3 bench/run_benchmark.py --endpoint-id ENDPOINT --gpu A40 \
  --image /path/to/navy_suit.png --audio /path/to/clip.wav --warm-runs 5
```

The harness reads `RUNPOD_API_KEY` from the environment and never prints it.

## Client idle loop

Open `client/canvas_idle_loop.html`, choose the Navy Suit idle loop, and optionally a talking clip.

- The visible surface is one canvas. Two hidden videos decode the idle clip.
- The standby video is rewound while hidden, then drawing switches to it, so the visible canvas never seeks.
- Speak crossfades to the talking clip over 100 ms (target 80–120 ms).
- If the talking clip is not ready within 1.5 s, the idle loop continues.
- The luma detector counts sudden full-frame jumps near a wrap.

## Local syntax check

```bash
python3 -m py_compile src/handler.py src/models.py src/ditto_likeness.py src/ditto_smile.py src/ditto_mouth.py src/ditto_corner_lift.py src/musetalk_engine.py bench/run_benchmark.py
python3 -m unittest tests.test_ditto_likeness tests.test_ditto_mouth tests.test_ditto_corner_lift tests.test_live_frames tests.test_musetalk_backend
node --check client/canvas_idle_loop.js
bash -n scripts/fetch_models.sh
```
