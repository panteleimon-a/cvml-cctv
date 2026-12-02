# Study Plan: External Validation of GT-Loc on CCT20, then STIL Part 1

## Scientific objective

Phases 1–3 record pretrained GT-Loc as a related-work control on the Caltech
Camera Traps (CCT20) benchmark, with camera traps as a proxy for CCTV:

- **Level 1 — zero-shot image-to-time generalization:** evaluate the estimator
  \(I \rightarrow \hat{t}=(\hat{h},\hat{m})\) on surveillance-style imagery using
  circular time-of-day (ToD) error, circular time-of-year (ToY) error, and TPS.
- **Level 2 — intra-sequence burst stability:** measure prediction drift across
  near-simultaneous frames from the same trigger sequence.

That control is recorded (`docs/PHASE2_RESULTS.md`, `docs/PHASE2_TOPK.md`).
GT-Loc loses to a constant ToD predictor (5.98 h vs 5.05 h overall) and
false-alarms on authentic pairs. A further top-k readout is closed. SkyFinder
numbers are not the next endpoint.

**STIL Part 1** then trains a motion-robust month–hour head for this setting.
**Part 2** (splice detect, then localize) stays in the same paper. **Part 3**
(codec/GOP fusion on encoded video) is a second paper and waits until Part 1
holds still on authentic pairs. SynthID is out of scope.

Two papers:

- **Paper 1** — Parts 1+2. Fixed-camera scene-time stability plus splice
  detection and localization on CCT / CCT20. First submission. GitHub issues
  #6–#10 are the Part 1 slice. Intended backbone: smaller ViT with mid-fusion /
  temporal-to-visual cross-attention; detection and localization share
  patch-level relevance maps (arXiv:2603.23020).
- **Paper 2** — Part 3. Multimodal pixel + codec/GOP fusion and modality
  attribution on encoded H.264/HEVC streams. A second compressed-domain branch
  fused with the frozen or fine-tuned Paper 1 pixel-time model. Do not start
  this paper before Paper 1 has a spatial time map.

The phased roadmap is:

1. Reproduce GT-Loc on SkyFinder. *(done)*
2. Evaluate clean CCT20 images zero-shot. *(done)*
3. Evaluate intra-sequence burst stability. *(done)*
4. Train and test the Part 1 time head against the bars below. *(Paper 1)*
5. Controlled splices: detect, then localize from the Part 1 spatial map. *(Paper 1)*
6. Codec/GOP fusion on encoded video streams (CCT20 has no native GOPs). *(Paper 2)*

## Evaluation pipeline

```mermaid
flowchart TD
    subgraph phase1 ["Phase 1: GT-Loc reproduction"]
        gtlocRepo["Clone official GT-Loc repository"]
        checkpoint["Download official checkpoint"]
        timeHead["Isolate image and time encoders"]
        skyfinder["Reproduce SkyFinder validation metrics"]
        gtlocRepo --> checkpoint --> timeHead --> skyfinder
    end

    subgraph phase2 ["Phase 2: CCT20 zero-shot evaluation"]
        cctData["Obtain CCT20 images and metadata"]
        audit["Audit capture timestamps and files"]
        inference["Run frozen GT-Loc inference"]
        metrics["Compute ToD MAE, ToY MAE, TPS, confidence intervals"]
        cctData --> audit --> inference --> metrics
    end

    subgraph phase3 ["Phase 3: burst stability"]
        sequences["Mine multi-frame sequences"]
        burstInference["Infer adjacent pristine frames"]
        drift["Compute toroidal prediction drift"]
        strata["Compare empty and animal-containing bursts"]
        sequences --> burstInference --> drift --> strata
    end

    subgraph stil1 ["STIL Part 1 / Paper 1: motion-robust time head"]
        control["Frozen GT-Loc + camera-disjoint CCT time head"]
        proposed["Proposed head with spatial time map"]
        bars["Daytime non-collapse + FCR on f1-f2 and f2-f3"]
        control --> proposed --> bars
    end

    subgraph stil2 ["STIL Part 2 / Paper 1: splice"]
        detect["Detect tampered sequence"]
        localize["Paint disagreement onto pixels"]
        detect --> localize
    end

    subgraph stil3 ["STIL Part 3 / Paper 2: codec"]
        encoded["Encoded video streams"]
        gop["GOP / motion-vector fusion with pixel time"]
        encoded --> gop
    end

    skyfinder --> inference
    metrics --> sequences
    strata --> control
    bars --> detect
    localize --> encoded
```

## Phase 1: GT-Loc baseline reproduction and checkpoint setup

### Environment and checkpoint

- Clone the official repository: `https://github.com/dshatwell23/gtloc`.
- Download checkpoint ID `170wGyCYLSF3DWOvITIAbtN1OkmDlS4v6` to
  `ckpts/gtloc.pt`.
- Use the official CLIP ViT-L/14 image backbone and multi-scale Random Fourier
  Feature time encoder.
- Record package versions, runtime type, checkpoint hash, random seed, and all
  deviations from the official evaluation.

### Time-only retrieval isolation

The official evaluator constructs both geographic and temporal retrieval
branches. The study only needs:

- `model.image_encoder`;
- `model.time_encoder`;
- `model/time_galleries/cvt.npy`.

Load only the corresponding checkpoint keys and do not construct or encode the
GPS galleries. Keep the checked-in `cvt.npy` timestamp gallery unchanged so
gallery quantization is identical to the released code. Record its actual row
count at runtime: the paper describes a 100k timestamp gallery, while the
currently released `cvt.npy` file is smaller, so this is a reproducibility
deviation that must be reported rather than silently described as 100k.

### SkyFinder reproduction gate

Use `metadata/skyfinder_val.csv` and the official image preprocessing. The target
published results for the full model are approximately:

- ToY mean error: 1.40 months;
- ToD mean error: 2.72 hours;
- TPS: 77.00.

Phase 2 should begin only after the reproduced result is sufficiently close to
the reference or any discrepancy has been documented. The official repository
does not redistribute SkyFinder images; they must be supplied separately under
the directory structure referenced by `metadata/skyfinder_val.csv`.

## Phase 2: zero-shot evaluation on clean CCT20

### Dataset and manifest

- Use the downsized CCT20 benchmark images (maximum side length 1024 pixels).
- Join the CCT20 split metadata with image-level and bounding-box annotations.
- Build an auditable manifest containing image path, location, capture datetime,
  sequence ID, sequence length, frame number, split, and labels.
- Strictly validate `date_captured` values and record all exclusions.
- Treat every CCT20 camera as unseen by GT-Loc. The CCT20 cis/trans labels refer
  to the animal-recognition benchmark, not GT-Loc training exposure.

### Inference

- Do not train or fine-tune on CCT20.
- Use the same checkpoint, preprocessing, TenCrop setting, and time gallery as
  the successful Phase 1 reproduction.
- L2-normalize image and time embeddings and retrieve the gallery timestamp
  with maximum cosine similarity.
- Save per-image predictions and similarities before aggregation.

### Accuracy metrics

For hour \(h\) on a 24-hour cycle:

\[
d_H(h,\hat{h})=\min\left(|h-\hat{h}|,24-|h-\hat{h}|\right).
\]

For month \(m\) on a 12-month cycle:

\[
d_M(m,\hat{m})=\min\left(|m-\hat{m}|,12-|m-\hat{m}|\right).
\]

Report:

\[
\operatorname{MAE}_{\mathrm{ToD}}=\frac{1}{N}\sum_i d_H(h_i,\hat{h}_i),
\qquad
\operatorname{MAE}_{\mathrm{ToY}}=\frac{1}{N}\sum_i d_M(m_i,\hat{m}_i).
\]

For compatibility with GT-Loc, report:

\[
\operatorname{TPS}
=1-\sqrt{\frac{(\operatorname{MAE}_{\mathrm{ToY}}/6)^2+
(\operatorname{MAE}_{\mathrm{ToD}}/12)^2}{2}}.
\]

Confirm whether TPS is shown on a 0–1 or percentage scale. Estimate 95% bootstrap
confidence intervals clustered by camera location. Stratify results by camera,
official split, hour, month, empty/animal status, and day/night status where it
can be derived reliably.

## Phase 3: motion and burst stability

### Sequence selection

- Group images by `seq_id`.
- Order frames by `frame_num`.
- Retain sequences with at least two valid images.
- Use capture timestamps to verify adjacent elapsed time and identify pairs with
  \(\Delta t \leq 3\) seconds.

### Pairwise toroidal drift

For adjacent predictions, compute:

\[
d_{\mathrm{burst}}(k,k+1)=
\sqrt{
\left(\frac{d_H(\hat{h}_k,\hat{h}_{k+1})}{12}\right)^2+
\left(\frac{d_M(\hat{m}_k,\hat{m}_{k+1})}{6}\right)^2
}.
\]

Pairwise drift is the primary endpoint because it avoids ambiguity from an
arithmetic mean at cyclic boundaries. Report the median, mean, interquartile
range, 90th and 95th percentiles, and proportions below preregistered hour/month
drift thresholds.

A sequence-level variance around a circular or Fréchet mean can be retained as a
secondary endpoint:

\[
\sigma^2_{\mathrm{seq}}=
\frac{1}{K}\sum_{k=1}^{K}
\operatorname{dist}_{\mathbb{T}^2}
\left(\hat{t}_k,\bar{t}_{\mathrm{seq}}\right)^2.
\]

### Foreground robustness

- Compare empty sequences with animal-containing sequences.
- Where bounding boxes are available, compute relative foreground area and its
  Spearman/Pearson association with prediction drift.
- Treat this as an association, not proof that the model attended to foreground
  pixels; exposure changes, flash, compression, and background motion are
  competing explanations.

## Pair counting (all later phases)

The evaluation set is 15,976 canonical 1 s triplets. Each triplet contributes
two authentic transitions, \(f_1 \to f_2\) and \(f_2 \to f_3\), that share the
middle frame \(f_2\) and had different marginal dispersions in Phase 2
(FCR at 0.5 h: 26.65% vs 23.09%). Report \(f_1 \to f_2\) as the primary
transition alongside \(f_2 \to f_3\). Label a 31,952-pair figure as pooled
shared-\(f_2\) transitions, never as 31,952 independent pairs.

## STIL Part 1: motion-robust time head

Train for second-scale fixed-camera pairs on a camera-disjoint CCT split.
Success is not beating GT-Loc on SkyFinder.

### Models on the same split

| Model | Role |
|---|---|
| Frozen GT-Loc checkpoint | Related-work control (zero-shot, other job) |
| Standard CCT time head | In-domain control: same backbone and camera-disjoint split, trained without the stability or attention mechanism |
| Proposed head | Motion-robust design under test |

Gains of the proposed head over the standard CCT head isolate architecture and
pair-consistency training from in-domain data. Gains over frozen GT-Loc alone
do not.

### Non-collapse bars

About 70% of CCT20 is night IR, where solar hour is physically unobservable. A
day/night classifier that emits two fixed constants (for example 11:00 and
02:15) can beat 5.05 h overall ToD MAE and reach 0% burst FCR. Part 1 must
clear all of:

- Overall ToD MAE strictly below the 5.05 h constant (circular mean of all
  true capture times). Necessary, not sufficient.
- ToD MAE on Day RGB frames strictly below a circular-mean constant fitted
  only on those Day RGB frames.
- Non-trivial intra-day spread of predicted hour on Day RGB (circular
  standard deviation not near 0; predicted hour must vary with true hour).
- Lower FCR than the recorded GT-Loc rates on the same triplets, still split
  by day/night and by empty/animal, with \(f_1 \to f_2\) reported primary.

Fit the daytime constant inside the Day RGB group. Do not reuse the overall
3.80 h mean, which is pulled toward the night-heavy sample.

### Spatial hooks for Part 2

Do not pool the image to a single global [CLS] time only. Preserve patch
tokens as patch-level temporal embeddings, dense grid predictions, or
temporal-to-visual cross-attention maps, so Part 2 can paint disagreement
onto pixels from the same head. A global-only head can flag a tampered
sequence and cannot localize which pixels caused the shift.

## Phase 4 / STIL Part 2: splice detection then localization

After Part 1 holds still on authentic pairs:

- splice or mask foreground animals;
- apply directional illumination changes or shadow erasure;
- simulate fog or haze;
- apply JPEG compression, Gaussian noise, or other CCTV artifacts.

First detect whether the sequence was tampered (against authentic 1 s pairs).
Then localize the tampered pixels from the Part 1 spatial time map.

Measure sequence-level detection and a pixel or patch localization score, not
only

\[
\delta_{\mathrm{tamper}}=
\operatorname{dist}_{\mathbb{T}^2}
\left(\hat{t}(I_{\mathrm{tampered}}),
\hat{t}(I_{\mathrm{pristine}})\right).
\]

Matched conflict sets (hour shifts of \(\pm 3\), \(\pm 6\), \(\pm 12\) hours;
season shifts of \(\pm 6\) months; true burst pairs as pristine controls)
remain the protocol for claimed-timestamp inconsistency.

## STIL Part 3 / Paper 2: codec / GOP fusion

CCT20 images have no native GOPs or motion vectors. This is Paper 2. It moves
to encoded surveillance streams (H.264/HEVC) with native GOPs, bitrate,
quantization, and motion vectors. Add a second compressed-domain branch and
fuse it with the frozen or fine-tuned Paper 1 pixel-time model so the two
estimates must agree. The extra question is modality attribution: whether a
conflict is the image, the metadata, or the encoding. Do not start this part
before Part 1 is stable and Part 2 has a localization head.

## Deliverables

- `GTLOC_PHASE1_COLAB.ipynb`: Phase 1 checkpoint setup, time-only isolation, and
  SkyFinder reproduction.
- A validated CCT20 manifest and exclusion log.
- Per-image zero-shot predictions and Level 1 metrics.
- Per-pair burst drift values and Level 2 subgroup analysis, with \(f_1\to f_2\)
  primary alongside \(f_2\to f_3\).
- Part 1 (Paper 1): proposed head, camera-disjoint in-domain control, daytime
  constant bar, intra-day spread, and a spatial time map usable by Part 2.
  Issues #6–#10.
- Part 2 (Paper 1): splice detection and localization on the same head.
- Part 3 (Paper 2): GOP fusion on encoded video, not on CCT20 stills;
  modality attribution.

