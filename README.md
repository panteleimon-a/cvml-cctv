## Layout

- `notebooks/` — GT-Loc Colab notebooks. Phase 1 reproduces the released checkpoint on SkyFinder, and Phase 2 runs the CCT20 burst experiments. See `notebooks/README.md`.
- `scripts/` — the Phase 2 code as a plain `.py` file.
- `tests/` — offline tests for the Phase 2 functions.
- `docs/` — study plan, problem positioning, and the progress report.
- `slides/` — progress slides. Earlier drafts are in `slides/drafts/`.
- `figures/` — figures included by the slides.
- `literature/` — saved paper and dataset notes.
- `data/` — local CCT20 metadata. The JSON is not committed.
- `scratch/` — intermediate dumps, not part of the write-up.

# cvml-cctv

## Problem positioning (5 Oct 2026, revised 29 Nov 2026)

Canonical source: `docs/PROBLEM_POSITIONING.pdf`.

### Πρόβλημα (1-line)
Learn the inconsistency between the time implied by a fixed camera's stable scene and the time claimed by the video, without letting foreground motion move that estimate.

### Σημαντικό (1-line)
Camera traps stand in for CCTV. The view is fixed; about 70% of CCT20 is night IR, where solar hour is unobservable, so stability must not be won by collapsing to two day/night constants.

## Γιατί οι έμμεσες λύσεις δεν φτάνουν

- **Still-image timestamp checks** (Kakar 2012, Chen 2017, Li 2018, Padilha 2022): one still vs claimed hour/month, no frame-to-frame stability on a fixed camera.
- **ENF** (Garg 2011/2013, Nagothu 2019): surveillance timestamps from mains flicker, not from the scene; needs indoor electric light.
- **GT-Loc (ICCV 2025)** / **TIGeR (CVPR 2026)**: `RGB -> (time, location)` (month–hour). Frozen GT-Loc is the related-work control on CCT20, not a timestamp-forgery detector and not the method to beat on SkyFinder.
- **VideoFACT (WACV 2024)**: frame-level tampering + spatial mask from `RGB x T`, without timestamp/location.
- **Bitstream CCTV (CVCS 2022)**: forgery class from `GOP x 27` in the compressed domain, without RGB or timestamp consistency.
- **Padilha et al. (IEEE TIFS 2021)**: `(RGB, time, location) -> {consistent, inconsistent}` on a still, without codec behaviour or a fixed-view motion graph.

## Συγκρίσιμες γραμμές με κοινό πλαίσιο

| Venue | Problem | Target | Dimension | Method |
|---|---|---|---|---|
| ICCV 2025 | when/where captured | hour, month, location | `RGB x 1` + cyclic month–hour | GT-Loc |
| WACV 2024 | falsified frame + where | frame `{0,1}` + `128x128` mask | `RGB x T`, no timestamp | VideoFACT |
| CVCS 2022 | insertion/deletion/duplication/permutation | forged class | `GOP x 27`, not RGB | Bitstream CCTV |
| IEEE TIFS 2021 | image-time-location consistency | consistent vs manipulated | `RGB x 1` + time + location | Padilha et al. |

## Proposed direction

Ενοποιημένο, camera-aware, multimodal framework:

`(RGB x T) + timestamp features + bitstream/GOP features + camera context -> consistency/inconsistency, tampering type, modality attribution`

Two papers (one method, three parts). Paper 1 is Parts 1+2 (this repo's first submission; issues #6–#10 are the Part 1 slice). Paper 2 is Part 3.

1. **Pixel (now, Paper 1).** Motion-robust month–hour from the stable scene, with spatial patch structure so splice localization can use the same head. Intended backbone: smaller ViT with mid-fusion / temporal-to-visual cross-attention; detection and localization share patch-level relevance maps (arXiv:2603.23020). Bars: beat the 5.05 h overall constant *and* the daytime-only constant on Day RGB with non-trivial intra-day spread; compare against frozen GT-Loc *and* a camera-disjoint in-domain CCT time head; report `f1→f2` primary alongside `f2→f3`.
2. **Splice (next, still Paper 1).** Detect tampering, then paint disagreement onto pixels from those maps (controlled splice, mask, illumination).
3. **Codec (then, Paper 2).** A second compressed-domain branch fused with the Paper 1 pixel-time model on encoded surveillance streams (H.264/HEVC). CCT20 has no native GOPs. Contribution: modality attribution (image vs metadata vs encoding).

## Novelty

Unified, camera-aware multimodal consistency framework that treats CCTV as a time-aware sensor and jointly models visual temporal cues, timestamps, and codec behaviour to locate consistency anomalies. Paper 1 claims the scene-time check, 1 s stability, and splice from the same maps. Paper 2 claims modality attribution. Do not write the full sentence as if one submission already covers codec fusion.

To our knowledge, no prior work evaluates image-to-time models as a scene-based timestamp check on fixed-camera video, or quantifies their frame-to-frame stability. Still-image timestamp verification and ENF already exist. We show that GT-Loc is not reliable in this setting.
