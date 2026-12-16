# ToNiC — tonal annotation noise and frugal ASR for Fongbe

Code, splits and results for *Measuring and modelling tonal annotation noise for frugal Fongbe ASR*.
Everything runs on CPU (2 cores, 8 GB RAM); no GPU is needed.

- **Corpus**: [JML-fon-speech-v1](https://huggingface.co/datasets/JaimeMaLangue/JML-fon-speech-v1) (CC-BY-4.0, J'aime Ma Langue). It is not redistributed here: the scripts download it and check its SHA-256 sums.
- **Encoder**: [mHuBERT-147](https://huggingface.co/utter-project/mHuBERT-147), frozen, layer 7. Its licence is **CC-BY-NC-SA-4.0**, so models trained with this code inherit a non-commercial restriction. The weights are downloaded, never redistributed.
- **Code licence**: MIT (see `LICENSE`).

## What ToNiC is

A CTC objective for tonal ASR in which each predicted vowel tone passes, during training only, through a learned noise matrix

    T_s = (1 - eps_s) I + eps_s Q

where Q (the drift directions) is shared and eps_s depends on the speaker. Inference uses the clean emission, so the method costs nothing at test time. It comes in two variants: a flat softmax over 59 symbols, and a factorised base x tone output. The implementation is in `models/tonic.py` (`ASR.transition`, `ASR.forward`); the loss is in `training/train.py`.

**Result in the frugal setting of the paper** (20 h, frozen encoder, 8 epochs): ToNiC does **not** improve significantly on the plain CTC baseline. The baseline reaches SER 34.2 % and TER 9.3 % on 60 unseen speakers, at RTF 0.11 on one CPU core. Full numbers are in `results/summary.json`; Sections 7–9 of the paper analyse why.

## Repository layout

```
preprocessing/   text.py            NFD normalisation, syllabification, tone extraction
                 build_norm.py      normalised transcripts + text/tone audit
                 make_splits.py     speaker- and text-disjoint splits (seed 13)
                 select_subsets.py  train20 (20 h) / dev15 subsets, list of audio to fetch
                 make_probe_sets.py layer-probe subsets from data/splits_ids/
                 fetch_audio.py     download archive, check SHA-256, extract needed WAVs, delete archive
                 features.py        frozen SSL layers + prosody (log-F0, voicing, energy) at 50 Hz; log-Mel
                 audio_audit.py     format / level / silence / F0 audit
                 tone_confusion_prior.py  empirical tone-confusion prior from multiply-transcribed texts
models/          tonic.py           flat & factorised CTC heads, prosody branch, noise matrices, encoders
training/        train.py           training, resume after interruption, dev selection, evaluation
evaluation/      metrics.py         CER, WER, SER, TER (tone error on segmental hits), S/D/I, speaker bootstrap
                 agree_eval.py      tone scores on inter-annotator-agreement positions
                 report.py          tables, CIs, paired differences -> results/summary.json
                 measure_cost.py    single-core RTF, peak memory, size
                 audit_figures.py   audit figures
experiments/     layer_probe.py, and one folder per run (config.json, log.csv, results.json)
scripts/         prepare_data.sh, extract_features.sh, run_experiments.sh, report.sh
data/splits_ids/ id + speaker_id of every split used in the paper, and SHA-256 of the full split files
results/         summary.json, tone_confusion_prior.json, layer_probe.json, cost_E1_flat.json, audit/
docs/            method_fr.md (method notes, French), references.md
```

## Reproduce

Tested with Python 3.13, torch 2.15, transformers 5.27. Network access to `huggingface.co` and `*.hf.co` is required.

```bash
pip install -r requirements.txt
./scripts/prepare_data.sh      # metadata, audit, splits (verified against SHA256SUMS_full_splits), ~54 GB downloaded one archive at a time (peak ~2 GB), ~3.5 GB of audio kept
./scripts/extract_features.sh  # ~2.5 h on 2 cores, ~19 GB of features (incl. 12-layer probe features)
./scripts/run_experiments.sh   # 10 runs + layer probe, ~5-6 h on 2 cores, restartable
./scripts/report.sh            # results/summary.json, cost, figures
```

| Run | Description |
| --- | --- |
| E0 | log-Mel, flat CTC (light baseline, no pre-training) |
| E1 | frozen mHuBERT-147 L7, flat CTC (baseline) |
| E2 | E1 + prosody at encoder input (pitch fusion) |
| E3 | factorised base x tone output |
| E4 | E3 + prosody branch in the tone head |
| E5 / E6 | ToNiC v1 on E4, per-speaker / global (noise parameters shared the main optimiser: they did not move) |
| E7 / E8 | ToNiC v2, flat / factorised (separate optimiser, empirical prior) |
| E9 | forward correction with T fixed to the empirical prior (flat) |

## Data notes

- 31,067 transcribed rows (prefix `unt_`) have their audio in the `audio_untranscribed_*` archives; `fetch_audio.py` handles this.
- `test_unseen` (60 speakers) and `agree` (700 multiply-transcribed texts) are used only for final evaluation.
- The hidden test set of the related Zindi challenge was never used.

## Citation

See `CITATION.cff`. Please also cite the JML corpus: Laleye et al. (2026), *JML: A Large-Scale Fongbe Speech Corpus for ASR and Tonal Modeling*, arXiv:2612.00019.
