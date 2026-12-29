# NeuroScope AI development roadmap

This roadmap describes development direction, not delivery dates or guaranteed releases. Status labels refer to software implementation in this repository. They do not imply independent scientific validation.

## Status key

- **Available:** implemented in this repository and executable or usable when its documented prerequisites are met.
- **Partially implemented:** some user-facing or infrastructural pieces exist, while important scientific behavior or validation remains outstanding.
- **Next milestone:** a prioritized direction that is not yet available as a general scientific operation.
- **Planned:** a future objective without a current implementation.

## Current milestone — Scientific workspace consolidation

**Status: partially implemented; manual workstation review remains.**

Implemented components include dataset configuration and metadata confidence, simultaneous independent signal sources, audio oscillograms/spectrograms/envelopes, configurable appearance, compact analysis controls, source-aware navigation, registered scientific operations, project persistence, reusable pipelines, and assistant proposals with explicit approval.

Relative-time plot navigation can link displayed sources with confirmed sampling rates and new views can inherit the current relative viewport. It is a navigation convenience relative to each source's sample zero. It does not confirm a shared acquisition origin or establish verified cross-modal synchronization. Manual mouse, resize, and display-scaling review on the target Windows workstation remains necessary.

The Analysis Library exposes registered operations and implemented display workflows and labels future capabilities separately. It is a discovery surface, not a promise that each registered operation is compatible with every loaded dataset.

## Milestone 2 — Signal processing and acoustic analysis

**Status: partially implemented.** Existing oscillogram, spectrogram, RMS envelope, Hilbert envelope, and explicitly associated imported-envelope views remain available. They are display operations and do not imply calibrated sound pressure or a general acoustic feature analysis suite. A versioned filtering operation supports explicit high-pass, low-pass, band-pass, and notch designs for confirmed continuous signals. It preserves the source, uses a project artifact, and records causal/zero-phase mode and boundary behavior. This operation is available when its metadata and parameter requirements are met; it is not required before other analyses.

Next candidates include LFP extraction; acoustic onset/offset detection; periodicity and event segmentation; fundamental-frequency and harmonic characterization; spectral entropy; power spectral density; and configurable behavioral feature extraction. Each method needs an explicit contract for units, parameters, phase, boundaries, time coordinates, output semantics, and provenance. Filtering is not a universal prerequisite for existing detectors.

## Milestone 3 — Epoch collections and event-based neuroscience

**Status: planned.** Add reusable interval and trial collections with source references, explicit event annotations, and alignment rules. Potential analyses include raster plots, PSTH, event-triggered averages, baseline correction, and stimulus-aligned responses.

Specify event/trial identity, bin edges, empty-trial handling, missing observations, exposure duration, padding/truncation, normalized time, and physical-time conventions before implementation. Missing observations must not be treated as zero activity.

## Milestone 4 — Time-series relationships

**Status: planned.** Evaluate autocorrelation, cross-correlation, lag estimation, sliding-window relationships, DTW, coherence, phase synchronization, mutual information, transfer entropy, and surrogate-based statistical methods.

Require explicit compatible timebases, windows, lag sign, normalization, missing-data behavior, and resampling choices. Correlation alone does not establish causality. Do not reuse excluded, unpublished, collaborator-authored, or third-party research implementations without source-level rights and scientific review.

## Milestone 5 — External spike-sorting interoperability

**Status: planned.** Investigate importing Kilosort, Phy, SpikeInterface, and NWB outputs rather than developing a competing internal sorter. Future views may include curated units, unit-specific events and waveforms, unit selection, raster/ISI/autocorrelogram displays, and supported quality metrics.

Before association, validate source identity, sample rate, channel maps, unit/event identity, and timestamp coordinates. Never infer a match from similar shape or duration.

## Milestone 6 — Population dynamics

**Status: planned.** Explore population activity matrices, PCA/SVD/ICA, factor analysis, latent trajectories, jPCA, UMAP/t-SNE, and neural-behavioral decoding. Record preprocessing, feature selection, scaling, random seeds, partitions, model settings, and evaluation. Distinguish exploratory representations from predictive validation and prevent data leakage.

## Milestone 7 — Reusable scientific pipelines

**Status: core graph and approval workflow available; broader automation planned.** Registered operation nodes, typed inputs, explicit dependencies, validation, researcher approval, execution records, project persistence, and historical artifact reuse are implemented.

Potential extensions include batch processing, parameter sweeps, reusable templates, custom Python operations, user-configured analysis buttons, and reproducible reports. Any custom-code path requires independent source review, permissions, dependency control, isolation, resource limits, validation, and explicit researcher approval. Do not auto-translate legacy scripts.

## Milestone 8 — Neural networks and advanced machine learning

**Status: planned.** Potential models include dense/convolutional/variational autoencoders, Siamese networks, CNNs, LSTM/GRU models, and a researcher-configured builder. Keras is only a candidate backend pending dependency, licensing, hardware, and performance review. Record training configuration, seeds, partitions, weights, and diagnostics; begin with CPU-manageable workflows.

## Milestone 9 — AI-generated scientific analyses

**Status: planned; code generation and execution are not implemented.** A future assistant may help state a method, inspect available contracts, compose existing operations, propose custom code only where necessary, and prepare validation material for researcher review. Generated code must not execute automatically. Future work requires code inspection, isolation, constrained filesystem/network access, explicit dependencies, resource limits, synthetic validation, complete provenance, and explicit approval.

## Milestone 10 — Multimodal experimental expansion

**Status: planned.** Candidate modalities include video/pose, tracking exports such as DeepLabCut and SLEAP, position and movement, stimulus/event tables, TTL and digital events, optical recordings, calcium imaging, intracellular/patch-clamp, multielectrode arrays, EEG, and additional sensors.

Preserve per-source clocks and make mappings explicit. Matching duration or sample count is not evidence of synchronization. Expand using deterministic fixtures and appropriately licensed public data before considering private data.

## Cross-cutting scientific requirements

- Keep species, preparation, recording technique, experimental paradigm, signal modality, and computational compatibility conceptually separate.
- Preserve confirmed, inferred, and unknown metadata; do not invent rates, units, time origins, or signal semantics.
- Every operation declares its input/metadata contract, validated parameters, output schema, warnings/limitations, provenance, and dependencies.
- Keep operations independent of GUI and model providers. Pipelines compose registered operations rather than copying their implementations.
- Support bounded/lazy reads where available, and profile before adding premature optimization.
- Treat synthetic validation as software/scientific-method debugging, not biological validation.
- Require human review of assistant-proposed actions and preserve data privacy by default.

## Related documents

- [Product and scientific vision](docs/VISION.md)
- [Implemented architecture and boundaries](docs/ARCHITECTURE.md)
- [Scientific validation policy and current evidence](docs/SCIENTIFIC_VALIDATION.md)
- [Assistant trust boundaries](docs/AI_SAFETY.md)
- [Scientific scope](SCIENTIFIC_SCOPE.md)
- [Assistant design](ASSISTANT_DESIGN.md)
