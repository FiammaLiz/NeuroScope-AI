# Product and scientific vision

## Purpose

NeuroScope AI aims to be an extensible desktop workspace where researchers can inspect heterogeneous experimental data, run explicit and reproducible analyses, compare results, and use human-supervised assistance. The initial software grew from practical computational neuroscience work with extracellular neural recordings and neurobehavioral experiments. It is not limited to one species, laboratory, preparation, or behavior.

Research data often combine signals with different channel organizations, units, sampling rates, acquisition clocks, event conventions, and processing histories. Analysis code is also distributed across scripts, notebooks, and languages. A workspace can make those decisions visible and preserve how a result was produced. It cannot make ambiguous metadata scientifically certain or replace researcher judgment.

## Four product pillars

1. **Multimodal scientific exploration:** inspect configured time series and events while retaining source identity, channel semantics, and per-source coordinates.
2. **Reproducible analysis:** validate typed input and parameters, preserve metadata confidence and operation versions, and record outputs, warnings, and provenance.
3. **Extensible workflows:** compose implemented operations into reusable pipelines and discover methods through the Analysis Library.
4. **Human-supervised assistance:** let an optional assistant answer from permitted context and prepare typed proposals while the trusted application retains approval and execution control.

## Independent scientific dimensions

The architecture should keep these concepts separate so context can guide a researcher without unnecessarily restricting a valid computational operation.

| Dimension | Examples | Architectural implication |
|---|---|---|
| Species or model | Songbird, mouse, rat, Drosophila, other | Scientific context and labels; not a default filter on generic numerical operations. |
| Preparation | In vivo, in vitro, ex vivo | Context that may affect interpretation and documentation. |
| Recording technique | Extracellular, intracellular, patch clamp, MEA, calcium imaging, EEG | Determines source structure and method compatibility when explicitly configured. |
| Experimental paradigm | Behavior production, stimulus presentation, spontaneous, observational, repeated-trial, closed-loop | Provides event/trial context; does not itself determine signal units or clock alignment. |
| Data modality | Voltage, LFP, MUA, sorted events, audio, behavior, stimuli, TTL, position, video, optical | Defines data contracts and compatible transformations. |

These examples describe future extensibility, not current support. The current application focuses on numeric signal loading and exploration, selected neural analyses, audio visualization, project workflows, and assistant tooling. Consult the [roadmap](../ROADMAP.md) for the implementation boundary.

## Product principles

- Store source data independently from derived results; never silently overwrite an original recording.
- Make time coordinates and the absence of a known acquisition origin explicit.
- Keep confirmed, inferred, and unknown metadata distinct.
- Make analysis parameters and scientific choices reviewable and reproducible.
- Support interactive exploration where computation is practical, without conflating visualization transforms with scientific outputs.
- Keep the scientific engine independent of Qt and model vendors.
- Preserve attribution and rights review when using legacy research methods or code.
- Treat AI as an assistant to scientific reasoning, not an opaque autonomous decision maker.

## Current state

Current functionality and validation limits are summarized in the [README](../README.md), [architecture](ARCHITECTURE.md), [scientific validation](SCIENTIFIC_VALIDATION.md), and [roadmap](../ROADMAP.md). The codebase is an active research prototype. Synthetic fixtures and automated tests demonstrate software behavior for specified cases; they do not establish general scientific or biological performance.
