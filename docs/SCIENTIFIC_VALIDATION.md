# Scientific validation and evidence boundaries

NeuroScope AI is research software in active development. Its automated checks are evidence about specified software behavior, not evidence that an analysis is biologically valid, clinically suitable, or generalizes across preparations and experiments.

## Current software evidence

The repository includes deterministic tests for numeric loading and metadata validation, lazy bounded reads, typed operation contracts, explicit approval, artifact/project persistence, reproducible synthetic recordings, detector-to-ground-truth evaluation, waveform and ISI calculations, MUAtrace workflows, GUI interactions, and assistant privacy/tool boundaries. Tests use small deterministic fixtures; assistant tests use mock provider responses and do not establish model reliability.

The public demo in `examples/synthetic_neural_recording/` contains generated neural/LFP/audio/MUA signals, generator configuration/seed and ground-truth tables as distinct files. Its generator is reproducible for a fixed configuration and seed. It is an engineering fixture, not a representative biological dataset.

## Current methods and scientific limits

### Spike detection

- `neuroscope.spike.detect-negative` uses a median-centered MAD estimator, a negative threshold, interior local minima, and the repository's existing boundary behavior. It does not apply a refractory period, prominence constraint, waveform validation, or artifact rejection.
- `neuroscope.spike.detect-signed-peaks` is a separate operation based on Fiamma Liz Leites' owner-authored reference. It uses an uncentered median absolute-amplitude noise estimate, signed thresholds, SciPy positive/negative peak detection, prominence tied to the absolute threshold, and a strict amplitude cap. Its filtering warning is non-blocking; it does not filter the input.

These estimator and peak conventions are not interchangeable. Ground-truth evaluation is explicitly synthetic, polarity-aware, one-to-one, and sample-index based. Matching tolerance is supplied by the user/test. It is not an estimate of biological sensitivity or false-positive rate.

### Waveforms, ISI, and MUAtrace

Waveforms are extracted around detector event samples with explicit windows; incomplete boundary events are excluded. ISI is descriptive and may combine events that do not represent one sorted neuron; short intervals are not proof of refractory violations. MUAtrace is the implemented calcMUA activity estimate, not a sorted single-neuron firing rate. Averaging requires compatible trace artifacts and does not establish an independent population estimate.

### Continuous-signal filtering

`neuroscope.signal.filter` is a non-destructive operation for one or more selected channels and a half-open source-sample interval. High-pass, low-pass, and band-pass filters use SciPy Butterworth second-order sections; notch filtering uses SciPy `iirnotch` converted to second-order sections. The researcher supplies every design parameter, including cutoff(s), Butterworth order, or notch frequency and Q. Sampling rate and continuous signal kind must be confirmed; frequencies at or above Nyquist are rejected. Units remain as supplied or unknown.

Causal mode uses one forward `sosfilt` pass with zero initial state at the selected interval's first sample. Zero-phase mode uses SciPy's forward-backward `sosfiltfilt` with odd extension and its default pad length; a selected interval no longer than that pad length is rejected. The operation reads no samples outside the approved interval, so its edge behavior is local to that interval. For large inputs, channels are processed one at a time and output is written to a project-owned memory-mapped artifact. The selected interval for each channel is materialized for SciPy filtering; zero-phase mode is not streamed in chunks because doing so would change the established boundary procedure. The artifact is a derived source with the original sample-rate grid and an explicit source interval mapping; the input data are not modified.

Automated tests cover frequency-component attenuation/preservation, all four filter families, modes, Nyquist and short-window rejection, multi-channel selection, a lazy source's bounded channel/window read, source preservation, approval, artifact persistence and lineage. This is software-level synthetic evidence only. No biological benefit, best filter choice, numerical equivalence to another package, or requirement to filter before spike analysis is established.

### calcMUA provenance and numerical parity

The calcMUA scientific method was developed by Dr. Cecilia Herbert. Fiamma Liz Leites independently wrote the MATLAB implementation `calcmua_verFi.m` using Herbert's algorithm as a methodological reference. NeuroScope's Python implementation is separate and based on Leites' MATLAB implementation. The calculation is used in the Herbert/Leites coauthored preprint cited in the [README](../README.md); the preprint is not presented as publication of Herbert's original source code or as the first introduction of the method. Dr. Herbert is not represented as a NeuroScope code author or endorser.

The Python implementation has not been compared against established MATLAB-generated reference outputs; MATLAB numerical parity is unverified. Synthetic tests cannot substitute for that comparison.

### Data formats and synchronization

MATLAB v7.3 tests use synthetic HDF5 fixtures. A genuine MATLAB-generated v7.3 file has not been validated as part of this repository evidence. Relative-time linking maps a visible interval across confirmed-rate sources relative to each source's own sample zero. No shared acquisition origin, offset, drift correction, or verified cross-modal synchronization is established.

## Validation practices

- State sampling rate, physical units, signal kind, channel orientation, and filtering status only with their actual confidence/evidence state.
- Specify sample/time coordinates, threshold/noise conventions, polarity, boundary policies, and units for every method.
- Preserve original source data separately from derived visualization and analysis artifacts.
- Record inputs, parameters, versions, warnings, output identity, and execution provenance.
- Use synthetic cases for deterministic edge testing and public datasets only after checking their terms and scientific suitability.
- Review methods with subject-matter expertise before using outputs for scientific claims. Report uncertainty and avoid treating synthetic success as biological validation.

## Manual and external validation still needed

- Manual mouse zoom, pan, rectangle zoom, and scaling review on the target Windows display.
- Genuine MATLAB-generated v7.3 inspection and selected-window workflow testing.
- MATLAB-output parity testing for calcMUA.
- Scientific review of detector behavior and thresholds on appropriate, authorized biological recordings.
- Researcher review of filter selection, edge behavior, and comparison of original versus filtered signals on authorized data and the target Windows display.
- Human review of AI-generated summaries and any provider-dependent recommendations.
