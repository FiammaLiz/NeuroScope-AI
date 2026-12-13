# NeuroScope AI — synthetic demo recording

Fully synthetic, six-second multimodal recording. No original experimental samples, waveforms or identifiers are used. This is a demonstration fixture, not a validated biological simulator.

| MATLAB variable | MATLAB shape | Sampling rate |
|---|---|---|
| channel_neural_data | 16 × 180000 | 30 kHz |
| channel_lfp_data | 16 × 180000 | 30 kHz |
| filtered_audio_data | 1 × 180000 | 30 kHz |
| MUAtraces | 6000 × 4 | 1 kHz |

HDF5 dimensions are reversed relative to MATLAB. Neural and LFP amplitudes are in microvolts; audio is in arbitrary units. MUA is derived from injected event counts, Gaussian-smoothed (8 ms SD) and averaged per group of four channels. All modalities share a synthetic zero-time origin. The audio is a synthetic rhythmic tone, not a real vocalization. LFP is independently constructed, not a filtered version of the neural array.

## Try it

Load `demo_recording.mat`, select `channel_neural_data`, and confirm 16 channels and 30000 Hz. Try negative MAD detection, waveform overlays, ISI and MUA. Channels 0–7 have stronger behavioral rate modulation than channels 8–15. Ground truth contains zero-based injected event sample indices; detector outputs may differ due to noise and waveform overlap. Metadata and ground truth are separate JSON files; enter sampling rates manually if the current application does not import them.

## Regenerate

Install numpy, scipy and h5py, then run `python generate_dataset.py`. Seed: 2027. The generator writes a MATLAB 7.3-style HDF5 file; native MATLAB compatibility has not been tested.

Use this synthetic fixture for public screenshots rather than private experimental recordings.
