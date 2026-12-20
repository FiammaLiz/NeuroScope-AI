"""Generate fully synthetic NeuroScope demonstration data (MATLAB v7.3 layout)."""
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d


def generate(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2027)
    fs, mua_fs, duration, channels = 30000, 1000, 6, 16
    n = fs * duration
    t = np.arange(n) / fs
    envelope = np.zeros(n)
    episodes = [(0.8, 2.4), (3.2, 5.4)]
    for a,b in episodes:
        mask = (t >= a) & (t < b)
        envelope[mask] = np.sin(np.pi * ((t[mask]-a)*8 % 1))**2
    audio = envelope * (np.sin(2*np.pi*1800*t + 2*np.sin(2*np.pi*8*t)) + .3*np.sin(2*np.pi*3600*t))
    neural = rng.normal(0, 12, (n, channels))
    lfp = np.empty_like(neural)
    counts = np.zeros((duration*mua_fs, 4))
    truth = []
    offsets = np.arange(-18, 43)
    x = offsets / fs * 1000
    template = -np.exp(-.5*(x/.12)**2) + .35*np.exp(-.5*((x-.32)/.19)**2)
    for ch in range(channels):
        lfp[:,ch] = 25*np.sin(2*np.pi*7*t+ch*.3) + 12*envelope + 5*gaussian_filter1d(rng.normal(size=n), 20)
        neural[:,ch] += .2*lfp[:,ch]
        rate = 9 + (55 if ch < 8 else 12)*envelope
        candidates = np.flatnonzero(rng.random(n) < rate/fs)
        events = []
        for i in candidates:
            if i < 18 or i+43 >= n or (events and i-events[-1] < 45):
                continue
            events.append(int(i))
            neural[i+offsets,ch] += rng.uniform(75,180)*template
        indices = np.asarray(events, dtype=int)
        np.add.at(counts[:,ch//4], indices//(fs//mua_fs), 1)
        truth.append(events)
    mua = gaussian_filter1d(counts, 8, axis=0)*mua_fs/4
    path = out/'demo_recording.mat'
    arrays = {'channel_neural_data':np.round(neural,1), 'channel_lfp_data':np.round(lfp,1),
              'filtered_audio_data':np.round(audio[:,None],4), 'MUAtraces':np.round(mua.T,2)}
    with h5py.File(path,'w',userblock_size=512) as f:
        for name, data in arrays.items():
            ds = f.create_dataset(name,data=data,compression='gzip',compression_opts=4,shuffle=True)
            ds.attrs['MATLAB_class'] = np.bytes_('double')
    header = b'MATLAB 7.3 MAT-file, Platform: synthetic, HDF5 schema 1.00'
    with path.open('r+b') as f:
        f.write(header.ljust(116,b' ')+b'\\x00'*8+b'\\x00\\x02IM')
    meta = {'synthetic':True,'seed':2027,'duration_s':duration,'neural_sampling_rate_hz':fs,
            'audio_sampling_rate_hz':fs,'lfp_sampling_rate_hz':fs,'mua_sampling_rate_hz':mua_fs,
            'neural_units':'uV','lfp_units':'uV','audio_units':'arbitrary','mua_units':'events/s/channel',
            'behavior_episodes_s':episodes,'channel_groups':[list(range(i,i+4)) for i in range(0,16,4)]}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    (out/'ground_truth.json').write_text(json.dumps({'index_base':0,'sampling_rate_hz':fs,'spike_sample_indices_by_channel':truth},indent=2))
if __name__ == '__main__':
    generate(Path(__file__).resolve().parent)
