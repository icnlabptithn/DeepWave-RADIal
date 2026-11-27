"""Convert original DeepWave FFTRadNet's p_free_######.npy to paired, restartable NPZ caches.

Requires the same RADIal test frames and native masks; no FFT-RadNet weights supplied.
"""
from pathlib import Path
import argparse
import numpy as np
from radial_edge_nav.src.data.radial_ready_dataset import RADIalReady
from radial_edge_nav.src.data.splits import SEQUENCES
from radial_tiv.io import sha_file,ensure_protocol,atomic_npz,atomic_csv,atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',required=True)
    p.add_argument('--original-export',required=True,help='Source folder containing p_free/p_free_######.npy')
    p.add_argument('--out',required=True,help='Use a SEPARATE predictions folder for the FFT baseline')
    a=p.parse_args()
    data=Path(a.data_root);src=Path(a.original_export);src=src/'p_free' if (src/'p_free').is_dir() else src
    ds=RADIalReady(str(data),difficult=True,load_camera=False)
    ids=[]
    for i,sid in enumerate(ds.sample_ids):
        row=ds.labels[ds.label_dict[int(sid)][0]]
        if str(row[14]) in SEQUENCES['Test']:ids.append((i,int(sid)))
    if not ids:raise RuntimeError('No official test sequences')
    out=Path(a.out)
    ensure_protocol(out,{'source':'original DeepWave FFTRadNet export script',
        'labels_sha256':sha_file(data/'labels.csv'),
        'export_root':str(src.resolve()),
        'n_test_frames':len(ids),'note':'FFT-RadNet external checkpoint and its preprocessing must be separately recorded'})
    allrows=[]
    for i,sid in ids:
        fid=f'{sid:06d}';p=out/f'{fid}.npz'
        if p.exists():
            with np.load(p,allow_pickle=False) as z:
                if z['p_occ'].shape!=(256,224) or z['gt_occ'].shape!=(256,224):
                    raise RuntimeError(f'Invalid existing output {p}')
            allrows.append({'frame_id':fid,'source':str(src/f'p_free_{fid}.npy')})
            continue
        s=src/f'p_free_{fid}.npy'
        if not s.exists():raise FileNotFoundError(f'Cannot compare baseline without its full test prediction set: {s}')
        free=np.asarray(np.load(s,allow_pickle=False),dtype=np.float32).squeeze()
        if free.shape!=(256,224) or not np.isfinite(free).all() or np.min(free)<0 or np.max(free)>1:
            raise ValueError(f'Invalid FFTRadNet probability {s}: {free.shape}')
        truth=ds[i]['free']
        atomic_npz(p,p_occ=(1-free).astype(np.float32),gt_occ=(~truth).astype(np.float32))
        allrows.append({'frame_id':fid,'source':str(s)})
    atomic_csv(out/'fft_import_manifest.csv',allrows)
    atomic_json(out/'fft_import_completed.json',{'n_frames':len(allrows),
           'note':'Complete prediction set imported; benchmark separately and on identical episode CSV'})
    print('Imported',len(allrows),'FFTRadNet free-space maps')

if __name__=='__main__':main()
