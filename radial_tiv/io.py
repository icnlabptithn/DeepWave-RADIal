"""Crash-safe writes, strict provenance and deterministic run identities."""
from __future__ import annotations
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path


def sha_file(path, chunk=1024*1024):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(chunk),b''):
            h.update(block)
    return h.hexdigest()


def sha_data(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()


def atomic_bytes(path, writer):
    """Atomic replace on same filesystem, fsync data + parent directory (POSIX)."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=f'.{path.name}.',suffix='.partial',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            writer(f)
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
        if os.name=='posix':
            directory=os.open(str(path.parent),os.O_RDONLY)
            try:os.fsync(directory)
            finally:os.close(directory)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def atomic_json(path, value):
    data=json.dumps(value,ensure_ascii=False,indent=2,sort_keys=True,default=str).encode('utf-8')
    atomic_bytes(path,lambda f:f.write(data))


def atomic_csv(path, rows, fields=None):
    rows=list(rows)
    if fields is None:fields=list(rows[0]) if rows else []
    def write(f):
        import io
        t=io.TextIOWrapper(f,encoding='utf-8',newline='',write_through=True)
        w=csv.DictWriter(t,fieldnames=fields,extrasaction='ignore')
        w.writeheader();w.writerows(rows);t.flush();t.detach()
    atomic_bytes(path,write)


def atomic_npz(path, **arrays):
    import numpy as np
    atomic_bytes(path,lambda f:np.savez_compressed(f,**arrays))


def atomic_torch(path, payload):
    import torch
    atomic_bytes(path,lambda f:torch.save(payload,f))


def ensure_protocol(folder, value):
    """Refuse stale output when parameters/data/checkpoint change."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    p=folder/'_protocol.json'
    value=json.loads(json.dumps(value,sort_keys=True,ensure_ascii=False,default=str))
    if p.exists():
        old=json.loads(p.read_text(encoding='utf-8'))
        if old!=value:
            raise RuntimeError(f'Protocol mismatch in {p}. Use a NEW output directory for changed inputs/configuration.')
    else:
        if any(x for x in folder.iterdir() if x.name not in ('_protocol.json','.run.lock')):
            raise RuntimeError(f'Nonempty output directory without protocol: {folder}. Use a new directory.')
        atomic_json(p,value)


def read_csv(path):
    with open(path,encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
