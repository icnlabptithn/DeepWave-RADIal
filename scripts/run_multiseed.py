#!/usr/bin/env python3
"""Restartable multi-seed training; uses distinct run directories, fixed split."""
import argparse,subprocess,sys
from pathlib import Path
import yaml


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-root',required=True)
    p.add_argument('--config',default='configs/paper.yaml')
    p.add_argument('--run-parent',default='runs/repeated_seeds')
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--device',default='cuda')
    p.add_argument('--episode-csv',default=None,
                   help='Same fixed episode file for all seeds; otherwise map training only')
    p.add_argument('--speed-csv',default=None)
    p.add_argument('--assumed-speed',type=float,default=None)
    a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds):raise ValueError('Duplicate seeds')
    base=yaml.safe_load(Path(a.config).read_text(encoding='utf8'))
    parent=Path(a.run_parent).resolve();parent.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        run=parent/f'seed_{seed:04d}';run.mkdir(exist_ok=True)
        cfg=run/'seed_config.yaml';new={**base,'seed':seed}
        text=yaml.safe_dump(new,sort_keys=True,allow_unicode=True)
        if cfg.exists() and cfg.read_text(encoding='utf8')!=text:
            raise ValueError(f'Conflicting seed configuration at {cfg}')
        if not cfg.exists():cfg.write_text(text,encoding='utf8')
        common=[sys.executable,'-u','deepwave_revision.py','--config',str(cfg),
           '--data-root',str(Path(a.data_root).resolve()),'--run-root',str(run),'--device',a.device]
        if a.speed_csv:common+=['--speed-csv',str(Path(a.speed_csv).resolve())]
        stages=[['check'],['train'],['predict'],['map-eval'],['calibration']]
        if a.episode_csv:
            stage=['benchmark','--episode-csv',str(Path(a.episode_csv).resolve()),
               '--endpoint-mode','gt']
            if a.assumed_speed is not None:stage+=['--assumed-speed',str(a.assumed_speed)]
            stages.append(stage)
        for stage in stages:
            print('RUN',seed,' '.join(stage),flush=True)
            subprocess.run(common+stage,check=True)

if __name__=='__main__':main()
