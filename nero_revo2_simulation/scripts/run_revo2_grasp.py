import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sim_backend.scenes import FAMILIES
from sim_pipeline.physical_check import run

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--family',choices=FAMILIES,default=FAMILIES[0])
    parser.add_argument('--scene-seed',type=int,default=0)
    parser.add_argument('--mode',choices=['heuristic','genx'],default='heuristic')
    parser.add_argument('--preset',choices=['power','pinch'],default='power')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/trial.json')
    parser.add_argument('--viewer',action='store_true',help='Open interactive MuJoCo 3D viewer')
    parser.add_argument('--keep-open',action='store_true',help='Keep MuJoCo viewer open after trial finishes')
    args = parser.parse_args()
    path = args.output.resolve()
    if not path.is_relative_to(ROOT):
        parser.error('Output must be inside the project')
    path.parent.mkdir(parents=True,exist_ok=True)
    archive = path.with_suffix('.npz') if args.mode=='genx' else None
    if archive==path:
        parser.error('Use a JSON output path')
    result = run(args.family,args.scene_seed,args.mode,args.preset,archive,viewer=args.viewer,keep_open=args.keep_open)
    payload = json.dumps(result,indent=2,allow_nan=False)
    path.write_text(payload+'\n')
    print(payload)

if __name__=='__main__':
    main()
