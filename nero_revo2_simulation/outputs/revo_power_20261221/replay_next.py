from pathlib import Path
import time,json
from scripts.replay_revo_teachers import replay
from sim_pipeline.common import dump
d=Path(__file__).parent
for _ in range(300):
    done=True
    folders=sorted((d/'compact').glob('sim-*'))
    for scene in folders:
        dest=d/'demos'/(scene.name+'.json')
        m=json.loads((scene/'scene_meta.json').read_text())
        if dest.exists() or m['parent_scene_id'].split(':')[2] in ['cup','potato']:
            continue
        r=replay(scene)
        dump(dest,r)
        print('DEMO',scene.name,r['parent_scene_id'],r['success'],flush=True)
    if len(folders)>=16:break
    time.sleep(2)
