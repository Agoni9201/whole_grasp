"""Build a local archive with a sanitized grasp configuration, no credentials or GPU environment."""
import hashlib, io, tarfile
from pathlib import Path
import yaml

F=Path('outputs/revo_freeze_20261221')
D=F.parent/'revo_opposition_20261221'
A=F.parent/'revo_power_20261221'
B=F.parent/'revo_review_20261221'
archive=F/'revo2_power_sim_r1.tar.gz'
def digest(data):return hashlib.sha256(data).hexdigest()
def files(root):
    return [p for p in root.rglob('*') if p.is_file() and not p.is_symlink() and
            not any(s.startswith('.') or s=='__pycache__' for s in p.parts)
            and p.suffix not in ('.pyc','.pyo')]
items=[Path('pytest.ini'),Path('README.md'),A/'isolated.sha256',A/'README.md',B/'README.md']
for root in ('sim_pipeline','sim_backend','sim_framework','manipulator_grasp','tests','scripts',
             'assets','third_party/revo2_description','configs/view_pool_cache'):
    items.extend(files(Path(root)))
for root in (A/'expanded',B/'pilot'):
    items.extend(files(root))
items.extend([D/x for x in ['README.md','results.csv','prefix.py','replay.py','new.py']])
items.extend(D.glob('new*.json'))
items.extend((D/'prefix').glob('new*.npz'))
items.extend((D/'trials').glob('new*_intersect.json'))
items.extend(p for p in files(F) if p.suffix in ('.log','.csv','.py','.json','.md','.sh')
             and p.name not in ('pack.log','check.log'))
assert (F/'recovery.csv') in items and (F/'README.md') in items
config=Path('config/grasp_config.yaml')
keys='grasp_model stage1_ckpt stage2_ckpt residual_strength stage1_guided_residual_s_min guidance_scale count passes topk seed filter_mode table_margin_m repair_budget hold_pose center_view_first'.split()
src=yaml.safe_load(config.read_text())
data=yaml.safe_dump({k:src[k] for k in keys},sort_keys=True).encode()
manifest={str(p):digest(p.read_bytes()) for p in sorted(set(items))}
def lines(rows):return ''.join(f'{h}  {p}\n' for p,h in rows.items())
with tarfile.open(archive,'x:gz',compresslevel=4) as out:
    for p in manifest:out.add(p,recursive=False)
    inside={**manifest,str(config):digest(data)}
    for name,raw in [(str(config),data),('FROZEN.sha256',lines(inside).encode())]:
        info=tarfile.TarInfo(name)
        info.size=len(raw)
        out.addfile(info,io.BytesIO(raw))
    embedded=lines(inside).encode()
with tarfile.open(archive,'r:gz') as check:
    for member in check:
        assert member.isfile()
        buf=check.extractfile(member).read()
        if member.name=='FROZEN.sha256':
            assert buf==embedded
        else:
            assert digest(buf)==inside.pop(member.name)
    assert not inside
manifest[str(archive)]=digest(archive.read_bytes())
(F/'hashes.sha256').write_text(lines(manifest))
print('Verified local files and archive',len(manifest),archive,manifest[str(archive)])
