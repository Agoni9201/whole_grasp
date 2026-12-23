from replay import *
from sim_pipeline.revo_opposition import PowerSweep,rank_opposition

def order(plan,pool):
    eligible=rank_opposition(pool,PowerSweep(plan.arm),plan.object)
    return sorted(eligible,key=lambda r:-r['genx_score'])
for name,old,new in cases():
    for model,path in [('pilot',old),('expanded',new)]:
        save(name,model,'legacy','gate',execute(name,read(path),'legacy',order))
