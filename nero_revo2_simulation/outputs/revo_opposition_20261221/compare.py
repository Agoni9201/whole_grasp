from replay import *
from sim_pipeline.revo_opposition import PowerSweep,rank_opposition,opposition_score
from sim_pipeline.revo_contact import order_routes
from functools import partial
from copy import deepcopy

def compare(name,r,model,mode,policy):
    def order(plan,pool):
        if policy=='profile':
            return order_routes(pool,plan.support_center,plan.plane,B/'pilot/contact.json')
        return rank_opposition(pool,PowerSweep(plan.arm),plan.object)
    save(name,model,mode,policy,execute(name,r,mode,order))

if __name__=='__main__':
    for i,(name,old,new) in enumerate(cases()):
        if i%2!=int(sys.argv[1]):continue
        for model,path in [('pilot',old),('expanded',new)]:
            r=read(path)
            for mode,policy in [('legacy','opposition'),('vertical','opposition'),('vertical','profile')]:
                compare(name,r,model,mode,policy)
