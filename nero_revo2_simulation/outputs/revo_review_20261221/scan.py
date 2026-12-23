from sim_framework.executor import _Motion
from probe import *
from concurrent.futures import ProcessPoolExecutor
from sim_pipeline import physical_check as pc
def work(s):
 f,preset,angle,yaw,dx,dy,dz=s
 env=SimSceneManager().build(f,0)
 env.advance(1.)
 center=centers[f]
 T=np.eye(4)
 T[:3,:3]=Rotation.from_euler("xyz",[180,angle,yaw],degrees=True).as_matrix()
 T[:3,3]=center-T[:3,:3]@np.array([dx,dy,dz])*.001
 ex=UnifiedExecutor(env)
 q=ex.arm.get_joint_angles()
 _,tcp=map_pose(env,T)
 try:
    pre=tcp.copy();pre[2,3]+=.10
    pq=ex.ik.solve(pre,q,first_feasible=True)
    a=[_Motion("pregrasp",[pq]),_Motion("grasp",ex._line(pre,tcp,pq))]
    ex._audit_approach(a,q,"target",table_touch=False)
    goal=a[-1].waypoints[-1];closed=ex.arm.closure_target(preset)
    ex._audit_hand(goal,np.linspace(env.open_q,closed,12),"target",stage="close")
    lift=tcp.copy();lift[2,3]+=.08
    route=_Motion("lift",ex._line(tcp,lift,goal))
    ex._audit_motion([route],goal,closed,"target",relative_body=np.linalg.inv(tcp)@ex._body_pose("target"),initial_support=ex._initial_support("target"))
    arm=ex.arm
    z=lambda:env.body_position_base("target")[2]
    z0=z()
    for m in a:arm.move_joint_waypoints(m.waypoints)
    arm.close_hand(preset)
    if not env.check_hand_contact("target"):return "miss"
    arm.move_joint_waypoints(route.waypoints)
    h=env.check_lift_hold_success("target",z0,.075,1.,joint_goal=route.waypoints[-1])
    return ("OK" if h else "drop")+str(round((z()-z0)*1000,2))
 except (RuntimeError,ValueError) as err:return str(err)[:40]
centers={}
if __name__=='__main__':
 import multiprocessing as mp
 f=sys.argv[1];env,p=sample(f);low,high=np.quantile(p,[.01,.99],axis=0);c=(low+high)*.5
 pl=env.table_plane_base;c[2]=(-(pl[3]+pl[:2]@c[:2])/pl[2]+high[2])*.5;centers[f]=c
 print('center',c,flush=True)
 cases=list(itertools.product([f],[sys.argv[2]],(50,55,60,65,45),(0,180,-90),(4,10,-2),(-7,0),(102,110)))
 with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('fork')) as pool:
    for s,result in zip(cases,pool.map(work,cases)): print(*s,result,flush=True)
