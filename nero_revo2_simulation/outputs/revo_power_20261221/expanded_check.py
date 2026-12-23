import sys
from compare import trial, D, B, PILOT
EXP = D/'expanded/best.pt'
def check(part):
    if part=='clear':
        for obj in ('box','apple','bottle','tomato'):
            a=trial('single_clear',obj,3,102,'pilot',PILOT,False,B/'fresh'/f'{obj}_revo.json')
            b=trial('single_clear',obj,3,102,'expanded',EXP,False)
            assert a==b
    else:
        for seed in (5,6):
            a=trial('single_side_occluded',part,seed,109,'pilot',PILOT,False)
            b=trial('single_side_occluded',part,seed,109,'expanded',EXP,False)
            assert a==b
if __name__=='__main__':
    check(sys.argv[1])
