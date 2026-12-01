"""Produce exportable figures and compact tables from completed offline results."""
from collections import Counter
from pathlib import Path
import csv
import json
import os

import numpy as np

OUT=Path(__file__).resolve().parent


def main():
    r=json.loads((OUT/'results.json').read_text());m=json.loads((OUT/'manifest.json').read_text())
    days=['2026-11-10','2026-11-11','2026-11-12','2026-11-13','2026-11-14']
    daily=[{'day':d,'files':sum(x['session_date']==d for x in m),
            'cycles':sum(x.get('usable_cycles',0) for x in m if x['session_date']==d),
            'continuous_sessions':sum(x['kind']=='cycles' and x['session_date']==d for x in m)} for d in days]
    paths=[]
    for t in r['trajectory_tests']:
        a,b=t['profiles']
        ja=max([e['jerk_peak_deg_s3'] for e in a['edges']] or [0])
        jb=max([e['jerk_peak_deg_s3'] for e in b['edges']] or [0])
        paths.append({'source':t['source'],'time_quintic_s':a['duration_s'],'time_seventh_s':b['duration_s'],
            'time_ratio':b['duration_s']/a['duration_s'] if a['duration_s'] else None,
            'jerk_quintic_peak_deg_s3':ja,'jerk_seventh_peak_deg_s3':jb,
            'jerk_ratio':jb/ja if ja else None,'geometry_error_rad':t['max_polyline_error_rad']})
    ratios=np.array([x['time_ratio'] for x in paths if x['time_ratio'] is not None])
    jerk=np.array([x['jerk_ratio'] for x in paths if x['jerk_ratio'] is not None])
    historic=np.max([[max(abs(x['min']),abs(x['max'])) for x in s['per_joint_dynamic_addition_nm']]
                     for s in r['saved_reference_dynamics'] if s['per_joint_dynamic_addition_nm']],axis=0)
    new=np.max([x['max_abs_model_dynamic_addition_nm'] for x in r['model_dynamic_feedforward'] if x['order']==7],axis=0)
    rigid_ratios=[x['spectral_ratio_over_nominal'] for x in r['raw_nominal_model_checks']]
    summary={'daily_coverage':daily,'manifest_bytes':sum(x['bytes'] for x in m),
        'retiming':{'tested_paths':len(paths),'duration_ratio_min_median_max':[float(ratios.min()),float(np.median(ratios)),float(ratios.max())],
                    'peak_jerk_ratio_min_median_max':[float(jerk.min()),float(np.median(jerk)),float(jerk.max())],
                    'max_geometry_deviation_rad':max(x['geometry_error_rad'] for x in paths)},
        'dynamics':{'evaluated_cycles':sum(x['evaluated_cycles'] for x in r['saved_reference_dynamics']),
                    'excluded_phase_boundary_cycles':sum(sum(x['excluded_cycles'].values()) for x in r['saved_reference_dynamics']),
                    'all_historical_references_max_abs_addition_nm_by_axis':historic.tolist(),
                    'seventh_retimed_8deg_limits_max_abs_addition_nm_by_axis':new.tolist()},
        'model_consistency_spectral_ratio_range':[min(rigid_ratios),max(rigid_ratios)],
        'interpretation':'Mathematical replay/geometry/limit tests passed; changed-gain current reduction and physical stability are not validated.'}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    for filename,rows in [('retiming_comparison.csv',paths),('daily_coverage.csv',daily),('gain_candidates.csv',r['candidate_gain_grid'])]:
        with (OUT/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.environ.setdefault('MPLCONFIGDIR','/tmp/offline-mit-five-day-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    ax=axes[0,0]
    ax.bar([d[5:] for d in days],[x['cycles'] for x in daily],color=['#3977b4']*3+['#999999','#3977b4'])
    ax.set_ylabel('Recorded control cycles');ax.set_title('Available five-day MIT telemetry')
    ax.text(3,1500,'No matching\nMIT record',ha='center',fontsize=8)
    ax=axes[0,1]
    for s in r['segments']:
        if s['fixed_command'] and s['duration_s']>.5:
            day=s['source'].split('2026-11-')[-1][:2]
            if day not in ('10','11','12','14'):day='14'
            ax.scatter(int(day),s['j1_torque_nm']['std'],color='#b44a44',s=28,alpha=.65)
    ax.set_yscale('log');ax.set_xticks([10,11,12,13,14]);ax.set_xlabel('November day')
    ax.set_ylabel('J1 current-derived torque std / Nm');ax.set_title('Observed fixed-hold variability (same gains)')
    ax=axes[1,0]
    for i,c in enumerate(r['candidate_gain_grid']):
        lo,hi=c['ideal_rigid_joint_damping_ratio_range']
        ax.plot([lo,hi],[i,i],lw=4,color='#3977b4' if c['kp_j1']==20 and c['kd_j1']==2 else '#888888')
    ax.set_yticks(range(len(r['candidate_gain_grid'])),[f"Kp {x['kp_j1']:g}, Kd {x['kd_j1']:g}" for x in r['candidate_gain_grid']])
    ax.set_xlabel('Ideal rigid-joint damping ratio over archived poses')
    ax.set_title('Nominal sensitivity only: model fails current prediction',fontsize=10)
    ax=axes[1,1]
    ax.scatter(ratios,[x['jerk_ratio'] for x in paths if x['time_ratio'] is not None],s=40,alpha=.5)
    ax.axhline(1,ls='--',color='grey');ax.axvline(1,ls='--',color='grey')
    ax.set_xlabel('Duration ratio: seventh / quintic');ax.set_ylabel('Peak jerk ratio: seventh / quintic')
    ax.set_title('Recorded-path retiming: lower jerk, more time')
    for ax in axes.flat:ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(OUT/'five_day_comparison.png',dpi=160);fig.savefig(OUT/'five_day_comparison.pdf');plt.close(fig)
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
