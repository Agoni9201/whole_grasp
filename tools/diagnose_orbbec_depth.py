#!/usr/bin/env python3
"""Static wrist-camera depth experiment. No robot/CAN imports or commands.
Capture native depth + dual IR BEFORE D2C, then the exact production D2C/rectify path.
Temporary camera presets are restored from a complete SDK settings export in finally.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cameras.orbbec import select_profile, color_to_bgr, depth_metres
from cameras.depth_fusion import median_valid_depth_frames, apply_raw_depth_support

CASES = {
    'current': (None, 1280, 800),
    'hd1280': ('High Density', 1280, 800),
    'hd848': ('High Density', 848, 480),
    'default1280': ('Default', 1280, 800),
    'hd1280_repeat': ('High Density', 1280, 800),
    'hd1280_short': ('High Density', 1280, 800),
}
PROPERTIES = ('OB_PROP_IR_AUTO_EXPOSURE_BOOL', 'OB_PROP_IR_EXPOSURE_INT',
              'OB_PROP_IR_GAIN_INT', 'OB_PROP_IR_AE_MAX_EXPOSURE_INT',
              'OB_PROP_DEPTH_AUTO_EXPOSURE_BOOL', 'OB_PROP_DEPTH_EXPOSURE_INT',
              'OB_PROP_LASER_CONTROL_INT', 'OB_PROP_LASER_POWER_ACTUAL_LEVEL_INT',
              'OB_PROP_DEPTH_SOFT_FILTER_BOOL')


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def snapshot(device, ob):
    values = {}
    for name in PROPERTIES:
        try:
            prop = getattr(ob.OBPropertyID, name)
            getter = device.get_bool_property if name.endswith('_BOOL') else device.get_int_property
            if device.is_property_supported(prop, ob.OBPermissionType.PERMISSION_READ):
                values[name] = getter(prop)
        except Exception as exc:
            values[name] = {'unavailable': str(exc)}
    return dict(preset=device.get_current_preset_name(), mode=device.get_current_depth_mode_name(), properties=values)


def profile_data(p):
    intr, dist = p.get_intrinsic(), p.get_distortion()
    return dict(width=p.get_width(), height=p.get_height(), fps=p.get_fps(), format=str(p.get_format()),
                intrinsics={k: float(getattr(intr, k)) for k in ('fx', 'fy', 'cx', 'cy')},
                distortion={k: float(getattr(dist, k)) for k in ('k1','k2','p1','p2','k3','k4','k5','k6')},
                distortion_model=str(dist.model))


def parameter_differences(before, after, prefix=''):
    """Report every effective-setting difference instead of claiming blind restore."""
    if isinstance(before, dict) and isinstance(after, dict):
        result = []
        for key in sorted(before.keys() | after.keys()):
            result.extend(parameter_differences(before.get(key), after.get(key), prefix+'/'+key))
        return result
    return [] if before == after else [dict(path=prefix, before=before, after=after)]


def restore_settings(device, ob, backup, original, output):
    device.load_preset_from_json_file(str(backup))
    # The SDK import may clamp AE ceilings to the last stream's frame rate.
    # Attempt explicit restoration only inside the device's reported range.
    params=json.loads(backup.read_text())['parameters']
    repairs=[]
    for section, field, name in (
        ('sensor_depth','depth_ae_max_exposure','OB_PROP_IR_AE_MAX_EXPOSURE_INT'),
        ('sensor_color','color_ae_max_exposure','OB_PROP_COLOR_AE_MAX_EXPOSURE_INT')):
        desired=params[section].get(field)
        if desired is None:continue
        try:
            prop=getattr(ob.OBPropertyID,name); current=device.get_int_property(prop)
            if current==desired:continue
            bounds=device.get_int_property_range(prop)
            entry=dict(property=name,desired=desired,before=current,min=bounds.min,max=bounds.max)
            if bounds.min<=desired<=bounds.max:
                device.set_int_property(prop,desired)
                entry['after']=device.get_int_property(prop)
                entry['matched']=entry['after']==desired
            else:entry['not_written']='outside current device range'
            repairs.append(entry)
        except Exception as exc:repairs.append(dict(property=name,error=str(exc)))
    # Loading an SDK JSON is itself named after the file; setting properties
    # subsequently changes the displayed preset to Custom. Restore a known
    # original built-in label last, then verify the complete effective values.
    named_restore=None
    try:
        presets=device.get_available_preset_list()
        names=[presets.get_name_by_index(i) for i in range(presets.get_count())]
        if original['preset'] in names and original['preset']!='Custom':
            device.load_preset(original['preset'])
            named_restore=device.get_current_preset_name()
    except Exception as exc:named_restore={'error':str(exc)}
    restored=output/'restored_settings.json'
    device.export_settings_as_preset_json_file(str(restored))
    differences=parameter_differences(params,json.loads(restored.read_text())['parameters'])
    # A built-in label can reset a user's AE ROI or other custom values.
    # Effective settings take precedence over making the label look familiar.
    label_reverted=False
    if differences and isinstance(named_restore,str):
        device.load_preset_from_json_file(str(backup))
        label_reverted=True
        device.export_settings_as_preset_json_file(str(restored))
        differences=parameter_differences(params,json.loads(restored.read_text())['parameters'])
    return dict(imported_backup=True,readback=snapshot(device,ob),
                requested_original_preset=original['preset'],
                effective_parameters_exact_match=not differences,
                effective_parameter_differences=differences,explicit_repairs=repairs,
                named_preset_restored=named_restore,
                named_label_reverted_to_preserve_parameters=label_reverted,
                note='SDK may label the imported preset by its backup file path; full effective parameters are compared separately.')


def validity_summary(raw, processed=None, min_valid=5):
    raw = np.asarray(raw)
    valid = np.isfinite(raw) & (raw > 0)
    count = valid.sum(0)
    result = dict(pixels=int(count.size), never_valid=int((count == 0).sum()),
                  supported=int((count >= min_valid).sum()), min_valid=min_valid)
    if processed is not None:
        result['processed_median_valid'] = int((processed > 0).sum())
    return result


def pixel_report(frames, ob):
    row=dict(sequence=int(frames.get_index()), hardware_ms=float(frames.get_timestamp()),metadata={})
    for name in ('AUTO_EXPOSURE','EXPOSURE','GAIN','LASER_STATUS','LASER_POWER_LEVEL'):
        try:
            key=getattr(ob.OBFrameMetadataType,name)
            if frames.has_metadata(key):row['metadata'][name]=int(frames.get_metadata_value(key))
        except Exception as exc:row['metadata'][name]={'unavailable':str(exc)}
    return row


def capture(device, ob, output, case, args):
    preset, width, height = CASES[case]
    folder = output / case
    folder.mkdir()
    if preset is not None:
        device.load_preset(preset)
        deadline = time.monotonic() + 5
        while device.get_current_preset_name() != preset:
            if time.monotonic() > deadline:
                raise RuntimeError('Preset read-back mismatch: ' + preset)
            time.sleep(.1)
    if case=='hd1280_short':
        prop=ob.OBPropertyID.OB_PROP_IR_EXPOSURE_INT
        bounds=device.get_int_property_range(prop)
        if not bounds.min<=args.short_exposure<=bounds.max:
            raise ValueError('Short IR exposure is outside device-reported limits')
        device.set_bool_property(ob.OBPropertyID.OB_PROP_IR_AUTO_EXPOSURE_BOOL,False)
        device.set_int_property(prop,args.short_exposure)
    elif preset is not None:
        # Each named preset case starts with AE, including after a manual case.
        device.set_bool_property(ob.OBPropertyID.OB_PROP_IR_AUTO_EXPOSURE_BOOL,True)
    pipe = ob.Pipeline(device)
    cfg = ob.Config()
    specifications = {
        'color': ('COLOR_SENSOR', 1280, 720, (ob.OBFormat.BGR, ob.OBFormat.RGB, ob.OBFormat.MJPG)),
        'depth': ('DEPTH_SENSOR', width, height, (ob.OBFormat.Y16,)),
        'left_ir': ('LEFT_IR_SENSOR', width, height, (ob.OBFormat.Y8,)),
        'right_ir': ('RIGHT_IR_SENSOR', width, height, (ob.OBFormat.Y8,)),
    }
    profiles = {}
    for key, (sensor, w, h, formats) in specifications.items():
        profiles[key] = select_profile(pipe.get_stream_profile_list(getattr(ob.OBSensorType, sensor)), w, h, 30, formats)
        cfg.enable_stream(profiles[key])
    cfg.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
    pipe.enable_frame_sync()
    align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
    noise = ob.NoiseRemovalFilter()
    noise.enable(True)
    cp = profile_data(profiles['color']); intr=cp['intrinsics']; d=cp['distortion']
    K=np.array([[intr['fx'],0,intr['cx']],[0,intr['fy'],intr['cy']],[0,0,1.]])
    D=np.array([d[k] for k in ('k1','k2','p1','p2','k3','k4','k5','k6')])
    maps=cv2.initUndistortRectifyMap(K,D,None,K,(1280,720),cv2.CV_32FC1) if np.any(abs(D)>1e-9) else None
    calibration = {k:profile_data(p) for k,p in profiles.items()}
    for key,p in profiles.items():
        try:
            e=p.get_extrinsic_to(profiles['color'])
            calibration[key]['to_color'] = dict(rotation=np.asarray(e.rot).tolist(), translation=np.asarray(e.transform).tolist(), translation_units='SDK millimetres')
        except Exception as exc:
            calibration[key]['extrinsics_unavailable'] = str(exc)
    write_json(folder/'profiles.json',calibration)
    started=False
    saved={k:[] for k in ('native_depth_m','aligned_depth_m','rectified_depth_m','filtered_rectified_m','left_ir','right_ir')}
    timing=[]
    try:
        pipe.start(cfg)
        started=True
        last=-1;seen=0;deadline=time.monotonic()+args.timeout
        while len(saved['native_depth_m'])<args.frames:
            if time.monotonic()>deadline:
                raise TimeoutError('Timed out collecting all four streams')
            frames=pipe.wait_for_frames(1000)
            if frames is None:continue
            color=frames.get_color_frame();depth=frames.get_depth_frame()
            left=frames.get_left_ir_frame();right=frames.get_right_ir_frame()
            if any(x is None for x in (color,depth,left,right)):continue
            seq=int(depth.get_index())
            if seq<=last:continue
            last=seq;seen+=1
            if seen<=args.warmup:continue
            # Copy native arrays BEFORE any AlignFilter processing.
            native=depth_metres(depth).copy()
            irs=[np.frombuffer(f.get_data(),np.uint8).reshape(f.get_height(),f.get_width()).copy() for f in (left,right)]
            bgr=color_to_bgr(color,ob)
            pair=dict(depth=pixel_report(depth,ob), color=pixel_report(color,ob), left_ir=pixel_report(left,ob),right_ir=pixel_report(right,ob))
            aligned=align.process(frames)
            if aligned is None:continue
            af=aligned.as_frame_set().get_depth_frame()
            aligned_raw=depth_metres(af).copy()
            filtered=depth_metres(noise.process(af).as_depth_frame()).copy()
            if aligned_raw.shape!=bgr.shape[:2]:raise RuntimeError('D2C dimensions differ from color')
            rectified=cv2.remap(aligned_raw,*maps,cv2.INTER_NEAREST) if maps is not None else aligned_raw.copy()
            filtered=cv2.remap(filtered,*maps,cv2.INTER_NEAREST) if maps is not None else filtered
            for key,value in zip(saved,(native,aligned_raw,rectified,filtered,*irs)):
                saved[key].append(value)
            timing.append(pair)
            if len(saved['native_depth_m'])==1:
                cv2.imwrite(str(folder/'color_native.png'),bgr)
                cv2.imwrite(str(folder/'color_rectified.png'),cv2.remap(bgr,*maps,cv2.INTER_LINEAR) if maps is not None else bgr)
        actual=snapshot(device,ob)
        device.export_settings_as_preset_json_file(str((folder/'actual_device_settings.json').resolve()))
    finally:
        if started:pipe.stop()
    stacks={k:np.stack(v) for k,v in saved.items()}
    np.savez_compressed(folder/'streams.npz',**stacks)
    raw_med,_=median_valid_depth_frames(stacks['rectified_depth_m'],5,.004)
    filtered_med,_=median_valid_depth_frames(stacks['filtered_rectified_m'],5,.004)
    supported=apply_raw_depth_support(filtered_med,stacks['rectified_depth_m'],5,.004)
    np.save(folder/'supported_depth_m.npy',supported['depth_m'])
    for key in ('left_ir','right_ir'):
        cv2.imwrite(str(folder/(key+'.png')),stacks[key][len(stacks[key])//2])
    rgb=cv2.imread(str(folder/'color_rectified.png'))
    bad=~np.any(stacks['rectified_depth_m']>0,axis=0)
    overlay=rgb.copy();overlay[bad]=(rgb[bad]*.35+np.array([40,40,235])*.65).astype('uint8')
    cv2.imwrite(str(folder/'missing_overlay.png'),overlay)
    row=dict(case=case,requested_preset=preset,actual=actual,native_shape=[height,width],timing=timing,
             native=validity_summary(stacks['native_depth_m']),aligned=validity_summary(stacks['aligned_depth_m']),
             rectified=validity_summary(stacks['rectified_depth_m'],supported['depth_m']),
             support_report=supported['report'],
             caveat='Native and aligned valid percentages have different projection/FOV; compare spatially using saved calibration, not raw counts alone.')
    write_json(folder/'capture_report.json',row)
    return row


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--serial',default='CP0F4630000K')
    p.add_argument('--output',type=Path,default=ROOT/'logs/orbbec_depth_modes'/datetime.now().strftime('%Y%m%d_%H%M%S'))
    # A fresh SDK process per native resolution avoids carrying pipeline/preset
    # state across modes. Multi-case capture is available explicitly.
    p.add_argument('--cases',default='hd1280')
    p.add_argument('--frames',type=int,default=7)
    p.add_argument('--warmup',type=int,default=45)
    p.add_argument('--timeout',type=float,default=30.)
    p.add_argument('--short-exposure',type=int,default=1000,help='Microseconds, only for hd1280_short; compared at fixed pose')
    p.add_argument('--restore-from',type=Path,help='Restore a previously exported SDK settings file without capturing')
    p.add_argument('--plan',action='store_true',help='Print experiment without SDK import or hardware access')
    args=p.parse_args(argv)
    args.cases=args.cases.split(',')
    if any(c not in CASES for c in args.cases) or len(set(args.cases))!=len(args.cases):p.error('Unknown or repeated case')
    if args.frames<7 or args.frames>30 or args.warmup<30 or args.timeout<=0:p.error('Need 7..30 frames, warmup>=30, timeout>0')
    return args


def main(argv=None):
    args=parse_args(argv)
    if args.plan:
        print(json.dumps(dict(serial=args.serial,cases={c:CASES[c] for c in args.cases},robot_commands=False,restoration='full SDK settings export/import'),indent=2));return 0
    import pyorbbecsdk as ob
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    context=ob.Context();devices=context.query_devices()
    matches=[devices.get_device_by_index(i) for i in range(devices.get_count()) if devices.get_device_serial_number_by_index(i)==args.serial]
    if len(matches)!=1:raise RuntimeError('Expected exactly one camera with serial '+args.serial)
    device=matches[0]
    if args.restore_from:
        backup=args.restore_from.resolve()
        data=json.loads(backup.read_text())
        original=dict(preset=data['parameters']['sensor_depth']['depth_preset']['name'])
        result=restore_settings(device,ob,backup,original,output)
        write_json(output/'report.json',dict(serial=args.serial,robot_commands=False,restore=result))
        print(json.dumps(result,indent=2),flush=True)
        return 0 if result['effective_parameters_exact_match'] else 2
    original=snapshot(device,ob)
    backup=output/'original_settings.json'
    device.export_settings_as_preset_json_file(str(backup))
    report=dict(serial=args.serial,robot_commands=False,original=original,cases=[],between_case_restores=[],restore=None,error=None)
    write_json(output/'report.json',report)
    try:
        for case in args.cases:
            if report['cases']:
                reset=restore_settings(device,ob,backup,original,output)
                report['between_case_restores'].append(reset)
                if not reset['effective_parameters_exact_match']:
                    raise RuntimeError('Camera effective settings did not restore before the next comparison')
            print('[depth-diagnostic] capturing '+case,flush=True)
            report['cases'].append(capture(device,ob,output,case,args))
            write_json(output/'report.json',report)
    except BaseException as exc:
        report['error']=type(exc).__name__+': '+str(exc)
        raise
    finally:
        try:
            report['restore']=restore_settings(device,ob,backup,original,output)
        except Exception as exc:
            report['restore']=dict(imported_backup=False,error=str(exc))
            raise RuntimeError('Camera setting restoration failed; see report.json') from exc
        finally:write_json(output/'report.json',report)
    print('[depth-diagnostic] complete; restoration exact='+str(report['restore']['effective_parameters_exact_match'])+'; '+str(output/'report.json'),flush=True)
    return 0 if report['restore']['effective_parameters_exact_match'] else 2


if __name__=='__main__':
    sys.exit(main())
