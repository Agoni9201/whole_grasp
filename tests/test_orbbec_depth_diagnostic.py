"""No device access: numerical diagnosis and restoration honesty."""
import json
from types import SimpleNamespace as NS
import numpy as np
import pytest
from tools.diagnose_orbbec_depth import parse_args, validity_summary, parameter_differences, restore_settings, pixel_report


def test_raw_missing_is_never_inferred_from_filtered_fill():
    raw=np.zeros((7,2,3),np.float32)
    raw[:5,0,0]=.4
    filtered=np.full((2,3),.4,np.float32)
    result=validity_summary(raw,filtered)
    assert result['never_valid']==5 and result['supported']==1
    assert result['processed_median_valid']==6


def test_invalid_case_or_short_capture_rejected_without_sdk():
    for arguments in (['--cases','wrong'],['--frames','2'],['--warmup','0'],['--cases','current,current']):
        with pytest.raises(SystemExit):parse_args(arguments)


def test_restore_difference_paths_are_explicit():
    assert parameter_differences({'ae':{'max':3000}},{'ae':{'max':2000}})==[
        dict(path='/ae/max',before=3000,after=2000)]
    assert not parameter_differences({'x':[1,2]},{'x':[1,2]})


def test_frame_exposure_uses_acquisition_metadata():
    # Device configured exposure can stay at 3000 while AE frames use 1545us.
    frame=NS(get_index=lambda:17,get_timestamp=lambda:560,
             has_metadata=lambda key:key=='exp',get_metadata_value=lambda key:1545)
    ob=NS(OBFrameMetadataType=NS(EXPOSURE='exp'))
    result=pixel_report(frame,ob)
    assert result['metadata']['EXPOSURE']==1545
    assert 'AUTO_EXPOSURE' in result['metadata']  # unavailable is explicit


def test_restore_does_not_claim_success_when_sdk_clamps_ceiling(tmp_path):
    parameters=dict(sensor_depth=dict(depth_ae_max_exposure=3000),sensor_color=dict(color_ae_max_exposure=1000))
    backup=tmp_path/'original.json';backup.write_text(json.dumps(dict(parameters=parameters)))
    current=dict(sensor_depth=dict(depth_ae_max_exposure=2000),sensor_color=dict(color_ae_max_exposure=1000))
    calls=[]
    device=NS(load_preset_from_json_file=lambda p:calls.append(p),
              get_current_preset_name=lambda:'imported',get_current_depth_mode_name=lambda:'Default',
              is_property_supported=lambda *a:False,
              get_int_property=lambda prop:2000 if prop=='depth' else 1000,
              get_int_property_range=lambda prop:NS(min=1,max=2000),
              set_int_property=lambda *a:pytest.fail('must not write outside device range'),
              export_settings_as_preset_json_file=lambda p:open(p,'w').write(json.dumps(dict(parameters=current))))
    ob=NS(OBPropertyID=NS(OB_PROP_IR_AE_MAX_EXPOSURE_INT='depth',OB_PROP_COLOR_AE_MAX_EXPOSURE_INT='color'))
    result=restore_settings(device,ob,backup,dict(preset='Default'),tmp_path)
    assert calls==[str(backup)] and result['imported_backup']
    assert not result['effective_parameters_exact_match']
    assert result['effective_parameter_differences'][0]['path']=='/sensor_depth/depth_ae_max_exposure'


def test_restore_prioritizes_custom_roi_over_builtin_preset_label(tmp_path):
    params=dict(sensor_depth={},sensor_color=dict(color_ae_roi=dict(right=1279)))
    backup=tmp_path/'original.json';backup.write_text(json.dumps(dict(parameters=params)))
    state={}
    def load_backup(path):state['params']=json.loads(open(path).read())['parameters']
    def load_named(name):state['params']['sensor_color']['color_ae_roi']['right']=639
    device=NS(load_preset_from_json_file=load_backup,
              get_current_preset_name=lambda:'Custom',get_current_depth_mode_name=lambda:'Default',
              is_property_supported=lambda *a:False,
              get_available_preset_list=lambda:NS(get_count=lambda:1,get_name_by_index=lambda i:'Default'),
              load_preset=load_named,
              export_settings_as_preset_json_file=lambda p:open(p,'w').write(json.dumps(dict(parameters=state['params']))))
    result=restore_settings(device,NS(OBPropertyID=NS()),backup,dict(preset='Default'),tmp_path)
    assert result['named_label_reverted_to_preserve_parameters']
    assert result['effective_parameters_exact_match']
    assert state['params']['sensor_color']['color_ae_roi']['right']==1279
