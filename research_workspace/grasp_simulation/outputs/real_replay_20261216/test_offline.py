"""Only when run as a script. Use local assets for tests with a fake worker."""
if __name__ == '__main__':
    from inputs import project
    import os,sys,pytest
    from real_nero_grasp import graspgenx_integration as integration
    from unittest.mock import patch
    from copy import copy
    from types import ModuleType
    from importlib.util import find_spec
    if find_spec('transforms3d') is None:
        # GraspNet imports XML helpers eagerly. None may run in this test.
        def unused(*args, **kwargs):
            raise AssertionError('unexpected transforms3d call')
        sys.modules['transforms3d']=ModuleType('transforms3d')
        for name, names in [('euler','euler2mat quat2euler euler2quat'),('quaternions','mat2quat quat2axangle quat2mat')]:
            mod=ModuleType('transforms3d.'+name)
            for func in names.split():
                setattr(mod,func,unused)
            sys.modules[mod.__name__]=mod
    os.chdir(project/'whole_grasp_latest')
    launch=integration.graspgenx_worker_launch
    def local_launch(args,*rest):
        local=copy(args)
        local.graspgenx_python=sys.executable
        return launch(local,*rest)
    with patch.object(integration,'PROJECT_ROOT',project/'whole-grasp'), patch.object(integration,'graspgenx_worker_launch',local_launch):
        raise SystemExit(pytest.main(['-q','tests/test_genx_training_log.py']))
