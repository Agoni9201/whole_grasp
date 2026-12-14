"""Chinese overview tests use synthetic event files, without training."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tensorboardX import SummaryWriter

from genx_adapter.tensorboard_zh import RUN_NAMES, TAGS, convert_once, load_events


ROOT = Path(__file__).resolve().parents[2]


class ChineseTensorBoardTests(unittest.TestCase):
    def test_chinese_labels_preserve_values_and_do_not_duplicate_or_fabricate_runs(self):
        with TemporaryDirectory(dir=ROOT / 'genx_adapter/outputs') as directory:
            source = Path(directory) / 'source'
            output = Path(directory) / 'overview'
            with SummaryWriter(str(source / 'E2/tensorboard')) as writer:
                writer.add_scalar('validation/val_loss', .25, 0)
                writer.add_scalar('validation/val_loss', .125, 1)
                writer.add_scalar('validation/train/by_timestep/2/loss', 9., 1)
            with SummaryWriter(str(source / 'E3/tensorboard')):
                pass
            files = {p: p.read_bytes() for p in source.rglob('*') if p.is_file()}
            status = convert_once(source, output)
            self.assertEqual(status['E2']['最新轮次'], 1)
            self.assertIsNone(status['E3']['最新轮次'])
            events = load_events(output / RUN_NAMES['E2'])
            self.assertEqual(events.Tags()['scalars'], [TAGS['val_loss']])
            self.assertEqual([(e.step, e.value) for e in events.Scalars(TAGS['val_loss'])], [(0, .25), (1, .125)])
            self.assertEqual(load_events(output / RUN_NAMES['E3']).Tags()['scalars'], [])
            convert_once(source, output)
            self.assertEqual(len(load_events(output / RUN_NAMES['E2']).Scalars(TAGS['val_loss'])), 2)
            self.assertTrue(all(p.read_bytes() == content for p, content in files.items()))
            with SummaryWriter(str(source / 'E3/tensorboard')) as writer:
                writer.add_scalar('validation/val_loss', .5, 0)
            status = convert_once(source, output)
            self.assertEqual(status['E3']['最新轮次'], 0)
            self.assertEqual(len(load_events(output / RUN_NAMES['E3']).Scalars(TAGS['val_loss'])), 1)

    def test_derived_logs_cannot_be_inside_source(self):
        with self.assertRaises(ValueError):
            convert_once(ROOT / 'genx_adapter/outputs/round2', ROOT / 'genx_adapter/outputs/round2/overview')


if __name__ == '__main__':
    unittest.main()
