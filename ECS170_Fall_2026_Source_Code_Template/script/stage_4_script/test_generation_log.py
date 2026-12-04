from pathlib import Path
import tempfile
import unittest

from script.stage_4_script.plot_generation_log import read_history


class TestGenerationLog(unittest.TestCase):
    def read_text(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'generation.log'
            path.write_text(text, encoding='utf-8')
            return read_history(path)

    def test_epoch_metrics_and_restored_checkpoint_are_distinct(self):
        text = ('Epoch 24/25 train_loss=3.8043 val_loss=5.3951 val_next_word_accuracy=26.83%\n'
                'Epoch 25/25 train_loss=3.7256 val_loss=5.3965 val_next_word_accuracy=27.17%\n'
                'Restored epoch 24 with validation loss 5.3951.\n')
        history, restored = self.read_text(text)
        self.assertEqual(restored, 24)
        self.assertEqual([row['epoch'] for row in history], [24, 25])
        self.assertAlmostEqual(history[-1]['validation_accuracy'], 0.2717)
        self.assertAlmostEqual(history[0]['validation_accuracy'], 0.2683)

    def test_missing_epochs_are_rejected(self):
        with self.assertRaises(ValueError):
            self.read_text('Training has not started yet.')

    def test_combined_runs_are_rejected(self):
        epoch = 'Epoch 1/25 train_loss=8.0518 val_loss=7.0785 val_next_word_accuracy=11.68%\n'
        with self.assertRaises(ValueError):
            self.read_text(epoch + epoch)


if __name__ == '__main__':
    unittest.main()
