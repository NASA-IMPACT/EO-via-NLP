# Assisted by watsonx Code Assistant 
import unittest

from code.data_utils import load_hf_dataset, pull_hf_data


class TestPullHfData(unittest.TestCase):
    def test_load_dataset(self):
        hf_data = pull_hf_data()
        self.assertIsNotNone(hf_data)
        self.assertGreaterEqual(len(hf_data['train']), 0)


class TestLoadHfDataset(unittest.TestCase):
    def test_load_hf_dataset(self):
        dataloader = load_hf_dataset()
        self.assertIsNotNone(dataloader)
        self.assertGreaterEqual(len(dataloader['train']), 0)


if __name__ == '__main__':
    unittest.main()