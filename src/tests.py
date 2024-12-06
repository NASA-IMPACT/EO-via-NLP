# Assisted by watsonx Code Assistant 
import unittest
from data_utils import pull_hf_data, load_hf_dataset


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

