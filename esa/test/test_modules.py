import unittest
from dotenv import load_dotenv

import dspy

from esa.modules import Map


class TestMapInit(unittest.TestCase):
    def test_map_init(self):
        load_dotenv("../.env")
        map_model_name = "watsonx/meta-llama/llama-3-1-8b-instruct"
        map_model = dspy.LM(map_model_name)
        map_program = Map(map_model)


if __name__ == "__main__":
    unittest.main()
