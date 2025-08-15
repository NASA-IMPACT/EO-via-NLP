# Documentation assisted by watsonx Code Assistant
import dspy
from dspy.datasets.dataset import Dataset
from dspy.datasets import DataLoader
from datasets import load_dataset

from esa.constants import HF_DATA_REPO, HF_DATA_FILES, HF_REQUIRE_TOKEN


def pull_hf_data(**hf_kwargs):
    """
    Pull the data set from Hugging Face.

    Returns:
        dataset: Loaded dataset from Hugging Face.

    See also https://huggingface.co/docs/datasets/v3.1.0/en/package_reference/loading_methods#datasets.load_dataset.
    """
    return load_dataset(
        HF_DATA_REPO, data_files=HF_DATA_FILES, token=HF_REQUIRE_TOKEN, **hf_kwargs
    )


def load_hf_dataset(**hf_kwargs):
    """
    Load the data set from Hugging Face into a DSPy Data Loader.

    Args:
        hf_kwargs (dict): Keyword arguments for Hugging Face data retrieval.

    Returns:
        DataLoader: DSPy DataLoader instance containing the loaded dataset.
    """
    dl = DataLoader()
    return dl.from_huggingface(
        HF_DATA_REPO,
        input_keys=("user_query",),
        data_files=HF_DATA_FILES,
        token=HF_REQUIRE_TOKEN,
        **hf_kwargs,
    )


@DeprecationWarning
def load_examples():
    from data_utils.gold_prompts import promptlist
    from data_utils.gold_answers import answerlist

    examples = []
    for prompt, answer in zip(promptlist, answerlist):
        e = dspy.Example(user_query=prompt, json_mapping=answer).with_inputs(
            "user_query"
        )
        examples.append(e)
    return examples


def load_examples_for_consistency():
    # from data_utils.gold_prompts import promptlist
    # from data_utils.gold_answers import answerlist
    # examples = []
    # for prompt,answer in zip(promptlist, answerlist):
    #     e = dspy.Example(user_query=prompt, response=answer, consistent='True').with_inputs("user_query", "response")
    #     examples.append(e)
    # return examples
    examples = pull_hf_data(split="train")
    for prompt, answer in examples:
        e = dspy.Example(
            user_query=prompt, response=answer, consistent="True"
        ).with_inputs("user_query", "response")
        examples.append(e)
    return examples


@DeprecationWarning
class QueryJsonDataset(Dataset):
    def __init__(
        self, train_seed=0, train_ratio=0, eval_seed=0, dev_ratio=0, test_ratio=0
    ):
        input_keys = ["user_query"]

        dataset = load_examples()
        count = len(dataset)
        train_size: int = int(count * train_ratio)
        dev_size: int = int(count * dev_ratio)
        test_size: int = int(count * test_ratio)

        sum_split_sizes = train_size + dev_size + test_size
        assert sum_split_sizes <= len(
            dataset
        ), f"sum of split sizes requested ({sum_split_sizes}) exceeds data set size ({len(dataset)})."

        super().__init__(
            train_seed=train_seed,
            train_size=train_size,
            eval_seed=eval_seed,
            dev_size=dev_size,
            test_size=test_size,
            input_keys=input_keys,
        )

        sidx = 0

        eidx = sidx + train_size
        self._train = dataset[sidx:eidx]
        sidx += train_size

        eidx = sidx + dev_size
        self._dev = dataset[sidx:eidx]
        sidx += dev_size

        eidx = sidx + test_size
        self._test = dataset[sidx:eidx]


if __name__ == "__main__":
    examples = load_hf_dataset(split="train")
    print(examples[:10])
