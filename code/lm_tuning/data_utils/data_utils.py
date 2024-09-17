import dspy
from dspy.datasets.dataset import Dataset


def load_examples():
    from data_utils.gold_prompts import promptlist
    from data_utils.gold_answers import answerlist
    examples = []
    for prompt,answer in zip(promptlist, answerlist):
        e = dspy.Example(user_query=prompt, json_mapping=answer).with_inputs("user_query")
        examples.append(e)
    return examples


def load_examples_for_consistency():
    from data_utils.gold_prompts import promptlist
    from data_utils.gold_answers import answerlist
    examples = []
    for prompt,answer in zip(promptlist, answerlist):
        e = dspy.Example(user_query=prompt, response=answer, consistent='True').with_inputs("user_query", "response")
        examples.append(e)
    return examples


class QueryJsonDataset(Dataset):
    def __init__(self, train_seed=0, train_ratio=None, eval_seed=0, dev_ratio=None, test_ratio=None):
        input_keys=["user_query"] 

        dataset = load_examples()
        count = len(dataset)
        train_size : int = int(count*train_ratio)
        dev_size : int = int(count*dev_ratio) 
        test_size : int = int(count*test_ratio) 

        sum_split_sizes = (train_size + dev_size + test_size) 
        assert (sum_split_sizes <= len(dataset)), f"sum of split sizes requested ({sum_split_sizes}) exceeds data set size ({len(dataset)})."

        super().__init__(train_seed=train_seed, train_size=train_size, eval_seed=eval_seed, dev_size=dev_size, test_size=test_size, input_keys=input_keys)

        sidx = 0

        eidx = sidx + train_size
        self._train = dataset[sidx:eidx]
        sidx += train_size

        eidx = sidx + dev_size
        self._dev = dataset[sidx:eidx] 
        sidx += dev_size

        eidx = sidx + test_size
        self._test = dataset[sidx:eidx] 


if __name__ == '__main__':
    examples = load_examples()
    print(examples[:10])