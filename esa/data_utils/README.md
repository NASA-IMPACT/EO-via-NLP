
# Data

The data set is shared at https://huggingface.co/datasets/nasa-impact/EO-via-NLP. 


## Access
** The data is now publicly available at https://huggingface.co/datasets/nasa-impact/EO-via-NLP. **

While the data repositority is private, you will need to retrieve a token from your huggingface account and login with the huggingface-cli.

<!-->
```bash
$ huggingface-cli login
...
Enter your token (input will not be visible): 
Add token as git credential? (Y/n) Y
Token is valid (permission: read).
```
-->

## More Information
For questions or more general information, start with the [Huggingface Datasets Docs](https://huggingface.co/docs/hub/en/datasets).


## Exploring the Data in Isolation
For running prompt tuning, you will not need the following information; all this is managed automatically. The following is provided in case you would like to explore the data and potentially contribute to the data set outside the prompt tuning pipeline.

### Requirements

```bash
pip install datasets
```

### Loading the Data Set with HugginFace in Python

```python
from datasets import load_dataset
dataset = load_dataset('nasa-impact/EO-via-NLP', data_files='dataset.json', token=False)
```

This functionality is also encapsultated in `data_utils.pull_hf_data()`.

```python
from data_utils import pull_hf_data()
dataset = pull_hf_data()
```

### Loading the Data Set as DSPy Examples in Python

There is a simple wrapper `load_hf_dataset` in `data_utils` for loading the data set as DSPy examples.

```python
>>> from data_utils import load_hf_dataset
>>> d = load_hf_dataset()
>>> d['train'][0]
Example({'user_query': 'On January 15, 2023, display the flooding events in Jakarta.', 'json_mapping': '{"area": "Jakarta", "date": "2023-01-15", "event_type":"flood"}'}) (input_keys={'user_query'})
```

You can pass any huggingface `datasets.load_dataset` key-word arguments to this function as well e.g. `split='train'`.
```python
>>> dd = load_hf_dataset(split='train')
>>> len(dd)
107
>>> dd[0]
Example({'user_query': 'On January 15, 2023, display the flooding events in Jakarta.', 'json_mapping': '{"area": "Jakarta", "date": "2023-01-15", "event_type":"flood"}'}) (input_keys={'user_query'})
```

See also the related [DSPy guide](https://dspy.ai/cheatsheet/?h=huggingface#loading-from-huggingface-datasets).

### Cloning the Repository

See the __Access__ instructions above. 

You may want to install git lfs.
```
git lfs install 
```

You can clone the repository as follows.
```bash
git clone https://huggingface.co/datasets/nasa-impact/EO-via-NLP
```

Once you have cloned the repository, you can check you are ready to start working with local copies of the data set as follows.
```bash
$ cd EO-via-NLP
$ python -c "from datasets import load_dataset; d = load_dataset('json', data_files='dataset.json', split='train'); print(d[0])"
Generating train split: 107 examples [00:00, 25708.34 examples/s]
{'user_query': 'On January 15, 2023, display the flooding events in Jakarta.', 'json_mapping': '{"area": "Jakarta", "date": "2023-01-15", "event_type":"flood"}'}
```