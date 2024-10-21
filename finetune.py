import ast
import torch
import transformers
from transformers import set_seed, BertForTokenClassification, XLMRobertaForTokenClassification, BertTokenizerFast, AutoModelForTokenClassification, TrainingArguments, Trainer, DataCollatorForTokenClassification
from train_utils import initiate_tokenizer
from get_data_selection import get_filepath_list
from utils import construct_datadicts
from datasets import Dataset
import evaluate
import numpy
import json
import os
from datetime import date

set_seed(21102024)
torch.backends.cudnn.deterministic = True

with open('settings.json') as json_file:
    settings = json.load(json_file)

tokenizer = initiate_tokenizer(settings)
testfile_names = settings['filenames']
root_path = "data/json_per_doc/"
filepaths = get_filepath_list(root_path)

print("VERSIONS")
print(transformers.__version__)
print(evaluate.__version__)
# on snellius: 4.32.1
# 0.4.2

data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
seqeval = evaluate.load("seqeval")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

### add to settings, they are training args

train_data, test_data = construct_datadicts(tokenizer, filepaths, testfile_names)
#print(test_data)

print()
print()
print()

o_count = 0
event_count = 0
for sen in test_data['labels']:
    for item in sen:
        if item == 0:
            o_count+=1
        if item == 1:
            event_count +=1
print('o count ', o_count)
print('event count ', event_count)
print()
print()
print()


train = Dataset.from_dict(train_data)
test = Dataset.from_dict(test_data)

label_list = ast.literal_eval(settings['label_list']) #read the label list as stored in settings as a list and not a string
#settings['results'] = [] #create a space to store precision, recall and f1

def compute_metrics(p):
    predictions, labels = p
    predictions = numpy.argmax(predictions, axis=2)

    print(predictions)

    true_predictions = [
        [label_list[p] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]

    settings['predictions'] = true_predictions

    true_labels = [
        [label_list[l] for (p, l) in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]

    settings['gold'] = true_labels

    results = seqeval.compute(predictions=true_predictions, references=true_labels)

    #settings['results'].append({
    settings['results'] = {
        "precision": results["overall_precision"],  #subtoken level --> naar token level --> wrs macro #predictions opslaan en terug op eigen computer evaluaten
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }

    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }

id2label = {0: 'O', 1:'I-event'}
label2id = {'O':0, 'I-event':1}

model = AutoModelForTokenClassification.from_pretrained(
    settings['model'], num_labels=2, id2label=id2label, label2id=label2id
)

#model = BertForTokenClassification.from_pretrained(settings['model'], num_labels=2, id2label=id2label, label2id=label2id)

#model = XLMRobertaForTokenClassification.from_pretrained("FacebookAI/xlm-roberta-base", num_labels=2, id2label=id2label, label2id=label2id)

for param in model.parameters(): param.data = param.data.contiguous()

training_args = TrainingArguments(
    output_dir="models",
    #seed=23052024, # same seed as Sophie # does not seem to make a difference # seed is standard set to 42, there must be some other seed setting --> maybe check Urja's paper/code
    learning_rate=2e-4,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=16,
    num_train_epochs=10,
    weight_decay=0.01,
    evaluation_strategy="epoch", # eval_strategy when using transformers 4.43.2
    save_strategy="no",
    load_best_model_at_end=False,
    push_to_hub=False,
)

today = date.today()
#now = date.now()
#current_time = now.strftime("%H-%M")

#for i in range(1, 5):
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train,
    eval_dataset=test,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()

with open('output/settings'+str(today)+'_'+str(settings['metadata'][0]['inv_nr'])+'.json', 'w') as fp:
    json.dump(settings, fp)