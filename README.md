# nlp-event-testset-experiment
Finetuning models only changing the train/validation split to see if some type of documents are easier to do inference on than others

## Task
This experiment involves binary token classification for event mention detection with the two labels "I-event" and "O". 

## Workflow
By running *get_args.py* you can select what part of the dataset you want to use as validation data, which tokenizer and model you want to use and which labels you want to train and evaluate on. The selection of the data performed in *get_data_selection.py* is dependent on the file and filename structure in "data/json_per_doc/train". In the current version, code is supported for settings that involve the labels as desribed in the previous section and the model and tokenizer as mentioned in tha paramater section. 
*get_args.py* saves your choices to settings.json. This file can then be used to finetune with finetune.py, in our case on an external server (running finetune.py on an external server with finetune.sh). This script trains a model and saves predictions on the validation data to a new settings file, which will have the dat of its creation and the inventory number of the document selected as validation data in the outputted filename ("settings2024-10-21_1066.json"). 

## Evaluation
Evaluation is performed on token-level. Subtoken annotation by the model is translated to token level by copying the label of the first subtoken to the remaining subtokens of a token. 
In the future, we should evaluate on span level (an event mention can span multiple tokens). *evaluation.py* runs an evaluation on the output of finetune.py. The inventory number of the validation file should be set as a local variable before running. The script outputs i) a csv with tokens, predictions and gold labels; ii) a csv with metadata on the validation data (amount fo tokens, amount of events, event density score), precision recall and f1 of both classes as well as macro average scores; iii) a confusion matrix.  

## Results
Results for each inventory number are in their designated folder under "output/".
The results of the complete experiment (models with the same seed run on all train/validation split) are in *result.tsv*
A picture of the result organized by increasing f1 scores for the event class and hiding some metadata is provided underneath. 

![Screenshot 2024-10-21 at 14 55 47](https://github.com/user-attachments/assets/9624fdee-8ffc-4937-a0d6-4bc99852e13e)

## Future steps
This experiment can be elaborated on by running i) different seeds; ii) different models; iii) different hyperparamaters 
For the follow-up, see https://github.com/globalise-huygens/nlp-binary-event-detection-models

### Paramaters

| param | setting |
| -------- | ------- |
| model                 |    GysBERT-v2   |
| epochs                      |    10    |
| per_device_train_batch_size |    32    |
| learning_rate               |  2e-4    |
| weight decay                |  0.01    |
| seed                |  23052024    |

Software requirements can be found in *requirements.txt*
