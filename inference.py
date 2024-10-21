from train_utils import initiate_tokenizer
import pandas as pd
import json

def read_settings(filepath):
    with open(filepath) as json_file:
        settings = json.load(json_file)
    tokenizer = initiate_tokenizer(settings)
    testfile_names = settings['filenames']

    return(settings, tokenizer, testfile_names)


#the following code was not needed anymore when using the function

#new_predictions = []
#zipped = zip(subtokens, predictions)
#for tokenlist, prediction in zipped:
 #   tokens = tokenlist[1:-1]
 #   temp=[]
 #   for i, tok in enumerate(tokens):
 #       if tokens[i].startswith('##'):
 #           temp.append(prediction[i-1])
 #       else:
 #           temp.append(prediction[i])
 #   new_predictions.append(temp)


#for tok, prediction, new_prediction in zip(subtokens[4][1:-1], settings['predictions'][4], new_predictions[4]):
 #   print(tok, prediction, new_prediction)


def count_gold_events(tokens, gold):
    events=0
    zipped = zip(tokens, gold)
    for t, g in zipped:
        tok_lab = zip(t[1:-1], g)
        for tok, lab in tok_lab:
            if lab == 'I-event':
                events+=1
    return(events)


def calculate_score_event_class(predictions, gold):
    tn=0
    tp=0
    fn=0
    fp=0
    zipped = zip(predictions, gold)
    for p, g in zipped:
        p_g = zip(p, g)
        for pred, gold in p_g:
            if pred == gold and pred == 'O':
                tn+=1
            if pred == gold and pred == 'I-event':
                tp+=1
            if pred != gold and gold == 'I-event':
                fn+=1
            if pred != gold and gold == "O":
                fp+=1

    #print()
    #print("true positives ", tp)
    #print("false positives ", fp)
    #print("false negatives", fn)
    #print()
    try:
        precision = tp / (tp+fp)
        recall = tp / (tp+fn)
        f1 = 2 * (precision * recall) / (precision + recall)
    except ZeroDivisionError:
        precision = 0
        recall = 0
        f1 = 0
    #print('precision ', precision)
    #print('recall ', recall)
    #print('f1 ', f1)
    #print()
    return(precision, recall, f1)

def calculate_score_no_class(predictions, gold):
    tn=0
    tp=0
    fn=0
    fp=0
    zipped = zip(predictions, gold)
    for p, g in zipped:
        p_g = zip(p, g)
        for pred, gold in p_g:
            if pred == gold and pred == 'O':
                tp+=1
            if pred == gold and pred == 'I-event':
                tn+=1
            if pred != gold and gold == 'I-event':
                fp+=1
            if pred != gold and gold == "O":
                fn+=1

    #print()
    #print("true positives ", tp)
    #print("false positives ", fp)
    #print("false negatives", fn)
    #print()
    precision = tp / (tp+fp)
    recall = tp / (tp+fn)
    f1 = 2 * (precision * recall) / (precision + recall)

    #print('precision ', precision)
    #print('recall ', recall)
    #print('f1 ', f1)
    #print()

    return(precision, recall, f1)

def calculate_macro_avg(precision1, precision2, recall1, recall2):
    mavg_p = (precision1+precision2)/2
    mavg_r = (recall1+recall2)/2
    mavg_f1 =  2 * ((    ((precision1+precision2)/2)    * ((recall1+recall2)/2)   ) /  (  ((precision1+precision2)/2) + ((recall1+recall2)/2)  ) )
    #print("Precision ", mavg_p)
    #print("Recall ", mavg_r)
    #print("f1 ", mavg_f1 )
    return(mavg_p, mavg_r, mavg_f1)

def delete_multiple_at_indices(lst, indices):
    # Sort indices in descending order
    new_list = []
    for i in range(0, len(lst)):
        if i in indices:
            continue
        else:
            new_list.append(lst[i])
    return(new_list)

def token_level_per_sentence(sentence, predictions, gold):
    """

    """
    joined_tokens = []
    current_token = ""
    to_delete = []

    for i, tok in enumerate(sentence):
        if tok.startswith('##'):
            current_token += tok[2:]  # Append without '##'
            to_delete.append(i)
        else:
            if current_token:  # If there's a current token being built, add it
                joined_tokens.append(current_token)
                current_token = ""  # Reset for the next token
            current_token = tok  # Start a new current token with the new token

    # If there's a current token left to add, append it
    if current_token:
        joined_tokens.append(current_token + current_token[2:])

    new_preds = delete_multiple_at_indices(predictions, to_delete)
    new_gold = delete_multiple_at_indices(gold, to_delete)

    return(joined_tokens, new_preds, new_gold)


def interpolate(subtokens, predictions, gold):
    interpolated_tokens = []
    interpolated_predictions = []
    interpolated_gold = []
    for t, p, g in zip(subtokens, predictions, gold):
        joined_tokens, joined_preds, joined_gold = token_level_per_sentence(t[1:-1], p, g)
        interpolated_tokens.append(joined_tokens)
        interpolated_predictions.append(joined_preds)
        interpolated_gold.append(joined_gold)
    return(interpolated_tokens, interpolated_predictions, interpolated_gold)


def write_preds_to_file(output_dir, tokens, predictions, gold, settings):
    df = pd.DataFrame() #create dataframe
    #flatten list of lists (list per paragraph)
    tokens = [item for row in tokens for item in row]
    predictions = [item for row in predictions for item in row]
    gold = [item for row in gold for item in row]
    #assign columns
    df['token'] = tokens
    df['prediction'] = predictions
    df['gold'] = gold
    #write to file with filename corresponding to model and test file used
    df.to_csv(output_dir+'/predictions_'+str(settings['metadata'][0]['inv_nr'])+'_'+str(settings['metadata'][0]['year'])+'_'+settings['model'].split('/')[1]+'.csv', sep='\t', index=False)
    eventcount_g = 0
    for label in gold:
        if label == 'I-event':
            eventcount_g+=1
    token_count = len(tokens)
    eventcount_p = 0
    for label in predictions:
        if label == 'I-event':
            eventcount_p+=1

    gold_density=((eventcount_g/token_count)*100)

    print('Amount of tokens: ', token_count)
    print('Amount of gold events: ', eventcount_g)
    print('Amount of predicted events: ', eventcount_p)
    print('Gold event density: ', (eventcount_g/token_count)*100)

    return(token_count, eventcount_g, eventcount_p, gold_density)

def main():
    print("This file should not be run independently ")

if __name__ == "__main__":
    main()



