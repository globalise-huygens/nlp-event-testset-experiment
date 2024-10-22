from get_data_selection import get_filepath_list
from inference import read_settings
from inference import calculate_score_event_class, calculate_score_no_class, calculate_macro_avg, count_gold_events
from inference import interpolate, write_preds_to_file
from utils import construct_datadicts
from sklearn import metrics as mtr
import matplotlib.pyplot as plt
import pandas as pd
INV_NR = ''

root_path = "data/json_per_doc/"
filepaths = get_filepath_list(root_path)
settings, tokenizer, testfile_names = read_settings('output/'+INV_NR+'/settings2024-10-21_'+INV_NR+'.json')
train_data, test_data = construct_datadicts(tokenizer, filepaths, testfile_names)

predictions = settings['predictions'].copy()
subtokens = test_data['tokens'].copy()
gold = settings['gold']

#### subtoken score
#event_count = count_gold_events(subtokens, gold)
#p_ev, r_ev, f1_ev = calculate_score_event_class(settings['predictions'], settings['gold'])
#p_no, r_no, f1_no = calculate_score_no_class(settings['predictions'], settings['gold'])
#calculate_macro_avg(p_ev, p_no, r_ev, r_no)
#########

interpolated_tokens, interpolated_predictions, interpolated_gold = interpolate(subtokens, predictions, gold)
#print(interpolated_tokens[4])
#print(interpolated_predictions[4])
#print(interpolated_gold[4])

#for word, gold, prediction in zip(interpolated_tokens[4], interpolated_gold[4], interpolated_predictions[4]):
#    print(word, gold, prediction)
########

###### token scores
event_count = count_gold_events(interpolated_tokens, interpolated_gold)
print("total amount of tokens with gold event ", event_count)
print()

print("Scores for class I-event")
p_ev, r_ev, f1_ev=  calculate_score_event_class(interpolated_predictions, interpolated_gold)
print(p_ev, r_ev, f1_ev)

print("Scores for class O")
p_no, r_no, f1_no = calculate_score_no_class(interpolated_predictions, interpolated_gold)
print(p_no, r_no, f1_no)

print("Macro scores on token level")
mavg_p, mavg_r, mavg_f1 = calculate_macro_avg(p_ev, p_no, r_ev, r_no)
print(mavg_p, mavg_r, mavg_f1)
print('........................................................')
print()

tokens = [item for row in interpolated_tokens for item in row]
predictions = [item for row in interpolated_predictions for item in row]
gold = [item for row in interpolated_gold for item in row]
confusion_matrix = mtr.confusion_matrix(gold, predictions, labels=['O', 'I-event'])


lex_tokens = parse_lexicon("lexicon_v3.csv")
lexical_base = label_with_lexicon(lex_tokens, tokens)
lex_precision, lex_recall, lex_f1 = evaluate_baseline(lexical_base, gold)
df_lexlabels = pd.DataFrame()
df_lexlabels['tokens'] = tokens
df_lexlabels['labels'] = lexical_base
df_lexlabels['gold'] = gold
df_lexlabels.to_csv('output/'+INV_NR+'/'+'lexical_baseline'+str(settings['metadata'][0]['inv_nr'])+'.csv', sep='\t', index=False)
d = {'lex_precision': lex_precision, 'lex_recall': lex_recall, 'lex_f1': lex_f1}
df_lexresults = pd.DataFrame(d, index=[0])
df_lexresults.to_csv('output/'+INV_NR+'/'+'baseline_results'+str(settings['metadata'][0]['inv_nr'])+'.csv', sep='\t', index=False)


cm_display = mtr.ConfusionMatrixDisplay(confusion_matrix=confusion_matrix)
cm_display.plot()
plt.savefig('output/'+INV_NR+'/confusion_matrix'+INV_NR+'.png')

token_count, eventcount_g, eventcount_p, gold_density = write_preds_to_file('output/'+INV_NR+'/', interpolated_tokens, interpolated_predictions, interpolated_gold, settings)

assert INV_NR == str(settings['metadata'][0]['inv_nr'])
result_dict = {'inv_nr':INV_NR, 'year':settings['metadata'][0]['year'],'round':settings['metadata'][0]['round'], 'tokens': token_count, 'gold_events': eventcount_g, 'predicted_events': eventcount_p, 'gold_event_density':gold_density, 'P-event':p_ev, 'R-event':r_ev, 'f1-event':f1_ev, 'P-none':p_no, 'R-none':r_no, 'f1-none':f1_no, 'P-macro':mavg_p, 'R-macro':mavg_r, 'f1-macro':mavg_f1}

df = pd.DataFrame(result_dict, index=[0])
df.to_csv('output/'+INV_NR+'/'+'results'+str(settings['metadata'][0]['inv_nr'])+'.csv', sep='\t', index=False)

###### calculating the average scores over seperate runs of the same model

#settings_filepath_list = get_filepath_list('output/settings2024-10-17_1090.json')

def get_avg_scores_and_output_preds(settings_filepath_list):
    print(settings_filepath_list)
    precision_ev_list = []
    recall_ev_list = []
    f1_ev_list = []
    macro_avg_f1_list = []
    for path in settings_filepath_list:
        print(path)
        output_id = path.split('.json')[0][-1]
        settings, tokenizer, testfile_names = read_settings(path)
        # only predictions differ per run
        predictions = settings['predictions'].copy()
        gold = settings['gold'].copy()
        interpolated_tokens, interpolated_predictions, interpolated_gold = interpolate(subtokens, predictions, gold)
        p_ev, r_ev, f1_ev = calculate_score_event_class(interpolated_predictions, interpolated_gold)
        p_no, r_no, f1_no = calculate_score_no_class(interpolated_predictions, interpolated_gold)
        mavg_p, mavg_r, mavg_f1 = calculate_macro_avg(p_ev, p_no, r_ev, r_no)
        precision_ev_list.append(p_ev)
        recall_ev_list.append(r_ev)
        f1_ev_list.append(f1_ev)
        macro_avg_f1_list.append(mavg_f1)
        write_preds_to_file('settings/predictions/', interpolated_tokens, interpolated_predictions, interpolated_gold, settings)


    return(precision_ev_list, recall_ev_list, f1_ev_list, macro_avg_f1_list)

#precision_ev_list, recall_ev_list, f1_ev_list, macro_avg_f1_list = get_avg_scores_and_output_preds(settings_filepath_list)
#print(precision_ev_list)
#print(recall_ev_list)
#print(f1_ev_list)
#print(macro_avg_f1_list)