from get_data_selection import get_filepath_list, create_data_inventory, file_selection
import json

root_dir = "data/json_per_doc/"
filepaths = get_filepath_list(root_dir)
print(filepaths)
data_inv = create_data_inventory(filepaths)
settings = file_selection(data_inv)

tokenizer = input('Which tokenizer would you like to use?')
model = input('Which model would you like to use?')
label_list = input('Which labels does your task contain?')

settings['tokenizer'] = tokenizer
settings['model'] = model
settings['label_list'] = label_list

with open("settings.json", 'w') as outfile:
    json.dump(settings, outfile)


