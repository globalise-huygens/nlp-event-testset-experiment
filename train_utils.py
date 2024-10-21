from transformers import BertTokenizerFast, AutoTokenizer, RobertaTokenizerFast, XLMRobertaTokenizerFast

def initiate_tokenizer(settings):
    if settings['tokenizer'] == 'emanjavacas/GysBERT-v2':
        tokenizer = BertTokenizerFast.from_pretrained('emanjavacas/GysBERT-v2', model_max_length = 512) # works without model_max_lenght, makes no difference in performance
    if settings['tokenizer'] == 'emanjavacas/GysBERT':
        tokenizer = BertTokenizerFast.from_pretrained('emanjavacas/GysBERT')#, padding=True)
    if settings['tokenizer'] == 'FacebookAI/xlm-roberta-base':
        tokenizer = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base", model_max_length = 512)
    if settings['tokenizer'] == 'pdelobelle/robbert-v2-dutch-base':
        tokenizer = RobertaTokenizerFast.from_pretrained('pdelobelle/robbert-v2-dutch-base')
    if settings['tokenizer'] == 'GroNLP/bert-base-dutch-cased':
        tokenizer = AutoTokenizer.from_pretrained('GroNLP/bert-base-dutch-cased', max_length = 512)
    #if settings['tokenizer'] == 'xlm-roberta-base':
        #tokenizer = AutoTokenizer.from_pretrained('xlm-roberta-base', max_length = 128)
    return(tokenizer)

