import glob
import json
import re
import numpy as np
from tqdm import tqdm


data_name_pattern = 'train'

def get_speaker_name(s_id, gender, data_name):
    if data_name == "iemocap":
        # iemocap: label index mapping = {'hap':0, 'sad':1, 'neu':2, 'ang':3, 'exc':4, 'fru':5}
        speaker = {
                    "Ses01": {"F": "Mary", "M": "James"},
                    "Ses02": {"F": "Patricia", "M": "John"},
                    "Ses03": {"F": "Jennifer", "M": "Robert"},
                    "Ses04": {"F": "Linda", "M": "Michael"},
                    "Ses05": {"F": "Elizabeth", "M": "William"},
                }
        s_id_first_part = s_id[:5]
        return speaker[s_id_first_part][gender].upper()
    elif data_name in ['meld', "emorynlp"]:
        # emorynlp: label index mapping =  {'Joyful': 0, 'Mad': 1, 'Peaceful': 2, 'Neutral': 3, 'Sad': 4, 'Powerful': 5, 'Scared': 6}
        # meld: label index mapping = {'neutral': 0, 'surprise': 1, 'fear': 2, 'sadness': 3, 'joy': 4, 'disgust': 5, 'anger':6}
        gender_idx = gender.index(1) 
        return f"SPEAKER_{gender_idx}"
    elif data_name=='dailydialog':
        # dailydialog:  {'no_emotion': 0, 'happiness': 1, 'sadness': 2, 'surprise': 3,  'anger': 4, 'fear': 5, 'disgust':6}
        return f"SPEAKER_{gender}"

def flatten_conversation_mixed_by_surrounding(conv, around_window, s_id, genders, data_name, first_predictions=None):
    new_data = []
    for i, cur_sent in enumerate(conv):
        tmp_window = []
        for j in range(max(0, i-around_window), min(len(conv), i+around_window+1)):
            e_pred_str = ""
            if i != j and first_predictions is not None:
                emotion_pred = first_predictions[j]
                e_pred_str = f" (predicted emotion: {emotion_pred})"
                
            tmp_window.append(f" {get_speaker_name(s_id, genders[j], data_name=data_name)}: {conv[j]}{e_pred_str}")

        new_data.append(tmp_window)
    return new_data

def get_label_map(data_name):
    all_data_label_map = {
        "iemocap":   [ 'happy', 'sad', 'neutral', 'angry', 'excited', 'frustrated'],
        "emorynlp":  ['Joyful', 'Mad', 'Peaceful', 'Neutral', 'Sad', 'Powerful', 'Scared'],
        "meld":  ['neutral', 'surprise', 'fear', 'sadness', 'joy', 'disgust', 'anger'],
        "dailydialog":  ['no_emotion', 'happiness', 'sadness', 'surprise',  'anger', 'fear', 'disgust']
    }
    return all_data_label_map[data_name]

def preprocess_desc_speaker(str_in, max_len=10000):
    str_in = str_in.split("</s>")[0].replace("<s>", "").replace("\n", " ")
    str_out = re.sub(r" {2,}", " ",  str_in)
    all_words = str_out.split(" ")
    ending_desc = "..." if len(all_words) > max_len else ""
    str_out = " ".join(all_words[:max_len]) + ending_desc
    return str_out
 
def gen_default_prompting_messages(data_name, conv, around_window, s_id, desc_speaker_data=None, first_predictions=None):
    new_conv = []
    samples = []
    for i,sent in enumerate(conv['sentences']):
        new_sent_gender = conv['genders'][i]
        sent_name = get_speaker_name(s_id,new_sent_gender, data_name)
        new_sent =  f'{sent_name}: {sent}'
        new_conv.append(new_sent)
    conv_str = "\n".join(new_conv)
    
    flatten_conv = flatten_conversation_mixed_by_surrounding(conv['sentences'], around_window, s_id, conv['genders'], data_name, first_predictions)
    
    for i, sent in enumerate(new_conv):
        system_msg = f'### You are an expert at analyzing the emotion of utterances among speakers in a conversation.'
        conv_str = "\n".join(flatten_conv[i])
        local_context_msg = f"\n### Given the following conversation as a context \n{conv_str}"
        speaker_name = get_speaker_name(s_id, conv["genders"][i], data_name)
        q_msg =  f'Based on above conversation, which emotional label of {speaker_name} in the utterance \"{conv["sentences"][i]}\".'
            
        label_msg =  get_label_map(data_name)[conv['labels'][i]]

        samples.append({
            "messages":  [
                {'role': "system", 'content': system_msg + local_context_msg},
                {'role': "user", 'content': q_msg},
                {'role': "assistant", 'content': label_msg},
            ]
        })
    return samples
    
def gen_spdesc_prompting_messages(data_name, conv, around_window, s_id, desc_speaker_data):
    new_conv = []
    for i,sent in enumerate(conv['sentences']):
        new_sent_gender = conv['genders'][i]
        sent_name = get_speaker_name(s_id,new_sent_gender, data_name)
        new_sent =  f'{sent_name}: {sent}'
        new_conv.append(new_sent)
    conv_str = "\n".join(new_conv)
    
    flatten_conv = flatten_conversation_mixed_by_surrounding(conv['sentences'], around_window, s_id, conv['genders'], data_name)
    
    all_desc = list(set([e.replace("\n", "") for e in desc_speaker_data[s_id]]))
    all_desc.sort()
    all_desc = [". ".join(e.split(". ")[:5]) + "." for e in all_desc] # get first 5 sentences about speaker characteristic
    desc_str = "\n".join(all_desc)
    samples = []
    for i, sent in enumerate(new_conv):
        system_msg = f'### You are an expert at analyzing the emotion of utterances among speakers in a conversation.'
        speaker_name = get_speaker_name(s_id, conv["genders"][i], data_name)
        
        desc_msg = f'\n### Given the characteristic of these speakers: \n{desc_str}'
        
        conv_str = "\n".join(flatten_conv[i])
        local_context_msg = f"\n### Given the following conversation as a context \n{conv_str}"
        
        q_msg =  f'Based on above conversation and characteristic of the speakers, which emotional label of {speaker_name} in the utterance \"{conv["sentences"][i]}\".'
        label_msg = get_label_map(data_name)[conv['labels'][i]]
        
        samples.append({
            "messages":  [
                {'role': "system", 'content': system_msg + desc_msg + local_context_msg},
                {'role': "user", 'content': q_msg},
                {'role': "assistant", 'content': label_msg},
            ]
        })
        
    return samples 
 
def gen_spdescV2_prompting_messages(data_name, conv, around_window, s_id, desc_speaker_data, first_predictions=None):
    new_conv = []
    for i,sent in enumerate(conv['sentences']):
        new_sent_gender = conv['genders'][i]
        sent_name = get_speaker_name(s_id,new_sent_gender, data_name)
        new_sent =  f'{sent_name}: {sent}'
        new_conv.append(new_sent)
    conv_str = "\n".join(new_conv)
    
    flatten_conv = flatten_conversation_mixed_by_surrounding(conv['sentences'], around_window, s_id, conv['genders'], data_name, first_predictions)
    
    samples = []
    for i, sent in enumerate(new_conv):
        system_msg = f'### You are an expert at analyzing the emotion of utterances among speakers in a conversation.'
        speaker_name = get_speaker_name(s_id, conv["genders"][i], data_name)
        
        desc_str = desc_speaker_data[s_id][i].replace("\n", " ")



        desc_msg = f'\n### Given the characteristic of this speaker, {speaker_name}: \n{desc_str}'
        
        conv_str = "\n".join(flatten_conv[i])
        local_context_msg = f"\n### Given the following conversation as a context \n{conv_str}"
        
        q_msg =  f'Based on above conversation and characteristic of the speakers, which emotional label of {speaker_name} in the utterance \"{conv["sentences"][i]}\".'
        label_msg = get_label_map(data_name)[conv['labels'][i]]
        
        samples.append({
            "messages":  [
                {'role': "system", 'content': system_msg + desc_msg + local_context_msg},
                {'role': "user", 'content': q_msg},
                {'role': "assistant", 'content': label_msg},
            ]
        })
        
    return samples 

def gen_spdesc3sent_prompting_messages(data_name, conv, around_window, s_id, desc_speaker_data, first_predictions=None):
    new_conv = []
    for i,sent in enumerate(conv['sentences']):
        new_sent_gender = conv['genders'][i]
        sent_name = get_speaker_name(s_id,new_sent_gender, data_name)
        new_sent =  f'{sent_name}: {sent}'
        new_conv.append(new_sent)
    conv_str = "\n".join(new_conv)
    
    flatten_conv = flatten_conversation_mixed_by_surrounding(conv['sentences'], around_window, s_id, conv['genders'], data_name, first_predictions)
    
    samples = []
    clean_desc = {}
    for conv_id,conv_desc in desc_speaker_data.items():
        clean_desc_conv = []
        for j in range(len(conv_desc)):
            start_index = 0
            end_index = len(conv_desc[j])
            if "Note: only 3 sentences" in conv_desc[j]:
                start_index = conv_desc[j].find('Note: only 3 sentences') + len('Note: only 3 sentences') +1  
            if 'assistant\n\n' in conv_desc[j]:
                end_index = conv_desc[j].find('assistant\n\n')

            new_des = conv_desc[j][start_index: end_index]
            if "Given this conversation b" in new_des:
                print("fff : check new des of  conv_id=", conv_id)
                print("fff : new_des=", new_des)
            clean_desc_conv.append(new_des.replace("\n", "").strip())
        clean_desc[conv_id] = clean_desc_conv
    desc_speaker_data.update(clean_desc)
        
    for i, sent in enumerate(new_conv):
        system_msg = f'### You are an expert at analyzing the emotion of utterances among speakers in a conversation.'
        speaker_name = get_speaker_name(s_id, conv["genders"][i], data_name)
        
        desc_str = desc_speaker_data[s_id][i].replace("\n", " ")



        desc_msg = f'\n### Given the characteristic of this speaker, {speaker_name}: \n{desc_str}'
        
        conv_str = "\n".join(flatten_conv[i])
        local_context_msg = f"\n### Given the following conversation as a context \n{conv_str}"
        
        q_msg =  f'Based on above conversation and characteristic of the speakers, which emotional label of {speaker_name} in the utterance \"{conv["sentences"][i]}\".'
        label_msg = get_label_map(data_name)[conv['labels'][i]]
        
        samples.append({
            "messages":  [
                {'role': "system", 'content': system_msg + desc_msg + local_context_msg},
                {'role': "user", 'content': q_msg},
                {'role': "assistant", 'content': label_msg},
            ]
        })
        
    return samples 
 
 
def gen_spdescTrans_prompting_messages(data_name, conv, around_window, s_id, desc_speaker_data, first_predictions=None, **kwargs):
    new_conv = []
    for i,sent in enumerate(conv['sentences']):
        new_sent_gender = conv['genders'][i]
        sent_name = get_speaker_name(s_id,new_sent_gender, data_name)
        new_sent =  f'{sent_name}: {sent}'
        new_conv.append(new_sent)
    conv_str = "\n".join(new_conv)
    
    flatten_conv = flatten_conversation_mixed_by_surrounding(conv['sentences'], around_window, s_id, conv['genders'], data_name, first_predictions)
    
    samples = []
    clean_desc = {}
    for conv_id,conv_desc in desc_speaker_data.items():
        clean_desc_conv = []
        for j in range(len(conv_desc)):
            start_index = 0
            end_index = len(conv_desc[j])
            matching_term = '(Note: provide an answer within 250 words) Answer: '
            if matching_term in conv_desc[j]:
                start_index = conv_desc[j].find(matching_term) + len(matching_term)  

            new_des = conv_desc[j][start_index: end_index]
            clean_desc_conv.append(new_des.replace("\n", "").strip())
        clean_desc[conv_id] = clean_desc_conv
    desc_speaker_data.update(clean_desc)
    
    for i, sent in enumerate(new_conv):
        system_msg = f'### You are an expert at analyzing the emotion of utterances among speakers in a conversation.'
        speaker_name = get_speaker_name(s_id, conv["genders"][i], data_name)
        
        desc_str = desc_speaker_data[s_id][i].replace("\n", " ")
        desc_msg = f'\n### Given the characteristic of this speaker, {speaker_name}: \n{desc_str}'
        
        conv_str = "\n".join(flatten_conv[i])
        local_context_msg = f"\n### Given the following conversation as a context \n{conv_str}"
        
        q_msg =  f'Based on above conversation and characteristic of the speakers, which emotional label of {speaker_name} in the utterance \"{conv["sentences"][i]}\".'
        label_msg = get_label_map(data_name)[conv['labels'][i]]
        
        samples.append({
            "messages":  [
                {'role': "system", 'content': system_msg + local_context_msg + desc_msg },
                {'role': "user", 'content': q_msg},
                {'role': "assistant", 'content': label_msg},
            ]
        })
        
    return samples 
 
 
     
def gen_fewshot_similar_default_prompting_messages_withpredefinedlabel(*args, **kwargs):
    data_name = args[0]
    msg_data = gen_fewshot_similar_default_prompting_messages(*args, **kwargs)
    label_set_str = "["+ ", ".join(get_label_map(data_name) ) + "]"
    for e in msg_data:
        e['messages'][0]['content'] = e['messages'][0]['content'].replace('### You are an expert at analyzing the emotion of utterances among speakers in a conversation.',
                                                    f'### You are an expert at analyzing the emotion of utterances among speakers in a conversation. You need to predict the emotional label from emotional label set {label_set_str}.')
        e['messages'][3]['content'] = e['messages'][3]['content'].replace('### You are an expert at analyzing the emotion of utterances among speakers in a conversation.',
                                                    f'### You are an expert at analyzing the emotion of utterances among speakers in a conversation. You need to predict the emotional label from emotional label set {label_set_str}.')
    return msg_data
    
def compute_similarity_conversaion(all_conv_data,around_window,data_name, compared_conv_vectors, prompting_type, desc_speaker_data):
    from sentence_transformers import SentenceTransformer
    # XUE: step 1 
    # converse conversation to strings 
    # consider this functino with giant around_window: flatten_conversation_mixed_by_surrounding(..... , around_window=5, ...)
    # converse all string to vectors by sentence-bert: all_conv_vectors
    model = SentenceTransformer("all-MiniLM-L6-v2")

    all_conv_vectors = {} # {str(conv_id) => Tensor}
    for conv_index, conv in all_conv_data.items():
        flatten_conv = flatten_conversation_mixed_by_surrounding(conv['sentences'], around_window, conv_index, conv['genders'], data_name)
        window_str = ["\n".join(e) for e in flatten_conv]
        window_embeddings = model.encode(window_str)
        all_conv_vectors[conv_index] = window_embeddings
    
    if prompting_type in ['fewshot-similar-window+person-default', 'fewshot-similar-window+person3sent-default', 'fewshot-similar-traceerc']:
        for conv_index, conv in all_conv_data.items():
            spdesc_str = [spdesc_of_utterance.replace("\n", " ") for spdesc_of_utterance in desc_speaker_data[conv_index]]
            spdesc_embeddings = model.encode(spdesc_str)
            all_conv_vectors[conv_index] = np.concatenate([all_conv_vectors[conv_index], spdesc_embeddings], axis=1)
 
    if compared_conv_vectors is None:
        compared_conv_vectors = all_conv_vectors

    # compute the similarity score: size = [N_utterance x N_utterance]
    # compute the similarity beween 2 window id = conv_id + u_id. 
    similarity_scores = {} # {(str(conv1_id), str(conv2_id)) => Tensor[L-conv1, L-conv2]}
    for query_conv_index,  query_window_vectors in tqdm(all_conv_vectors.items()):
        for compared_conv_index, compared_window_vectors in compared_conv_vectors.items():
            if (query_conv_index, compared_conv_index) in similarity_scores: 
                continue
            if query_conv_index != compared_conv_index:
                _tmp = model.similarity(query_window_vectors, compared_window_vectors)
                similarity_scores[(query_conv_index, compared_conv_index)] = _tmp
                similarity_scores[(compared_conv_index, query_conv_index)] = _tmp.transpose(0,1)  
        
    # the result should be sorted from most close to the less   
    topk_sim = 1
    flatten_window_ids = {}
    for query_conv_index,  query_window_vectors in tqdm(all_conv_vectors.items()):
        for query_window_i in range(query_window_vectors.shape[0]):
            flatten_window_ids[(query_conv_index, query_window_i)] = []
            
            for compared_conv_index, compared_window_vectors in compared_conv_vectors.items():
                if compared_conv_index == query_conv_index:
                    continue
                for compared_window_i in range(compared_window_vectors.shape[0]):
                    flatten_window_ids[(query_conv_index, query_window_i)].append([(compared_conv_index, compared_window_i), 
                                                                                    similarity_scores[(query_conv_index, compared_conv_index)][query_window_i, compared_window_i]
                                                                                    ])

            # flatten_window_ids[(query_conv_index, query_window_i)].sort(key=lambda x: x[1], reverse=True)
            # flatten_window_ids[(query_conv_index, query_window_i)] = flatten_window_ids[(query_conv_index, query_window_i)][:topk_sim]
            all_values = [v[1] for v in flatten_window_ids[(query_conv_index, query_window_i)]]
            max_idx = all_values.index( max(all_values))
            flatten_window_ids[(query_conv_index, query_window_i)] = [flatten_window_ids[(query_conv_index, query_window_i)][max_idx]]

    
    return flatten_window_ids, all_conv_vectors

def gen_fewshot_similar_default_prompting_messages(data_name, conv, around_window, s_id, desc_speaker_data, first_predictions=None, **kwargs):
    window_similarity_scores = kwargs.get('conv_similarity_scores')
    train_window_str = kwargs.get('train_window_str')
    org_full_data = kwargs.get('train_data')
    
    new_conv = []
    samples = []
    for i,sent in enumerate(conv['sentences']):
        new_sent_gender = conv['genders'][i]
        sent_name = get_speaker_name(s_id,new_sent_gender, data_name)
        new_sent =  f'{sent_name}: {sent}'
        new_conv.append(new_sent)
    conv_str = "\n".join(new_conv)
    
    flatten_conv = flatten_conversation_mixed_by_surrounding(conv['sentences'], around_window, s_id, conv['genders'], data_name, first_predictions)
 

    for i, sent in enumerate(new_conv):
        # 
        # XUE: step 2
        # soft prompting 
        # get similarity conversaion from `conv_similarity_scores`
        (similar_conv_id, similar_window_idx) = window_similarity_scores[(s_id, i)][0][0]
        similar_window_str = train_window_str[similar_conv_id][similar_window_idx]
        similar_speaker_name = get_speaker_name(similar_conv_id, org_full_data[similar_conv_id]["genders"][similar_window_idx], data_name)
        similar_label_msg = get_label_map(data_name)[org_full_data[similar_conv_id]['labels'][similar_window_idx]]
        similar_local_context_msg = f"\n### Given the following conversation as a context \n{similar_window_str}"
        similar_q_msg =  f'Based on above conversation and characteristic of the speakers, which emotional label of {similar_speaker_name} in the utterance \"{org_full_data[similar_conv_id]["sentences"][similar_window_idx]}\".'
 
    
        system_msg = f'### You are an expert at analyzing the emotion of utterances among speakers in a conversation.'
        speaker_name = get_speaker_name(s_id, conv["genders"][i], data_name)

        conv_str = "\n".join(flatten_conv[i])
        local_context_msg = f"\n### Given the following conversation as a context \n{conv_str}"
        
        q_msg =  f'Based on above conversation and characteristic of the speakers, which emotional label of {speaker_name} in the utterance \"{conv["sentences"][i]}\".'
        label_msg = get_label_map(data_name)[conv['labels'][i]]
        
        samples.append({
            "messages":   [
                {'role': "system", 'content': system_msg + similar_local_context_msg},
                {'role': "user", 'content': similar_q_msg},
                {'role': "assistant", 'content': similar_label_msg},
            ] + [
                {'role': "system", 'content': system_msg + local_context_msg},
                {'role': "user", 'content': q_msg},
                {'role': "assistant", 'content': label_msg},
            ]
        })
    return samples

def gen_fewshot_traceerc_messages(data_name, conv, around_window, s_id, desc_speaker_data, first_predictions=None, **kwargs):
    window_similarity_scores = kwargs.get('conv_similarity_scores')
    train_window_str = kwargs.get('train_window_str')
    org_full_data = kwargs.get('train_data')
    
    new_conv = []
    samples = []
    for i,sent in enumerate(conv['sentences']):
        new_sent_gender = conv['genders'][i]
        sent_name = get_speaker_name(s_id,new_sent_gender, data_name)
        new_sent =  f'{sent_name}: {sent}'
        new_conv.append(new_sent)
    conv_str = "\n".join(new_conv)
    
    flatten_conv = flatten_conversation_mixed_by_surrounding(conv['sentences'], around_window, s_id, conv['genders'], data_name, first_predictions)
 

    for i, sent in enumerate(new_conv):
        # 
        # XUE: step 2
        # soft prompting 
        # get similarity conversaion from `conv_similarity_scores`
        (similar_conv_id, similar_window_idx) = window_similarity_scores[(s_id, i)][0][0]
        similar_window_str = train_window_str[similar_conv_id][similar_window_idx]
        similar_speaker_name = get_speaker_name(similar_conv_id, org_full_data[similar_conv_id]["genders"][similar_window_idx], data_name)
        similar_label_msg = get_label_map(data_name)[org_full_data[similar_conv_id]['labels'][similar_window_idx]]
        similar_local_context_msg = f"\n### Given the following conversation as a context \n{similar_window_str}"
        sim_desc_str = desc_speaker_data[similar_conv_id][similar_window_idx].replace("\n", " ")
        sim_desc_msg = f'\n### Given the characteristic of this speaker, {similar_speaker_name}: \n{sim_desc_str}'
        similar_q_msg =  f'Based on above conversation and characteristic of the speakers, which emotional label of {similar_speaker_name} in the utterance \"{org_full_data[similar_conv_id]["sentences"][similar_window_idx]}\".'
 
    
        system_msg = f'### You are an expert at analyzing the emotion of utterances among speakers in a conversation.'
        speaker_name = get_speaker_name(s_id, conv["genders"][i], data_name)

        conv_str = "\n".join(flatten_conv[i])
        local_context_msg = f"\n### Given the following conversation as a context \n{conv_str}"
        desc_str = desc_speaker_data[s_id][i].replace("\n", " ")
        desc_msg = f'\n### Given the characteristic of this speaker, {speaker_name}: \n{desc_str}'
        
        q_msg =  f'Based on above conversation and characteristic of the speakers, which emotional label of {speaker_name} in the utterance \"{conv["sentences"][i]}\".'
        label_msg = get_label_map(data_name)[conv['labels'][i]]
        
        samples.append({
            "messages":   [
                # {'role': "system", 'content': system_msg  + sim_desc_msg + similar_local_context_msg},
                {'role': "system", 'content': system_msg + similar_local_context_msg},
                {'role': "user", 'content': similar_q_msg},
                {'role': "assistant", 'content': similar_label_msg},
            ] + [
                # {'role': "system", 'content': system_msg + desc_msg + local_context_msg },
                {'role': "system", 'content': system_msg  + local_context_msg },
                {'role': "user", 'content': q_msg},
                {'role': "assistant", 'content': label_msg},
            ]
        })
    return samples

def process(paths_folder_preprocessed_data, args):
    
    compared_conv_vectors = None
    process_kwargs = {}
    for path_folder_preprocessed_data in paths_folder_preprocessed_data:
        
        d_type = 'train' if '.train.' in path_folder_preprocessed_data else \
                'valid' if '.valid.' in path_folder_preprocessed_data else \
                'test' if '.test.' in path_folder_preprocessed_data else None  
        
        folder_data = args.data_folder
        around_window = args.window
        data_name = args.data_name
        path_data_out = path_folder_preprocessed_data
        prompting_type = args.prompting_type
        extract_prompting_llm_id = args.extract_prompting_llm_id 
        
        raw_data = f'{folder_data}/{data_name}.{d_type}.json'
        org_data = json.load(open(raw_data)) # ; org_data = dict([(k,v) for k,v in org_data.items()][:10])
        
        new_format = []

        # prompting process function 
        process_function_map = {
            "default": gen_default_prompting_messages,
            "spdescV2": gen_spdescV2_prompting_messages,
            "spdescTrans":gen_spdescTrans_prompting_messages,
            "spdesc3sent": gen_spdesc3sent_prompting_messages,
            "fewshot-similar-default":gen_fewshot_similar_default_prompting_messages,
            "fewshot-similar-window+person3sent-default":gen_fewshot_similar_default_prompting_messages,
            "fewshot-similar-window+person-default":gen_fewshot_similar_default_prompting_messages,
            "fewshot-similar-default-withpredefinedlabel": gen_fewshot_similar_default_prompting_messages_withpredefinedlabel,
            "fewshot-similar-traceerc":gen_fewshot_traceerc_messages,
        }

        map_prompting_type_to_spdesc_data = {
            'fewshot-similar-window+person-default': 'spdescV2',
            'fewshot-similar-window+person3sent-default': 'spdesc3sent',
            'fewshot-similar-traceerc': 'spdesc3sent',
        }
        
        # if use speaker description -> load raw data and preprocess
        if prompting_type not in ["default" , "intra", "fewshot_default" , "fewshot-similar-default", "e-suggestion-default", "fewshot-similar-default-withpredefinedlabel", "hardshot-default-withpredefinedlabel"]:
            spdesc_data_type = map_prompting_type_to_spdesc_data[prompting_type] if prompting_type in map_prompting_type_to_spdesc_data else prompting_type
            desc_speaker_data = json.load(open(f'{folder_data}/spdesc/{data_name}.{d_type}_{spdesc_data_type}_{extract_prompting_llm_id}.json'))
            print(f'{folder_data}/spdesc/{data_name}.{d_type}_{spdesc_data_type}_{extract_prompting_llm_id}.json')
            if d_type != 'train':
                # alway append train data of speaker description 
                desc_speaker_data.update(json.load(open(f'{folder_data}/spdesc/{data_name}.train_{spdesc_data_type}_{extract_prompting_llm_id}.json')))
                
            processed_desc_speaker_data = {}
            if desc_speaker_data is not None and "spdesc" in prompting_type:
                for s_id, desc_all_conv in desc_speaker_data.items():
                    processed_desc_speaker_data[s_id] = [preprocess_desc_speaker(spdesc) for spdesc in desc_all_conv]
                desc_speaker_data = processed_desc_speaker_data   
        else:
            desc_speaker_data = None
            
        # path data out 
        path_processed_data = raw_data.replace(".json", f".0shot_w{around_window}_{prompting_type}.jsonl") if path_data_out is None else path_data_out
        
        
        process_func = process_function_map.get(prompting_type, process_function_map['default'])
        print(f"- process prompting by {process_func.__name__}")
        
        # XUE: step 1 
        # compute conversation similarity: dict{conversation_id => [conversation ids]}
        if 'fewshot-similar' in prompting_type: 
            conv_similarity_scores, tmp_window_vectors = compute_similarity_conversaion(org_data,around_window,data_name, compared_conv_vectors, prompting_type, desc_speaker_data) 
            process_kwargs['conv_similarity_scores'] = conv_similarity_scores
            
            # computing all train window str one time for prompting 
            if d_type == 'train':
                compared_conv_vectors = tmp_window_vectors
                process_kwargs['train_data'] = org_data
                process_kwargs['train_window_str'] = {}
                for conv_index, conv in org_data.items(): 
                    flatten_conv = flatten_conversation_mixed_by_surrounding(conv['sentences'], around_window, conv_index, conv['genders'], data_name)
                    window_str = ["\n".join(e) for e in flatten_conv]
                    process_kwargs['train_window_str'][conv_index] = window_str
        # ++++++++++++

        all_first_prediction = None
        all_gold_ec = None
        if args.path_emotional_first_prediction is not None:
            path_first_preds = glob.glob(f"{args.path_emotional_first_prediction}/result_{d_type}_step-*.json")
            if not args.do_train and d_type=='train' and len(path_first_preds) == 0:
                print(f"- Can not find {args.path_emotional_first_prediction}/result_{d_type}_step-*.json")
            else:
                path_first_pred = path_first_preds[0]
                all_first_prediction = [e[0] for e in json.load(open(path_first_pred))['detail_pred']]
                if len(json.load(open(path_first_pred))['detail_pred'][0]) == 4:
                    print("- use cleaned first prediction. Element [4]")
                    all_first_prediction = [e[3] for e in json.load(open(path_first_pred))['detail_pred']]
                    
                if args.use_gold_ec:
                    all_gold_ec = [e[1] for e in json.load(open(path_first_pred))['detail_pred']] 
        
        def _process_gen_data(all_first_prediction_, new_format_):
            base_idx = 0
            label_set_str = "["+ ", ".join(get_label_map(data_name) ) + "]"
            for s_id, conv in org_data.items(): 
                if all_first_prediction_ is not None:
                    process_kwargs['first_predictions'] =  all_first_prediction_[base_idx: base_idx+len(conv['sentences'])]
                    base_idx += len(conv['sentences'])
                    
                process_args = [data_name, conv, around_window, s_id, desc_speaker_data]
                samples = process_func(*process_args, **process_kwargs)
                
                # add predefined labels in prompting 
                if args.predefined_label_in_prompt:
                    for utterance_sample in samples:
                        for _msg_info in utterance_sample["messages"]:
                            _msg_info['content'] = _msg_info['content'].replace('### You are an expert at analyzing the emotion of utterances among speakers in a conversation.',
                                                                    f'### You are an expert at analyzing the emotion of utterances among speakers in a conversation. You need to predict the emotional label from emotional label set {label_set_str}. Select an emotional label and provide only that label, without any explanation.')

                new_format_ = new_format_ + samples
            return new_format_
                
        new_format = _process_gen_data(all_first_prediction, new_format)
        
        if args.not_train_with_pred_ec and d_type=='train' and args.do_train:
            # for valid , test, or   train with args.not_train_with_pred_ec == true 
            new_format = [] 
            
        if args.use_gold_ec and d_type=='train' and args.do_train:
            new_format = _process_gen_data(all_gold_ec, new_format)
            
        with open(f'{path_processed_data}', 'wt') as f:
            new_format = [json.dumps(e) for e in new_format]
            f.write("\n".join(new_format))
 