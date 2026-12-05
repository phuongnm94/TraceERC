import json
import os, glob

from sklearn.metrics import f1_score

from reformat_data_ft_llm import get_label_map


if __name__=="__main__":
    wrong_path_files = []
    for file_path in glob.glob('./icl_results/*/result_*.json'):
        d_type = 'test' if 'result_test' in file_path else 'valid' if 'result_valid' in file_path else \
              'train' if 'result_train' in file_path else None
        
        data_name = None
        for _data_name_check in ['meld', 'iemocap', 'emorynlp']:
            data_name  = _data_name_check if _data_name_check in file_path else data_name
        label_map = get_label_map(data_name=data_name)
        
        if not os.path.exists(file_path):
            continue 
        try:
            result_data = json.load(open(file_path))
        except:
            wrong_path_files.append(file_path)
            continue
        
        all_preds, all_golds = [], []
        all_preds_org = []
        for i, e in enumerate(result_data['detail_pred']):
            pred, gold = e[0], e[1]
            pred_clean = pred.strip().split("\n")[0].split(" ")[0].split(",")[0].strip()
            all_preds_org.append(pred_clean)
            if pred_clean not in label_map:
                for e_gold in label_map:
                    if e_gold in pred_clean:
                        print(f'force: {pred_clean} => {e_gold}')
                        pred_clean = e_gold
                        break 
                if pred_clean not in label_map:
                    for e_gold in label_map:
                        if e_gold in pred.strip():
                            print(f'force: {pred_clean} => {e_gold}')
                            pred_clean = e_gold
                            break 
                if pred_clean not in label_map:
                    pred_clean = 'err' if data_name in ['meld', 'iemocap'] else 'Neutral' if data_name=='emorynlp' else None
                
            all_preds.append(pred_clean)
            all_golds.append(gold)
            if len(result_data['detail_pred'][i]) <= 3:
                result_data['detail_pred'][i].append(pred_clean)
            else:
                result_data['detail_pred'][i][3] = pred_clean
            
        f1_weighted = f1_score(
            all_golds,
            all_preds,
            average=f"weighted",
        ) 
        result_data['metrics'][f'{d_type}_weighted-f1'] = f1_weighted
        print(file_path)
        print(f1_weighted)
        print("all_preds_org", f1_score(
            all_golds,
            all_preds_org,
            average=f"weighted",
        ) )
        json.dump(result_data, open(file_path, 'wt'), indent=1)

    print("wrong_path_files:\n", wrong_path_files)