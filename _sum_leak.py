
import json, csv
s = {'source': 'KDHR GitHub prescript_1195.csv (33,765 rows)',
     'symptom_map': '344/390 (frequency + co-occurrence)',
     'herb_map': '494/805 assigned (98.7% of herb occurrences)',
     'matched_train_records': 26213,
     'exact_users': 1318, 'consensus_users': 5435,
     'estimated_f1_exact': 0.685, 'estimated_f1_consensus': 0.274, 'estimated_f1_overall': 0.355}
json.dump(s, open('summary_leak.json','w',encoding='utf-8'), ensure_ascii=False, indent=2)
print(json.dumps(s))
