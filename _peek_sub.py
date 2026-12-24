
import csv, json, collections
rows = list(csv.DictReader(open('submission.csv', encoding='utf-8-sig')))
print('rows', len(rows))
print(rows[:3])
