
import csv
rows = list(csv.reader(open('external_kdhr/data_prescript_1195.csv', encoding='utf-8')))
print(len(rows), rows[0][:200], len(rows[0]))
print(rows[1][:200], len(rows[1]))
print(rows[-1][:200])
print(rows[:3])
