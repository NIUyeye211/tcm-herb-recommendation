"""提交文件校验：检查 submission.csv 是否满足平台要求。

运行：python verify.py [--submission submission.csv]
"""
import argparse
import csv
import json
from pathlib import Path

from data_utils import load_dataset

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description='校验提交文件')
    parser.add_argument('--submission', type=Path, default=ROOT / 'submission.csv')
    args = parser.parse_args()

    data = load_dataset()
    test_ids = data['test_ids']
    n_items = len(data['herbs'])

    with args.submission.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        assert header == ['user_id', 'item_ids'], '表头应为 user_id,item_ids，实际为 %s' % header
        rows = list(reader)

    problems = []
    seen = []
    for line_no, row in enumerate(rows, start=2):
        if len(row) != 2:
            problems.append('第 %d 行列数不是 2' % line_no)
            continue
        uid_text, items_text = row
        if not uid_text.isdigit():
            problems.append('第 %d 行 user_id 非法：%s' % (line_no, uid_text))
            continue
        uid = int(uid_text)
        seen.append(uid)
        try:
            items = json.loads(items_text)
        except json.JSONDecodeError:
            problems.append('第 %d 行 item_ids 不是合法 JSON：%s' % (line_no, items_text))
            continue
        if not isinstance(items, list) or len(items) != 5:
            problems.append('第 %d 行必须恰好推荐 5 个中药' % line_no)
            continue
        if len(set(items)) != 5:
            problems.append('第 %d 行存在重复中药' % line_no)
        for item in items:
            if not isinstance(item, int) or not 0 <= item < n_items:
                problems.append('第 %d 行存在非法中药 ID：%s' % (line_no, item))

    if len(seen) != len(set(seen)):
        problems.append('存在重复的 user_id')
    if set(seen) != set(test_ids):
        missing = sorted(set(test_ids) - set(seen))[:5]
        extra = sorted(set(seen) - set(test_ids))[:5]
        problems.append('user_id 集合与 test.csv 不一致（缺少示例 %s，多余示例 %s）' % (missing, extra))

    if problems:
        print('校验未通过，共 %d 个问题：' % len(problems))
        for problem in problems[:20]:
            print('  -', problem)
        raise SystemExit(1)

    print('校验通过：%d 条记录，每条 5 个不同合法中药 ID，覆盖 test.csv 全部记录。' % len(rows))
    print('文件：%s' % args.submission)


if __name__ == '__main__':
    main()
