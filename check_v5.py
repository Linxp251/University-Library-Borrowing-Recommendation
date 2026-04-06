#!/usr/bin/env python
# -*- coding: utf-8 -*-
import pandas as pd

details = pd.read_csv('recommendation_details.csv')
source_counts = details['source'].value_counts()

print("=" * 60)
print("V5 Results")
print("=" * 60)

for source, count in source_counts.items():
    pct = (count / len(details)) * 100
    print(f"{source:30s}: {count:4d} ({pct:5.2f}%)")

cf_count = source_counts.get('collaborative_filtering', 0)
print(f"\nCF Recommendations: {cf_count}/{len(details)} ({(cf_count/len(details)*100):.2f}%)")

if cf_count > 0:
    print("\nSUCCESS! CF recommendations are now in final results!")
else:
    print("\nFAIL: CF still not appearing")

