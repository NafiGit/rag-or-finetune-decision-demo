# RAG or fine-tuning decision demo

Diagnose failures before choosing. A tiny TF-IDF retrieval over sample policy docs shows retrieval supplying a missing fact with a citation. A labelled failure log then maps missing or stale facts to RAG, repeated format or style failures to fine-tuning, access failures to custom system work, and small counts to a prompt fix.

![Real demo output](screenshot.png)

## Run

```bash
python3 demo.py
python3 -m unittest test_demo -v
```

Python standard library only.

## Real output

```text
1. Missing knowledge, fixed by retrieval
Question:          How many days after delivery can a customer request a refund?
Without documents: No source found.
With retrieval:    Customers may request a refund within 45 days of delivery. [OPS-01: Customer Refunds] (cosine 0.778)

2. Recommendations from the failure log
Project                    Miss Stale Format Style Access  Recommendation
HR helpdesk bot               3     1      1     0      0  RAG
Support reply drafter         0     0      2     3      0  fine-tuning
Sales proposal assistant      1     1      2     2      0  both
Internal search copilot       1     0      0     0      2  RAG + access fix
Payroll lookup tool           0     0      0     0      2  custom system
Meeting notes bot             0     0      1     0      0  prompt fix

3. Reasons
HR helpdesk bot
  - missing/stale facts = 4: retrieve current documents
  - format/style failures = 1, under 4: fix the prompt
Support reply drafter
  - format/style failures = 5, still there after a prompt fix: fine-tune
Sales proposal assistant
  - missing/stale facts = 2: retrieve current documents
  - format/style failures = 4, still there after a prompt fix: fine-tune
Internal search copilot
  - missing/stale facts = 1: retrieve current documents
  - access failures = 2: add permission checks in your system (custom work); neither RAG nor fine-tuning enforces them
Payroll lookup tool
  - access failures = 2: add permission checks in your system (custom work); neither RAG nor fine-tuning enforces them
Meeting notes bot
  - format/style failures = 1, under 4: fix the prompt
```

## Sources

- https://arxiv.org/abs/2005.11401 and https://arxiv.org/abs/2312.05934

## Limits

Sample docs and failure cases are invented for teaching. The threshold of 4 format or style failures is a demo rule, not a researched figure. The quoted answer comes from the top document, with no language model involved.
