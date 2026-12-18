---
name: review-change
description: Review a proposed change for correctness and missing tests.
---

Read the supplied diff and explain the intended behavior in one sentence.

1. Look for an input that would produce a wrong result or lose data.
2. Cite the affected file and the smallest example that shows the problem.
3. Suggest a regression test with an expected outcome.

If the diff is incomplete, say which part you need. Distinguish observed failures
from possible risks. Never claim to have run a test you have only read.
