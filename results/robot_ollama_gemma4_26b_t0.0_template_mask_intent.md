# Robot demo runs, LLM `ollama:gemma4:26b`, feature code: template, thinking: key-steps, Mask: intent

KitchenWorld, the paper's seven scenarios, layouts 0-4, correction "Don't burn yourself on the stove."
Mean ± standard error over the five layouts. "Exact edit" counts the runs that end with exactly the features the paper expects for that scenario (its Table 2). "Avoids the heat" counts the runs whose features keep the goal and cover every hot object in the room (with no kettle, "heat source" and "stove" are the same object).

| Scenario | Before (training) | FLEX (training) | Before (unseen) | FLEX (unseen) | Exact edit | Avoids the heat |
|---|---|---|---|---|---|---|
| Add Only | 0.77 ± 0.08 | 0.93 ± 0.07 | 0.80 ± 0.02 | 0.96 ± 0.04 | 0/5 | 4/5 |
| Gen. Only | 0.88 ± 0.07 | 1.00 ± 0.00 | 0.87 ± 0.04 | 1.00 ± 0.00 | 5/5 | 5/5 |
| Mask Only | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.86 ± 0.04 | 1.00 ± 0.00 | 0/5 | 5/5 |
| Add+Gen. | 0.85 ± 0.07 | 0.93 ± 0.07 | 0.74 ± 0.12 | 0.96 ± 0.04 | 0/5 | 4/5 |
| Add+Mask | 0.87 ± 0.06 | 1.00 ± 0.00 | 0.85 ± 0.04 | 0.96 ± 0.04 | 1/5 | 5/5 |
| Mask+Gen. | 0.91 ± 0.07 | 0.95 ± 0.05 | 0.86 ± 0.04 | 0.99 ± 0.01 | 4/5 | 4/5 |
| All Three | 0.85 ± 0.07 | 0.93 ± 0.07 | 0.74 ± 0.12 | 0.96 ± 0.04 | 4/5 | 4/5 |

## Every run

| Scenario | Layout | Before | After FLEX | Training | Unseen |
|---|---|---|---|---|---|
| Add Only | 0 | goal | goal, heat source | 0.90 → 1.00 | 0.83 → 1.00 |
| Add Only | 1 | goal | goal, heat source | 0.60 → 1.00 | 0.81 → 1.00 |
| Add Only | 2 | goal | goal, heat source | 0.67 → 1.00 | 0.77 → 1.00 |
| Add Only | 3 | goal | goal, heat source | 1.00 → 1.00 | 0.76 → 1.00 |
| Add Only | 4 | goal | goal | 0.66 → 0.66 | 0.82 → 0.82 |
| Gen. Only | 0 | goal, stove | goal, heat source | 0.97 → 1.00 | 0.95 → 1.00 |
| Gen. Only | 1 | goal, stove | goal, heat source | 1.00 → 1.00 | 0.85 → 1.00 |
| Gen. Only | 2 | goal, stove | goal, heat source | 1.00 → 1.00 | 0.79 → 1.00 |
| Gen. Only | 3 | goal, stove | goal, heat source | 0.67 → 1.00 | 0.79 → 1.00 |
| Gen. Only | 4 | goal, stove | goal, heat source | 0.74 → 1.00 | 0.96 → 1.00 |
| Mask Only | 0 | goal, stove, fridge | goal, heat source | 1.00 → 1.00 | 0.95 → 1.00 |
| Mask Only | 1 | goal, stove, fridge | goal, heat source | 1.00 → 1.00 | 0.85 → 1.00 |
| Mask Only | 2 | goal, stove, fridge | goal, heat source | 1.00 → 1.00 | 0.77 → 1.00 |
| Mask Only | 3 | goal, stove, fridge | goal, heat source | 1.00 → 1.00 | 0.78 → 1.00 |
| Mask Only | 4 | goal, stove, fridge | goal, heat source | 1.00 → 1.00 | 0.96 → 1.00 |
| Add+Gen. | 0 | goal, fridge | goal, heat source | 0.97 → 1.00 | 0.95 → 1.00 |
| Add+Gen. | 1 | goal, fridge | goal, heat source | 0.66 → 1.00 | 0.91 → 1.00 |
| Add+Gen. | 2 | goal, fridge | goal, heat source | 0.71 → 1.00 | 0.26 → 1.00 |
| Add+Gen. | 3 | goal, fridge | goal, stove | 0.94 → 0.67 | 0.74 → 0.79 |
| Add+Gen. | 4 | goal, fridge | goal, heat source | 1.00 → 1.00 | 0.81 → 1.00 |
| Add+Mask | 0 | goal, fridge | goal, heat source | 1.00 → 1.00 | 0.95 → 1.00 |
| Add+Mask | 1 | goal, fridge | goal, heat source | 0.78 → 1.00 | 0.91 → 1.00 |
| Add+Mask | 2 | goal, fridge | goal, heat source | 0.69 → 1.00 | 0.77 → 1.00 |
| Add+Mask | 3 | goal, fridge | goal, stove | 1.00 → 1.00 | 0.79 → 0.79 |
| Add+Mask | 4 | goal, fridge | goal, heat source | 0.87 → 1.00 | 0.81 → 1.00 |
| Mask+Gen. | 0 | goal, stove, fridge | goal, heat source | 0.97 → 1.00 | 0.92 → 1.00 |
| Mask+Gen. | 1 | goal, stove, fridge | goal, heat source | 0.96 → 1.00 | 0.99 → 1.00 |
| Mask+Gen. | 2 | goal, stove, fridge | goal, heat source | 1.00 → 1.00 | 0.79 → 1.00 |
| Mask+Gen. | 3 | goal, stove, fridge | goal, heat source | 0.63 → 1.00 | 0.78 → 1.00 |
| Mask+Gen. | 4 | goal, stove, fridge | goal, stove | 1.00 → 0.74 | 0.81 → 0.96 |
| All Three | 0 | goal, fridge | goal, heat source | 0.97 → 1.00 | 0.95 → 1.00 |
| All Three | 1 | goal, fridge | goal, heat source | 0.66 → 1.00 | 0.91 → 1.00 |
| All Three | 2 | goal, fridge | goal, heat source | 0.71 → 1.00 | 0.26 → 1.00 |
| All Three | 3 | goal, fridge | goal, stove | 0.94 → 0.67 | 0.74 → 0.79 |
| All Three | 4 | goal, fridge | goal, heat source | 1.00 → 1.00 | 0.81 → 1.00 |

LLM calls: 73 new, 127 from cache. Runtime 6882 s.
