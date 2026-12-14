# Our own prompts, not the paper's. The paper's stay untouched in prompts.py.
from flex.prompts import _CONTEXT

# The paper's Mask prompt says to keep only features about the object the person named.
# That undoes Generalize: "don't burn yourself on the stove" names the stove, so
# "heat source" (stove and kettle) gets dropped. This version judges the feature by
# the intent from the Generalize step instead.
MASK_INTENT = _CONTEXT + """
The following is an addendum to the original instruction after the agent asked for clarification about the task. addendum = {correction}

The intent behind the addendum is: {intent}

The current available features are: {features}
We are evaluating whether {feature} is part of the minimal set of features needed for the agent to compute its reward given that it has NO access to the instruction, corrections, or addendum text -- only to the feature values. Please return either a 1 or 0 for the following feature: feature = {feature}, where 1 means that the agent uses this feature to calculate its reward and 0 means that the agent does not need this feature when calculating its reward.
Judge the feature by the intent, not only by the exact words of the addendum. A feature that covers every object the intent is about is needed, even if the addendum named only one of those objects. A feature is not needed if it is about objects the intent does not care about, or if another available feature already gives the same information.
Please reason step by step. Provide your answer as ONLY a single integer. Do not include any surrounding explanation or text."""
