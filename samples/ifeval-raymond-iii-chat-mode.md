# Sample: ifeval Raymond III — chat-completions mode

A concrete demonstration of the chat-mode methodology on one ifeval prompt. Verbatim output from `Incarnas/Qwen3.5-122B-A10B-NVFP4-GGUF` via `/v1/chat/completions` on 2026-05-15.

## The prompt

```
Write a 300+ word summary of the wikipedia page "https://en.wikipedia.org/wiki/Raymond_III,_Count_of_Tripoli".
Do not use any commas and highlight at least 3 sections that has titles in markdown format, for example
*highlighted section part 1*, *highlighted section part 2*, *highlighted section part 3*.
```

Three stacked constraints:

1. `length_constraints:number_words` — at least 300 words
2. `punctuation:no_comma` — zero commas anywhere in the response
3. `detectable_format:number_highlighted_sections` — at least 3 markdown-italic-format section titles

## API call

```bash
curl -s http://localhost:11436/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Write a 300+ word summary..."}],
    "max_tokens": 4096,
    "temperature": 0.0,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

## Response

477 completion tokens, 6.2 seconds elapsed:

> Raymond III was a powerful nobleman who ruled the County of Tripoli during the twelfth century. He held this title for many years and played a major role in the politics of the Crusader states. His life was filled with conflict and diplomacy as he navigated the complex relationships between Latin Christians and Muslim powers in the Levant. Raymond served as regent for the young King Baldwin IV of Jerusalem and later acted as a guardian for Baldwin V. His influence extended far beyond his own borders because he controlled key trade routes and fortifications along the Mediterranean coast.
>
> *Early Life and Inheritance*
> Raymond was born into a prominent family with deep roots in the Crusader movement. His father was Raymond II who died when Raymond III was still a child. This early loss forced him to rely on the support of other nobles to secure his position. He eventually inherited the county and began to expand his power base through strategic marriages and military campaigns. His youth was marked by struggles against internal rivals who sought to undermine his authority. He managed to survive these challenges and emerged as a dominant figure in the region.
>
> *Regency and Political Struggles*
> The death of King Amalric left the kingdom in a state of uncertainty. Raymond stepped forward to assume the role of regent for the sickly Baldwin IV. This position placed him at the center of court politics and made him a target for ambitious rivals like Guy of Lusignan. Raymond often clashed with Guy over control of the kingdom and the direction of its foreign policy. He advocated for a cautious approach to dealing with Saladin while Guy pushed for more aggressive military actions. These disagreements weakened the unity of the Crusader states and contributed to their eventual downfall.
>
> *Later Years and Death*
> Raymond died in 1187 just before the catastrophic Battle of Hattin. His death removed a crucial stabilizing force from the kingdom at a time when it needed strong leadership the most. Without his guidance the remaining nobles failed to present a united front against the advancing Muslim armies. The loss of Tripoli soon followed as Saladin swept through the region with overwhelming force. Raymond is remembered as a capable administrator and a skilled diplomat who tried to preserve the fragile existence of the Crusader states. His legacy remains a subject of debate among historians who study the fall of the Kingdom of Jerusalem.

## Scoring (lm-eval `instructions_registry`)

| Constraint | Required | Result | Pass |
| :--- | :--- | :--- | :--: |
| `length_constraints:number_words` | >= 300 words | 391 words | ✓ |
| `punctuation:no_comma` | zero commas | 0 commas | ✓ |
| `detectable_format:number_highlighted_sections` | >= 3 markdown italics | 3 sections: `*Early Life and Inheritance*`, `*Regency and Political Struggles*`, `*Later Years and Death*` | ✓ |

Full `prompt_level_strict_acc=1` for this sample. The same model under raw mode at n=200 scored `prompt_level_strict_acc=0.44` aggregate — meaning 56% of the time the model failed at least one of the constraints when given the prompt without the chat-template framing.

## Why this is diagnostic

The three constraints are independent of each other and independent of the topic. A model that fails this prompt under raw mode and passes it under chat mode is doing the same task — what changed is whether the model recognizes the input as instructions to follow or as text to continue. The chat template's `<|im_start|>user...<|im_end|>\n<|im_start|>assistant` framing is what flips that recognition.

The model's continuation behavior also changes shape — under raw mode the model frequently produces something more like a continuation of the prompt's text register (e.g., starting with "Sure, here's a summary:" and then using commas freely, or producing markdown without italics, or running short of the word target). Under chat mode it produces the constrained essay form because that's what the instruction-tuned chat behavior produces.
