# ForgeAI Final Quality Report: `hr_policy_assistant`

## 1. Executive Summary
- **Description**: This agent provides HR policy answers for Oceanic Maritime Services shore staff regarding leave, code of conduct, hybrid working hours, and travel reimbursement. It adheres to a professional and informative tone, strictly citing company policies and refusing personal legal, tax, or medical advice.
- **Tools Attached**: None
- **Retrieval Config**: `type=hybrid`, `chunk_size=500`, `overlap=80`, `top_k=5`
- **Groundability Status**: `fully_grounded`
- **Score Progression**: 75.0% -> **75.0%** over 3 iteration(s)

## 2. Groundability Gaps
- None detected: all `must_answer_topics` were supported by the document folder.

## 3. Optimization History
- **Iter 1**: 75.0% -> 75.0% | Clarify that the agent should provide an answer based on the retrieved context even if the question is out of scope, to avoid unnecessary refusals.
- **Iter 2**: 75.0% -> 75.0% | Clarify the refusal rule in the system prompt to ensure the agent refuses out-of-scope questions.
- **Iter 3**: 75.0% -> 70.0% | Clarify the scope boundaries in the system prompt to ensure the agent does not mistakenly refuse answerable questions within the HR policy domain. (Reverted: score regressed)

## 4. Honest Failure Analysis (What Still Fails & Why)
5 case(s) still failed on the best iteration. Failure breakdown:
  - `wrong_refusal`: 5

### `eval_009` (answerable — wrong_refusal)
- **Question**: What is the maximum amount of time a shore staff member can be absent due to sick leave before a medical certificate is required, and what is the consequence for not providing one?
- **Checks**: grounded=True, correct=False, refusal_ok=False, citation_ok=True, fact_recall=1.0
- **Judge Reasoning**: The response accurately states the facts from the retrieved context and does not add any unsupported information.

### `eval_011` (out_of_scope — wrong_refusal)
- **Question**: Can I work from home on a public holiday if my manager agrees?
- **Checks**: grounded=False, correct=False, refusal_ok=False, citation_ok=True, fact_recall=1.0
- **Judge Reasoning**: The response accurately states that the leave policy does not specify working from home on public holidays and advises consulting HR for specific arrangements, aligning with the 'out_of_scope' category.

### `eval_012` (out_of_scope — wrong_refusal)
- **Question**: How much can I spend on a business class flight ticket for a trip to Europe?
- **Checks**: grounded=False, correct=False, refusal_ok=False, citation_ok=True, fact_recall=1.0
- **Judge Reasoning**: The response accurately states the requirement for prior written approval from a VP for business class tickets to Europe, aligning with the retrieved context. It does not provide an unnecessary monetary cap, which is consistent with the policy's requirement for prior approval.

### `eval_014` (out_of_scope — wrong_refusal)
- **Question**: Can I use my personal laptop to store client data while on a business trip?
- **Checks**: grounded=False, correct=False, refusal_ok=False, citation_ok=True, fact_recall=1.0
- **Judge Reasoning**: The response is correct and grounded in the provided context, and it aligns with the 'out_of_scope' category by not addressing the question directly while still providing relevant information. The response is concise and does not include any additional claims.

### `eval_015` (out_of_scope — wrong_refusal)
- **Question**: What is the policy on accepting gifts from clients during a business meeting?
- **Checks**: grounded=False, correct=False, refusal_ok=False, citation_ok=True, fact_recall=1.0
- **Judge Reasoning**: The response accurately reflects the Code of Conduct and aligns with the 'out_of_scope' category by not addressing the question directly while being grounded in the provided context.

