# Improvement Plan — Steps 1 to 5

This covers the next round of fixes for the Hybrid RAG Engine, in priority order, based on what the eval runs and CLI testing have surfaced so far.

---

## Step 1: Fix the verification bottleneck (highest priority)

**Problem:** Verification currently appears to make one LLM call per individual claim/citation pair. Answers with more citations take proportionally longer — 5 citations costs roughly 8 seconds, 12+ citations costs 25-36 seconds. This is your single largest latency cost by far, consistently dwarfing retrieval, fusion, reranking, and generation combined.

**Goal:** Reduce verification from many small sequential calls to one (or a small, fixed number of) batched calls per answer.

**Plan:**
- Instead of sending one claim and one citation to the verifier per call, collect all claim/citation pairs for a single generated answer first.
- Construct one verification prompt that includes the full list of claims paired with their respective cited source sentences, and ask the model to return a judgment for every pair in a single structured response (e.g. a list of pass/fail results, one per claim, in the same order they were provided).
- Parse that single structured response back into your existing per-claim verification format, so the rest of your pipeline (integrity score calculation, CLI display, eval harness) doesn't need to change.
- If the number of claims in a single answer gets very large (e.g. more than 20-25), consider a cap or a second batch rather than one enormous prompt, to avoid the judge model losing accuracy on a very long list.
- Test this specifically against your two known slow cases — the NPA provisioning question and the gold loan auction question — since those had the most citations and the worst latency. Confirm the total time drops substantially and that citation integrity scores stay consistent with what you got before (batching shouldn't change the verdicts, only how fast you get them).

**Success check:** A question with 12+ citations should complete verification in roughly the same time as one LLM call takes, not scale linearly with citation count.

---

## Step 2: Decide how to handle multi-source citations on a single claim

**Problem:** When the model cites two or more sources for a single claim, your verifier checks the claim against each cited source separately. If only one of the sources fully supports the exact wording, the claim gets marked "not supported" against the weaker source — even though the claim is accurate when the sources are considered together. This produced misleading "not supported" results on the gold loan auction answer, where the underlying content was correct.

**Goal:** Make citation verification behavior match what you actually want it to mean, and make it consistent.

**Plan — pick one of these two approaches:**

*Option A (recommended, simpler): Restrict citation to one source per claim.*
- Update the generation prompt so the model is instructed to cite only the single best-matching source for each individual claim, rather than stacking multiple citations on one claim.
- This keeps your existing verifier logic unchanged — each claim still gets checked against exactly one source, but now that's actually how the model is producing citations, so there's no ambiguity.
- Trade-off: slightly less "richness" in citation display, but much cleaner and more defensible integrity scores.

*Option B: Change verifier logic to be more permissive on multi-source claims.*
- If a claim cites more than one source, judge the claim as supported if any one of the cited sources supports it, rather than requiring every cited source to independently support it.
- This preserves the current prompt behavior but changes how you score it.
- Trade-off: slightly more implementation work, and you lose some signal about which specific source is doing the supporting work.

**Recommendation:** Go with Option A first since it's the smaller change and produces cleaner results. Only move to Option B later if you find the model still naturally wants to cite multiple sources per claim for good reason (e.g. a claim that's genuinely a synthesis of two adjacent sentences).

**Success check:** Rerun the gold loan auction question after this change and confirm the previously-flagged "not supported" duplicate-citation issue no longer appears.

---

## Step 3: Investigate the two refusal cases

**Problem:** Two test questions — "minimum Net Owned Fund for a Middle Layer NBFC" and "NBFC-P2P eligibility criteria" — both returned "I don't know," despite the corpus likely containing at least some relevant content (Base Layer eligibility, which references NBFC-P2P by name, was successfully answered in an earlier eval run).

**Goal:** Determine whether these are genuine corpus gaps or retrieval misses, and fix accordingly.

**Plan:**
- Manually search both source PDFs (using a plain text search, not the pipeline) for "Net Owned Fund" combined with "Middle Layer," and separately for "NBFC-P2P."
- If the content exists in the documents:
  - Test the same question rephrased more closely to the document's actual wording, to see if it's a phrasing/retrieval mismatch rather than a missing-content problem.
  - If rephrasing fixes it, this points to a retrieval tuning issue — worth revisiting chunk size, or checking whether the relevant chunk is being retrieved but scored too low to make the final reranked set.
- If the content genuinely does not exist in either document:
  - This is expected and correct behavior — the system is right to say it doesn't know rather than guessing.
  - Note this limitation in your README, since it's useful to be upfront about corpus coverage rather than have it discovered as a surprise.

**Success check:** You can state with confidence, for each of these two questions, whether the refusal was correct (no content exists) or a bug (content exists but wasn't retrieved) — and if it was a bug, you've identified why.

---

## Step 4: Add basic query routing for non-retrieval questions

**Problem:** A simple greeting like "hello" currently runs the entire pipeline — retrieval, reranking, generation — taking around 10 seconds for a message that needed none of that.

**Goal:** Detect low-effort, non-substantive queries early and skip the full pipeline for them.

**Plan:**
- Add a lightweight check at the very start of the query-handling flow, before retrieval is triggered, that determines whether the incoming message looks like a real question needing document lookup versus small talk or a greeting.
- This doesn't need to be sophisticated — a simple classification step (rule-based checks for very short greeting-like messages, or a fast small-model classification call) is enough for v1. The goal is catching obvious cases like "hi," "hello," "thanks," not perfectly classifying every ambiguous message.
- If a message is classified as small talk, respond directly with a short, friendly reply without touching the retrieval or generation pipeline at all.
- If a message is ambiguous, default to running the full pipeline rather than risk skipping a legitimate question — false negatives here (running the full pipeline unnecessarily) are much less costly than false positives (refusing to answer a real question).
- Log which path each query took (routed vs full pipeline) so you can sanity check this is working correctly over time.

**Success check:** Sending "hello" or "thanks" to the CLI returns a response in well under a second, while real questions continue through the full pipeline unaffected.

---

## Step 5: Rerun the full 59-question evaluation

**Problem:** Your most recent full eval numbers reflect the pipeline before steps 1-4 were implemented. You need updated, final numbers that reflect the current, improved state of the system.

**Goal:** Get one clean, final set of metrics you can confidently put in your resume and explain in an interview.

**Plan:**
- Only run this after steps 1 through 4 are implemented and you've done some manual spot-checking (via the CLI) to confirm things look right.
- Run the full 59-question eval harness in one pass, exactly as before, so the results are directly comparable to your previous runs.
- Compare the new results against your last full run across all the same metrics: context recall, faithfulness, answer relevance, citation quality, citation trace integrity, and — critically — latency (median, P90, max).
- Pay particular attention to:
  - Whether citation trace integrity improved now that the multi-source citation issue is addressed.
  - Whether median and P90 latency dropped substantially now that verification is batched.
  - Whether the two previously-refused questions changed behavior, if you made any retrieval adjustments in step 3.
- Save this as your new "latest" report, and treat these as the numbers you'll actually use going forward — in your resume, README, and any interview discussion.

**Success check:** You have one clean report you trust completely, with real, reproducible numbers for every metric your resume bullet claims, including a latency number you're no longer omitting.

---

## Suggested execution order

1. Step 1 (verification batching) — do this first, it's the highest-impact change and makes testing everything else faster since you're not waiting 30+ seconds per query.
2. Step 2 (citation logic) — do this next since it's related to what verification is checking.
3. Step 3 (refusal investigation) — can be done in parallel with 1 and 2 since it's mostly manual inspection, not code changes.
4. Step 4 (query routing) — smaller, independent change, do whenever convenient.
5. Step 5 (full eval rerun) — always last, once 1-4 are done and manually spot-checked.
