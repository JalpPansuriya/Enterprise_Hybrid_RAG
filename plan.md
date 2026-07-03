Here's a concrete plan for these three, in the order you should actually implement them since they're dependent on each other.
Step 1: Sentence-level citation granularity
This touches your generation module and your citation verifier, so change both together.

In the reranking output stage, instead of passing whole chunks into the generation prompt, split each of the top 4-5 reranked chunks into individual sentences.
Assign each sentence its own reference ID — not one ID per chunk anymore, one ID per sentence. So if chunk 3 has 6 sentences, that's 6 separate labeled sources going into the prompt, not one.
Keep the chunk-level metadata (source document, page number, section) attached to each sentence, so you don't lose traceability — you still know which document/page a sentence came from even though it's now labeled individually.
Update your citation verifier to check claims against the specific sentence text, not the whole original chunk. This is the actual fix for your integrity/faithfulness scores — the verifier's job gets much easier once it's comparing a claim against one sentence instead of a paragraph where only part of it is relevant.
One tradeoff to be aware of: more granular sources means a longer, more repetitive-looking prompt (since you're listing many small sentence-sources instead of a few chunk-sources). Keep an eye on whether this pushes your prompt size up meaningfully — probably fine at 4-5 chunks, but worth checking.

Step 3: Tighten the generation prompt for claim-by-claim citation
This depends on step 1 being done first, since the model can only cite at sentence granularity if you're actually giving it sentence-level sources.

Rewrite the instruction section of your prompt to be explicit: every individual factual claim or statement must have its own citation marker immediately after it, not one citation covering a whole paragraph of the answer.
Give the model a clear formatting example inside the prompt itself — show it what a properly-cited sentence looks like, so it has a pattern to copy rather than inferring the format.
Explicitly tell it not to combine multiple claims under one citation, and not to cite a source unless that specific sentence's content is drawn directly from it.
Keep the existing instruction about saying "not available in the provided documents" when something isn't covered — don't lose that behavior while tightening the citation rules.
This is a fast iteration loop — you can test prompt wording changes against a handful of your known problem questions (the ones from your lowest-faithfulness list) without rerunning the full 59-question eval each time, just to sanity check the citation format is coming out right before doing a full run.

Step 4: Reduce final context size
This is the simplest change of the three, but do it last, after 1 and 3 are in place, since granular sentence-level sourcing changes what "context size" even means for you now.

Right now you said you're likely passing 6-8 chunks into generation. Drop this to 4-5 chunks and rerun a small test batch.
Watch two things when you do this: term coverage (does the answer still contain the expected concepts) and faithfulness/integrity (does citation accuracy improve). If term coverage drops noticeably, you've cut too far and need to go back up.
Since you're now working at sentence granularity from step 1, also consider capping the total number of sentence-sources you pass in, not just the chunk count — e.g. even from 4-5 chunks, maybe cap at 25-30 sentence sources max, so the model isn't drowning in extremely granular, possibly repetitive options.

Suggested order to actually execute this
Do 1 and 3 together since they're really one connected change (sentence sourcing only helps if the prompt asks for sentence-level citation). Test that combo against your known problem questions manually first. Then layer in 4 (reducing chunk count) as a separate, isolated change so you can tell whether it helped or hurt on its own. Then run the full 59-question eval once at the end to get your new numbers, rather than after every micro-change.