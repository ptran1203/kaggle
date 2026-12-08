Here is a plan for distilling a strong teacher into Qwen3-VL-4B-Instruct (the student), trained on your 3060 and deployed on the RTX 6000. It's sequence-level distillation: the student copies the teacher's final answers, not its internal probabilities.

Phase 0: freeze the student's job (day 1–2)

Define one output schema and don't change it: screen state, HUD fields, labels for numbered marks, behavior name, parameters, next action. Keep it short, since output tokens equal latency.
Decide what the student does not do: no long reasoning, no strategy invention for new games. That stays with the coach.

Phase 1: game suite and splits (week 1)

Collect 30–40 local games across genres. Split by game: about 24 train, 6 validation, 6 test. Keep the 4 public sample games as an extra test.
Instrument each one with a state dump (positions, classes, score, screen state) for automatic checking.

Phase 2: generate teacher data (week 1–2)

Run each game on a pause-friendly clock. At each decision point, build exactly the input the student will see at inference: frame, crops, set-of-mark overlay, notes summary, status line. Mismatched formats are a common cause of a fine-tune that works offline and fails live.
The teacher (a large API model, or Qwen3-VL-30B-A3B-Thinking / Inkling with reasoning on) answers in your schema. Sample 3–4 answers per frame.
Pilot: about 1k frames first, then scale.

Phase 3: filter hard (week 2)

Perception labels: keep only answers that match internal state (positions within tolerance, HUD values equal, screen state equal), or where the 3–4 samples agree.
Decisions and specs: roll the teacher's specs forward in the game, and keep those from episodes scoring above that game's median.
Drop anything that breaks the schema. Better to have 5k clean examples than 20k noisy ones.
Add targeted cases: end-of-run text, menus, frozen screens, and stale-notes conflicts (notes say 27, frame says 0, answer follows the frame).
Augment: color shifts, scale, resolution, crops, background changes.

Phase 4: train (week 2–3)

QLoRA, 4-bit base, LoRA rank 16–32 on the language layers. Freeze the vision tower first. Loss on answer tokens only, learning rate around 1e-4 to 2e-4, 2 epochs, image resolution capped.
3k samples should take about 2–3 hours on your 3060 (my estimate), so benchmark early.

Phase 5: evaluate with gates (week 3)

Frame-level accuracy on held-out games: HUD values, state, labels, schema validity.
End to end score on held-out games, against (a) the untuned 4B with the same prompt and constrained decoding, and (b) the teacher.
Go/no-go: if the student doesn't clearly beat the untuned baseline on held-out games, don't scale. Fix the data first.

Phase 6: failure-driven rounds (week 3–4)
Run the student on the suite, collect the frames where it fails, have the teacher relabel them, add them to the data, and retrain. This usually gives more than just adding random data.

Phase 7: deploy (week 4)

Merge the adapter and run FP8 on the RTX 6000 with vLLM or SGLang, prefix caching and constrained decoding.
Measure latency and accuracy on that GPU, comparing the merged model with the adapter attached.