# Design: the coach adapts the actor's prompt (beyond STRATEGY)

Status: design only (2026-12-06), nothing implemented. Written for the project owner.

## Why
Every failure we analysed was an actor that was told the wrong thing, or could not do what it was told:
- blarglike: coach says "wait for each step to finish", but turn mode removes `wait` from the actor's commands.
- cavebots: the actor needed to learn `move X Y; tap q` (build) and never did; the strategy text alone did not carry that.
- asteroid / cavebots: the actor loops on one input kind; the generic WARNING line does not change what it does.
Today the coach can change 5 texts only (GAME, CONTROLS+MOVE, OBJECTS, START, STRATEGY, AVOID). The rest of the actor prompt (command set, answer form, timing, examples, warnings) is fixed or chosen by pace heuristics in code.

## What exists
- `_coach_for_actor` (lv/coach.py): the block the actor reads. All six rows are free text.
- `extra_lines`: ADD lines from the one-time prompt review, shown to the actor as "More rules from your coach". REMOVE lines are only logged.
- Actor effort (low/med/high), command set (`restrict`) and warnings are decided by code from pace, card and screen change, not by the coach.

## Idea: an actor sheet with named slots
The actor prompt is built from slots. Each slot has a default (today's text) and an optional coach override. The coach can only fill slots from a fixed list; the harness validates, applies and measures.

| Slot | Coach can set | Evidence it would have helped | Validation |
|---|---|---|---|
| `EXAMPLES` | 1-2 lines `SEE: ... / ACT: ...` in this game's own terms | cavebots: `move X Y; tap q` | each ACT must parse (`parse_program`) and use allowed commands; the actor is told "format only" |
| `COMMANDS` | allow / deny verbs from the fixed command vocabulary (e.g. allow `wait` in a turn-based game, deny `rclick`) | blarglike (`wait`), asteroid (no `type`) | verbs must exist in `COMMANDS`; `tap`/`click` can never both be denied; rebuilds the grammar via `restrict` |
| `TIMING` | numeric range for hold and wait (ms), and "one command per reply" yes/no | asteroid holds of 3 s clamped; turn-based one-step replies | numbers clamped to the harness limits (0-3000 ms) |
| `STYLE` | `fast` (short SEE), `careful` (plan, options, then act) | slow vs fast games; today chosen from pace only | enum, maps to effort level |
| `RULES` | up to 5 conditional rules: "when <thing that looks like X> is on screen, do Y" | loops, hazards | length cap; no commands outside the vocabulary |
| `WARN` | what counts as "did nothing" and what to try next, in words | cavebots border clicks | length cap; replaces the generic loop warning text |
| `DROP` | ids of base-prompt tips to remove (a fixed list of tip ids, not free text) | tips that mislead in a given genre | ids from the list only |

Everything the coach may set is something the actor already reads or the grammar already supports. Nothing touches the output format or the grammar's safety limits.

## Flow
```mermaid
sequenceDiagram
    participant A as Actor (fast loop)
    participant H as Harness (validate, apply, measure)
    participant C as Coach (slow, 20-30 s)
    C->>H: card with the usual lines + OVERRIDE lines (slot: value)
    H->>H: validate each slot, drop what fails, log why
    H->>H: build sheet v(n+1) = defaults + valid overrides
    H->>A: next actor call uses sheet v(n+1) (system part only when COMMANDS/STYLE changed)
    A->>H: decisions
    H->>H: measure while v(n+1) is in force: score slope, share of screen changed, share of repeated inputs
    H->>C: next card shows "SHEET VERSIONS" with those numbers
    H->>H: auto-revert to v(n) if the numbers got clearly worse over K decisions; tell the coach
```

## Rules for the coach (prompt side)
- Change a slot only with evidence from the log or a screenshot, and say which one in the card (`WHY:` one line).
- Prefer EXAMPLES taken from decisions that raised the score or changed the screen. Better: the harness proposes them from the log (the actor's own past commands that preceded a score rise) and the coach only approves or removes them. That avoids invented, wrong examples.
- At most 2 slot changes per card; no change when the numbers say the current sheet works.

## Guardrails
- Only whitelisted slots; unknown lines are ignored and logged.
- Budget: the sheet adds at most N tokens to the actor prompt (reply latency is 1.2-1.7 s today and must not grow).
- Cache: the llama prefix cache is lost when the system prompt changes, so system-level slots (`COMMANDS`, `STYLE`) change at most once per card; the rest goes in the user text.
- Revert: the harness, not the coach, decides to roll back; the coach sees the result and may try something else.
- No per-game text in code: every slot is generic; its content is written by the coach at run time.

## Rollout (each step is testable offline and can be measured alone)
1. **Prompt only:** EXAMPLES + WARN via the existing "More rules" channel; the coach prompt gets the slot list and the evidence rule. No new logic.
2. **COMMANDS and TIMING slots**, validated, with the grammar rebuild; fixes the turn-based `wait` conflict by the coach's choice instead of a code rule.
3. **STYLE chosen by the coach**, replacing the pace-based effort rule.
4. **Sheet versions, measurement and auto-revert** (extends the notes harness's strategy versions).
5. **Harness-proposed EXAMPLES** from the decision log.

## Risks and open questions
- Small models copy examples word for word: use placeholders where possible and say "format only".
- Noise (+-0.07) means a score A/B per slot is impossible; judge by mechanism numbers (repeated inputs, screen change, score slope inside one run).
- A coach that is wrong now has more ways to hurt: the revert rule and the slot validators are what limit this.
- Cards land 20-30 s late; slots should describe stable properties, and EXAMPLES/COMMANDS fit that better than state-like rules.
- Decide: does the coach write slots as new card lines (simple, parser change) or as one block? Leaning to one `OVERRIDE <slot>: <value>` line per slot.
