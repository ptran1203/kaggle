# How the agent works while a game runs

Full solution with the `notes_full_promptfix` config (`GGA_COACH`, `GGA_REASON`, `GGA_CONCURRENT`, `GGA_NOTES`, `GGA_COACH_AUTOOFF=fast`, `GGA_SELFCHECK=1`, `GGA_PROMPT_REVIEW=apply`). Notes, auto-off, self-check and prompt review are default off and not yet tested on Kaggle.

## 1. Overview

```mermaid
flowchart TD
    GAME["Game in browser<br/>real-time, keeps running while the model thinks"]
    FRAME["Screenshot every tick (200 ms grid)"]
    GAME --> FRAME

    subgraph ACTOR["ACTOR: fast loop, no thinking"]
        direction TB
        AP["Prompt: screenshot, coach card, reward line,<br/>lag text (screen is ~1.5 s old), recent inputs"]
        SEE["SEE: what my last input did, so I should ..."]
        ACT["ACT: one line of commands"]
        AP --> SEE --> ACT
    end

    subgraph COACH["COACH: slow loop in the background, about every 30 s"]
        direction TB
        CIN["Reads: screenshot, score history, journal of 30 lessons,<br/>decision log, strategy versions, next ideas, decision strips"]
        CARD["Card, streamed line by line:<br/>GAME, CONTROLS, PACE, METRICS, WORKS, FAILS,<br/>MOVE, NEXT, STRATEGY, SCREEN, SCORE"]
        CIN --> CARD
    end

    subgraph HARNESS["HARNESS (lv/notes.py): CPU only, no model"]
        direction TB
        REC["Records every actor decision from t=0:<br/>command, its phrase, picture before and 3 s after,<br/>share of screen that changed"]
        SUM["Builds: decision log, strategy versions with score,<br/>next ideas tried or not, stale-card hint, 4 strips"]
        REC --> SUM
    end

    FRAME --> AP
    FRAME --> CIN
    ACT --> SEND["Input sent to the game: key or click"]
    SEND --> GAME
    ACT --> REC
    FRAME --> REC
    SUM --> CIN

    CARD -->|"GAME MODEL, scoring sentences, controls"| AP
    CARD -->|"score the coach read"| REWARD["Reward line: how the score moved<br/>after the actor's last phrases"]
    REWARD --> AP

    CARD --> PACE{"PACE line<br/>checked against share of ticks the screen changed"}
    PACE -->|"fast or medium"| FASTP["Actor effort med<br/>AUTOOFF: coach stops after 3 stale cards,<br/>wakes on scene change, frozen screen or every 90 s"]
    PACE -->|"slow or turn"| SLOWP["Actor effort high (60-word SEE)<br/>turn: tap only, one command per reply<br/>SELFCHECK: one extra call may replace the command"]
    FASTP --> AP
    SLOWP --> AP

    CARD -->|"once, after first full card"| PR["PROMPT REVIEW: ADD / REMOVE lines<br/>ADD is appended to the actor prompt, REMOVE only logged"]
    PR --> AP
```

## 2. Over time

```mermaid
sequenceDiagram
    participant G as Game
    participant A as Actor
    participant H as Harness
    participant C as Coach

    Note over G,C: t = 0
    G->>A: screenshot
    A->>G: SEE + ACT (no coach card yet)
    A->>H: decision, before picture
    H-->>H: after picture 3 s later, change share

    loop every ~30 s (background, the actor keeps playing)
        H->>C: decision log, strategy versions, next ideas, strips
        G->>C: screenshot with score
        C->>A: card lines as they stream (GAME, CONTROLS, PACE, STRATEGY ...)
        C->>H: PACE class, lessons, next ideas
    end

    Note over C: after the first full card
    C->>A: prompt review, ADD lines appended once

    Note over C: fast game, 3 stale cards in a row
    C--xC: coach off
    G-->>C: scene change, frozen screen or 90 s: coach on again

    Note over A: slow or turn game
    A->>A: SELFCHECK call may replace the command
```

## 3. Files written per run

- `result.json`: score, `pace_class`.
- `config.json`: every `GGA_*` value the agent read.
- `coach_notes.json`: decisions, strategies, ideas, coach on/off log, self-checks, prompt fixes.
- `timings.json`: time per call, mode `plan` is the coach card.
