# Architecture

Four principles shape the design:

1. **The AI interprets, our code decides.** The AI says what a message means. Code checks the rules, asks for a yes and writes to the TMS.
2. **Save first, then send.** Every TMS change is stored with its own key before it is sent, so a crash or a lost reply can't lose it or repeat it.
3. **Say only what is true.** The customer hears "booked" only after the TMS reply has been checked.
4. **One app, no memory between requests.** Queues, locks, timers and the rate limiter are in the database.

## Diagram

```mermaid
flowchart TB
    Customer(["Customer"]) --> Chat["Web chat"]
    Desk(["NDR desk"]) --> Console["Ops console"]
    Tests(["Organisers' tests"]) --> Hooks["Eval hooks"]
    Timer(["Cloud Scheduler, every 5 minutes"]) --> Tick["Scheduled work"]

    subgraph App["One Python app (FastAPI) on Google Cloud Run"]
        Chat --> Agent["Conversation agent"]
        Console --> Agent
        Hooks --> Agent
        Tick --> Agent
        Tick --> Intake["NDR intake"]
        Webhook["Webhook (built, not registered yet)"] --> Intake
        Agent --> Mask["PII masking"]
        Agent --> Queue["TMS write queue"]
        Tick --> Queue
        Queue --> Client["TMS client: retries, rate limit"]
        Intake --> Client
    end

    Mask --> AI["Claude Haiku 5.5 through Command Code"]
    Client <--> TMS["Dellivery TMS"]
    App --- DB[("PostgreSQL on Supabase")]
```

## One message, step by step

```mermaid
sequenceDiagram
    actor C as Customer
    participant A as Agent
    participant AI as AI
    participant DB as Database
    participant T as TMS

    C->>A: "parso shaam ko bhej do"
    A->>DB: Lock the chat, save the message
    A->>A: Look for STOP, yes or no, address, pincode
    A->>AI: Masked text only
    AI-->>A: reschedule, day after tomorrow, evening
    A->>A: Work out the date, check the rules
    A-->>C: Repeats the day and slot, asks for a yes
    C->>A: "haan"
    A->>DB: Save the booking with a new key
    A->>T: Re-attempt with that key
    T--xA: Reply lost
    A->>T: Same request, same key
    T-->>A: The first result
    A->>A: Compare shipment, day and slot
    A->>DB: Confirmed, added to the timeline
    A-->>C: "Ho gaya. ... book hai."
```

## How TMS writes stay safe

A write is `pending`, then `sent`, then `confirmed`. It is `rejected` if the TMS refuses it, and `needs_desk` if the reply doesn't match what we asked for.

| Problem | What happens |
|---|---|
| Lost reply, timeout or 5xx | The same request is sent again with the same key |
| 429 | Every request on that key waits as long as the TMS says |
| The TMS answers with another result | Shipment, day and slot are compared with what we asked for |
| The customer says yes twice, or two messages arrive together | One message per chat at a time. A unique index allows one automatic booking per NDR |
| The app stops in the middle | The scheduled work continues with the saved key |
| The TMS is down for more than 45 seconds | The customer hears that it is not final yet. We keep trying, and the desk is alerted after 15 minutes |
| A booking after a return | Blocked by our code, because the TMS would accept it |

The rate limiter allows 30 requests in 60 seconds per key. Polling may use at most 20 of them, so customers don't wait for it.

## Data model

```mermaid
erDiagram
    tms_accounts ||--o{ ndrs : "has"
    tms_accounts ||--o{ rate_hits : "counts"
    tms_accounts ||--o{ opt_outs : "has"
    ndrs ||--o{ conversations : "has"
    ndrs ||--o{ tms_writes : "has"
    ndrs ||--o{ timeline_events : "has"
    conversations ||--o{ messages : "has"
    conversations ||--o{ ai_calls : "has"
```

| Table | What it holds | Rule in the database |
|---|---|---|
| `tms_accounts` | Encrypted TMS key, and how far the NDR list has been read | One row per key |
| `rate_hits` | Recent TMS requests, for the rate limiter | |
| `ndrs` | Shipment, brand, reason and customer details | One row per NDR and account |
| `conversations` | Step, language, the request so far, and who has control: `bot` or `desk` | One current chat per NDR |
| `messages` | Every message, from the customer, bot or desk | |
| `tms_writes` | Every change with its key, state and source | One automatic booking per NDR. Each key is unique |
| `timeline_events` | Everything that happened to a shipment. Rows are only added | |
| `opt_outs` | A keyed hash of the phone number | One per customer and account |
| `ai_calls` | Model, tokens, time and result. Never the text | |

The tables are created and changed by the migrations in `app/db/migrations`. A new one is run on the live database by hand, and the deployment stops if it is missing there.

## Safety

- **Masking:** names, phone numbers, pincodes, emails and addresses are replaced before an AI call. If a message may still hold an address, it isn't sent, and the agent asks for each part instead. In a message about a place, every word that isn't in our list of ordinary words is hidden, so "shanti niwas ke paas hoon, kal aana" becomes "[ADDRESS] niwas ke paas hoon, kal aana".
- **Promises:** every reply is an approved template. The AI writes nothing that a customer sees.
- **STOP:** read by code, checked before every message, and valid for all shipments of that customer.
- **Takeover:** while a person has the chat, the bot is silent. When it gets the chat back, it forgets the half-finished request, so an old "yes" can't book anything.
- **Secrets:** kept in Google Secret Manager. Only the demo login for the console is public, in the README. Logs hold no message text, phone numbers, addresses or keys.

## Trade-offs

| Choice | What we gain | What we give up |
|---|---|---|
| Replies from templates, not from the AI | No invented promise is possible, and the wording is approved | Replies sound less personal |
| Addresses read by our code, not by the AI | No address reaches the AI provider | Unusual formats are read less well |
| Hiding every unusual word in a message about a place | Building and street names stay private without a list of places | The AI sometimes sees one word less than it could |
| One automatic booking per NDR | The courier never gets a shipment twice from us | A customer who changes their mind waits for the desk |
| Always repeating the request and waiting for a yes | Mistakes are caught before they reach the TMS | One more message per rescue |
| Queue and limiter in PostgreSQL, no Redis | One service less, and nothing is lost in a restart | More database queries per message |
| Polling every 5 minutes. The webhook is built, but not registered yet | Nothing depends on webhook events, which the TMS sometimes drops | A new NDR can take up to 5 minutes to appear |
| Pages with HTMX, refreshed every 3 to 5 seconds | No separate frontend | Not instant |
| One console password | Simple for a pilot | The timeline says "desk", not which person |
| No new contact between 9pm and 9am | No messages at night | The 30-minute target applies only in the daytime |
