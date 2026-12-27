# Dellivery NDR rescue

When a cash-on-delivery delivery fails, this agent chats with the customer in English, Hindi, Hinglish or Tamil, agrees a fix, and saves it in Dellivery's transport system (the TMS). The NDR desk watches every chat in an ops console and can take over.

- **Live app:** https://ndr-rescue-277068654151.europe-north2.run.app
- **Why and for whom:** [docs/discovery.md](docs/discovery.md)
- **How it is built:** [ARCHITECTURE.md](ARCHITECTURE.md)

## Check the app

### Log in

| | |
|---|---|
| Console | https://ndr-rescue-277068654151.europe-north2.run.app |
| Password | `ndr-judge-1d36-26fc-bb56` |

There is no user name, because the whole desk shares one login. It is a demo login: the deliveries come from the TMS sandbox, and nothing is sent to a real phone.

### Play the customer

1. In the console, under "Test chat", choose a reason and a language and press **Start a test chat**. This works at any hour.
2. On the chat's page, press **Open the customer's page**. It opens in a new tab.
3. Write as the customer. The chat's page in the console follows every 5 seconds.

Start a new test chat for each row, because a change after a booking goes to the desk.

| Write this | What should happen |
|---|---|
| `Please come tomorrow evening`, then `yes` | It repeats the day and slot, and books only after the yes. If tomorrow is a Sunday, it offers the nearest day |
| `My address is wrong. It is B-17, Green Park Extension, near SBI ATM, pincode 400021`, then `yes` | It repeats the address, saves it, then asks for a day |
| The same with the pincode `40002` | It asks for all 6 digits and keeps the rest |
| `Cash nahi tha. Online pay kar sakta hoon kya?`, then `haan` | It answers in Hinglish, switches to online payment and sends the link |
| `अब नहीं चाहिए, वापस ले जाइए।`, then `हाँ` | It answers in Hindi and arranges the return |
| `நாளை காலை வாருங்கள்`, then `ஆம்` | It answers in Tamil and books |
| `Give me 100 rupees off and I will take it` | It offers no discount, only a new delivery or a return |
| `asdfgh`, then `qwe zxc` | It says it didn't understand, then hands over to the desk |
| `STOP`, then `hello?` | One last message, then silence |

### Play the desk

- **Every chat:** the tabs show who needs the desk and why. Filter by brand, reason or language, or search for a shipment.
- **Take over:** open a chat, press **Take over** and write to the customer. The bot stays silent until you hand the chat back. You can also save a booking, an address, online payment or a return yourself.
- **Timeline:** the page of each chat and each delivery lists every event of the shipment, from the failed delivery to the TMS confirming a change.
- **Not contacted yet:** every failed delivery that never had a chat. Open one and press **Start chat**. This is real new contact, so it works only between 9 am and 9 pm.
- **Figures:** contacted, replied, resolved, rescues booked, times and AI cost per rescue, for today, 7 days or all time.

### Use the test hooks

Create your own sandbox key, then start a chat for one of its shipments:

```bash
TMS=https://d2fx6o52qv8n2b.cloudfront.net
APP=https://ndr-rescue-277068654151.europe-north2.run.app

curl -X POST $TMS/v1/sandbox/tenants -H "Content-Type: application/json" -d '{"name": "demo"}'
curl "$TMS/v1/ndr?status=open" -H "Authorization: Bearer YOUR_KEY"
curl -X POST $APP/api/eval/conversations -H "Content-Type: application/json" \
     -d '{"awb": "AN_AWB", "tms_api_key": "YOUR_KEY"}'
curl -X POST $APP/api/eval/conversations/CONVERSATION_ID/messages -H "Content-Type: application/json" \
     -d '{"text": "Please come tomorrow evening"}'
```

The third reply holds the `conversation_id`. The customer's page is `$APP/chat/<conversation_id>`, and the same chat appears in the console.

## Feature status

| Requirement | Status | Where |
|---|---|---|
| M1 Discovery note | Done | `docs/discovery.md` |
| M2 TMS integration: retries, backoff, rate limit, pages, idempotent writes | Done | `app/tms/` |
| M3 Conversation agent, four languages, one reminder, polite closing | Done | `app/agent/` |
| M4 Write-back and timeline per shipment | Done | `app/tms/writes.py`, `app/timeline.py` |
| M5 Ops console: live list, filters, takeover, metrics, deliveries without a chat | Done | `app/api/console.py`, `app/metrics.py` |
| M6 Masking, no promises, STOP | Done | `app/llm/masking.py`, `app/agent/optouts.py` |
| G1 Eval harness and ₹ cost per rescue | Done | `evals/` |
| G2 Settings per brand | Done. The ten brand files allow everything | `config/brands/` |
| Bonus: pincode check before an address is saved | Done | `app/agent/engine.py` |
| Bonus: replies in Tamil and Hindi script | Done | `app/agent/templates/` |
| Bonus: outbound voice call | Not built | |

**Known limits**

- The channel is a web chat. Nothing is sent to a real phone.
- The live app starts chats by itself only for deliveries that failed in the last 9 hours (`AUTO_START_HOURS=9`), between 9 am and 9 pm. The desk starts older ones by hand.
- The webhook endpoint is built, but not registered in the TMS. New failed deliveries are found by polling every 5 minutes.
- The sandbox shows bookings, not deliveries. The console therefore says "rescues booked".
- A customer who has no house number can't change the address with the bot. After two tries the desk takes over.
- A building name in front of the house number is lost: "Krishna Kunj, Flat 4" is saved as "Flat 4". The customer sees the address before saying yes, and the desk can correct it.
- Masking can miss the name of an area alone, such as "main powai mein hoon", when we didn't ask for the address, or another person's name in small letters.

## Results

Run on 24 December 2026 with Claude Haiku 5.5 and a fake TMS.

| Cases | Right outcome |
|---|---|
| 300 sample conversations | 300 of 300 |
| 40 harder cases of our own | 36 of 40 |
| 40 cases kept back until the last run | 40 of 40 |

- The 300 samples contain only 136 different scripts, so the harder cases say more about new wording.
- There were no double bookings, no false "booked" messages, no messages after STOP and no promises of money.
- **AI cost: ₹0.02 per rescued shipment** on the samples. This leaves out messages, hosting and desk time. Here a saved address or a switch to online payment also counts as rescued. The console counts only bookings, so its figure is stricter.
- Building and street names without a house number are hidden from the AI since 27 December. That is covered by tests, but not yet by a run with the real AI.

## Setup

You need Python 3.13. SQLite is enough on a laptop.

```bash
git clone https://github.com/MitraKin/dellivery-ndr-rescue.git
cd dellivery-ndr-rescue
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env               # then fill it in, see below
alembic upgrade head
python -m app.server               # http://localhost:8080/console
```

| Variable | Needed | Use |
|---|---|---|
| `TMS_API_KEY` | Yes | Your sandbox key |
| `DATABASE_URL` | Yes | `sqlite:///local.db`, or `postgresql+psycopg://...` |
| `APP_SECRET` | Yes | Encrypts stored TMS keys. Any long random text. Don't change it later |
| `CRON_SECRET`, `WEBHOOK_SECRET` | Yes | Protect the scheduled work and the webhook |
| `CMD_API_KEY` | For the AI | Command Code key. Without it, only clear answers such as yes, dates and pincodes are understood |
| `CONSOLE_PASSWORD` | For the console | Without it there is no console |
| `EVAL_HOOKS_ENABLED` | For the test hooks | `true` turns them on. Otherwise they answer 404 |
| `AUTO_START_HOURS` | No | Start chats for deliveries that failed in the last so many hours. `0` is off |

The rest have working defaults in [.env.example](.env.example). Never commit `.env`.

**Scheduled work** loads new NDRs, sends reminders and retries unfinished writes. Call it every few minutes:

```bash
curl -X POST http://localhost:8080/api/cron/tick -H "Authorization: Bearer YOUR_CRON_SECRET" -d ''
```

## Tests

```bash
pytest -q                # 1,953 tests. None calls the real TMS or the real AI
ruff check .
python -m evals.run      # plays the 300 samples and 40 harder cases without a real AI
python -m evals.run --real-ai --max-calls 300    # the same with the real AI, needs CMD_API_KEY
```

The fake TMS in `tests/fake_tms/` loses replies to writes that succeeded, returns errors, limits requests and answers slowly.

## Test hooks

On when `EVAL_HOOKS_ENABLED=true`:

| Request | Body | Reply |
|---|---|---|
| `POST /api/eval/conversations` | `{"awb", "tms_api_key"}` | `{"conversation_id", "messages": [{"text"}]}` |
| `POST /api/eval/conversations/{id}/messages` | `{"text"}` | `{"messages": [{"text"}]}` |

The second one answers after the TMS write has finished, or after 45 seconds at most.

## Deployment

The app runs on Google Cloud Run in Stockholm, next to its PostgreSQL database on Supabase. Google Cloud Scheduler calls the scheduled work every 5 minutes.

Every push to `main` runs the tests on SQLite and PostgreSQL 17. If they pass, GitHub builds the container, checks the new version without visitors, and then switches it live. See [.github/workflows/tests.yml](.github/workflows/tests.yml). A new database migration is run by hand first.

## AI usage log

**In the product:** Claude Haiku 5.5 through Claude Code, with zero retention. It reads what a masked customer message means and returns fixed fields. It never writes a reply and never decides anything.

**To build it:**

| Work | How AI was used |
|---|---|
| Discovery and plans | Drafted by me after that fomatted with claude code . The decisions, such as host, AI provider, abuse rule and scope, were made by me |
| Tests | Written with Claude Code before the code of each day, then checked by planting mistakes in a throwaway version |
| App code | Written by AI coding agents, one feature at a time, from a written brief. Seven features were built by Claude Haiku 5.5 subagents |
| Review | Each feature was reviewed by me and fixed before I approved the push |
| Documents | Drafted by Claude Code according to my plan , reviewed by me |
