# Discovery note: NDR rescue pilot

**Client:** Dellivery, Last-Mile Operations (sponsor: Ritu Malhotra). **Sources:** client brief, kick-off call, 2,000 NDR events, 300 sample conversations, TMS sandbox tests on 22 Dec 2026.

## The problem

About 18% of cash-on-delivery (COD) shipments fail on the first attempt. The desk reaches about 35% of those customers, usually after the courier has already marked the shipment for return. Each return (RTO) costs the brand ₹150 to ₹200, and brands are leaving over it. Most of these failures look fixable: the customer was out, had no cash, or the address was incomplete.

## Users

| User | What they need |
|---|---|
| Customer | A quick fix in their own language, and no spam |
| NDR desk, 40 agents (lead: Fatima) | One screen with every conversation, and the ability to take over |
| Ops head (Ritu) | Shipments rescued, and the cost per rescue |
| Courier | One correct instruction per shipment, never two |
| TMS engineer (Karan), Legal, brands | Safe API use, no personal data in AI logs, no unapproved promises |

## Today's process

1. The courier marks a failed delivery and the event appears in the TMS.
2. An agent works through a spreadsheet and calls the customer.
3. If the customer answers, we assume the agent updates the TMS by hand (to confirm with Fatima). If not, the shipment is usually returned.

It breaks down because calls come late and about 65% of customers are never reached.

## What the data shows

- **Reasons:** not reachable 38%, address issue 23%, asked for a later date 14%, refused 13%, cash not ready 12%.
- **Urgency:** 51% of events are already on the second attempt.
- **Timing:** half of the failures are logged between 9pm and 9am IST, so a strict 30-minute rule would mean messaging people at night.
- **Language:** 31% of events have no preferred language. Hinglish is never listed, yet it makes up 29% of the sample conversations.

## Success metrics

| Metric | Today | Pilot target | How we measure it |
|---|---|---|---|
| RTO rate, pilot brands | 31% | Below 24% | TMS final status, same definition before and after |
| Re-attempt success | Not known | Above 70% | Delivered ÷ re-attempts made |
| Median time to resolve | Not known | Under 2 hours | NDR received to outcome saved in the TMS |
| Contacted within 30 minutes | Not known | 95%, in contact hours | NDR received to first message |
| Cost per rescued shipment | Not known | Below ₹10 | AI, messaging and hosting cost ÷ rescues |
| Double bookings, messages after STOP, false promises | Not known | Zero | Automated checks and a daily audit |

**"Rescued" means delivered after our conversation.** The sandbox has shown us no delivery results, so the pilot console reports *rescues booked*: a re-attempt saved in the TMS. The two must not be mixed up when reporting to finance.

## Scope

**In the pilot**
- Chat in English, Hindi, Hinglish and Tamil, through a WhatsApp-style web chat.
- Four fixes: new slot, corrected address with pincode check, switch to prepaid, confirmed return.
- One reminder, then handover to the desk. STOP opts the customer out.
- TMS write-back, a timeline per shipment, and an ops console with human takeover and metrics.

**Not in the pilot**
- Real WhatsApp sending, which needs business approval and approved message templates.
- Refunds, discounts, complaints about the product, or changes to the order.
- Changing a slot after it is booked. The desk handles this, to avoid sending the courier twice.
- Courier app changes, other languages, and desk logins with roles.

**If time allows:** settings per brand, then voice calls to customers who don't reply.

## Risks

| Risk | What we do about it |
|---|---|
| **The courier is sent twice** because a write is retried or changed | Fixed idempotency key per write, one automatic booking per NDR, and a check of the TMS reply |
| **The TMS is slow, limited or down** (30 requests a minute) | Queue with retries. Customer writes go before polling. We say "booked" only after the TMS confirms |
| **Personal data reaches the AI provider** | Phone numbers, names and addresses are removed first, and addresses are read by our own code |
| **The agent promises money off** | Replies come from approved templates, so the AI never writes an offer |
| **The agent misunderstands the customer** | It repeats the outcome back and waits for a yes. If still unclear, a person takes over |
| **A customer who opted out is messaged again** | The TMS stores opt-out per shipment, so we also keep our own list per customer |
| **Volume outgrows the rate limit** | One write each for 2,000 NDRs takes at least 67 minutes. A higher limit is needed before full rollout |

## Questions for Dellivery

1. **What is the 31% RTO rate a share of?** Only 18% of COD orders fail the first attempt, so 31% can't be a share of all COD orders unless the pilot brands are far worse than average. We need this before claiming any improvement.
2. **Can we hold night-time messages until 9am?** We assume yes, and count the 30 minutes within contact hours. Legal should confirm the hours.
3. **How long before the reminder and the handover?** We assume a reminder after 1 hour and the desk after 2 hours.
4. **Is a new slot needed after an address change or a switch to prepaid?** In the sandbox neither one books a delivery, so we ask the customer for a slot.
5. **Which brands join the pilot, and is there a comparison group?** Without one we can't show that the agent caused the change.
