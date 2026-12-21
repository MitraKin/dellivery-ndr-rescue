# Discovery note: NDR rescue pilot

An NDR (non-delivery report) is a delivery attempt that failed. An RTO (return to origin) is a shipment sent back to the brand. The pilot aims to fix NDRs by chat before they become RTOs.

## Users

| User | What they need |
|---|---|
| Customer | A quick fix by chat in English, Hindi, Hinglish or Tamil, without spam |
| NDR desk: 40 people, led by Fatima | One screen with every conversation, and the ability to take over any of them |
| Ops head: Ritu | How many shipments were rescued, and the cost of each rescue |
| Courier | One correct instruction per shipment. Couriers are penalised for double bookings |
| Brands | Fewer returns, and no promises made in their name |
| TMS team (Karan) and Legal | Safe use of the TMS, no customer data in AI logs, and STOP respected |

## Today's process

1. A cash-on-delivery (COD) attempt fails. This happens to about 18% of COD shipments.
2. The courier records the reason, and it appears in the TMS, Dellivery's transport system.
3. The desk works through a spreadsheet and calls customers by hand.
4. About 35% are reached, usually after the shipment has already been marked for return.
5. If the customer is reached, the desk arranges a fix. If not, the shipment usually goes back, which costs the brand ₹150 to ₹200.

The reasons in the 2,000 sample events show that most failures could be fixed with a short conversation:

| Reason | Share | Likely fix |
|---|---|---|
| Customer not reachable | 38% | Agree a new slot |
| Address issue | 23% | Get the house number, landmark and correct pincode |
| Asked for a later date | 14% | Agree a new slot |
| Customer refused, or says they didn't order | 13% | Confirm once, then return it |
| Cash not ready | 12% | Switch to online payment |

About half of these events are already on the second attempt, so speed matters.

## Success metrics

| Metric | Today | Target after 4 weeks | How it is measured |
|---|---|---|---|
| **RTO rate** on pilot brands | 31% | Below 24% | Shipments returned, counted the same way before and after |
| **Re-attempt success** | Not known | Above 70% | Delivered ÷ re-attempts made |
| Median time to resolve | Not known | Under 2 hours | From the failed attempt to the result saved in the TMS |
| First message sent | Not known | Within 30 minutes | From the failed attempt to our first message |
| Cost per rescued shipment | Not known | Below ₹10 | AI, messaging and hosting cost ÷ rescued shipments |
| Double bookings, messages after STOP, false promises | Not known | Zero | Automated tests and a daily check |

A shipment counts as **rescued** only when it is delivered after our conversation. The TMS sandbox shows bookings but not deliveries, so the pilot console will report "rescues booked" and label it that way.

## Scope and non-scope

**In scope**

- Read NDRs from the TMS and start the right conversation for each reason.
- Agree one of four results: new slot, corrected address with a pincode check, switch to prepaid, or confirmed return.
- Repeat the result back, get a yes, and save it to the TMS.
- Send one reminder if there is no reply, then pass the case to the desk.
- Close politely if the customer refuses or is abusive. Opt them out if they say STOP.
- Give the desk a console with live conversations, filters, a timeline per shipment, human takeover and metrics.

**Out of scope**

- Sending on real WhatsApp. The pilot uses a WhatsApp-style web chat.
- Refunds, discounts, free delivery, and changes to the order itself.
- Changing a slot after it is booked. The desk handles this, so the courier isn't booked twice.
- Changes to the courier app, and any other languages.

**Only after the core work is done:** settings per brand, and voice calls to customers who don't reply.

## Risks

| Risk | What we will do |
|---|---|
| **The courier is booked twice.** In our tests, sending a booking twice without a key logged two re-attempts | Give every write its own key, check each reply, and allow one automatic booking per NDR |
| **The TMS fails or is slow.** It returns errors at times and allows 30 requests a minute, so 2,000 updates take over an hour | Queue and retry. Tell the customer "booked" only after the TMS confirms it |
| **Customer data reaches the AI provider** | Remove names, phone numbers and addresses first. Keep them out of logs |
| **The agent promises money off** | Use approved reply templates. The AI never writes an offer |
| **The agent misunderstands.** Hinglish is 29% of the sample chats but is never listed as a preferred language | Reply in the language the customer writes in, confirm every result, and pass unclear cases to the desk |
| **Someone is messaged after STOP.** The TMS sets opt-out on one shipment, not on the customer | Keep our own opt-out list for each customer |
| **Customers are messaged at night.** Half of the sample failures are logged between 9pm and 9am | Hold first messages until 9am, if Ritu and Legal agree. The 30-minute target would then apply in the daytime |
| **The 31% baseline is unclear.** Only 18% of COD shipments fail the first attempt, so 31% is probably not a share of all COD shipments | Agree the exact definition with Ritu before the pilot starts |
