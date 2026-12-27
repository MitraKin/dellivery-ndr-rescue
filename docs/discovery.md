# Discovery note: NDR rescue pilot

An NDR (non-delivery report) is a failed delivery attempt. An RTO (return to origin) is a shipment sent back to the brand. The pilot fixes NDRs by chat before they become RTOs.

## Users

- **Customer:** a quick fix in English, Hindi, Hinglish or Tamil, without spam.
- **NDR desk** (40 people, led by Fatima): one screen with every chat, and human takeover.
- **Ops head** (Ritu): the number of rescued shipments, and the cost of each.
- **Couriers:** one correct instruction per shipment. Double bookings are penalised.
- **Brands:** fewer returns, and no promises made in their name.
- **TMS team** (Karan) **and Legal:** safe TMS use, no customer data in AI logs, STOP obeyed.

## Today's process

About 18% of cash-on-delivery (COD) shipments fail the first attempt, and the courier's reason appears in Dellivery's transport system (the TMS). The desk calls customers by hand from a spreadsheet. It reaches about 35%, usually after the shipment is marked for return. A return costs the brand ₹150 to ₹200. A short chat could fix most of the 2,000 sample failures. About half are already on the second attempt.

| Reason | Share | Likely fix |
|---|---|---|
| Not reachable, or asked for a later date | 38% + 14% | Agree a new slot |
| Address issue | 23% | Get house number, landmark and pincode |
| Refused, or says they didn't order | 13% | Confirm once, then return it |
| Cash not ready | 12% | Switch to online payment |

## Success metrics

| Metric | Target after 4 weeks | How it is measured |
|---|---|---|
| **RTO rate**, pilot brands | Below 24%, from 31% today | Returned shipments, counted as today |
| **Re-attempt success** | Above 70% | Delivered ÷ re-attempts made |
| Median time to resolve | Under 2 hours | Failed attempt to saved result |
| First message | Within 30 minutes | Failed attempt to message |
| Cost per rescue | Below ₹10 | AI, messages, hosting ÷ rescues |
| Safety failures | Zero | Automated tests, daily check |

Only the RTO rate is known today. **Rescue:** a delivery after our chat. The sandbox shows only bookings, so the console says "rescues booked". **Safety failures:** double bookings, messages after STOP, false promises.

## Scope

**In scope**

- The right chat for each failure reason, in the customer's language.
- A new slot, a corrected address, online payment or a return, saved to the TMS after a yes.
- One reminder, then the desk. A polite close on abuse, and opt-out on STOP.
- A desk console with live chats, filters, timelines, human takeover and metrics.
- Settings per brand: languages, allowed actions and wording.

**Out of scope**

- Real WhatsApp. The pilot uses a WhatsApp-style web chat.
- Refunds, discounts, free delivery, and changes to the order or the courier app.
- Changing a booked slot. The desk does this.
- For later: voice calls to customers who don't reply.

## Risks

- **Double booking.** Every write gets its own key, and each NDR only one automatic booking.
- **TMS errors and limits.** We queue and retry, and say "booked" only after the TMS confirms.
- **Customer data reaches the AI.** We remove names, phone numbers and addresses first.
- **False promises.** Replies come from approved templates, never from the AI.
- **Misunderstandings.** We confirm every result, and unclear cases go to the desk.
- **A message after STOP.** The TMS opts out one shipment only, so we keep our own list per customer.
- **Night messages.** Half the sample failures are logged from 9pm to 9am. First messages wait until 9am, if Ritu and Legal agree. The 30-minute target is for daytime.
- **Unclear 31% baseline.** It doesn't fit the 18% that fail. We agree the definition with Ritu first.
