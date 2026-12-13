# Incident response

## Severity

SEV1 is a full outage or a confirmed exposure of customer data. SEV2 is a major feature broken for many customers, with no workaround. SEV3 is everything else that still needs an owner.

## Response times

Acknowledge a SEV1 page within 15 minutes. Acknowledge a SEV2 page within 1 hour. SEV3 is handled on the next working day.

## Updates

For a SEV1, post a status update every 30 minutes until the incident is mitigated. For a SEV2, update every 2 hours. The incident channel is the only place for live debugging. Customer emails go through support, not through the incident channel.

## After

A SEV1 or SEV2 needs a written review within 3 working days of mitigation. The review lists the timeline, the cause, and one follow-up owner.

## Customer notification

When a SEV1 lasts longer than 45 minutes, support sends a customer notice. The notice says what is broken, when it started, and when the next update will come. It does not guess a root cause. The incident lead approves the wording before it goes out. Notices go by email to the affected account owners and as a banner inside the product. Do not post the notice on a personal social account.

Keep the first notice short. Name the product area, the start time in IST, and the fact that the incident is still open. Do not include internal host names, staff names, or a promise of a refund. If you do not yet know which accounts are affected, say that the scope is still being checked, and send a corrected scope in the next update rather than waiting for a perfect list.

The second notice goes out when the incident is mitigated, even if the first notice was only a few minutes earlier. It states the mitigation time and whether the customer has to do anything. If the customer has to rotate a key or retry a failed write, say that in one sentence. If no action is needed, say that plainly.

If customer records were exposed, the notice also follows the security review template. That version is sent to the contacts named on the contract as well as the account owners. A legal hold, if one exists, is recorded on the incident ticket before this notice is sent. Draft notices live on the incident ticket. They do not live in personal mail or in a private chat thread. After the review is published, the ticket keeps the notices that were actually sent, and the unused drafts are deleted.
