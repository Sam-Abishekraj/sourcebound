# Releases

## Window

Production deploys run on Tuesday and Thursday. The change freeze starts on Thursday at 17:00 IST and lifts on Tuesday at 10:00 IST. Friday, Saturday, Sunday, and Monday have no planned deploys.

## Review

Every change needs one reviewer who is not the author. A hotfix also needs a second approver from the on-call pair. A hotfix is allowed during the freeze only for a SEV1 or a SEV2.

## Rollback

If the error rate is more than double the trailing hour, roll back. Do not patch forward during a SEV1 unless the incident lead agrees in the incident channel. The previous build is kept for 14 days.
