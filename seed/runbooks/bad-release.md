# Errors after a release
Services: ad, cart, checkout, currency, email, frontend, payment, product-catalog, quote, recommendation, shipping, accounting, fraud-detection

## Symptoms
The error rate jumps within minutes of a deployment and stays high. Logs show exceptions that never appeared before, such as null references, missing fields or unhandled types. Memory and connections look normal.

## Checks
Compare the time of the first new error with the deployment time. Confirm that the new exception comes from the released service and not from one of its callers. Check whether other services changed in the same period.

## Safe next steps
Ask the owning team to consider rolling back to the previous version. Keep the failing version's logs for the review.
